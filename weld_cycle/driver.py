"""전체 사이클 구동기: 용접 단계 전이 모듈 + 접근·후퇴 경로 + 용접 단계 구동기 + 가상 용접기 (numpy만 사용).

용접 단계는 기존 구동기를 그대로 쓴다: 규칙 전문가(ExpertWeld로 감쌈), 모델 실행기(learning.policy_driver.PolicyDriver),
공유 제어(learning.shared_control.SharedDriver). 이 구동기들은 용접 구간만 아는 그대로 두고, 그 밖의 단계(대기, 접근,
점화 대기, 크레이터, 후퇴, 일시정지, fault)의 토치 목표는 여기서 만든다. step(dt, T_meas)가 PolicyDriver와 같은
dict를 돌려주므로 sim_bridge/expert_to_sim.run_episode(make_driver)와 운동학 실행기(weld_cycle.run_kinematic)에 그대로 들어간다.

기록 필드: phase = 용접 단계 전이 모듈 단계(idle, approach, arc_on, weld, crater, retract, paused, fault). arc_on 필드는 예전처럼
'용접 단계 행' 표시이고(그래서 기존 평가·변환은 용접 행만 본다), 실제 용접기 명령은 arc_cmd, 전류 감지는 arc_detected.
더하는 필드: cycle_stage(이동 구간 이름), arc_cmd, crater_cmd, arc_detected, cycle_event(전이 이유), track_err_mm,
section_valid, ik_ok, workspace_ok, estop. 용접 구동기의 기록 필드(policy_c 등)는 용접 행에만 있고 나머지 행은 NaN.

접근 목표는 용접 구동기의 시작 목표(start_target)다: 모델 구동기는 추정 경로(CAD + ICP) 위 보정 0 자세, 규칙 전문가는
실제 이음매(특권). 접근 단계는 대기 위치 → 시작점 위(approach_height) → 손목 카메라로 시작 구간 찍기(scan_dwell) →
용접 자세로 내려가기. 재개는 멈춘 진행도의 용접 자세로 바로 내려간다 (스캔 버퍼가 이미 있음).
"""
from __future__ import annotations

import dataclasses
import math
import os
from dataclasses import dataclass

import numpy as np
import yaml

from sim_errors.part_errors import DEG, MM, R_to_rotvec, rotvec_to_R

from .faults import FaultPlan
from .state_machine import CONFIG_PATH, CycleConfig, CycleStateMachine, Inputs
from .welder import VirtualWelder

MIN_LIFT_MM = 20.0   # 관절 이동을 쓸 때 대기 위치(시작점 위)의 최소 높이. 이보다 낮게만 닿으면 시작하지 않음

CYCLE_FIELDS = ('cycle_stage', 'arc_cmd', 'crater_cmd', 'arc_detected', 'cycle_event', 'track_err_mm',
                'section_valid', 'ik_ok', 'workspace_ok', 'estop')


@dataclass
class MotionConfig:
    park_lift_mm: float = 100.0
    approach_speed_mm_s: float = 50.0
    descend_speed_mm_s: float = 15.0
    approach_height_mm: float = 40.0
    retract_height_mm: float = 50.0
    ang_speed_deg_s: float = 30.0
    scan_dwell_s: float = 0.5
    park_tol_mm: float = 2.0
    workspace_margin_mm: float = 150.0
    ptp_speed_rad_s: float = 0.4

    @classmethod
    def load(cls, path: str | None = None, **override) -> 'MotionConfig':
        vals = {}
        p = path or CONFIG_PATH
        if os.path.isfile(p):
            with open(p, encoding='utf-8') as f:
                vals = (yaml.safe_load(f) or {}).get('motion', {})
        vals.update(override)
        return cls(**{k: float(v) for k, v in vals.items()})


def interp_pose(T0: np.ndarray, T1: np.ndarray, a: float) -> np.ndarray:
    a = min(1.0, max(0.0, a))
    T = np.eye(4)
    T[:3, 3] = (1 - a) * T0[:3, 3] + a * T1[:3, 3]
    T[:3, :3] = T0[:3, :3] @ rotvec_to_R(a * R_to_rotvec(T0[:3, :3].T @ T1[:3, :3]))
    return T


def pose_err(Ta: np.ndarray, Tb: np.ndarray) -> tuple[float, float]:
    """(위치 [mm], 토치 축(z) 방향 [deg]). 롤은 보지 않는다."""
    d = float(np.linalg.norm(Ta[:3, 3] - Tb[:3, 3])) / MM
    c = float(np.clip(np.dot(Ta[:3, 2], Tb[:3, 2]), -1.0, 1.0))
    return d, math.degrees(math.acos(c))


class ExpertWeld:
    """규칙 전문가(용접 구간만)를 용접 단계 구동기로. 시작 어긋남은 접근이 정하므로 0으로 둔다."""

    def __init__(self, expert):
        if not expert.weld_only:
            raise ValueError('ExpertWeld에는 weld_only=True인 ScriptedExpert를 넣습니다')
        self.ex = expert
        self.ex.start_offset = np.zeros(4)

    @property
    def s(self) -> float:
        return self.ex.s

    @property
    def done(self) -> bool:
        return self.ex.done

    def start_target(self, s: float) -> np.ndarray:
        return self.ex.seam_pose(s, max(s, self.ex.s_arc), self.ex.ex['standoff_mm'] * MM)

    def step(self, dt: float, T_meas: np.ndarray) -> dict:
        return self.ex.step(dt)


def start_target(weld, s: float) -> np.ndarray:
    if hasattr(weld, 'start_target'):
        return weld.start_target(s)
    return weld.target(s, weld.c, 0.0)          # PolicyDriver·SharedDriver: 지금 보정, 위빙 0


class AutoInputs:
    """사람 없이 도는 입력: 첫 주기에 시작 트리거, 일시정지 뒤 resume_after초가 지나면 트리거 (None이면 재개 안 함)."""

    def __init__(self, resume_after: float | None = 1.0):
        self.resume_after = resume_after
        self.started = False

    def __call__(self, ctx: dict) -> dict:
        trig = False
        if not self.started:
            trig = self.started = True
        elif (ctx['phase'] == 'paused' and self.resume_after is not None
              and ctx['t_phase'] >= self.resume_after):
            trig = True
        return {'trigger': trig}


class CycleDriver:
    """용접 단계 전이 모듈로 한 사이클(또는 n_cycles)을 돌린다. 용접 구동기 weld는 같은 모재 모델로 만든 것.

    inputs(ctx) → dict(trigger, stop, estop, collision, interlock_reset 중 필요한 것). 기본 AutoInputs.
    faults: FaultPlan (시험용 고장 주입). stop_on_fault: fault에 들어가면 실행을 끝낸다 (실행기 기본).
    T_park: 대기 위치 (None이면 추정 시작점에서 이등분 방향 park_lift_mm 위). on_status(status)로 역기구학 실패를 받는다.
    setup_joints를 부르면 홈 ↔ 대기 위치는 관절 이동이고, 그 구간의 step 결과에 q_target(관절 목표)이 들어간다
    (실행기는 역기구학 없이 그 관절로 보냄). 부르지 않으면 q_target은 늘 None."""

    def __init__(self, model, weld, T_park: np.ndarray | None = None, cfg: CycleConfig | None = None,
                 motion: MotionConfig | None = None, inputs=None, welder=None, faults: FaultPlan | None = None,
                 stop_on_fault: bool = True, n_cycles: int = 1, stop_requested=None):
        self.m, self.weld = model, weld
        self.cfg = cfg or CycleConfig.load()
        self.mc = motion or MotionConfig.load()
        self.sm = CycleStateMachine(self.cfg)
        self.faults = faults or FaultPlan()
        self.welder = welder or VirtualWelder.from_config(fail_ignition=self.faults.ignition_fail)
        if self.faults.ignition_fail:
            self.welder.fail_ignition = True
        self.inputs = inputs or AutoInputs()
        self.stop_on_fault, self.n_cycles = bool(stop_on_fault), int(n_cycles)
        self.stop_requested = stop_requested or (lambda: False)
        for k in ('c', 'base_c'):                   # 모델 구동기: 시작 보정 0 (놓인 자세가 아니라 접근으로 시작)
            if hasattr(weld, k):
                getattr(weld, k)[:] = 0.0
        self.look = float(model.scn['sensors']['laser_lookahead'])
        self.T_park = self._default_park() if T_park is None else np.asarray(T_park, dtype=float)
        self.T_rest = self.T_park.copy()  # 사이클이 시작·끝나는 자세 (관절 이동을 쓰면 홈 자세)
        self.ptp_pts = np.zeros((0, 3))   # 홈 ↔ 대기 관절 이동 경로의 토치 끝 점 (작업공간 상자용)
        self.ws_lo, self.ws_hi = self._workspace()
        self.T_cmd = self.T_park.copy()
        self.T_goal = self.T_park.copy()
        # [(이름, 끝: 포즈 | None(머묾) | ('q', 관절), 속도 mm/s | 머무는 시간 s | 관절 속도 rad/s)]
        self.plan: list[tuple] = []
        self.seg_t = 0.0
        self.seg_from = self.T_cmd
        self.stage = 'park'
        self.prescan_done = False
        # 관절 공간 이동 (setup_joints로 켬): 홈 ↔ 대기 위치. 없으면 모두 직선(데카르트) 이동
        self.fk = None
        self.q_home = self.q_park = self.q_meas = self.q_target = None
        self.q_from = None
        self.near_part = False            # 대기 위치를 지나 모재 쪽으로 들어갔음 (후퇴 때 lift·park가 필요)
        self.paused_stage = ''
        self.T_lift = None
        self.park_lift_used_mm = float(self.mc.park_lift_mm)
        self.approach_height_used_mm = float(self.mc.approach_height_mm)
        self.ik_ok = True
        self.section_valid = True
        self.t_fresh = 0.0                # 마지막으로 새 단면 장을 받은 사이클 시각 (용접 시작·재개 때 다시 잼)
        self.weld_done = False
        self.weld_timeout = False
        self.t = 0.0
        self.done = False
        self.stopped = False
        self.t_wait = 0.0                 # 첫 시작 트리거 전 대기 시간 (t_max에 넣지 않음: 사람이 s를 늦게 눌러도 시간 초과 아님)
        self.t_max = 3 * model.L / (model.scn['expert']['travel_speed_mm_s'] * MM) + 300.0
        self.last_weld_r: dict | None = None
        self.track_err = 0.0

    # --- 기하
    def _default_park(self) -> np.ndarray:
        T = start_target(self.weld, 0.0).copy()
        R = self.m.seam_est(0.0)[1][0]
        T[:3, 3] += R[:, 2] * self.mc.park_lift_mm * MM
        return T

    def setup_joints(self, fk, ik, q_home, q_seed) -> str:
        """Isaac 실행기용: 홈 자세 ↔ 대기 위치를 관절 공간 이동(PTP)으로 한다.

        직선(데카르트)으로 홈에서 시작점까지 가면 역기구학이 이어지는 해 가지가 용접만 실행의 시작 자세와 달라질 수 있다
        (opti3 필릿: 용접 중 관절 리밋에 닿음, 파이프: 손목이 뒤집힌 채 귀환). 그래서 대기 위치(추정 시작점 위 park_lift_mm)의
        관절 자세를 q_seed(용접 경로를 따라 고른 시작점 해, expert_to_sim.check_reach)에서 이어 풀고 (팔이 안 닿으면 더 낮게), 홈과 그 사이는 관절 보간,
        대기 위치부터 모재 쪽은 지금처럼 직선 이동을 쓴다. fk(q) → 4x4, ik(T, seed) → (q, 받아들일 만한가, 오차).
        반환: '' 또는 실패 이유."""
        # 시작점에서 위로 10 mm씩 올리며 앞 해로 다음 해를 푼다 (같은 해 가지 유지). park_lift_mm까지 못 가면
        # 닿는 가장 높은 곳을 대기 위치로 쓴다 (opti3 파이프: 100 mm 위는 팔이 안 닿음). MIN_LIFT_MM보다 낮으면 실패.
        # 시작점 위(스캔) 높이도 이 높이를 넘지 않게 줄인다.
        T0 = start_target(self.weld, 0.0)
        R = self.m.seam_est(0.0)[1][0]
        q, q_park, lift, err = np.asarray(q_seed, dtype=float), None, 0.0, 0.0
        for h in np.append(np.arange(0.0, self.mc.park_lift_mm, 10.0), self.mc.park_lift_mm):
            T_c = T0.copy()
            T_c[:3, 3] += R[:, 2] * h * MM
            q_h, ok, err = ik(T_c, q)
            if not ok:
                break
            q, q_park, lift = np.asarray(q_h, dtype=float), np.asarray(q_h, dtype=float), float(h)
        if q_park is None or lift < MIN_LIFT_MM:
            return f'대기 위치 역기구학 실패 (시작점 위 {lift:.0f} mm까지, 오차 {err:.4f})'
        self.park_lift_used_mm = lift
        self.approach_height_used_mm = min(float(self.mc.approach_height_mm), lift)   # 스캔 높이도 닿는 곳까지만
        self.fk = fk
        self.q_home = np.asarray(q_home, dtype=float).copy()
        self.q_park = np.asarray(q_park, dtype=float).copy()
        self.q_meas = self.q_home.copy()
        self.T_park = np.asarray(fk(self.q_park), dtype=float)
        self.T_rest = np.asarray(fk(self.q_home), dtype=float)
        # 관절 보간 경로는 토치 끝이 곡선을 그리므로 작업공간 상자에 그 경로의 점도 넣는다
        self.ptp_pts = np.array([np.asarray(fk((1 - a) * self.q_home + a * self.q_park), dtype=float)[:3, 3]
                                 for a in np.linspace(0.0, 1.0, 21)])
        self.ws_lo, self.ws_hi = self._workspace()
        self.T_cmd = self.T_rest.copy()
        self.T_goal = self.T_rest.copy()
        self.seg_from = self.T_cmd
        return ''

    def observe_q(self, q) -> None:
        """관절 실측 (Isaac 실행기가 매 주기 step 전에). 관절 이동 구간의 출발 자세로 쓴다."""
        self.q_meas = np.asarray(q, dtype=float).copy()

    def _workspace(self) -> tuple[np.ndarray, np.ndarray]:
        p = self.m.seam_est(np.linspace(0, 1, 21))[0]
        pts = np.vstack([p, self.T_park[:3, 3][None], self.T_rest[:3, 3][None], self.ptp_pts])
        marg = self.mc.workspace_margin_mm * MM
        return pts.min(axis=0) - marg, pts.max(axis=0) + marg

    def in_workspace(self, T: np.ndarray) -> bool:
        p = T[:3, 3]
        return bool(np.all(p >= self.ws_lo) and np.all(p <= self.ws_hi))

    def _above(self, s: float) -> np.ndarray:
        T = start_target(self.weld, s).copy()
        R = self.m.seam_est(s)[1][0]
        T[:3, 3] += R[:, 2] * self.approach_height_used_mm * MM
        return T

    # --- 이동 계획
    def _set_plan(self, segs: list[tuple]) -> None:
        self.plan = list(segs)
        self.seg_t = 0.0
        self.seg_from = self.T_cmd.copy()
        self.q_from = None
        self.stage = self.plan[0][0] if self.plan else 'hold'

    @staticmethod
    def _is_joint(seg) -> bool:
        return isinstance(seg[1], tuple) and seg[1][0] == 'q'

    def _seg_duration(self, seg) -> float:
        _, T_to, v = seg
        if T_to is None:
            return float(v)
        if self._is_joint(seg):
            q0 = self.q_from if self.q_from is not None else self.q_meas
            return max(0.3, float(np.abs(T_to[1] - q0).max()) / v)
        d, _ = pose_err(self.seg_from, T_to)
        ang = float(np.linalg.norm(R_to_rotvec(self.seg_from[:3, :3].T @ T_to[:3, :3]))) / DEG
        return max(0.3, d / v, ang / self.mc.ang_speed_deg_s)

    def _motion(self, dt: float) -> np.ndarray:
        if not self.plan:
            return self.T_cmd
        seg = self.plan[0]
        self.stage = seg[0]
        if self._is_joint(seg) and self.q_from is None:
            self.q_from = self.q_meas.copy()            # 관절 구간은 지금 실측 관절에서 출발
        self.seg_t += dt
        dur = self._seg_duration(seg)
        if self._is_joint(seg):
            a = min(1.0, self.seg_t / dur)
            self.q_target = (1 - a) * self.q_from + a * seg[1][1]
            T = np.asarray(self.fk(self.q_target), dtype=float)
        else:
            T = self.seg_from if seg[1] is None else interp_pose(self.seg_from, seg[1], self.seg_t / dur)
        if self.seg_t >= dur:
            if seg[0] == 'scan':
                self.prescan_done = True
            if seg[0] == 'above':
                self.near_part = True
            elif seg[0] == 'park' or (seg[0] == 'lift' and self.fk is not None):
                self.near_part = False
            self.plan.pop(0)
            self.seg_from = T.copy()
            self.seg_t = 0.0
            self.q_from = None
        return T

    def _approach_segs(self) -> list[tuple]:
        """처음 접근: (관절 이동이면 홈 → 대기 위치) → 시작점 위 → 스캔 → 용접 자세."""
        mc = self.mc
        segs = [('above', self._above(0.0), mc.approach_speed_mm_s), ('scan', None, mc.scan_dwell_s),
                ('descend', self.T_goal, mc.descend_speed_mm_s)]
        if self.fk is not None and not self.near_part:
            segs.insert(0, ('home', ('q', self.q_park), mc.ptp_speed_rad_s))
        return segs

    @property
    def plan_done(self) -> bool:
        return not self.plan

    def _enter(self, phase: str, prev: str, T_meas: np.ndarray) -> None:
        mc = self.mc
        if phase == 'approach':
            if prev == 'paused':
                self.T_cmd = T_meas.copy()
            if prev == 'paused' and self.prescan_done:      # 재개: 멈춘 진행도의 용접 자세로 바로
                s = self.weld.s
                self.T_goal = start_target(self.weld, s)
                self._set_plan([('descend', self.T_goal, mc.descend_speed_mm_s)])
                if hasattr(self.weld, 'residual_event'):
                    self.weld.residual_event('start')
            else:                                            # 처음, 또는 스캔 전에 멈췄다 재개
                self.prescan_done = False
                self.T_goal = start_target(self.weld, 0.0)
                self._set_plan(self._approach_segs())
        elif phase == 'retract':
            if prev == 'paused':
                self.T_cmd = T_meas.copy()
            home = [('home', ('q', self.q_home), mc.ptp_speed_rad_s)] if self.fk is not None else []
            resumed = prev == 'paused' and self.sm.paused_from == 'retract'
            if self.fk is not None and not self.near_part:
                segs = home                                  # 모재에서 떨어져 있음: 관절로 홈에 바로
            elif self.fk is not None:
                segs = [self._lift_seg(resumed)] + home      # 들어 올린 뒤 관절로 홈 (끝점 → 대기 위치 직선은
                #                                               파이프에서 관절이 크게 돌아 추종이 42 mm까지 늦음)
            else:
                segs = [('park', self.T_park, mc.approach_speed_mm_s)]
                if not (resumed and self.paused_stage == 'park'):
                    segs.insert(0, self._lift_seg(resumed))
            self._set_plan(segs)
        elif phase in ('paused', 'fault'):
            self.paused_stage = self.stage
            self.T_cmd = T_meas.copy()                  # 지금 실측 자세에서 멈춤 (닿을 수 있는 자세)
            self._set_plan([])
            self.stage = 'hold'
        else:                                           # arc_on, weld, crater, idle: 지금 목표 유지
            self._set_plan([])
            self.stage = phase if phase != 'idle' else 'park'

    def _lift_seg(self, resumed: bool) -> tuple:
        """후퇴 첫 구간: 끝점에서 토치 반대 방향으로 retract_height_mm. 들어 올리다 멈췄다 재개하면 같은 목표로."""
        if not (resumed and self.paused_stage == 'lift' and self.T_lift is not None):
            self.T_lift = self.T_cmd.copy()
            self.T_lift[:3, 3] -= self.T_lift[:3, 2] * self.mc.retract_height_mm * MM
        return ('lift', self.T_lift, self.mc.approach_speed_mm_s)

    def on_status(self, status: str) -> None:
        """역기구학·관절 명령 결과 (Isaac 실행기). 'ik_failed'면 다음 주기 입력의 ik_ok가 거짓."""
        self.ik_ok = status != 'ik_failed'

    # --- 1주기
    def _context(self) -> dict:
        return {'t': self.t, 'phase': self.sm.phase, 't_phase': self.sm.t_phase, 's': self.weld.s,
                'result': self.sm.result, 'pause_reason': self.sm.pause_reason}

    def step(self, dt: float, T_meas: np.ndarray) -> dict:
        sm, f = self.sm, self.faults
        s = float(self.weld.s)
        f.update(self.t, sm.phase, s)
        if f.arc_drop_s > 0:
            self.welder.drop(f.arc_drop_s)
        dev = self.inputs(self._context())
        self.track_err = pose_err(T_meas, self.T_cmd)[0]
        pos_e, ang_e = pose_err(T_meas, self.T_goal)
        ws_ok = self.in_workspace(T_meas)
        inp = Inputs(trigger=bool(dev.get('trigger')), stop=bool(dev.get('stop')) or f.stop,
                     estop=bool(dev.get('estop')) or f.estop, collision=bool(dev.get('collision')),
                     workspace_ok=ws_ok, interlock_reset=bool(dev.get('interlock_reset')),
                     path_ready=bool(dev.get('path_ready', True)), prescan_done=self.prescan_done,
                     at_start=(self.plan_done and pos_e <= self.cfg.start_pos_tol_mm
                               and ang_e <= self.cfg.start_ang_tol_deg),
                     arc_detected=self.welder.current, seam_end=self.weld_done,
                     track_err_mm=self.track_err + f.track_add_mm,
                     section_valid=self.section_valid and f.section_ok,
                     section_expected=s * self.m.L + self.look < self.m.L - 1e-6,
                     ik_ok=self.ik_ok and f.ik_ok, motion_timeout=self.weld_timeout,
                     at_park=self.plan_done and pose_err(T_meas, self.T_rest)[0] <= self.mc.park_tol_mm)
        prev = sm.phase
        sm.step(dt, inp)
        event = sm.event
        if sm.phase != prev:
            self._enter(sm.phase, prev, T_meas)

        self.q_target = None
        if sm.phase == 'weld':
            if prev != 'weld':
                self.t_fresh = self.t          # 장 끊김 시간은 용접 시작·재개부터 잰다
            r = dict(self.weld.step(dt, T_meas))
            self.last_weld_r = r
            if getattr(self.weld, 'section_fresh', True):   # 렌더 센서: 장 사이 주기(단면 NaN)는 직전 판정 유지
                self.section_valid = bool(np.isfinite(r['laser'][0]))
                self.t_fresh = self.t
            elif self.t - self.t_fresh > self.cfg.section_stale_s:   # 장이 끊김 (렌더 멈춤 등) = 단면 없음
                self.section_valid = False
            self.weld_done = bool(r['done']) or float(self.weld.s) >= 1.0
            self.weld_timeout = bool(getattr(self.weld, 'done', False)) and not self.weld_done
            T = r['T_target']
        else:
            T = self._motion(dt)
            r = self._row(T)
        self.T_cmd = np.asarray(T, dtype=float).copy()
        self.welder.step(dt, sm.arc_cmd, sm.crater_cmd)
        self.t += dt
        if sm.phase == 'idle' and sm.cycles == 0 and prev == 'idle':
            self.t_wait += dt

        finished = (sm.cycles >= self.n_cycles and sm.phase == 'idle')
        self.stopped = bool(self.stop_requested())
        self.done = (finished or (sm.phase == 'fault' and self.stop_on_fault) or self.t - self.t_wait >= self.t_max
                     or self.stopped)
        if sm.phase == 'weld':
            r['extra'] = dict(r.get('extra', {}), weld_t=float(r['t']))     # 용접 구동기 자체 시각
        r['t'] = self.t - dt                            # 기록 시각 = 사이클 시각 (이 주기 시작)
        r['phase'] = sm.phase
        r['arc_on'] = sm.phase == 'weld'
        if sm.phase != 'weld':
            r['done'] = finished and sm.result == 'done'
        extra = dict(r.get('extra', {}))
        extra.update(cycle_stage=self.stage if sm.phase != 'weld' else 'weld', arc_cmd=sm.arc_cmd,
                     crater_cmd=sm.crater_cmd, arc_detected=self.welder.current, cycle_event=event,
                     track_err_mm=float(inp.track_err_mm), section_valid=bool(inp.section_valid),
                     ik_ok=bool(inp.ik_ok), workspace_ok=ws_ok, estop=bool(inp.estop))
        r['extra'] = extra
        r['q_target'] = None if self.q_target is None else self.q_target.copy()   # 관절 이동 구간이면 관절 목표
        return r

    def _row(self, T: np.ndarray) -> dict:
        """용접 단계가 아닌 행: 전문가 기록 필드를 채운다 (정답은 지금 진행도, 단면 없음)."""
        s = float(self.weld.s)
        lab = self.m.label(s, s)
        return {'t': self.t, 'phase': self.sm.phase, 'arc_on': False, 'done': False, 's': s, 's_arc': s,
                'T_target': T, 'T_expert': T, 'perturb': np.zeros(4),
                'e': lab['e'], 'rotvec': lab['rotvec'], 'gap': lab['gap'], 'tack': lab['tack'],
                'p_true': lab['p_true'], 'p_est': lab['p_est'],
                'weave_amp': 0.0, 'weave_hz': 0.0, 'speed': 0.0, 'laser': np.full(5, np.nan)}

    @property
    def result(self) -> str:
        """실행 결과: done | aborted | ignition_failed | fault:<이유> | stopped | timeout."""
        if self.sm.result and (self.sm.cycles >= self.n_cycles or self.sm.phase == 'fault'):
            return self.sm.result
        if self.sm.phase == 'fault':                  # 사이클 시작 전(대기 중) 인터록: 끝난 사이클은 없지만 결과는 fault
            return 'fault:' + self.sm.fault_reason
        return 'stopped' if self.stopped else 'timeout'

    def summary(self) -> dict:
        out = self.sm.summary()
        out.update(result=self.result, motion=dataclasses.asdict(self.mc), welder=self.welder.config(),
                   faults=self.faults.describe(), workspace=[self.ws_lo.round(4).tolist(), self.ws_hi.round(4).tolist()])
        return out


def weld_rows(rows: dict) -> dict:
    """사이클 기록에서 용접 단계 행만 (기존 오차 계산에 넣을 때)."""
    phase = np.asarray(rows['phase']).astype(str)
    keep = np.asarray(rows['arc_on']).astype(bool) & (phase == 'weld')
    return {k: np.asarray(v)[keep] for k, v in rows.items() if np.ndim(v) and len(v) == len(keep)}


def make_cycle(model, expert, weld_factory=None, **kw) -> CycleDriver:
    """expert_to_sim.run_episode(make_driver=...)용: 시나리오에서 만든 전문가(홈 자세 = 대기 위치)로 사이클 구동기를 만든다.

    weld_factory(model, weld_expert) → 용접 단계 구동기 (없으면 규칙 전문가). weld_expert는 용접 구간만 모드의 전문가.
    kw는 CycleDriver로 (inputs, faults, cfg 등)."""
    from sim_errors.expert import ScriptedExpert
    ex = ScriptedExpert(model, expert.T_start, expert.rng, weld_only=True, mode=expert.mode)
    weld = ExpertWeld(ex) if weld_factory is None else weld_factory(model, ex)
    return CycleDriver(model, weld, T_park=expert.T_start, **kw)


class KeyInputs:
    """키보드로 넣는 사이클 입력 (shared_to_sim --full-cycle). keys는 take(ch)를 가진 객체.
    s = 시작 트리거(일시정지에서 재개), q = 작업 중지(일시정지, 일시정지에서 한 번 더 → 후퇴), x = 비상정지.
    idle_extra: 대기 안내에 덧붙일 글 (실행기가 따로 읽는 키, 예: 'n = 건너뜀')."""

    def __init__(self, keys, log=print, idle_extra: str = ''):
        self.keys, self.log = keys, log
        self.idle_extra = idle_extra
        self.last_phase = None

    def __call__(self, ctx: dict) -> dict:
        if ctx['phase'] != self.last_phase:
            idle = 's = 시작, x = 비상정지' + (f', {self.idle_extra}' if self.idle_extra else '')
            hint = {'idle': idle, 'paused': f'일시정지({ctx["pause_reason"]}): s = 재개, q = 후퇴',
                    'fault': '하드 인터록: 이 에피소드는 끝남'}.get(ctx['phase'])
            if hint:
                self.log(f'\n  [{ctx["phase"]}] {hint}', flush=True)
            self.last_phase = ctx['phase']
        # 대기(idle)에서는 작업 중지가 뜻이 없어 q를 남겨 둔다 (실행기가 끝내기로 읽음, shared_to_sim.idle_skip)
        stop = ctx['phase'] != 'idle' and self.keys.take('q')
        return {'trigger': self.keys.take('s'), 'stop': stop, 'estop': self.keys.take('x')}
