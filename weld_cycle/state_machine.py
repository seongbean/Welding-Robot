"""용접 단계 전이 모듈 (numpy도 필요 없음): 시작 트리거 이후 용접 한 사이클의 단계 전이를 정한다.

설계는 docs/architecture.md "용접 단계 전이 모듈"을 따른다. 이 모듈은 단계와 아크 명령만 정하고,
토치를 어디로 보낼지(경로 계획)와 신호를 어떻게 재는지는 weld_cycle/driver.py가 맡는다. 실기에서는 같은 용접 단계 전이 모듈에
실제 장치 신호(트리거 버튼, 용접기 전류 감지, 안전 PLC)를 넣으면 된다.

단계: idle(대기) → approach(접근: 시작점 위, 시작 구간 스캔, 내려가기) → arc_on(점화) → weld(용접)
      → crater(크레이터) → retract(후퇴) → idle.  안전 쪽: paused(일시정지), fault(하드 인터록, 잠김)

전이 조건 (매 주기 Inputs로 받는 신호):
- idle → approach: 시작 트리거, 경로 준비(path_ready)
- approach → arc_on: 시작 구간 스캔 끝(prescan_done) + 시작 용접 자세 도달(at_start)이 start_settle_s 동안 유지
- arc_on → weld: 용접기 점화 확인(arc_detected). ignition_timeout_s 안에 안 되면 아크 끄고 retract (결과 ignition_failed)
- weld → crater: 진행도 끝(seam_end)
- crater → retract: crater_time_s 동안 크레이터 뒤 아크 OFF 명령, 아크 꺼짐 확인. arc_off_timeout_s 넘으면 fault
- retract → idle: 대기 위치 도달(at_park). 사이클 결과가 정해진다
안전 쪽 전이:
- weld에서 추종 오차 > track_err_mm 가 track_err_s 동안, 단면 분실이 seam_lost_s 동안(단면이 보여야 하는 구간만),
  아크 끊김이 arc_lost_s 동안, 또는 역기구학 실패 → 아크 끄고 paused
- approach·arc_on·retract에서 역기구학 실패나 시간 초과 → paused (arc_on은 아크 끔)
- 작업 중지(stop): weld·arc_on·approach는 paused, paused에서 한 번 더 누르면 retract (결과 aborted)
- paused에서 시작 트리거를 다시 누르면 이어서 함: 멈춘 단계가 approach·arc_on·weld면 approach(멈춘 진행도로),
  retract면 retract. 아크가 꺼진 것이 확인돼야 재개한다
- 하드 인터록(비상정지·충돌·작업공간 이탈)은 어느 단계에서든 최우선: 아크 끄고 fault에 잠김.
  인터록 신호가 모두 풀린 뒤 interlock_reset이 들어와야 idle로 돌아간다 (사이클 결과 fault)
아크 명령(arc_cmd)은 arc_on·weld·crater 단계에서만, 인터록이 없을 때만 참이다. 그 밖의 점화는 막는다.
"""
from __future__ import annotations

import dataclasses
import os
from dataclasses import dataclass, field

import yaml

PHASES = ('idle', 'approach', 'arc_on', 'weld', 'crater', 'retract', 'paused', 'fault')
ARC_PHASES = ('arc_on', 'weld', 'crater')          # 아크 명령이 허용되는 단계
RESUME_TO = {'approach': 'approach', 'arc_on': 'approach', 'weld': 'approach', 'retract': 'retract'}
CONFIG_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'config', 'cycle.yaml')


@dataclass
class CycleConfig:
    """임계값과 시간 (모두 가정값. Isaac 로그와 실기 장치로 정한다). 기본값은 config/cycle.yaml."""
    start_pos_tol_mm: float = 1.0      # 시작 용접 자세 도달: 위치 오차
    start_ang_tol_deg: float = 2.0     # 시작 용접 자세 도달: 토치 방향 오차
    start_settle_s: float = 0.2        # 도달 상태가 이만큼 이어져야 점화
    approach_timeout_s: float = 60.0
    ignition_timeout_s: float = 1.0    # 점화 명령 뒤 전류 감지까지
    crater_time_s: float = 0.5         # 용접기 크레이터 시간 (0.2~1 s)
    arc_off_timeout_s: float = 1.0     # 아크 OFF 명령 뒤 전류가 사라질 때까지
    track_err_mm: float = 3.0          # 용접 중 추종 오차 (실측 토치 − 직전 목표 위치)
    track_err_s: float = 0.3
    seam_lost_s: float = 0.5           # 손목 단면이 연속으로 없을 때 (5 mm/s면 2.5 mm)
    section_stale_s: float = 0.3       # 렌더 센서: 새 장이 이만큼 없으면 단면 없음 (driver가 판정, 장 사이 주기는 직전 판정)
    arc_lost_s: float = 0.2            # 용접 중 전류가 끊긴 채 이어질 때
    retract_timeout_s: float = 60.0

    @classmethod
    def load(cls, path: str | None = None, **override) -> 'CycleConfig':
        """yaml(기본 config/cycle.yaml)의 cycle 섹션 + override."""
        vals = {}
        p = path or CONFIG_PATH
        if os.path.isfile(p):
            with open(p, encoding='utf-8') as f:
                vals = (yaml.safe_load(f) or {}).get('cycle', {})
        names = {f.name for f in dataclasses.fields(cls)}
        bad = sorted(set(vals) - names) + sorted(set(override) - names)
        if bad:
            raise KeyError(f'알 수 없는 용접 단계 전이 모듈 설정: {", ".join(bad)}')
        vals.update(override)
        return cls(**{k: float(v) for k, v in vals.items()})

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


@dataclass
class Inputs:
    """한 주기 입력. 사람·장치 입력(trigger, stop, estop 등)은 그 주기에 눌렸는지, 나머지는 지금 상태."""
    trigger: bool = False          # 시작 트리거 (눌린 주기만 참)
    stop: bool = False             # 작업 중지 버튼 (눌린 주기만 참)
    estop: bool = False            # 하드 인터록: 비상정지
    collision: bool = False        # 하드 인터록: 충돌
    workspace_ok: bool = True      # 하드 인터록: 작업공간 안
    interlock_reset: bool = False  # fault 잠금 해제 (눌린 주기만 참)
    path_ready: bool = True        # 이음매 경로 계산 끝
    prescan_done: bool = False     # 시작 구간 스캔 끝
    at_start: bool = False         # 시작(또는 재개) 용접 자세 도달 (위치·방향 오차가 허용 안)
    arc_detected: bool = False     # 용접기 전류 감지
    seam_end: bool = False         # 진행도 끝 (s ≥ 1)
    track_err_mm: float = 0.0
    section_valid: bool = True     # 손목 단면 측정 있음
    section_expected: bool = True  # 단면이 보여야 하는 구간 (이음매 끝 lookahead 안쪽은 원래 안 보임)
    ik_ok: bool = True
    motion_timeout: bool = False   # 이동 쪽이 보고하는 실패 (용접 구동기 시간 초과 등. 없으면 단계 시간 초과로 판단)
    at_park: bool = False          # 대기 위치 도달


@dataclass
class Transition:
    t: float
    src: str
    dst: str
    reason: str


@dataclass
class CycleStateMachine:
    cfg: CycleConfig = field(default_factory=CycleConfig)
    phase: str = 'idle'
    t: float = 0.0
    t_phase: float = 0.0
    paused_from: str = ''          # paused로 오기 전 단계
    pause_reason: str = ''
    fault_reason: str = ''
    result: str = ''               # 끝난 사이클의 결과: done | aborted | ignition_failed | fault:<이유>
    outcome: str = ''              # 지금 사이클이 끝나면 낼 결과 (retract 중에 정해 둠)
    crater_off: bool = False       # 크레이터 시간이 끝나 아크 OFF 명령을 냄
    cycles: int = 0
    transitions: list = field(default_factory=list)
    event: str = ''                # 이번 주기 전이 이유 (없으면 '')
    _ok_t: float = 0.0             # 시작 자세 도달 유지 시간
    _track_t: float = 0.0
    _lost_t: float = 0.0
    _arc_lost_t: float = 0.0
    _crater_off_t: float = 0.0

    # --- 출력
    @property
    def arc_cmd(self) -> bool:
        """용접기에 보낼 아크 명령. arc_on·weld와 크레이터 시간 동안만 참 (그 밖의 점화는 여기서 막는다)."""
        if self.phase not in ARC_PHASES:
            return False
        return not (self.phase == 'crater' and self.crater_off)

    @property
    def crater_cmd(self) -> bool:
        return self.phase == 'crater' and not self.crater_off

    @property
    def busy(self) -> bool:
        """사이클이 진행 중 (idle이나 fault가 아님)."""
        return self.phase not in ('idle', 'fault')

    # --- 전이
    def _go(self, dst: str, reason: str) -> None:
        self.transitions.append(Transition(round(self.t, 4), self.phase, dst, reason))
        self.event = reason
        self.phase, self.t_phase = dst, 0.0
        self._ok_t = self._track_t = self._lost_t = self._arc_lost_t = 0.0
        self.crater_off = False

    def _pause(self, reason: str) -> None:
        self.paused_from, self.pause_reason = self.phase, reason
        self._go('paused', reason)

    def _finish(self, result: str) -> None:
        self.result = result
        self.cycles += 1

    def step(self, dt: float, inp: Inputs) -> str:
        """한 주기. 전이가 있었으면 self.event에 이유, 없으면 ''. 반환: 이번 주기 뒤의 단계."""
        c = self.cfg
        self.event = ''
        self.t += dt
        self.t_phase += dt
        ph = self.phase

        # 하드 인터록: 어느 단계에서든 최우선
        lock = [n for n, on in (('estop', inp.estop), ('collision', inp.collision),
                                ('workspace', not inp.workspace_ok)) if on]
        if ph == 'fault':
            if not lock and inp.interlock_reset:
                self._go('idle', 'interlock_reset')
            return self.phase
        if lock:
            self.fault_reason = '+'.join(lock)
            if ph != 'idle':                 # 사이클 중이었으면 그 사이클의 결과
                self._finish('fault:' + self.fault_reason)
            self._go('fault', self.fault_reason)
            return self.phase

        if ph == 'idle':
            if inp.trigger:
                if inp.path_ready:
                    self.result = self.outcome = ''
                    self._go('approach', 'trigger')
                else:
                    self.event = 'path_not_ready'
        elif ph == 'approach':
            self._ok_t = self._ok_t + dt if (inp.prescan_done and inp.at_start) else 0.0
            if inp.stop:
                self._pause('stop')
            elif not inp.ik_ok:
                self._pause('ik_failed')
            elif inp.motion_timeout or self.t_phase > c.approach_timeout_s:
                self._pause('approach_timeout')
            elif self._ok_t >= c.start_settle_s:
                self._go('arc_on', 'at_start')
        elif ph == 'arc_on':
            if inp.stop:
                self._pause('stop')
            elif not inp.ik_ok:
                self._pause('ik_failed')
            elif inp.arc_detected:
                self._go('weld', 'arc_detected')
            elif self.t_phase > c.ignition_timeout_s:
                self.outcome = 'ignition_failed'
                self._go('retract', 'ignition_timeout')
        elif ph == 'weld':
            self._track_t = self._track_t + dt if inp.track_err_mm > c.track_err_mm else 0.0
            self._lost_t = self._lost_t + dt if (inp.section_expected and not inp.section_valid) else 0.0
            self._arc_lost_t = self._arc_lost_t + dt if not inp.arc_detected else 0.0
            if inp.stop:
                self._pause('stop')
            elif not inp.ik_ok:
                self._pause('ik_failed')
            elif inp.seam_end:
                self._go('crater', 'seam_end')
            elif self._track_t >= c.track_err_s:
                self._pause('tracking_error')
            elif self._lost_t >= c.seam_lost_s:
                self._pause('seam_lost')
            elif self._arc_lost_t >= c.arc_lost_s:
                self._pause('arc_lost')
            elif inp.motion_timeout:
                self._pause('weld_timeout')
        elif ph == 'crater':
            if not self.crater_off and self.t_phase >= c.crater_time_s:
                self.crater_off = True
                self._crater_off_t = self.t_phase
            if self.crater_off:
                if not inp.arc_detected:
                    self.outcome = self.outcome or 'done'
                    self._go('retract', 'arc_off')
                elif self.t_phase - self._crater_off_t > c.arc_off_timeout_s:
                    self.fault_reason = 'arc_off_unconfirmed'
                    self._finish('fault:' + self.fault_reason)
                    self._go('fault', self.fault_reason)
        elif ph == 'retract':
            if not inp.ik_ok:
                self._pause('ik_failed')
            elif inp.motion_timeout or self.t_phase > c.retract_timeout_s:
                self._pause('retract_timeout')
            elif inp.at_park:
                self._finish(self.outcome or 'done')
                self._go('idle', 'at_park')
        elif ph == 'paused':
            if inp.stop:
                self.outcome = 'aborted'
                self._go('retract', 'stop')
            elif inp.trigger and not inp.arc_detected:
                self._go(RESUME_TO.get(self.paused_from, 'approach'), 'resume')
        return self.phase

    def summary(self) -> dict:
        return {'phase': self.phase, 'result': self.result, 'cycles': self.cycles, 'pause_reason': self.pause_reason,
                'fault_reason': self.fault_reason, 'config': self.cfg.as_dict(),
                'transitions': [dataclasses.asdict(x) for x in self.transitions]}
