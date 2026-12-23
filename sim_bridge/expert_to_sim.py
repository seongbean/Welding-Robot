#!/usr/bin/env python3
"""규칙 전문가 → Isaac Sim opti3: 모재 오차 시나리오 하나로 에피소드 1개를 만들고 정답을 기록한다.

규칙 전문가(sim_errors/expert.py)가 실제 이음매를 따라 토치 목표를 만들고, opti3 역기구학(FollowerStepper)으로
관절 목표를 계산해 isaac_opti3_receiver.py에 보낸다. 패킷에 시나리오 경로, 아크 진행도(s_arc), 모재 배치를
함께 보내므로 receiver가 재시작 없이 모재를 바꾸고 변형을 같은 진행도로 그린다. 여러 개는 run_batch.py.

사용법 (저장소 루트에서, pinocchio가 설치된 conda 환경)
  터미널 1: C:\\isaacsim\\python.bat sim_bridge\\isaac_opti3_receiver.py
  터미널 2: python sim_bridge/expert_to_sim.py --scenario scenarios/part0000_pass0.json --follower-urdf C:/.../opti3.urdf

- 시간: receiver가 보내는 시뮬레이션 시각으로 전문가를 진행한다. 실측 하나에 한 주기라서, Isaac이 멈추면 전문가도
  멈춘다(joint_state_timeout 동안 진행도가 토치보다 앞서가던 문제). 시각이 없는 이전 receiver면 받은 시각 사용.
- 모재 배치: 홈 자세(--home-q, receiver --initial-q와 같아야 함)의 토치 팁 근처에 고정 배치(이음매 방향 = 베이스 -Y).
  시나리오의 nominal_pose를 쓰려면 --use-scenario-pose.
- 시작 전에 이음매 전체에 대해 역기구학 도달 여부를 확인하고, 안 되면 시작하지 않는다.
- 용접 구간만 담는 시나리오(episode.weld_only, make_scenarios --batch)는 로봇을 이음매 시작점 + 시작 어긋남
  관절 자세로 바로 놓고(reset_q) 자리 잡으면 용접부터 시작한다. 아니면 지금 자세에서 접근부터 한다.
- 기록: --out(기본 outputs/scratch/episodes/<시나리오 이름>.npz). 필드 설명은 sim_errors/README.md.
- --full-cycle: 용접 단계 전이 모듈로 전체 사이클(홈 → 접근 → 점화 → 용접 → 크레이터 → 후퇴 → 홈)을 돈다 (weld_cycle/).
  시작 트리거는 자동, 일시정지 뒤 --resume-after초에 자동 재개. --inject로 고장을 넣는다 (weld_cycle/faults.py).
  기본 출력 이름은 <시나리오 이름>_cycle.npz. 옵션을 주지 않으면 예전과 똑같이 용접 구간만 돈다.
"""
from __future__ import annotations

import argparse
import os
import select
import socket
import sys
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(REPO, 'weld_teleop')
for p in (REPO, PKG):
    if p not in sys.path:
        sys.path.insert(0, p)

import pinocchio as pin  # noqa: E402

from common import paths  # noqa: E402
from sim_errors.episode import Recorder  # noqa: E402
from sim_errors.expert import ScriptedExpert, isaac_nominal  # noqa: E402
from sim_errors.part_errors import PartErrorModel, load_scenario  # noqa: E402
from weld_teleop.follower_control import FollowerStepper  # noqa: E402
from weld_teleop.kinematics import ChainKinematics, se3_from_xyz_rpy, se3_to_xyzquat  # noqa: E402
from weld_teleop.teleop_loop import decode, encode, ros_params  # noqa: E402

HOME_Q = '0,-0.5236,1.7453,0,0.8727,0'    # isaac_opti3_receiver.py --initial-q 기본값


def addr(s: str) -> tuple[str, int]:
    host, port = s.rsplit(':', 1)
    return host, int(port)


def build_stepper(follower_yaml: str, follower_urdf: str) -> FollowerStepper:
    fo = ros_params(follower_yaml, 'follower_ik_node')
    kin = ChainKinematics(follower_urdf, list(fo['joint_names']), fo['ee_frame'],
                          se3_from_xyz_rpy(fo['tool_xyz'], fo['tool_rpy']))
    return FollowerStepper(kin, max_joint_step=fo['max_joint_step'], ik_tolerance=fo['ik_tolerance'],
                           max_track_error=fo['max_track_error'], ik_accept_error=fo.get('ik_accept_error'),
                           input_timeout=fo['input_timeout'])


def to_se3(T: np.ndarray) -> pin.SE3:
    return pin.SE3(np.asarray(T[:3, :3]), np.asarray(T[:3, 3]))


def _walk(kin: ChainKinematics, expert: ScriptedExpert, q: np.ndarray, ss, lift: float, accept: float):
    """이음매를 s 순서로 따라가며 이전 해로 역기구학 시드. 반환: (관절 (n,6), 오차 (n,))."""
    qs, errs = [], []
    for s in ss:
        q_sol, ok, err = kin.ik(to_se3(expert.seam_pose(s, s, lift)), q, iters=200)
        errs.append(0.0 if ok else err)
        if ok or err <= accept:
            q = q_sol
        qs.append(q.copy())
    return np.array(qs), np.array(errs)


def seam_path_q(kin: ChainKinematics, expert: ScriptedExpert, q0: np.ndarray, accept: float, n: int = 41,
                n_seeds: int = 40) -> tuple[np.ndarray, np.ndarray]:
    """이음매 시작점 역기구학을 여러 시드(q0 + 고정 난수 섭동)로 풀고, 이음매를 따라갔을 때 도달 못 한 점이 가장 적고
    이웃 점 관절 변화가 0.2 rad 미만인 해 중 q0에 가장 가까운 해를 고른다. 시드 하나(q0)만 쓰면 opti3가 어깨 특이점 근처의
    해로 들어가 이음매 중간에 손목이 뒤집혔다. 반환: (관절 (n,6), 오차 (n,))."""
    lift = expert.ex['standoff_mm'] * 1e-3
    rng = np.random.default_rng(0)
    seeds = [q0] + [np.clip(q0 + rng.uniform(-1.5, 1.5, len(q0)), kin.lower, kin.upper) for _ in range(n_seeds)]
    T0 = to_se3(expert.seam_pose(0.0, 0.0, lift))
    starts = []
    for sd in seeds:
        q, ok, err = kin.ik(T0, sd, iters=300)
        if (ok or err <= accept) and not any(np.abs(q - o).max() < 1e-2 for o in starts):
            starts.append(q)
    if not starts:
        starts = [q0]
    ss = np.linspace(0, 1, n)
    best = None
    for q in starts:
        qs, errs = _walk(kin, expert, q, ss, lift, accept)
        jump = float(np.abs(np.diff(qs, axis=0)).max())
        key = (int((errs > accept).sum()), jump >= 0.2, float(np.abs(qs[0] - q0).max()))   # 매끄러우면 q0에 가까운 해
        if best is None or key < best[0]:
            best = (key, qs, errs)
    return best[1], best[2]


def check_reach(kin: ChainKinematics, expert: ScriptedExpert, q0: np.ndarray, tol: float, n: int = 41):
    """이음매 전체(가장 변형된 상태 s_arc=s)에 역기구학이 닿는지 미리 확인. 반환: (실패한 s 목록, 시작점 관절 자세)."""
    qs, errs = seam_path_q(kin, expert, q0, tol, n)
    ss = np.linspace(0, 1, n)
    bad = [(round(float(s), 2), round(float(e), 4)) for s, e in zip(ss, errs) if e > tol]
    return bad, (qs[0].copy() if errs[0] <= tol else None)


def reach_scan(kin: ChainKinematics, expert: ScriptedExpert, q0: np.ndarray, tol: float, accept: float,
               n: int = 41) -> dict:
    """Isaac 없이 이음매 전체의 역기구학 도달만 본다 (run_batch --reach-only). 해 고르기는 실제 실행과 같다(seam_path_q).
    반환: 최대 역기구학 오차, tol·accept 넘는 점 수, 이웃 점 사이 관절 최대 변화(손목 뒤집힘 확인), 리밋 여유, 시작 자세 역기구학."""
    qs, errs = seam_path_q(kin, expert, q0, accept, n)
    jump = float(np.abs(np.diff(qs, axis=0)).max()) if len(qs) > 1 else 0.0
    margin = float(np.minimum(qs - kin.lower, kin.upper - qs).min())
    _, ok0, err0 = kin.ik(to_se3(expert.start_pose()), qs[0], iters=200)
    start_err = 0.0 if ok0 else err0
    return {'max_err': float(errs.max()), 'n_over_tol': int((errs > tol).sum()),
            'n_over_accept': int((errs > accept).sum()), 'joint_jump_rad': jump,
            'limit_margin_rad': margin, 'start_err': float(start_err),
            'q_start': qs[0].round(3).tolist(),
            'q_min': qs.min(axis=0).round(3).tolist(), 'q_max': qs.max(axis=0).round(3).tolist(),
            'ok': bool((errs <= accept).all() and start_err <= tol and jump < 0.3)}


class SimLink:
    """receiver와의 UDP 연결. 실측 메시지: q, rx, (새 receiver) seq, t(시뮬레이션 시각), reset_id."""

    def __init__(self, listen: str, send: str, nq: int):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(addr(listen))
        self.sock.setblocking(False)
        self.dest = addr(send)
        self.nq = nq
        self.t0_wall = time.monotonic()

    def recv_latest(self, timeout: float = 0.5) -> dict | None:
        """쌓인 실측 중 마지막 것 (없으면 timeout까지 기다림). 시뮬레이션 시각이 없으면 받은 시각."""
        r, _, _ = select.select([self.sock], [], [], timeout)
        if not r:
            return None
        last = None
        while True:
            try:
                data, _ = self.sock.recvfrom(65536)
            except (BlockingIOError, ConnectionResetError):
                break
            msg = decode(data, self.nq)
            if msg is not None:
                last = msg
        if last is not None and 't' not in last:
            last['t'] = time.monotonic() - self.t0_wall
        return last

    def send(self, q, **extra) -> None:
        self.sock.sendto(encode(q, **extra), self.dest)

    def close(self):
        self.sock.close()


def place_robot(link: SimLink, q_start: np.ndarray, scene: dict, reset_id: int, tol: float = 2e-3,
                settle: int = 15, timeout: float = 20.0) -> bool:
    """receiver에 관절 자세를 바로 놓게 하고(reset_q), 실측이 settle번 연속 tol 안이면 True."""
    t_end = time.monotonic() + timeout
    good = 0
    t_send = 0.0
    while time.monotonic() < t_end:
        if time.monotonic() - t_send > 0.1:
            link.send(q_start, reset_q=[float(x) for x in q_start], reset_id=reset_id, scene=scene)
            t_send = time.monotonic()
        msg = link.recv_latest(0.1)
        if msg is None:
            continue
        if msg.get('reset_id', reset_id) != reset_id:      # 이전 receiver는 reset_id를 안 보냄
            continue
        good = good + 1 if np.max(np.abs(msg['q'] - q_start)) < tol else 0
        if good >= settle:
            return True
    return False


def hold_until_start(link: SimLink, stepper: FollowerStepper, scene: dict, reset_id: int, wait_start) -> bool:
    """지금 관절 명령을 계속 보내(lockstep 응답 포함) 자세를 유지하다가 wait_start()가 True면 True, 'stop'이면 False."""
    while True:
        go = wait_start()
        if go == 'stop':
            return False
        if go:
            return True
        msg = link.recv_latest(0.1)
        if msg is None or msg.get('reset_id', reset_id) != reset_id:
            continue
        stepper.on_measured(msg['q'], float(msg['t']))
        q = stepper.q_cmd if stepper.q_cmd is not None else msg['q']
        link.send(q, scene=scene, ack=msg.get('seq'), reset_id=reset_id)


def scan_fixed(link: SimLink, q_hold: np.ndarray, scene: dict, reset_id: int, folder: str, timeout: float = 60.0,
               log=print) -> dict | None:
    """receiver 고정 카메라 캡처를 받는다 (seam_path --seam-path capture).

    receiver(--exp 또는 --depth-out)는 새 (시나리오, reset_id) 패킷을 받으면 몇 물리 스텝 뒤 로봇을 숨기고 고정 카메라를 찍어
    <folder>/fixed/<시나리오 이름>_r<reset_id>.npz로 쓴다. 여기서는 reset_q 없이 이 reset_id로 장면 패킷만 보내
    (receiver는 reset_id가 달라 관절 목표를 무시하고 로봇을 그대로 둔다) 그 파일이 생겨 읽힐 때까지 기다린다.
    이어서 같은 reset_id로 place_robot을 하면 receiver는 같은 에피소드로 보고 다시 찍지 않는다. 시간 초과면 None."""
    from seam_path.io import load_capture
    stem = os.path.splitext(os.path.basename(scene['scenario']))[0]
    path = os.path.join(folder, 'fixed', f'{stem}_r{reset_id}.npz')
    t_end = time.monotonic() + timeout
    t_send = 0.0
    while time.monotonic() < t_end:
        if time.monotonic() - t_send > 0.1:
            link.send(q_hold, scene=scene, reset_id=reset_id)
            t_send = time.monotonic()
        link.recv_latest(0.05)                       # 실측은 버림 (쌓이지 않게)
        if os.path.isfile(path):
            try:
                return load_capture(path)
            except Exception:                        # 아직 쓰는 중 (zip이 덜 써짐): 조금 뒤 다시
                time.sleep(0.2)
    log(f'고정 카메라 캡처를 {timeout:.0f}초 안에 받지 못함: {path} '
        '(receiver를 --exp 또는 --depth-out으로 띄웠는지, --no-fixed-cam이 아닌지, --seam-captures가 같은 폴더인지 확인)')
    return None


def joint_step(stepper: FollowerStepper, q_goal) -> np.ndarray | None:
    """역기구학 없이 관절 목표로 한 주기 (전체 사이클의 홈 ↔ 대기 위치 관절 이동). 관절 속도 제한은 FollowerStepper와 같이
    가장 큰 관절이 max_joint_step이 되도록 같은 비율로 줄인다. 다음 역기구학은 이 관절에서 시작한다.
    실측이 리밋 밖이거나 추종 오차가 max_track_error를 넘으면 FollowerStepper.step처럼 None (보내지 않음)."""
    q_goal = np.asarray(q_goal, dtype=float)
    if stepper.q_cmd is None:
        stepper.q_cmd = stepper.q_meas.copy()
    if stepper.use_measured and stepper.q_meas is not None:     # FollowerStepper.step과 같은 안전 확인 (관절 실측 기준)
        out = stepper.out_of_limits(stepper.q_meas)
        err = float(np.max(np.abs(stepper.q_cmd - stepper.q_meas)))
        if out:
            stepper.status, stepper.detail = 'out_of_limits', out
            return None
        if err > stepper.max_track_error:
            stepper.q_cmd, stepper.q_ik = stepper.q_meas.copy(), None
            stepper.status, stepper.detail = 'tracking_error', f'{err:.3f} rad'
            return None
    dq = q_goal - stepper.q_cmd
    peak = float(np.max(np.abs(dq)))
    if peak > stepper.max_step:
        dq *= stepper.max_step / peak
    stepper.q_cmd = stepper.q_cmd + dq
    stepper.q_ik = stepper.q_cmd.copy()
    stepper.status = 'joint'
    return stepper.q_cmd


def run_episode(link: SimLink, stepper: FollowerStepper, scn: dict, scenario_path: str, *, home_q: np.ndarray,
                use_scenario_pose: bool = False, sensor_seed: int = 0, reset_id: int = 1, max_time: float = 400.0,
                log=print, make_driver=None, wait_start=None, full_cycle: bool = False,
                seam_path=None, wrist=None) -> tuple[Recorder, dict, str]:
    """에피소드 하나. 반환 (기록, 모재 배치가 반영된 시나리오, 결과: done | reach | place | scan | ik_failed | timeout | stopped).

    make_driver(model, expert): 규칙 전문가 대신 토치 목표를 낼 구동기를 만든다 (policy_to_sim.py의 학습 모델).
    구동기는 step(dt, T_meas) → 전문가 step()과 같은 필드의 dict(+ 'extra': 기록에 더할 필드)와 done을 가진다.
    배치·도달 확인·시작 자세·lockstep·기록은 전문가 실행과 같다.
    wait_start(): 시작 자세에 놓은 뒤 True를 돌려줄 때까지 그 자세를 유지하며 기다린다 (공유 제어의 시작 트리거).
    'stop'을 돌려주면 시작하지 않고 결과 stopped. 구동기에 stopped가 참이면 결과도 stopped.
    full_cycle: 전체 사이클(weld_cycle.CycleDriver). 로봇을 시작 자세가 아니라 홈 자세에 놓고, 시작 트리거·접근·후퇴는
    구동기의 용접 단계 전이 모듈이 맡는다. 구동기에 on_status가 있으면 매 주기 역기구학 결과를 넘기고, 역기구학 실패로 바로 끝내지 않는다
    (용접 단계 전이 모듈이 아크를 끄고 일시정지). 구동기에 result가 있으면 그것이 결과다.
    seam_path: seam_path.runtime.SeamPathSource면 구동기를 만들기 전에 추정 경로를 이음매 경로 모듈로 계산한다
    (capture 모드는 receiver 고정 카메라 캡처를 scan_fixed로 받음, 못 받으면 결과 scan). 없으면 시나리오 icp 그대로.
    wrist: sim_errors.wrist_sensing.IsaacWristFeed면 구동기를 만들기 전에 이 에피소드 모재(배치·경로 반영)로 시작하고,
    receiver 답장의 손목 depth 알림(receiver --wrist-live)을 매 주기 넘긴다. 구동기(sensor=같은 객체)가 그 단면을 관측으로 쓴다."""
    kin = stepper.kin
    model = PartErrorModel(scn)
    T_home = kin.fk(home_q).homogeneous
    if not use_scenario_pose:
        model.set_nominal(isaac_nominal(model, T_home))
    expert = ScriptedExpert(model, T_home, np.random.default_rng(sensor_seed))
    if seam_path is not None and seam_path.active:
        name = os.path.splitext(os.path.basename(scenario_path))[0]
        cap = None
        if seam_path.mode == 'capture':
            scene0 = {'scenario': os.path.abspath(scenario_path), 's_arc': 0.0, 'T_nominal': model.scn['T_nominal'],
                      'phase': 'scan'}
            cap = scan_fixed(link, np.asarray(home_q, dtype=float), scene0, reset_id, seam_path.captures,
                             seam_path.wait, log)
            if cap is None:
                return Recorder(), model.scn, 'scan'
        from seam_path.runtime import describe
        log(describe(seam_path.apply(model, name, cap)))
    if wrist is not None:
        wrist.start(model.scn, fk=lambda q: kin.fk(q).homogeneous, seed=sensor_seed)
    driver = make_driver(model, expert) if make_driver is not None else None
    rec = Recorder()
    bad, q_seam0 = check_reach(kin, expert, home_q, stepper.accept)
    if bad:
        log(f'역기구학 도달 실패 (s, 오차): {bad}')
        return rec, model.scn, 'reach'
    scene = {'scenario': os.path.abspath(scenario_path), 's_arc': 0.0, 'T_nominal': model.scn['T_nominal'],
             'phase': expert.phase}

    msg = None
    if full_cycle and hasattr(driver, 'setup_joints'):     # 홈 ↔ 대기 위치는 관절 이동 (weld_cycle CycleDriver)
        def ik(T, seed):
            q, ok, err = kin.ik(to_se3(T), seed, iters=300)
            return q, bool(ok or err <= stepper.tol), float(err)
        why = driver.setup_joints(lambda q: kin.fk(q).homogeneous, ik, np.asarray(home_q, dtype=float), q_seam0)
        if why:
            log(why)
            return rec, model.scn, 'reach'
    if full_cycle:
        if not place_robot(link, home_q, scene, reset_id):
            log('로봇을 홈 자세에 놓지 못함 (receiver가 reset_q를 지원하는지, 실행 중인지 확인)')
            return rec, model.scn, 'place'
        stepper.q_cmd = np.array(home_q, dtype=float)
        stepper.q_ik = np.array(home_q, dtype=float)
    elif expert.weld_only:
        q_start, ok, err = kin.ik(to_se3(expert.start_pose()), q_seam0, iters=200)
        if not (ok or err <= stepper.tol):
            log(f'시작 자세 역기구학 실패 (오차 {err:.4f})')
            return rec, model.scn, 'reach'
        if not place_robot(link, q_start, scene, reset_id):
            log('로봇을 시작 자세에 놓지 못함 (receiver가 reset_q를 지원하는지, 실행 중인지 확인)')
            return rec, model.scn, 'place'
        stepper.q_cmd = q_start.copy()
        stepper.q_ik = q_start.copy()
    else:
        link.send(home_q, scene=scene)
    stepper.target = None
    if wait_start is not None and not hold_until_start(link, stepper, scene, reset_id, wait_start):
        return rec, model.scn, 'stopped'

    t_prev = None
    t_print = 0.0
    result = 'timeout'
    t_wall_end = time.monotonic() + max_time
    while time.monotonic() < t_wall_end:
        msg = link.recv_latest(1.0)
        if msg is None:
            log('\rIsaac Sim 실측 대기 중…' + ' ' * 40)
            continue
        if msg.get('reset_id', reset_id) != reset_id:
            continue
        t = float(msg['t'])
        stepper.on_measured(msg['q'], t)
        if wrist is not None:
            wrist.on_reply(msg)
        if t_prev is None:
            t_prev = t
            if not (expert.weld_only or full_cycle) and stepper.q_cmd is None:
                stepper.set_initial(msg['q'])
            continue
        dt = t - t_prev
        if dt <= 0:
            continue
        t_prev = t
        T_meas = kin.fk(stepper.q_meas).homogeneous
        if hasattr(driver, 'observe_q'):
            driver.observe_q(stepper.q_meas)
        r = expert.step(min(dt, 0.05)) if driver is None else driver.step(min(dt, 0.05), T_meas)
        stepper.on_target(to_se3(r['T_target']), t)
        q_goal = r.get('q_target')
        q = stepper.step(t) if q_goal is None else joint_step(stepper, q_goal)
        if hasattr(driver, 'on_status'):
            driver.on_status(stepper.status)
        scene.update(s_arc=r['s_arc'], phase=r['phase'])
        q_send = q if q is not None else stepper.q_cmd    # 명령을 못 내도 응답(ack)은 보냄 (잠금 단계)
        if q_send is not None:
            link.send(q_send, target=se3_to_xyzquat(to_se3(r['T_target'])).tolist(), scene=scene,
                      ack=msg.get('seq'), reset_id=reset_id)
        rec.add_expert(r, T_meas=T_meas, q_cmd=q if q is not None else np.full(kin.nq, np.nan),
                       q_meas=stepper.q_meas.copy(), status=stepper.status, t_sim=t, **r.get('extra', {}))
        if stepper.status == 'ik_failed' and not hasattr(driver, 'on_status'):
            log(f'\nIK 실패로 중단 ({stepper.detail}), 진행도 {r["s"]:.3f}')
            result = 'ik_failed'
            break
        if (driver or expert).done:
            result = getattr(driver, 'result', None) or ('done' if r['done'] else 'stopped' if getattr(driver, 'stopped', False)
                      else 'timeout')     # 모델 구동기는 시간 한도로도 멈춘다
            break
        if time.monotonic() - t_print > 0.2:
            err = np.linalg.norm(T_meas[:3, 3] - r['T_target'][:3, 3]) * 1e3
            log(f'\r{r["phase"]:<8} s {r["s"]:.3f} | 좌우 {r["e"][1] * 1e3:+5.2f} 높이 {r["e"][2] * 1e3:+5.2f} mm'
                f' | 틈새 {r["gap"] * 1e3:4.2f} mm | 추종 오차 {err:5.1f} mm | {stepper.status:<10}', end='', flush=True)
            t_print = time.monotonic()
    return rec, model.scn, result


def main():
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(encoding='utf-8')
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scenario', required=True, help='make_scenarios.py가 만든 JSON')
    ap.add_argument('--follower-urdf', required=True, help='opti3.urdf 경로')
    ap.add_argument('--follower-config', default=os.path.join(PKG, 'config', 'follower_opti3.yaml'))
    ap.add_argument('--use-scenario-pose', action='store_true', help='고정 자동 배치 대신 시나리오의 nominal_pose 사용')
    ap.add_argument('--home-q', default=HOME_Q, help='rad, receiver --initial-q와 같게 (모재 배치 기준)')
    ap.add_argument('--send', default='127.0.0.1:9870')
    ap.add_argument('--listen', default='127.0.0.1:9871')
    ap.add_argument('--sensor-seed', type=int, default=0, help='단면 센서 노이즈 난수 시드')
    ap.add_argument('--out', help='기록 파일 (.npz). 기본 outputs/scratch/episodes/<시나리오 이름>.npz')
    ap.add_argument('--full-cycle', action='store_true', help='용접 단계 전이 모듈로 전체 사이클 (weld_cycle)')
    ap.add_argument('--inject', action='append', default=[], help='--full-cycle 고장 주입, 예: seam_lost@0.5:1.0')
    ap.add_argument('--resume-after', type=float, default=1.0, help='--full-cycle 일시정지 뒤 자동 재개까지 [s] (음수면 안 함)')
    paths.add_exp_arg(ap)                  # --seam-path capture의 캡처 폴더 기본값 <실험>/depth에만 씀
    from seam_path import runtime as seam_runtime
    seam_runtime.add_args(ap, isaac=True)
    args = ap.parse_args()
    seam = seam_runtime.from_args(args)

    scn = load_scenario(args.scenario)
    stepper = build_stepper(args.follower_config, args.follower_urdf)
    stem = os.path.splitext(os.path.basename(args.scenario))[0] + ('_cycle' if args.full_cycle else '')
    out_path = args.out or str(paths.scratch_dir('episodes') / (stem + '.npz'))
    make_driver, meta = None, {}
    if args.full_cycle:
        from weld_cycle.driver import AutoInputs, make_cycle
        from weld_cycle.faults import FaultPlan
        cyc = {}

        def make_driver(m, e):
            cyc['drv'] = make_cycle(m, e, inputs=AutoInputs(None if args.resume_after < 0 else args.resume_after),
                                    faults=FaultPlan.from_specs(args.inject))
            return cyc['drv']
    link = SimLink(args.listen, args.send, stepper.kin.nq)
    print(f'시나리오 {args.scenario} (패스 {scn.get("pass_index", 0)}) → Isaac Sim {args.send}')
    rec, scn_out, result = Recorder(), scn, 'stopped'
    try:
        rec, scn_out, result = run_episode(link, stepper, scn, args.scenario,
                                           home_q=np.array([float(x) for x in args.home_q.split(',')]),
                                           use_scenario_pose=args.use_scenario_pose, sensor_seed=args.sensor_seed,
                                           reset_id=int(time.time()) % 100000, make_driver=make_driver,
                                           full_cycle=args.full_cycle, seam_path=seam)
    except KeyboardInterrupt:
        print('\n중단')
    finally:
        link.close()
        print(f'\n결과: {result}')
        if args.full_cycle and 'drv' in cyc:
            meta = {'runner': 'isaac_cycle', 'cycle': cyc['drv'].summary()}
        if len(rec):
            rec.save(out_path, scn_out, result=result, **meta)
            print(f'기록: {os.path.abspath(out_path)} ({len(rec)} 주기)')


if __name__ == '__main__':
    main()
