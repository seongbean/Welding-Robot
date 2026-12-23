#!/usr/bin/env python3
"""공유 제어 → Isaac Sim opti3: 고정한 경로 오차 보정 모델이 용접하고, 사람이 SO-102 리더로 보정을 더하며 개입 에피소드를 기록한다.

policy_to_sim.py(모델 실행기)와 같은 시나리오·배치·lockstep을 쓰고, 토치 목표만 learning/shared_control.py의
SharedDriver로 낸다: 로봇 보정 = 경로 오차 보정 모델 + (선택) 잔차 모델 + 공유 제어 보정 (이음매 좌표계).
경로 오차 보정 모델은 개입 데이터로 다시 학습하지 않는다. 잔차 모델의 정답은 기록의 shared_c(잔차 + 공유 제어 보정, 유지 오프셋 포함, 합계 한도 안)다.

사용법 (저장소 루트에서, conda activate weld. torch·pinocchio·scservo_sdk 필요)
  터미널 1: C:\\isaacsim\\python.bat sim_bridge\\isaac_opti3_receiver.py --lockstep
  터미널 2:
    set K=outputs\\experiments\\20261123-kin-4fam
    python sim_bridge\\shared_to_sim.py --policy %K%\\runs\\mlp_all\\policy.pt --base-tag base-v1 ^
        --scenarios %K%\\episodes --per-family 1 --port COM3 --exp 20261201-shared ^
        --follower-urdf C:\\workspace\\indy-ros2-jazzy\\indy_description\\urdf_files\\opti3.urdf
  리더 없이 시험: --port 대신 --mock (사인파 리더, 클러치는 키보드 c).
  리더를 다른 PC(노트북)에 꽂기: --port 대신 --leader-udp 0.0.0.0:9880, 노트북에서 sim_bridge/leader_remote.py
  (키도 노트북 창에서 누름, docs/remote-leader.md).

조작 (이 터미널에 포커스. Windows는 키 하나씩, 다른 OS는 키 + Enter)
  s = 시작 트리거 (로봇을 시작 자세에 놓은 뒤 누르면 용접 시작)   n = 이 시나리오 건너뜀
  클러치: --clutch grip(기본) = 리더 그리퍼를 쥐고 있는 동안 ON (값이 --grip-on 아래), --clutch key = c로 켜고 끔
  r = 오프셋 초기화 (사람 유지 오프셋만 --reset-time 초 동안 0으로, 잔차는 그대로)   q = 지금 에피소드 멈춤 (대기 중이면 전체 종료)
  o = 잔차 끄기/켜기 (--residual일 때. 1초 램프, 다시 누를 때까지 유지, 다음 에피소드에도 이어짐)

- 리더 매핑: 클러치 ON 순간 대비 리더 끝 변화를 이음매 좌표로 바로 읽는다 (리더 베이스 x = 진행, y = 좌우, z = 높이,
  --leader-to-seam-rpy로 돌림). 좌우·높이 = 위치 × --pos-scale, 작업각·진행각 = x·y축 회전 × --ang-scale.
  진행 방향 이동은 버린다. --gain으로 축별 권한(0~1), --limit으로 한도, 속도·위빙은 모델이 맡는다.
- 출력 (--out, 기본: --exp면 <실험>/runs/<--run>/shared, 아니면 outputs/scratch/shared/<--run>):
  <시나리오>__<시각>.npz (끝나지 않거나 멈추면 .failed.npz). 필드는 learning/shared_control.py RECORD_FIELDS.
  meta에 모델 경로·sha256·고정 이름(learning/base_policies.json), 잔차 모델, 공유 제어 보정 설정을 남긴다.
  끝나면 policy_to_sim과 같은 오차 요약(eval_isaac.json)과 개입 요약(interventions.json)을 낸다.
- --residual residual.pt: 학습한 잔차 모델(learning/train_residual.py)을 경로 오차 보정 모델 위에 켠다 (실행기
  learning/residual_policy.py, 게이트·퍼짐 축소 포함, --no-gate·--no-spread로 끔). meta에 잔차 설정·sha256·추론 시간.
- --full-cycle: 용접 단계 전이 모듈로 전체 사이클을 돈다 (weld_cycle/). 로봇은 홈 자세에서 시작하고, s = 시작 트리거(접근 →
  점화 → 용접 → 크레이터 → 후퇴 → 홈), q = 작업 중지(아크 끄고 일시정지, 일시정지에서 s = 재개, q = 후퇴),
  x = 비상정지(하드 인터록, 에피소드 끝), 시작 전 대기에서 n = 건너뜀, q = 끝내기. 대기 시간은 사이클 시간 한도에
  넣지 않는다. 클러치·r은 용접 단계에서 그대로. 기본 출력은 <실험>/runs/<--run>/shared_cycle
  (사이클 기록은 시연·용접 단계 전이 모듈 확인용, 요약은 용접 단계 행만 본다). --inject로 고장을 넣는다 (weld_cycle/faults.py).
- --sensor render: 단면 관측을 Isaac 렌더 손목 depth로 만든다 (policy_to_sim.py와 같음, receiver --wrist-live 필요).
- --operator standard | eager | lazy | random | mix:a,b | none: 사람 대신 가상 작업자(learning/virtual_operator.py)가
  개입한다 (none = 개입 없음, 경로 오차 보정 모델 + 잔차만). 리더·키보드 시작 트리거 없이 바로 시작하고, 묶음 실행이 멈추면 같은
  명령으로 이어진다 (끝난 시나리오는 건너뜀, --overwrite). 작업자 난수는 learning/shared_kinematic.py와 같은 규칙
  (시나리오 이름 + --seed)이라 같은 시나리오의 운동학 실행과 같은 작업자다. 기본 출력은 <실험>/runs/<--run>/shared_<성격>.
  키보드는 읽지 않는다 (멈춤은 Ctrl+C, 같은 명령으로 이어 돎). Isaac 잔차 폐루프 검증용 (docs/final-validation.md 5단계).
  --full-cycle과 같이 쓰면 통합 실행이 된다: 시작 트리거는 자동, 일시정지 뒤 --resume-after초(기본 1)에 자동 재개,
  가상 작업자는 용접 단계에서만 개입한다. 용접 단계 전이 모듈 입력도 자동뿐이다 (여러 줄을 붙여 넣으면 남은 글자가 키로 들어가 q·x가
  눌리던 문제를 피함). 기본 출력은 shared_cycle_<성격>.
- --cam-bias 좌우,높이,작업각,진행각 [mm, mm, deg, deg]: 손목 카메라 외부 보정 오차를 모든 시나리오에 같게 넣는다
  (shared_kinematic.py와 같음, 계산 단면과 렌더 단면 모두). --pick N: 시편군마다 N개를 강도 비율대로 고르게 (shared_kinematic과 같은 순서).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import threading
import time

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(REPO, 'weld_teleop')
HERE = os.path.dirname(os.path.abspath(__file__))
for p in (REPO, PKG, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from common import paths  # noqa: E402
from learning.base_policy import identify  # noqa: E402
from learning.features import load_episode  # noqa: E402
from learning.residual_policy import timing_summary  # noqa: E402
from learning.shared_control import HumanCorrection, SharedDriver, intervention_stats  # noqa: E402
from policy_to_sim import HOME_Q, build_report, load_policy, print_report, select, sensor_seed  # noqa: E402
from sim_errors.part_errors import cam_bias, save_scenario, set_cam_bias  # noqa: E402
from weld_cycle.driver import AutoInputs, KeyInputs, make_cycle  # noqa: E402
from weld_cycle.faults import FaultPlan  # noqa: E402


def floats(s: str, n: int | None = None) -> list[float]:
    v = [float(x) for x in s.split(',')]
    if n is not None and len(v) == 1:
        v = v * n
    if n is not None and len(v) != n:
        raise argparse.ArgumentTypeError(f'값 {n}개 필요: {s}')
    return v


class Keys:
    """키 입력 스레드. Windows는 msvcrt로 키 하나씩, 다른 OS는 줄 단위(각 글자를 키로)."""

    def __init__(self):
        self.lock = threading.Lock()
        self.pending: list[str] = []
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            import msvcrt
        except ImportError:
            msvcrt = None
        if msvcrt is not None:
            while True:
                ch = msvcrt.getwch()
                self.push(ch.lower())
        else:
            try:
                for line in sys.stdin:
                    for ch in line.strip().lower():
                        self.push(ch)
            except (OSError, ValueError):      # 입력이 없는 실행 (시험 등)
                pass

    def push(self, ch: str) -> None:
        with self.lock:
            self.pending.append(ch)

    def take(self, ch: str) -> bool:
        """ch가 눌렸으면 하나 꺼내고 True."""
        with self.lock:
            if ch in self.pending:
                self.pending.remove(ch)
                return True
        return False

    def clear(self) -> None:
        with self.lock:
            self.pending.clear()


class NoKeys:
    """키를 읽지 않는 자리 (--operator 묶음)."""

    def take(self, ch: str) -> bool:
        return False

    def clear(self) -> None:
        pass

    def push(self, ch: str) -> None:
        pass


class Leader:
    """리더 읽기 스레드: 관절 → 정기구학 포즈(4x4)와 그리퍼 값. 최근 stale초 안에 읽은 값만 돌려준다."""

    def __init__(self, driver, kin, rate: float = 100.0, stale: float = 0.2):
        self.driver, self.kin = driver, kin
        self.rate, self.stale = rate, stale
        self.lock = threading.Lock()
        self.T, self.aux, self.q, self.t = None, None, None, -1e9
        self.stop = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        while not self.stop:
            try:
                q, aux = self.driver.read()
                T = self.kin.fk(np.asarray(q, dtype=float)).homogeneous
                with self.lock:
                    self.T, self.aux, self.q, self.t = T, aux, np.asarray(q, dtype=float), time.monotonic()
            except (IOError, KeyError, RuntimeError):
                pass
            time.sleep(1.0 / self.rate)

    def latest(self):
        with self.lock:
            if time.monotonic() - self.t > self.stale:
                return None, None
            return self.T.copy(), self.aux

    def close(self):
        self.stop = True
        self.thread.join(1.0)
        self.driver.close()


class Clutch:
    """클러치 판단. grip: 그리퍼 값이 on 아래로 내려가면 ON, off 위로 올라가면 OFF (히스테리시스). key: c 토글."""

    def __init__(self, source: str, keys: Keys, on: float = 0.2, off: float = 0.3):
        self.source, self.keys, self.on, self.off = source, keys, on, off
        self.state = False

    def update(self, aux: float | None) -> bool:
        if self.source == 'key':
            if self.keys.take('c'):
                self.state = not self.state
        elif aux is None:
            self.state = False                     # 리더가 끊기면 놓은 것으로 본다
        elif self.state:
            self.state = aux < self.off
        else:
            self.state = aux < self.on
        return self.state


def build_leader(args):
    from weld_teleop.kinematics import ChainKinematics, se3_from_xyz_rpy
    from weld_teleop.leader_drivers import FeetechDriver, MockDriver
    from weld_teleop.teleop_loop import ros_params
    st = ros_params(args.leader_config, 'leader_state_node')
    fk = ros_params(args.leader_config, 'leader_fk_node')
    kin = ChainKinematics(args.leader_urdf, list(fk['joint_names']), fk['ee_frame'],
                          se3_from_xyz_rpy(fk['tool_xyz'], fk['tool_rpy']))
    aux_id = int(st['aux_servo_id'])
    if args.mock:
        driver = MockDriver(len(st['joint_names']), amplitude=args.mock_amp, has_aux=aux_id >= 0)
    elif args.leader_udp:
        from leader_remote import NetDriver
        driver = NetDriver(args.leader_udp, len(st['joint_names']), log=lambda m: print(m, flush=True))
        print(f'원격 리더 기다리는 중: UDP {driver.bound[0]}:{driver.bound[1]} '
              f'(노트북에서 python sim_bridge\\leader_remote.py --port COMx --to <이 PC IP>:{driver.bound[1]})')
    else:
        driver = FeetechDriver(args.port, int(st['baudrate']), list(st['servo_ids']), list(st['offsets']),
                               list(st['signs']), aux_id=aux_id if aux_id >= 0 else None,
                               aux_range=tuple(st['aux_range']))
    return Leader(driver, kin)


def human_from_args(args) -> HumanCorrection:
    return HumanCorrection(pos_scale=args.pos_scale, ang_scale=args.ang_scale, gain=args.gain,
                           limit=args.limit_mm[:2] + args.limit_deg[:2], reset_time=args.reset_time,
                           leader_to_seam_rpy=args.leader_to_seam_rpy)


def summarize_interventions(out: str) -> dict:
    rows = []
    for name in sorted(os.listdir(out)):
        if not name.endswith('.npz'):
            continue
        rec, _, meta = load_episode(os.path.join(out, name))
        if 'human_c' not in rec:
            continue
        rows.append({'file': name, 'result': meta.get('result'), 'policy_tag': meta.get('policy_tag'),
                     **intervention_stats(rec)})
    res = {'n': len(rows), 'episodes': rows}
    with open(os.path.join(out, 'interventions.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    return res


def idle_skip(cyc: dict, keys, state: dict) -> bool:
    """--full-cycle 작업자 시험: 시작 전 대기(idle)에서 n = 이 시나리오 건너뜀, q = 남은 시나리오도 끝냄 (결과 stopped).
    사이클이 시작된 뒤의 q는 용접 단계 전이 모듈의 작업 중지라 여기서 읽지 않는다."""
    drv = cyc.get('drv')
    if drv is None or drv.sm.phase != 'idle' or drv.sm.cycles:
        return False
    if keys.take('q'):
        state['quit'] = True
        return True
    return bool(keys.take('n'))


def leader_name(args) -> str:
    return (f'virtual:{args.operator}' if args.operator is not None else 'mock' if args.mock
            else f'udp:{args.leader_udp}' if args.leader_udp else args.port)


def op_seed(name: str, seed: int) -> int:
    """가상 작업자 난수 시드: learning/shared_kinematic.py와 같은 규칙 (같은 시나리오 = 같은 작업자)."""
    from learning.shared_kinematic import name_seed
    return name_seed(name, seed + 1)


def make_operator(args, name: str, human: HumanCorrection):
    """--operator → 이 에피소드의 human_input (VirtualOperator 또는 NoOperator)."""
    from learning.virtual_operator import NoOperator, VirtualOperator, make_style
    if args.operator == 'none':
        return NoOperator()
    rng = np.random.default_rng(op_seed(name, args.seed))
    return VirtualOperator(make_style(args.operator, rng), human, rng)


def finished(out: str, name: str) -> bool:
    """이 시나리오의 끝난 기록(<이름>__<시각>.npz, .failed.npz 아님)이 out에 있나."""
    return any(not f.endswith('.failed.npz') for f in glob.glob(os.path.join(glob.escape(out), name + '__*.npz')))


def main(argv=None):
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(encoding='utf-8')
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--policy', required=True, help="경로 오차 보정 모델 policy.pt 경로 (또는 규칙 기준선 'rule')")
    ap.add_argument('--base-tag', help='고정한 경로 오차 보정 모델 이름 (예: base-v1). 주면 sha256이 learning/base_policies.json과 '
                                       '같아야 시작한다')
    ap.add_argument('--scenarios', help='시나리오 *.json 또는 에피소드 *.npz 폴더')
    ap.add_argument('--split', default='test')
    ap.add_argument('--only')
    ap.add_argument('--per-family', type=int)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--run', help='결과 폴더 이름 (기본: --base-tag 또는 모델 폴더 이름)')
    ap.add_argument('--out', help='출력 폴더 (기본: --exp면 <실험>/runs/<run>/shared, 아니면 outputs/scratch/shared/<run>)')
    ap.add_argument('--port', help='리더 시리얼 포트 (예: COM3)')
    ap.add_argument('--mock', action='store_true', help='리더 없이 사인파 입력')
    ap.add_argument('--mock-amp', type=float, default=0.05)
    ap.add_argument('--leader-udp', metavar='주소:포트',
                    help='리더를 다른 PC에서 받음 (예: 0.0.0.0:9880). 그 PC에서 sim_bridge/leader_remote.py로 보내고, '
                         '키도 그 창에서 누른다 (docs/remote-leader.md)')
    ap.add_argument('--leader-urdf', default=os.path.join(PKG, 'urdf', 'so102.urdf'))
    ap.add_argument('--leader-config', default=os.path.join(PKG, 'config', 'leader_so101_7axis.yaml'))
    ap.add_argument('--clutch', choices=('grip', 'key'), default='grip',
                    help='grip = 리더 그리퍼를 쥐는 동안 ON, key = c 키로 켜고 끔 (--mock이면 key)')
    ap.add_argument('--grip-on', type=float, default=0.2, help='그리퍼 값(0 닫힘~1 열림)이 이 아래면 클러치 ON')
    ap.add_argument('--grip-off', type=float, default=0.3, help='클러치 ON에서 이 위로 올라가면 OFF')
    ap.add_argument('--pos-scale', type=float, default=0.1, help='리더 이동 → 좌우·높이 보정 축척')
    ap.add_argument('--ang-scale', type=float, default=0.25, help='리더 회전 → 작업각·진행각 보정 축척')
    ap.add_argument('--gain', type=lambda s: floats(s, 4), default=[1.0] * 4,
                    help='축별 사람 권한 좌우,높이,작업각,진행각 (0~1, 값 하나면 모두)')
    ap.add_argument('--limit-mm', type=lambda s: floats(s, 2), default=[5.0, 5.0], help='좌우,높이 한도 [mm]')
    ap.add_argument('--limit-deg', type=lambda s: floats(s, 2), default=[10.0, 10.0], help='작업각,진행각 한도 [deg]')
    ap.add_argument('--reset-time', type=float, default=1.0, help='오프셋 초기화에 걸리는 시간 [s]')
    ap.add_argument('--leader-to-seam-rpy', type=lambda s: floats(s, 3), default=[0.0, 0.0, 0.0],
                    help='리더 베이스 → 이음매 좌표 회전 [rad] (x 진행, y 좌우, z 높이)')
    ap.add_argument('--follower-urdf', required=True, help='opti3.urdf 경로')
    ap.add_argument('--follower-config', default=os.path.join(PKG, 'config', 'follower_opti3.yaml'))
    ap.add_argument('--home-q', default=HOME_Q)
    ap.add_argument('--send', default='127.0.0.1:9870')
    ap.add_argument('--listen', default='127.0.0.1:9871')
    ap.add_argument('--max-time', type=float, default=900.0, help='에피소드 하나의 최대 실제 시간 [s]')
    ap.add_argument('--residual', help='잔차 모델 residual.pt (learning/train_residual.py)')
    ap.add_argument('--no-gate', action='store_true', help='잔차 게이트를 쓰지 않음 (늘 켬)')
    ap.add_argument('--no-spread', action='store_true', help='Diffusion 퍼짐 축소를 쓰지 않음')
    ap.add_argument('--residual-off', type=float, default=0.0,
                    help='오프셋 초기화 뒤 잔차도 끄는 시간 [s] (기본 0 = 초기화는 사람 몫만, 3 = 예전 규칙)')
    ap.add_argument('--residual-device', default='auto', help='잔차 모델을 돌릴 장치 (auto = CUDA 있으면 GPU, cpu, cuda)')
    ap.add_argument('--policy-device', default='auto', help='경로 오차 보정 모델을 돌릴 장치 (auto = CUDA 있으면 GPU, cpu, cuda)')
    ap.add_argument('--full-cycle', action='store_true', help='용접 단계 전이 모듈로 전체 사이클 (weld_cycle)')
    ap.add_argument('--inject', action='append', default=[], help='--full-cycle 고장 주입, 예: seam_lost@0.5:1.0')
    ap.add_argument('--operator', help='사람 대신 가상 작업자: standard | eager | lazy | random | mix:a,b | none '
                                       '(리더·시작 키 없이 묶음 실행, learning/virtual_operator.py)')
    ap.add_argument('--seed', type=int, default=0, help='--operator 작업자 난수 시드 (시나리오 이름과 섞음, shared_kinematic과 같음)')
    ap.add_argument('--cam-bias', type=lambda s: floats(s, 4), metavar='좌우,높이,작업각,진행각',
                    help='손목 카메라 외부 보정 오차 [mm, mm, deg, deg]를 모든 시나리오에 같게 (shared_kinematic과 같음)')
    ap.add_argument('--pick', type=int, help='시편군마다 N개를 강도 비율대로 고르게 (shared_kinematic --pick과 같은 순서)')
    ap.add_argument('--overwrite', action='store_true', help='--operator 묶음에서 이미 끝난 시나리오도 다시 돈다')
    ap.add_argument('--resume-after', type=float, default=1.0,
                    help='--operator --full-cycle: 일시정지 뒤 자동 재개까지 [s] (음수면 자동 재개 안 함, 일시정지로 끝남)')
    from seam_path import runtime as seam_runtime
    seam_runtime.add_args(ap, isaac=True)
    from sim_errors import wrist_sensing
    wrist_sensing.add_args(ap, kinds=('computed', 'render'))
    paths.add_exp_arg(ap)
    args = ap.parse_args(argv)
    seam = seam_runtime.from_args(args)
    wrist = wrist_sensing.from_args(args, log=lambda m: print(m, flush=True))
    virtual = args.operator is not None
    if virtual:
        if args.operator != 'none':
            from learning.virtual_operator import make_style
            try:
                make_style(args.operator, np.random.default_rng(0))       # 이름 확인
            except ValueError as e:
                ap.error(str(e))
        args.clutch = 'virtual'
    elif sum(map(bool, (args.mock, args.port, args.leader_udp))) != 1:
        ap.error('--port, --leader-udp, --mock 중 하나가 필요합니다 (사람 없이 돌리려면 --operator)')
    if not args.scenarios:
        ap.error('--scenarios가 필요합니다')
    if args.mock:
        args.clutch = 'key'
    try:
        tag, digest = identify(args.policy, args.base_tag)
    except ValueError as e:
        sys.exit(f'경로 오차 보정 모델 확인 실패: {e}')
    if not tag and os.path.isfile(args.policy):
        print(f'주의: {args.policy}는 고정한 경로 오차 보정 모델 목록에 없음 (sha256 {digest[:12]}…). 기록에는 해시를 남긴다.')
    run = args.run or tag or os.path.basename(os.path.dirname(os.path.abspath(args.policy))) or 'policy'
    op_tag = args.operator.replace(':', '-').replace(',', '-') if virtual else ''
    sub = ('shared_cycle' + (f'_{op_tag}' if virtual else '') if args.full_cycle else
           f'shared_{op_tag}' if virtual else 'shared')
    out = args.out or str(paths.exp_dir(args.exp, 'runs') / run / sub if args.exp
                          else paths.scratch_dir(sub, run))
    os.makedirs(out, exist_ok=True)
    todo = select(args.scenarios, args.split, args.only, args.per_family, args.limit)
    if args.pick:
        from learning.shared_kinematic import pick_spread
        todo = pick_spread(todo, args.pick)
    for _, scn in todo:
        if args.cam_bias is not None:
            set_cam_bias(scn, args.cam_bias)
    n_all = len(todo)
    if virtual and not args.overwrite:
        todo = [(name, scn) for name, scn in todo if not finished(out, name)]
    print(f'시나리오 {n_all}개 (나눔 {args.split})' + (f', 새로 돌릴 것 {len(todo)}개, 작업자 {args.operator}' if virtual else '')
          + (f', 카메라 보정 오차 {args.cam_bias}' if args.cam_bias is not None else '') + f' → {os.path.abspath(out)}')
    human_cfg = human_from_args(args).config()
    paths.record_stage(args.exp, 'shared_to_sim', policy=args.policy, policy_sha256=digest, policy_tag=tag,
                       scenarios=args.scenarios, split=args.split, only=args.only, per_family=args.per_family,
                       limit=args.limit, out=out, leader=leader_name(args), clutch=args.clutch,
                       operator=args.operator, seed=args.seed if virtual else None, cam_bias=args.cam_bias, pick=args.pick,
                       human=human_cfg, follower_urdf=args.follower_urdf,
                       follower_config_sha256=paths.file_sha256(args.follower_config), n=len(todo),
                       full_cycle=args.full_cycle, inject=args.inject, residual=args.residual,
                       resume_after=args.resume_after if virtual and args.full_cycle else None,
                       sensor=wrist.config() if wrist else 'computed',
                       residual_sha256=paths.file_sha256(args.residual) if args.residual else None,
                       seam_path=seam.config() if seam else 'scenario', policy_device=args.policy_device,
                       residual_device=args.residual_device if args.residual else None)
    if not todo:
        return 0

    from expert_to_sim import SimLink, build_stepper, run_episode
    policy = load_policy(args.policy, args.policy_device)
    residual = None
    if args.residual:
        from learning.residual_policy import ResidualPolicy
        residual = ResidualPolicy(args.residual, gate=not args.no_gate, spread=not args.no_spread,
                                  device=args.residual_device)
    print(f'모델 장치: {getattr(policy, "device", "규칙 (torch 없음)")}'
          + (f', 잔차 장치: {residual.device}' if residual else ''))
    stepper = build_stepper(args.follower_config, args.follower_urdf)
    link = SimLink(args.listen, args.send, stepper.kin.nq)
    # 가상 작업자 묶음은 키보드를 읽지 않는다: 붙여 넣은 다음 명령 글자(q 등)를 키로 먹어 에피소드를 멈추고 명령을 지웠다 (Ctrl+C로 멈춤)
    keys = NoKeys() if virtual else Keys()
    leader = None if virtual else build_leader(args)
    clutch = None if virtual else Clutch(args.clutch, keys, args.grip_on, args.grip_off)
    home = np.array([float(x) for x in args.home_q.split(',')])
    net = getattr(leader.driver, 'take_stats', None) if leader is not None else None
    tee = None
    if net is not None:
        leader.driver.keys = keys          # 노트북 창에서 누른 키도 이 실행기 키로 (콘솔 키도 그대로)
        from leader_remote import TeeStdout
        sys.stdout = tee = TeeStdout(sys.stdout, leader.driver)   # 이 콘솔 글(준비됨·결과·상태 줄)을 노트북 창에도
    base_id = int(time.time()) % 100000 * 1000
    scn_dir = os.path.join(out, 'scenarios')
    os.makedirs(scn_dir, exist_ok=True)
    quit_all = False
    res_switch = {'on': True}       # 작업자 잔차 스위치 (o 키), 에피소드를 넘어 유지
    try:
        for k, (name, scn) in enumerate(todo, 1):
            scn_path = os.path.join(scn_dir, name + '.json')
            save_scenario(scn, scn_path)
            seed = sensor_seed(name)
            human = human_from_args(args)
            op = make_operator(args, name, human) if virtual else None
            state = {'skip': False}
            if net is not None:
                net()                      # 원격 리더 통신 통계를 이 에피소드부터 다시 센다
            print(f'\n[{k}/{len(todo)}] {name}: ' + ('홈 자세에 놓는 중…' if args.full_cycle else '시작 자세로 옮기는 중…'))

            def wait_start(state=state):
                if keys.take('q'):
                    state['quit'] = True
                    return 'stop'
                if keys.take('n'):
                    state['skip'] = True
                    return 'stop'
                if not state.get('prompted'):
                    keys.clear()
                    print('  준비됨: s = 시작, n = 건너뜀, q = 종료', flush=True)
                    state['prompted'] = True
                return keys.take('s')

            def human_input():
                T, aux = leader.latest()
                return T, clutch.update(aux), keys.take('r'), aux

            def residual_enabled():
                if keys.take('o'):
                    res_switch['on'] = not res_switch['on']
                    print(f'\n  잔차 {"켬" if res_switch["on"] else "끔"} (o로 다시 바꿈)', flush=True)
                return res_switch['on']

            def log(msg, **kw):
                if msg.startswith('\r') and kw.get('end') == '':
                    h = human.applied
                    on = op.clutch if op is not None and hasattr(op, 'clutch') else bool(clutch and clutch.state)
                    msg = (msg[:msg.rfind('|')] + f'| 클러치 {"ON " if on else "OFF"} 사람 좌우 {h[0]:+4.1f} '
                           f'높이 {h[1]:+4.1f} mm 각 {h[2]:+4.1f}/{h[3]:+4.1f}°' + (' 초기화' if human.resetting else '')
                           + ('' if residual is None or res_switch['on'] else ' 잔차 OFF'))
                print(msg, **kw)

            t1 = time.time()
            if residual is not None:
                residual.timings.clear()
            cyc = {}
            if args.full_cycle:
                keys.clear()

                def make_driver(m, e, seed=seed, human=human, cyc=cyc, op=op):
                    cyc['drv'] = make_cycle(
                        m, e, weld_factory=lambda m2, e2: SharedDriver(
                            policy, m2, e2, human, op if virtual else human_input, residual=residual, sensor_seed=seed,
                            residual_off_s=args.residual_off, sensor=wrist,
                            residual_enabled=residual_enabled if residual is not None and not virtual else None),
                        inputs=(AutoInputs(None if args.resume_after < 0 else args.resume_after) if virtual
                                else KeyInputs(keys, idle_extra='n = 건너뜀, q = 끝내기')),
                        faults=FaultPlan.from_specs(args.inject),
                        stop_requested=None if virtual else (lambda state=state, cyc=cyc: idle_skip(cyc, keys, state)))
                    return cyc['drv']
                start = None
            elif virtual:
                def make_driver(m, e, seed=seed, human=human, op=op):
                    return SharedDriver(policy, m, e, human, op, residual=residual, sensor_seed=seed,
                                        stop_requested=lambda: keys.take('q'), residual_off_s=args.residual_off,
                                        sensor=wrist)
                start = None
            else:
                def make_driver(m, e, seed=seed, human=human):
                    return SharedDriver(policy, m, e, human, human_input, residual=residual, sensor_seed=seed,
                                        stop_requested=lambda: keys.take('q'), residual_off_s=args.residual_off,
                                        sensor=wrist,
                                        residual_enabled=residual_enabled if residual is not None else None)
                start = wait_start
            rec, scn_out, result = run_episode(
                link, stepper, scn, scn_path, home_q=home, sensor_seed=seed, reset_id=base_id + k,
                max_time=args.max_time, log=log, wait_start=start, make_driver=make_driver,
                full_cycle=args.full_cycle, seam_path=seam, wrist=wrist)
            if state.get('quit'):
                quit_all = True
            print(f'\n  결과 {result}, {len(rec)} 주기, {time.time() - t1:.0f} s')
            ns = net() if net is not None else None
            if ns is not None:
                print(f'  원격 리더: 받음 {ns["rx"]}, 잃음 {ns["lost"]} ({(ns["loss"] or 0) * 100:.1f}%), '
                      f'도착 간격 p99 {ns["gap_p99_ms"]} ms · 최대 {ns["gap_max_ms"]} ms, 서보 읽기 실패 {ns["read_err"]}, '
                      f'키 {ns["keys"]}')
            if len(rec) and result not in ('reach', 'place', 'scan'):
                stamp = time.strftime('%Y%m%d-%H%M%S')
                path = os.path.join(out, f'{name}__{stamp}' + ('.npz' if result == 'done' else '.failed.npz'))
                extra = ({'runner': 'isaac_shared_cycle', 'cycle': cyc['drv'].summary()} if 'drv' in cyc
                         else {'runner': 'isaac_shared'})
                rec.save(path, scn_out, result=result, policy=args.policy,
                         policy_sha256=digest, policy_tag=tag,
                         residual=residual.config() if residual is not None else None,
                         residual_sha256=paths.file_sha256(args.residual) if args.residual else None,
                         residual_timing=timing_summary(residual.timings) if residual is not None else None,
                         residual_off_s=args.residual_off,
                         sensor_seed=seed, sensor=wrist.summary() if wrist else 'computed',
                         leader=leader_name(args), clutch_source=args.clutch, human=human_cfg,
                         leader_net=ns,
                         operator=op.config() if op is not None else None, operator_spec=args.operator,
                         op_seed=op_seed(name, args.seed) if virtual else None, cam_bias=cam_bias(scn_out).tolist(),
                         **extra)
                st = intervention_stats(rec.arrays())
                print(f'  기록 {path}: 클러치 {st["n_clutch"]}회 (시간 {st["clutch_frac"] * 100:.0f}%), '
                      f'초기화 {st["n_reset"]}회, 공유 제어 보정 구간 {st["human_frac"] * 100:.0f}%')
            if quit_all:
                break
    except KeyboardInterrupt:
        print('\n중단')
    finally:
        link.close()
        if tee is not None and sys.stdout is tee:
            sys.stdout = tee.stream
        if leader is not None:
            leader.close()

    print_report(build_report(out, args.policy))
    res = summarize_interventions(out)
    print(f'개입 요약: {os.path.join(os.path.abspath(out), "interventions.json")} ({res["n"]}개)')
    return 0


if __name__ == '__main__':
    sys.exit(main() or 0)
