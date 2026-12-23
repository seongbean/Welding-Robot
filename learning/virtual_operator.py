"""가상 작업자: 실제 이음매 대비 토치 어긋남(특권 정보)을 보고 리더 암을 움직여 공유 제어 보정을 낸다 (numpy만 사용).

docs/residual-imitation.md "데이터 부족 대응: 시뮬레이션 합성 개입"의 구현이다. SharedDriver의 human_input 자리에 들어가므로
가상 작업자가 낸 리더 포즈·클러치·초기화 버튼은 실제 리더와 똑같이 HumanCorrection(클러치·유지 오프셋·초기화·
축척·한도·변화율)을 거치고, 기록 형식도 같다. 잔차 모델 학습용 합성 개입 에피소드를 만드는 데 쓴다
(learning/shared_kinematic.py).

사람 모형 (간헐 제어: 보고 → 한 번 움직이고 → 결과가 보일 때까지 기다림)
- 보는 것: SharedDriver가 넘기는 err = 지금 토치에 걸린 보정 − 정답 보정 [좌우 mm, 높이 mm, 작업각 deg, 진행각 deg].
  Isaac 화면에서 토치와 실제 이음매를 보는 것에 해당한다. 반응 지연(delay_s)만큼 늦게, 그 앞 perceive_s초 평균으로
  본다 (순간 흔들림은 못 알아보고 이어지는 어긋남만 알아봄).
- 감지 문턱(deadband): 어느 축이든 본 어긋남이 문턱을 넘으면 클러치를 쥐고, 넘은 축만 −gain × 어긋남만큼
  리더를 옮긴다(축척으로 나눠 리더 이동량으로 바꿈). 움직임은 시간 상수 tau_s의 1차 응답이다.
- 움직임이 끝나면(2.5 tau) 지연만큼 기다려 결과를 보고, 아직 문턱 밖이면 한 번 더 움직인다 (클러치 한 번에 max_moves번).
- 놓는 버릇(release): quick = 고친 뒤 바로 놓음, hold = hold_s초 더 쥐고 있음 (그동안 손떨림이 보정에 들어감).
- 초기화 버릇(reset): cause = 어긋남이 문턱을 넘었는데 자기 유지 오프셋을 빼면 문턱 안이면(원인이 지나 오프셋이
  오히려 어긋남을 만듦) 클러치 대신 초기화 버튼을 누름, never = 초기화하지 않고 클러치로만 고침.
- 손떨림: 리더 위치·회전에 시간 상관 잡음(상관 시간 0.3 s, 표준편차 tremor_mm, tremor_deg). 축척 0.1을 거치면
  토치 보정 잡음이 된다.
- 한도를 안다: 유지 오프셋 + 이번 보정이 공유 제어 보정 한도를 넘지 않게 목표를 자른다.

성격 묶음(STYLES): standard(첫 잔차 실험의 작업자 한 명), eager(일찍·크게·오래 쥠·초기화 안 함),
lazy(늦게·작게·바로 놓음). random은 설계 문서의 범위에서 에피소드마다 뽑고, mix:a,b는 에피소드마다 a·b 중 하나.
"""
from __future__ import annotations

import collections
import dataclasses
import math

import numpy as np

from sim_errors.part_errors import DEG, MM, rotvec_to_R

from .shared_control import HumanCorrection

IDLE, MOVE, WAIT, HOLD, RESET_WAIT = range(5)
STATE_NAMES = ('idle', 'move', 'wait', 'hold', 'reset_wait')

# 기록에 더하는 필드 (SharedDriver가 human_input.record()로 받아 매 주기 남김)
OPERATOR_FIELDS = {
    'op_state': '가상 작업자 상태 0 = 지켜봄, 1 = 움직임, 2 = 결과 기다림, 3 = 더 쥐고 있음, 4 = 초기화 뒤 기다림',
    'op_err': '이 주기의 실제 어긋남 = 토치 보정 − 정답 [mm, mm, deg, deg] (특권 정보)',
    'op_err_seen': '가상 작업자가 지금 보는 어긋남 (지연·평균), 아직 못 보면 nan',
}


@dataclasses.dataclass
class OperatorStyle:
    """가상 작업자 성격. 범위는 docs/residual-imitation.md "가상 작업자" 표."""
    name: str = 'standard'
    deadband_mm: float = 0.3        # 좌우·높이 감지 문턱
    deadband_deg: float = 0.7       # 작업각·진행각 감지 문턱
    delay_s: float = 0.5            # 반응 지연 (보는 것이 이만큼 늦음)
    perceive_s: float = 0.5         # 어긋남을 이 시간 평균으로 봄
    gain: float = 0.9               # 한 번 움직일 때 고치는 비율 (1 넘으면 지나치게 고침)
    tau_s: float = 0.6              # 리더 움직임 시간 상수
    tremor_mm: float = 1.0          # 리더 위치 손떨림 표준편차
    tremor_deg: float = 0.5         # 리더 회전 손떨림 표준편차
    release: str = 'quick'          # quick | hold
    hold_s: float = 2.0             # hold일 때 고친 뒤 더 쥐는 시간
    reset: str = 'cause'            # cause | never
    axes: tuple = (1, 1, 1, 1)      # 고치는 축 (좌우, 높이, 작업각, 진행각)
    max_moves: int = 4              # 클러치 한 번에 움직이는 최대 횟수

    def __post_init__(self):
        if self.release not in ('quick', 'hold'):
            raise ValueError(f'release는 quick 또는 hold: {self.release}')
        if self.reset not in ('cause', 'never'):
            raise ValueError(f'reset은 cause 또는 never: {self.reset}')
        self.axes = tuple(int(bool(a)) for a in self.axes)

    def config(self) -> dict:
        return dataclasses.asdict(self)


STYLES = {
    'standard': OperatorStyle(),
    'eager': OperatorStyle(name='eager', deadband_mm=0.2, deadband_deg=0.5, delay_s=0.3, gain=1.1, tau_s=0.3,
                           tremor_mm=1.5, tremor_deg=1.5, release='hold', hold_s=2.5, reset='never'),
    'lazy': OperatorStyle(name='lazy', deadband_mm=0.5, deadband_deg=1.5, delay_s=1.0, gain=0.7, tau_s=1.2,
                          tremor_mm=0.5, tremor_deg=0.5, release='quick', reset='cause'),
}

# random 성격의 범위 (설계 문서 표)
RANGES = {'deadband_mm': (0.2, 0.5), 'deadband_deg': (0.5, 1.5), 'delay_s': (0.3, 1.0), 'gain': (0.6, 1.2),
          'tau_s': (0.3, 1.5), 'tremor_mm': (0.5, 2.0), 'tremor_deg': (0.5, 2.0), 'hold_s': (1.0, 3.0)}


def make_style(spec: str, rng: np.random.Generator) -> OperatorStyle:
    """성격 이름 → OperatorStyle. standard | eager | lazy | random | mix:<이름>,<이름>,..."""
    if spec in STYLES:
        return dataclasses.replace(STYLES[spec])
    if spec == 'random':
        kw = {k: float(rng.uniform(*r)) for k, r in RANGES.items()}
        return OperatorStyle(name='random', release=('quick', 'hold')[int(rng.integers(2))],
                             reset=('cause', 'never')[int(rng.integers(2))], **kw)
    if spec.startswith('mix:'):
        names = [n for n in spec[4:].split(',') if n]
        if not names:
            raise ValueError(f'mix: 뒤에 성격 이름이 필요함: {spec}')
        return make_style(names[int(rng.integers(len(names)))], rng)
    raise ValueError(f'알 수 없는 작업자 성격: {spec} (가능: {", ".join(STYLES)}, random, mix:a,b)')


class VirtualOperator:
    """SharedDriver의 human_input. 매 주기 문맥(ctx)을 받아 (리더 포즈 4x4, 클러치, 초기화 버튼, None)을 낸다.

    human: 같은 에피소드의 HumanCorrection (축척·축별 권한·한도·리더 → 이음매 회전을 읽어 리더 이동량을 정함).
    rng: 손떨림 난수."""

    wants_context = True

    def __init__(self, style: OperatorStyle, human: HumanCorrection, rng: np.random.Generator | None = None,
                 T_home: np.ndarray | None = None):
        self.style = style
        self.hc = human
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.T_home = np.eye(4) if T_home is None else np.asarray(T_home, dtype=float)
        self.scale = np.array([human.pos_scale, human.pos_scale, human.ang_scale, human.ang_scale]) * human.gain
        self.mask = np.array(style.axes, bool) & (self.scale > 0)
        self.thr = np.array([style.deadband_mm, style.deadband_mm, style.deadband_deg, style.deadband_deg])
        self.q = np.zeros(4)            # 의도한 리더 이동 (이음매 좌표 y, z mm, x·y축 회전 deg)
        self.q_goal = np.zeros(4)
        self.q_anchor = np.zeros(4)     # 클러치를 쥔 순간의 의도 위치
        self.noise = np.zeros(4)
        self.hist: collections.deque = collections.deque()
        self.state = IDLE
        self.clutch = False
        self.until = 0.0
        self.moves = 0
        self.err = np.full(4, np.nan)
        self.seen = np.full(4, np.nan)

    def config(self) -> dict:
        return self.style.config()

    def _tremor(self, dt: float) -> None:
        a = math.exp(-dt / 0.3)
        sig = np.array([self.style.tremor_mm, self.style.tremor_mm, self.style.tremor_deg, self.style.tremor_deg])
        self.noise = a * self.noise + math.sqrt(1 - a * a) * sig * self.rng.standard_normal(4)

    def leader_pose(self) -> np.ndarray:
        """의도 위치 + 손떨림 → 리더 끝 포즈. HumanCorrection이 R_ls로 이음매 좌표에 돌려 읽으면 같은 이동이 된다."""
        q = self.q + self.noise
        R_ls = self.hc.R_ls
        T = self.T_home.copy()
        T[:3, 3] = self.T_home[:3, 3] + R_ls.T @ np.array([0.0, q[0], q[1]]) * MM
        T[:3, :3] = R_ls.T @ rotvec_to_R([q[2] * DEG, q[3] * DEG, 0.0]) @ R_ls @ self.T_home[:3, :3]
        return T

    def _start_move(self, t: float, seen: np.ndarray, over: np.ndarray, held: np.ndarray) -> None:
        """넘은 축만 −gain × 본 어긋남만큼 이번 클러치의 보정 목표를 옮긴다 (유지 오프셋과 합쳐 한도 안으로)."""
        if not self.clutch:
            self.clutch = True
            self.q_anchor = self.q.copy()
            self.q_goal = self.q.copy()
        live = (self.q_goal - self.q_anchor) * self.scale
        live = live - self.style.gain * np.where(over, seen, 0.0)
        live = np.clip(live, -self.hc.limit - held, self.hc.limit - held)
        with np.errstate(divide='ignore', invalid='ignore'):
            self.q_goal = np.where(self.mask, self.q_anchor + live / np.where(self.scale > 0, self.scale, 1.0),
                                   self.q_goal)
        self.moves += 1
        self.state = MOVE
        self.until = t + 2.5 * self.style.tau_s

    def _release(self) -> None:
        self.clutch = False
        self.state = IDLE
        self.moves = 0

    def __call__(self, ctx: dict):
        t, dt = float(ctx['t']), float(ctx['dt'])
        st = self.style
        self.err = np.asarray(ctx['err'], dtype=float)
        h = np.asarray(ctx['human_c'], dtype=float)
        held = np.asarray(ctx['human_held'], dtype=float)
        self.hist.append((self.err.copy(), h.copy()))
        lag = int(round(st.delay_s / dt))
        win = max(1, int(round(st.perceive_s / dt)))
        while len(self.hist) > lag + win:
            self.hist.popleft()
        self._tremor(dt)
        reset = False
        if len(self.hist) >= lag + win:
            old = [self.hist[k] for k in range(win)]
            seen = np.mean([e for e, _ in old], axis=0)
            h_seen = np.mean([hh for _, hh in old], axis=0)
            self.seen = seen
            over = (np.abs(seen) > self.thr) & self.mask
            if self.state == IDLE:
                if over.any():
                    fine_without = np.all(np.abs(seen - h_seen)[self.mask] <= self.thr[self.mask])
                    if st.reset == 'cause' and np.abs(held).max() > 1e-6 and fine_without:
                        reset = True
                        self.state = RESET_WAIT
                        self.until = t + self.hc.reset_time + st.delay_s
                    else:
                        self._start_move(t, seen, over, held)
            elif self.state == MOVE:
                if t >= self.until:
                    self.state = WAIT
                    self.until = t + st.delay_s
            elif self.state == WAIT:
                if t >= self.until:
                    if over.any() and self.moves < st.max_moves:
                        self._start_move(t, seen, over, held)
                    elif st.release == 'hold':
                        self.state = HOLD
                        self.until = t + st.hold_s
                    else:
                        self._release()
            elif self.state == HOLD:
                if over.any() and self.moves < st.max_moves:
                    self._start_move(t, seen, over, held)
                elif t >= self.until:
                    self._release()
            elif self.state == RESET_WAIT and t >= self.until:
                self.state = IDLE
        if self.state == MOVE:
            self.q = self.q + (self.q_goal - self.q) * (1.0 - math.exp(-dt / st.tau_s))
        return self.leader_pose(), self.clutch, reset, None

    def record(self) -> dict:
        return {'op_state': self.state, 'op_err': self.err.copy(), 'op_err_seen': np.asarray(self.seen, float).copy()}


class NoOperator:
    """개입하지 않는 작업자 (경로 오차 보정 모델만 돈 기준 R0, 보정 오차가 경로 오차 보정 모델에 얼마나 남는지 잴 때)."""

    wants_context = True

    def __init__(self):
        self.err = np.full(4, np.nan)

    def config(self) -> dict:
        return {'name': 'none'}

    def __call__(self, ctx: dict):
        self.err = np.asarray(ctx['err'], dtype=float)
        return None, False, False, None

    def record(self) -> dict:
        return {'op_state': IDLE, 'op_err': self.err.copy(), 'op_err_seen': np.full(4, np.nan)}
