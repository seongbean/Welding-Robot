"""잔차 모델 실행기: 학습한 residual.pt를 SharedDriver(residual=...)에 넣는 형태로 감싼다.

docs/residual-imitation.md "구현 순서" 4와 "보정 한도" 1~3의 구현이다. 모델 주기(10 Hz)마다 한 번 불린다.
- 묶음 이어 붙이기:
  - mlp: 매 주기 1스텝.
  - chunk_mlp, act: 매 주기 새 묶음(H스텝)을 만들고, 같은 주기를 가리키는 이전 묶음들의 값을 가중 평균
    (temporal ensembling, 가중치 exp(−m·i), i = 0이 가장 오래된 묶음).
  - diffusion: n_exec 주기(기본 4 = 0.4초)마다 K개(기본 8) 샘플을 DDIM으로 뽑아, 직전 묶음의 남은 칸과 가장
    이어지는 샘플을 골라 실행한다 (처음에는 샘플 평균에 가장 가까운 것). K개의 축별 표준편차가 퍼짐.
- 출력 범위: 모델 출력은 [-1, 1] (tanh 또는 clip) × 축별 한도 (학습 때 한도, 기본 ±5 mm, ±10°).
- 게이트: 확률이 gate_on(0.6)을 넘으면 켜고 gate_off(0.4) 아래면 끈다. 켜고 끌 때 ramp_s(1초) 램프.
- 퍼짐 축소 (diffusion): 축별 퍼짐이 spread_lo 이하면 그대로, spread_hi 이상이면 0, 사이는 선형으로 줄인다.
- reset(): 묶음 버퍼, 직전 관측, 게이트 상태를 비운다 (SharedDriver가 잔차 사건마다 부름).
합계 한도·변화율·초기화 뒤 끄기(보정 한도 4~6)는 SharedDriver가 맡는다.

반환 dict: c (적용할 잔차 4축), gate (확률), spread (축별 퍼짐, diffusion 아니면 nan), pre (게이트·퍼짐 전 값).
timings: 호출마다 걸린 시간 [s] (추론 p99 확인용). 입력을 장치로 옮기고 결과를 CPU로 가져오는 시간(동기화)까지 포함.
device: 'cpu'(기본), 'cuda', 'auto'(CUDA 있으면 cuda). diffusion 난수는 장치마다 달라 샘플이 CPU와 같지 않다.

residual_stats(rows, scn): 공유 제어 기록에서 잔차가 한 일 요약 (헛보정·해로운 보정 비율, 평균 출력).
replay(rows, scn, residual): 작업자 없는 기록(R0)을 잔차를 켠 것처럼 다시 계산. 잔차는 자기 관측을 바꾸지
않으므로(단면이 추정 경로 기준, 경로 오차 보정 모델 관측에 토치 자세 없음) 작업자 없는 닫힌 루프와 같은 결과다
(learning/test/test_residual.py가 확인).
"""
from __future__ import annotations

import collections
import time

import numpy as np

from sim_errors.part_errors import PartErrorModel

from .evaluate import truth
from .features import OBS_NAMES

HUMAN_LIMIT = (5.0, 5.0, 10.0, 10.0)
FALSE_THR = (0.2, 0.2, 0.5, 0.5)      # 헛보정 기준 [mm, mm, deg, deg] (docs/residual-imitation.md 지표 표)


class ResidualPolicy:
    def __init__(self, path: str, gate: bool = True, spread: bool = True, seed: int = 0,
                 ensemble_m: float = 0.1, n_exec: int | None = None, samples: int = 8, ddim_steps: int = 10,
                 gate_on: float = 0.6, gate_off: float = 0.4, ramp_s: float = 1.0,
                 spread_lo=(0.5, 0.5, 1.0, 1.0), spread_hi=(1.0, 1.0, 2.0, 2.0), threads: int | None = None,
                 device: str = 'cpu'):
        import torch

        from .residual_nets import build
        if threads:
            torch.set_num_threads(threads)
        self.torch = torch
        self.device = resolve_device(device)
        ck = torch.load(path, map_location='cpu', weights_only=False)
        self.path = path
        self.cfg = ck['cfg']
        self.net = build(self.cfg)
        self.net.load_state_dict(ck.get('ema_state') or ck['state'])
        self.net.to(self.device).eval()
        self.idx = np.array([OBS_NAMES.index(n) for n in self.cfg['obs_names']])
        self.mu, self.sd = np.asarray(ck['mu'], dtype=np.float32), np.asarray(ck['sd'], dtype=np.float32)
        self.limit = np.asarray(self.cfg.get('limit', HUMAN_LIMIT), dtype=float)
        self.model, self.H = self.cfg['model'], int(self.cfg['H'])
        self.n_obs = int(self.cfg.get('n_obs', 1))
        self.n_exec = int(n_exec or self.cfg.get('n_exec', 4))
        self.samples, self.ddim_steps = int(samples), int(ddim_steps)
        self.m = float(ensemble_m)
        self.use_gate, self.use_spread = bool(gate), bool(spread) and self.model == 'diffusion'
        self.gate_on, self.gate_off = float(gate_on), float(gate_off)
        self.ramp = (1.0 / float(self.cfg.get('fps', 10))) / max(float(ramp_s), 1e-6)
        self.spread_lo, self.spread_hi = np.asarray(spread_lo, float), np.asarray(spread_hi, float)
        self.seed = int(seed)
        self.timings: list[float] = []
        self.reset()

    def config(self) -> dict:
        return {'path': self.path, 'model': self.model, 'H': self.H, 'n_exec': self.n_exec, 'samples': self.samples,
                'ddim_steps': self.ddim_steps, 'ensemble_m': self.m, 'gate': self.use_gate, 'gate_on': self.gate_on,
                'gate_off': self.gate_off, 'spread': self.use_spread, 'spread_lo': self.spread_lo.tolist(),
                'spread_hi': self.spread_hi.tolist(), 'limit': self.limit.tolist(), 'seed': self.seed,
                'device': self.device}

    def reset(self) -> None:
        self.k = 0                                     # reset 뒤 주기 번호
        self.prev_x: np.ndarray | None = None
        self.chunks: collections.deque = collections.deque()   # (시작 주기, (H, 4)) temporal ensembling
        self.plan: np.ndarray | None = None            # diffusion 실행 중인 묶음 (H, 4)
        self.plan_k = 0
        self.spread = np.full(4, np.nan)
        self.on = False
        self.scale = 0.0
        self.gen = self.torch.Generator(device=self.device).manual_seed(self.seed)

    def _x(self, obs, base_c) -> np.ndarray:
        from .train_residual import normalize
        x = np.r_[np.asarray(obs, dtype=np.float32)[self.idx], np.asarray(base_c, dtype=np.float32)]
        return normalize(x, self.mu, self.sd)

    def _pick(self, S: np.ndarray) -> np.ndarray:
        """샘플 (K, H, 4) 중 실행할 것: 직전 묶음의 남은 칸과 가장 가까운 것 (없으면 평균에 가장 가까운 것)."""
        if self.plan is not None:
            off = self.k - self.plan_k
            n = self.H - off
            if n > 0:
                d = ((S[:, :n] - self.plan[None, off:]) ** 2).sum((1, 2))
                return S[int(np.argmin(d))]
        return S[int(np.argmin(((S - S.mean(0)) ** 2).sum((1, 2))))]

    def __call__(self, obs, base_c) -> dict:
        t0 = time.perf_counter()
        torch = self.torch
        x = self._x(obs, base_c)
        if self.prev_x is None:
            self.prev_x = x
        xs = np.stack([self.prev_x, x])[-self.n_obs:] if self.n_obs > 1 else x[None]
        self.prev_x = x
        X = torch.as_tensor(xs)[None].to(self.device)
        if self.model == 'diffusion':
            if self.plan is None or self.k - self.plan_k >= self.n_exec:
                S, logit = self.net.predict(X, samples=self.samples, steps=self.ddim_steps, generator=self.gen)
                S = S[0].cpu().numpy()
                self.plan = self._pick(S)
                self.plan_k = self.k
                self.spread = S[:, :self.n_exec].std(0).mean(0) * self.limit
                self.p = float(torch.sigmoid(logit)[0])
            y = self.plan[self.k - self.plan_k]
        else:
            Y, logit = self.net.predict(X)
            self.p = float(torch.sigmoid(logit)[0])
            chunk = Y[0, 0].cpu().numpy()
            if self.H == 1:
                y = chunk[0]
            else:
                self.chunks.append((self.k, chunk))
                while self.chunks and self.k - self.chunks[0][0] >= self.H:
                    self.chunks.popleft()
                vals = np.array([c[self.k - k0] for k0, c in self.chunks])
                w = np.exp(-self.m * np.arange(len(vals)))
                y = (w[:, None] * vals).sum(0) / w.sum()
        pre = np.clip(y, -1, 1) * self.limit
        if self.use_gate:
            if self.p >= self.gate_on:
                self.on = True
            elif self.p <= self.gate_off:
                self.on = False
            want = 1.0 if self.on else 0.0
        else:
            want = 1.0
        self.scale = float(np.clip(want, self.scale - self.ramp, self.scale + self.ramp))
        c = pre * self.scale
        if self.use_spread:
            f = np.clip((self.spread_hi - self.spread) / np.maximum(self.spread_hi - self.spread_lo, 1e-9), 0.0, 1.0)
            c = c * f
        self.k += 1
        self.timings.append(time.perf_counter() - t0)
        return {'c': c, 'gate': self.p, 'spread': self.spread.copy(), 'pre': pre}


def resolve_device(device: str | None) -> str:
    """'auto' → CUDA가 있으면 'cuda', 없으면 'cpu'. 그 밖의 값은 그대로."""
    import torch
    if not device or device == 'auto':
        return 'cuda' if torch.cuda.is_available() else 'cpu'
    return device


def device_name(device: str) -> str:
    import torch
    if device.startswith('cuda') and torch.cuda.is_available():
        return torch.cuda.get_device_name(torch.device(device))
    import platform
    return f'CPU ({platform.processor() or platform.machine()})'


def timing_summary(timings) -> dict:
    t = np.asarray(timings, dtype=float) * 1000.0
    if not len(t):
        return {'n': 0}
    return {'n': int(len(t)), 'p50_ms': float(np.percentile(t, 50)), 'p99_ms': float(np.percentile(t, 99)),
            'max_ms': float(t.max())}


def residual_stats(rows: dict, scn: dict, thr=FALSE_THR) -> dict:
    """공유 제어 기록(용접 단계, 모델 주기만)에서 잔차가 한 일.

    need = 정답 보정 − base_c (경로 오차 보정 모델 위에 더 필요했던 보정), r = 쓴 잔차 residual_c.
    - res_active_frac: 어느 축이든 |r| > 기준인 주기 비율.
    - res_false_frac: 헛보정, 어느 축이든 |need| < 기준인데 |r| > 기준 (docs/residual-imitation.md 지표 표의 정의를
      정답 대신 실제 필요 보정으로 잼. 작업자 없는 실행에도 쓸 수 있게).
    - res_harm_frac: 해로운 보정, 어느 축이든 |need − r| > |need| + 기준 (잔차가 그 축을 기준 이상 나쁘게 만듦).
    - res_mean_<축>: 잔차 평균, res_rms_<축>."""
    from .shared_control import HUMAN_AXES, weld_phase_rows
    rows = weld_phase_rows(rows)
    tick = np.flatnonzero(np.asarray(rows['policy_tick']).astype(bool))
    if not len(tick) or 'residual_c' not in rows:
        return {}
    model = PartErrorModel(scn)
    need = np.array([truth(model, float(rows['s'][i]))[0] for i in tick]) - np.asarray(rows['base_c'])[tick]
    r = np.asarray(rows['residual_c'], dtype=float)[tick]
    thr = np.asarray(thr, float)
    big = np.abs(r) > thr
    out = {'res_active_frac': float(big.any(1).mean()),
           'res_false_frac': float((big & (np.abs(need) < thr)).any(1).mean()),
           'res_harm_frac': float((np.abs(need - r) > np.abs(need) + thr).any(1).mean())}
    for j, n in enumerate(HUMAN_AXES):
        out[f'res_mean_{n}'] = float(r[:, j].mean())
        out[f'res_rms_{n}'] = float(np.sqrt(np.mean(r[:, j] ** 2)))
        out[f'need_mean_{n}'] = float(need[:, j].mean())
    return out


def replay(rows: dict, residual, human_cfg: dict) -> dict:
    """작업자 없는 공유 제어 기록(잔차 없음)을 잔차를 켠 것처럼 다시 계산한 기록 (policy_c, residual_*, shared_c를 바꿈).
    SharedDriver.step의 합성(잔차 + 사람 0 → 합계 한도 → 변화율)을 그대로 따른다. 공유 제어 보정·초기화가 있는 기록은 받지 않는다.
    T_meas, T_target은 바꾸지 않으므로 오차는 명령 기준(episode_metrics의 cmd_*)으로 본다."""
    h = np.asarray(rows['human_c'], dtype=float)
    if np.abs(h).max() > 1e-9 or np.asarray(rows['reset_event']).astype(bool).any():
        raise ValueError('replay는 공유 제어 보정이 없는 기록(작업자 none)만 다시 계산할 수 있습니다')
    if hasattr(residual, 'reset'):
        residual.reset()
    limit, rate = np.asarray(human_cfg['limit'], float), np.asarray(human_cfg['max_rate'], float)
    t = np.asarray(rows['t'], dtype=float)
    tick = np.asarray(rows['policy_tick']).astype(bool)
    obs, base = np.asarray(rows['obs']), np.asarray(rows['base_c'], dtype=float)
    n = len(t)
    raw, gate, spread = np.zeros((n, 4)), np.full(n, np.nan), np.full((n, 4), np.nan)
    shared_out = np.zeros((n, 4))
    shared = np.zeros(4)
    r_raw, r_gate, r_spread = np.zeros(4), float('nan'), np.full(4, np.nan)
    for i in range(n):
        if tick[i]:
            out = residual(obs[i], base[i])
            if isinstance(out, dict):
                r_raw = np.asarray(out['c'], float)[:4]
                r_gate = float(out.get('gate', float('nan')))
                r_spread = np.asarray(out.get('spread', np.full(4, np.nan)), float)[:4]
            else:
                r_raw = np.asarray(out, float)[:4]
        dt = t[i + 1] - t[i] if i + 1 < n else (t[i] - t[i - 1] if i else 0.01)
        want = np.clip(r_raw, -limit, limit)
        lim = rate * dt
        shared = shared + np.clip(want - shared, -lim, lim)
        raw[i], gate[i], spread[i], shared_out[i] = r_raw, r_gate, r_spread, shared
    out = dict(rows)
    out.update(residual_raw=raw, residual_c=raw.copy(), residual_gate=gate, residual_spread=spread,
               shared_c=shared_out, policy_c=base + shared_out, shared_clip=raw - np.clip(raw, -limit, limit))
    return out
