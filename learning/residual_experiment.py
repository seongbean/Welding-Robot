#!/usr/bin/env python3
"""잔차 모델 비교 실험 R0~R4 (운동학): 데이터 → 학습 → 시험 → 보고서를 한 명령으로.

docs/residual-imitation.md "평가 계획"과 Claude Doc "잔차 모델이 학습할 오차"의 첫 실험 구성을 따른다.
경로 오차 보정 모델 base-v1은 고정, 경로 오차 보정 모델이 틀리는 오차는 손목 카메라 외부 보정 치우침(--cam-bias, 모든 에피소드에 같게),
가상 작업자는 한 종류(--operator standard).

사용법 (저장소 루트에서, torch 필요)
  python -m learning.residual_experiment --exp 20261217-residual-cam --jobs 8              # 전부 (stage all)
  python -m learning.residual_experiment --exp 20261217-residual-cam --stage report       # 보고서만 다시
  python -m learning.residual_experiment --exp E --models mlp,diffusion --sizes 25,50 --seeds 0   # 작게

단계 (--stage, 쉼표로 여럿. 끝난 결과는 건너뛰므로 멈추면 같은 명령으로 이어짐)
1. data: 시나리오(<실험>/batch, sim_errors.make_scenarios --batch)에서 learning.shared_kinematic으로
   - episodes/train_standard: 학습 나눔, 시편군마다 --train-pick개, 작업자 standard, 고정 치우침
   - episodes/val_standard: 검증 나눔, 시편군마다 --val-pick개 (오프라인 지표, 가중치 고르기)
   - runs/R0/test_A: 시험 나눔 시편군마다 --test-pick개, 작업자 없음 (잔차 없음 = R0)
   - runs/R0/test_A_op: 같은 시험, 작업자 standard (개입 기준)
   - runs/R0/test_B: 같은 시험, 작업자 없음, 고정 치우침 + 에피소드별 무작위 치우침 ±--random-bias (음성 시험)
2. train: learning.train_residual로 --models × --sizes × --seeds → runs/<모델>_n<N>_s<시드>/residual.pt
3. eval:
   - 시험 A·B 작업자 없음: R0 기록을 잔차를 켠 것처럼 다시 계산 (learning.residual_policy.replay). 잔차는 자기
     관측을 바꾸지 않아 작업자 없는 닫힌 루프와 같다 (test_residual.py가 확인). 모든 모델·크기·시드에 한다.
     → runs/<run>/replay_test_A.json, replay_test_B.json
   - 시험 A 작업자 있음: 잔차를 켜고 가상 작업자가 다시 개입하는 닫힌 루프 (--op-sizes × --op-seeds만, 오래 걸림)
     → runs/<run>/test_A_op/ (기록, eval_shared.json). 오프셋 초기화는 사람 몫만 지운다 (기본, 2026-12-17 결정).
     --op-residual-off 0,3이면 초기화 뒤 잔차를 3초 끄던 예전 규칙도 돈다 (→ test_A_op_off3/).
4. latency: 제어 장치에서 잔차 한 번 부르는 시간. --judge-sizes × 첫 시드 모델을 --latency-device(기본 auto =
   CUDA 있으면 GPU)에 올려 R0 시험 A 관측을 10 Hz 주기(--latency-period)로 --latency-calls번 넣는다 (앞
   --latency-warmup번은 버림). 입력 복사·결과 동기화 포함. → runs/<run>/latency_<cuda|cpu>.json
   Isaac 렌더를 켠 채 잴 때는 --latency-label isaac → latency_<cuda|cpu>_isaac.json (채택 판단은 이름표 붙은 GPU 값을
   먼저 씀, docs/final-validation.md 6단계). nvidia-smi가 있으면 재는 동안 GPU 메모리·사용률을 1초마다 같이 적는다.
5. unseen: 학습에 안 쓴 고정 치우침 묶음(--unseen-bias, 세미콜론으로 여럿)마다 같은 시험 시나리오로
   - runs/R0/test_<U 이름>: 작업자 없음 → 모든 모델·크기·시드를 다시 계산 (runs/<run>/replay_test_<U 이름>.json)
   - runs/R0/test_<U 이름>_op와 runs/<run>/test_<U 이름>_op: 가상 작업자 닫힌 루프 (--op-sizes × --op-seeds, --unseen-op 0이면 안 함)
   U 이름은 값에서 만든다 (예: 0,0.3,-0.7,0 → U_0_0.3_-0.7_0). 입력에는 치우침이 보이지 않으므로, 잔차는 학습 때 치우침에
   맞춘 보정을 그대로 낸다: 이 시험은 "재보정 뒤 잔차를 그대로 두면 얼마나 해로운가, 작업자가 얼마나 되찾나"를 잰다.
6. report: <실험>/report.md, <실험>/residual_summary.json. 오차는 명령 기준 RMS (운동학이라 측정과 같음).
   채택 판단 (docs/residual-imitation.md "채택 기준"): --judge-sizes 크기에서 R2~R4가 R1보다
   (가) 높이·작업각 남은 오차 평균 10% 이상 감소 또는 (나) 작업자 쥔 시간 20% 이상 감소, 헛보정이 늘지 않음
   (R1 + 1%p 이내), 제어 장치 추론 p99 20 ms 이하 (latency 결과: 이름표 붙은 GPU(Isaac 렌더 중) → GPU → CPU,
   없으면 eval의 CPU 1스레드 p99). 학습에 안 쓴 치우침은 표로만 적고 판단에는 넣지 않는다.
   CPU 1스레드 p99는 GPU 없는 장치용 참고로 따로 적는다.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import numpy as np

from common import paths

from .evaluate import AXES, RULES
from .features import load_episode
from .policy_driver import as_cmd

MODELS = ('mlp', 'chunk_mlp', 'act', 'diffusion')
P99_MS = 20.0     # 추론 예산: 10 Hz 주기의 5분의 1, 제어 장치에서 (docs/residual-imitation.md "추론 예산")
R_NAME = {'mlp': 'R1 MLP', 'chunk_mlp': 'R2 묶음 MLP', 'act': 'R3 ACT', 'diffusion': 'R4 Diffusion'}
FAMILIES = ('fillet_t', 'fillet_corner', 'butt_v', 'pipe_girth')
# 학습에 안 쓴 고정 치우침 [좌우 mm, 높이 mm, 작업각 deg, 진행각 deg]: 재보정으로 0이 됨, 같은 방향 절반, 같은 방향 두 배,
# 크기·방향이 다름 (docs/final-validation.md 5단계의 예)
UNSEEN_BIAS = '0,0,0,0;0,0.25,0.5,0;0,1,2,0;0,0.3,-0.7,0'


def ints(s: str) -> list[int]:
    return [int(x) for x in s.split(',') if x]


def run_name(model: str, n: int, seed: int) -> str:
    return f'{model}_n{n}_s{seed}'


def unseen_tag(bias: str) -> str:
    """치우침 값 → 폴더 이름 (0,0.3,-0.7,0 → U_0_0.3_-0.7_0)."""
    return 'U_' + '_'.join(f'{float(v):g}' for v in bias.split(','))


def unseen_list(spec: str) -> list[str]:
    out = []
    for b in (spec or '').split(';'):
        b = b.strip()
        if b:
            v = [float(x) for x in b.split(',')]
            if len(v) != 4:
                raise ValueError(f'치우침은 좌우,높이,작업각,진행각 네 값: {b}')
            out.append(','.join(f'{x:g}' for x in v))
    return out


def unseen_found(runs: str) -> list[str]:
    """이미 돈 unseen 묶음(runs/R0/replay_test_U_*.json)의 치우침 값. 보고서가 --unseen-bias와 상관없이 표를 싣게."""
    out = []
    for f in sorted(glob.glob(os.path.join(runs, 'R0', 'replay_test_U_*.json'))):
        tag = os.path.basename(f)[len('replay_test_U_'):-len('.json')]
        try:
            out.append(','.join(f'{float(v):g}' for v in tag.split('_')))
        except ValueError:
            continue
    return out


def op_dir(off: float) -> str:
    """작업자 닫힌 루프 폴더: 초기화 뒤 잔차 끄는 시간이 기본(0 = 사람 몫만 지움)이면 test_A_op, 아니면 test_A_op_off<초>."""
    return 'test_A_op' if off == 0.0 else f'test_A_op_off{off:g}'


def sh(cmd: list[str], log: str | None = None) -> None:
    print('$ ' + ' '.join(cmd), flush=True)
    if log:
        with open(log, 'a', encoding='utf-8') as f:
            r = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    else:
        r = subprocess.run(cmd)
    if r.returncode:
        sys.exit(f'실패 (코드 {r.returncode}): {" ".join(cmd)}' + (f' (기록 {log})' if log else ''))


# ---------------------------------------------------------------- 다시 계산 (작업자 없음)

def replay_one(job: dict) -> dict:
    """R0 기록 하나 + 잔차 모델 → 명령 기준 오차 행 (잔차 없으면 R0 그대로)."""
    from .residual_policy import replay
    from .shared_kinematic import episode_row
    rows, scn, meta = load_episode(job['file'])
    if job.get('residual'):
        key = job['residual']
        if _POL.get('key') != key:
            from .residual_policy import ResidualPolicy
            _POL.clear()
            _POL.update(key=key, pol=ResidualPolicy(key, threads=1))
        pol = _POL['pol']
        pol.timings.clear()
        rows = replay(rows, pol, meta['human'])
    r = as_cmd(episode_row(rows, scn, os.path.basename(job['file'])))
    if job.get('residual'):
        from .residual_policy import timing_summary
        r['res_p99_ms'] = timing_summary(_POL['pol'].timings).get('p99_ms', float('nan'))
    r['cam_bias'] = [float(x) for x in meta.get('cam_bias', [0, 0, 0, 0])]
    return r


_POL: dict = {}


def summarize_rows(rows: list[dict]) -> dict:
    """에피소드 행 → 묶음 요약 (전체 + 시편군)."""
    from .evaluate import summarize

    def group(sel):
        g = summarize(sel)
        for k in sorted({k for r in sel for k in r if k.startswith(('res_', 'need_mean_'))}):
            v = [r[k] for r in sel if k in r and isinstance(r[k], (int, float)) and math.isfinite(r[k])]
            if v:
                g[k] = float(np.max(v) if k == 'res_p99_ms' else np.mean(v))
        for k in ('n_clutch', 'clutch_frac', 'human_frac', 'n_reset'):
            if all(k in r for r in sel):
                g[k] = float(np.mean([r[k] for r in sel]))
        return g

    out = {'all': group(rows)} if rows else {}
    for fam in FAMILIES:
        sel = [r for r in rows if r['family'] == fam]
        if sel:
            out[f'fam_{fam}'] = group(sel)
    return out


def replay_eval(r0_dir: str, residual: str | None, jobs: int = 1) -> dict:
    files = sorted(p for p in glob.glob(os.path.join(r0_dir, '*.npz')) if not p.endswith('.failed.npz'))
    todo = [{'file': f, 'residual': residual} for f in files]
    if jobs > 1 and len(todo) > 1:
        with ProcessPoolExecutor(jobs, initializer=_init_worker) as pool:
            rows = list(pool.map(replay_one, todo, chunksize=max(1, len(todo) // (4 * jobs))))
    else:
        rows = [replay_one(j) for j in todo]
    return {'r0_dir': r0_dir, 'residual': residual, 'n': len(rows), 'groups': summarize_rows(rows), 'episodes': rows}


def _init_worker():
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass


# ---------------------------------------------------------------- 제어 장치 추론 시간

def latency_tag(device: str, label: str = '') -> str:
    t = 'cuda' if device.startswith('cuda') else 'cpu'
    return f'{t}_{label}' if label else t


def latency_rank(key: str) -> int:
    """채택 판단에 쓸 추론 시간 고르는 순서: 이름표 붙은 GPU(Isaac 렌더 중) → GPU → 이름표 붙은 CPU → CPU."""
    if key.startswith('cuda_'):
        return 0
    if key == 'cuda':
        return 1
    return 2 if key.startswith('cpu_') else 3


class GpuSampler:
    """nvidia-smi로 GPU 메모리·사용률을 period초마다 적는다 (없으면 아무것도 안 함)."""

    def __init__(self, period: float = 1.0):
        import shutil
        import threading
        self.exe = shutil.which('nvidia-smi')
        self.period, self.samples = period, []
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True) if self.exe else None

    def _query(self):
        try:
            out = subprocess.run([self.exe, '--query-gpu=memory.used,memory.total,utilization.gpu',
                                  '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5).stdout
            used, total, util = (float(x) for x in out.splitlines()[0].split(','))
            self.samples.append((used, total, util))
        except Exception:   # noqa: BLE001 - 측정 보조라 실패해도 추론 시간은 잰다
            pass

    def _run(self):
        while not self._stop.is_set():
            self._query()
            self._stop.wait(self.period)

    def __enter__(self):
        if self._th:
            self._th.start()
        return self

    def __exit__(self, *exc):
        if self._th:
            self._stop.set()
            self._th.join(timeout=10)

    def summary(self) -> dict:
        if not self.samples:
            return {}
        a = np.asarray(self.samples)
        return {'gpu_mem_used_mb_min': float(a[:, 0].min()), 'gpu_mem_used_mb_max': float(a[:, 0].max()),
                'gpu_mem_total_mb': float(a[0, 1]), 'gpu_util_pct_mean': float(a[:, 2].mean()),
                'gpu_util_pct_max': float(a[:, 2].max()), 'gpu_samples': int(len(a))}


def latency_bench(residual: str, r0_dir: str, device: str = 'auto', calls: int = 600, warmup: int = 20,
                  period: float = 0.1, label: str = '') -> dict:
    """잔차 모델을 device에 올리고 R0 기록의 모델 주기 관측을 차례로 넣어 한 번 부르는 시간을 잰다.
    period > 0이면 실제 제어처럼 그 주기에 맞춰 부른다 (쉬는 동안 GPU 클럭이 내려가는 효과까지 포함).
    에피소드가 바뀌면 reset(). 앞 warmup번(첫 호출 준비 시간)은 버린다."""
    import platform

    import torch

    from .residual_policy import ResidualPolicy, device_name, timing_summary
    pol = ResidualPolicy(residual, threads=1, device=device)
    files = sorted(p for p in glob.glob(os.path.join(r0_dir, '*.npz')) if not p.endswith('.failed.npz'))
    if not files:
        raise FileNotFoundError(f'R0 기록이 없음: {r0_dir}')
    total = int(calls) + int(warmup)
    k = 0
    t_next = time.perf_counter()
    gpu = GpuSampler()
    gpu.__enter__()
    while k < total:
        for f in files:
            rows, _, _ = load_episode(f)
            obs, base = np.asarray(rows['obs']), np.asarray(rows['base_c'], dtype=float)
            pol.reset()
            for i in np.flatnonzero(np.asarray(rows['policy_tick']).astype(bool)):
                if period > 0:
                    t_next += period
                    while (dt := t_next - time.perf_counter()) > 0:
                        time.sleep(dt)
                pol(obs[i], base[i])
                k += 1
                if k == warmup:
                    pol.timings.clear()
                if k >= total:
                    break
            if k >= total:
                break
    gpu.__exit__()
    out = timing_summary(pol.timings)
    out.update(device=pol.device, device_name=device_name(pol.device), torch=torch.__version__,
               cpu=platform.processor(), warmup=int(warmup), period_s=float(period), residual=residual,
               model=pol.model, samples=pol.samples, ddim_steps=pol.ddim_steps, label=label, **gpu.summary())
    if str(pol.device).startswith('cuda'):
        out['torch_max_alloc_mb'] = float(torch.cuda.max_memory_allocated() / 2**20)
    return out


# ---------------------------------------------------------------- 보고서

def load_json(p: str) -> dict | None:
    if not os.path.isfile(p):
        return None
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def g_all(res: dict | None) -> dict:
    return (res or {}).get('groups', {}).get('all', {})


def mean_std(vals: list[float]) -> str:
    v = [x for x in vals if x is not None and math.isfinite(x)]
    if not v:
        return '-'
    if len(v) == 1:
        return f'{v[0]:.3f}'
    return f'{np.mean(v):.3f} ± {np.std(v):.3f}'


def worse_frac(rows: list[dict], base: dict[str, dict], axes=('height', 'work'), tol=(0.05, 0.1)) -> float:
    """에피소드별로 R0보다 축 하나라도 tol 넘게 나빠진 비율."""
    n = bad = 0
    for r in rows:
        b = base.get(r['file'])
        if not b:
            continue
        n += 1
        bad += any(r[a] > b[a] + t for a, t in zip(axes, tol))
    return bad / n if n else float('nan')


def summary_period(summary: dict) -> str:
    for r in summary['runs'].values():
        for v in r.get('latency', {}).values():
            p = v.get('period_s', 0)
            return f'{1 / p:.0f} Hz' if p else '쉬지 않고 연달아'
    return '-'


def build_report(X: str, models, sizes, seeds, op_sizes, op_seeds, judge_sizes, args_desc: str,
                 op_offs=(0.0,), unseen=()) -> tuple[str, dict]:
    runs = os.path.join(X, 'runs')
    r0 = {k: load_json(os.path.join(runs, 'R0', f'replay_{k}.json')) for k in ('test_A', 'test_B')}
    r0_op = load_json(os.path.join(runs, 'R0', 'test_A_op', 'eval_shared.json'))
    summary: dict = {'R0': {'test_A': g_all(r0['test_A']), 'test_B': g_all(r0['test_B']), 'test_A_op': g_all(r0_op)},
                     'runs': {}}
    u_tags = [unseen_tag(b) for b in unseen]
    for t in u_tags:
        summary['R0'][f'test_{t}'] = g_all(load_json(os.path.join(runs, 'R0', f'replay_test_{t}.json')))
        summary['R0'][f'test_{t}_op'] = g_all(load_json(os.path.join(runs, 'R0', f'test_{t}_op', 'eval_shared.json')))
    base_B = {r['file']: r for r in (r0['test_B'] or {}).get('episodes', [])}
    for m in models:
        for n in sizes:
            for s in seeds:
                name = run_name(m, n, s)
                d = os.path.join(runs, name)
                if not os.path.isfile(os.path.join(d, 'residual.pt')):
                    continue
                A, B = load_json(os.path.join(d, 'replay_test_A.json')), load_json(os.path.join(d, 'replay_test_B.json'))
                ops = {op_dir(v): g_all(load_json(os.path.join(d, op_dir(v), 'eval_shared.json'))) for v in op_offs}
                tl = load_json(os.path.join(d, 'train_log.json')) or {}
                lat = {os.path.basename(f)[len('latency_'):-len('.json')]: load_json(f)
                       for f in glob.glob(os.path.join(d, 'latency_*.json'))}
                uns = {}
                for t in u_tags:
                    uns[f'test_{t}'] = g_all(load_json(os.path.join(d, f'replay_test_{t}.json')))
                    uns[f'test_{t}_op'] = g_all(load_json(os.path.join(d, f'test_{t}_op', 'eval_shared.json')))
                summary['runs'][name] = {
                    'latency': {t: lat[t] for t in sorted(lat, key=latency_rank) if lat[t]}, **uns,
                    'model': m, 'n': n, 'seed': s, 'test_A': g_all(A), 'test_B': g_all(B),
                    'test_A_op': g_all(load_json(os.path.join(d, 'test_A_op', 'eval_shared.json'))), **ops,
                    'offline': tl.get('offline', {}), 'train_seconds': tl.get('train_seconds'),
                    'B_worse_frac': worse_frac((B or {}).get('episodes', []), base_B) if B else None}
    L = [f'# 잔차 비교 R0~R4 ({os.path.basename(X)})', '', args_desc, '',
         '오차는 명령 기준 RMS [mm, mm, deg, deg] (운동학), 괄호는 R0 대비 개선율. 헛보정 = 필요 보정이 기준(0.2 mm, 0.5°) 아래인데 잔차가 기준을 넘은 주기 비율, '
         '해로움 = 잔차가 그 축을 기준 이상 나쁘게 만든 주기 비율. p99 = 잔차 한 번 부르는 데 걸린 CPU 시간(스레드 1개, '
         '연달아 부름, GPU 없는 장치용 참고). 채택 판단의 p99는 제어 장치(latency 단계) 값.', '']

    def err_cells(g: dict, ref: dict) -> str:
        out = []
        for a in AXES:
            v, b = g.get(a), ref.get(a)
            if v is None:
                out.append('-')
            elif b and b >= 0.01:
                out.append(f'{v:.3f} ({(1 - v / b) * 100:+.0f}%)')
            else:
                out.append(f'{v:.3f}')
        return ' | '.join(out)

    def agg(names, key, field):
        return [summary['runs'][k][key].get(field) for k in names if summary['runs'][k][key]]

    A0 = summary['R0']['test_A']
    L += ['## 시험 A: 학습과 같은 고정 치우침, 작업자 없음', '',
          '| 모델 | 학습 수 | 시드 | 좌우 | 높이 | 작업각 | 진행각 | 헛보정 % | 해로움 % | p99 ms |',
          '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |',
          f'| R0 없음 | - | - | {err_cells(A0, A0)} | - | - | - |']
    for m in models:
        for n in sizes:
            names = [run_name(m, n, s) for s in seeds if run_name(m, n, s) in summary['runs']]
            names = [k for k in names if summary['runs'][k]['test_A']]
            if not names:
                continue
            g = {a: float(np.mean(agg(names, 'test_A', a))) for a in AXES}
            fa = np.mean(agg(names, 'test_A', 'res_false_frac')) * 100
            ha = np.mean(agg(names, 'test_A', 'res_harm_frac')) * 100
            p99 = np.max(agg(names, 'test_A', 'res_p99_ms'))
            L.append(f'| {R_NAME[m]} | {n} | {len(names)} | {err_cells(g, A0)} | {fa:.1f} | {ha:.1f} | {p99:.1f} |')
    L.append('')
    L += ['시드 사이 흩어짐 (높이, 작업각 RMS 평균 ± 표준편차):', '']
    for m in models:
        for n in sizes:
            names = [run_name(m, n, s) for s in seeds if run_name(m, n, s) in summary['runs']]
            names = [k for k in names if summary['runs'][k]['test_A']]
            if len(names) > 1:
                L.append(f'- {R_NAME[m]} {n}개: 높이 {mean_std(agg(names, "test_A", "height"))} mm, '
                         f'작업각 {mean_std(agg(names, "test_A", "work"))}°')
    L.append('')

    Aop = summary['R0']['test_A_op']
    L += ['## 시험 A, 가상 작업자가 잔차 위에서 다시 개입 (닫힌 루프)', '',
          '초기화 뒤 끔 = 작업자가 오프셋 초기화 버튼을 누른 뒤 잔차를 끄는 시간 (기본 0 = 초기화는 사람 몫만 지움, '
          '3 = 예전 규칙).', '',
          '| 모델 | 학습 수 | 시드 | 초기화 뒤 끔 s | 좌우 | 높이 | 작업각 | 진행각 | 클러치/에피소드 | 쥔 시간 % | 초기화/에피소드 |',
          '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    if Aop:
        L.append(f'| R0 없음 | - | - | - | {err_cells(Aop, A0)} | {Aop.get("n_clutch", 0):.1f} | '
                 f'{Aop.get("clutch_frac", 0) * 100:.1f} | {Aop.get("n_reset", 0):.1f} |')
    for m in models:
        for n in op_sizes:
            for v in op_offs:
                key = op_dir(v)
                names = [run_name(m, n, s) for s in op_seeds if run_name(m, n, s) in summary['runs']]
                names = [k for k in names if summary['runs'][k].get(key)]
                if not names:
                    continue
                g = {a: float(np.mean(agg(names, key, a))) for a in AXES}
                L.append(f'| {R_NAME[m]} | {n} | {len(names)} | {v:g} | {err_cells(g, A0)} | '
                         f'{np.mean(agg(names, key, "n_clutch")):.1f} | '
                         f'{np.mean(agg(names, key, "clutch_frac")) * 100:.1f} | '
                         f'{np.mean(agg(names, key, "n_reset")):.1f} |')
    L.append('')

    B0 = summary['R0']['test_B']
    L += ['## 시험 B (음성): 고정 치우침 + 에피소드마다 다른 보이지 않는 치우침, 작업자 없음', '',
          '배울 수 없는 몫(에피소드별 치우침)은 잔차가 고치지 못해야 정상이다. 잔차 평균 출력이 시험 A와 같고(치우침을 못 봄), '
          'R0보다 나빠진 에피소드가 적어야 한다.', '',
          '| 모델 | 학습 수 | 좌우 | 높이 | 작업각 | 진행각 | 잔차 평균 높이 mm | 잔차 평균 작업각 ° | 해로움 % | R0보다 나빠진 에피소드 % |',
          '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |',
          f'| R0 없음 | - | {err_cells(B0, B0)} | 0 | 0 | - | - |']
    for m in models:
        for n in sizes:
            names = [run_name(m, n, s) for s in seeds if run_name(m, n, s) in summary['runs']]
            names = [k for k in names if summary['runs'][k]['test_B']]
            if not names:
                continue
            g = {a: float(np.mean(agg(names, 'test_B', a))) for a in AXES}
            wf = np.mean([summary['runs'][k]['B_worse_frac'] for k in names]) * 100
            L.append(f'| {R_NAME[m]} | {n} | {err_cells(g, B0)} | {np.mean(agg(names, "test_B", "res_mean_height")):+.3f} | '
                     f'{np.mean(agg(names, "test_B", "res_mean_work")):+.3f} | '
                     f'{np.mean(agg(names, "test_B", "res_harm_frac")) * 100:.1f} | {wf:.0f} |')
    L.append('')

    if u_tags:
        L += ['## 학습에 안 쓴 고정 치우침', '',
              '학습은 한 값(위 고정 치우침)으로만 했다. 치우침은 관측에 보이지 않으므로 잔차는 학습 때 맞춘 보정을 그대로 낸다: '
              'R0보다 나빠질 수 있다 (재보정 뒤 잔차를 그대로 둔 경우). 합격선 없이 해로움만 보고한다 (2026-12-18 결정: 카메라를 '
              '다시 보정하면 잔차를 끄고 다시 학습, docs/design-decisions.md "잔차 모델 검증"). 괄호는 같은 치우침 R0 대비 개선율. '
              '작업자 열은 --op-sizes × --op-seeds 닫힌 루프.', '',
              '| 치우침 [좌우, 높이, 작업각, 진행각] | 모델 | 학습 수 | 좌우 | 높이 | 작업각 | 진행각 | 해로움 % | '
              '작업자: 높이 | 작업자: 작업각 | 쥔 시간 % | 초기화/에피소드 |',
              '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
        for b, t in zip(unseen, u_tags):
            U0, U0op = summary['R0'][f'test_{t}'], summary['R0'][f'test_{t}_op']

            def op_cells(g: dict) -> str:
                if not g:
                    return '- | - | - | -'
                return (f'{g.get("height", float("nan")):.3f} | {g.get("work", float("nan")):.3f} | '
                        f'{g.get("clutch_frac", 0) * 100:.1f} | {g.get("n_reset", 0):.1f}')
            if U0:
                L.append(f'| {b} | R0 없음 | - | {err_cells(U0, U0)} | - | {op_cells(U0op)} |')
            for m in models:
                for n in judge_sizes:
                    names = [run_name(m, n, s) for s in seeds if run_name(m, n, s) in summary['runs']]
                    names = [k for k in names if summary['runs'][k].get(f'test_{t}')]
                    if not names:
                        continue
                    g = {a: float(np.mean(agg(names, f'test_{t}', a))) for a in AXES}
                    ha = np.mean(agg(names, f'test_{t}', 'res_harm_frac')) * 100
                    opn = [k for k in names if summary['runs'][k].get(f'test_{t}_op')]
                    gop = ({a: float(np.mean(agg(opn, f'test_{t}_op', a)))
                            for a in ('height', 'work', 'clutch_frac', 'n_reset')} if opn else {})
                    L.append(f'| {b} | {R_NAME[m]} | {n} | {err_cells(g, U0)} | {ha:.1f} | {op_cells(gop)} |')
        L.append('')

    L += ['## 오프라인 (검증 기록, 실행기로 에피소드째, 정답 = 작업자가 실제로 더한 보정)', '',
          '| 모델 | 학습 수 | 좌우 RMSE | 높이 RMSE | 작업각 RMSE | 진행각 RMSE | 헛보정 % | 게이트 정확도 % | 학습 s |',
          '| --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for m in models:
        for n in sizes:
            names = [run_name(m, n, s) for s in seeds if run_name(m, n, s) in summary['runs']]
            names = [k for k in names if summary['runs'][k]['offline']]
            if not names:
                continue
            o = [summary['runs'][k]['offline'] for k in names]
            cells = ' | '.join(f'{np.mean([x[f"rmse_{a}"] for x in o]):.3f}' for a in AXES)
            ts = np.mean([summary['runs'][k]['train_seconds'] or 0 for k in names])
            L.append(f'| {R_NAME[m]} | {n} | {cells} | {np.mean([x["false_frac"] for x in o]) * 100:.1f} | '
                     f'{np.mean([x["gate_acc"] for x in o]) * 100:.0f} | {ts:.0f} |')
    L.append('')

    def judge_p99(names: list[str]) -> tuple[float, str]:
        """제어 장치 p99 (latency 단계, GPU 우선). 없으면 eval의 CPU 1스레드 p99 최댓값."""
        keys = sorted({t for k in names for t in summary['runs'][k]['latency']}, key=latency_rank)
        for t in keys:
            v = [summary['runs'][k]['latency'][t] for k in names if t in summary['runs'][k]['latency']]
            if v:
                dev = v[0].get('device_name') or t
                lab = v[0].get('label')
                return float(max(x['p99_ms'] for x in v)), f'{dev}, {lab}' if lab else dev
        return float(np.max(agg(names, 'test_A', 'res_p99_ms'))), 'CPU 1스레드 (eval)'

    lat_rows = []
    for m in models:
        for n in judge_sizes:
            for k in [run_name(m, n, s) for s in seeds if run_name(m, n, s) in summary['runs']]:
                for t, v in summary['runs'][k]['latency'].items():
                    mem = (f'{v["gpu_mem_used_mb_max"] / 1024:.1f} / {v["gpu_mem_total_mb"] / 1024:.0f}'
                           if 'gpu_mem_used_mb_max' in v else '-')
                    util = f'{v["gpu_util_pct_max"]:.0f}' if 'gpu_util_pct_max' in v else '-'
                    lat_rows.append(f'| {R_NAME[m]} | {n} | {v.get("device_name", t)} | {v.get("label") or "-"} | '
                                    f'{v.get("n", 0)} | {v.get("p50_ms", float("nan")):.1f} | '
                                    f'{v.get("p99_ms", float("nan")):.1f} | {v.get("max_ms", float("nan")):.1f} | '
                                    f'{mem} | {util} |')
    if lat_rows:
        L += ['## 제어 장치 추론 시간', '',
              f'잔차 모델을 제어 장치에 올리고 R0 시험 A 관측을 {summary_period(summary)} 주기로 넣어 잰 한 번 부르는 시간 '
              '(입력 복사·결과 동기화 포함, 첫 호출 준비 시간 제외). Diffusion은 4주기마다 한 번 샘플을 뽑으므로 p99가 그 시간. '
              '이름표 isaac = Isaac 렌더를 켠 채 같은 PC에서 잰 값 (채택 판단에 먼저 씀). GPU 메모리·사용률은 재는 동안 '
              'nvidia-smi 최댓값 (PC 전체).', '',
              '| 모델 | 학습 수 | 장치 | 이름표 | 호출 수 | p50 ms | p99 ms | 최대 ms | GPU 메모리 GB | GPU 사용률 % |',
              '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |', *lat_rows, '']

    verdict = {}
    L += ['## 채택 판단 (R1 MLP 대비)', '',
          '| 모델 | 학습 수 | 높이·작업각 오차 감소 | 쥔 시간 감소 | 헛보정 차 %p | CPU p99 ms (참고) | 제어 장치 p99 ms | 통과 |',
          '| --- | --- | --- | --- | --- | --- | --- | --- |']
    for n in judge_sizes:
        ref = [run_name('mlp', n, s) for s in seeds if run_name('mlp', n, s) in summary['runs']]
        ref = [k for k in ref if summary['runs'][k]['test_A']]
        if not ref:
            continue
        rh, rw = np.mean(agg(ref, 'test_A', 'height')), np.mean(agg(ref, 'test_A', 'work'))
        rf = np.mean(agg(ref, 'test_A', 'res_false_frac'))
        ref_op = [k for k in ref if summary['runs'][k]['test_A_op']]
        rc = np.mean(agg(ref_op, 'test_A_op', 'clutch_frac')) if ref_op else float('nan')
        for m in models:
            if m == 'mlp':
                continue
            names = [run_name(m, n, s) for s in seeds if run_name(m, n, s) in summary['runs']]
            names = [k for k in names if summary['runs'][k]['test_A']]
            if not names:
                continue
            red = 0.5 * ((1 - np.mean(agg(names, 'test_A', 'height')) / rh) + (1 - np.mean(agg(names, 'test_A', 'work')) / rw))
            opn = [k for k in names if summary['runs'][k]['test_A_op']]
            cred = (1 - np.mean(agg(opn, 'test_A_op', 'clutch_frac')) / rc) if opn and rc > 0 else float('nan')
            fd = (np.mean(agg(names, 'test_A', 'res_false_frac')) - rf) * 100
            p99_cpu = float(np.max(agg(names, 'test_A', 'res_p99_ms')))
            p99, dev = judge_p99(names)
            ok = bool((red >= 0.10 or (math.isfinite(cred) and cred >= 0.20)) and fd <= 1.0 and p99 <= P99_MS)
            verdict[f'{m}_n{n}'] = {'err_reduction': red, 'clutch_reduction': cred, 'false_diff_pp': fd, 'p99_ms': p99,
                                    'p99_device': dev, 'p99_cpu_ms': p99_cpu, 'pass': ok}
            L.append(f'| {R_NAME[m]} | {n} | {red * 100:+.0f}% | '
                     + (f'{cred * 100:+.0f}%' if math.isfinite(cred) else '-')
                     + f' | {fd:+.1f} | {p99_cpu:.1f} | {p99:.1f} ({dev}) | {"예" if ok else "아니요"} |')
    summary['verdict'] = verdict
    L.append('')
    return '\n'.join(L), summary


# ---------------------------------------------------------------- 실행

def main(argv=None):
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(encoding='utf-8')
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--stage', default='all', help='data,train,eval,latency,unseen,report 중 쉼표로 (기본 all)')
    ap.add_argument('--policy', help='경로 오차 보정 모델 (기본 <실험>/runs/base-v1/policy.pt)')
    ap.add_argument('--base-tag', default='base-v1', help="고정한 경로 오차 보정 모델 이름 (''이면 확인 안 함)")
    ap.add_argument('--scenarios', help='시나리오 폴더 (기본 <실험>/batch)')
    ap.add_argument('--cam-bias', default='0,0.5,1,0', help='고정 치우침 [mm, mm, deg, deg] (기본 높이 0.5 mm, 작업각 1°)')
    ap.add_argument('--random-bias', default='0.5,0.5,1,1', help='시험 B 에피소드별 치우침 ± [mm, mm, deg, deg]')
    ap.add_argument('--operator', default='standard')
    ap.add_argument('--train-pick', type=int, default=100, help='학습 기록 시편군마다 (기본 100 → 400개)')
    ap.add_argument('--val-pick', type=int, default=10)
    ap.add_argument('--test-pick', type=int, default=12, help='시험 시편군마다 (기본 12 → 48개)')
    ap.add_argument('--models', default=','.join(MODELS))
    ap.add_argument('--sizes', default='25,50,100,200,400', help='학습 기록 수')
    ap.add_argument('--seeds', default='0,1,2')
    ap.add_argument('--op-sizes', default='50,100', help='작업자 닫힌 루프를 돌릴 학습 수')
    ap.add_argument('--op-seeds', default='0', help='작업자 닫힌 루프를 돌릴 시드')
    ap.add_argument('--op-residual-off', default='0',
                    help='작업자 닫힌 루프에서 초기화 버튼 뒤 잔차를 끄는 시간 [s], 쉼표로 여럿 (기본 0 = 사람 몫만 지움, '
                         '0,3이면 예전 규칙도)')
    ap.add_argument('--judge-sizes', default='50,100')
    ap.add_argument('--unseen-bias', default=UNSEEN_BIAS,
                    help='unseen 단계: 학습에 안 쓴 고정 치우침 묶음, 세미콜론으로 여럿 [mm, mm, deg, deg] (빈 값이면 안 함)')
    ap.add_argument('--unseen-op', type=int, default=1, help='unseen 단계에서 가상 작업자 닫힌 루프도 돌림 (0이면 작업자 없음만)')
    ap.add_argument('--jobs', type=int, default=8, help='에피소드 병렬 프로세스 수')
    ap.add_argument('--train-jobs', type=int, default=1, help='동시에 학습할 모델 수 (GPU면 1)')
    ap.add_argument('--device', default='auto')
    ap.add_argument('--latency-device', default='auto', help='추론 시간을 잴 제어 장치 (auto = CUDA 있으면 cuda, cpu)')
    ap.add_argument('--latency-calls', type=int, default=600, help='잴 호출 수 (기본 600 = 10 Hz로 1분)')
    ap.add_argument('--latency-warmup', type=int, default=20)
    ap.add_argument('--latency-period', type=float, default=0.1, help='호출 주기 [s] (0이면 연달아)')
    ap.add_argument('--latency-label', default='',
                    help='추론 시간 결과 이름표 (Isaac 렌더를 켠 채 잴 때 isaac → latency_cuda_isaac.json, 판단에 먼저 씀)')
    ap.add_argument('--steps-scale', type=float, default=1.0, help='학습 단계 배율 (시험용으로 줄일 때)')
    paths.add_exp_arg(ap)
    args = ap.parse_args(argv)
    if not args.exp:
        ap.error('--exp가 필요합니다')
    X = str(paths.exp_dir(args.exp))
    policy = args.policy or os.path.join(X, 'runs', 'base-v1', 'policy.pt')
    scen = args.scenarios or os.path.join(X, 'batch')
    stages = ({'data', 'train', 'eval', 'latency', 'unseen', 'report'} if args.stage == 'all'
              else set(args.stage.split(',')))
    unseen = unseen_list(args.unseen_bias)
    models = [m for m in args.models.split(',') if m]
    sizes, seeds = ints(args.sizes), ints(args.seeds)
    op_sizes, op_seeds, judge = ints(args.op_sizes), ints(args.op_seeds), ints(args.judge_sizes)
    op_offs = [float(x) for x in args.op_residual_off.split(',') if x]
    py = sys.executable
    logs = os.path.join(X, 'logs')
    os.makedirs(logs, exist_ok=True)
    ep = os.path.join(X, 'episodes')
    runs = os.path.join(X, 'runs')
    kin = [py, '-m', 'learning.shared_kinematic', '--policy', policy, '--scenarios', scen,
           '--cam-bias', args.cam_bias, '--exp', args.exp, '--jobs', str(args.jobs)]
    if args.base_tag:
        kin += ['--base-tag', args.base_tag]
    t0 = time.time()

    cfg_path = os.path.join(runs, 'R0', 'config.json')
    data_cfg = {'test_pick': args.test_pick, 'cam_bias': args.cam_bias, 'random_bias': args.random_bias,
                'operator': args.operator, 'train_pick': args.train_pick, 'val_pick': args.val_pick}
    if 'data' not in stages and os.path.isfile(cfg_path):
        # 시험 묶음은 data 단계에서 정해진다: 뒤 단계는 그때 설정을 쓴다 (작업자 닫힌 루프가 R0와 같은 시험을 돌도록)
        old = load_json(cfg_path)
        for k in ('test_pick', 'cam_bias', 'random_bias', 'operator', 'train_pick', 'val_pick'):
            if old.get(k) is not None and str(old[k]) != str(getattr(args, k)):
                print(f'주의: --{k.replace("_", "-")} {getattr(args, k)} 대신 data 단계 값 {old[k]}을 씀')
                setattr(args, k, old[k])
        kin[kin.index('--cam-bias') + 1] = args.cam_bias
    if 'data' in stages:
        os.makedirs(os.path.dirname(cfg_path), exist_ok=True)
        with open(cfg_path, 'w', encoding='utf-8') as f:
            json.dump(data_cfg, f, ensure_ascii=False, indent=1)
        if policy not in RULES and not os.path.isfile(policy):
            sys.exit(f'경로 오차 보정 모델이 없음: {policy} (docs/policies.md의 Release base-policy-v1 policy.pt)')
        sh(kin + ['--split', 'train', '--pick', str(args.train_pick), '--operator', args.operator,
                  '--out', os.path.join(ep, 'train_standard')], os.path.join(logs, 'data.log'))
        sh(kin + ['--split', 'val', '--pick', str(args.val_pick), '--operator', args.operator,
                  '--out', os.path.join(ep, 'val_standard')], os.path.join(logs, 'data.log'))
        for name, extra in (('test_A', ['--operator', 'none']), ('test_A_op', ['--operator', args.operator]),
                            ('test_B', ['--operator', 'none', '--cam-bias-random', args.random_bias])):
            sh(kin + ['--split', 'test', '--pick', str(args.test_pick), *extra, '--out', os.path.join(runs, 'R0', name)],
               os.path.join(logs, 'data.log'))
        print(f'data 끝 ({time.time() - t0:.0f} s)', flush=True)

    if 'train' in stages:
        from .train_residual import DEFAULT_STEPS
        cmds = []
        for n in sizes:
            for m in models:
                for s in seeds:
                    out = os.path.join(runs, run_name(m, n, s))
                    if os.path.isfile(os.path.join(out, 'residual.pt')):
                        continue
                    c = [py, '-m', 'learning.train_residual', os.path.join(ep, 'train_standard'),
                         '--val', os.path.join(ep, 'val_standard'), '--model', m, '--max-train', str(n),
                         '--seed', str(s), '--out', out, '--exp', args.exp, '--device', args.device,
                         '--steps', str(max(10, int(DEFAULT_STEPS[m] * args.steps_scale)))]
                    if args.train_jobs > 1:
                        c += ['--threads', str(max(1, (os.cpu_count() or 4) // args.train_jobs))]
                    cmds.append(c)
        print(f'학습 {len(cmds)}개', flush=True)
        if args.train_jobs > 1:
            with ThreadPoolExecutor(args.train_jobs) as pool:
                list(pool.map(lambda c: sh(c, os.path.join(logs, 'train.log')), cmds))
        else:
            for c in cmds:
                sh(c, os.path.join(logs, 'train.log'))
        print(f'train 끝 ({time.time() - t0:.0f} s)', flush=True)

    if 'eval' in stages:
        for k in ('test_A', 'test_B'):
            p = os.path.join(runs, 'R0', f'replay_{k}.json')
            if not os.path.isfile(p):
                with open(p, 'w', encoding='utf-8') as f:
                    json.dump(replay_eval(os.path.join(runs, 'R0', k), None, args.jobs), f, ensure_ascii=False, indent=1)
        for n in sizes:
            for m in models:
                for s in seeds:
                    d = os.path.join(runs, run_name(m, n, s))
                    rp = os.path.join(d, 'residual.pt')
                    if not os.path.isfile(rp):
                        continue
                    for k in ('test_A', 'test_B'):
                        p = os.path.join(d, f'replay_{k}.json')
                        if os.path.isfile(p) and os.path.getmtime(p) > os.path.getmtime(rp):
                            continue
                        t1 = time.time()
                        res = replay_eval(os.path.join(runs, 'R0', k), rp, args.jobs)
                        with open(p, 'w', encoding='utf-8') as f:
                            json.dump(res, f, ensure_ascii=False, indent=1)
                        g = res['groups'].get('all', {})
                        print(f'  {run_name(m, n, s)} {k}: 높이 {g.get("height", float("nan")):.3f} mm, '
                              f'작업각 {g.get("work", float("nan")):.3f}° ({time.time() - t1:.0f} s)', flush=True)
                    if n in op_sizes and s in op_seeds:
                        for v in op_offs:
                            sh(kin + ['--split', 'test', '--pick', str(args.test_pick), '--operator', args.operator,
                                      '--residual', rp, '--residual-off', f'{v:g}', '--out', os.path.join(d, op_dir(v))],
                               os.path.join(logs, 'eval.log'))
        print(f'eval 끝 ({time.time() - t0:.0f} s)', flush=True)

    if 'latency' in stages:
        from .residual_policy import resolve_device
        dev = resolve_device(args.latency_device)
        r0a = os.path.join(runs, 'R0', 'test_A')
        for n in judge:
            for m in models:
                d = os.path.join(runs, run_name(m, n, seeds[0]))
                rp = os.path.join(d, 'residual.pt')
                p = os.path.join(d, f'latency_{latency_tag(dev, args.latency_label)}.json')
                if not os.path.isfile(rp) or (os.path.isfile(p) and os.path.getmtime(p) > os.path.getmtime(rp)):
                    continue
                res = latency_bench(rp, r0a, dev, args.latency_calls, args.latency_warmup, args.latency_period,
                                    args.latency_label)
                with open(p, 'w', encoding='utf-8') as f:
                    json.dump(res, f, ensure_ascii=False, indent=1)
                mem = (f', GPU 메모리 최대 {res["gpu_mem_used_mb_max"] / 1024:.1f} GB'
                       if 'gpu_mem_used_mb_max' in res else '')
                print(f'  {run_name(m, n, seeds[0])} 추론 ({res["device_name"]}): p50 {res["p50_ms"]:.1f} ms, '
                      f'p99 {res["p99_ms"]:.1f} ms{mem}', flush=True)
        print(f'latency 끝 ({time.time() - t0:.0f} s)', flush=True)

    if 'unseen' in stages and unseen:
        def kin_bias(b):
            c = list(kin)
            c[c.index('--cam-bias') + 1] = b
            return c
        for b in unseen:
            t = unseen_tag(b)
            sets = [(f'test_{t}', ['--operator', 'none'])]
            if args.unseen_op:
                sets.append((f'test_{t}_op', ['--operator', args.operator]))
            for name, extra in sets:
                sh(kin_bias(b) + ['--split', 'test', '--pick', str(args.test_pick), *extra,
                                  '--out', os.path.join(runs, 'R0', name)], os.path.join(logs, 'unseen.log'))
            p = os.path.join(runs, 'R0', f'replay_test_{t}.json')
            if not os.path.isfile(p):
                with open(p, 'w', encoding='utf-8') as f:
                    json.dump(replay_eval(os.path.join(runs, 'R0', f'test_{t}'), None, args.jobs), f,
                              ensure_ascii=False, indent=1)
            for n in sizes:
                for m in models:
                    for s in seeds:
                        d = os.path.join(runs, run_name(m, n, s))
                        rp = os.path.join(d, 'residual.pt')
                        if not os.path.isfile(rp):
                            continue
                        p = os.path.join(d, f'replay_test_{t}.json')
                        if not (os.path.isfile(p) and os.path.getmtime(p) > os.path.getmtime(rp)):
                            res = replay_eval(os.path.join(runs, 'R0', f'test_{t}'), rp, args.jobs)
                            with open(p, 'w', encoding='utf-8') as f:
                                json.dump(res, f, ensure_ascii=False, indent=1)
                            g = res['groups'].get('all', {})
                            print(f'  {run_name(m, n, s)} {t}: 높이 {g.get("height", float("nan")):.3f} mm, '
                                  f'작업각 {g.get("work", float("nan")):.3f}°', flush=True)
                        if args.unseen_op and n in op_sizes and s in op_seeds:
                            sh(kin_bias(b) + ['--split', 'test', '--pick', str(args.test_pick), '--operator', args.operator,
                                              '--residual', rp, '--out', os.path.join(d, f'test_{t}_op')],
                               os.path.join(logs, 'unseen.log'))
        print(f'unseen 끝 ({time.time() - t0:.0f} s)', flush=True)

    if 'report' in stages:
        desc = (f'경로 오차 보정 모델 {args.base_tag}, 고정 치우침 {args.cam_bias} [mm, mm, deg, deg], 작업자 {args.operator}, '
                f'학습 기록 시편군마다 {args.train_pick}개(합 {4 * int(args.train_pick)}개) 중 앞 N개, '
                f'시험 시편군마다 {args.test_pick}개, '
                f'시험 B 에피소드별 치우침 ±{args.random_bias}.')
        rep_unseen = unseen + [b for b in unseen_found(runs) if b not in unseen]
        text, summary = build_report(X, models, sizes, seeds, op_sizes, op_seeds, judge, desc, op_offs, rep_unseen)
        with open(os.path.join(X, 'report.md'), 'w', encoding='utf-8') as f:
            f.write(text)
        with open(os.path.join(X, 'residual_summary.json'), 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=1)
        print(text)
        print(f'보고서: {os.path.join(X, "report.md")}')
    paths.record_stage(args.exp, f'residual_experiment:{args.stage}', models=models, sizes=sizes, seeds=seeds,
                       op_sizes=op_sizes, op_seeds=op_seeds, cam_bias=args.cam_bias, random_bias=args.random_bias,
                       operator=args.operator, train_pick=args.train_pick, test_pick=args.test_pick,
                       unseen_bias=unseen, latency_label=args.latency_label)
    return 0


if __name__ == '__main__':
    sys.exit(main() or 0)
