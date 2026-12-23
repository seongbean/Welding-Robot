#!/usr/bin/env python3
"""잔차 모델 학습: 공유 제어 기록(합성 개입 또는 실제 리더) → MLP / 묶음 MLP / ACT / Diffusion 잔차.

docs/residual-imitation.md "구현 순서" 3. 경로 오차 보정 모델(base-v1)은 고정이고, 잔차는 그 위에 사람이 더한 보정
(정답 = 기록의 shared_c, residual_frames)을 배운다. 네 모델을 같은 입력·정답·표본 추출로 학습한다.

사용법 (저장소 루트에서, torch 필요)
  X=outputs/experiments/20261217-residual-cam
  python -m learning.train_residual $X/episodes/train_standard --val $X/episodes/val_standard \\
      --model diffusion --max-train 50 --seed 0 --exp 20261217-residual-cam      # → <실험>/runs/diffusion_n50_s0
  python -m learning.train_residual <기록 폴더> --model mlp --out runs/res_mlp

- 기록 폴더: learning.shared_kinematic 또는 sim_bridge/shared_to_sim.py의 *.npz (.failed.npz는 뺌). 여러 개 가능.
  처음 읽을 때 기록마다 residual_frames를 계산해 <폴더>/frames/residual_frames.npz에 저장하고 다음부터는 그것을 쓴다.
- 입력: 경로 오차 보정 모델과 같은 관측 57개(section, profile, progress, mode) + base_c 4개, 학습 세트로 정규화 (표준편차 0.01 미만인
  입력은 나누지 않고, 정규화한 값은 ±10으로 자름. 토치 근처 유효 표시처럼 학습에서 늘 1이던 값이 시험에서 0이 되면 튀지 않게).
  Diffusion은 직전 주기까지 2프레임. 토치 자세·공유 제어 보정·직전 잔차는 넣지 않는다.
- 정답: 앞으로 H 주기 묶음 (chunk_labels), 축별 한도(±5 mm, ±10°)로 나눠 [-1, 1]. 클러치 직전 2초(keep 거짓)는 뺀다.
  게이트 정답 = 그 주기 정답이 0이 아님.
- 표본: 보정이 걸린 프레임과 아닌 프레임을 반반 뽑는다 (Sirius). 한쪽뿐이면 고르게.
- --max-train N: 학습 기록 N개만 (시편군 고르게, 강도 비율 유지, 작은 N이 큰 N에 포함됨. 고르는 순서는 시드와 무관).
- 학습 중 --eval-every마다 검증 프레임에서 첫 실행 칸 L1(정규화 단위)을 재서 가장 좋은 가중치를 남긴다
  (Diffusion은 EMA 가중치, DDIM 10단계 샘플 1개). 검증 기록(--val)이 없으면 학습 기록의 10%를 떼어 쓴다.
- 끝나면 실행기(learning/residual_policy.py)로 검증 기록을 에피소드째 돌려 오프라인 지표를 train_log.json에 남긴다:
  축별 RMS(실행 잔차 − 정답), 헛보정 비율(정답이 기준 아래인데 잔차가 기준 넘음), 게이트 정확도, CPU 추론 시간 p50·p99
  (스레드 1개).
출력: <out>/residual.pt (가중치, 정규화, 설정), <out>/train_log.json.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

from common import paths

from .features import GROUPS, load_episode
from .shared_control import chunk_labels, residual_frames

OBS_GROUPS = ('section', 'profile', 'progress', 'mode')
OBS_NAMES_RES = [n for g in OBS_GROUPS for n in GROUPS[g]]
LIMIT = np.array([5.0, 5.0, 10.0, 10.0])
DEFAULT_STEPS = {'mlp': 3000, 'chunk_mlp': 3000, 'act': 4000, 'diffusion': 6000}
DEFAULT_LR = {'mlp': 1e-3, 'chunk_mlp': 1e-3, 'act': 1e-4, 'diffusion': 3e-4}
CACHE_VERSION = 1


SD_MIN = 0.01         # 정규화: 표준편차가 이보다 작은 입력은 나누지 않음
Z_CLIP = 10.0         # 정규화한 입력을 ±Z_CLIP으로 자름 (학습에 없던 값이 튀지 않게)


def normalize(x: np.ndarray, mu, sd) -> np.ndarray:
    return np.clip((x - mu) / sd, -Z_CLIP, Z_CLIP).astype(np.float32)


def record_files(folder: str) -> list[str]:
    return sorted(p for p in glob.glob(os.path.join(folder, '*.npz')) if not p.endswith('.failed.npz'))


def spread_order(items: list[tuple[str, str, str]]) -> list[str]:
    """(이름, 시편군, 강도) → 앞에서 N개를 자르면 시편군이 고르고 강도 비율이 유지되는 순서.
    시편군·강도마다 이름순으로 (순번 + 0.5) / 개수를 매겨 시편군 안 순서를 정하고, 시편군들을 번갈아 놓는다.
    같은 목록이면 늘 같은 순서라 작은 N이 큰 N에 포함된다."""
    fams: dict[str, list] = {}
    for name, fam, kind in sorted(items):
        fams.setdefault(fam, []).append((name, kind))
    per_fam = []
    for fam in sorted(fams):
        by_kind: dict[str, list] = {}
        for name, kind in fams[fam]:
            by_kind.setdefault(kind, []).append(name)
        keyed = [((i + 0.5) / len(v), kind, name) for kind, v in by_kind.items() for i, name in enumerate(v)]
        per_fam.append([name for _, _, name in sorted(keyed)])
    out = []
    for i in range(max((len(v) for v in per_fam), default=0)):
        out += [v[i] for v in per_fam if i < len(v)]
    return out


def load_frames(folder: str, pre_drop_s: float = 2.0) -> dict:
    """기록 폴더 → 프레임 묶음 (residual_frames를 기록마다 계산, 폴더/frames/residual_frames.npz에 저장)."""
    files = record_files(folder)
    names = [os.path.basename(p) for p in files]
    stamp = [os.path.getmtime(p) for p in files]
    cache = os.path.join(folder, 'frames', 'residual_frames.npz')
    if os.path.isfile(cache):
        d = np.load(cache, allow_pickle=False)
        if (int(d['version']) == CACHE_VERSION and [str(n) for n in d['files']] == names
                and np.allclose(d['mtime'], stamp) and float(d['pre_drop_s']) == pre_drop_s):
            return {k: d[k] for k in d.files}
    keys = ('obs', 'base_c', 'label', 'residual_c', 'clutch', 'human', 'keep', 'residual_off', 't')
    acc: dict[str, list] = {k: [] for k in keys}
    ep, fam, kind, split = [], [], [], []
    for e, p in enumerate(files):
        rec, scn, _ = load_episode(p)
        if 'shared_c' not in rec and 'human_c' not in rec:
            raise SystemExit(f'{p}: 공유 제어 기록이 아닙니다')
        fr = residual_frames(rec, pre_drop_s)
        for k in keys:
            acc[k].append(np.asarray(fr[k]))
        ep.append(np.full(len(fr['t']), e))
        epi = scn.get('episode', {})
        fam.append(scn['geometry'].get('joint', 'fillet_t'))
        kind.append(epi.get('kind', ''))
        split.append(epi.get('split', ''))
    out = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in acc.items()}
    out['obs'] = out['obs'].astype(np.float32).reshape(-1, 61)
    out.update(ep=np.concatenate(ep) if ep else np.zeros(0, int), files=np.array(names), family=np.array(fam),
               kind=np.array(kind), split=np.array(split), mtime=np.array(stamp), version=np.array(CACHE_VERSION),
               pre_drop_s=np.array(pre_drop_s))
    os.makedirs(os.path.dirname(cache), exist_ok=True)
    np.savez_compressed(cache, **out)
    return out


def merge_frames(parts: list[dict]) -> dict:
    """여러 폴더의 프레임 묶음 → 하나 (에피소드 번호를 이어 붙임, 파일 이름 앞에 폴더 번호)."""
    if len(parts) == 1:
        return parts[0]
    out: dict = {}
    off = 0
    for i, d in enumerate(parts):
        d = dict(d)
        d['ep'] = d['ep'] + off
        d['files'] = np.array([f'{i}:{n}' for n in d['files']])
        off += len(parts[i]['files'])
        for k, v in d.items():
            if k in ('version', 'pre_drop_s'):
                out[k] = v
            else:
                out.setdefault(k, []).append(v)
    return {k: (np.concatenate(v) if isinstance(v, list) else v) for k, v in out.items()}


def obs_cols() -> np.ndarray:
    from .features import OBS_NAMES
    return np.array([OBS_NAMES.index(n) for n in OBS_NAMES_RES])


def build_arrays(fr: dict, eps: list[int], H: int) -> dict:
    """에피소드들 → 입력 x (n, 61) 비정규화, 직전 주기 입력 번호 prev (n,), 정답 묶음 y (n, H, 4) [-1,1], 칸 표시 m (n, H),
    게이트 g (n,), 표본 가능 keep (n,)."""
    cols = obs_cols()
    X, Y, M, G, K, P, E = [], [], [], [], [], [], []
    n0 = 0
    for e in eps:
        sel = np.flatnonzero(fr['ep'] == e)
        if not len(sel):
            continue
        lab = np.clip(fr['label'][sel] / LIMIT, -1, 1)
        keep = fr['keep'][sel].astype(bool)
        y, m = chunk_labels(lab, H, keep)
        X.append(np.c_[fr['obs'][sel][:, cols], fr['base_c'][sel]].astype(np.float32))
        Y.append(y.astype(np.float32))
        M.append(m)
        G.append(fr['human'][sel].astype(bool))
        K.append(keep)
        P.append(n0 + np.r_[0, np.arange(len(sel) - 1)])
        E.append(np.full(len(sel), e))
        n0 += len(sel)

    def cat(v, shape):
        return np.concatenate(v) if v else np.zeros(shape)
    return {'x': cat(X, (0, 61)).astype(np.float32), 'y': cat(Y, (0, H, 4)).astype(np.float32),
            'm': cat(M, (0, H)).astype(bool), 'g': cat(G, (0,)).astype(bool), 'keep': cat(K, (0,)).astype(bool),
            'prev': cat(P, (0,)).astype(int), 'ep': cat(E, (0,)).astype(int)}


def sample_weights(a: dict) -> np.ndarray:
    """보정 프레임과 비보정 프레임을 반반 (keep 거짓은 0)."""
    w = a['keep'].astype(float)
    g = a['g'] & a['keep']
    p = g.sum() / max(w.sum(), 1)
    if 0 < p < 1:
        w = np.where(g, 0.5 / p, 0.5 / (1 - p)) * a['keep']
    return w / max(w.sum(), 1e-12)


def stack_obs(a: dict, idx: np.ndarray, n_obs: int, x_norm: np.ndarray) -> np.ndarray:
    if n_obs == 1:
        return x_norm[idx][:, None]
    return np.stack([x_norm[a['prev'][idx]], x_norm[idx]], 1)


def offline_eval(policy_path: str, fr: dict, eps: list[int], thr=(0.2, 0.2, 0.5, 0.5), max_eps: int | None = None) -> dict:
    """실행기로 검증 에피소드를 처음부터 끝까지 돌려 (묶음 이어 붙이기·게이트 포함) 정답과 비교."""
    from .residual_policy import ResidualPolicy, timing_summary
    pol = ResidualPolicy(policy_path, threads=1)
    C, L, Gp, Gt, keep = [], [], [], [], []
    for e in eps[:max_eps] if max_eps else eps:
        sel = np.flatnonzero(fr['ep'] == e)
        pol.reset()
        for i in sel:
            out = pol(fr['obs'][i], fr['base_c'][i])
            C.append(out['c'])
            Gp.append(out['gate'])
        L.append(fr['label'][sel])
        Gt.append(fr['human'][sel])
        keep.append(fr['keep'][sel])
    if not C:
        return {}
    C, L = np.array(C), np.concatenate(L)
    keep = np.concatenate(keep).astype(bool)
    Gp, Gt = np.array(Gp), np.concatenate(Gt).astype(bool)
    thr = np.asarray(thr)
    C, L, Gp, Gt = C[keep], L[keep], Gp[keep], Gt[keep]
    out = {'n_frames': int(len(C)), 'false_frac': float(((np.abs(L) < thr) & (np.abs(C) > thr)).any(1).mean()),
           'gate_acc': float(((Gp > 0.5) == Gt).mean()), 'label_active_frac': float(Gt.mean()),
           'timing': timing_summary(pol.timings)}
    for j, n in enumerate(('lateral', 'height', 'work', 'travel')):
        out[f'rmse_{n}'] = float(np.sqrt(np.mean((C[:, j] - L[:, j]) ** 2)))
        out[f'label_rms_{n}'] = float(np.sqrt(np.mean(L[:, j] ** 2)))
    return out


def main(argv=None):
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(encoding='utf-8')
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('data', nargs='+', help='공유 제어 기록 폴더 (*.npz)')
    ap.add_argument('--model', default='diffusion', help='mlp | chunk_mlp | act | diffusion')
    ap.add_argument('--val', nargs='*', help='검증 기록 폴더 (없으면 학습 기록 10%%)')
    ap.add_argument('--max-train', type=int, help='학습 기록 N개만 (시편군 고르게, 작은 N ⊂ 큰 N)')
    ap.add_argument('--H', type=int, help='묶음 길이 (기본 mlp 1, chunk_mlp·act 10, diffusion 16)')
    ap.add_argument('--n-exec', type=int, default=4, help='Diffusion 실행 칸 수 (기본 4 = 0.4초)')
    ap.add_argument('--steps', type=int, help='학습 단계 (기본 mlp·chunk_mlp 3000, act 4000, diffusion 6000)')
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--width', type=int, help='ACT 모델 폭 (기본 64)')
    ap.add_argument('--lr', type=float)
    ap.add_argument('--eval-every', type=int, default=500)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--device', default='auto', help='auto | cpu | cuda (추론 시간은 늘 CPU로 잰다)')
    ap.add_argument('--threads', type=int, help='CPU 학습 스레드 수 (torch.set_num_threads)')
    ap.add_argument('--pre-drop', type=float, default=2.0, help='클러치 직전 뺄 시간 [s]')
    ap.add_argument('--offline-eps', type=int, default=40, help='오프라인 지표에 쓸 검증 기록 최대 개수')
    ap.add_argument('--run', help='결과 폴더 이름 (기본 <model>_n<N>_s<seed>)')
    ap.add_argument('--out', help='출력 폴더 (기본: --exp면 <실험>/runs/<run>, 아니면 outputs/scratch/residual/<run>)')
    ap.add_argument('--overwrite', action='store_true', help='residual.pt가 있어도 다시 학습')
    paths.add_exp_arg(ap)
    args = ap.parse_args(argv)

    import torch

    from .residual_nets import DEFAULT_H, DEFAULT_OBS_STEPS, MODELS, build
    if args.model not in MODELS:
        ap.error(f'--model: {", ".join(MODELS)}')
    run = args.run or f'{args.model}_n{args.max_train or "all"}_s{args.seed}'
    out = args.out or str(paths.exp_dir(args.exp, 'runs') / run if args.exp else paths.scratch_dir('residual', run))
    if os.path.isfile(os.path.join(out, 'residual.pt')) and not args.overwrite:
        print(f'이미 있음, 건너뜀: {out}/residual.pt (--overwrite로 다시)')
        return 0
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    if args.threads:
        torch.set_num_threads(args.threads)
    dev = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available() else
                       ('cpu' if args.device == 'auto' else args.device))
    H = args.H or DEFAULT_H[args.model]
    n_obs = DEFAULT_OBS_STEPS[args.model]
    steps = args.steps or DEFAULT_STEPS[args.model]
    lr = args.lr or DEFAULT_LR[args.model]

    fr = merge_frames([load_frames(d, args.pre_drop) for d in args.data])
    items = [(str(f), str(fam), str(k)) for f, fam, k in zip(fr['files'], fr['family'], fr['kind'])]
    order = spread_order(items)
    pos = {n: i for i, n in enumerate(fr['files'])}
    if args.val:
        frv = merge_frames([load_frames(d, args.pre_drop) for d in args.val])
        train_names = order
        val_eps = list(range(len(frv['files'])))
    else:
        n_val = max(1, len(order) // 10)
        frv, val_eps = fr, [pos[n] for n in order[-n_val:]]
        train_names = order[:-n_val]
    if args.max_train:
        if args.max_train > len(train_names):
            sys.exit(f'학습 기록이 {len(train_names)}개뿐입니다 (--max-train {args.max_train})')
        train_names = train_names[:args.max_train]
    train_eps = [pos[n] for n in train_names]
    tr = build_arrays(fr, train_eps, H)
    va = build_arrays(frv, val_eps, H)
    mu = tr['x'][tr['keep']].mean(0)
    sd = tr['x'][tr['keep']].std(0)
    sd = np.where(sd < SD_MIN, 1.0, sd)        # 학습에서 거의 안 변한 입력(예: 토치 근처 유효 표시)은 키우지 않음
    xn_tr = normalize(tr['x'], mu, sd)
    xn_va = normalize(va['x'], mu, sd)
    w = sample_weights(tr)
    print(f'{args.model}: 학습 기록 {len(train_eps)}개 프레임 {int(tr["keep"].sum())} (보정 프레임 '
          f'{tr["g"][tr["keep"]].mean() * 100:.0f}%), 검증 기록 {len(val_eps)}개, H {H}, 단계 {steps}, 장치 {dev}', flush=True)

    cfg = {'model': args.model, 'H': H, 'n_obs': n_obs, 'n_exec': args.n_exec, 'obs_names': OBS_NAMES_RES,
           'inputs': 'obs57 + base_c', 'limit': LIMIT.tolist(), 'fps': 10, 'seed': args.seed, 'steps': steps, 'lr': lr,
           'batch': args.batch, 'max_train': args.max_train, 'pre_drop_s': args.pre_drop}
    if args.width:
        cfg['d'] = args.width
    net = build(cfg).to(dev)
    ema = None
    if args.model == 'diffusion':
        import copy
        ema = copy.deepcopy(net).eval()
        for p in ema.parameters():
            p.requires_grad_(False)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    warm = min(500, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda k: min(1.0, (k + 1) / max(warm, 1)) * 0.5 * (1 + np.cos(np.pi * min(k, steps) / steps)))

    va_idx = np.flatnonzero(va['keep'])
    if len(va_idx) > 2048:
        va_idx = np.sort(np.random.default_rng(0).choice(va_idx, 2048, replace=False))

    def val_l1(model) -> float:
        model.eval()
        with torch.no_grad():
            x = torch.as_tensor(stack_obs(va, va_idx, n_obs, xn_va), device=dev)
            g = torch.Generator(device=dev).manual_seed(0)
            kw = {'samples': 1, 'steps': 10, 'generator': g} if args.model == 'diffusion' else {}
            pred, _ = model.predict(x, **kw)
            pred = pred[:, 0, 0].cpu().numpy()
        model.train()
        y, m = va['y'][va_idx, 0], va['m'][va_idx, 0]
        return float(np.abs(pred - y)[m].mean()) if m.any() else float('nan')

    hist, best, best_state = [], float('inf'), None
    t0 = time.time()
    net.train()
    for k in range(1, steps + 1):
        idx = rng.choice(len(w), args.batch, p=w)
        x = torch.as_tensor(stack_obs(tr, idx, n_obs, xn_tr), device=dev)
        y = torch.as_tensor(tr['y'][idx], device=dev)
        m = torch.as_tensor(tr['m'][idx], device=dev)
        g = torch.as_tensor(tr['g'][idx], device=dev)
        loss, parts = net.loss(x, y, m, g, torch.ones(len(idx), device=dev))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sched.step()
        if ema is not None:
            d = min(0.999, (1 + k) / (10 + k))
            with torch.no_grad():
                for pe, pn in zip(ema.parameters(), net.parameters()):
                    pe.mul_(d).add_(pn.detach(), alpha=1 - d)
                for be, bn in zip(ema.buffers(), net.buffers()):
                    be.copy_(bn)
        if k % args.eval_every == 0 or k == steps:
            v = val_l1(ema if ema is not None else net)
            hist.append({'step': k, 'loss': float(loss.detach()), **parts, 'val_l1': v, 'seconds': time.time() - t0})
            print(f'  단계 {k}: 손실 {float(loss.detach()):.4f}, 검증 L1 {v:.4f} ({time.time() - t0:.0f} s)', flush=True)
            if v < best:
                best = v
                src = ema if ema is not None else net
                best_state = {kk: vv.detach().cpu().clone() for kk, vv in src.state_dict().items()}
    ck = {'cfg': cfg, 'state': best_state, 'mu': mu.tolist(), 'sd': sd.tolist(),
          'train_files': [str(fr['files'][e]) for e in train_eps]}
    path = os.path.join(out, 'residual.pt')
    torch.save(ck, path)
    off = offline_eval(path, frv, val_eps, max_eps=args.offline_eps)
    log = {'cfg': cfg, 'data': args.data, 'val': args.val, 'train_files': ck['train_files'],
           'n_train_frames': int(tr['keep'].sum()), 'best_val_l1': best, 'history': hist, 'offline': off,
           'train_seconds': time.time() - t0, 'device': str(dev)}
    with open(os.path.join(out, 'train_log.json'), 'w', encoding='utf-8') as f:
        json.dump(log, f, ensure_ascii=False, indent=1)
    paths.record_stage(args.exp, f'train_residual:{run}', model=args.model, data=args.data, val=args.val,
                       max_train=args.max_train, seed=args.seed, out=out)
    tm = off.get('timing', {})
    print(f'저장: {path} (검증 L1 {best:.4f}). 오프라인: 높이 RMSE {off.get("rmse_height", float("nan")):.3f} mm, '
          f'작업각 {off.get("rmse_work", float("nan")):.3f}°, 헛보정 {off.get("false_frac", float("nan")) * 100:.1f}%, '
          f'추론 p99 {tm.get("p99_ms", float("nan")):.1f} ms')
    return 0


if __name__ == '__main__':
    sys.exit(main() or 0)
