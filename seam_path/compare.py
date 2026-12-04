"""고정 카메라 캡처에 ICP를 돌려 잔차를 학습 분포와 비교한다.

학습 데이터(sim_errors)는 ICP 잔차를 config pre_weld.icp_xyz_mm(크기 균등, 방향 랜덤)·icp_rot_deg에서 뽑아
추정 경로 p_est = T_place · ICP 잔차 · p_nom을 만든다. 여기서는 같은 시나리오의 실제 점군(합성 또는 Isaac 렌더)에
ICP를 돌려 잔차 inv(T_place) · T_icp를 재고, 같은 시나리오 형상으로 학습 분포 표본도 만들어 같은 지표로 비교한다.

지표 (캡처마다 하나, 이음매 41점에서 최대 절댓값)
- t_mm, rot_deg: 잔차 이동 크기, 회전 크기 (학습 분포의 icp_xyz_mm, icp_rot_deg와 같은 뜻)
- along / lateral / height [mm]: 추정 경로 좌표계에서 본 (T_place · p_nom) - p_est. 정답 e의 ICP 몫과 같은 정의
- work / travel [deg]: 추정 경로 좌표계에서 본 회전 (정답 rotvec의 ICP 몫)
그리고 측정 쪽만: 국소 단면 어긋남 오차(좌우·높이, 형상 오차 포함 정답 대비), 틈새 폭 오차, ICP rmse, 이음매 방향 사후 표준편차.

    python -m seam_path.compare --captures outputs/experiments/<ID>/captures --exp <ID>      # 캡처 폴더 (하위 폴더 포함)
    python -m seam_path.compare --exp <ID>      # captures/ 와 depth/fixed/ (Isaac receiver --depth-out 고정 카메라) 모두
    python -m seam_path.compare --synthetic 20 --family butt_v --exp <ID> --save-captures    # 합성으로 바로
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import yaml

from common import paths
from sim_errors.part_errors import (PartErrorModel, R_to_rotvec, _rand_dir, _uni, family_cfg, make_T, rotvec_to_R,
                                    sample_scenario)

from .cad import PartCAD, default_cad_gap
from .extract import estimate_seam
from .icp import _inv
from .io import load_capture, save_capture
from .synth import CFG_PATH, PART_CFG, load_camera_cfg, synth_capture

MM, DEG = 1e-3, math.pi / 180
S_GRID = np.linspace(0.0, 1.0, 41)
RIGID = ('t_mm', 'rot_deg', 'along', 'lateral', 'height', 'work', 'travel')


def rigid_metrics(model: PartErrorModel, T_place, T_est, s=S_GRID) -> dict:
    """강체 잔차 지표 (위 설명). model은 시나리오 형상(명목 이음매)만 쓴다."""
    Pn, Rn = model.nominal(s)
    Tp, Te = np.asarray(T_place), np.asarray(T_est)
    pp, pe = Pn @ Tp[:3, :3].T + Tp[:3, 3], Pn @ Te[:3, :3].T + Te[:3, 3]
    Rp, Re = np.einsum('ij,njk->nik', Tp[:3, :3], Rn), np.einsum('ij,njk->nik', Te[:3, :3], Rn)
    e = np.einsum('nji,nj->ni', Re, pp - pe)
    rv = np.array([R_to_rotvec(a.T @ b) for a, b in zip(Re, Rp)])
    E = _inv(Tp) @ Te
    return {'t_mm': float(np.linalg.norm(E[:3, 3]) / MM), 'rot_deg': float(np.linalg.norm(R_to_rotvec(E[:3, :3])) / DEG),
            'along': float(np.abs(e[:, 0]).max() / MM), 'lateral': float(np.abs(e[:, 1]).max() / MM),
            'height': float(np.abs(e[:, 2]).max() / MM), 'work': float(np.abs(rv[:, 0]).max() / DEG),
            'travel': float(np.abs(rv[:, 1]).max() / DEG)}


def training_samples(scn: dict, cfg: dict, n: int, rng: np.random.Generator) -> list[dict]:
    """학습 분포(config icp_xyz_mm·icp_rot_deg)에서 ICP 잔차 n개를 sample_scenario와 같은 방식으로 뽑아 같은 지표로."""
    pre = cfg['pre_weld']
    model = PartErrorModel(json.loads(json.dumps(scn)))
    out = []
    for _ in range(n):
        xyz = _rand_dir(rng) * _uni(rng, pre['icp_xyz_mm']) * MM
        rv = _rand_dir(rng) * _uni(rng, pre['icp_rot_deg']) * DEG
        out.append(rigid_metrics(model, model.T_place, model.T_place @ make_T(rotvec_to_R(rv), xyz)))
    return out


def measure(cap: dict, part_cfg: dict, family: str | None = None) -> dict:
    """캡처 하나: ICP + 국소 단면, 정답 대비 지표."""
    scn = cap['scenario']
    if scn is None or cap['T_place'] is None:
        raise ValueError(f'{cap["path"]}: scenario·T_place가 없어 정답과 비교할 수 없습니다')
    joint = scn['geometry'].get('joint', 'fillet_t')
    cad = PartCAD(scn['geometry'], default_cad_gap(part_cfg, family or joint))
    est = estimate_seam(cap['points'], cad, np.asarray(scn['T_nominal']), view_point=cap['cam_pos'], s=S_GRID)
    model = PartErrorModel(json.loads(json.dumps(scn)))
    model.T_place = np.asarray(cap['T_place'], dtype=float)       # 캡처에 적힌 정답 자세를 그대로 씀
    m = rigid_metrics(model, cap['T_place'], est.T)
    # 국소 단면·틈새: 형상 오차까지 든 실제 이음매와 비교
    pt, _ = model.seam_true(S_GRID, cap['s_arc'])
    e = np.einsum('nji,nj->ni', est.R, pt - est.p)
    d = est.local - e[:, 1:]
    g = est.gap - model.gap(S_GRID, cap['s_arc'])

    def _rms(x):
        x = x[np.isfinite(x)]
        return float(np.sqrt(np.mean(x ** 2)) / MM) if len(x) else None

    E = _inv(np.asarray(cap['T_place'])) @ est.T
    m.update({
        'file': cap['path'], 'joint': joint,
        'resid_xyz_mm': (E[:3, 3] / MM).tolist(), 'resid_rotvec_deg': (R_to_rotvec(E[:3, :3]) / DEG).tolist(),
        'true_lat_h_rms_mm': [float(np.sqrt(np.mean(e[:, k] ** 2)) / MM) for k in (1, 2)],
        'local_err_rms_mm': [_rms(d[:, 0]), _rms(d[:, 1])],
        'local_valid': float(np.isfinite(d).all(axis=1).mean()),
        'gap_err_mean_mm': (float(np.nanmean(g) / MM) if np.isfinite(g).any() else None),
        'gap_err_rms_mm': _rms(g), 'gap_valid': float(np.isfinite(g).mean()),
        'along_std_mm': float(est.std[:, 0].max() / MM),
        **{f'icp_{k}': v for k, v in est.icp.summary().items() if k in ('rmse_mm', 'inlier_frac', 'n_points',
                                                                          'iterations', 'converged', 'n_frozen')},
    })
    return m


def _pct(vals) -> dict:
    v = np.asarray([x for x in vals if x is not None and np.isfinite(x)], dtype=float)
    if not len(v):
        return {}
    return {'p50': float(np.percentile(v, 50)), 'p95': float(np.percentile(v, 95)), 'max': float(v.max()),
            'min': float(v.min())}


def summarize(meas: list[dict], train: list[dict]) -> dict:
    out = {}
    for k in RIGID:
        mv, tv = [m[k] for m in meas], [t[k] for t in train]
        tmax = max(tv) if tv else float('nan')
        out[k] = {'measured': _pct(mv), 'training': _pct(tv),
                  'frac_above_training_max': float(np.mean(np.asarray(mv) > tmax)) if mv else None}
    for k in ('local_err_rms_mm', 'true_lat_h_rms_mm'):
        out[k] = {'lateral': _pct([m[k][0] for m in meas]), 'height': _pct([m[k][1] for m in meas])}
    for k in ('gap_err_mean_mm', 'gap_err_rms_mm', 'gap_valid', 'local_valid', 'along_std_mm', 'icp_rmse_mm',
              'icp_inlier_frac'):
        out[k] = _pct([m[k] for m in meas])
    out['n'] = len(meas)
    return out


def _verdict(row: dict) -> str:
    me, tr = row['measured'], row['training']
    if not me or not tr:
        return ''
    if row['frac_above_training_max'] and row['frac_above_training_max'] > 0.05:
        return '학습 분포보다 큼'
    if me['p95'] < 0.5 * tr['p50']:
        return '학습 분포보다 훨씬 작음'
    return '학습 분포 안'


def markdown(report: dict) -> str:
    lines = ['# ICP 잔차 대 학습 분포', '',
             '캡처마다 이음매 41점 최대 절댓값. 학습 = config icp_xyz_mm·icp_rot_deg에서 같은 시나리오로 뽑은 표본.', '']
    names = {'t_mm': '이동 크기 mm', 'rot_deg': '회전 크기 °', 'along': '이음매 방향 mm', 'lateral': '좌우 mm',
             'height': '높이 mm', 'work': '작업각 °', 'travel': '진행각 °'}
    for fam, s in report['families'].items():
        lines += [f'## {fam} (캡처 {s["n"]}개)', '',
                  '| 지표 | 측정 p50 | 측정 p95 | 측정 최대 | 학습 p50 | 학습 p95 | 학습 최대 | 판정 |',
                  '| --- | --- | --- | --- | --- | --- | --- | --- |']
        for k in RIGID:
            r = s[k]
            me, tr = r['measured'], r['training']
            if not me:
                continue
            lines.append(f'| {names[k]} | {me["p50"]:.2f} | {me["p95"]:.2f} | {me["max"]:.2f} | '
                         f'{tr.get("p50", float("nan")):.2f} | {tr.get("p95", float("nan")):.2f} | '
                         f'{tr.get("max", float("nan")):.2f} | {_verdict(r)} |')
        lo, gp = s['local_err_rms_mm'], s['gap_err_rms_mm']
        lines += ['']
        if lo['lateral']:
            lines.append(f'- 국소 단면 오차 RMS (형상 오차 포함 정답 대비) 좌우 p50 {lo["lateral"]["p50"]:.2f} / p95 '
                         f'{lo["lateral"]["p95"]:.2f} mm, 높이 p50 {lo["height"]["p50"]:.2f} / p95 {lo["height"]["p95"]:.2f} mm '
                         f'(측정된 단면 비율 p50 {s["local_valid"]["p50"]:.2f})')
        if gp:
            lines.append(f'- 틈새 폭 오차 RMS p50 {gp["p50"]:.2f} / p95 {gp["p95"]:.2f} mm, 평균 치우침 p50 '
                         f'{s["gap_err_mean_mm"]["p50"]:+.2f} mm (측정된 비율 p50 {s["gap_valid"]["p50"]:.2f})')
        else:
            lines.append('- 틈새 폭: 고정 카메라로 못 잼')
        lines += [f'- ICP rmse p50 {s["icp_rmse_mm"]["p50"]:.2f} mm, 이음매 방향 사후 표준편차 p50 '
                  f'{s["along_std_mm"]["p50"]:.2f} mm (점군 노이즈만 넣은 하한)', '']
    return '\n'.join(lines) + '\n'


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description='고정 카메라 캡처 ICP 잔차를 학습 분포와 비교')
    ap.add_argument('--captures', help='캡처 .npz 폴더 (하위 폴더까지). --exp만 주면 captures/와 depth/fixed/(Isaac 렌더)')
    ap.add_argument('--synthetic', type=int, default=0, help='캡처 대신 합성 N개 (시편군마다)')
    ap.add_argument('--family', nargs='+', default=['fillet_t', 'fillet_corner', 'butt_v', 'pipe_girth'],
                    help='--synthetic 시편군')
    ap.add_argument('--save-captures', action='store_true', help='--synthetic 캡처를 captures/<군>/에 저장')
    ap.add_argument('--clean', action='store_true', help='--synthetic: 노이즈·구멍·가림 없이')
    ap.add_argument('--camera-cfg', default=str(CFG_PATH))
    ap.add_argument('--train-samples', type=int, default=50, help='캡처 하나당 학습 분포 표본 수')
    ap.add_argument('--stride', type=int, default=1, help='depth 영상 픽셀 건너뛰기 (빠르게)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--out', help='보고서 폴더 (기본: --exp의 icp/, 없으면 outputs/scratch/icp)')
    paths.add_exp_arg(ap)
    a = ap.parse_args(argv)
    with open(PART_CFG, encoding='utf-8') as f:
        part_cfg = yaml.safe_load(f)
    out = Path(a.out) if a.out else (paths.exp_dir(a.exp, 'icp') if a.exp else paths.scratch_dir('icp'))
    paths.record_stage(a.exp, 'seam_path.compare', out=out, captures=a.captures, synthetic=a.synthetic,
                       family=a.family if a.synthetic else None, seed=a.seed,
                       part_cfg_sha256=paths.file_sha256(PART_CFG), camera_cfg_sha256=paths.file_sha256(a.camera_cfg))
    rng = np.random.default_rng(a.seed)
    caps = []
    if a.synthetic:
        cam_cfg = load_camera_cfg(a.camera_cfg)
        cap_dir = paths.exp_dir(a.exp, 'captures') if a.exp else paths.scratch_dir('captures')
        for fam in a.family:
            cfg = family_cfg(part_cfg, fam)
            for k in range(a.synthetic):
                scn = sample_scenario(cfg, rng, seed=a.seed * 100000 + k)
                c = synth_capture(scn, rng, cam_cfg, clean=a.clean)
                name = f'{fam}_{k:04d}'
                if a.save_captures:
                    p = save_capture(cap_dir / fam / f'{name}.npz', **c)
                    caps.append(lambda p=p: load_capture(p, a.stride))
                else:
                    def _mk(c=c, name=name):
                        f = out / '_tmp' / f'{name}.npz'
                        save_capture(f, **c)
                        r = load_capture(f, a.stride)
                        f.unlink()
                        return r
                    caps.append(_mk)
    else:
        if a.captures:
            srcs = [Path(a.captures)]
        elif a.exp:
            # 합성 캡처(captures/)와 Isaac 렌더 고정 카메라 캡처(receiver --depth-out → depth/fixed/)를 모두 읽는다
            srcs = [paths.exp_dir(a.exp, 'captures'), paths.exp_dir(a.exp, 'depth') / 'fixed']
        else:
            ap.error('--captures, --exp, --synthetic 중 하나는 있어야 합니다')
        files = sorted(f for src in srcs if src.is_dir() for f in src.rglob('*.npz'))
        if not files:
            ap.error(f'{", ".join(map(str, srcs))}에 캡처(.npz)가 없습니다')
        caps = [lambda p=p: load_capture(p, a.stride) for p in files]
    by_fam, train = {}, {}
    for get in caps:
        cap = get()
        try:
            m = measure(cap, part_cfg)
        except ValueError as e:
            print(f'건너뜀: {e}')
            continue
        fam = m['joint']
        by_fam.setdefault(fam, []).append(m)
        train.setdefault(fam, []).extend(training_samples(cap['scenario'], family_cfg(part_cfg, fam),
                                                          a.train_samples, rng))
        print(f'{Path(m["file"]).name}: |t| {m["t_mm"]:.2f} mm, 좌우 {m["lateral"]:.2f}, 높이 {m["height"]:.2f}, '
              f'이음매 방향 {m["along"]:.2f} mm, 회전 {m["rot_deg"]:.2f}°, rmse {m["icp_rmse_mm"]:.2f} mm, '
              f'틈새 오차 {m["gap_err_rms_mm"] if m["gap_err_rms_mm"] is None else round(m["gap_err_rms_mm"], 2)} mm')
    report = {'families': {f: summarize(v, train[f]) for f, v in by_fam.items()},
              'training_cfg': {f: {k: family_cfg(part_cfg, f)['pre_weld'][k] for k in ('icp_xyz_mm', 'icp_rot_deg')}
                               for f in by_fam},
              'captures': [m for v in by_fam.values() for m in v]}
    out.mkdir(parents=True, exist_ok=True)
    (out / 'icp_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding='utf-8')
    md = markdown(report)
    (out / 'icp_report.md').write_text(md, encoding='utf-8')
    tmp = out / '_tmp'
    if tmp.is_dir() and not any(tmp.iterdir()):
        tmp.rmdir()
    print(md)
    print(f'보고서: {out / "icp_report.md"}')


if __name__ == '__main__':
    main()
