"""렌더(Isaac) 고정 카메라 캡처와, 같은 시나리오로 만든 합성 캡처에 같은 ICP를 돌려 결과를 짝지어 비교한다.

compare.py는 캡처 묶음의 잔차 분포를 학습 분포와 비교한다. 여기서는 캡처마다 같은 시나리오·같은 s_arc로
- 합성 노이즈 없음(clean): 렌더와 같은 메시를 numpy로 래스터화한 것. 렌더와 차이 = 렌더러·장면(가접 모양, 메시) 차이
- 합성 노이즈 있음(noisy, --noisy N개): fill_icp가 학습 데이터 ICP 잔차를 채울 때 쓰는 점군 (config/cell_camera.yaml 가정 노이즈)
을 만들어, ICP 자세 차이(경로 지표로)와 국소 단면·틈새 오차를 나란히 본다. 렌더 ICP가 합성과 같다면 합성으로 잰 잔차
(20261204-seam-icp)와 학습 데이터 채움(fill_icp)을 렌더 점군에도 믿을 수 있다.

카메라 자세는 합성 쪽 config 값(fill_icp와 같음)을 쓰고, 렌더 캡처에 적힌 자세와의 차이를 보고서에 적는다.

    python -m seam_path.compare_synth --captures <Isaac 캡처 폴더> --exp <ID> --jobs 4    # → <실험>/icp/pair_report.md
"""
from __future__ import annotations

import argparse
import json
import math
import os
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from common import paths
from sim_errors.part_errors import PartErrorModel, R_to_rotvec, make_T, rotvec_to_R

from .compare import RIGID, measure, rigid_metrics
from .icp import _inv
from .io import depth_to_points, load_capture
from .synth import CFG_PATH, PART_CFG, load_camera_cfg, synth_capture

MM, DEG = 1e-3, math.pi / 180
NAMES = {'t_mm': '이동 크기 mm', 'rot_deg': '회전 크기 °', 'along': '이음매 방향 mm', 'lateral': '좌우 mm',
         'height': '높이 mm', 'work': '작업각 °', 'travel': '진행각 °'}
LOCAL = ('local_lat', 'local_h', 'gap_rms', 'icp_rmse_mm')


def _T_est(m: dict) -> np.ndarray:
    """measure() 결과의 잔차(모재 좌표계)와 정답 자세 → ICP 자세 (베이스 기준)."""
    return np.asarray(m['_T_place']) @ make_T(rotvec_to_R(np.asarray(m['resid_rotvec_deg']) * DEG),
                                              np.asarray(m['resid_xyz_mm']) * MM)


def _measure(cap: dict, part_cfg: dict) -> dict:
    m = measure(cap, part_cfg)
    m['_T_place'] = np.asarray(cap['T_place'], dtype=float).tolist()
    m['n_points'] = int(len(cap['points']))
    return m


def _synth_cap(scn: dict, rng, cam_cfg: dict, s_arc: float, clean: bool, stride: int, name: str) -> dict:
    c = synth_capture(scn, rng, cam_cfg, s_arc=s_arc, clean=clean)
    return {'points': depth_to_points(c['depth'], c['K'], c['T_base_cam'], stride),
            'cam_pos': np.asarray(c['T_base_cam'])[:3, 3], 'scenario': scn, 'T_place': c['T_place'],
            's_arc': s_arc, 'path': name, 'T_base_cam': c['T_base_cam']}


def _pose_diff(Ta, Tb) -> tuple[float, float]:
    D = _inv(np.asarray(Ta, dtype=float)) @ np.asarray(Tb, dtype=float)
    return float(np.linalg.norm(D[:3, 3]) / MM), float(np.linalg.norm(R_to_rotvec(D[:3, :3])) / DEG)


def pair_one(args) -> dict:
    """캡처 하나: 렌더·합성 clean·합성 noisy N개 ICP → 지표와 서로의 차이."""
    path, part_cfg, cam_cfg, noisy, seed, stride = args
    name = Path(path).stem
    cap = load_capture(path, stride)
    scn, s_arc = cap['scenario'], cap['s_arc']
    out = {'file': name, 'joint': scn['geometry'].get('joint', 'fillet_t'),
           'kind': (scn.get('episode') or {}).get('kind'), 's_arc': s_arc}
    try:
        r = _measure(cap, part_cfg)
    except ValueError as e:
        return {**out, 'error': str(e)}
    clean = _synth_cap(scn, None, cam_cfg, s_arc, True, stride, name + '#clean')
    out['cam_pose_diff'] = _pose_diff(clean['T_base_cam'], cap['T_base_cam'])   # (mm, °) 합성 config 대 렌더 기록
    c = _measure(clean, part_cfg)
    rng = np.random.default_rng([seed, zlib.crc32(name.encode())])
    ns = [_measure(_synth_cap(scn, rng, cam_cfg, s_arc, False, stride, f'{name}#noisy{k}'), part_cfg)
          for k in range(noisy)]
    model = PartErrorModel(json.loads(json.dumps(scn)))
    model.T_place = np.asarray(cap['T_place'], dtype=float)
    Tr, Tc = _T_est(r), _T_est(c)
    out.update({
        'render': r, 'clean': c, 'noisy': ns,
        # 두 ICP 자세가 만드는 강체 경로끼리의 차이 (compare 지표와 같은 정의, 정답 대신 상대 ICP 자세)
        'render_vs_clean': rigid_metrics(model, Tc, Tr),
        'noisy_vs_clean': [rigid_metrics(model, Tc, _T_est(n)) for n in ns],
        'render_vs_noisy': [rigid_metrics(model, _T_est(n), Tr) for n in ns],
    })
    return out


def _loc(m: dict, k: str):
    return {'local_lat': m['local_err_rms_mm'][0], 'local_h': m['local_err_rms_mm'][1],
            'gap_rms': m['gap_err_rms_mm'], 'icp_rmse_mm': m['icp_rmse_mm']}[k]


def _pct(v) -> dict:
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=float)
    if not len(v):
        return {}
    return {'p50': float(np.percentile(v, 50)), 'p95': float(np.percentile(v, 95)), 'max': float(v.max()), 'n': len(v)}


def summarize(rows: list[dict]) -> dict:
    out = {}
    by: dict[str, list[dict]] = {}
    for r in rows:
        if 'error' not in r:
            by.setdefault(r['joint'], []).append(r)
    for fam, rs in sorted(by.items()):
        s = {'n': len(rs), 'cam_pose_diff_mm': _pct([r['cam_pose_diff'][0] for r in rs]),
             'cam_pose_diff_deg': _pct([r['cam_pose_diff'][1] for r in rs]),
             'n_points': {src: _pct([r[src]['n_points'] for r in rs]) for src in ('render', 'clean')}}
        for k in RIGID:   # 정답 대비 잔차 (캡처마다 최대)
            s[k] = {'render': _pct([r['render'][k] for r in rs]), 'clean': _pct([r['clean'][k] for r in rs]),
                    'noisy': _pct([n[k] for r in rs for n in r['noisy']]),
                    'render_vs_clean': _pct([r['render_vs_clean'][k] for r in rs]),
                    'noisy_vs_clean': _pct([d[k] for r in rs for d in r['noisy_vs_clean']]),
                    'render_vs_noisy': _pct([d[k] for r in rs for d in r['render_vs_noisy']])}
        for k in LOCAL:
            s[k] = {'render': _pct([_loc(r['render'], k) for r in rs]), 'clean': _pct([_loc(r['clean'], k) for r in rs]),
                    'noisy': _pct([_loc(n, k) for r in rs for n in r['noisy']])}
        out[fam] = s
    return out


def _f(d: dict, key='p95') -> str:
    return f'{d[key]:.2f}' if d else '-'


def markdown(rep: dict, meta: dict) -> str:
    L = ['# 렌더 캡처 대 같은 시나리오 합성 캡처 ICP', '',
         f'캡처 {meta["n"]}개, 합성 노이즈 있음 캡처마다 {meta["noisy"]}개 (seed {meta["seed"]}). 지표는 이음매 41점 최대 절댓값.',
         '정답 대비 = inv(T_place)·T_icp가 만드는 경로 오차 (compare.py와 같음). 짝 차이 = 두 ICP 자세가 만드는 경로끼리의 차이.', '']
    if meta['errors']:
        L += ['실패: ' + ', '.join(f'{e["file"]} ({e["error"]})' for e in meta['errors']), '']
    for fam, s in rep.items():
        cm, cd = s['cam_pose_diff_mm'], s['cam_pose_diff_deg']
        L += [f'## {fam} (캡처 {s["n"]}개)', '',
              f'- 카메라 자세 (합성 config 대 렌더 기록): 위치 최대 {cm["max"]:.3f} mm, 회전 최대 {cd["max"]:.2f}°',
              f'- 점 수 p50: 렌더 {s["n_points"]["render"]["p50"]:.0f}, 합성 clean {s["n_points"]["clean"]["p50"]:.0f}', '',
              '| 지표 | 렌더 p95 / 최대 | 합성 clean p95 / 최대 | 합성 noisy p95 / 최대 | 렌더−clean p95 / 최대 | noisy−clean p95 / 최대 | 렌더−noisy p95 |',
              '| --- | --- | --- | --- | --- | --- | --- |']
        for k in RIGID:
            r = s[k]
            L.append(f'| {NAMES[k]} | {_f(r["render"])} / {_f(r["render"], "max")} | {_f(r["clean"])} / {_f(r["clean"], "max")} | '
                     f'{_f(r["noisy"])} / {_f(r["noisy"], "max")} | {_f(r["render_vs_clean"])} / {_f(r["render_vs_clean"], "max")} | '
                     f'{_f(r["noisy_vs_clean"])} / {_f(r["noisy_vs_clean"], "max")} | {_f(r["render_vs_noisy"])} |')
        L += ['', '| 국소 (RMS mm, p50 / p95) | 렌더 | 합성 clean | 합성 noisy |', '| --- | --- | --- | --- |']
        for k, nm in (('local_lat', '국소 단면 좌우'), ('local_h', '국소 단면 높이'), ('gap_rms', '틈새 폭'),
                      ('icp_rmse_mm', 'ICP rmse')):
            r = s[k]
            if not r['render'] and not r['clean']:
                continue
            L.append(f'| {nm} | {_f(r["render"], "p50")} / {_f(r["render"])} | {_f(r["clean"], "p50")} / {_f(r["clean"])} | '
                     f'{_f(r["noisy"], "p50")} / {_f(r["noisy"])} |')
        L.append('')
    return '\n'.join(L) + '\n'


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description='렌더 캡처와 같은 시나리오 합성 캡처의 ICP 결과를 짝지어 비교')
    ap.add_argument('--captures', required=True, help='캡처 .npz 폴더 (하위 폴더까지)')
    ap.add_argument('--pattern', default='*.npz', help='파일 이름 패턴 (예: *_r34262*.npz)')
    ap.add_argument('--noisy', type=int, default=3, help='캡처마다 합성 노이즈 있음 캡처 수')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--stride', type=int, default=1)
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--camera-cfg', default=str(CFG_PATH))
    ap.add_argument('--out', help='보고서 폴더 (기본: --exp의 icp/, 없으면 outputs/scratch/icp). 파일 이름 pair_report.*')
    paths.add_exp_arg(ap)
    a = ap.parse_args(argv)
    with open(PART_CFG, encoding='utf-8') as f:
        part_cfg = yaml.safe_load(f)
    cam_cfg = load_camera_cfg(a.camera_cfg)
    out = Path(a.out) if a.out else (paths.exp_dir(a.exp, 'icp') if a.exp else paths.scratch_dir('icp'))
    files = sorted(Path(a.captures).rglob(a.pattern))
    if not files:
        ap.error(f'{a.captures}에 {a.pattern} 캡처가 없습니다')
    paths.record_stage(a.exp, 'seam_path.compare_synth', out=out, captures=a.captures, pattern=a.pattern,
                       noisy=a.noisy, seed=a.seed, part_cfg_sha256=paths.file_sha256(PART_CFG),
                       camera_cfg_sha256=paths.file_sha256(a.camera_cfg))
    jobs = [(str(f), part_cfg, cam_cfg, a.noisy, a.seed, a.stride) for f in files]
    if a.jobs > 1:
        with ProcessPoolExecutor(min(a.jobs, os.cpu_count() or 1)) as ex:
            rows = list(ex.map(pair_one, jobs))
    else:
        rows = [pair_one(j) for j in jobs]
    for r in rows:
        if 'error' in r:
            print(f'{r["file"]}: 실패 {r["error"]}')
            continue
        d = r['render_vs_clean']
        print(f'{r["file"]}: 렌더−clean 좌우 {d["lateral"]:.2f} 높이 {d["height"]:.2f} 이음매 방향 {d["along"]:.2f} mm, '
              f'작업각 {d["work"]:.2f}° 진행각 {d["travel"]:.2f}° | 정답 대비 렌더 좌우 {r["render"]["lateral"]:.2f}, '
              f'clean {r["clean"]["lateral"]:.2f} mm')
    rep = summarize(rows)
    meta = {'n': len(rows), 'noisy': a.noisy, 'seed': a.seed, 'errors': [r for r in rows if 'error' in r]}
    out.mkdir(parents=True, exist_ok=True)
    (out / 'pair_report.json').write_text(json.dumps({'families': rep, 'meta': meta, 'captures': rows},
                                                     ensure_ascii=False, indent=1), encoding='utf-8')
    md = markdown(rep, meta)
    (out / 'pair_report.md').write_text(md, encoding='utf-8')
    print(md)
    print(f'보고서: {out / "pair_report.md"}')


if __name__ == '__main__':
    main()
