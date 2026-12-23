"""학습용 시나리오의 ICP 잔차를 분포에서 뽑은 값 대신 이음매 경로 모듈로 실제 계산한 값으로 채운다 (선택 단계).

make_scenarios는 ICP 잔차 `scn['icp']`를 config `icp_xyz_mm`·`icp_rot_deg`에서 형상 오차와 따로 뽑는다. 그런데 실험
20261204-seam-icp에서 고정 카메라 점군에 실제로 ICP를 돌려 보니, 잔차는 대부분 모재 형상 오차를 강체 정합이 흡수한 것이라
형상과 상관되어 있었다 (코너 필릿: 웹 직각도 → 높이·작업각, 파이프: 축 둘레 회전 = 지그 배치 오차가 그대로 남음).
이 명령은 시나리오마다 합성 고정 카메라 점군(synth.py, 노이즈는 config/cell_camera.yaml 가정치)을 만들어 ICP를 돌리고,
잔차 inv(T_place) · T_icp를 `scn['icp']`에 쓴다. 뽑았던 값은 `scn['icp_fill']['sampled']`에 남는다.

    python -m sim_errors.make_scenarios --batch --scale 0.2 --family fillet_corner --exp <ID>   # 평소처럼 묶음
    python -m seam_path.fill_icp --exp <ID> --jobs 4               # <실험>/batch/*.json 제자리 수정, 보고서 <실험>/icp/fill_report.md
    python -m seam_path.fill_icp --scenarios <폴더> --out <새 폴더>   # 다른 폴더로 복사하며 채움
    python -m seam_path.fill_icp --exp <ID> --keep-sampled          # 채우기 전 시험 시나리오를 <실험>/batch_sampled/에 남김 (비교 평가용)
    python -m seam_path.fill_icp --exp <ID> --split test --out <실험>/batch_test --keep-sampled   # 시험 묶음만 (경로 오차 보정 모델 평가)
    python sim_bridge/run_batch.py --exp <ID> --kinematic --jobs 4   # 그다음은 그대로

- 기본은 혼합·가혹(mixed, hard) 시나리오만 채운다. 깨끗함(clean)과 단독(single)은 오차를 하나씩 떼어 보는 묶음이라 그대로 둔다
  (--kinds all이면 모두. 단독 'icp'는 뽑은 ICP 잔차가 그 오차 자체라 --kinds all이어도 건너뜀).
- 이미 채운 시나리오(icp_fill 있음)는 건너뛴다 (--overwrite면 다시, 처음 뽑은 값에서).
- 시나리오마다 노이즈 난수는 (--seed, 파일 이름)으로 정해져 같은 명령이면 같은 결과가 나온다.
- 잔차는 모재 좌표계 값이라, run_batch의 자동 배치(T_nominal 이동)에도 그대로 맞다 (카메라도 명목 배치 기준이라 같이 움직임).
- 잔차는 시뮬레이션 모재 메시 + 가정한 카메라 노이즈에서 나온 값이다. 실제 범위는 실제 카메라로 시편을 찍어야 안다.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from common import paths
from sim_errors.part_errors import PartErrorModel, R_to_rotvec, load_scenario, rotvec_to_R, save_scenario

from .cad import PartCAD, default_cad_gap
from .compare import RIGID, rigid_metrics
from .icp import _inv, icp_point_to_plane
from .io import depth_to_points, save_capture
from .synth import CFG_PATH, PART_CFG, load_camera_cfg, synth_capture

MM, DEG = 1e-3, math.pi / 180
DEFAULT_KINDS = ('mixed', 'hard')
SOURCE = 'seam_path.fill_icp'


def compute_icp(scn: dict, part_cfg: dict, cam_cfg: dict, rng: np.random.Generator, *, clean: bool = False,
                stride: int = 1, model_spacing: float = 1.5 * MM) -> tuple[dict, dict, dict]:
    """시나리오 하나: 합성 고정 카메라 캡처 → ICP → (잔차 {'xyz','rotvec'} 모재 좌표계, ICP 요약, 캡처 dict).
    잔차는 시나리오의 지금 icp 값과 무관하다 (점군은 실제 모재 T_place만 보고 만든다)."""
    joint = scn['geometry'].get('joint', 'fillet_t')
    cap = synth_capture(scn, rng, cam_cfg, clean=clean)
    pts = depth_to_points(cap['depth'], cap['K'], cap['T_base_cam'], stride)
    cad = PartCAD(scn['geometry'], default_cad_gap(part_cfg, joint))
    M, N, _ = cad.surface_points(model_spacing)
    res = icp_point_to_plane(pts, M, N, np.asarray(scn['T_nominal'], dtype=float),
                             view_point=np.asarray(cap['T_base_cam'])[:3, 3])
    E = _inv(np.asarray(cap['T_place'], dtype=float)) @ res.T
    icp = {'xyz': E[:3, 3].tolist(), 'rotvec': R_to_rotvec(E[:3, :3]).tolist()}
    s = res.summary()
    summ = {k: s[k] for k in ('rmse_mm', 'inlier_frac', 'n_points', 'iterations', 'converged', 'n_frozen')}
    return icp, summ, cap


def fill_one(scn: dict, part_cfg: dict, cam_cfg: dict, rng: np.random.Generator, **kw) -> tuple[dict, dict]:
    """시나리오 사본에 계산한 ICP 잔차를 채워 (새 시나리오, 캡처)를 돌려준다. 이미 채운 것이면 처음 뽑은 값에서 다시."""
    out = copy.deepcopy(scn)
    sampled = copy.deepcopy(scn['icp_fill']['sampled'] if 'icp_fill' in scn else scn['icp'])
    out['icp'] = copy.deepcopy(sampled)                  # 점군은 icp와 무관하지만, 지표의 기준을 분명히
    icp, summ, cap = compute_icp(out, part_cfg, cam_cfg, rng, **kw)
    model = PartErrorModel(json.loads(json.dumps(out)))
    T_place = model.T_place

    def _T(v):
        return T_place @ _make_T(v)

    out['icp'] = icp
    out['icp_fill'] = {
        'source': SOURCE, 'sampled': sampled, 'icp': summ,
        'metrics': rigid_metrics(model, T_place, _T(icp)),              # 채운 잔차 (compare.py 지표)
        'metrics_sampled': rigid_metrics(model, T_place, _T(sampled)),  # 뽑았던 잔차, 같은 지표
        'clean': bool(kw.get('clean', False)),
    }
    return out, cap


def _make_T(icp: dict) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = rotvec_to_R(icp['rotvec'])
    T[:3, 3] = icp['xyz']
    return T


def _job(args) -> dict:
    """프로세스 하나의 일: 파일 하나 읽고 채워서 결과 dict (쓰기는 부모가)."""
    path, part_cfg, cam_cfg, seed, clean, stride, cap_dir = args
    name = Path(path).stem
    scn = load_scenario(path)
    rng = np.random.default_rng([seed, zlib.crc32(name.encode())])
    try:
        new, cap = fill_one(scn, part_cfg, cam_cfg, rng, clean=clean, stride=stride)
    except ValueError as e:          # 점이 너무 적음 등: 뽑은 값을 그대로 둔다
        return {'path': path, 'error': str(e)}
    if cap_dir:
        fam = new['geometry'].get('joint', 'fillet_t')
        save_capture(Path(cap_dir) / fam / f'{name}.npz', **cap)
    return {'path': path, 'scenario': new}


def kind_of(scn: dict) -> str:
    return (scn.get('episode') or {}).get('kind', 'mixed')


def wants(scn: dict, kinds) -> bool:
    if scn.get('single_error') == 'icp':     # 단독 'icp'는 뽑은 잔차가 그 오차 자체
        return False
    return kinds is None or kind_of(scn) in kinds


# ----------------------------------------------------------------------------- 보고서
def _pct(v) -> dict:
    v = np.asarray([x for x in v if x is not None and np.isfinite(x)], dtype=float)
    if not len(v):
        return {}
    return {'p50': float(np.percentile(v, 50)), 'p95': float(np.percentile(v, 95)), 'max': float(v.max())}


def _corr(a, b) -> float | None:
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if len(a) < 3 or a.std() < 1e-12 or b.std() < 1e-12:
        return None
    return float(np.corrcoef(a, b)[0, 1])


def summarize(scns: list[dict]) -> dict:
    """채운 시나리오들 → 시편군별 지표 백분위(채움 대 뽑음)와 형상 상관."""
    out = {}
    by_fam: dict[str, list[dict]] = {}
    for s in scns:
        by_fam.setdefault(s['geometry'].get('joint', 'fillet_t'), []).append(s)
    for fam, ss in sorted(by_fam.items()):
        f = [s['icp_fill'] for s in ss]
        r = {'n': len(ss), 'n_frozen': _pct([x['icp']['n_frozen'] for x in f]),
             'rmse_mm': _pct([x['icp']['rmse_mm'] for x in f]),
             'not_converged': int(sum(not x['icp']['converged'] for x in f))}
        for k in RIGID:
            r[k] = {'filled': _pct([x['metrics'][k] for x in f]), 'sampled': _pct([x['metrics_sampled'][k] for x in f])}
        rv = np.array([s['icp']['rotvec'] for s in ss]) / DEG
        xyz = np.array([s['icp']['xyz'] for s in ss]) / MM
        corr = {}
        if fam == 'fillet_corner':
            ws = [s['shape'].get('web_square', 0.0) / DEG for s in ss]
            corr['web_square_vs_rot_x'] = _corr(ws, rv[:, 0])      # 이음매 축(x) 둘레 회전 = 작업각
            corr['web_square_vs_z'] = _corr(ws, xyz[:, 2])
            corr['web_square_vs_y'] = _corr(ws, xyz[:, 1])
        if fam == 'pipe_girth':
            pitch = [s['place']['rpy'][1] / DEG for s in ss]
            corr['place_pitch_vs_rot_y'] = _corr(pitch, rv[:, 1])  # 관 축(y) 둘레: 배치 회전이 그대로 남으면 -1
            corr['rot_y_deg'] = _pct(np.abs(rv[:, 1]))
        r['corr'] = corr
        out[fam] = r
    return out


NAMES = {'t_mm': '이동 크기 mm', 'rot_deg': '회전 크기 °', 'along': '이음매 방향 mm', 'lateral': '좌우 mm',
         'height': '높이 mm', 'work': '작업각 °', 'travel': '진행각 °'}


def markdown(rep: dict, meta: dict) -> str:
    lines = ['# ICP 잔차 채우기 (seam_path.fill_icp)', '',
             f'채운 시나리오 {meta["filled"]}개, 그대로 둔 것 {meta["skipped"]}개, 실패(뽑은 값 유지) {len(meta["errors"])}개. '
             f'대상 강도: {", ".join(meta["kinds"]) if meta["kinds"] else "모두"}.', '',
             '지표는 시나리오마다 이음매 41점 최대 절댓값 (seam_path.compare와 같음). 채움 = 합성 점군 ICP, 뽑음 = 같은 시나리오에서 '
             'make_scenarios가 config 분포로 뽑았던 값.', '']
    for fam, r in rep.items():
        lines += [f'## {fam} ({r["n"]}개)', '',
                  '| 지표 | 채움 p50 | 채움 p95 | 채움 최대 | 뽑음 p50 | 뽑음 p95 | 뽑음 최대 |', '| --- | --- | --- | --- | --- | --- | --- |']
        for k in RIGID:
            a, b = r[k]['filled'], r[k]['sampled']
            if not a:
                continue
            lines.append(f'| {NAMES[k]} | {a["p50"]:.2f} | {a["p95"]:.2f} | {a["max"]:.2f} | '
                         f'{b.get("p50", float("nan")):.2f} | {b.get("p95", float("nan")):.2f} | {b.get("max", float("nan")):.2f} |')
        lines += ['', f'- ICP rmse p50 {r["rmse_mm"].get("p50", float("nan")):.2f} mm, 고정한 방향 수 최대 '
                  f'{r["n_frozen"].get("max", 0):.0f}, 수렴 안 함 {r["not_converged"]}개']
        c = r['corr']
        if 'web_square_vs_rot_x' in c:
            lines.append(f'- 웹 직각도와의 상관: 이음매 축 둘레 회전 {_fmt(c["web_square_vs_rot_x"])}, '
                         f'높이(z) {_fmt(c["web_square_vs_z"])}, 좌우(y) {_fmt(c["web_square_vs_y"])}')
        if 'place_pitch_vs_rot_y' in c:
            lines.append(f'- 관 축 둘레 회전: 지그 배치 회전과의 상관 {_fmt(c["place_pitch_vs_rot_y"])} (-1이면 배치 오차가 그대로 남음), '
                         f'크기 p50 {c["rot_y_deg"].get("p50", float("nan")):.2f}° / 최대 {c["rot_y_deg"].get("max", float("nan")):.2f}°')
        lines.append('')
    if meta['errors']:
        lines += ['## 실패', ''] + [f'- {Path(e["path"]).name}: {e["error"]}' for e in meta['errors']] + ['']
    return '\n'.join(lines)


def _fmt(x) -> str:
    return '-' if x is None else f'{x:+.2f}'


# ----------------------------------------------------------------------------- 명령줄
def main(argv=None) -> None:
    for st in (sys.stdout, sys.stderr):   # Windows 콘솔 한글 깨짐 방지
        try:
            st.reconfigure(encoding='utf-8')
        except Exception:
            pass
    ap = argparse.ArgumentParser(description='시나리오의 ICP 잔차를 합성 고정 카메라 점군 ICP로 채운다',
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument('--scenarios', help='시나리오 json 폴더 (기본: --exp의 batch/)')
    ap.add_argument('--out', help='채운 시나리오를 쓸 폴더 (기본: 제자리). 주면 채우지 않는 시나리오도 복사')
    ap.add_argument('--kinds', default=','.join(DEFAULT_KINDS), help='채울 강도, 쉼표로 (clean,single,mixed,hard 또는 all)')
    ap.add_argument('--jobs', type=int, default=1, help='병렬 프로세스 수 (시나리오당 3~10초)')
    ap.add_argument('--seed', type=int, default=0, help='합성 점군 노이즈 난수')
    ap.add_argument('--clean', action='store_true', help='노이즈·구멍·가림 없는 점군으로 (형상 오차 몫만)')
    ap.add_argument('--stride', type=int, default=1, help='depth 픽셀 건너뛰기 (빠르게, 기본 1)')
    ap.add_argument('--overwrite', action='store_true', help='이미 채운 시나리오도 다시 (처음 뽑은 값 기준)')
    ap.add_argument('--save-captures', action='store_true', help='합성 캡처를 captures/<군>/에 저장 (seam_path.compare로 다시 볼 때)')
    ap.add_argument('--split', help='이 나눔(train,val,test, 쉼표로)의 시나리오만 다룬다. --out과 쓰면 그 나눔만 복사 '
                                    '(경로 오차 보정 모델 평가에 시험 묶음만 만들 때)')
    ap.add_argument('--keep-sampled', nargs='?', const='', metavar='폴더',
                    help='채우기 전 시험(test) 나눔 시나리오를 이 폴더에 복사 (뽑은 잔차 대 채운 잔차 평가 비교용). '
                         '폴더를 안 주면 --exp의 batch_sampled/')
    ap.add_argument('--camera-cfg', default=str(CFG_PATH))
    ap.add_argument('--config', default=str(PART_CFG), help='CAD 명목 틈새를 정할 모재 오차 config')
    ap.add_argument('--report', help='보고서 폴더 (기본: --exp의 icp/, 아니면 outputs/scratch/icp). 시나리오 폴더는 안 됨')
    paths.add_exp_arg(ap)
    a = ap.parse_args(argv)
    src = Path(a.scenarios) if a.scenarios else (paths.exp_dir(a.exp, 'batch') if a.exp else None)
    if src is None:
        ap.error('--scenarios 또는 --exp가 필요합니다')
    files = sorted(src.glob('*.json'))
    if not files:
        ap.error(f'{src}에 시나리오(.json)가 없습니다')
    dst = Path(a.out) if a.out else src
    if a.report and Path(a.report).resolve() in (src.resolve(), dst.resolve()):
        ap.error('--report를 시나리오 폴더로 줄 수 없습니다 (run_batch가 그 폴더의 json을 모두 시나리오로 읽음)')
    kinds = None if a.kinds == 'all' else tuple(k.strip() for k in a.kinds.split(',') if k.strip())
    # 시나리오 폴더에는 쓰지 않는다 (run_batch가 그 폴더의 *.json을 모두 시나리오로 읽음)
    rep_dir = Path(a.report) if a.report else (paths.exp_dir(a.exp, 'icp') if a.exp else paths.scratch_dir('icp'))
    cap_dir = None
    if a.save_captures:
        cap_dir = str(paths.exp_dir(a.exp, 'captures') if a.exp else paths.scratch_dir('captures'))
    with open(a.config, encoding='utf-8') as f:
        part_cfg = yaml.safe_load(f)
    cam_cfg = load_camera_cfg(a.camera_cfg)
    paths.record_stage(a.exp, SOURCE, scenarios=str(src), out=str(dst), kinds=list(kinds) if kinds else 'all',
                       seed=a.seed, clean=a.clean, stride=a.stride, camera_cfg_sha256=paths.file_sha256(a.camera_cfg),
                       part_cfg_sha256=paths.file_sha256(a.config))

    keep_dir = None
    if a.keep_sampled is not None:
        if a.keep_sampled:
            keep_dir = Path(a.keep_sampled)
        elif a.exp:
            keep_dir = paths.exp_dir(a.exp) / 'batch_sampled'
        else:
            ap.error('--keep-sampled에 폴더를 주거나 --exp를 주세요')
        keep_dir.mkdir(parents=True, exist_ok=True)
    splits = tuple(x.strip() for x in a.split.split(',')) if a.split else None
    if splits and not a.out:
        ap.error('--split은 --out과 함께 씁니다 (제자리면 다른 나눔이 안 채워진 채 섞임)')
    todo, keep = [], []
    for p in files:
        scn = load_scenario(str(p))
        if splits and (scn.get('episode') or {}).get('split') not in splits:
            continue
        if keep_dir is not None and (scn.get('episode') or {}).get('split') == 'test' and 'icp_fill' not in scn:
            save_scenario(scn, str(keep_dir / p.name))
        if not wants(scn, kinds) or ('icp_fill' in scn and not a.overwrite):
            keep.append((p, scn))
        else:
            todo.append(str(p))
    print(f'{src}: 시나리오 {len(files)}개 중 {len(todo)}개를 채움 (나머지 {len(keep)}개는 그대로), 프로세스 {a.jobs}개')
    dst.mkdir(parents=True, exist_ok=True)
    if dst != src:
        for p, scn in keep:
            save_scenario(scn, str(dst / p.name))
    jobs = [(p, part_cfg, cam_cfg, a.seed, a.clean, a.stride, cap_dir) for p in todo]
    done, errors = [], []
    if a.jobs > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(a.jobs) as ex:
            results = ex.map(_job, jobs)
            for i, r in enumerate(results, 1):
                _write(r, dst, done, errors, i, len(jobs))
    else:
        for i, j in enumerate(jobs, 1):
            _write(_job(j), dst, done, errors, i, len(jobs))
    # 보고서는 지금 폴더에 채워져 있는 것 모두로 (이어서 돌린 경우 포함)
    allf = [load_scenario(str(p)) for p in sorted(dst.glob('*.json'))]
    filled = [s for s in allf if 'icp_fill' in s]
    rep = summarize(filled) if filled else {}
    meta = {'filled': len(filled), 'skipped': len(allf) - len(filled), 'errors': errors,
            'kinds': list(kinds) if kinds else None, 'seed': a.seed, 'clean': a.clean}
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / 'fill_report.json').write_text(json.dumps({'meta': meta, 'families': rep}, ensure_ascii=False, indent=1),
                                              encoding='utf-8')
    md = markdown(rep, meta)
    (rep_dir / 'fill_report.md').write_text(md, encoding='utf-8')
    print(md)
    print(f'보고서: {rep_dir / "fill_report.md"}')


def _write(r: dict, dst: Path, done: list, errors: list, i: int, n: int) -> None:
    name = os.path.basename(r['path'])
    if 'error' in r:
        errors.append(r)
        print(f'[{i}/{n}] {name}: 실패, 뽑은 값 유지 ({r["error"]})', flush=True)
        return
    scn = r['scenario']
    save_scenario(scn, str(dst / name))
    done.append(name)
    m, ms = scn['icp_fill']['metrics'], scn['icp_fill']['metrics_sampled']
    print(f'[{i}/{n}] {name}: 좌우 {m["lateral"]:.2f} 높이 {m["height"]:.2f} 이음매 방향 {m["along"]:.2f} mm, '
          f'작업각 {m["work"]:.2f} 진행각 {m["travel"]:.2f}° (뽑은 값 좌우 {ms["lateral"]:.2f} 높이 {ms["height"]:.2f}), '
          f'rmse {scn["icp_fill"]["icp"]["rmse_mm"]:.2f} mm', flush=True)


if __name__ == '__main__':
    main()
