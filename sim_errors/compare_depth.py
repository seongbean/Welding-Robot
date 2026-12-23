"""렌더 depth 단면 vs 계산 단면 비교 (numpy만 사용, Isaac 불필요).

isaac_opti3_receiver.py --depth-out(또는 --exp)이 남긴 손목 카메라 기록(<depth>/wrist/*.npz)을 장마다
점군 → 단면(depth_section.CloudSection)으로 바꾸고, 같은 시나리오·같은 측정 위치의 계산 단면(section_fit, 노이즈 없음)과 비교한다.
학습 데이터·모델은 건드리지 않는다.

  python -m sim_errors.compare_depth --exp 20261204-depth-section
  python -m sim_errors.compare_depth outputs/scratch/depth --episodes outputs/scratch/episodes
  노이즈를 넣어 보기: --noise-mm 0.1 / --stereo (D405 깊이 노이즈 근사) / --dropout 0.05
  같은 카메라 자세로 numpy 광선 추적 depth도 함께 (Isaac 렌더 자체의 차이를 가려냄): --numpy-render
  Isaac 없이 흐름 시험 (운동학 전문가 + numpy 광선 추적으로 기록을 만듦): --synthetic <시나리오 폴더 또는 json>

비교 항목 (장마다, 요약은 시편군별)
- 렌더 − 계산: 좌우·높이·틈새 [mm], 작업각·진행각 [deg]. 측정 위치 s_look = 렌더 카메라 자세에서 구한 토치 팁의 추정 경로
  진행도 + lookahead (두 단면 모두 이 위치)
- 면 오차: 맞춘 평면과 실제 면 점 사이 거리 [mm]. 0.05 mm를 넘으면 카메라 내부값·자세 규약·메시 문제를 먼저 의심
- 토치 자세 의존: 렌더 − 계산 차이를 토치 팁의 추정 경로 기준 좌우 어긋남(위빙)에 회귀한 기울기 [mm/mm 또는 deg/mm]
- 기록과 차이: 에피소드 기록의 laser(노이즈 들어간 계산 단면, 전문가 진행도 기준)와 같은 시뮬레이션 시각의 렌더 단면
- 자세 점검: camera_params 투영 행렬의 초점거리 / K (1이어야 함), --follower-urdf를 주면 관절 정기구학으로 구한 카메라 위치와 차이
출력: <depth>/compare.json (장마다 + 요약), 화면 요약표.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

from . import depth_camera as dc
from .depth_section import CloudSection, raycast_depth, workpiece_triangles
from .part_errors import DEG, MM, PartErrorModel, load_scenario

COLS = ('lateral', 'height', 'gap', 'work', 'travel')
UNIT = np.array([MM, MM, MM, DEG, DEG])
D405_STEREO = {'baseline': 0.018, 'subpixel': 0.08}   # D405 기준선 18 mm, 부화소 정확도 0.08 px (가정)


def T_tool_cam(rec: dict) -> np.ndarray:
    return np.linalg.inv(dc.T_tcp_tool()) @ np.asarray(rec['T_tcp_cam'], dtype=float)


def find_episode(ep_dirs: list[str], stem: str) -> str | None:
    """시나리오 이름으로 에피소드 기록 찾기 (<dir>/**/<이름>.npz)."""
    for d in ep_dirs:
        hits = [p for p in glob.glob(os.path.join(d, '**', stem + '.npz'), recursive=True)
                if not p.endswith('.failed.npz')]
        if hits:
            return sorted(hits)[0]
    return None


_KIN = {}


def _fk_cam(urdf: str, q: np.ndarray, T_tcp_cam: np.ndarray) -> np.ndarray:
    if urdf not in _KIN:
        REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        sys.path.insert(0, os.path.join(REPO, 'weld_teleop'))
        from weld_teleop.kinematics import ChainKinematics
        _KIN[urdf] = ChainKinematics(urdf, [f'joint{i}' for i in range(6)], 'tcp', None)
    return _KIN[urdf].fk(q).homogeneous @ T_tcp_cam


POSE_TOL_MM = 1.0     # 렌더 기록 자세와 정기구학이 이보다 다르면 (auto) 정기구학 자세를 쓴다


def stale_render_pose(rec: dict) -> bool:
    """손목 기록의 렌더 자세(camera_params)가 모든 장에서 같은데 관절은 움직였으면 True.
    Isaac에서 물리로 움직인 링크 자세가 USD에 다시 쓰이지 않아 camera_params가 첫 자세에 멈춰 있는 경우."""
    T, q = np.asarray(rec['T_base_cam']), rec.get('q')
    if q is None or len(T) < 2:
        return False
    still = np.max(np.linalg.norm(T[:, :3, 3] - T[0, :3, 3], axis=1)) < 1e-6
    return bool(still and np.max(np.abs(np.asarray(q) - np.asarray(q)[0])) > 1e-3)


def compare_file(path: str, ep_dirs: list[str], rng: np.random.Generator, noise_mm: float = 0.0, stereo: bool = False,
                 dropout: float = 0.0, numpy_render: bool = False, urdf: str | None = None, stride: int = 1,
                 pose: str = 'auto', lag_search: int = 0) -> dict:
    """pose: 손목 카메라 자세를 어디서 얻나. render = 기록한 camera_params, fk = 기록한 관절각의 URDF 정기구학 × 장착 자세,
    auto = urdf가 있고 둘이 POSE_TOL_MM보다 다르면 fk."""
    rec = dc.load_wrist(path)
    stale = stale_render_pose(rec)
    if stale and not (urdf and 'q' in rec):
        print(f'경고 {os.path.basename(path)}: 렌더 카메라 자세가 모든 장에서 같습니다 (camera_params가 첫 자세에 멈춤). '
              f'--follower-urdf를 주면 관절 정기구학 자세로 비교합니다.')
    scn = rec['scenario']
    cs = CloudSection(scn)
    sp = rec['spec']
    K = np.asarray(rec['K'], dtype=float)
    Ttc = T_tool_cam(rec)
    Tct = np.linalg.inv(Ttc)
    stem = os.path.basename(path).rsplit('_r', 1)[0]
    ep_path = find_episode(ep_dirs, stem) if ep_dirs else None
    ep = None
    if ep_path:
        with np.load(ep_path, allow_pickle=False) as z:
            if 't_sim' in z.files:
                ep = {k: z[k] for k in ('t_sim', 'laser', 's') + (('q_meas',) if 'q_meas' in z.files else ())}
    tris = workpiece_triangles(cs.model, 0.0) if numpy_render else None
    no_tacks = str(rec.get('renderer', '')) == 'numpy'      # 합성 파일은 가접이 그려지지 않았다
    stereo_cfg = {**D405_STEREO, 'f_px': float(K[0, 0])} if stereo else None
    frames = []
    for i in range(len(rec['t'])):
        depth = rec['depth'][i]
        if noise_mm > 0 or stereo or dropout > 0:
            depth = dc.depth_noise(depth, rng, noise_mm * MM, dropout, stereo_cfg)
        T_render = np.asarray(rec['T_base_cam'][i], dtype=float)
        T_cam, pose_used, fk_err = T_render, 'render', None
        if urdf and 'q' in rec:
            Tfk = _fk_cam(urdf, np.asarray(rec['q'][i], dtype=float), np.asarray(rec['T_tcp_cam']))
            fk_err = float(np.linalg.norm(Tfk[:3, 3] - T_render[:3, 3]) / MM)
            if pose == 'fk' or (pose == 'auto' and fk_err > POSE_TOL_MM):
                T_cam, pose_used = Tfk, 'fk'
        s_arc = float(rec['s_arc'][i])
        T_tool = T_cam @ Tct
        s_look = cs.s_look_from_tool(T_tool)
        pts, pix = dc.depth_to_points(depth, K, T_cam, sp['min_z'], sp['max_z'], stride)
        res = cs.measure(pts, s_look, pix)
        lag_used = 0
        if lag_search > 0 and pose_used == 'fk' and ep is not None and 'q_meas' in ep and res['ok']:
            # 진단: 렌더 영상이 몇 물리 스텝 전 자세를 보여 주는지 — 에피소드 기록의 앞 스텝 관절각으로도 재 보고
            # 맞춘 면이 실제 면에 가장 잘 붙는(면 오차 최소) 스텝을 쓴다. 모재 정답을 쓰므로 진단용이다.
            # 앞 스텝일수록 면 오차가 10% 넘게 작아야 바꾼다.
            j = int(np.argmin(np.abs(ep['t_sim'] - float(rec['t'][i]))))
            best = max(v[1] for v in cs.plane_error(res, s_arc).values())
            for k in range(1, lag_search + 1):
                if j - k < 0:
                    break
                Tk = _fk_cam(urdf, np.asarray(ep['q_meas'][j - k], dtype=float), np.asarray(rec['T_tcp_cam']))
                Tk_tool = Tk @ Tct
                sk = cs.s_look_from_tool(Tk_tool)
                pk, pxk = dc.depth_to_points(depth, K, Tk, sp['min_z'], sp['max_z'], stride)
                rk = cs.measure(pk, sk, pxk)
                if not rk['ok']:
                    continue
                ek = max(v[1] for v in cs.plane_error(rk, s_arc).values())
                if ek < 0.9 * best:      # 10% 넘게 나아질 때만 (같은 자세에서 잡음으로 고르지 않게)
                    best, lag_used, res, T_cam, T_tool, s_look = ek, k, rk, Tk, Tk_tool, sk
        comp = cs.model.section_fit(s_look, s_arc) if (cs.model.pipe or s_look <= 1.0) else np.full(5, np.nan)
        tack_true = float(cs.model.tack_height([s_look])[0])
        r_nt, c_nt = res['section'].copy(), comp.copy()
        r_nt[1] -= res.get('tack', 0.0)      # 가접은 따로 비교 (렌더는 캡슐 꼭대기 높이, 계산은 가접 높이를 그대로 더함)
        c_nt[1] -= tack_true
        f = {'t': float(rec['t'][i]), 's_arc': s_arc, 's_look': s_look, 'ok': bool(res['ok']),
             'reason': res.get('reason', ''), 'valid_px': float(np.mean(depth > 0)),
             'render': (res['section'] / UNIT).tolist(), 'computed': (comp / UNIT).tolist(),
             'diff': ((r_nt - c_nt) / UNIT).tolist(),
             'tool_offset_mm': (cs.tool_offset(T_tool) / MM).tolist(), 'tack_mm': res.get('tack', 0.0) / MM,
             'tack_true_mm': 0.0 if no_tacks else tack_true / MM, 'counts': res.get('counts', {})}
        if res['ok']:
            pe = cs.plane_error(res, s_arc)
            f['plane_err_mm'] = {k: [v[0] / MM, v[1] / MM] for k, v in pe.items()}
        if 'proj' in rec:
            P = np.asarray(rec['proj'][i], dtype=float).reshape(4, 4)
            f['fx_ratio'] = float(abs(P[0, 0]) * float(sp['width']) / 2 / dc.intrinsics(sp)[0, 0])
        f['pose'] = pose_used
        f['lag_steps'] = lag_used
        if fk_err is not None:
            f['fk_pos_err_mm'] = fk_err
        if ep is not None:
            j = int(np.argmin(np.abs(ep['t_sim'] - f['t'])))
            f['recorded'] = (np.asarray(ep['laser'][j], dtype=float) / UNIT).tolist()
            f['recorded_s'] = float(ep['s'][j])
            f['diff_recorded'] = ((res['section'] - np.asarray(ep['laser'][j], dtype=float)) / UNIT).tolist()
        if numpy_render:
            h, w = depth.shape
            aim = T_tool[:3, :3] @ dc.aim_point_tool(sp, float(rec['azimuth'])) + T_tool[:3, 3]
            tr = workpiece_triangles(cs.model, s_arc) if s_arc > 0 else tris
            dn = raycast_depth(tr, K, T_cam, w, h, center=aim, radius=0.06)
            pn, pxn = dc.depth_to_points(dn, K, T_cam, sp['min_z'], sp['max_z'], stride)
            rn = cs.measure(pn, s_look, pxn)
            f['numpy'] = (rn['section'] / UNIT).tolist()
            f['diff_isaac_numpy'] = ((res['section'] - rn['section']) / UNIT).tolist()
            ok = (depth > 0) & (dn > 0)
            f['depth_diff_mm'] = float(np.median(np.abs(depth[ok] - dn[ok])) / MM) if ok.any() else float('nan')
        frames.append(f)
    return {'file': os.path.basename(path), 'episode': os.path.basename(ep_path) if ep_path else None,
            'family': scn['geometry'].get('joint', 'fillet_t'), 'azimuth_deg': float(np.degrees(rec['azimuth'])),
            'render_pose_stale': stale, 'frames': frames}


def _stats(v: np.ndarray) -> dict:
    v = v[np.isfinite(v)]
    if not len(v):
        return {}
    return {'mean': float(v.mean()), 'std': float(v.std()), 'p95_abs': float(np.percentile(np.abs(v), 95)),
            'max_abs': float(np.abs(v).max())}


def summarize(files: list[dict]) -> dict:
    out = {}
    fams = sorted({f['family'] for f in files})
    for fam in fams + ['all']:
        fr = [x for f in files if fam in ('all', f['family']) for x in f['frames']]
        if not fr:
            continue
        ok = [x for x in fr if x['ok']]
        s = {'n': len(fr), 'ok': len(ok)}
        if ok:
            D = np.array([x['diff'] for x in ok])
            s['diff'] = {c: _stats(D[:, k]) for k, c in enumerate(COLS)}
            off = np.array([x['tool_offset_mm'][0] for x in ok])
            if np.ptp(off) > 0.2:
                s['slope_vs_tool_lateral'] = {c: float(np.polyfit(off[np.isfinite(D[:, k])], D[np.isfinite(D[:, k]), k], 1)[0])
                                              for k, c in enumerate(COLS) if np.isfinite(D[:, k]).sum() > 3}
            pe = [max(v[1] for v in x['plane_err_mm'].values()) for x in ok if 'plane_err_mm' in x]
            if pe:
                s['plane_err_max_mm'] = _stats(np.array(pe))
            for key in ('diff_recorded', 'diff_isaac_numpy'):
                R = np.array([x[key] for x in ok if key in x])
                if len(R):
                    s[key] = {c: _stats(R[:, k]) for k, c in enumerate(COLS)}
            for key in ('fx_ratio', 'fk_pos_err_mm', 'depth_diff_mm'):
                v = np.array([x[key] for x in ok if key in x])
                if len(v):
                    s[key] = _stats(v)
            tk = np.array([[x['tack_mm'], x['tack_true_mm']] for x in ok])
            on = tk[:, 1] > 0
            s['tack_mm'] = {'true_nonzero': int(on.sum()), 'diff': _stats(tk[on, 0] - tk[on, 1]),
                            'false_detect': int(((tk[:, 0] > 0) & ~on).sum())}
        lags = [x.get('lag_steps', 0) for x in ok]
        if any(lags):
            s['lag_steps'] = {int(k): int(sum(1 for v in lags if v == k)) for k in sorted(set(lags))}
        s['fail_reasons'] = {r: sum(x['reason'] == r for x in fr if not x['ok']) for r in {x['reason'] for x in fr if not x['ok']}}
        out[fam] = s
    return out


def table(summ: dict) -> str:
    lines = [f'{"시편군":<14}{"장":>5}{"성공":>5}  ' + ''.join(f'{c + " 평균/95%":>20}' for c in COLS) + f'{"면 오차 최대":>12}']
    for fam, s in summ.items():
        row = f'{fam:<14}{s["n"]:>5}{s["ok"]:>5}  '
        for c in COLS:
            d = s.get('diff', {}).get(c, {})
            row += f'{d.get("mean", float("nan")):>+10.3f}/{d.get("p95_abs", float("nan")):<9.3f}'
        pe = s.get('plane_err_max_mm', {})
        row += f'{pe.get("mean", float("nan")):>12.3f}'
        lines.append(row)
    lines.append('(렌더 − 계산, 좌우·높이·틈새 mm, 작업각·진행각 deg, 높이는 가접 뺀 값. 면 오차 = 맞춘 평면과 실제 면 거리 최대의 평균 mm)')
    for fam, s in summ.items():
        if s.get('slope_vs_tool_lateral'):
            sl = s['slope_vs_tool_lateral']
            lines.append(f'{fam}: 토치 좌우 어긋남 1 mm당 차이 ' + ', '.join(f'{c} {v:+.4f}' for c, v in sl.items()))
        if s.get('fail_reasons'):
            lines.append(f'{fam}: 실패 {s["fail_reasons"]}')
        if s.get('lag_steps'):
            lines.append(f'{fam}: 렌더가 보여 준 자세의 늦음 [물리 스텝: 장 수] {s["lag_steps"]}')
        if s.get('tack_mm', {}).get('true_nonzero'):
            td = s['tack_mm']['diff']
            lines.append(f'{fam}: 가접 위 {s["tack_mm"]["true_nonzero"]}장, 가접 높이 렌더 − 실제 평균 {td.get("mean", 0):+.3f} mm, '
                         f'95% {td.get("p95_abs", 0):.3f} mm')
        if 'fx_ratio' in s and abs(s['fx_ratio']['mean'] - 1) > 0.005:
            lines.append(f'{fam}: 경고 - 투영 행렬 초점거리 / K = {s["fx_ratio"]["mean"]:.4f} (Isaac 조리개 처리 확인)')
    return '\n'.join(lines)


# ----------------------------------------------------------------------------- Isaac 없는 합성 기록
def synthetic(scn_paths: list[str], out: str, period: float = 1.0, roi: int = 160, fixed: bool = True,
              fixed_size: tuple[int, int] = (320, 180), log=print) -> None:
    """운동학 전문가(완벽 추종) 궤적에서 numpy 광선 추적으로 손목·고정 기록을 만든다 (수신기와 같은 형식)."""
    from .expert import ScriptedExpert
    from .episode import run_kinematic
    for p in scn_paths:
        scn = load_scenario(p)
        stem = os.path.splitext(os.path.basename(p))[0]
        if stem.startswith('part'):   # make_scenarios --n 이름은 시편군 머리말이 없어 겹친다
            stem = f'{scn["geometry"].get("joint", "fillet_t")}_{stem}'
        m = PartErrorModel(scn)
        ex = ScriptedExpert(m, np.eye(4), np.random.default_rng(0))
        s = dc.spec(dc.WRIST, roi=roi, period=period)
        u0, v0, w, h = dc.roi_window(s)
        K = dc.crop_K(dc.intrinsics(s), u0, v0)
        T_start = ex.seam_pose(0.0, 0.0, ex.ex['standoff_mm'] * MM)
        az = dc.wrist_azimuth(T_start[:3, :3], m.seam_est(np.array([0.0]))[1][0][:, 0])
        T_tcp_cam = dc.T_tcp_tool() @ dc.T_tool_wrist(s, az)
        Ttc = dc.T_tool_wrist(s, az)
        rec = run_kinematic(scn)
        t = np.asarray(rec.rows['t'])
        frames: dict[str, list] = {}
        last = -1e9
        for i in range(len(t)):
            if not rec.rows['arc_on'][i] or t[i] - last < period - 1e-9:
                continue
            last = t[i]
            T_tool = np.asarray(rec.rows['T_target'][i])
            T_cam = T_tool @ Ttc
            s_arc = float(rec.rows['s_arc'][i])
            aim = T_tool[:3, :3] @ dc.aim_point_tool(s, az) + T_tool[:3, 3]
            depth = raycast_depth(workpiece_triangles(m, s_arc), K, T_cam, w, h, center=aim, radius=0.06)
            for k, v in (('depth', depth), ('T_base_cam', T_cam), ('t', t[i]), ('seq', i), ('s_arc', s_arc)):
                frames.setdefault(k, []).append(v)
        dc.save_wrist(os.path.join(out, 'wrist', f'{stem}_r0.npz'), frames, K, T_tcp_cam, az, scn, s, reset_id='0',
                      renderer='numpy')   # numpy 광선 추적은 가접을 그리지 않음 → 가접 비교 생략
        rec.save(os.path.join(out, 'episodes', stem + '.npz'), scn, result='done', runner='kinematic')
        # 운동학 기록에는 t_sim이 없으므로 같은 시각으로 채운 사본을 쓴다 (비교에서 기록과 맞출 때 씀)
        ep = os.path.join(out, 'episodes', stem + '.npz')
        with np.load(ep, allow_pickle=False) as z:
            arr = {k: z[k] for k in z.files}
        arr['t_sim'] = arr['t']
        np.savez_compressed(ep, **arr)
        if fixed:
            f = dc.spec(dc.FIXED, width=fixed_size[0], height=fixed_size[1])
            Tf = dc.T_base_fixed(f, m)
            mid = m.seam_true(np.array([0.5]), 0.0)[0][0]
            depth = raycast_depth(workpiece_triangles(m, 0.0), dc.intrinsics(f), Tf, f['width'], f['height'],
                                  center=mid, radius=0.4)
            dc.save_fixed(os.path.join(out, 'fixed', f'{stem}_r0.npz'), depth, dc.intrinsics(f), Tf, scn, m.T_place, 0.0,
                          camera='fixed', synthetic=True)
        log(f'합성 {stem}: 손목 {len(frames.get("t", []))}장')


def main(argv=None):
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(encoding='utf-8')
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('depth', nargs='?', help='depth 기록 폴더 (wrist/ 를 담은 것) 또는 손목 .npz 파일 '
                    '(* 패턴 가능, 예: <depth>/wrist/*mixed_0003_r*.npz)')
    ap.add_argument('--exp', help='실험 ID: depth = outputs/experiments/<ID>/depth, 에피소드 = 그 실험의 episodes_isaac/')
    ap.add_argument('--episodes', action='append', help='에피소드 기록 폴더 (여러 번 줄 수 있음, 하위 폴더까지 찾음)')
    ap.add_argument('--noise-mm', type=float, default=0.0, help='픽셀마다 깊이 노이즈 표준편차 [mm] (기본 0 = 이상적)')
    ap.add_argument('--stereo', action='store_true', help='D405 스테레오 깊이 노이즈 근사 σ = z²·0.08/(f·18 mm)')
    ap.add_argument('--dropout', type=float, default=0.0, help='픽셀 구멍 확률')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--stride', type=int, default=1, help='픽셀 건너뛰기 (속도)')
    ap.add_argument('--numpy-render', action='store_true', help='같은 자세로 numpy 광선 추적 depth도 비교')
    ap.add_argument('--follower-urdf', help='opti3 URDF. 주면 관절 정기구학으로 구한 카메라 자세와 렌더 기록 자세를 비교하고, '
                    '1 mm 넘게 다르면 정기구학 자세로 단면을 잰다 (pinocchio)')
    ap.add_argument('--pose', choices=('auto', 'render', 'fk'), default='auto',
                    help='손목 카메라 자세: auto(기본, 위 규칙) / render(camera_params 기록) / fk(관절 정기구학)')
    ap.add_argument('--lag-search', type=int, default=0,
                    help='진단: 렌더 영상이 최대 몇 물리 스텝 전 자세인지 찾음 (에피소드의 q_meas, --follower-urdf 필요). '
                    '장마다 면 오차가 가장 작은 스텝의 자세로 잰다')
    ap.add_argument('--out', help='결과 JSON (기본 <depth>/compare.json)')
    ap.add_argument('--synthetic', nargs='+', metavar='SCENARIO', help='Isaac 없이 합성 기록을 <depth>에 만든 뒤 비교')
    args = ap.parse_args(argv)

    from common import paths
    depth = args.depth
    ep_dirs = list(args.episodes or [])
    if args.exp:
        depth = depth or str(paths.exp_dir(args.exp, 'depth'))
        ep_dirs.append(str(paths.exp_dir(args.exp, 'episodes_isaac')))
    if not depth:
        depth = str(paths.scratch_dir('depth'))
    if args.synthetic:
        scns = []
        for p in args.synthetic:
            scns += sorted(glob.glob(os.path.join(p, '*.json'))) if os.path.isdir(p) else [p]
        synthetic(scns, depth)
        ep_dirs.append(os.path.join(depth, 'episodes'))
    if glob.has_magic(depth):          # Windows cmd는 *를 펴 주지 않으므로 여기서 편다
        files = sorted(glob.glob(depth))
    else:
        files = [depth] if depth.endswith('.npz') else sorted(glob.glob(os.path.join(depth, 'wrist', '*.npz')))
    if not files:
        sys.exit(f'손목 카메라 기록이 없습니다: {depth}/wrist/*.npz')
    paths.record_stage(args.exp, 'compare_depth', depth=depth, noise_mm=args.noise_mm, stereo=args.stereo,
                       dropout=args.dropout)
    rng = np.random.default_rng(args.seed)
    res = []
    for p in files:
        r = compare_file(p, ep_dirs, rng, args.noise_mm, args.stereo, args.dropout, args.numpy_render,
                         args.follower_urdf, args.stride, args.pose, args.lag_search)
        n_ok = sum(f['ok'] for f in r['frames'])
        print(f'{r["file"]}: {r["family"]} {n_ok}/{len(r["frames"])}장 측정' + (f', 기록 {r["episode"]}' if r['episode'] else ''))
        res.append(r)
    summ = summarize(res)
    print(table(summ))
    out = args.out or os.path.join(depth if os.path.isdir(depth) else os.path.dirname(depth), 'compare.json')
    with open(out, 'w', encoding='utf-8') as f:
        json.dump({'settings': {'noise_mm': args.noise_mm, 'stereo': args.stereo, 'dropout': args.dropout,
                                'numpy_render': args.numpy_render}, 'summary': summ, 'files': res},
                  f, ensure_ascii=False, indent=1)
    print(f'결과: {out}')
    return summ


if __name__ == '__main__':
    main()
