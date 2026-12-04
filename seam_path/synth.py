"""합성 고정 셀 카메라 depth: 시나리오의 변형된 모재 메시를 핀홀 카메라로 래스터화하고, 노이즈·구멍·가림·튀는 점을 넣는다.

모재 메시는 Isaac 장면과 같은 PartErrorModel.deform_points 메시다 (이음매 방향 60칸, 가접은 그리지 않음).
그래서 합성 캡처의 정답 자세는 T_place이고, 표면에는 형상 오차(휨, 물결, 틈새, 단차, 진원도, 웹 직각도)가 들어 있다.
노이즈 수치는 config/cell_camera.yaml이며 모두 가정치다 (실제 카메라로 재서 맞출 것).

    python -m seam_path.synth --family butt_v --n 20 --exp 20261204-seam-icp       # → captures/<군>/
    python -m seam_path.synth --scenarios outputs/experiments/<ID>/batch --out <폴더>
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import yaml

from common import paths
from sim_errors.part_errors import PartErrorModel, family_cfg, sample_scenario

from .cad import PartCAD
from .io import save_capture

CFG_PATH = Path(__file__).resolve().parent / 'config' / 'cell_camera.yaml'
PART_CFG = Path(__file__).resolve().parent.parent / 'sim_errors' / 'config' / 'part_errors.yaml'
MM, DEG = 1e-3, math.pi / 180


def load_camera_cfg(path=CFG_PATH) -> dict:
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def intrinsics(width: int, height: int, hfov_deg: float) -> np.ndarray:
    f = width / 2 / math.tan(hfov_deg * DEG / 2)
    return np.array([[f, 0.0, (width - 1) / 2], [0.0, f, (height - 1) / 2], [0.0, 0.0, 1.0]])


def look_at(pos, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """카메라 광학 좌표계(OpenCV: z 앞, y 아래) 자세. 영상 위쪽이 up 쪽이 되게 한다."""
    pos, target, up = (np.asarray(v, dtype=float) for v in (pos, target, up))
    z = target - pos
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-9:
        x = np.cross(z, [1.0, 0.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    T = np.eye(4)
    T[:3, :3] = np.stack([x, y, z], axis=-1)
    T[:3, 3] = pos
    return T


def fixed_camera_pose(model: PartErrorModel, T_nominal, offset=(-0.25, -0.25, 0.55)) -> np.ndarray:
    """고정 셀 카메라: 명목 모재 좌표계에서 이음매 시작점 + offset 위치, 명목 이음매 가운데를 본다.
    기본: 토치 쪽(-y) 0.25 m, 시작 끝 바깥(-x) 0.25 m, 위로 0.55 m (config/cell_camera.yaml, 시편군별 값 있음)."""
    T_nominal = np.asarray(T_nominal, dtype=float)
    p0, p_mid = model.nominal(0.0)[0][0], model.nominal(0.5)[0][0]
    pos = T_nominal[:3, :3] @ (p0 + np.asarray(offset)) + T_nominal[:3, 3]
    tgt = T_nominal[:3, :3] @ p_mid + T_nominal[:3, 3]
    return look_at(pos, tgt, up=T_nominal[:3, 2])


def deformed_mesh(scn: dict, s_arc: float = 0.0, nx: int = 60):
    """시나리오의 실제 모재 메시 (로봇 베이스 기준): (꼭짓점, 삼각형). CAD와 같은 위상이다."""
    cad = PartCAD(scn['geometry'], 0.0, nx)
    Vf, plate, F = cad.flat_mesh()
    model = PartErrorModel(json.loads(json.dumps(scn)))
    return model.deform_points(Vf, plate, s_arc), F


def render_depth(V, F, K, T_base_cam, width: int, height: int, near: float = 0.05):
    """삼각형 메시(베이스 기준) 래스터화 → (depth (H,W), 삼각형 번호 (H,W), -1 = 없음). 원근 보정 1/z 보간, z 버퍼."""
    T = np.asarray(T_base_cam, dtype=float)
    Pc = (np.asarray(V, dtype=float) - T[:3, 3]) @ T[:3, :3]
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    z = Pc[:, 2]
    with np.errstate(divide='ignore', invalid='ignore'):
        u = fx * Pc[:, 0] / z + cx
        v = fy * Pc[:, 1] / z + cy
    depth = np.full((height, width), np.inf)
    tri = np.full((height, width), -1, dtype=np.int64)
    for t, (a, b, c) in enumerate(F):
        if min(z[a], z[b], z[c]) < near:
            continue
        ua, ub, uc, va, vb, vc = u[a], u[b], u[c], v[a], v[b], v[c]
        area = (ub - ua) * (vc - va) - (uc - ua) * (vb - va)
        if abs(area) < 1e-12:
            continue
        j0, j1 = max(0, int(math.ceil(min(ua, ub, uc)))), min(width - 1, int(math.floor(max(ua, ub, uc))))
        i0, i1 = max(0, int(math.ceil(min(va, vb, vc)))), min(height - 1, int(math.floor(max(va, vb, vc))))
        if j0 > j1 or i0 > i1:
            continue
        jj, ii = np.meshgrid(np.arange(j0, j1 + 1), np.arange(i0, i1 + 1))
        w0 = ((ub - jj) * (vc - ii) - (uc - jj) * (vb - ii)) / area
        w1 = ((uc - jj) * (va - ii) - (ua - jj) * (vc - ii)) / area
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-9) & (w1 >= -1e-9) & (w2 >= -1e-9)
        if not inside.any():
            continue
        d = 1.0 / (w0 / z[a] + w1 / z[b] + w2 / z[c])
        ii, jj, d = ii[inside], jj[inside], d[inside]
        closer = d < depth[ii, jj]
        depth[ii[closer], jj[closer]] = d[closer]
        tri[ii[closer], jj[closer]] = t
    depth[~np.isfinite(depth)] = 0.0
    return depth, tri


def degrade(depth, tri, V, F, K, T_base_cam, rng: np.random.Generator, noise: dict) -> np.ndarray:
    """depth 영상에 센서 결함을 넣는다 (모두 가정치, config/cell_camera.yaml noise 섹션).
    - 기울기 구멍: 시선과 면 법선 사이 각이 grazing_deg보다 크면 측정 없음
    - 깊이 노이즈: σ = sigma_mm · (z / sigma_ref_m)² / cos(입사각)^incidence_power
    - 점 구멍(dropout), 금속 반사 덩어리 구멍(specular_blobs, 반지름 px)
    - 가림(occluders): 카메라와 모재 사이 막대(클램프·호스 흉내), 모재 대신 그 깊이가 찍힘
    - 튀는 점(flying_pixel): 깊이 경계 픽셀이 앞뒤 깊이 사이 값이 됨
    """
    d = depth.copy()
    H, W = d.shape
    ok = d > 0
    T = np.asarray(T_base_cam, dtype=float)
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(B - A, C - A)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-15)
    ii, jj = np.nonzero(ok)
    ray = np.stack([(jj - K[0, 2]) / K[0, 0], (ii - K[1, 2]) / K[1, 1], np.ones(len(ii))], axis=-1)
    ray = ray @ T[:3, :3].T
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    cosi = np.abs(np.sum(ray * n[tri[ii, jj]], axis=1))
    graze = cosi < math.cos(noise.get('grazing_deg', 80.0) * DEG)
    sig = (noise.get('sigma_mm', 0.5) * MM * (d[ii, jj] / noise.get('sigma_ref_m', 0.6)) ** 2
           / np.maximum(cosi, 0.05) ** noise.get('incidence_power', 0.5))
    # 튀는 점: 깊이 경계(이웃과 차이 > flying_jump_mm) 픽셀 일부를 이웃과 섞음 (노이즈보다 먼저 판정)
    fp = noise.get('flying_pixel', 0.0)
    if fp > 0:
        pad = np.pad(depth, 1, mode='edge')
        nb = np.stack([pad[1:-1, :-2], pad[1:-1, 2:], pad[:-2, 1:-1], pad[2:, 1:-1]])
        jump = np.max(np.abs(nb - depth[None]), axis=0) > noise.get('flying_jump_mm', 5.0) * MM
        fl = jump & ok & (rng.uniform(size=d.shape) < fp)
        far = np.max(np.where(nb > 0, nb, 0.0), axis=0)
        mix = rng.uniform(size=d.shape)
        d[fl] = depth[fl] * mix[fl] + far[fl] * (1 - mix[fl])
    d[ii, jj] += rng.normal(size=len(ii)) * sig
    d[ii[graze], jj[graze]] = 0.0
    d[rng.uniform(size=d.shape) < noise.get('dropout', 0.0)] = 0.0
    nb_lo, nb_hi = noise.get('specular_blobs', [0, 0])
    for _ in range(int(rng.integers(nb_lo, nb_hi + 1))):
        r = rng.uniform(*noise.get('specular_radius_px', [3, 12])) * W / 640
        ci, cj = rng.integers(0, H), rng.integers(0, W)
        yy, xx = np.ogrid[:H, :W]
        d[(yy - ci) ** 2 + (xx - cj) ** 2 < r * r] = 0.0
    o_lo, o_hi = noise.get('occluders', [0, 0])
    for _ in range(int(rng.integers(o_lo, o_hi + 1))):
        # 영상을 가로지르는 막대: 폭 occluder_width_px, 깊이 = 그 자리 모재보다 occluder_gap_m 앞
        wpx = rng.uniform(*noise.get('occluder_width_px', [15, 40])) * W / 640
        ang = rng.uniform(0, math.pi)
        c0 = np.array([rng.uniform(0, W), rng.uniform(0, H)])
        yy, xx = np.mgrid[0:H, 0:W]
        dist = np.abs((xx - c0[0]) * math.sin(ang) - (yy - c0[1]) * math.cos(ang))
        bar = dist < wpx / 2
        zbar = np.median(depth[ok]) - rng.uniform(*noise.get('occluder_gap_m', [0.05, 0.2]))
        d[bar] = zbar + rng.normal(scale=0.002, size=int(bar.sum()))
    d[d < 0] = 0.0
    return d.astype(np.float32)


def synth_capture(scn: dict, rng: np.random.Generator, cam_cfg: dict, s_arc: float = 0.0, clean: bool = False) -> dict:
    """시나리오 하나의 고정 카메라 캡처 (io.save_capture 키 그대로). clean이면 노이즈·가림 없음."""
    model = PartErrorModel(json.loads(json.dumps(scn)))
    cam = cam_cfg['camera']
    K = intrinsics(cam['width'], cam['height'], cam['hfov_deg'])
    offset = (cam.get('offset_m_by_joint') or {}).get(model.joint, cam.get('offset_m', (-0.25, -0.25, 0.55)))
    T_cam = fixed_camera_pose(model, scn['T_nominal'], offset)
    V, F = deformed_mesh(scn, s_arc, cam_cfg.get('mesh_nx', 60))
    depth, tri = render_depth(V, F, K, T_cam, cam['width'], cam['height'])
    if not clean:
        depth = degrade(depth, tri, V, F, K, T_cam, rng, cam_cfg.get('noise', {}))
    depth = depth.astype(np.float32)
    depth[(depth < cam.get('clip_m', [0.0, 1e9])[0]) | (depth > cam.get('clip_m', [0.0, 1e9])[1])] = 0.0
    return {'depth': depth, 'K': K, 'T_base_cam': T_cam, 'scenario': json.dumps(scn), 'T_place': model.T_place,
            's_arc': s_arc, 'camera': 'fixed', 'synthetic': True}


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description='합성 고정 셀 카메라 캡처(.npz) 만들기')
    ap.add_argument('--family', default='fillet_t', help='시편군 (fillet_t, fillet_corner, butt_v, pipe_girth)')
    ap.add_argument('--n', type=int, default=10, help='시나리오 수 (--scenarios가 없을 때)')
    ap.add_argument('--scenarios', help='시나리오 json 폴더 (주면 그 시나리오를 그대로 씀, --family·--n 무시)')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--clean', action='store_true', help='노이즈·구멍·가림 없이')
    ap.add_argument('--camera-cfg', default=str(CFG_PATH))
    ap.add_argument('--out', help='출력 폴더 (기본: --exp의 captures/<군>/, 없으면 outputs/scratch/captures/<군>/)')
    paths.add_exp_arg(ap)
    a = ap.parse_args(argv)
    cam_cfg = load_camera_cfg(a.camera_cfg)
    rng = np.random.default_rng(a.seed)
    if a.scenarios:
        files = sorted(Path(a.scenarios).glob('*.json'))
        scns = [(f.stem, json.loads(f.read_text(encoding='utf-8'))) for f in files]
        tag = 'scenarios'
    else:
        with open(PART_CFG, encoding='utf-8') as f:
            cfg = family_cfg(yaml.safe_load(f), a.family)
        scns = [(f'{a.family}_{k:04d}', sample_scenario(cfg, rng, seed=a.seed * 100000 + k)) for k in range(a.n)]
        tag = a.family
    out = Path(a.out) if a.out else (paths.exp_dir(a.exp, 'captures') / tag if a.exp else
                                     paths.scratch_dir('captures', tag))
    paths.record_stage(a.exp, 'seam_path.synth', out=out, family=tag, n=len(scns), seed=a.seed,
                       camera_cfg_sha256=paths.file_sha256(a.camera_cfg), clean=a.clean)
    for name, scn in scns:
        cap = synth_capture(scn, rng, cam_cfg, clean=a.clean)
        p = save_capture(out / f'{name}.npz', **cap)
        print(f'{p}  점 {int((cap["depth"] > 0).sum())}개')


if __name__ == '__main__':
    main()
