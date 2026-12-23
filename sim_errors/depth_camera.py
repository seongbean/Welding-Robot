"""손목·고정 depth 카메라의 가정값과 기하 (numpy만 사용, Isaac Sim 파이썬에서도 import).

렌더 depth 단면을 계산 단면(part_errors.section_fit)과 비교하려고 Isaac 장면에 두 카메라를 둔다
(sim_bridge/isaac_opti3_receiver.py --depth-out, 비교는 sim_errors/compare_depth.py). 학습 파이프라인은 바꾸지 않는다.

카메라 모델·장착 위치는 정해지지 않았으므로 아래 값은 모두 가정치다 (docs/design-decisions.md "렌더 depth 단면 검증").
- 손목 카메라 (WRIST): RealSense D405급 (최소 거리 7 cm, 수평 시야 87°, 848×480). 토치에 붙어 같이 움직인다.
  툴 좌표계(토치 팁, z = 토치 방향) 기준으로 토치 축을 따라 110 mm 위, 진행 방향으로 60 mm 앞에 두고
  토치 앞 30 mm(laser_lookahead) 지점을 본다 (거리 약 116 mm). 진행 방향은 에피소드 시작 때 추정 경로 접선을
  툴 좌표계로 옮겨 정한다(azimuth). 실기로 치면 토치 둘레를 돌릴 수 있는 브래킷을 시편마다 맞춰 두는 것.
- 고정 카메라 (FIXED): D435급 (0.28 m~, 87°, 1280×720). 셀에 고정, 모재 명목 배치(T_nominal) 기준
  이음매 시작점에서 필릿 (-0.25, -0.25, +0.55) m(모재 좌표계: 이음매 뒤쪽·토치 쪽·위), 맞대기 (-0.25, 0, +0.60) m
  자리에서 이음매 가운데를 본다. 파이프는 꼭대기(이음매 가운데) 바로 위 0.6 m에서 내려다본다.
  ICP(이음매 경로 모듈)용 점군만 찍는다. 찍을 때는 로봇을 숨긴다(로봇이 셀에 들어오기 전 스캔).

좌표 규약
- 카메라 자세 T_base_cam은 OpenCV 광학 좌표계 (x 오른쪽, y 아래, z 앞) 를 로봇 베이스(link0) 기준으로 나타낸 것.
- USD 카메라는 -z를 보고 +y가 위: T_usdcam = T_cvcam @ FLIP, FLIP = diag(1, -1, -1, 1).
- 내부 행렬 K는 OpenCV 규약 (픽셀 중심 = 정수 좌표, cx = (W - 1)/2).
- depth는 광축 방향 거리 [m] (Isaac distance_to_image_plane), 0 또는 NaN = 측정 없음.
"""
from __future__ import annotations

import copy
import math

import numpy as np

# weld_teleop/config/follower_opti3.yaml의 tool_xyz, tool_rpy (opti3.urdf tcp → 토치 팁). 테스트가 yaml과 같은지 확인한다.
TOOL_XYZ = (0.1876, 0.0, 0.368)
TOOL_RPY = (0.0, 0.7854, 0.0)
FLIP = np.diag([1.0, -1.0, -1.0, 1.0])

# 장면 USD 안 카메라 프림 경로 (assets/isaac/opti3_welding_scene/depth_cameras.usda)
WRIST_PRIM = '/World/indy/link6/tcp/wrist_depth_cam'
FIXED_PRIM = '/World/cell_depth_cam'

WRIST = {
    'name': 'wrist', 'model': 'RealSense D405급 (가정)',
    'width': 848, 'height': 480, 'hfov_deg': 87.0,
    'min_z': 0.07, 'max_z': 0.5,            # 최소 거리보다 가까운 것은 가리기만 하고 값은 없음 (실제 스테레오와 같게)
    'forward': 0.060, 'up': 0.110,          # 툴 좌표계: 진행 방향 앞 / 토치 축 위 (팁 기준)
    'look_ahead': 0.030, 'look_below': 0.002,   # 보는 점: 진행 방향 앞 30 mm, 토치 방향으로 2 mm (standoff)
    'roi': 256,                             # 저장할 가운데 영역 (픽셀, 정사각). 0이면 전체
    'period': 0.5,                          # 용접 중 찍는 주기 [s 시뮬레이션 시각]
}
FIXED = {
    'name': 'fixed', 'model': 'RealSense D435급 (가정)',
    'width': 1280, 'height': 720, 'hfov_deg': 87.0,
    'min_z': 0.28, 'max_z': 3.0,
    'offset_part': (-0.25, -0.25, 0.55),    # 모재 좌표계, 이음매 시작점 기준 카메라 위치 [m] (필릿: 토치 쪽 위)
    'offset_by_joint': {'butt_v': (-0.25, 0.0, 0.60)},   # 맞대기: 바로 위
    'above_mid_by_joint': {'pipe_girth': 0.60},          # 파이프: 이음매 가운데(꼭대기) 바로 위 높이 [m]
}
# 고정 카메라 위치는 이음매 경로 모듈(seam_path/config/cell_camera.yaml)의 합성 ICP 시험 결과와 맞춘 값:
# 시작점 뒤 0.25 m라야 끝면이 덜 비스듬해 이음매 방향 ICP 오차가 0.05-0.07 mm, 맞대기는 토치 쪽에서 보면
# 먼 쪽 개선 면이 84° 비스듬해 점이 거의 안 맺혀 바로 위에서 본다. 파이프는 시작점 뒤에서 보면 호의 먼 끝(17%)이
# 안 보이고 축 둘레 회전은 어차피 못 재므로 꼭대기 바로 위 0.6 m에서 ±50° 호 전체를 본다.
USD_H_APERTURE_MM = 20.955                 # USD 카메라 기본 수평 조리개. 초점거리는 시야각으로 정한다


def spec(base: dict, **over) -> dict:
    """가정값 사본에 일부만 바꾼 것."""
    s = copy.deepcopy(base)
    s.update({k: v for k, v in over.items() if v is not None})
    return s


def rpy_to_R(rpy) -> np.ndarray:
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def make_T(R, t) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def T_tcp_tool() -> np.ndarray:
    return make_T(rpy_to_R(TOOL_RPY), TOOL_XYZ)


def quat_xyzw_to_R(q) -> np.ndarray:
    x, y, z, w = (float(v) for v in q)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def intrinsics(s: dict) -> np.ndarray:
    """OpenCV 내부 행렬 (정사각 픽셀, 광축 = 영상 가운데)."""
    W, H = s['width'], s['height']
    f = (W / 2) / math.tan(math.radians(s['hfov_deg']) / 2)
    return np.array([[f, 0.0, (W - 1) / 2], [0.0, f, (H - 1) / 2], [0.0, 0.0, 1.0]])


def usd_lens(s: dict) -> dict:
    """USD Camera 속성: 초점거리·조리개 [mm] (시야각이 K와 같게)."""
    ha = USD_H_APERTURE_MM
    return {'focalLength': ha / 2 / math.tan(math.radians(s['hfov_deg']) / 2),
            'horizontalAperture': ha, 'verticalAperture': ha * s['height'] / s['width']}


def roi_window(s: dict) -> tuple[int, int, int, int]:
    """저장할 영역 (u0, v0, w, h). roi가 0이면 전체."""
    W, H, r = s['width'], s['height'], int(s.get('roi', 0) or 0)
    if r <= 0 or r >= min(W, H):
        return 0, 0, W, H
    return (W - r) // 2, (H - r) // 2, r, r


def crop_K(K: np.ndarray, u0: int, v0: int) -> np.ndarray:
    K = np.array(K, dtype=float)
    K[0, 2] -= u0
    K[1, 2] -= v0
    return K


def look_at(pos, target, down_hint) -> np.ndarray:
    """OpenCV 카메라 자세: z = pos→target, y(영상 아래) = down_hint를 광축에 수직으로 만든 것, x = y × z."""
    pos, target = np.asarray(pos, dtype=float), np.asarray(target, dtype=float)
    z = target - pos
    z /= np.linalg.norm(z)
    y = np.asarray(down_hint, dtype=float) - (np.asarray(down_hint, dtype=float) @ z) * z
    if np.linalg.norm(y) < 1e-6:
        raise ValueError('down_hint가 광축과 평행합니다')
    y /= np.linalg.norm(y)
    return make_T(np.stack([np.cross(y, z), y, z], axis=-1), pos)


def wrist_azimuth(R_base_tool: np.ndarray, t_seam_base: np.ndarray) -> float:
    """진행 방향(이음매 접선)을 툴 좌표계 xy 평면에 옮긴 각 [rad] (툴 x축 기준)."""
    a = np.asarray(R_base_tool, dtype=float).T @ np.asarray(t_seam_base, dtype=float)
    return math.atan2(a[1], a[0])


def T_tool_wrist(s: dict, azimuth: float) -> np.ndarray:
    """툴 좌표계(팁, z = 토치 방향) 기준 손목 카메라 OpenCV 자세."""
    a = np.array([math.cos(azimuth), math.sin(azimuth), 0.0])
    z = np.array([0.0, 0.0, 1.0])
    pos = s['forward'] * a - s['up'] * z
    target = s['look_ahead'] * a + s['look_below'] * z
    return look_at(pos, target, a)


def aim_point_tool(s: dict, azimuth: float) -> np.ndarray:
    a = np.array([math.cos(azimuth), math.sin(azimuth), 0.0])
    return s['look_ahead'] * a + s['look_below'] * np.array([0.0, 0.0, 1.0])


def T_base_fixed(s: dict, model) -> np.ndarray:
    """고정 카메라 OpenCV 자세 (로봇 베이스 기준). 모재 명목 배치(T_nominal)에서 정하므로 배치 오차는 카메라에 대해 실제로 남는다."""
    Tn = np.asarray(model.scn['T_nominal'], dtype=float)
    start = model.nominal(0.0)[0][0]
    mid = model.nominal(0.5)[0][0]
    joint = model.scn['geometry'].get('joint', 'fillet_t')
    above = (s.get('above_mid_by_joint') or {}).get(joint)
    if above is not None:
        pos_part = mid + np.array([0.0, 0.0, float(above)])
    else:
        pos_part = start + np.asarray((s.get('offset_by_joint') or {}).get(joint, s['offset_part']), dtype=float)
    pos = Tn[:3, :3] @ pos_part + Tn[:3, 3]
    target = Tn[:3, :3] @ mid + Tn[:3, 3]
    ray = (target - pos) / np.linalg.norm(target - pos)
    down = -Tn[:3, 2] if abs(ray @ Tn[:3, 2]) < 0.99 else Tn[:3, 0]   # 영상 아래 = 모재 아래쪽 (바로 위면 이음매 방향)
    return look_at(pos, target, down)


def T_from_view(view16) -> np.ndarray:
    """Replicator camera_params의 cameraViewTransform(월드→카메라, USD 행벡터 규약, 16개) → 월드 기준 USD 카메라 자세."""
    V = np.asarray(view16, dtype=float).reshape(4, 4)
    return np.linalg.inv(V.T)


def depth_to_points(depth, K, T_base_cam=None, min_z: float = 0.0, max_z: float = np.inf, stride: int = 1):
    """depth (H,W) [m, 광축 거리] → 점 (n,3). T_base_cam(OpenCV)를 주면 베이스 기준, 아니면 카메라 기준.
    반환: (점, 픽셀 (n,2) [u, v])."""
    d = np.asarray(depth, dtype=float)[::stride, ::stride]
    v, u = np.mgrid[0:d.shape[0], 0:d.shape[1]]
    u, v = u * stride, v * stride
    ok = np.isfinite(d) & (d > max(min_z, 0.0)) & (d <= max_z)
    z = d[ok]
    x = (u[ok] - K[0, 2]) / K[0, 0] * z
    y = (v[ok] - K[1, 2]) / K[1, 1] * z
    P = np.stack([x, y, z], axis=-1)
    if T_base_cam is not None:
        T = np.asarray(T_base_cam, dtype=float)
        P = P @ T[:3, :3].T + T[:3, 3]
    return P, np.stack([u[ok], v[ok]], axis=-1)


def depth_noise(depth, rng: np.random.Generator, sigma: float = 0.0, dropout: float = 0.0,
                stereo: dict | None = None) -> np.ndarray:
    """렌더 depth(이상적)에 노이즈를 넣은 사본. sigma [m] 고정 표준편차, stereo={'f_px','baseline','subpixel'}이면
    σ = z²·subpixel/(f·baseline) (스테레오 카메라 깊이 노이즈 근사). dropout = 픽셀 구멍 확률."""
    d = np.array(depth, dtype=float)
    ok = np.isfinite(d) & (d > 0)
    sd = np.full(d.shape, float(sigma))
    if stereo:
        sd = np.sqrt(sd ** 2 + (d ** 2 * stereo['subpixel'] / (stereo['f_px'] * stereo['baseline'])) ** 2)
    d[ok] += rng.normal(size=int(ok.sum())) * sd[ok]
    if dropout > 0:
        d[ok & (rng.uniform(size=d.shape) < dropout)] = 0.0
    return d


def encode_depth_u16(depth, scale: float = 1e-5) -> np.ndarray:
    """depth [m] → uint16 (scale m 단위, 기본 0.01 mm, 최대 0.655 m). 측정 없음·범위 밖은 0."""
    d = np.asarray(depth, dtype=float)
    q = np.where(np.isfinite(d) & (d > 0), np.round(d / scale), 0)
    q[q > 65535] = 0
    return q.astype(np.uint16)


def decode_depth_u16(q, scale: float = 1e-5) -> np.ndarray:
    return np.asarray(q, dtype=np.float64) * scale


# ----------------------------------------------------------------------------- 저장 형식 (수신기·합성 데이터·비교가 같이 씀)
def save_fixed(path: str, depth, K, T_base_cam, scn: dict, T_place, s_arc: float = 0.0, **extra) -> None:
    """고정 카메라 한 장 (이음매 경로 모듈 seam_path.io.load_capture와 맞춘 키).
    depth (H,W) float32 m (0 = 없음), K (3,3), T_base_cam (4,4) OpenCV 광학, scenario (배치 반영 JSON), T_place, s_arc."""
    import json
    import os
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    d = np.asarray(depth, dtype=np.float32).copy()
    d[~np.isfinite(d)] = 0.0
    np.savez_compressed(path, depth=d, K=np.asarray(K, dtype=float), T_base_cam=np.asarray(T_base_cam, dtype=float),
                        scenario=json.dumps(scn), T_place=np.asarray(T_place, dtype=float), s_arc=float(s_arc),
                        **extra)


def save_wrist(path: str, frames: dict, K, T_tcp_cam, azimuth: float, scn: dict, spec_used: dict,
               depth_scale: float = 1e-5, **extra) -> None:
    """손목 카메라 에피소드 하나. frames: depth (n,h,w) m 또는 depth_u16, T_base_cam (n,4,4), t, seq, s_arc, q (n,6) 등."""
    import json
    import os
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    arrs = {k: np.asarray(v) for k, v in frames.items()}
    if 'depth' in arrs:
        arrs['depth_u16'] = encode_depth_u16(arrs.pop('depth'), depth_scale)
    np.savez_compressed(path, **arrs, K=np.asarray(K, dtype=float), depth_scale=depth_scale,
                        T_tcp_cam=np.asarray(T_tcp_cam, dtype=float), azimuth=float(azimuth),
                        scenario=json.dumps(scn), camera='wrist', spec=json.dumps(spec_used, ensure_ascii=False),
                        **extra)


def load_wrist(path: str) -> dict:
    """save_wrist 파일 → dict (depth (n,h,w) m, scenario dict, spec dict, 나머지 배열)."""
    import json
    with np.load(path, allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    out['depth'] = decode_depth_u16(out.pop('depth_u16'), float(out.get('depth_scale', 1e-5)))
    out['scenario'] = json.loads(str(out['scenario']))
    out['spec'] = json.loads(str(out['spec'])) if 'spec' in out else dict(WRIST)
    return out
