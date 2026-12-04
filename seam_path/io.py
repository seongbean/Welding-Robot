"""고정 셀 카메라 캡처 파일 (.npz) 형식. Isaac 렌더 캡처(sim_bridge, 렌더 depth 스레드)와 합성 캡처(synth.py)가 같이 쓴다.

키 (길이 m)
- depth (H,W) float32: 광축 방향 거리. 0 또는 NaN = 측정 없음
- K (3,3): OpenCV 핀홀 내부 행렬
- T_base_cam (4,4): 카메라 광학 좌표계(OpenCV: x 오른쪽, y 아래, z 앞)의 로봇 베이스(link0) 기준 자세.
  USD 카메라(-z 앞, +y 위)라면 T_base_usdcam @ diag(1, -1, -1, 1)
- points (N,3) float32 (선택): depth 대신 베이스 기준 점군
- scenario (str): 실제로 쓴 시나리오 JSON (자동 배치 뒤라 T_nominal이 배치된 값)
- T_place (4,4): 실제 모재 자세 = T_nominal @ place (ICP 정답)
- s_arc (float): 캡처 때 아크 진행도 (용접 전 스캔은 0)
그 밖의 키(camera, seq, t, reset_id, q 등)는 읽지 않고 남겨 둔다.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def depth_to_points(depth, K, T_base_cam=None, stride: int = 1) -> np.ndarray:
    """depth 영상 → 점군 (n,3). T_base_cam을 주면 베이스 기준, 아니면 카메라 광학 좌표계."""
    d = np.asarray(depth, dtype=float)[::stride, ::stride]
    H, W = d.shape
    i, j = np.mgrid[0:H, 0:W]
    i, j = i * stride, j * stride
    ok = np.isfinite(d) & (d > 0)
    z = d[ok]
    K = np.asarray(K, dtype=float)
    x = (j[ok] - K[0, 2]) * z / K[0, 0]
    y = (i[ok] - K[1, 2]) * z / K[1, 1]
    P = np.stack([x, y, z], axis=-1)
    if T_base_cam is not None:
        T = np.asarray(T_base_cam, dtype=float)
        P = P @ T[:3, :3].T + T[:3, 3]
    return P


def save_capture(path, *, depth=None, K=None, T_base_cam=None, points=None, scenario=None, T_place=None,
                 s_arc: float = 0.0, **extra) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    d = {'s_arc': np.float64(s_arc)}
    for k, v in (('depth', depth), ('K', K), ('T_base_cam', T_base_cam), ('points', points), ('T_place', T_place)):
        if v is not None:
            d[k] = np.asarray(v, dtype=np.float32 if k in ('depth', 'points') else np.float64)
    if scenario is not None:
        d['scenario'] = np.array(scenario if isinstance(scenario, str) else json.dumps(scenario))
    d.update({k: np.asarray(v) for k, v in extra.items()})
    np.savez_compressed(path, **d)
    return path


def load_capture(path, stride: int = 1) -> dict:
    """캡처 → {'points' (베이스 기준), 'cam_pos', 'scenario' (dict 또는 None), 'T_place', 's_arc', 'path', 원래 키...}."""
    with np.load(path, allow_pickle=False) as z:
        raw = {k: z[k] for k in z.files}
    out = dict(raw)
    if 'points' in raw:
        out['points'] = np.asarray(raw['points'], dtype=float)
    elif 'depth' in raw:
        out['points'] = depth_to_points(raw['depth'], raw['K'], raw['T_base_cam'], stride)
    else:
        raise ValueError(f'{path}: depth도 points도 없습니다')
    out['cam_pos'] = np.asarray(raw['T_base_cam'], dtype=float)[:3, 3] if 'T_base_cam' in raw else None
    out['scenario'] = json.loads(str(raw['scenario'])) if 'scenario' in raw else None
    out['T_place'] = np.asarray(raw['T_place'], dtype=float) if 'T_place' in raw else None
    out['s_arc'] = float(raw['s_arc']) if 's_arc' in raw else 0.0
    out['path'] = str(path)
    return out
