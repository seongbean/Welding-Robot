"""ICP 자세 → 이음매 경로 p(s)·이음매 좌표계, 점군 국소 단면 맞춤 → 틈새 폭·국소 이음매 어긋남.

강체 경로: p(s) = T · p_nom(s), R(s) = R_T · R_nom(s). 지금 학습 데이터의 "추정 경로"(sim_errors p_est)와 같은 뜻이다.
국소 단면: 진행도마다 이음매 방향 seg 길이 띠의 점을 ICP 모재 좌표계(파이프는 펼친 좌표)로 옮겨
- 필릿: 바닥 판 면과 웹 면에 평면을 맞추고 두 평면의 교선 = 뿌리. 틈새는 고정 카메라로 못 재서 NaN (손목 단면 센서 몫)
- 맞대기·파이프: 홈 양옆 판 윗면에 평면을 맞추고, 개선 면은 CAD 방향으로 위치만 재서, 판마다 루트 끝 = 개선 면 위
  (윗면 높이 - h) 높이 점.
  틈새 = 두 루트 끝 좌우 거리, 이음매 점 = 두 루트 끝의 가운데 (sim_errors 정답 점과 같은 정의)
국소 어긋남(좌우·높이)은 강체 경로 좌표계에서 본 국소 뿌리 위치다. 강체 정합이 못 따라가는 형상 오차(휨·물결·단차)가
여기에 나온다. 고정 카메라 해상도(1 mm 안팎)와 노이즈 때문에 손목 단면 센서보다 거칠다.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .cad import PartCAD
from .icp import IcpResult, _inv, icp_point_to_plane

MM = 1e-3


@dataclass
class SeamEstimate:
    T: np.ndarray            # 베이스 ← 모재 (ICP)
    icp: IcpResult
    s: np.ndarray            # 진행도 격자 (n,)
    p: np.ndarray            # 강체 경로 점 (n,3), 베이스 기준
    R: np.ndarray            # 이음매 좌표계 (n,3,3), 베이스 기준 (x 진행, y 좌우, z 토치 반대)
    gap: np.ndarray          # 틈새 폭 (n,) [m], 못 재면 NaN
    local: np.ndarray        # 국소 뿌리 어긋남 (n,2) [좌우, 높이] [m], 강체 경로 좌표계, 못 재면 NaN
    cad: PartCAD
    std: np.ndarray = None   # 강체 경로 점의 사후 표준편차 (n,3) [진행, 좌우, 높이] [m] (점군 노이즈만 넣은 하한)

    def path(self, s):
        """임의 진행도의 강체 경로: (점 (n,3), 이음매 좌표계 (n,3,3)) 베이스 기준."""
        return rigid_path(self.cad, self.T, s)

    @property
    def p_local(self) -> np.ndarray:
        """국소 어긋남을 더한 경로 점 (n,3). 못 잰 곳은 강체 경로 그대로."""
        d = np.nan_to_num(self.local)
        return self.p + self.R[:, :, 1] * d[:, :1] + self.R[:, :, 2] * d[:, 1:]

    def to_dict(self) -> dict:
        return {'T': self.T.tolist(), 's': self.s.tolist(), 'p': self.p.tolist(), 'R': self.R.tolist(),
                'gap': self.gap.tolist(), 'local': self.local.tolist(), 'std': self.std.tolist(),
                'icp': self.icp.summary()}


def rigid_path(cad: PartCAD, T, s):
    P, Rn = cad.seam(s)
    T = np.asarray(T, dtype=float)
    return P @ T[:3, :3].T + T[:3, 3], np.einsum('ij,njk->nik', T[:3, :3], Rn)


def _plane(pts, iters: int = 3, k: float = 2.5):
    """평면 맞춤 (SVD, k·σ 넘는 점 버리고 다시). 반환 (법선, d) n·p = d, 또는 None."""
    pts = np.asarray(pts, dtype=float)
    for _ in range(iters):
        if len(pts) < 12:
            return None
        c = pts.mean(axis=0)
        n = np.linalg.svd(pts - c, full_matrices=False)[2][-1]
        r = (pts - c) @ n
        sd = r.std()
        keep = np.abs(r) <= max(k * sd, 1e-5)
        if keep.all():
            break
        pts = pts[keep]
    return n, float(n @ c)


def _offset(pts, n, k: float = 3.0):
    """법선 n을 고정한 평면의 위치 d (n·p = d): 중앙값 중심으로 k·(MAD 표준편차) 안 점의 평균. 점이 적으면 None."""
    r = np.asarray(pts, dtype=float) @ n
    if len(r) < 8:
        return None
    for _ in range(3):
        med = np.median(r)
        sd = 1.4826 * np.median(np.abs(r - med))
        r = r[np.abs(r - med) <= max(k * sd, 1e-5)]
    return float(r.mean())


def _fillet_section(Q, x0, across, inner, tol):
    """필릿 단면 하나 (모재 좌표계 Q, 이 구간 점만): (뿌리 점 (3,), 틈새) 또는 None."""
    y, z = Q[:, 1], Q[:, 2]
    base = Q[(y > -across) & (y < -inner) & (np.abs(z) < tol)]
    web = Q[(z > inner) & (z < across) & (np.abs(y) < tol)]
    pb, pw = _plane(base), _plane(web)
    if pb is None or pw is None:
        return None
    (nb, db), (nw, dw) = pb, pw
    if nb[2] < 0:
        nb, db = -nb, -db
    if nw[1] > 0:
        nw, dw = -nw, -dw
    A = np.stack([nb, nw, [1.0, 0.0, 0.0]])
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    root = np.linalg.solve(A, [db, dw, x0])
    # 틈새는 재지 않는다: 웹 아래 틈(0–2 mm)은 고정 카메라 픽셀(약 1 mm)과 노이즈(0.5 mm 이상)로는 안 보인다
    # (웹 면 맨 아래 점 높이로 재 보니 RMS 0.7–1.1 mm로 쓸 수 없었다). 필릿 틈새는 손목 단면 센서가 잰다
    return root, np.nan


def _butt_section(Q, x0, dims, across, inner, tol):
    """맞대기 단면 하나 (평평한 좌표, 이 구간 점만): (이음매 점 (3,), 틈새) 또는 None."""
    h, a, b = dims['h'], dims['a'], dims['bevel']
    y, z = Q[:, 1], Q[:, 2]
    cb, sb = np.cos(b), np.sin(b)
    zr = (z > 0.2 * h) & (z < 0.8 * h)
    roots = []
    for side in (-1.0, 1.0):
        top = Q[(side * y > a + inner) & (side * y < a + across) & (np.abs(z - h) < tol)]
        # 개선 면 후보: CAD 틈새 자리 면에서 2·tol 안 (형상 오차로 면이 2–3 mm 옮겨 갈 수 있음), 나머지는 _offset이 걸러냄
        d_cad = -dims.get('gap', 0.0) / 2 * cb
        bev = Q[zr & (np.abs(-side * cb * y + sb * z - d_cad) < 2 * tol) & (side * y > 0.0) & (side * y < a + inner)]
        pt = _plane(top)
        # 개선 면: 방향은 CAD 값으로 고정하고 위치만 잰다. 고정 카메라에서 띠 하나(20 mm)에 면 점이 40개 안팎이고
        # 노이즈(0.5–1 mm)가 면 높이(10 mm)에 비해 커서, 기울기까지 맞추면 루트까지 늘여 그을 때 틈새가 0.5 mm 작게 나왔다.
        # 용접 전(s_arc = 0) 판 각변형은 0이고 다음 패스의 잔류 각변형(1° 안팎)은 루트에서 0.2 mm 이하로 본다
        nb = np.array([0.0, -side * cb, sb])
        db = _offset(bev, nb)
        if pt is None or db is None:
            return None
        nt, dt = pt
        if abs(nt[2]) < 1e-6:
            return None
        z_top = (dt - nt[0] * x0 - nt[1] * side * a) / nt[2]      # 홈 위 모서리 자리 판 윗면 높이
        z_root = z_top - h
        y_root = (db - nb[0] * x0 - nb[2] * z_root) / nb[1]
        roots.append(np.array([x0, y_root, z_root]))
    gap = roots[1][1] - roots[0][1]
    return (roots[0] + roots[1]) / 2, gap


def local_sections(cad: PartCAD, T, points, s, seg: float = 20 * MM, across: float = 25 * MM,
                   inner: float = 4 * MM, tol: float = 4 * MM):
    """국소 단면 맞춤. 반환 (틈새 (n,), 어긋남 (n,2) [좌우, 높이]) 강체 경로 좌표계, 못 재면 NaN."""
    Ti = _inv(np.asarray(T, dtype=float))
    Q = np.asarray(points, dtype=float) @ Ti[:3, :3].T + Ti[:3, 3]
    F = cad.to_flat(Q)
    s = np.atleast_1d(np.asarray(s, dtype=float))
    gap = np.full(len(s), np.nan)
    off = np.full((len(s), 2), np.nan)
    dims = cad.section_dims()
    Rn = cad.seam(s)[1]
    for k, sk in enumerate(s):
        x0 = sk * cad.L
        band = F[np.abs(F[:, 0] - x0) < seg / 2]
        if len(band) < 30:
            continue
        if cad.butt:
            res = _butt_section(band, x0, dims, across, 3 * MM, 2.5 * MM)
            if res is None:
                continue
            pt, g = res
            off[k] = pt[1:]                       # 평평한 좌표: y = 좌우(관 축), z = 높이(반지름)
        else:
            res = _fillet_section(band, x0, across, inner, tol)
            if res is None:
                continue
            pt, g = res
            d = Rn[k].T @ (pt - np.array([x0, 0.0, 0.0]))
            off[k] = d[1:]
        gap[k] = g
    return gap, off


def estimate_seam(points, cad: PartCAD, T_init, *, view_point=None, s=None, seg: float = 20 * MM,
                  model_spacing: float = 1.5 * MM, icp_kw: dict | None = None) -> SeamEstimate:
    """점군(베이스 기준) + CAD + 명목 배치 → 이음매 경로·좌표계·틈새 폭."""
    s = np.linspace(0.0, 1.0, 31) if s is None else np.asarray(s, dtype=float)
    M, N, _ = cad.surface_points(model_spacing)
    res = icp_point_to_plane(points, M, N, T_init, view_point=view_point, **(icp_kw or {}))
    p, R = rigid_path(cad, res.T, s)
    gap, off = local_sections(cad, res.T, points, s, seg)
    Pn, Rn = cad.seam(s)
    return SeamEstimate(T=res.T, icp=res, s=s, p=p, R=R, gap=gap, local=off, cad=cad, std=res.point_std(Pn, Rn))
