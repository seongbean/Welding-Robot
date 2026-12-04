"""점-평면 ICP (numpy만 사용): 베이스 기준 점군을 모재 좌표계 CAD 표면 점(법선 포함)에 맞춘다.

- 최근접: 복셀 격자 해시 (scipy 없이). 셀 크기 = 그 단계의 대응 최대 거리 이상
- 거친 → 고운 단계 (대응 최대 거리 15 → 6 → 3 mm), Huber 가중
- 배치 사전분포: 지그 배치 오차(축별 표준편차)를 정규 사전분포로 둔다. 점군이 못 잡는 방향(예: 압출 판의 이음매 방향,
  관의 축 둘레 회전)은 초기값(명목 배치)에 머문다
- 시야: 카메라 위치를 주면 카메라 쪽을 향한 CAD 면 점만 대응 후보로 쓴다 (판 앞뒷면 혼동 방지)
- 관측 가능성: 점군 정보 행렬의 고유값과 사후 표준편차(모재 좌표계 축별)를 돌려준다
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from sim_errors.part_errors import R_to_rotvec, rotvec_to_R

MM, DEG = 1e-3, np.pi / 180
_B = np.int64(1 << 20)
_OFF = np.int64(1 << 19)


class VoxelNN:
    """복셀 격자 최근접 탐색. 질의 점 주변 27칸 안에서만 찾으므로 cell 이내 거리는 반드시 찾는다."""

    def __init__(self, pts, cell: float):
        self.pts = np.asarray(pts, dtype=float)
        self.cell = float(cell)
        keys = self._hash(np.floor(self.pts / self.cell).astype(np.int64))
        order = np.argsort(keys, kind='stable')
        ks = keys[order]
        self.uniq, start, counts = np.unique(ks, return_index=True, return_counts=True)
        K = int(counts.max())
        self.table = np.full((len(self.uniq), K), -1, dtype=np.int64)
        cell_of = np.repeat(np.arange(len(self.uniq)), counts)
        rank = np.arange(len(ks)) - start[cell_of]
        self.table[cell_of, rank] = order
        o = np.array(np.meshgrid([-1, 0, 1], [-1, 0, 1], [-1, 0, 1], indexing='ij')).reshape(3, -1).T
        self.offsets = o.astype(np.int64)

    @staticmethod
    def _hash(k):
        k = k + _OFF
        return (k[..., 0] * _B + k[..., 1]) * _B + k[..., 2]

    def query(self, q, chunk: int = 2048):
        """q (n,3) → (최근접 인덱스 (n,), 거리 (n,)). 27칸 안에 없으면 -1, inf."""
        q = np.asarray(q, dtype=float)
        idx = np.full(len(q), -1, dtype=np.int64)
        dist = np.full(len(q), np.inf)
        for a in range(0, len(q), chunk):
            qq = q[a:a + chunk]
            kq = np.floor(qq / self.cell).astype(np.int64)
            h = self._hash(kq[:, None, :] + self.offsets[None])               # (n,27)
            pos = np.clip(np.searchsorted(self.uniq, h), 0, len(self.uniq) - 1)
            ok = self.uniq[pos] == h
            cand = np.where(ok[..., None], self.table[pos], -1).reshape(len(qq), -1)   # (n, 27K)
            c = np.where(cand >= 0, cand, 0)
            d2 = np.sum((self.pts[c] - qq[:, None, :]) ** 2, axis=-1)
            d2 = np.where(cand >= 0, d2, np.inf)
            j = np.argmin(d2, axis=1)
            best = d2[np.arange(len(qq)), j]
            found = np.isfinite(best)
            idx[a:a + chunk] = np.where(found, cand[np.arange(len(qq)), j], -1)
            dist[a:a + chunk] = np.sqrt(best)
        return idx, dist


def voxel_downsample(P, voxel: float) -> np.ndarray:
    """복셀마다 점 하나(평균)."""
    if voxel <= 0 or len(P) == 0:
        return P
    k = np.floor(P / voxel).astype(np.int64)
    h = VoxelNN._hash(k)
    _, inv, cnt = np.unique(h, return_inverse=True, return_counts=True)
    out = np.zeros((len(cnt), 3))
    np.add.at(out, inv, P)
    return out / cnt[:, None]


@dataclass
class IcpResult:
    T: np.ndarray                    # 베이스 ← 모재 (4,4)
    rmse: float                      # 마지막 단계 인라이어 점-평면 거리 RMS [m]
    inlier_frac: float               # 마지막 단계 대응 최대 거리 안 점 비율
    n_points: int                    # ICP에 쓴 점 수 (내려 뽑은 뒤)
    iterations: int
    converged: bool
    info_eig: np.ndarray             # 점군 정보 행렬 고유값 (6,) 작은 것부터, 단위 1/m² (회전은 중심 기준)
    post_std: np.ndarray             # 사후 표준편차 (6,): 모재 좌표계 축별 회전 [rad] 3개, 이동 [m] 3개
    weak_dir: np.ndarray             # 가장 약한 방향 (6,) [ω, t] (점군이 거의 못 잡는 방향)
    cov: np.ndarray = None           # 사후 공분산 (6,6) [ω, t], 회전은 center 기준, 모재 좌표계
    center: np.ndarray = None        # 회전 중심 = 점군 중심 (모재 좌표계)
    n_frozen: int = 0                # 고정한(점군이 못 잡는) 방향 수
    history: list = field(default_factory=list)

    def point_std(self, m, R=None) -> np.ndarray:
        """모재 좌표계 점 m (n,3)의 위치 사후 표준편차 (n,3). R (n,3,3)을 주면 그 좌표계 축별 (이음매: 진행·좌우·높이).
        점군 노이즈만 넣은 하한이다 (모델 오차·상관 노이즈는 빠짐)."""
        m = np.atleast_2d(np.asarray(m, dtype=float))
        d = m - self.center
        S = np.zeros((len(m), 3, 3))                         # skew(d)
        S[:, 0, 1], S[:, 0, 2], S[:, 1, 2] = -d[:, 2], d[:, 1], -d[:, 0]
        S[:, 1, 0], S[:, 2, 0], S[:, 2, 1] = d[:, 2], -d[:, 1], d[:, 0]
        J = np.concatenate([S, -np.broadcast_to(np.eye(3), S.shape)], axis=2)   # (n,3,6)
        C = J @ self.cov @ J.transpose(0, 2, 1)
        if R is not None:
            C = np.asarray(R).transpose(0, 2, 1) @ C @ np.asarray(R)
        return np.sqrt(np.maximum(np.diagonal(C, axis1=1, axis2=2), 0.0))

    def summary(self) -> dict:
        return {'rmse_mm': self.rmse / MM, 'inlier_frac': self.inlier_frac, 'n_points': self.n_points,
                'iterations': self.iterations, 'converged': self.converged, 'n_frozen': self.n_frozen,
                'post_std_rot_deg': (self.post_std[:3] / DEG).tolist(), 'post_std_xyz_mm': (self.post_std[3:] / MM).tolist(),
                'weak_dir': self.weak_dir.tolist()}


def _inv(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti


def icp_point_to_plane(points, model_pts, model_nrm, T_init, *, view_point=None,
                       stages=((15 * MM, 5 * MM, 10, 3000), (6 * MM, 2 * MM, 10, 8000), (3 * MM, 1.5 * MM, 20, 30000)),
                       voxel: float = 2 * MM, noise_sigma: float = 1.0 * MM, huber: float = 1.0 * MM,
                       prior_sigma=(3.0 * MM, 1.0 * DEG), crop_margin: float = 0.02, tol: float = 1e-6, tol_rot: float = 1e-5, weak_ratio: float = 1e-4,
                       min_points: int = 100) -> IcpResult:
    """점군(베이스 기준) → 모재 자세 T (베이스 ← 모재).

    model_pts, model_nrm: CAD 표면 점과 바깥 법선 (모재 좌표계, PartCAD.surface_points).
    T_init: 초기값 = 명목 배치 (지그 위 모재 자리). prior_sigma = (이동, 회전) 배치 오차 표준편차, None이면 사전분포 없음.
    stages: (대응 최대 거리, CAD 점 간격, 반복 수, 쓸 점군 점 수 상한). CAD 점은 단계 간격으로 다시 고르고,
    점군은 상한보다 많으면 고르게 솎는다 (거친 단계를 빠르게).
    crop_margin: 초기 자세에서 CAD 상자 밖으로 이만큼 넘는 점은 버린다 (바닥·지그·배경).
    weak_ratio: 정보 행렬 고유값이 최대의 이 비율보다 작은 방향은 고정한다 (n_frozen). 회전 열은 m 단위 팔 길이라
    고유값이 이동보다 1e-2배쯤 작다 (판 시편 최소 비율 5e-4 안팎, 관 축 둘레 회전 2e-6 안팎).
    """
    T_init = np.asarray(T_init, dtype=float)
    P = np.asarray(points, dtype=float)
    P = P[np.all(np.isfinite(P), axis=1)]
    Ti0 = _inv(T_init)
    Q0 = P @ Ti0[:3, :3].T + Ti0[:3, 3]
    lo, hi = model_pts.min(axis=0) - crop_margin, model_pts.max(axis=0) + crop_margin
    Q0 = Q0[np.all((Q0 >= lo) & (Q0 <= hi), axis=1)]
    Q0 = voxel_downsample(Q0, voxel)
    if len(Q0) < min_points:
        raise ValueError(f'ICP에 쓸 점이 너무 적습니다 ({len(Q0)}개)')
    c = Q0.mean(axis=0)
    M, N = np.asarray(model_pts, dtype=float), np.asarray(model_nrm, dtype=float)
    if view_point is not None:   # 카메라 쪽을 향한 면만 (초기 자세로 카메라 위치를 모재 좌표계로)
        vp = Ti0[:3, :3] @ np.asarray(view_point, dtype=float) + Ti0[:3, 3]
        front = np.sum(N * (vp - M), axis=1) > 0
        M, N = M[front], N[front]
    if prior_sigma is not None:
        st, sr = prior_sigma
        Pinv = np.diag([1 / sr ** 2] * 3 + [1 / st ** 2] * 3)
    else:
        Pinv = np.zeros((6, 6))
    G = np.eye(4)     # 모재 좌표계 안의 보정: q' = G q (q = 초기 자세로 옮긴 점)
    hist, it_total, converged, n_frozen = [], 0, False, 0
    rmse, inl = np.nan, 0.0
    H = np.eye(6)
    rng = np.random.default_rng(0)
    for max_d, spacing, iters, max_pts in stages:
        Qs = Q0 if len(Q0) <= max_pts else Q0[np.sort(rng.choice(len(Q0), max_pts, replace=False))]
        sel = _thin(M, spacing)
        nn = VoxelNN(M[sel], max(max_d, spacing))
        Ms, Ns = M[sel], N[sel]
        converged = False
        for _ in range(iters):
            it_total += 1
            Q = Qs @ G[:3, :3].T + G[:3, 3]
            idx, dist = nn.query(Q)
            ok = (idx >= 0) & (dist < max_d)
            if ok.sum() < min_points:
                raise ValueError(f'대응점이 너무 적습니다 ({int(ok.sum())}개, 대응 거리 {max_d / MM:.0f} mm)')
            q, m, n = Q[ok], Ms[idx[ok]], Ns[idx[ok]]
            r = np.sum(n * (q - m), axis=1)
            w = np.where(np.abs(r) <= huber, 1.0, huber / np.maximum(np.abs(r), 1e-12))
            J = np.concatenate([np.cross(q - c, n), n], axis=1)
            H = (J * w[:, None]).T @ J / noise_sigma ** 2
            g = (J * w[:, None]).T @ r / noise_sigma ** 2
            # 사전분포: 지금까지의 보정량(초기 자세 기준)이 0에서 멀어지는 것을 막음
            xi_acc = np.concatenate([R_to_rotvec(G[:3, :3]), G[:3, 3] + G[:3, :3] @ c - c])
            # 점군이 거의 못 잡는 방향(정보 고유값 < weak_ratio · 최대)은 움직이지 않는다 (초기값 = 명목 배치에 둠).
            # 관 원주의 축 둘레 회전이 그렇다: 진원도·단차 같은 형상 오차의 작은 비대칭에 끌려 배치 오차보다 멀리 갈 수 있다
            lam, V = np.linalg.eigh(H)
            Vs = V[:, lam >= weak_ratio * lam[-1]]
            n_frozen = 6 - Vs.shape[1]
            dx = -Vs @ np.linalg.solve(Vs.T @ (H + Pinv) @ Vs, Vs.T @ (g + Pinv @ xi_acc))
            R = rotvec_to_R(dx[:3])
            D = np.eye(4)
            D[:3, :3] = R
            D[:3, 3] = c - R @ c + dx[3:]
            G = D @ G
            rmse = float(np.sqrt(np.sum(w * r ** 2) / np.sum(w)))
            inl = float(ok.mean())
            hist.append({'max_d_mm': max_d / MM, 'rmse_mm': rmse / MM, 'inlier': inl,
                         'step_mm': float(np.linalg.norm(dx[3:]) / MM), 'step_deg': float(np.linalg.norm(dx[:3]) / DEG)})
            if np.linalg.norm(dx[3:]) < tol and np.linalg.norm(dx[:3]) < tol_rot:
                converged = True
                break
    T = T_init @ _inv(G)
    # 관측 가능성: 마지막 정보 행렬 (회전은 점군 중심 c 기준, 모재 좌표계 축)
    ev, evec = np.linalg.eigh(H)
    cov = np.linalg.inv(H + Pinv)
    return IcpResult(T=T, rmse=rmse, inlier_frac=inl, n_points=len(Q0), iterations=it_total,
                     converged=converged, info_eig=ev, post_std=np.sqrt(np.diag(cov)),
                     weak_dir=evec[:, 0], cov=cov, center=c, n_frozen=n_frozen, history=hist)


def _thin(M, spacing: float) -> np.ndarray:
    """CAD 점을 간격 spacing 정도로 솎는다 (복셀마다 첫 점)."""
    k = VoxelNN._hash(np.floor(M / spacing).astype(np.int64))
    _, first = np.unique(k, return_index=True)
    return np.sort(first)
