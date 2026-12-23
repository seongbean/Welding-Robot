"""모재 CAD: 시편군 네 개의 명목 형상(삼각형 메시, 표면 점·법선)과 명목 이음매.

형상은 sim_errors.part_errors와 같은 단면 정의(PartErrorModel.sections)에서 만든다. 그래서 시뮬레이션 모재와 CAD가
같은 좌표계·치수를 쓰고, 다른 것은 CAD에 오차가 없다는 것뿐이다. 실기에서는 같은 geometry 사전(치수)을
도면에서 채우면 된다.

좌표계는 part_errors 모재 좌표계 그대로다 (필릿: 원점 = 이음매 시작, x = 이음매, 바닥 판 윗면 z = 0, 웹 용접 쪽 면 y = 0.
맞대기: 원점 = 루트 가운데, z = 위. 파이프: 원점 = 이음매 평면의 관 축, y = 관 축, z = 위).
"평평한 좌표"(flat)는 파이프를 펼친 좌표(x = 루트 반지름 호 길이, y = 관 축, z = 반지름 방향 편차)이고,
필릿·맞대기에서는 모재 좌표계와 같다. 국소 단면 맞춤(extract.py)은 평평한 좌표에서 한다.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from sim_errors.part_errors import BASE, WEB, PartErrorModel, SCHEMA_VERSION, _geometry, family_cfg

MM = 1e-3


def nominal_scenario(geometry: dict, gap: float = 0.0) -> dict:
    """오차가 하나도 없는 시나리오 (모재 명목 배치 = 단위 행렬). gap = CAD의 루트 틈새 [m]."""
    return {
        'version': SCHEMA_VERSION, 'seed': None, 'pass_index': 0,
        'geometry': copy.deepcopy(geometry),
        'T_nominal': np.eye(4).tolist(),
        'place': {'xyz': [0.0, 0.0, 0.0], 'rpy': [0.0, 0.0, 0.0]},
        'icp': {'xyz': [0.0, 0.0, 0.0], 'rotvec': [0.0, 0.0, 0.0]},
        'shape': {'web_bow': 0.0, 'web_wave': 0.0, 'web_wave_cycles': 1.0, 'web_wave_phase': 0.0,
                  'base_bow': 0.0, 'base_wave': 0.0, 'base_wave_cycles': 1.0, 'base_wave_phase': 0.0,
                  'gap0': float(gap), 'gap1': float(gap), 'tacks': []},
        'slip': {'drift': [0.0, 0.0, 0.0], 'drift_s0': 0.0, 'drift_span': 1.0, 'jump': [0.0, 0.0, 0.0], 'jump_s': 2.0},
        'heat': {'base_angle': 0.0, 'web_tilt': 0.0, 'length': 0.05, 'bow': 0.0, 'gap_close': 0.0},
        'prior': {'base_angle': 0.0, 'web_tilt': 0.0, 'bow': 0.0},
        'sensors': {},
    }


def geometry_from_cfg(cfg: dict, family: str | None = None) -> dict:
    """config(part_errors.yaml 그대로) → 시나리오 geometry 사전 (m, rad)."""
    c = family_cfg(cfg, family)
    g = c['geometry']
    joint = g.get('joint', family or 'fillet_t')
    L = g['length_mm'] * MM if 'length_mm' in g else 0.0
    return _geometry(g, joint, L)


def default_cad_gap(cfg: dict, family: str | None = None) -> float:
    """CAD에 넣을 명목 루트 틈새 [m]: 맞대기·파이프는 사양 범위 가운데(틈새를 두고 조립), 필릿은 0."""
    c = family_cfg(cfg, family)
    if c['geometry'].get('joint', family) not in ('butt_v', 'pipe_girth'):
        return 0.0
    lo, hi = c['pre_weld']['gap_mm']
    return (lo + hi) / 2 * MM


def _triangulate(counts, idx):
    """면(꼭짓점 수, 인덱스) → 삼각형 (부채꼴, 볼록 다각형 가정)."""
    tris, face_of = [], []
    o = 0
    for f, c in enumerate(counts):
        v = idx[o:o + c]
        for k in range(1, c - 1):
            tris.append((v[0], v[k], v[k + 1]))
            face_of.append(f)
        o += c
    return np.array(tris, dtype=np.int64), np.array(face_of, dtype=np.int64)


class PartCAD:
    """모재 명목 CAD. geometry = 시나리오 geometry 사전 (sample_scenario가 만드는 것과 같음)."""

    def __init__(self, geometry: dict, gap: float = 0.0, nx: int = 60):
        self.geometry = copy.deepcopy(geometry)
        self.joint = geometry.get('joint', 'fillet_t')
        self.gap = float(gap)
        self.model = PartErrorModel(nominal_scenario(geometry, gap))
        self.L = self.model.L
        self.pipe = self.model.pipe
        self.butt = self.model.butt
        self.nx = nx
        self._mesh = None

    @classmethod
    def from_scenario(cls, scn: dict, gap: float | None = None, nx: int = 60) -> 'PartCAD':
        return cls(scn['geometry'], 0.0 if gap is None else gap, nx)

    # --- 메시
    def flat_mesh(self):
        """명목 메시 (평평한 좌표, 틈새 전): 꼭짓점 (n,3), 꼭짓점별 판 번호, 삼각형 (m,3)."""
        V, plate, counts, idx = self.model.nominal_meshes(self.nx)
        F, _ = _triangulate(counts, idx)
        return V, plate, F

    def _flat_gap_mesh(self):
        """평평한 좌표 메시에 CAD 틈새를 넣은 것과 바깥쪽으로 맞춘 삼각형: (꼭짓점, 꼭짓점별 판, 삼각형)."""
        Vf, plate, F = self.flat_mesh()
        V = Vf.copy()
        if self.butt:     # 맞대기·파이프: 판마다 틈새 절반씩 벌림
            V[plate == BASE, 1] -= self.gap / 2
            V[plate == WEB, 1] += self.gap / 2
        else:             # 필릿: 웹을 틈새만큼 띄움
            V[plate == WEB, 2] += self.gap
        return V, plate, orient_outward(V, F, plate)

    def mesh(self):
        """명목 CAD 메시 (모재 좌표계, CAD 틈새 포함): (꼭짓점 (n,3), 삼각형 (m,3), 삼각형별 판 번호 (m,)).
        삼각형 감는 방향은 바깥 법선 쪽이다. 파이프는 평평한 메시를 관 둘레로 감은 다각형 근사다."""
        if self._mesh is None:
            V, plate, F = self._flat_gap_mesh()
            if self.pipe:
                V = self.model._wrap_pts(V)
            self._mesh = (V, F, plate[F[:, 0]])
        return self._mesh

    def surface_points(self, spacing: float = 1.5 * MM, seed: int = 0):
        """표면 점과 바깥 법선 (모재 좌표계). 평평한 좌표 삼각형에서 면적 비례로 고르게 뽑고(난수 고정),
        파이프는 점과 법선을 관 둘레로 감는다 (다각형 근사가 아닌 정확한 원통·원뿔 면)."""
        V, plate, F = self._flat_gap_mesh()
        tplate = plate[F[:, 0]]
        A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        cr = np.cross(B - A, C - A)
        area = np.linalg.norm(cr, axis=1) / 2
        keep = area > 1e-12
        A, B, C, cr, area, tplate = A[keep], B[keep], C[keep], cr[keep], area[keep], tplate[keep]
        nrm = cr / (2 * area[:, None])
        n = np.maximum(1, np.round(area / spacing ** 2).astype(int))
        rng = np.random.default_rng(seed)
        ti = np.repeat(np.arange(len(A)), n)
        u, v = rng.uniform(size=len(ti)), rng.uniform(size=len(ti))
        flip = u + v > 1
        u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
        P = A[ti] + u[:, None] * (B[ti] - A[ti]) + v[:, None] * (C[ti] - A[ti])
        Nn = nrm[ti]
        if self.pipe:
            Nn = self.model._wrap_vec(Nn, P[:, 0] / self.L)
            P = self.model._wrap_pts(P)
        return P, Nn, tplate[ti]

    # --- 이음매
    def seam(self, s):
        """명목 이음매 (모재 좌표계): 점 (n,3), 이음매 좌표계 (n,3,3) (x = 진행, z = 토치 반대 방향)."""
        return self.model.nominal(s)

    def to_flat(self, P) -> np.ndarray:
        """모재 좌표계 점 (n,3) → 평평한 좌표. 필릿·맞대기는 그대로, 파이프는 관 둘레를 편다."""
        P = np.asarray(P, dtype=float)
        if not self.pipe:
            return P.copy()
        g = self.geometry
        psi = np.arctan2(P[:, 0], P[:, 2])
        rho = np.hypot(P[:, 0], P[:, 2])
        s = psi / g['arc'] + 0.5
        return np.stack([s * self.L, P[:, 1], rho - g['radius']], axis=-1)

    def bbox(self, margin: float = 0.0):
        V = self.mesh()[0]
        return V.min(axis=0) - margin, V.max(axis=0) + margin

    def section_dims(self) -> dict:
        """국소 단면 맞춤에 쓰는 치수 [m]: 맞대기 h = 판 윗면 높이(루트 면 위), a = 홈 위 모서리 반폭, gap = CAD 틈새."""
        g = self.geometry
        if self.butt:
            h = g['thickness'] - g['root_face']
            return {'h': h, 'a': h * math.tan(g['bevel']), 'bevel': g['bevel'], 'gap': self.gap}
        return {'web_height': g['web_height'], 'base_width': g['base_width']}


def orient_outward(V, F, plate) -> np.ndarray:
    """평평한 좌표 메시의 삼각형 감는 방향을 바깥 법선 쪽으로 맞춘다. 단면이 볼록 다각형이라 판마다
    단면 가운데에서 바깥을, 양 끝 마개(모든 꼭짓점의 x가 같은 삼각형)는 x 방향을 바깥으로 본다."""
    F = F.copy()
    tri_plate = plate[F[:, 0]]
    cen = V[F].mean(axis=1)
    out_dir = np.zeros_like(cen)
    for pid in (BASE, WEB):
        m = tri_plate == pid
        if m.any():
            out_dir[m, 1:] = cen[m, 1:] - V[plate == pid][:, 1:].mean(axis=0)
    xs = V[F][:, :, 0]
    cap = np.ptp(xs, axis=1) < 1e-9
    out_dir[cap] = 0.0
    out_dir[cap, 0] = np.sign(xs[cap, 0] - (V[:, 0].min() + V[:, 0].max()) / 2)
    A, B, C = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    bad = np.sum(np.cross(B - A, C - A) * out_dir, axis=1) < 0
    F[bad] = F[bad][:, [0, 2, 1]]
    return F
