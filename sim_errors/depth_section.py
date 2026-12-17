"""렌더 depth 점군 → 이음매 단면 [좌우, 높이, 틈새, 작업각, 진행각] (numpy만 사용).

계산 단면(part_errors.section_fit)은 실제 모재 면 위의 점을 직접 뽑아 평면을 맞춘다. 여기서는 손목 depth 카메라가
찍은 점군에서 같은 패치의 두 판 면 점을 골라 같은 평면 맞춤·뿌리선 계산(PartErrorModel.section_from_planes)을 돌린다.
로봇이 아는 값(추정 경로, CAD 치수, 센서 설정)만 쓰고 실제 경로·오차는 쓰지 않는다.

순서 (CloudSection.measure)
1. 측정 위치 s_look: 툴 팁을 추정 경로에 투영한 진행도 + lookahead (계산 단면의 s_torch + lookahead와 같은 정의)
2. 추정 이음매 좌표계(x 진행, z 이등분)로 점을 옮겨 패치(이음매 방향 ±along/2) 안만 남김
3. 명목 형상(오차 0 모재를 추정 배치에 둔 것)의 판 면을 초기 평면으로 놓고, 점마다 가까운 평면에 배정 → 다시 맞춤을
   반복하며 허용 거리를 3 → 1.5 → 0.8 mm → max(0.3 mm, 3·MAD)로 줄임. 바닥/왼쪽 면은 뿌리선 왼쪽 점만, 웹/오른쪽은 오른쪽만
4. 뿌리선에서 면을 따라 계산 단면과 같은 폭(across)까지만 남겨 마지막으로 맞춤
5. 틈새: 필릿 = 웹 면 점의 바닥 평면 위 높이 하위 1%, 맞대기 = 두 개선 면 맨 아래 점(루트 끝) 사이 좌우 거리
   단차(맞대기): 홈 양옆 판 윗면 점 평균. 가접: 어느 면에도 안 붙고 뿌리선 좌우 ±3 mm, 측정 위치 앞뒤 ±TACK_SLICE 안에서
   0.3 mm 넘게 솟은 점 높이 95%
6. section_from_planes로 [좌우, 높이, 틈새, 작업각, 진행각] (+ 가접 높이를 높이에 더함, 계산 단면과 같게)

raycast_depth: 모재 메시(Isaac에 그리는 것과 같은 nominal_meshes + deform_points)를 numpy로 광선 추적한 이상적 depth.
가접(캡슐)과 토치·로봇은 그리지 않는다(가접은 tack_triangles로 따로 더할 수 있음). Isaac 없이 위 계산을 시험하고,
Isaac 렌더와 같은 장면의 기준으로도 쓴다.
"""
from __future__ import annotations

import copy
import math

import numpy as np

from .part_errors import PartErrorModel, fit_plane, zero_errors

MM = 1e-3


MAX_TILT_DEG = 20.0     # 맞춘 면이 명목 면에서 이보다 더 돌아가면 실패
MIN_FACE_POINTS = 20    # 두 주 면(모재·웹 또는 두 개선 면)에 이보다 적은 점이 붙으면 실패 (몇 점으로 맞춘 면은 크게 기울 수 있음)
MAX_SECTION = 15e-3     # 좌우·높이·틈새가 이보다 크면 실패 [m] (토치·모재 오차 범위는 몇 mm)
MAX_ROOT_OFF = 15e-3    # 두 면이 만나는 뿌리선이 추정 이음매에서 이보다 멀면 실패 [m] (거의 나란한 두 면의 교선)
TACK_SLICE = 1e-3       # 가접 높이는 측정 위치(s_look)에서 이음매 방향 ±이만큼 안의 점만 본다 [m]. 계산 단면(tack_height(s_look))과
                        # 같은 정의. 패치 전체(±along/2)로 재면 가접 앞뒤 5 mm부터 가접 높이가 잡혀, 계산 단면으로 학습한
                        # 정책이 렌더 센서에서 높이를 일찍 올렸다 (docs/final-validation.md)


def _plane_dist(P, plane) -> np.ndarray:
    c, n = plane
    return (P - c) @ n


class CloudSection:
    """시나리오 하나(모재 배치 반영)의 렌더 점군 단면 측정."""

    def __init__(self, scn: dict):
        self.model = PartErrorModel(copy.deepcopy(scn))
        nom = PartErrorModel(zero_errors(scn))     # 로봇이 아는 명목 형상을 추정 배치에 둔 것
        nom.T_place = self.model.T_est.copy()
        nom.T_est = self.model.T_est.copy()
        self.nom = nom
        se = scn['sensors']
        self.along = se.get('laser_patch_along', 0.01)
        self.across = se.get('laser_patch_across', 0.015)
        self.lookahead = se['laser_lookahead']
        self.L = self.model.L
        self._s_grid = np.linspace(-0.05, 1.05, 2201)
        self._p_grid = self.model.seam_est(self._s_grid)[0]

    # --- 진행도
    def s_of_point(self, p) -> float:
        """점을 추정 경로에 투영한 진행도 (격자에서 가장 가까운 점 → 접선 방향으로 한 번 보정)."""
        p = np.asarray(p, dtype=float)
        k = int(np.argmin(np.sum((self._p_grid - p) ** 2, axis=1)))
        s = float(self._s_grid[k])
        pe, Re = self.model.seam_est(np.array([s]))
        return s + float((p - pe[0]) @ Re[0][:, 0]) / self.L

    def s_look_from_tool(self, T_base_tool) -> float:
        return self.s_of_point(np.asarray(T_base_tool)[:3, 3]) + self.lookahead / self.L

    def tool_offset(self, T_base_tool) -> np.ndarray:
        """툴 팁의 추정 경로 기준 [좌우, 높이] (위빙·어긋남이 단면에 끼치는 영향을 볼 때)."""
        p = np.asarray(T_base_tool)[:3, 3]
        s = self.s_of_point(p)
        pe, Re = self.model.seam_est(np.array([s]))
        e = Re[0].T @ (p - pe[0])
        return e[1:]

    # --- 명목 면 (추정 이음매 좌표계)
    def _initial_planes(self, s_look: float):
        """[(이름, 평면, 쪽)] 쪽 = -1 뿌리선 왼쪽(바닥/왼쪽), +1 오른쪽."""
        P, R, nb, nw = self.nom._seam_geom(np.array([s_look]), 0.0)
        P, R, nb, nw = P[0], R[0], nb[0], nw[0]
        out = [('base', (P, nb), -1), ('web', (P, nw), 1)]
        if self.model.butt:
            g = self.model.scn['geometry']
            h = g['thickness'] - g['root_face']
            a = h * math.tan(g['bevel'])
            for name, side in (('top_l', -1), ('top_r', 1)):
                out.append((name, (P + R[:, 2] * h + R[:, 1] * side * (a + self.across / 2), R[:, 2]), side))
        return out, P, R

    def measure(self, pts, s_look: float, pix=None, min_points: int = 30) -> dict:
        """점군 (n,3, 베이스 기준) → 단면. pix (n,2): 점마다 픽셀 [u, v] (주면 틈새 가장자리를 픽셀 반 칸까지 보정).
        반환 dict: section (5,) [m, rad] (실패면 NaN), 면별 점 수·잔차 등."""
        m = self.model
        fail = {'section': np.full(5, np.nan), 'ok': False, 's_look': s_look}
        if not m.pipe and not (0.0 <= s_look <= 1.0):
            return {**fail, 'reason': 'out_of_seam'}
        planes0, p_e, R_e = self._initial_planes(s_look)
        Q = (np.asarray(pts, dtype=float) - p_e) @ R_e          # 추정 이음매 좌표 (x 진행, y 좌우, z 위)
        g = m.scn['geometry']
        if m.butt:
            half_w = (g['thickness'] - g['root_face']) * math.tan(g['bevel']) + self.across + 8 * MM
            z_lo, z_hi = -g['root_face'] - 6 * MM, g['thickness'] + 8 * MM
        else:
            half_w = self.across + 8 * MM
            z_lo, z_hi = -6 * MM, self.across + 10 * MM
        keep = (np.abs(Q[:, 0]) <= self.along / 2) & (np.abs(Q[:, 1]) <= half_w) & (Q[:, 2] >= z_lo) & (Q[:, 2] <= z_hi)
        P, Q = np.asarray(pts, dtype=float)[keep], Q[keep]
        pix = None if pix is None else np.asarray(pix)[keep]
        if len(P) < min_points:
            return {**fail, 'reason': 'few_points', 'n_patch': int(len(P))}
        names = [n for n, _, _ in planes0]
        sides = np.array([sd for _, _, sd in planes0])
        # 이음매가 추정 위치에서 몇 mm 비켜 있으면 명목 면이 반대쪽 면을 끌어가므로, 먼저 명목 단면을 통째로 옮겨 맞춘다
        # 맞대기는 틈새가 명목과 달라 두 면이 따로 비켜 있으므로 오른쪽 판(web, top_r)을 좌우로 벌리는 값도 같이 찾는다
        open_dir = [(0.0, 0.0), (1.0, 0.0), (0.0, 0.0), (1.0, 0.0)] if m.butt else None
        t_yz = self._align(Q, [((pl[0] - p_e) @ R_e, pl[1] @ R_e) for _, pl, _ in planes0], sides, open_dir)
        shift = R_e[:, 1] * t_yz[0] + R_e[:, 2] * t_yz[1]
        opened = [0.0 if open_dir is None else open_dir[i][0] * t_yz[2] for i in range(len(planes0))]
        planes = [(pl[0] + shift + R_e[:, 1] * o, pl[1]) for (_, pl, _), o in zip(planes0, opened)]
        planes_nom = [pl for _, pl, _ in planes0]
        y_root = float(t_yz[0] + t_yz[2] / 2)
        label = np.full(len(P), -1)
        for it, thr in enumerate((3 * MM, 1.5 * MM, 0.8 * MM, None, None)):
            D = np.abs(np.stack([_plane_dist(P, pl) for pl in planes], axis=1))
            if thr is None:   # 잔차 크기에 맞춘 허용 거리
                r = D[np.arange(len(P)), np.maximum(label, 0)][label >= 0]
                thr = max(0.3 * MM, 3 * 1.4826 * float(np.median(np.abs(r - np.median(r))))) if len(r) else 0.8 * MM
            side_ok = np.where(sides[None, :] < 0, Q[:, 1:2] <= y_root + 1 * MM, Q[:, 1:2] >= y_root - 1 * MM)
            D = np.where(side_ok, D, np.inf)
            k = np.argmin(D, axis=1)
            label = np.where(D[np.arange(len(P)), k] <= thr, k, -1)
            new = []
            for i, pl in enumerate(planes):
                sel = P[label == i]
                new.append(fit_plane(sel) if len(sel) >= 6 else pl)
                if np.dot(new[-1][1], pl[1]) < 0:
                    new[-1] = (new[-1][0], -new[-1][1])
            planes = new
            root, d, z = self._root(planes[0], planes[1], p_e, R_e)
            y_root = float((root - p_e) @ R_e[:, 1])
        thr_final = thr
        # 면을 따라 계산 단면과 같은 폭만 남김
        root, d, z = self._root(planes[0], planes[1], p_e, R_e)
        y_ax = np.cross(z, d)
        rel = P - root
        across_y = rel @ y_ax
        if m.butt:
            a_top = (g['thickness'] - g['root_face']) * math.tan(g['bevel'])
            face_len = (g['thickness'] - g['root_face']) / math.cos(g['bevel'])
        for i in range(len(planes)):
            sel = label == i
            if names[i] in ('base', 'web'):
                along_face = np.linalg.norm(rel - np.outer(rel @ d, d), axis=1)
                lim = min(self.across, face_len) + 2 * MM if m.butt else self.across + (3 * MM if names[i] == 'web' else 0.0)
                label[sel & (along_face > lim)] = -1
            else:
                off = np.abs(across_y) - a_top
                label[sel & ((off < 0.5 * MM) | (off > self.across + 1 * MM))] = -1
        counts = {n: int((label == i).sum()) for i, n in enumerate(names)}
        if counts['base'] < MIN_FACE_POINTS or counts['web'] < MIN_FACE_POINTS:
            return {**fail, 'reason': 'face_missing', 'counts': counts, 'n_patch': int(len(P))}
        planes = [fit_plane(P[label == i]) if (label == i).sum() >= 6 else planes[i] for i in range(len(planes))]
        planes = [(c, n if n @ pn[1] > 0 else -n) for (c, n), pn in zip(planes, planes_nom)]
        # 면이 명목에서 크게 돌아갔으면 엉뚱한 면을 잡은 것 → 값을 내지 않고 실패로 남긴다
        tilt = [math.degrees(math.acos(float(np.clip(n @ pn[1], -1.0, 1.0)))) for (_, n), pn in zip(planes, planes_nom)]
        if max(tilt[:2]) > MAX_TILT_DEG:
            return {**fail, 'reason': 'bad_fit', 'counts': counts, 'tilt_deg': tilt, 'n_patch': int(len(P))}
        root, d, z = self._root(planes[0], planes[1], p_e, R_e)
        off = float(np.linalg.norm((root - p_e) @ R_e[:, 1:]))
        if not np.isfinite(off) or off > MAX_ROOT_OFF:
            return {**fail, 'reason': 'bad_fit', 'counts': counts, 'tilt_deg': tilt, 'root_off_mm': off / MM,
                    'n_patch': int(len(P))}
        y_ax = np.cross(z, d)
        rms = {n: float(np.sqrt(np.mean(_plane_dist(P[label == i], planes[i]) ** 2))) if counts[n] else float('nan')
               for i, n in enumerate(names)}
        # 틈새
        gap_hidden = False
        web_pts, base_pts = P[label == 1], P[label == 0]
        pw = None if pix is None else pix[label == 1]
        if m.butt:
            # 루트 끝 = 개선 면 ∩ (그 판 윗면을 CAD 홈 깊이만큼 내린 면). 판마다 강체라 맞고, 루트 쪽이 가려져도 된다.
            # 윗면이 없으면 개선 면 맨 아래 점(픽셀 반 칸 보정)
            depth_g = g['thickness'] - g['root_face']
            ys = []
            for i, top_i in ((0, 2), (1, 3)):
                if counts[names[top_i]] >= 6:
                    ct, nt = fit_plane(P[label == top_i])
                    nt = nt if nt @ z > 0 else -nt
                    e = self._plane_line_point(planes[i], (ct - nt * depth_g, nt), root)
                    ys.append(float((e - root) @ y_ax))
                else:
                    pts_i = P[label == i]
                    pp = None if pix is None else pix[label == i]
                    ys.append(self._edge(((pts_i - root) @ z), ((pts_i - root) @ y_ax), pp))
            gap_meas = max(0.0, ys[1] - ys[0])
        else:
            nb = planes[0][1] if planes[0][1] @ z > 0 else -planes[0][1]
            hgt = (web_pts - planes[0][0]) @ nb
            # 가접이 뿌리를 덮은 구간에서는 가장 낮은 웹 점이 가접 높이까지 올라가 틈새가 가접 높이만큼 부풀어 보인다.
            # 계산 단면은 가접 아래 실제 틈새를 내므로, 가접이 덮은 이음매 방향 구간(+0.5 mm)의 웹 점은 빼고 잰다.
            # 가접이 패치를 다 덮으면 틈새를 볼 수 없으므로 gap_hidden으로 알린다 (WristSensor가 직전 틈새를 이어 씀).
            foot = self._tack_footprint(P[label < 0], planes, root, d, z, y_ax)
            if foot is not None:
                u = (web_pts - root) @ d
                keep = (u < foot[0]) | (u > foot[1])
                if keep.sum() >= 6:
                    hgt, pw = hgt[keep], None if pw is None else pw[keep]
                else:
                    gap_hidden = True
            gap_meas = max(0.0, self._edge(hgt, hgt, pw))
        tops = None
        if m.butt:
            if counts['top_l'] < 3 or counts['top_r'] < 3:
                return {**fail, 'reason': 'top_missing', 'counts': counts}
            tops = [P[label == 2].mean(axis=0), P[label == 3].mean(axis=0)]
        a2 = float(np.mean(((np.concatenate([base_pts, web_pts]) - p_e) @ R_e[:, 0]) ** 2))
        sec = m.section_from_planes(s_look, planes[:2], gap_meas, tops, a2)
        # 가접: 어느 면에도 안 붙고, 두 면 모두의 바깥(홈 쪽)으로 0.3 mm 넘게 나온 뿌리선 근처 점의 높이
        rest = P[label < 0]
        tack = 0.0
        if len(rest):
            nb_o = planes[0][1] if planes[0][1] @ z > 0 else -planes[0][1]
            nw_o = planes[1][1] if planes[1][1] @ z > 0 else -planes[1][1]
            level = root
            if m.butt:   # 뿌리 높이 = 두 개선 면 꼭짓점 + 틈새만큼 (section_from_planes와 같은 보정)
                half = (math.pi - math.acos(float(np.clip(nb_o @ nw_o, -1.0, 1.0)))) / 2
                level = root + z * gap_meas / 2 / max(1e-3, math.tan(half))
            rr = rest - level
            air = (_plane_dist(rest, (planes[0][0], nb_o)) > 0.3 * MM) & (_plane_dist(rest, (planes[1][0], nw_o)) > 0.3 * MM)
            near = air & (np.abs(rr @ y_ax) <= 3 * MM) & (np.abs(rr @ d) <= TACK_SLICE)
            hh = rr[near] @ z
            if len(hh) >= 5:
                tack = max(0.0, float(np.percentile(hh, 95)))
        sec[1] += tack
        if not np.all(np.isfinite(sec[:3])) or max(abs(sec[0]), abs(sec[1]), sec[2]) > MAX_SECTION:
            # 면 두 개는 그럴듯해도 단면 값이 터무니없음 (pipe_hard에서 높이 +25 mm, 5단계)
            return {**fail, 'reason': 'bad_fit', 'counts': counts, 'section_mm': (np.asarray(sec) / MM).tolist(),
                    'n_patch': int(len(P))}
        return {'section': sec, 'ok': True, 's_look': s_look, 'counts': counts, 'rms': rms, 'gap': gap_meas,
                'gap_hidden': gap_hidden,
                'tack': tack, 'thr': thr_final, 'n_patch': int(len(P)), 'planes': planes,
                'root': root, 'labels': label, 'points': P}

    @staticmethod
    def _align(Q, planes_q, sides, open_dir=None, reach: float = 6 * MM, max_open: float = 6 * MM,
               tol: float = 0.8 * MM, max_points: int = 1000):
        """명목 단면을 이음매 좌표 (좌우, 위)로 옮기고, 맞대기면 오른쪽 판을 open_dir(좌우)로 벌려 가며
        면에서 tol 안에 드는 점이 가장 많은 [dy, dz, 벌림] [m]. 1 mm 격자 → 0.25 mm 격자 두 번.
        planes_q: 이음매 좌표로 나타낸 (점, 법선). 면마다 정해진 쪽(뿌리선 왼쪽/오른쪽)의 점만 센다."""
        if len(Q) > max_points:
            Q = Q[np.linspace(0, len(Q) - 1, max_points).astype(int)]
        D0 = np.stack([(Q - c) @ n for c, n in planes_q], axis=1)          # (n, k)
        N = np.array([[n[1], n[2]] for _, n in planes_q])                   # (k, 2)
        U = np.zeros((len(planes_q), 2)) if open_dir is None else np.asarray(open_dir, dtype=float)

        def search(ys, zs, gs):
            best, arg = -np.inf, (0.0, 0.0, 0.0)
            for dy in ys:
                side_ok = np.where(sides[None, :] < 0, Q[:, 1:2] <= dy + 1 * MM, Q[:, 1:2] >= dy - 1 * MM)
                for gp in gs:
                    off = (N[:, 0] * dy + gp * (N * U).sum(axis=1))[None, :, None] + N[:, 1][None, :, None] * zs[None, None, :]
                    D = np.abs(D0[:, :, None] - off)                         # (n, k, z)
                    D = np.where(side_ok[:, :, None], D, np.inf)
                    score = (D.min(axis=1) <= tol).sum(axis=0) - 1e-3 * np.hypot(dy, zs) / MM - 1e-4 * gp / MM
                    k = int(np.argmax(score))
                    if score[k] > best:
                        best, arg = float(score[k]), (float(dy), float(zs[k]), float(gp))
            return np.array(arg)

        gs = np.arange(0.0, max_open + 1e-9, 1 * MM) if open_dir is not None else np.zeros(1)
        t = search(np.arange(-reach, reach + 1e-9, 1 * MM), np.arange(-reach, reach + 1e-9, 1 * MM), gs)
        for step in (0.25 * MM,):
            fine = np.arange(-1 * MM, 1 * MM + 1e-9, step)
            gs = np.clip(t[2] + fine, 0.0, None) if open_dir is not None else np.zeros(1)
            t = search(t[0] + fine, t[1] + fine, np.unique(gs))
        return t

    @staticmethod
    def _root(pb, pw, p_e, R_e):
        """두 평면 교선 위에서 추정 경로 점에 가장 가까운 점, 교선 방향(진행 쪽), 이등분 z."""
        (cb, nb), (cw, nw) = pb, pw
        d = np.cross(nb, nw)
        n = np.linalg.norm(d)
        if n < 1e-6:
            return p_e.copy(), R_e[:, 0].copy(), R_e[:, 2].copy()
        d /= n
        if d @ R_e[:, 0] < 0:
            d = -d
        root = np.linalg.solve(np.stack([nb, nw, d]), np.array([nb @ cb, nw @ cw, d @ p_e]))
        # 법선을 이음매 쪽(위)으로 맞춘 이등분
        nb = nb if nb @ R_e[:, 2] > 0 else -nb
        nw = nw if nw @ R_e[:, 2] > 0 else -nw
        bis = nb + nw
        z = bis - (bis @ d) * d
        return root, d, z / np.linalg.norm(z)

    @staticmethod
    def _plane_line_point(pa, pb, near) -> np.ndarray:
        """두 평면 교선 위에서 near에 가장 가까운 점."""
        (ca, na), (cb, nb) = pa, pb
        d = np.cross(na, nb)
        d /= np.linalg.norm(d)
        return np.linalg.solve(np.stack([na, nb, d]), np.array([na @ ca, nb @ cb, d @ near]))

    @staticmethod
    def _tack_footprint(rest, planes, root, d, z, y_ax, margin: float = 0.5 * MM):
        """필릿에서 가접이 덮은 이음매 방향 구간 (u_min, u_max) [m, 뿌리 기준 d 방향]. 두 면 밖으로 0.3 mm 넘게 솟은
        뿌리선 좌우 ±3 mm 점이 5개 미만이면 None."""
        if not len(rest):
            return None
        nb_o = planes[0][1] if planes[0][1] @ z > 0 else -planes[0][1]
        nw_o = planes[1][1] if planes[1][1] @ z > 0 else -planes[1][1]
        rr = rest - root
        air = (_plane_dist(rest, (planes[0][0], nb_o)) > 0.3 * MM) & (_plane_dist(rest, (planes[1][0], nw_o)) > 0.3 * MM)
        near = air & (np.abs(rr @ y_ax) <= 3 * MM)
        if near.sum() < 5:
            return None
        u = rr[near] @ d
        return float(u.min()) - margin, float(u.max()) + margin

    @staticmethod
    def _edge(c, q, pix=None, band: float = 0.3 * MM) -> float:
        """면 가장자리(c가 가장 작은 쪽)에서의 q 값. c = 가장자리 쪽으로 줄어드는 좌표(높이), q = 원하는 값.

        pix가 있으면 영상 행(또는 열)마다 가장자리에 가장 가까운 두 점 (c0, q0), (c1, q1)을 잡아 픽셀 반 칸만큼
        바깥으로 늘린 q0 - (q1 - q0)/2의 평균 (가장자리는 마지막 픽셀과 다음 픽셀 사이 어딘가라 반 칸 치우침을 없앰).
        행·열 중 가장자리를 가로지르는 쪽(두 점 간격이 큰 쪽)을 쓴다. pix가 없으면 가장 낮은 띠(band)의 q 평균."""
        c, q = np.asarray(c, dtype=float), np.asarray(q, dtype=float)
        if pix is not None and len(c) >= 6:
            best = None
            for ax in (0, 1):
                key = np.asarray(pix)[:, 1 - ax]          # ax 0: 같은 행(v)끼리, 1: 같은 열(u)끼리
                order = np.lexsort((c, key))
                k, cs, qs = key[order], c[order], q[order]
                first = np.r_[True, k[1:] != k[:-1]]
                i0 = np.flatnonzero(first)
                i0 = i0[(i0 + 1 < len(k)) & (np.r_[k[1:], -1][i0] == k[i0])]   # 두 점 이상인 줄만
                if len(i0) < 3:
                    continue
                step = cs[i0 + 1] - cs[i0]
                est = qs[i0] - (qs[i0 + 1] - qs[i0]) / 2
                cand = (float(np.median(step)), float(np.median(est)))
                if best is None or cand[0] > best[0]:
                    best = cand
            if best is not None:
                return best[1]
        sel = c <= c.min() + band
        return float(np.mean(q[sel]))

    def plane_error(self, res: dict, s_arc: float) -> dict:
        """맞춘 두 평면과 실제 면(계산 단면이 쓰는 실제 점) 사이 거리 [m]: 평균 |d|, 최대 |d|.
        카메라 내부·외부 값, 메시 해상도, 렌더 규약이 맞는지 보는 진단 (실제값을 쓰므로 측정에는 안 씀)."""
        if not res.get('ok'):
            return {}
        sp = self.model.section_points(res['s_look'], s_arc)
        out = {}
        for name, pl, true_pts in (('base', res['planes'][0], sp['base']), ('web', res['planes'][1], sp['web'])):
            dd = np.abs(_plane_dist(true_pts, pl))
            out[name] = (float(dd.mean()), float(dd.max()))
        return out


# ----------------------------------------------------------------------------- numpy 광선 추적 (시험·기준용)
def workpiece_triangles(model: PartErrorModel, s_arc: float) -> np.ndarray:
    """Isaac receiver와 같은 모재 메시(nominal_meshes → deform_points)의 삼각형 (n,3,3), 로봇 베이스 기준."""
    pts0, plate, counts, idx = model.nominal_meshes()
    V = model.deform_points(pts0, plate, s_arc)
    tris = []
    k = 0
    for c in counts:
        f = idx[k:k + c]
        k += c
        for j in range(1, c - 1):
            tris.append((f[0], f[j], f[j + 1]))
    return V[np.array(tris)]


TACK_SHAPES = ('capsule', 'ellipsoid')


def tack_triangles(model: PartErrorModel, s_arc: float, n_ang: int = 16, n_cap: int = 5,
                   shape: str = 'capsule') -> np.ndarray:
    """가접의 삼각형 (n,3,3), 로봇 베이스 기준. Isaac receiver(Workpiece, --tack-shape)와 같게 그린다. 축 = 이음매 방향(x),
    중심 = 그 진행도의 실제 이음매 뿌리 (s_arc 변형 반영).
    capsule: 반지름 = 가접 높이, 원통 길이 = max(0, 길이 − 2·높이) (receiver 기본).
    ellipsoid: 반축 (길이/2, 높이, 높이) → 이음매 방향 높이 = 높이·√(1 − (2u/길이)²), 계산 단면(tack_height)과 같은 모양.
    가접이 없으면 (0,3,3)."""
    out = []
    psi = np.linspace(0.0, 2 * math.pi, n_ang, endpoint=False)
    for t in model.scn['shape'].get('tacks', []):
        r = float(t['height'])
        if r <= 0:
            continue
        if shape == 'ellipsoid':
            a = np.linspace(math.pi, 0.0, 4 * n_cap + 1)
            prof = np.c_[float(t['length']) / 2 * np.cos(a), r * np.sin(a)]
        else:
            hl = max(0.0, float(t['length']) - 2 * r) / 2
            a1 = np.linspace(math.pi, math.pi / 2, n_cap)
            a2 = np.linspace(math.pi / 2, 0.0, n_cap)
            prof = np.r_[np.c_[-hl + r * np.cos(a1), r * np.sin(a1)], np.c_[hl + r * np.cos(a2), r * np.sin(a2)]]
        ring = np.stack([np.repeat(prof[:, 0], n_ang),
                         np.repeat(prof[:, 1], n_ang) * np.tile(np.cos(psi), len(prof)),
                         np.repeat(prof[:, 1], n_ang) * np.tile(np.sin(psi), len(prof))], axis=-1)
        p, R = model.seam_true(t['s'], s_arc)
        V = ring @ R[0].T + p[0]
        tri = []
        for i in range(len(prof) - 1):
            for j in range(n_ang):
                a, b = i * n_ang + j, i * n_ang + (j + 1) % n_ang
                c, d = a + n_ang, b + n_ang
                tri += [(a, b, d), (a, d, c)]
        out.append(V[np.array(tri)])
    return np.concatenate(out) if out else np.zeros((0, 3, 3))


def raycast_depth(tris: np.ndarray, K: np.ndarray, T_base_cam: np.ndarray, width: int, height: int,
                  center=None, radius: float | None = None, chunk: int = 4096) -> np.ndarray:
    """삼각형 메시의 이상적 depth (광축 거리 [m], 안 맞으면 0). center·radius로 그 근처 삼각형만 본다(속도)."""
    T = np.asarray(T_base_cam, dtype=float)
    tris = np.asarray(tris, dtype=float)
    if center is not None and radius is not None:
        lo, hi = tris.min(axis=1), tris.max(axis=1)
        dist = np.linalg.norm(np.maximum(0.0, np.maximum(lo - center, np.asarray(center) - hi)), axis=1)
        tris = tris[dist <= radius]
    o = T[:3, 3]
    v, u = np.mgrid[0:height, 0:width]
    dirs_c = np.stack([(u.ravel() - K[0, 2]) / K[0, 0], (v.ravel() - K[1, 2]) / K[1, 1], np.ones(u.size)], axis=-1)
    dirs = dirs_c @ T[:3, :3].T            # z 성분 1인 광선 (매개변수 t = 광축 거리)
    depth = np.full(u.size, np.inf)
    if len(tris) == 0:
        return np.zeros((height, width))
    A, B, C = tris[:, 0], tris[:, 1], tris[:, 2]
    e1, e2 = B - A, C - A
    s0 = o - A
    for i in range(0, len(dirs), chunk):
        D = dirs[i:i + chunk]
        p = np.cross(D[:, None, :], e2[None, :, :])
        det = np.einsum('rtk,tk->rt', p, e1)
        with np.errstate(divide='ignore', invalid='ignore'):
            inv = 1.0 / det
            uu = np.einsum('rtk,tk->rt', p, s0) * inv
            q = np.cross(s0, e1)
            vv = np.einsum('rk,tk->rt', D, q) * inv
            t = np.einsum('tk,tk->t', e2, q)[None, :] * inv
            hit = (np.abs(det) > 1e-12) & (uu >= 0) & (vv >= 0) & (uu + vv <= 1) & (t > 1e-6)
        t = np.where(hit, t, np.inf)
        depth[i:i + chunk] = t.min(axis=1)
    depth[~np.isfinite(depth)] = 0.0
    return depth.reshape(height, width)
