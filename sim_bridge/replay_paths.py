"""에피소드 기록(.npz) → Isaac 재생 화면에 그릴 3D 경로와 축별 값 (numpy만 사용, Isaac 없이 시험).

Isaac 재생 스크립트(sim_bridge/replay_in_isaac.py)가 쓴다. 모든 점은 로봇 베이스(link0) 기준 [m].

경로는 모두 추정 경로 좌표계의 좌우·높이 어긋남으로 바꾼 뒤 배율(gain)을 곱하고, 모든 선을 같이 lift만큼 띄워 3D로 놓는다:
    점 = p_est(s) + R_est(s) · [0, gain · 좌우, gain · 높이 + lift]
오차와 보정이 0.1~5 mm라 실제 크기(gain 1)로는 선 굵기에 묻힌다. 그래서 같은 진행도의 추정 경로 점을 기준으로
차이만 키운다. 진행 방향 성분은 버린다.
높이 축(z)은 필릿이면 두 판 법선의 이등분, 맞대기·파이프면 판 위쪽이다. 이음매 선은 판이 만나는 곳에 있어서 키운 차이가
판 안쪽을 향하면 선이 모재에 묻힌다. 그래서 lift(기본: 자동)만큼 모든 선(추정 경로 포함)을 z로 같이 띄운다. 선끼리의
상대 위치는 그대로이고, 띄운 만큼 토치 팁 쪽으로 올라와 보인다. 자동 lift = 모든 선이 판 밖(필릿: |좌우| ≤ 높이,
맞대기·파이프: 높이 ≥ 0)에 오고 가접 높이 + 여유 1 mm만큼 더 뜨는 최소값.

선 (CURVES):
- true: 실제 이음매 (기록의 정답 e, 그 순간 아크 진행도의 변형 반영)
- est: 추정 경로 (기록에 남은 시나리오의 icp. --seam-path로 실행했으면 이음매 경로 모듈 값)
- base: 추정 경로 + 경로 오차 보정 모델 출력 base_c
- residual: base + 잔차 모델 출력 residual_c
- final: 토치가 실제로 겨눈 보정 합계 policy_c = base_c + shared_c (shared_c = 잔차 + 공유 제어 보정을 한도로 자른 값)
- measured: 실측 토치 (Isaac 관절 실측의 정기구학). 명령한 위빙·토치 높이(standoff)는 뺀다.

축별 값 (VALUES, [mm, mm, deg, deg] = 좌우, 높이, 작업각, 진행각): truth(정답 보정, 가접 따라가기 포함), base_c,
residual_c, human_c(공유 제어 보정), shared_c, policy_c(최종). 기록에 없는 칸(규칙 전문가 기록, 공유 제어가 아닌 모델
실행)은 NaN이고, 그 선도 NaN이라 그리지 않는다.
"""
from __future__ import annotations

import numpy as np

from sim_errors.part_errors import DEG, MM, PartErrorModel

CURVES = ('true', 'est', 'base', 'residual', 'final', 'measured')
VALUES = ('truth', 'base_c', 'residual_c', 'human_c', 'shared_c', 'policy_c')
LABELS = {'true': '실제 이음매', 'est': '추정 경로', 'base': '경로 오차 보정 모델', 'residual': '+ 잔차 모델',
          'final': '최종 (+ 공유 제어, 한도 후)', 'measured': '실측 토치',
          'truth': '정답', 'base_c': '경로 오차 보정 모델', 'residual_c': '잔차 모델', 'human_c': '공유 제어',
          'shared_c': '잔차+공유 (한도 후)', 'policy_c': '최종 합계'}


def weld_rows(rows: dict) -> np.ndarray:
    """그릴 행 번호: 용접 중(아크 ON)인 행. arc_on이 없으면 전체."""
    n = len(rows['s'])
    if 'arc_on' in rows:
        return np.flatnonzero(np.asarray(rows['arc_on'], dtype=bool))
    return np.arange(n)


def _col(rows: dict, key: str, idx: np.ndarray) -> np.ndarray:
    if key in rows:
        v = np.asarray(rows[key], dtype=float)[idx]
        if v.ndim == 2 and v.shape[1] == 4:
            return v
    return np.full((len(idx), 4), np.nan)


MARGIN = 1e-3     # 자동 lift 여유 [m]


def _place(p_e: np.ndarray, R_e: np.ndarray, lat_h_m: np.ndarray, gain: float, lift: float = 0.0) -> np.ndarray:
    """추정 경로 점 + 추정 좌표계 [0, gain · 좌우, gain · 높이 + lift] → 점 (n,3)."""
    off = np.zeros((len(p_e), 3))
    off[:, 1:] = gain * np.asarray(lat_h_m, dtype=float)
    off[:, 2] += lift
    return p_e + np.einsum('nij,nj->ni', R_e, off)


def auto_lift(model: PartErrorModel, offsets, apex=()) -> float:
    """키운 좌우·높이 어긋남 [m] (n,2) 묶음들 → 모든 점이 판 밖에 오는 최소 lift [m] (+ 가접 높이 + 여유).

    apex: 실제 크기의 실제 이음매 어긋남 (n,2) 묶음들. 판(실제 크기)이 만나는 곳은 추정 경로가 아니라 실제 이음매라
    그만큼 더 띄운다 (보수적으로 좌우 최대 + 높이 최대)."""
    need = 0.0
    ay = az = 0.0
    for o in apex:
        o = np.asarray(o, dtype=float).reshape(-1, 2)
        o = o[np.isfinite(o).all(axis=1)]
        if len(o):
            ay, az = max(ay, float(np.abs(o[:, 0]).max())), max(az, float(o[:, 1].max()))
    for o in offsets:
        o = np.asarray(o, dtype=float).reshape(-1, 2)
        o = o[np.isfinite(o).all(axis=1)]
        if not len(o):
            continue
        dy, dz = o[:, 0], o[:, 1]
        need = max(need, float(np.max(-dz if model.butt else np.abs(dy) - dz)))
    need += az if model.butt else ay + az
    tacks = [t['height'] for t in model.scn['shape'].get('tacks', [])]
    return need + (max(tacks) if tacks else 0.0) + MARGIN


def episode_paths(rows: dict, scn: dict, gain: float = 1.0, lift: float | None = None) -> dict:
    """기록 → {'idx', 't', 's', 's_arc', 'p_est', 'R_est', 'lift', 'curves': {이름: (n,3)}, 'values': {이름: (n,4)}}.

    idx는 원래 기록의 행 번호 (재생 때 관절 실측 q_meas를 같은 행에서 꺼냄). lift [m]: None이면 자동 (auto_lift,
    이음매 전체 선도 포함), 0이면 띄우지 않음."""
    model = PartErrorModel(scn)
    idx = weld_rows(rows)
    s = np.asarray(rows['s'], dtype=float)[idx]
    p_e, R_e = model.seam_est(s)
    ex = scn['expert']
    so = ex['standoff_mm'] * MM

    e = np.asarray(rows['e'], dtype=float)[idx]                       # 실제 이음매 − 추정, 추정 좌표계 [m]
    rv = np.asarray(rows['rotvec'], dtype=float)[idx]
    tack = np.asarray(rows['tack'], dtype=float)[idx] if 'tack' in rows else np.zeros(len(idx))
    truth = np.stack([e[:, 1] / MM, (e[:, 2] + ex['tack_follow'] * tack) / MM, rv[:, 0] / DEG, rv[:, 1] / DEG], axis=1)
    vals = {'truth': truth}
    for k in VALUES[1:]:
        vals[k] = _col(rows, k, idx)
    if 'policy_c' in rows and not np.isfinite(vals['base_c']).any():   # 공유 제어가 아닌 모델 실행: 보정 = base
        vals['base_c'] = vals['policy_c'].copy()

    def lh(c):          # [mm, mm, ...] → 좌우·높이 [m]
        return c[:, :2] * MM

    off = {'true': e[:, 1:], 'est': np.zeros((len(idx), 2)), 'base': lh(vals['base_c']),
           'residual': lh(vals['base_c'] + vals['residual_c']), 'final': lh(vals['policy_c'])}

    # 실측 토치: 추정 좌표계로 바꾸고 명령 위빙·토치 높이를 뺀다. 위빙 기록이 없으면(규칙 전문가) 명령 목표와의 차이로
    if 'T_meas' in rows:
        pm = np.asarray(rows['T_meas'], dtype=float)[idx, :3, 3]
        d = np.einsum('nji,nj->ni', R_e, pm - p_e)
        if 'policy_weave' in rows:
            w = np.nan_to_num(np.asarray(rows['policy_weave'], dtype=float)[idx]) * MM
            m = np.stack([d[:, 1] - w, d[:, 2] - so], axis=1)
        else:
            pt = np.asarray(rows['T_target'], dtype=float)[idx, :3, 3]
            dt = np.einsum('nji,nj->ni', R_e, pt - p_e)
            m = np.stack([d[:, 1] - dt[:, 1], d[:, 2] - dt[:, 2]], axis=1)
            m += np.nan_to_num(lh(vals['policy_c']))
        off['measured'] = m
    else:
        off['measured'] = np.full((len(idx), 2), np.nan)
    if not np.isfinite(vals['policy_c']).any():    # 규칙 전문가 기록: 겨눈 위치 = 명령 목표에서 위빙·높이 뺀 것
        pt = np.asarray(rows['T_target'], dtype=float)[idx, :3, 3]
        dt = np.einsum('nji,nj->ni', R_e, pt - p_e)
        off['final'] = np.stack([dt[:, 1], dt[:, 2] - so], axis=1)

    s_arc = np.asarray(rows['s_arc'], dtype=float)[idx]
    if lift is None:            # 이음매 전체 선(재생 중 아크 진행도마다)도 판 밖에 오게
        full = [seam_offsets(model, a) for a in np.unique(np.round(s_arc[np.isfinite(s_arc)], 2))]
        lift = auto_lift(model, [gain * o for o in list(off.values()) + full], apex=[off['true']] + full)
    curves = {k: _place(p_e, R_e, o, gain, lift) for k, o in off.items()}
    return {'idx': idx, 't': np.asarray(rows['t_sim'] if 't_sim' in rows else rows['t'], dtype=float)[idx],
            's': s, 's_arc': s_arc, 'p_est': p_e, 'R_est': R_e, 'lift': float(lift),
            'curves': curves, 'values': vals, 'timeline': timeline(rows, idx)}


def _str_col(rows: dict, key: str, n: int) -> np.ndarray:
    return np.asarray(rows[key]).astype(str) if key in rows else np.full(n, '', dtype='U16')


def timeline(rows: dict, weld_idx: np.ndarray) -> dict:
    """기록 전체 행의 재생 시간표 (전체 사이클 기록: 홈 → 진입 → 아크 켜기 → 용접 → 크레이터 → 후퇴, 일시정지 포함).

    {'row': 원래 행 번호, 't': 시각 (0부터), 'weld_i': 그 행까지 지나온 마지막 용접 행의 episode_paths 번호 (아직 없으면 -1),
     'in_weld': 그 행이 용접 행인가, 'phase', 'stage' (용접 단계 전이 모듈 단계·세부 단계, 없으면 ''), 'arc' (용접기 아크 명령,
     없으면 용접 행), 'event' (단계 전이 사건, 없으면 ''), 'tip': 실측 토치 팁 (n,3, 없으면 NaN), 's_arc'}.
    용접 구간만 담은 기록이면 행 전체가 용접 행이다."""
    n = len(rows['s'])
    t = np.asarray(rows['t_sim'] if 't_sim' in rows else rows['t'], dtype=float)
    in_weld = np.zeros(n, dtype=bool)
    in_weld[weld_idx] = True
    pos = np.full(n, -1)
    pos[weld_idx] = np.arange(len(weld_idx))
    weld_i = np.maximum.accumulate(pos)          # 지나온 마지막 용접 행 (전에 없으면 -1)
    arc = (np.asarray(rows['arc_cmd'], dtype=bool) if 'arc_cmd' in rows else in_weld.copy())
    tip = (np.asarray(rows['T_meas'], dtype=float)[:, :3, 3] if 'T_meas' in rows else np.full((n, 3), np.nan))
    ev = rows.get('cycle_event')
    if ev is not None and np.asarray(ev).dtype.kind not in 'US':
        ev = None
    return {'row': np.arange(n), 't': t - t[0], 'weld_i': weld_i, 'in_weld': in_weld,
            'phase': _str_col(rows, 'phase', n), 'stage': _str_col(rows, 'cycle_stage', n), 'arc': arc,
            'event': np.asarray(ev).astype(str) if ev is not None else np.full(n, '', dtype='U16'),
            'tip': tip, 's_arc': np.nan_to_num(np.asarray(rows['s_arc'], dtype=float))}


def seam_offsets(model: PartErrorModel, s_arc: float, n: int = 121) -> np.ndarray:
    """이음매 전체 (진행도 0~1, n점)의 실제 이음매 − 추정 경로, 추정 좌표계 좌우·높이 [m] (n,2)."""
    sg = np.linspace(0.0, 1.0, n)
    p_e, R_e = model.seam_est(sg)
    p_t, _ = model.seam_true(sg, s_arc)
    return np.einsum('nji,nj->ni', R_e, p_t - p_e)[:, 1:]


def seam_lines(model: PartErrorModel, s_arc: float, gain: float = 1.0, lift: float = 0.0, n: int = 121) -> dict:
    """이음매 전체 선 (그 순간 아크 진행도): {'true': (n,3), 'est': (n,3)}. 실제 이음매는 추정 경로 기준 차이를 gain배,
    둘 다 lift만큼 띄움 (episode_paths의 lift와 같게)."""
    sg = np.linspace(0.0, 1.0, n)
    p_e, R_e = model.seam_est(sg)
    return {'true': _place(p_e, R_e, seam_offsets(model, s_arc, n), gain, lift),
            'est': _place(p_e, R_e, np.zeros((n, 2)), gain, lift)}


def value_table(vals: dict, i: int) -> list[str]:
    """i번째 행의 축별 값 표 (재생 패널·콘솔용 글 줄)."""
    lines = [f'{"":<18}{"좌우 mm":>9}{"높이 mm":>9}{"작업각°":>9}{"진행각°":>9}']
    for k in VALUES:
        v = vals[k][i]
        if not np.isfinite(v).any():
            continue
        lines.append(f'{LABELS[k]:<18}' + ''.join(f'{x:+9.2f}' if np.isfinite(x) else f'{"-":>9}' for x in v))
    return lines
