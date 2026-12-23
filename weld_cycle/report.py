#!/usr/bin/env python3
"""전체 사이클 기록 요약: Isaac 실행기(shared_to_sim·expert_to_sim --full-cycle)나 운동학 실행기가 쓴 사이클 기록 폴더를 읽어
결과별 수, 단계별 시간, 일시정지 이유, 아크 단계 밖 아크 명령, 그리고 용접 단계 전이 모듈 임계값을 정할 근거를 낸다.

임계값 근거 (용접 단계 행만, 고장을 넣지 않은 에피소드만):
- 추종 오차(track_err_mm, 실측 토치 − 직전 목표): p95·p99·최대, 임계값 track_err_mm(기본 3 mm)을 넘은 가장 긴 연속 시간
- 단면 없음(section_valid 거짓, 단면이 보여야 하는 구간만): 가장 긴 연속 시간 (seam_lost_s 기본 0.5 s와 비교)
- 시작 자세 도달(arc_on 첫 행의 실측 − 목표 위치)
렌더 센서 기록이면 손목 장 수·측정 성공률도 meta에서 모은다.

사용법 (저장소 루트에서, numpy만)
  python -m weld_cycle.report outputs\\experiments\\<실험>\\runs\\<실행>\\shared_cycle_none [다른 폴더 ...]
출력: 폴더마다 cycle_report.json (run_kinematic이 쓰는 같은 이름 파일과 겹치지 않게 --name으로 바꿀 수 있음, 기본
cycle_summary.json), 화면 표. 하위 호환: 새 모듈이라 기존 명령은 그대로.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np

from .state_machine import PHASES, CycleConfig


def _runs(mask: np.ndarray, t: np.ndarray) -> float:
    """mask가 참으로 이어진 가장 긴 구간의 시간 [s]."""
    best, start = 0.0, None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if (not m or i == len(mask) - 1) and start is not None:
            end = i if m else i - 1
            dt = (t[end] - t[start]) + (t[1] - t[0] if len(t) > 1 else 0.0)
            best = max(best, float(dt))
            start = None
    return best


def episode_summary(path: str, cfg: CycleConfig | None = None) -> dict:
    from learning.features import load_episode
    cfg = cfg or CycleConfig.load()
    rows, scn, meta = load_episode(path)
    cyc = meta.get('cycle') or {}
    ph = np.asarray(rows['phase']).astype(str)
    t = np.asarray(rows['t'], dtype=float)
    dt = np.diff(t, append=t[-1] + (t[-1] - t[-2] if len(t) > 1 else 0.0))
    out = {'file': os.path.basename(path), 'family': scn['geometry'].get('joint', 'fillet_t'),
           'result': cyc.get('result', meta.get('result')), 'runner': meta.get('runner'),
           'faults': cyc.get('faults'),
           'phase_s': {p: round(float(dt[ph == p].sum()), 3) for p in PHASES if (ph == p).any()},
           'pause_reasons': [x['reason'] for x in cyc.get('transitions', []) if x.get('dst') == 'paused'],
           'arc_outside_arc_phases': int(np.sum(np.asarray(rows.get('arc_cmd', np.zeros(len(ph)))).astype(bool)
                                                & ~np.isin(ph, ['arc_on', 'weld', 'crater'])))}
    weld = ph == 'weld'
    if weld.any():
        tw = t[weld]
        te = np.asarray(rows['track_err_mm'], dtype=float)[weld]
        te = te[np.isfinite(te)]
        if len(te):
            out['track_err_mm'] = {'p95': round(float(np.percentile(te, 95)), 3),
                                   'p99': round(float(np.percentile(te, 99)), 3), 'max': round(float(te.max()), 3)}
            over = np.asarray(rows['track_err_mm'], dtype=float)[weld] > cfg.track_err_mm
            out['track_over_s'] = round(_runs(over, tw), 3)
        L = float(scn['geometry']['length'])
        look = float(scn['sensors']['laser_lookahead'])
        s = np.asarray(rows['s'], dtype=float)[weld]
        expected = s * L + look < L - 1e-6
        valid = np.asarray(rows['section_valid']).astype(bool)[weld]
        out['section_lost_s'] = round(_runs(expected & ~valid, tw), 3)
        out['weld_s_end'] = round(float(s[-1]), 4)
    arc = np.flatnonzero(ph == 'arc_on')
    if len(arc) and 'T_meas' in rows:
        i = arc[0]
        out['start_err_mm'] = round(float(np.linalg.norm(rows['T_meas'][i, :3, 3] - rows['T_target'][i, :3, 3]) * 1e3), 3)
    sen = meta.get('sensor')
    if isinstance(sen, dict):
        out['sensor'] = {k: sen.get(k) for k in ('sensor', 'frames', 'ok', 'ok_rate', 'missed')}
    return out


def _pct(v, q):
    v = [x for x in v if x is not None and np.isfinite(x)]
    return round(float(np.percentile(v, q)), 3) if v else None


def folder_summary(folder: str, cfg: CycleConfig | None = None) -> dict:
    cfg = cfg or CycleConfig.load()
    files = sorted(glob.glob(os.path.join(glob.escape(folder), '*.npz')))
    eps = []
    for f in files:
        try:
            eps.append(episode_summary(f, cfg))
        except (KeyError, ValueError, OSError) as e:
            eps.append({'file': os.path.basename(f), 'error': str(e)})
    count: dict = {}
    for e in eps:
        count[str(e.get('result'))] = count.get(str(e.get('result')), 0) + 1
    clean = [e for e in eps if 'error' not in e and not e.get('faults')]
    done = [e for e in eps if e.get('result') == 'done']
    mean_t = {}
    for p in PHASES:
        v = [e['phase_s'][p] for e in done if p in e.get('phase_s', {})]
        if v:
            mean_t[p] = round(float(np.mean(v)), 3)
    te = [e['track_err_mm']['max'] for e in clean if 'track_err_mm' in e]
    res = {'folder': os.path.abspath(folder), 'n': len(eps), 'results': count, 'mean_phase_s_done': mean_t,
           'arc_outside_arc_phases': int(sum(e.get('arc_outside_arc_phases', 0) for e in eps)),
           'thresholds': cfg.as_dict(),
           'evidence_no_fault': {
               'n': len(clean),
               'track_err_mm_p99_max': _pct([e['track_err_mm']['p99'] for e in clean if 'track_err_mm' in e], 100),
               'track_err_mm_max': round(float(max(te)), 3) if te else None,
               'track_over_s_max': _pct([e.get('track_over_s') for e in clean], 100),
               'section_lost_s_max': _pct([e.get('section_lost_s') for e in clean], 100),
               'start_err_mm_max': _pct([e.get('start_err_mm') for e in clean], 100),
               'pauses': sum(len(e.get('pause_reasons', [])) for e in clean)},
           'episodes': eps}
    return res


def print_summary(res: dict) -> None:
    print(f'\n{res["folder"]}\n  사이클 {res["n"]}개: ' + ', '.join(f'{k} {v}' for k, v in sorted(res['results'].items())))
    if res['mean_phase_s_done']:
        print('  완료 사이클 단계별 평균 시간 [s]: ' + ', '.join(f'{k} {v}' for k, v in res['mean_phase_s_done'].items()))
    print(f'  아크 단계 밖 아크 명령: {res["arc_outside_arc_phases"]} 주기 (0이어야 함)')
    ev, th = res['evidence_no_fault'], res['thresholds']
    print(f'  고장 없는 {ev["n"]}개: 추종 오차 p99 최대 {ev["track_err_mm_p99_max"]} mm, 최대 {ev["track_err_mm_max"]} mm '
          f'(임계 {th["track_err_mm"]} mm × {th["track_err_s"]} s, 넘은 최장 {ev["track_over_s_max"]} s), '
          f'단면 없음 최장 {ev["section_lost_s_max"]} s (임계 {th["seam_lost_s"]} s), 시작 자세 오차 최대 {ev["start_err_mm_max"]} mm '
          f'(임계 {th["start_pos_tol_mm"]} mm), 일시정지 {ev["pauses"]}번')
    for e in res['episodes']:
        if 'error' in e:
            print(f'  {e["file"]}: 읽기 실패 {e["error"]}')
        elif e.get('result') != 'done' or e.get('pause_reasons'):
            print(f'  {e["file"]}: {e["result"]}, 일시정지 {e.get("pause_reasons") or "없음"}')


def main(argv=None):
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(encoding='utf-8')
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('folders', nargs='+', help='사이클 기록 폴더 (*.npz)')
    ap.add_argument('--cycle-config', help='비교할 용접 단계 전이 모듈 설정 yaml (기본 weld_cycle/config/cycle.yaml)')
    ap.add_argument('--name', default='cycle_summary.json', help='폴더마다 쓸 요약 파일 이름')
    args = ap.parse_args(argv)
    cfg = CycleConfig.load(args.cycle_config)
    for folder in args.folders:
        res = folder_summary(folder, cfg)
        with open(os.path.join(folder, args.name), 'w', encoding='utf-8') as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        print_summary(res)
    return 0


if __name__ == '__main__':
    sys.exit(main() or 0)
