#!/usr/bin/env python3
"""Isaac 최종 검증 보고서: 렌더 센서 최종 묶음 결과와 Isaac 잔차 폐루프 결과를 합격 기준(docs/final-validation.md)으로 판단한다.

Isaac 없이 저장된 기록만 읽는다 (실행은 policy_to_sim.py, shared_to_sim.py --operator).

사용법 (저장소 루트에서)
  python sim_bridge\\final_report.py --exp 20261220-isaac-final

읽는 것 (<실험>/runs/ 아래, 없는 것은 건너뜀)
1. 최종 묶음 (policy_to_sim.py, 나눔 final, 이름 final_in_* = 분포 안, final_x2_* = 범위 2배)
   - --render (기본 base-v1-render)/isaac: 렌더 손목 depth 단면 (--sensor render)
   - --computed (기본 base-v1-computed-isaac)/isaac: 같은 묶음, 계산 단면
   - --rule (기본 rule-computed-isaac)/isaac: 규칙 기준선 (센서는 그 실행의 meta 그대로 적음)
   - --noise (기본 base-v1-render-noise)/isaac: 렌더 + depth 노이즈 (보고만)
2. 잔차 폐루프 (--residual-runs, 기본 R0,mlp_n100_s0,act_n100_s0)
   - <run>/shared_none, <run>/shared_standard: Isaac (shared_to_sim.py --operator none | standard)
   - <run>/kin_none, <run>/kin_standard: 같은 시나리오 운동학 (learning.shared_kinematic --out으로 이 이름에).
     같은 실행의 Isaac 기록이 있으면 그 시나리오만 센다
   - <run>/shared: 작업자 시험 (SO-102 리더), 있으면 표에 더함
   채택 판단은 --r1 (기본 mlp_n100_s0) 대비 --candidate (기본 act_n100_s0)로, 잔차 실험과 같은 기준:
   (가) 작업자 없음에서 높이·작업각 남은 오차(Isaac 측정) 평균 10% 이상 감소 또는 (나) 가상 작업자 쥔 시간 20% 이상 감소,
   헛보정이 R1 + 1%p 이내, Isaac 렌더 중 잔차 p99 20 ms 이하, 후보 실행이 모두 끝까지. 비교는 두 실행에 다 있는 시나리오만.

출력: <실험>/report.md, <실험>/final_summary.json. 폴더마다 기록별 요약 캐시 final_rows.json.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from common import paths  # noqa: E402
from learning.evaluate import summarize  # noqa: E402
from learning.policy_driver import AXES, as_cmd  # noqa: E402

FAMILIES = ('fillet_t', 'fillet_corner', 'butt_v', 'pipe_girth')
SHORT = {'fillet_t': 'T 필릿', 'fillet_corner': '코너 필릿', 'butt_v': '맞대기 V홈', 'pipe_girth': '파이프 원주'}
UNIT = {'lateral': 'mm', 'height': 'mm', 'work': '°', 'travel': '°'}
KO = {'lateral': '좌우', 'height': '높이', 'work': '작업각', 'travel': '진행각'}
# 합격 기준 (docs/final-validation.md "합격 기준", 제안)
SENSOR_OK = 0.95
RENDER_VS_COMPUTED = {'lateral': 0.1, 'height': 0.1, 'work': 0.3, 'travel': 0.3}
GAIN_MIN = 0.60
P99_MS = 20.0


def fnum(v, nd: int = 3) -> str:
    return f'{v:.{nd}f}' if isinstance(v, (int, float)) and math.isfinite(v) else '-'


def pct(v, signed: bool = False) -> str:
    if not isinstance(v, (int, float)) or not math.isfinite(v):
        return '-'
    return f'{v * 100:+.0f}%' if signed else f'{v * 100:.0f}%'


def scenario_name(file: str) -> str:
    """기록 파일 이름 → 시나리오 이름 (<이름>.npz, <이름>__<시각>.npz, .failed.npz)."""
    base = os.path.basename(file)
    for ext in ('.failed.npz', '.npz'):
        if base.endswith(ext):
            base = base[:-len(ext)]
            break
    return base.split('__')[0]


def suite(name: str) -> str:
    return 'x2' if name.startswith('final_x2_') else 'in' if name.startswith('final_in_') else 'other'


# ---------------------------------------------------------------- 최종 묶음 (policy_to_sim 결과)

def load_eval(folder: str) -> dict | None:
    p = os.path.join(folder, 'eval_isaac.json')
    if not os.path.isfile(p):
        return None
    with open(p, encoding='utf-8') as f:
        res = json.load(f)
    for r in res.get('episodes', []):
        r['name'] = scenario_name(r['file'])
    res['sensor'] = first_meta(folder).get('sensor', 'computed')
    return res


def first_meta(folder: str) -> dict:
    files = sorted(glob.glob(os.path.join(folder, '*.npz')))
    if not files:
        return {}
    with np.load(files[0], allow_pickle=False) as d:
        return json.loads(str(d['meta_json'])) if 'meta_json' in d.files else {}


def sensor_label(sen) -> str:
    """기록 meta의 sensor (문자열 'computed' 또는 WristSensor.summary()) → 표에 쓸 이름."""
    if not isinstance(sen, dict):
        return str(sen)
    noisy = sen.get('noise_mm', 0) or sen.get('stereo') or sen.get('dropout', 0)
    return str(sen.get('sensor', 'render')) + ('+노이즈' if noisy else '')


def group_rows(rows: list[dict], sel_suite: str) -> dict:
    """한 실행의 행 → {'all': 요약, 'fam_<시편군>': 요약} (sel_suite 묶음만)."""
    rows = [r for r in rows if suite(r['name']) == sel_suite]
    out = {}
    if rows:
        out['all'] = summarize(rows)
        ok = [r['sensor_ok_rate'] for r in rows if r.get('sensor_ok_rate') is not None]
        if ok:
            out['all']['sensor_ok_rate'] = float(np.mean(ok))
            out['all']['sensor_ok_min'] = float(np.min(ok))
    for fam in FAMILIES:
        sel = [r for r in rows if r['family'] == fam]
        if sel:
            g = summarize(sel)
            ok = [r['sensor_ok_rate'] for r in sel if r.get('sensor_ok_rate') is not None]
            if ok:
                g['sensor_ok_rate'] = float(np.mean(ok))
                g['sensor_ok_min'] = float(np.min(ok))
            out[f'fam_{fam}'] = g
    return out


def batch_names(batch: str) -> list[str]:
    if not batch or not os.path.isdir(batch):
        return []
    return sorted(os.path.splitext(os.path.basename(p))[0] for p in glob.glob(os.path.join(batch, 'final_*.json')))


def final_section(runs: dict[str, dict | None], batch: list[str]) -> tuple[list[str], dict]:
    """최종 묶음 표와 합격 판단. runs: 역할(render, computed, rule, noise) → eval_isaac 결과."""
    L = ['## 1. 렌더 센서 최종 묶음 (base-v1, policy_to_sim)', '']
    summ: dict = {'runs': {}, 'checks': {}}
    have = {k: v for k, v in runs.items() if v}
    if not have:
        L += ['기록 없음.', '']
        return L, summ
    L += ['오차는 Isaac 실측 토치 기준 RMS [mm, mm, °, °], 괄호는 보정 0 대비 개선율. 성공률 = 렌더 손목 단면 측정 성공 비율 (평균, 최저).', '']
    for sname, title in (('in', '분포 안 (final_in)'), ('x2', '범위 2배 (final_x2, 합격선 없이 보고)')):
        L += [f'### {title}', '', '| 실행 | 센서 | 시편군 | 수 | 완료 | 좌우 | 높이 | 작업각 | 진행각 | 단면 성공률 |',
              '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
        any_row = False
        for role, res in have.items():
            groups = group_rows(res['episodes'], sname)
            summ['runs'].setdefault(role, {})[sname] = groups
            sensor = sensor_label(res['sensor'])
            for key in ['all'] + [f'fam_{f}' for f in FAMILIES]:
                g = groups.get(key)
                if not g:
                    continue
                any_row = True
                fam = '전체' if key == 'all' else SHORT[key[4:]]
                cells = [f'{fnum(g[a])} ({pct(g[a + "_gain"])})' for a in AXES]
                ok = (f'{pct(g["sensor_ok_rate"])} ({pct(g["sensor_ok_min"])})' if 'sensor_ok_rate' in g else '-')
                L.append(f'| {role} | {sensor} | {fam} | {g["n"]} | {pct(g["done"])} | ' + ' | '.join(cells) + f' | {ok} |')
        if not any_row:
            L.append('| (기록 없음) | | | | | | | | | |')
        L.append('')

    # 합격 판단 (분포 안)
    checks = summ['checks']
    L += ['### 합격 기준 (분포 안, 제안 기준)', '', '| 항목 | 기준 | 결과 | 통과 |', '| --- | --- | --- | --- |']
    rend = have.get('render')
    if rend:
        names_in = [n for n in batch if suite(n) == 'in']
        done = {r['name'] for r in rend['episodes'] if suite(r['name']) == 'in' and r.get('done', 0) >= 1.0}
        failed = [scenario_name(f) for f in rend.get('failed_runs', []) if suite(scenario_name(f)) == 'in']
        skipped = [n for n in (rend.get('skipped') or {}) if suite(n) == 'in']
        tried = {r['name'] for r in rend['episodes'] if suite(r['name']) == 'in'} | set(failed) | set(skipped)
        total = len(tried)
        miss = sorted(tried - done)
        ok = total > 0 and not miss
        checks['completion'] = {'done': len(done), 'total': total, 'batch_total': len(names_in), 'missing': miss,
                                'pass': ok}
        part = f', 묶음 {len(names_in)}개 중 일부만 돌린 축소 검증' if names_in and total < len(names_in) else ''
        L.append(f'| 완료 | 돌린 final_in 전부 끝까지 | {len(done)}/{total}{part}' + (f' (못 끝냄: {", ".join(miss[:6])}'
                 + (' …' if len(miss) > 6 else '') + ')' if miss else '') + f' | {"예" if ok else "아니요"} |')
        g = summ['runs']['render']['in']
        fams = [f for f in FAMILIES if f'fam_{f}' in g]
        worst = min((g[f'fam_{f}'].get('sensor_ok_rate', float('nan')) for f in fams), default=float('nan'))
        ok = math.isfinite(worst) and worst >= SENSOR_OK
        checks['sensor_ok'] = {'worst_family_mean': worst, 'pass': ok}
        L.append(f'| 렌더 센서 | 시편군 평균 단면 측정 성공률 {SENSOR_OK * 100:.0f}% 이상 | 가장 낮은 시편군 {pct(worst)} | '
                 f'{"예" if ok else "아니요"} |')
        comp = have.get('computed')
        if comp:
            diffs, ok = paired_diff(rend['episodes'], comp['episodes'], 'in')
            checks['render_vs_computed'] = {'diff': diffs, 'pass': ok}
            txt = '; '.join(f'{SHORT[f]} ' + ', '.join(f'{KO[a]} {d[a]:+.2f}' for a in AXES) for f, d in diffs.items())
            L.append(f'| 렌더 대 계산 | 같은 시나리오 렌더 − 계산이 좌우·높이 0.1 mm, 각 0.3° 이하 | {txt or "-"} | '
                     f'{"예" if ok else "아니요"} |')
        gains, ok = {}, True
        for f in fams:
            gf = g[f'fam_{f}']
            gains[f] = {a: gf[a + '_gain'] for a in ('lateral', 'height')}
            ok &= all(math.isfinite(v) and v >= GAIN_MIN for v in gains[f].values())
        checks['gain'] = {'gain': gains, 'pass': bool(ok and fams)}
        txt = '; '.join(f'{SHORT[f]} {pct(v["lateral"])}/{pct(v["height"])}' for f, v in gains.items())
        L.append(f'| 분포 안 성능 | 시편군마다 보정 0 대비 좌우·높이 개선 {GAIN_MIN * 100:.0f}% 이상 | {txt} | '
                 f'{"예" if ok and fams else "아니요"} |')
        rule = have.get('rule')
        if rule:
            rg = group_rows(rule['episodes'], 'in')
            worse = []
            for f in fams:
                if f'fam_{f}' not in rg:
                    continue
                for a in ('lateral', 'height'):
                    if g[f'fam_{f}'][a] > rg[f'fam_{f}'][a]:
                        worse.append(f'{SHORT[f]} {KO[a]} {g[f"fam_{f}"][a]:.3f} > {rg[f"fam_{f}"][a]:.3f}')
            rs = sensor_label(rule['sensor'])
            checks['vs_rule'] = {'worse': worse, 'rule_sensor': rs, 'pass': not worse}
            L.append(f'| 규칙 기준선 | 좌우·높이가 규칙 기준선({rs})보다 나쁘지 않음 | '
                     f'{"; ".join(worse) if worse else "모든 시편군 같거나 좋음"} | {"예" if not worse else "아니요"} |')
    else:
        L.append('| (렌더 실행 없음) | | | |')
    L.append('')
    return L, summ


def paired_diff(a_rows: list[dict], b_rows: list[dict], sel_suite: str) -> tuple[dict, bool]:
    """두 실행에 다 있는 시나리오로 시편군별 RMS 차 (a − b)와 기준 통과."""
    b = {r['name']: r for r in b_rows if suite(r['name']) == sel_suite}
    out, ok = {}, True
    for fam in FAMILIES:
        pa = [r for r in a_rows if r['family'] == fam and r['name'] in b and suite(r['name']) == sel_suite]
        if not pa:
            continue
        pb = [b[r['name']] for r in pa]
        sa, sb = summarize(pa), summarize(pb)
        out[fam] = {ax: sa[ax] - sb[ax] for ax in AXES}
        out[fam]['n'] = len(pa)
        ok &= all(out[fam][ax] <= RENDER_VS_COMPUTED[ax] for ax in AXES)
    return out, bool(ok and out)


# ---------------------------------------------------------------- 잔차 폐루프 (shared_to_sim --operator, shared_kinematic)

def shared_rows(folder: str) -> list[dict]:
    """공유 제어 기록 폴더 → 기록별 행 (측정·명령 오차, 개입, 잔차 요약, 단면 성공률, 잔차 p99). final_rows.json에 캐시."""
    files = sorted(glob.glob(os.path.join(folder, '*.npz')))
    cache_p = os.path.join(folder, 'final_rows.json')
    cache = {}
    if os.path.isfile(cache_p):
        with open(cache_p, encoding='utf-8') as f:
            cache = {r['file']: r for r in json.load(f)}
    from learning.features import load_episode
    from learning.shared_kinematic import episode_row
    rows, changed = [], False
    for p in files:
        base = os.path.basename(p)
        key_m = os.path.getmtime(p)
        r = cache.get(base)
        if r is None or r.get('_mtime') != key_m:
            rec, scn, meta = load_episode(p)
            if 'human_c' not in rec:
                continue
            r = episode_row(rec, scn, base)
            r['result'] = meta.get('result', 'done' if not base.endswith('.failed.npz') else 'failed')
            sen = meta.get('sensor')
            if isinstance(sen, dict) and sen.get('ok_rate') is not None:
                r['sensor_ok_rate'] = sen['ok_rate']
            tim = meta.get('residual_timing') or {}
            if tim.get('p99_ms') is not None:
                r['res_p99_ms'] = tim['p99_ms']
                r['res_device'] = (meta.get('residual') or {}).get('device')
            r['_mtime'] = key_m
            r = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in r.items()}
            changed = True
        r['name'] = scenario_name(base)
        r['failed'] = base.endswith('.failed.npz')
        rows.append(r)
    if changed:
        with open(cache_p, 'w', encoding='utf-8') as f:
            json.dump(rows, f, ensure_ascii=False, indent=1, default=float)
    return rows


def agg_shared(rows: list[dict], names: set[str] | None = None) -> dict:
    ok = [r for r in rows if not r['failed'] and (names is None or r['name'] in names)]
    done = {r['name'] for r in ok}
    # 못 끝냄 = 끝난 기록이 하나도 없는 시나리오 (멈췄다 같은 명령으로 다시 돌아 끝난 것은 세지 않음)
    out = {'n': len(ok), 'n_failed': len({r['name'] for r in rows if r['failed'] and r['name'] not in done
                                          and (names is None or r['name'] in names)})}
    if not ok:
        return out
    out['meas'] = summarize(ok)
    out['cmd'] = summarize([as_cmd(r) for r in ok])
    for k in ('n_clutch', 'clutch_frac', 'n_reset', 'human_frac', 'res_false_frac', 'res_harm_frac', 'sensor_ok_rate'):
        v = [r[k] for r in ok if isinstance(r.get(k), (int, float)) and math.isfinite(r[k])]
        if v:
            out[k] = float(np.mean(v))
    v = [r['res_p99_ms'] for r in ok if isinstance(r.get('res_p99_ms'), (int, float))]
    if v:
        out['res_p99_ms'] = float(np.max(v))
    return out


CONDS = (('shared_none', 'Isaac', '없음'), ('shared_standard', 'Isaac', 'standard'),
         ('kin_none', '운동학', '없음'), ('kin_standard', '운동학', 'standard'), ('shared', 'Isaac', '사람'))


def residual_section(runs_dir: str, run_names: list[str], r1: str, cand: str) -> tuple[list[str], dict]:
    L = ['## 2. 잔차 폐루프 (손목 카메라 고정 치우침, shared_to_sim --operator)', '']
    data = {}
    for run in run_names:
        for sub, where, op in CONDS:
            folder = os.path.join(runs_dir, run, sub)
            if os.path.isdir(folder):
                rows = shared_rows(folder)
                if rows:
                    data[(run, sub)] = rows
    # 운동학 기준은 같은 실행의 Isaac 기록에 있는 시나리오만 (Isaac을 --pick으로 줄여 돌렸을 때 같은 시나리오끼리)
    for run in run_names:
        isaac = {r['name'] for sub in ('shared_none', 'shared_standard') for r in data.get((run, sub), [])}
        if isaac:
            for sub in ('kin_none', 'kin_standard'):
                if (run, sub) in data:
                    data[(run, sub)] = [r for r in data[(run, sub)] if r['name'] in isaac] or data[(run, sub)]
    summ: dict = {'runs': {}, 'verdict': None}
    if not data:
        L += ['기록 없음.', '']
        return L, summ
    L += ['오차는 RMS [mm, mm, °, °]: Isaac은 실측 토치 기준(괄호 = 명령 기준), 운동학은 명령 = 측정. '
          '헛보정·해로움은 잔차 실험과 같은 정의 (필요 보정 기준 0.2 mm, 0.5°). p99 = 실행 중 잔차 한 번 부른 시간 (Isaac 렌더 중, 실행 장치).', '',
          '| 실행 | 환경 | 작업자 | 수 | 못 끝냄 | 좌우 | 높이 | 작업각 | 진행각 | 쥔 시간 % | 클러치/에피소드 | 초기화/에피소드 | 헛보정 % | 해로움 % | 단면 성공률 | p99 ms |',
          '| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |']
    for (run, sub), rows in data.items():
        where, op = next((w, o) for s, w, o in CONDS if s == sub)
        a = agg_shared(rows)
        summ['runs'].setdefault(run, {})[sub] = a
        if 'meas' not in a:
            L.append(f'| {run} | {where} | {op} | 0 | {a["n_failed"]} | | | | | | | | | | | |')
            continue
        m, c = a['meas'], a['cmd']
        cells = [f'{fnum(m[x])} ({fnum(c[x])})' if where == 'Isaac' else fnum(c[x]) for x in AXES]
        L.append(f'| {run} | {where} | {op} | {a["n"]} | {a["n_failed"]} | ' + ' | '.join(cells)
                 + f' | {fnum(a.get("clutch_frac", float("nan")) * 100, 1)} | {fnum(a.get("n_clutch", float("nan")), 1)} | '
                 f'{fnum(a.get("n_reset", float("nan")), 1)} | {fnum(a.get("res_false_frac", float("nan")) * 100, 1)} | '
                 f'{fnum(a.get("res_harm_frac", float("nan")) * 100, 1)} | {pct(a.get("sensor_ok_rate", float("nan")))} | '
                 f'{fnum(a.get("res_p99_ms", float("nan")), 1)} |')
    L.append('')

    # 채택 판단: 후보 대 R1, 같은 시나리오만
    L += [f'### 채택 판단 ({cand} 대 {r1}, Isaac)', '']
    need = [(r1, 'shared_none'), (cand, 'shared_none')]
    if not all(k in data for k in need):
        L += [f'작업자 없음 Isaac 실행(shared_none)이 {r1}, {cand} 둘 다 있어야 판단한다.', '']
        return L, summ
    names = ({r['name'] for r in data[need[0]] if not r['failed']} & {r['name'] for r in data[need[1]] if not r['failed']})
    ref, cnd = agg_shared(data[need[0]], names), agg_shared(data[need[1]], names)
    red = 0.5 * ((1 - cnd['meas']['height'] / ref['meas']['height']) + (1 - cnd['meas']['work'] / ref['meas']['work']))
    fd = (cnd.get('res_false_frac', 0.0) - ref.get('res_false_frac', 0.0)) * 100
    cred, n_op = float('nan'), 0
    if (r1, 'shared_standard') in data and (cand, 'shared_standard') in data:
        on = ({r['name'] for r in data[(r1, 'shared_standard')] if not r['failed']}
              & {r['name'] for r in data[(cand, 'shared_standard')] if not r['failed']})
        n_op = len(on)
        rc = agg_shared(data[(r1, 'shared_standard')], on).get('clutch_frac', float('nan'))
        cc = agg_shared(data[(cand, 'shared_standard')], on).get('clutch_frac', float('nan'))
        if rc and math.isfinite(rc) and rc > 0:
            cred = 1 - cc / rc
    p99 = max((summ['runs'][cand][s].get('res_p99_ms', float('nan')) for s in ('shared_none', 'shared_standard')
               if s in summ['runs'][cand]), default=float('nan'))
    n_fail = sum(summ['runs'][cand][s]['n_failed'] for s in ('shared_none', 'shared_standard') if s in summ['runs'][cand])
    ok = bool((red >= 0.10 or (math.isfinite(cred) and cred >= 0.20)) and fd <= 1.0
              and math.isfinite(p99) and p99 <= P99_MS and n_fail == 0)
    summ['verdict'] = {'r1': r1, 'candidate': cand, 'n_none': len(names), 'n_op': n_op, 'err_reduction': red,
                       'clutch_reduction': cred, 'false_diff_pp': fd, 'p99_ms': p99, 'candidate_failed': n_fail, 'pass': ok}
    L += ['| 높이·작업각 오차 감소 (작업자 없음) | 쥔 시간 감소 (가상 작업자) | 헛보정 차 %p | p99 ms (렌더 중) | 후보 못 끝냄 | 통과 |',
          '| --- | --- | --- | --- | --- | --- |',
          f'| {pct(red, True)} ({len(names)}개) | {pct(cred, True)} ({n_op}개) | {fd:+.1f} | {fnum(p99, 1)} | {n_fail} | '
          f'{"예" if ok else "아니요"} |', '',
          '기준: (가) 10% 이상 또는 (나) 20% 이상, 헛보정 +1%p 이내, p99 20 ms 이하, 후보 실행 모두 끝까지 (docs/residual-imitation.md "채택 기준").', '']
    return L, summ


def main(argv=None):
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(encoding='utf-8')
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--exp', required=True, help='실험 ID (outputs/experiments/<ID>)')
    ap.add_argument('--batch', help='최종 묶음 시나리오 폴더 (기본 <실험>/batch)')
    ap.add_argument('--render', default='base-v1-render')
    ap.add_argument('--computed', default='base-v1-computed-isaac')
    ap.add_argument('--rule', default='rule-computed-isaac')
    ap.add_argument('--noise', default='base-v1-render-noise')
    ap.add_argument('--residual-runs', default='R0,mlp_n100_s0,act_n100_s0')
    ap.add_argument('--r1', default='mlp_n100_s0')
    ap.add_argument('--candidate', default='act_n100_s0')
    args = ap.parse_args(argv)
    root = paths.exp_dir(args.exp)
    runs_dir = str(root / 'runs')
    batch = batch_names(args.batch or str(root / 'batch'))
    final = {role: load_eval(os.path.join(runs_dir, name, 'isaac'))
             for role, name in (('render', args.render), ('computed', args.computed), ('rule', args.rule),
                                ('noise', args.noise))}
    L = [f'# Isaac 최종 검증 ({args.exp})', '',
         '범위: 기하 추종과 보정 성능 검증 (docs/final-validation.md "무엇을 검증하나"). 합격 기준은 제안 기준이다.', '']
    L1, s1 = final_section(final, batch)
    L2, s2 = residual_section(runs_dir, [x for x in args.residual_runs.split(',') if x], args.r1, args.candidate)
    L += L1 + L2
    text = '\n'.join(L)
    with open(root / 'report.md', 'w', encoding='utf-8') as f:
        f.write(text + '\n')
    with open(root / 'final_summary.json', 'w', encoding='utf-8') as f:
        json.dump({'final': s1, 'residual': s2}, f, ensure_ascii=False, indent=1, default=float)
    print(text)
    print(f'\n→ {root / "report.md"}, {root / "final_summary.json"}')
    return 0


if __name__ == '__main__':
    sys.exit(main() or 0)
