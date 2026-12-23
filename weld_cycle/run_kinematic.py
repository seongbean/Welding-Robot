#!/usr/bin/env python3
"""운동학 전체 사이클 실행기: Isaac 없이(CPU만) 용접 단계 전이 모듈로 대기 → 접근 → 점화 → 용접 → 크레이터 → 후퇴를 돌린다.

로봇은 명령을 바로 따라간다고 가정한다 (운동학 평가와 같음: 실측 토치 = 보낸 목표). 용접 단계는 규칙 전문가(expert),
규칙 기준선(rule) 또는 학습 모델(policy.pt)이 몬다. 시작 트리거는 첫 주기에 자동으로 누르고, 일시정지 뒤에는
--resume-after초 뒤 다시 누른다. --inject로 고장을 넣어 안전 쪽 전이를 확인한다 (weld_cycle/faults.py).

사용법 (저장소 루트에서. 학습 모델은 torch 필요, expert·rule은 numpy만)
  python -m weld_cycle.run_kinematic --scenarios outputs/experiments/20261123-kin-4fam/batch --split test --per-family 2
  python -m weld_cycle.run_kinematic --scenarios <폴더> --weld <policy.pt> --base-tag base-v1 --exp 20261216-cycle
  python -m weld_cycle.run_kinematic --scenarios <폴더> --inject seam_lost@0.5:1.0 --inject ignition_fail ...

- 시나리오 고르기(--split, --only, --per-family, --limit)는 sim_bridge/policy_to_sim.py와 같다. 기본 --split all.
- 출력 (--out, 기본: --exp면 <실험>/runs/<--run>/cycle_kin, 아니면 outputs/scratch/cycle_kin/<--run>):
  <시나리오>.npz (결과가 done이 아니면 .failed.npz), 사이클 요약 cycle_report.json (결과별 수, 단계별 시간, 전이 목록).
  기록 필드는 weld_cycle/driver.py 설명. 사이클 기록은 시연·용접 단계 전이 모듈 확인용이고 학습 데이터가 아니다.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common import paths
from sim_errors.episode import Recorder, default_home_pose
from sim_errors.expert import ScriptedExpert
from sim_errors.part_errors import PartErrorModel

from .driver import AutoInputs, CycleDriver, ExpertWeld, weld_rows
from .faults import FaultPlan
from .state_machine import PHASES, CycleConfig


def make_weld(kind: str, policy, model: PartErrorModel, sensor_seed: int):
    expert = ScriptedExpert(model, default_home_pose(), np.random.default_rng(sensor_seed), weld_only=True)
    if kind == 'expert':
        return ExpertWeld(expert)
    from learning.policy_driver import PolicyDriver
    return PolicyDriver(policy, model, expert, sensor_seed=sensor_seed)


def run_episode(scn: dict, weld: str = 'expert', policy=None, sensor_seed: int = 0, faults=(), resume_after=1.0,
                cfg: CycleConfig | None = None, dt: float = 0.01, seam=None, name: str = '') -> tuple[Recorder, CycleDriver]:
    """seam: seam_path.runtime.SeamPathSource면 추정 경로를 이음매 경로 모듈로 (name = 시나리오 이름)."""
    model = PartErrorModel(scn)
    if seam is not None:
        seam.apply(model, name)
    drv = CycleDriver(model, make_weld(weld, policy, model, sensor_seed), cfg=cfg,
                      inputs=AutoInputs(resume_after), faults=FaultPlan.from_specs(faults))
    rec = Recorder()
    T_meas = drv.T_park.copy()
    while not drv.done:
        r = drv.step(dt, T_meas)
        T_meas = r['T_target']
        rec.add_expert(r, T_meas=T_meas, status='ok', **r['extra'])
    return rec, drv


def phase_times(rows: dict) -> dict:
    ph = np.asarray(rows['phase']).astype(str)
    t = np.asarray(rows['t'], dtype=float)
    dt = np.diff(t, append=t[-1] + (t[-1] - t[-2] if len(t) > 1 else 0.0))
    return {p: round(float(dt[ph == p].sum()), 3) for p in PHASES if (ph == p).any()}


def episode_row(rec: Recorder, drv: CycleDriver, scn: dict, name: str, weld: str) -> dict:
    rows = rec.arrays()
    summ = drv.summary()
    row = {'file': name, 'family': scn['geometry'].get('joint', 'fillet_t'), 'result': drv.result,
           'phase_s': phase_times(rows), 'pause_reasons': [x['reason'] for x in summ['transitions'] if x['dst'] == 'paused'],
           'transitions': summ['transitions'], 'arc_outside_arc_phases': int(np.sum(
               np.asarray(rows['arc_cmd']).astype(bool) & ~np.isin(np.asarray(rows['phase']).astype(str),
                                                                     ['arc_on', 'weld', 'crater'])))}
    w = weld_rows(rows)
    row['weld_s_end'] = float(w['s'][-1]) if len(w['s']) else 0.0
    if weld != 'expert' and len(w['s']) > 1 and drv.result == 'done':
        from learning.policy_driver import episode_metrics
        m = episode_metrics(w, scn)
        row['weld'] = {k: round(m[k], 4) for k in ('lateral', 'height', 'work', 'travel', 'track_p95_mm')}
    return row


_WORKER: dict = {}


def _job(job: dict) -> dict:
    policy = None
    if job['weld'] != 'expert':
        if job['weld'] not in _WORKER:
            from learning.evaluate import RULES, load_policy
            if job['weld'] not in RULES:
                import torch
                torch.set_num_threads(1)
            _WORKER.clear()
            _WORKER[job['weld']] = load_policy(job['weld'])
        policy = _WORKER[job['weld']]
    t0 = time.time()
    cfg = CycleConfig.load(job['cycle_config'], **job['set'])
    rec, drv = run_episode(job['scn'], job['weld'], policy, job['sensor_seed'], job['inject'], job['resume_after'], cfg,
                           seam=job.get('seam'), name=job['name'])
    path = os.path.join(job['out'], job['name'] + ('.npz' if drv.result == 'done' else '.failed.npz'))
    rec.save(path, job['scn'], result=drv.result, runner='kinematic_cycle', weld=job['weld'],
             sensor_seed=job['sensor_seed'], cycle=drv.summary())
    row = episode_row(rec, drv, job['scn'], os.path.basename(path), job['weld'])
    row['seconds'] = round(time.time() - t0, 2)
    return row


def build_report(out: str, rows: list[dict], meta: dict) -> dict:
    count: dict = {}
    for r in rows:
        count[r['result']] = count.get(r['result'], 0) + 1
    ok = [r for r in rows if r['result'] == 'done']
    mean_t = {}
    for p in PHASES:
        v = [r['phase_s'][p] for r in ok if p in r['phase_s']]
        if v:
            mean_t[p] = round(float(np.mean(v)), 3)
    res = {'n': len(rows), 'results': count, 'mean_phase_s_done': mean_t,
           'arc_outside_arc_phases': int(sum(r['arc_outside_arc_phases'] for r in rows)), **meta,
           'episodes': rows}
    with open(os.path.join(out, 'cycle_report.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    return res


def print_report(res: dict) -> None:
    print(f'\n사이클 {res["n"]}개: ' + ', '.join(f'{k} {v}' for k, v in sorted(res['results'].items())))
    if res['mean_phase_s_done']:
        print('  완료 사이클 단계별 평균 시간 [s]: ' + ', '.join(f'{k} {v}' for k, v in res['mean_phase_s_done'].items()))
    print(f'  아크 단계 밖 아크 명령: {res["arc_outside_arc_phases"]} 주기 (0이어야 함)')
    for r in res['episodes']:
        if r['result'] != 'done' or r['pause_reasons']:
            path = ' → '.join(x['dst'] for x in r['transitions'])
            print(f'  {r["file"]}: {r["result"]}, 일시정지 {r["pause_reasons"] or "없음"}, {path}')


def main(argv=None):
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(encoding='utf-8')
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--scenarios', required=True, help='시나리오 *.json 또는 에피소드 *.npz 폴더, 또는 .json 하나')
    ap.add_argument('--weld', default='expert', help="용접 단계 구동기: expert(규칙 전문가) | rule | policy.pt 경로")
    ap.add_argument('--base-tag', help='고정한 경로 오차 보정 모델 이름 (예: base-v1). 주면 sha256을 확인한다')
    ap.add_argument('--split', default='all')
    ap.add_argument('--only')
    ap.add_argument('--per-family', type=int)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--inject', action='append', default=[], help='고장 주입 (여러 번 가능), 예: seam_lost@0.5:1.0')
    ap.add_argument('--resume-after', type=float, default=1.0,
                    help='일시정지 뒤 시작 트리거를 다시 누르기까지 [s]. 음수면 재개하지 않음 (결과 timeout)')
    ap.add_argument('--cycle-config', help='용접 단계 전이 모듈 설정 yaml (기본 weld_cycle/config/cycle.yaml)')
    ap.add_argument('--set', action='append', default=[], metavar='이름=값', help='용접 단계 전이 모듈 설정 하나 바꿈')
    ap.add_argument('--run', help='결과 폴더 이름 (기본: expert, rule 또는 모델 폴더 이름)')
    ap.add_argument('--out', help='출력 폴더 (기본: --exp면 <실험>/runs/<run>/cycle_kin, 아니면 outputs/scratch/cycle_kin/<run>)')
    ap.add_argument('--jobs', type=int, default=1)
    from seam_path import runtime as seam_runtime
    seam_runtime.add_args(ap)
    paths.add_exp_arg(ap)
    args = ap.parse_args(argv)
    seam = seam_runtime.from_args(args)

    overrides = {}
    for kv in args.set:
        k, _, v = kv.partition('=')
        overrides[k.strip()] = float(v)
    CycleConfig.load(args.cycle_config, **overrides)                     # 이름 확인
    FaultPlan.from_specs(args.inject)
    digest, tag = '', None
    if args.weld != 'expert':
        from learning.base_policy import identify
        try:
            tag, digest = identify(args.weld, args.base_tag)
        except ValueError as e:
            sys.exit(f'경로 오차 보정 모델 확인 실패: {e}')
    run = args.run or tag or (args.weld if args.weld in ('expert', 'rule', 'rule-noprescan')
                              else os.path.basename(os.path.dirname(os.path.abspath(args.weld))) or 'policy')
    out = args.out or str(paths.exp_dir(args.exp, 'runs') / run / 'cycle_kin' if args.exp
                          else paths.scratch_dir('cycle_kin', run))
    os.makedirs(out, exist_ok=True)

    from sim_bridge.policy_to_sim import read_scenario, select, sensor_seed
    if args.scenarios.endswith('.json') and os.path.isfile(args.scenarios):
        todo = [(os.path.splitext(os.path.basename(args.scenarios))[0], read_scenario(args.scenarios))]
    else:
        todo = select(args.scenarios, args.split, args.only, args.per_family, args.limit)
    resume = None if args.resume_after < 0 else args.resume_after
    meta = {'weld': args.weld, 'weld_sha256': digest, 'weld_tag': tag, 'inject': args.inject, 'resume_after': resume,
            'cycle_config': CycleConfig.load(args.cycle_config, **overrides).as_dict(),
            'seam_path': seam.config() if seam else 'scenario'}
    paths.record_stage(args.exp, 'weld_cycle.run_kinematic', scenarios=args.scenarios, split=args.split, only=args.only,
                       per_family=args.per_family, limit=args.limit, out=out, n=len(todo), **meta)
    jobs = [{'weld': args.weld, 'scn': scn, 'name': name, 'out': out, 'sensor_seed': sensor_seed(name),
             'inject': args.inject, 'resume_after': resume, 'cycle_config': args.cycle_config, 'set': overrides,
             'seam': seam}
            for name, scn in todo]
    print(f'시나리오 {len(jobs)}개, 용접 {args.weld}, 고장 {args.inject or "없음"} → {os.path.abspath(out)}', flush=True)
    rows = []
    if args.jobs > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(args.jobs) as pool:
            rows = list(pool.map(_job, jobs))
    else:
        for k, j in enumerate(jobs, 1):
            rows.append(_job(j))
            print(f'  [{k}/{len(jobs)}] {rows[-1]["file"]} {rows[-1]["result"]} {rows[-1]["seconds"]} s', flush=True)
    res = build_report(out, rows, meta)
    print_report(res)
    print(f'요약: {os.path.join(os.path.abspath(out), "cycle_report.json")}')
    return 0


if __name__ == '__main__':
    sys.exit(main() or 0)
