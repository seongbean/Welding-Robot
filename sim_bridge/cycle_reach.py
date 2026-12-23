#!/usr/bin/env python3
"""전체 사이클 도달 확인 (Isaac 없이): 실제 팔 URDF와 FollowerStepper로 --full-cycle 한 사이클을 관절 단위로 따라가 본다.

expert_to_sim.run_episode(full_cycle=True)와 같은 순서(모재 자동 배치 → 이음매 도달 확인 → 대기 위치 역기구학(setup_joints)
→ 홈에서 출발, 관절 이동 구간은 joint_step, 나머지는 역기구학)로 돌고, 관절 실측은 명령을 그대로 따른다고 둔다 (60 Hz).
Isaac을 띄우기 전에 홈 ↔ 이음매 접근·후퇴가 역기구학으로 닿는지, 관절 리밋·손목 뒤집힘이 없는지 본다.

사용법 (저장소 루트에서, pinocchio 필요)
  python sim_bridge/cycle_reach.py outputs/experiments/20261216-cycle/batch --per-family 1 --split test \\
      --follower-urdf C:/workspace/indy-ros2-jazzy/indy_description/urdf_files/opti3.urdf --jobs 4
  --ptp-off: 관절 이동 없이 홈에서 직선(데카르트)으로 접근 (예전 동작, 비교용)

출력: --out(기본 --exp면 <실험>/reach/cycle_reach.json, 아니면 outputs/scratch/cycle_reach.json). 시나리오마다 결과,
일시정지 이유, 이동 구간별 주기 수·역기구학 실패·근사 해·목표와 실측 토치 거리 최대·관절 한 주기 최대 변화, 관절 리밋 여유,
끝난 관절 자세와 홈의 차이.

Isaac 기록 요약: --isaac <expert_to_sim --full-cycle이 쓴 *_cycle.npz 또는 그 폴더> 를 주면 같은 표(구간별 주기 수,
역기구학 실패·근사, 실측-목표 토치 거리 최대)를 실제 Isaac 실측으로 낸다 (URDF 불필요).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for p in (REPO, os.path.join(REPO, 'weld_teleop'), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from common import paths  # noqa: E402

DT = 1 / 60


def run_one(job: dict) -> dict:
    from expert_to_sim import build_stepper, check_reach, joint_step, to_se3
    from sim_errors.expert import ScriptedExpert, isaac_nominal
    from sim_errors.part_errors import PartErrorModel
    from weld_cycle.driver import AutoInputs, make_cycle

    scn = job['scn']
    st = build_stepper(job['config'], job['urdf'])
    kin = st.kin
    home = np.asarray(job['home'], dtype=float)
    model = PartErrorModel(scn)
    T_home = kin.fk(home).homogeneous
    model.set_nominal(isaac_nominal(model, T_home))
    ex = ScriptedExpert(model, T_home, np.random.default_rng(0))
    out = {'file': job['name'], 'family': scn['geometry'].get('joint', 'fillet_t')}
    bad, q_seam0 = check_reach(kin, ex, home, st.accept)
    if bad:
        return {**out, 'result': 'reach', 'reach_bad': bad}
    wf = None
    if job['weld'] == 'rule':
        from learning.evaluate import load_policy
        from learning.policy_driver import PolicyDriver
        pol = load_policy('rule')

        def wf(m, e):
            return PolicyDriver(pol, m, e)
    drv = make_cycle(model, ex, weld_factory=wf, inputs=AutoInputs(None))
    if job['ptp']:
        def ik(T, seed):
            q, ok, err = kin.ik(to_se3(T), seed, iters=300)
            return q, bool(ok or err <= st.tol), float(err)
        why = drv.setup_joints(lambda q: kin.fk(q).homogeneous, ik, home, q_seam0)
        if why:
            return {**out, 'result': 'reach', 'why': why}
    st.set_initial(home)
    st.q_cmd, st.q_ik = home.copy(), home.copy()
    q, t, stages, qs = home.copy(), 0.0, {}, []
    while not drv.done:
        st.on_measured(q, t)
        T_meas = kin.fk(q).homogeneous
        drv.observe_q(q)
        r = drv.step(DT, T_meas)
        st.on_target(to_se3(r['T_target']), t)
        qn = st.step(t) if r.get('q_target') is None else joint_step(st, r['q_target'])
        drv.on_status(st.status)
        key = f"{r['phase']}:{r['extra']['cycle_stage']}"
        d = stages.setdefault(key, {'n': 0, 'ik_failed': 0, 'approx': 0, 'max_track_mm': 0.0, 'max_dq_rad': 0.0})
        d['n'] += 1
        d['ik_failed'] += st.status == 'ik_failed'
        d['approx'] += st.status == 'approx'
        d['max_track_mm'] = round(max(d['max_track_mm'], float(np.linalg.norm(T_meas[:3, 3] - r['T_target'][:3, 3]) * 1e3)), 2)
        if qn is not None:
            d['max_dq_rad'] = round(max(d['max_dq_rad'], float(np.abs(qn - q).max())), 4)
            q = np.asarray(qn, dtype=float).copy()
        qs.append(q.copy())
        t += DT
    qs = np.array(qs)
    s = drv.summary()
    return {**out, 'result': drv.result, 'pauses': [x['reason'] for x in s['transitions'] if x['dst'] == 'paused'],
            'path': [x['dst'] for x in s['transitions']],
            'limit_margin_rad': round(float(np.minimum(qs - kin.lower, kin.upper - qs).min()), 3),
            'end_q_err_rad': round(float(np.abs(qs[-1] - home).max()), 4), 'sim_s': round(t, 1),
            'park_lift_mm': drv.park_lift_used_mm,
            'q_park': None if drv.q_park is None else np.round(drv.q_park, 3).tolist(), 'stages': stages}


def summarize_isaac(files: list[str], home: np.ndarray) -> list[dict]:
    """Isaac --full-cycle 기록(npz)을 cycle_reach와 같은 형식으로 요약."""
    rows = []
    for f in files:
        z = np.load(f, allow_pickle=False)
        meta = json.loads(str(z['meta_json']))
        phase = z['phase'].astype(str)
        stage = z['cycle_stage'].astype(str) if 'cycle_stage' in z.files else np.full(len(phase), '')
        status = z['status'].astype(str)
        d_mm = np.linalg.norm(z['T_meas'][:, :3, 3] - z['T_target'][:, :3, 3], axis=1) * 1e3
        stages = {}
        for key in dict.fromkeys(f'{a}:{b}' for a, b in zip(phase, stage)):
            m = np.array([f'{a}:{b}' == key for a, b in zip(phase, stage)])
            stages[key] = {'n': int(m.sum()), 'ik_failed': int((status[m] == 'ik_failed').sum()),
                           'approx': int((status[m] == 'approx').sum()), 'joint': int((status[m] == 'joint').sum()),
                           'max_track_mm': round(float(np.nanmax(d_mm[m])), 2)}
        cyc = meta.get('cycle', {})
        q = z['q_meas'] if 'q_meas' in z.files else None
        rows.append({'file': os.path.basename(f), 'family': meta.get('family'), 'result': meta.get('result'),
                     'pauses': [x['reason'] for x in cyc.get('transitions', []) if x['dst'] == 'paused'],
                     'end_q_err_rad': None if q is None or not len(q) else round(float(np.abs(q[-1] - home).max()), 4),
                     'stages': stages})
    return rows


def main(argv=None):
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(encoding='utf-8')
        except Exception:
            pass
    from expert_to_sim import HOME_Q
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('scenarios', nargs='?', help='시나리오 *.json 폴더 (--exp면 기본 <실험>/batch)')
    ap.add_argument('--follower-urdf', help='팔 URDF (--isaac이 아니면 필요)')
    ap.add_argument('--isaac', nargs='+', help='Isaac --full-cycle 기록 *_cycle.npz 또는 폴더를 요약 (URDF 불필요)')
    ap.add_argument('--follower-config', default=os.path.join(REPO, 'weld_teleop', 'config', 'follower_opti3.yaml'))
    ap.add_argument('--home-q', default=HOME_Q)
    ap.add_argument('--weld', default='expert', choices=('expert', 'rule'))
    ap.add_argument('--ptp-off', action='store_true', help='홈에서 직선 접근 (관절 이동 없음, 비교용)')
    ap.add_argument('--split', default='all')
    ap.add_argument('--only')
    ap.add_argument('--per-family', type=int)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--jobs', type=int, default=1)
    ap.add_argument('--out')
    paths.add_exp_arg(ap)
    args = ap.parse_args(argv)
    if args.isaac:
        files = []
        for x in args.isaac:
            files += sorted(os.path.join(x, n) for n in os.listdir(x) if n.endswith('_cycle.npz')) if os.path.isdir(x) else [x]
        rows = summarize_isaac(files, np.array([float(v) for v in args.home_q.split(',')]))
        for r in rows:
            print(f"  {r['file']}: {r['result']}, 일시정지 {r['pauses'] or '없음'}, 끝 관절-홈 {r['end_q_err_rad']} rad")
            for k, v in r['stages'].items():
                print(f'      {k}: {v}')
        if args.out:
            with open(args.out, 'w', encoding='utf-8') as f:
                json.dump({'n': len(rows), 'episodes': rows}, f, ensure_ascii=False, indent=1)
        return rows
    if not args.follower_urdf:
        ap.error('--follower-urdf가 필요합니다')
    folder = args.scenarios or (str(paths.exp_dir(args.exp, 'batch')) if args.exp else None)
    if not folder:
        ap.error('시나리오 폴더 또는 --exp가 필요합니다')
    out = args.out or (str(paths.exp_dir(args.exp, 'reach', create=True) / 'cycle_reach.json') if args.exp
                       else str(paths.scratch_dir() / 'cycle_reach.json'))
    from policy_to_sim import select
    todo = select(folder, args.split, args.only, args.per_family, args.limit)
    home = [float(x) for x in args.home_q.split(',')]
    jobs = [{'scn': scn, 'name': n, 'urdf': args.follower_urdf, 'config': args.follower_config, 'home': home,
             'weld': args.weld, 'ptp': not args.ptp_off} for n, scn in todo]
    paths.record_stage(args.exp, 'cycle_reach', scenarios=folder, n=len(jobs), weld=args.weld, ptp=not args.ptp_off,
                       follower_urdf=args.follower_urdf, out=out)
    print(f'시나리오 {len(jobs)}개, 관절 이동 {"끔" if args.ptp_off else "켬"} → {out}', flush=True)
    if args.jobs > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(args.jobs) as pool:
            rows = list(pool.map(run_one, jobs))
    else:
        rows = [run_one(j) for j in jobs]
    ok = 0
    for r in rows:
        ok += r['result'] == 'done'
        print(f"  {r['file']}: {r['result']}, 일시정지 {r.get('pauses') or '없음'}, 리밋 여유 {r.get('limit_margin_rad')} rad, "
              f"끝 관절-홈 {r.get('end_q_err_rad')} rad, 대기 높이 {r.get('park_lift_mm')} mm"
              + (f", {r['why']}" if r.get('why') else '') + (f", 닿지 않는 점 {r['reach_bad']}" if r.get('reach_bad') else ''))
        for k, v in r.get('stages', {}).items():
            if v['ik_failed'] or v['approx'] > 5:
                print(f'      {k}: {v}')
    res = {'n': len(rows), 'done': ok, 'ptp': not args.ptp_off, 'weld': args.weld, 'episodes': rows}
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print(f'완료 {ok}/{len(rows)}')
    return 0


if __name__ == '__main__':
    sys.exit(main() or 0)
