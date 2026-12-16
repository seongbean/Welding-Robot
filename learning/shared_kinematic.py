#!/usr/bin/env python3
"""운동학 공유 제어 실행기: Isaac 없이(CPU만) 고정 기본 정책 + 가상 작업자로 합성 개입 에피소드를 만든다.

docs/residual-imitation.md "구현 순서" 2의 실행기다. sim_bridge/shared_to_sim.py(Isaac + 실제 SO-102 리더)와 같은
SharedDriver를 쓰고, 다른 점은 둘이다.
- 로봇: 명령을 바로 따라간다고 가정한다 (운동학 평가 learning.evaluate와 같음. 실측 토치 = 보낸 목표).
- 사람: learning/virtual_operator.py의 가상 작업자가 실제 이음매 대비 토치 어긋남(특권 정보)을 보고 리더를 움직인다.
기록 필드는 Isaac 공유 제어와 같아(learning/shared_control.py RECORD_FIELDS + 가상 작업자 op_*), 같은
residual_frames로 잔차 학습 프레임을 만든다.

사용법 (저장소 루트에서, torch 필요. 규칙 기준선 'rule'은 torch 없이)
  K=outputs/experiments/20261123-kin-4fam
  python -m learning.shared_kinematic --policy $K/runs/mlp_all/policy.pt --base-tag base-v1 \\
      --scenarios $K/episodes --split train --cam-bias 0,0.5,1,0 --operator standard --exp 20261204-residual-cam --jobs 8
  python -m learning.shared_kinematic ... --operator none --split test     # 기본 정책만 (R0, 개입 없음)
  python -m learning.shared_kinematic --report-only --out <출력 폴더>        # 저장된 기록으로 요약만 다시

- 시나리오: --scenarios 폴더의 *.json(make_scenarios) 또는 에피소드 *.npz. --split(기본 train), --only, --per-family,
  --limit으로 고른다 (sim_bridge/policy_to_sim.py와 같은 규칙).
- --cam-bias 좌우,높이,작업각,진행각 [mm, mm, deg, deg]: 손목 카메라 외부 보정 오차를 모든 시나리오에 같게 넣는다
  (첫 잔차 실험: 0,0.5,1,0). 시나리오에 이미 있으면 그 값을 쓴다 (--cam-bias 0,0,0,0으로 지움).
- --operator: standard | eager | lazy | random | mix:eager,lazy | none. 작업자 난수는 시나리오 이름과 --seed로 정해
  다시 돌려도 같은 개입이 나온다.
- 사람 보정 설정(--pos-scale 등)은 shared_to_sim.py와 같은 기본값 (축척 0.1·0.25, 한도 ±5 mm·±10°, 초당 20 mm·30°).
- 출력 (--out, 기본: --exp면 <실험>/runs/<--run>/shared_kin, 아니면 outputs/scratch/shared_kin/<--run>):
  <시나리오>.npz (끝까지 못 가면 .failed.npz), 오차 요약 eval_shared.json (명령 오차 = 운동학 평가와 같은 정의),
  개입 요약 interventions.json. --run 기본값은 --base-tag 또는 정책 폴더 이름. 이미 있는 기록은 건너뛴다 (--overwrite).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from common import paths
from sim_errors.episode import Recorder, default_home_pose
from sim_errors.expert import ScriptedExpert
from sim_errors.part_errors import PartErrorModel, cam_bias, set_cam_bias

from .base_policy import identify
from .evaluate import AXES, RULES, load_policy, summarize
from .features import load_episode
from .policy_driver import episode_metrics
from .shared_control import HUMAN_AXES, HumanCorrection, SharedDriver, intervention_stats
from .virtual_operator import NoOperator, OperatorStyle, VirtualOperator, make_style

FAMILIES = ('fillet_t', 'fillet_corner', 'butt_v', 'pipe_girth')
STAT_KEYS = (['n_clutch', 'clutch_frac', 'n_reset', 'human_frac']
             + [f'human_{n}_{k}' for n in HUMAN_AXES for k in ('max', 'rms')])


def floats(s: str, n: int | None = None) -> list[float]:
    v = [float(x) for x in s.split(',')]
    if n is not None and len(v) == 1:
        v = v * n
    if n is not None and len(v) != n:
        raise argparse.ArgumentTypeError(f'값 {n}개 필요: {s}')
    return v


def name_seed(name: str, seed: int = 0) -> int:
    """이름마다 고정된 시드 (고르는 조건이 바뀌어도 같은 값). sim_bridge/policy_to_sim.sensor_seed와 같은 규칙."""
    return (zlib.crc32(name.encode()) + 7919 * seed) % 100000


def run_episode(policy, scn: dict, human_cfg: dict, operator='standard', sensor_seed: int = 0,
                op_seed: int = 0, residual=None, dt: float = 0.01, seam=None, name: str = '') -> tuple[Recorder, str, dict]:
    """운동학 공유 제어 한 에피소드. operator: 성격 이름(make_style), OperatorStyle, 또는 'none'.
    seam: seam_path.runtime.SeamPathSource면 추정 경로를 이음매 경로 모듈로 (name = 시나리오 이름).
    반환: (기록, 'done' 또는 'timeout', 작업자 설정)."""
    model = PartErrorModel(scn)
    if seam is not None:
        seam.apply(model, name)
    expert = ScriptedExpert(model, default_home_pose(), weld_only=True)
    human = HumanCorrection(**human_cfg)
    if operator == 'none':
        op = NoOperator()
    else:
        rng = np.random.default_rng(op_seed)
        style = operator if isinstance(operator, OperatorStyle) else make_style(operator, rng)
        op = VirtualOperator(style, human, rng)
    drv = SharedDriver(policy, model, expert, human, op, residual=residual, sensor_seed=sensor_seed)
    rec = Recorder()
    T_meas = expert.start_pose()
    r = {'done': False}
    while not drv.done:
        r = drv.step(dt, T_meas)
        T_meas = r['T_target']
        rec.add_expert(r, T_meas=T_meas, status='ok', **r['extra'])
    return rec, 'done' if r['done'] else 'timeout', op.config()


def episode_row(rec_rows: dict, scn: dict, name: str) -> dict:
    """기록 하나 → 오차(명령 = 측정, 운동학 평가와 같은 정의)와 개입 요약 한 행."""
    r = episode_metrics(rec_rows, scn)
    epi = scn.get('episode', {})
    r.update(file=name, family=scn['geometry'].get('joint', 'fillet_t'), kind=epi.get('kind', ''),
             mode=epi.get('mode', ''), **intervention_stats(rec_rows))
    return r


_WORKER: dict = {}


def _job(job: dict) -> dict:
    """프로세스 하나에서 에피소드 하나 (정책은 프로세스마다 한 번만 불러옴)."""
    path = job['policy']
    if path not in _WORKER:
        if path not in RULES:
            import torch
            torch.set_num_threads(1)
        _WORKER.clear()
        _WORKER[path] = load_policy(path)
    scn = job['scn']
    t0 = time.time()
    rec, result, op_cfg = run_episode(_WORKER[path], scn, job['human'], job['operator'], job['sensor_seed'],
                                      job['op_seed'], seam=job.get('seam'), name=job['name'])
    out = os.path.join(job['out'], job['name'] + ('.npz' if result == 'done' else '.failed.npz'))
    rec.save(out, scn, result=result, runner='kinematic_shared', policy=path, policy_sha256=job['sha256'],
             policy_tag=job['tag'], residual=None, sensor_seed=job['sensor_seed'], operator=op_cfg,
             operator_spec=job['operator'], op_seed=job['op_seed'], human=job['human'],
             cam_bias=cam_bias(scn).tolist())
    rows = {k: np.array(v) for k, v in rec.rows.items()}
    row = episode_row(rows, scn, os.path.basename(out))
    row.update(result=result, seconds=time.time() - t0)
    return row


def build_report(out: str, policy: str | None = None) -> dict:
    """out 폴더의 기록 → eval_shared.json (시편군별 오차·개입 요약), interventions.json."""
    rows, failed = [], sorted(os.path.basename(p) for p in glob.glob(os.path.join(out, '*.failed.npz')))
    for p in sorted(glob.glob(os.path.join(out, '*.npz'))):
        if p.endswith('.failed.npz'):
            continue
        rec, scn, meta = load_episode(p)
        if 'shared_c' not in rec:
            continue
        r = episode_row(rec, scn, os.path.basename(p))
        r['operator'] = (meta.get('operator') or {}).get('name')
        rows.append(r)
    res = {'policy': policy, 'n': len(rows), 'failed_runs': failed, 'groups': {}, 'episodes': rows}

    def group(name: str, sel: list[dict]) -> None:
        if not sel:
            return
        g = summarize(sel)
        for k in ('n_clutch', 'clutch_frac', 'n_reset', 'human_frac'):
            g[k] = float(np.mean([r[k] for r in sel]))
        for n in HUMAN_AXES:
            g[f'human_{n}_rms'] = float(np.sqrt(np.mean([r[f'human_{n}_rms'] ** 2 for r in sel])))
        res['groups'][name] = g

    group('all', rows)
    for fam in FAMILIES:
        group(f'fam_{fam}', [r for r in rows if r['family'] == fam])
    with open(os.path.join(out, 'eval_shared.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    inter = {'n': len(rows), 'episodes': [{'file': r['file'], 'operator': r.get('operator'),
                                           **{k: r[k] for k in STAT_KEYS}}
                                          for r in rows]}
    with open(os.path.join(out, 'interventions.json'), 'w', encoding='utf-8') as f:
        json.dump(inter, f, ensure_ascii=False, indent=1)
    return res


def print_report(res: dict) -> None:
    print(f'\n정책 {res["policy"]}: 운동학 공유 제어 {res["n"]}개'
          + (f', 끝까지 못 간 실행 {len(res["failed_runs"])}개' if res['failed_runs'] else ''))
    print('RMS 좌우·높이 mm, 작업각·진행각 deg (토치 보정 − 정답, 괄호 = 보정 0 대비 개선율). '
          '클러치 = 에피소드당 평균 횟수, 쥔 시간·보정 구간 = 시간 비율')
    print(f'{"묶음":<16}{"개수":>4}{"완료":>6}' + ''.join(f'{n:>16}' for n in ('좌우', '높이', '작업각', '진행각'))
          + f'{"클러치":>7}{"쥔 시간":>8}{"보정 구간":>9}{"초기화":>7}')
    for name, v in res['groups'].items():
        cells = ''.join(f'{v[n]:>8.2f}' + (f' ({v[n + "_gain"] * 100:+4.0f}%)' if math.isfinite(v[n + '_gain'])
                                            else '  (  - )') for n in AXES)
        print(f'{name.replace("fam_", ""):<16}{v["n"]:>4}{v["done"] * 100:>5.0f}%{cells}'
              f'{v["n_clutch"]:>7.1f}{v["clutch_frac"] * 100:>7.0f}%{v["human_frac"] * 100:>8.0f}%{v["n_reset"]:>7.1f}')


def human_cfg_from_args(args) -> dict:
    return HumanCorrection(pos_scale=args.pos_scale, ang_scale=args.ang_scale, gain=args.gain,
                           limit=args.limit_mm[:2] + args.limit_deg[:2], max_rate=args.rate_mm[:2] + args.rate_deg[:2],
                           reset_time=args.reset_time).config()


def main(argv=None):
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(encoding='utf-8')
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--policy', help="기본 정책 policy.pt 경로 (또는 규칙 기준선 'rule')")
    ap.add_argument('--base-tag', help='고정 기본 정책 이름 (예: base-v1). 주면 sha256이 learning/base_policies.json과 '
                                       '같아야 시작한다')
    ap.add_argument('--scenarios', help='시나리오 *.json 또는 에피소드 *.npz 폴더')
    ap.add_argument('--split', default='train', help='쓸 나눔 train | val | test | all (기본 train: 잔차 학습 데이터)')
    ap.add_argument('--only')
    ap.add_argument('--per-family', type=int)
    ap.add_argument('--limit', type=int)
    ap.add_argument('--cam-bias', type=lambda s: floats(s, 4), metavar='좌우,높이,작업각,진행각',
                    help='손목 카메라 외부 보정 오차 [mm, mm, deg, deg] (모든 시나리오에 같게)')
    ap.add_argument('--operator', default='standard',
                    help='가상 작업자 성격: standard | eager | lazy | random | mix:eager,lazy | none (개입 없음)')
    ap.add_argument('--seed', type=int, default=0, help='작업자 난수 시드 (시나리오 이름과 섞음)')
    ap.add_argument('--pos-scale', type=float, default=0.1, help='리더 이동 → 좌우·높이 보정 축척')
    ap.add_argument('--ang-scale', type=float, default=0.25, help='리더 회전 → 작업각·진행각 보정 축척')
    ap.add_argument('--gain', type=lambda s: floats(s, 4), default=[1.0] * 4, help='축별 사람 권한 (0~1)')
    ap.add_argument('--limit-mm', type=lambda s: floats(s, 2), default=[5.0, 5.0], help='좌우,높이 한도 [mm]')
    ap.add_argument('--limit-deg', type=lambda s: floats(s, 2), default=[10.0, 10.0], help='작업각,진행각 한도 [deg]')
    ap.add_argument('--rate-mm', type=lambda s: floats(s, 2), default=[20.0, 20.0], help='좌우,높이 초당 변화 [mm/s]')
    ap.add_argument('--rate-deg', type=lambda s: floats(s, 2), default=[30.0, 30.0], help='작업각,진행각 초당 변화 [deg/s]')
    ap.add_argument('--reset-time', type=float, default=1.0, help='오프셋 초기화에 걸리는 시간 [s]')
    ap.add_argument('--run', help='결과 폴더 이름 (기본: --base-tag 또는 정책 폴더 이름)')
    ap.add_argument('--out', help='출력 폴더 (기본: --exp면 <실험>/runs/<run>/shared_kin, 아니면 '
                                  'outputs/scratch/shared_kin/<run>)')
    ap.add_argument('--jobs', type=int, default=1, help='병렬 프로세스 수')
    ap.add_argument('--overwrite', action='store_true', help='이미 있는 기록도 다시 만든다')
    ap.add_argument('--report-only', action='store_true', help='실행 없이 --out의 기록으로 요약만')
    from seam_path import runtime as seam_runtime
    seam_runtime.add_args(ap)
    paths.add_exp_arg(ap)
    args = ap.parse_args(argv)
    seam = seam_runtime.from_args(args)
    if args.report_only:
        if not args.out:
            ap.error('--report-only에는 --out이 필요합니다')
        print_report(build_report(args.out))
        return 0
    if not args.policy or not args.scenarios:
        ap.error('--policy와 --scenarios가 필요합니다')
    if args.operator != 'none':
        make_style(args.operator, np.random.default_rng(0))       # 이름 확인
    try:
        tag, digest = identify(args.policy, args.base_tag)
    except ValueError as e:
        sys.exit(f'기본 정책 확인 실패: {e}')
    if not tag and os.path.isfile(args.policy):
        print(f'주의: {args.policy}는 고정 기본 정책 목록에 없음 (sha256 {digest[:12]}…). 기록에는 해시를 남긴다.')
    run = args.run or tag or os.path.basename(os.path.dirname(os.path.abspath(args.policy))) or 'policy'
    out = args.out or str(paths.exp_dir(args.exp, 'runs') / run / 'shared_kin' if args.exp
                          else paths.scratch_dir('shared_kin', run))
    os.makedirs(out, exist_ok=True)

    from sim_bridge.policy_to_sim import select
    todo = select(args.scenarios, args.split, args.only, args.per_family, args.limit)
    human = human_cfg_from_args(args)
    paths.record_stage(args.exp, 'shared_kinematic', policy=args.policy, policy_sha256=digest, policy_tag=tag,
                       scenarios=args.scenarios, split=args.split, only=args.only, per_family=args.per_family,
                       limit=args.limit, cam_bias=args.cam_bias, operator=args.operator, seed=args.seed, human=human,
                       out=out, n=len(todo), seam_path=seam.config() if seam else 'scenario')
    jobs = []
    for name, scn in todo:
        if args.cam_bias is not None:
            set_cam_bias(scn, args.cam_bias)
        done = [os.path.join(out, name + ext) for ext in ('.npz', '.failed.npz')]
        if not args.overwrite and any(os.path.exists(p) for p in done):
            continue
        jobs.append({'policy': args.policy, 'sha256': digest, 'tag': tag, 'scn': scn, 'name': name, 'out': out,
                     'human': human, 'operator': args.operator, 'sensor_seed': name_seed(name),
                     'op_seed': name_seed(name, args.seed + 1), 'seam': seam})
    print(f'시나리오 {len(todo)}개 (나눔 {args.split}), 새로 돌릴 것 {len(jobs)}개, 작업자 {args.operator}, '
          f'카메라 보정 오차 {args.cam_bias or "시나리오 값"} → {os.path.abspath(out)}', flush=True)
    t0 = time.time()
    if args.jobs > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(args.jobs) as pool:
            results = pool.map(_job, jobs)
            for k, r in enumerate(results, 1):
                print(f'  [{k}/{len(jobs)}] {r["file"]} {r["result"]}, 클러치 {r["n_clutch"]}회, '
                      f'{time.time() - t0:.0f} s', flush=True)
    else:
        for k, j in enumerate(jobs, 1):
            r = _job(j)
            print(f'  [{k}/{len(jobs)}] {r["file"]} {r["result"]}, 클러치 {r["n_clutch"]}회, {r["seconds"]:.1f} s',
                  flush=True)
    print_report(build_report(out, args.policy))
    print(f'요약: {os.path.join(os.path.abspath(out), "eval_shared.json")}, interventions.json')
    return 0


if __name__ == '__main__':
    sys.exit(main() or 0)
