"""--full-cycle 통신 시험: 가짜 receiver와 시험용 팔로 용접 단계 전이 모듈 전체 사이클을 돌린다 (expert_to_sim, shared_to_sim)."""
import copy
import os
import sys

import numpy as np
import pytest
import yaml

pytest.importorskip('pinocchio')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from test_batch_link import HOME, FakeReceiver  # noqa: E402
from test_shared_link import ScriptedKeys  # noqa: E402

import shared_to_sim  # noqa: E402
from expert_to_sim import SimLink, build_stepper, run_episode  # noqa: E402
from learning.features import load_episode  # noqa: E402
from learning.shared_control import intervention_stats  # noqa: E402
from sim_errors.make_scenarios import DEFAULT_CFG, make_batch  # noqa: E402
from sim_errors.part_errors import save_scenario  # noqa: E402
from weld_cycle.driver import AutoInputs, make_cycle  # noqa: E402
from weld_cycle.faults import FaultPlan  # noqa: E402


def short_scenario(tmp_path, seed=2):
    with open(DEFAULT_CFG, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    name, scn = make_batch(cfg, {'clean': 1, 'single': 0, 'mixed': 0, 'hard': 0}, seed=seed)[0]
    scn = copy.deepcopy(scn)
    scn['geometry']['length'] = 0.05
    p = tmp_path / name
    save_scenario(scn, str(p))
    return str(p), scn


@pytest.fixture
def link_setup():
    rx = FakeReceiver(('127.0.0.1', 19880), ('127.0.0.1', 19881))
    rx.start()
    link = SimLink('127.0.0.1:19881', '127.0.0.1:19880', 6)
    stepper = build_stepper(os.path.join(HERE, 'follower_test_arm.yaml'), os.path.join(HERE, 'test_arm.urdf'))
    yield rx, link, stepper
    rx.stop = True
    rx.join(2)
    link.close()
    rx.sock.close()


@pytest.mark.parametrize('inject, expect, paused', [([], 'done', []), (['seam_lost@0.1:1.0'], 'done', ['seam_lost']),
                                                     (['estop@0.5'], 'fault:estop', [])])
def test_expert_full_cycle(tmp_path, link_setup, inject, expect, paused):
    rx, link, stepper = link_setup
    path, scn = short_scenario(tmp_path)
    box = {}

    def make_driver(m, e):
        box['drv'] = make_cycle(m, e, inputs=AutoInputs(0.5), faults=FaultPlan.from_specs(inject))
        return box['drv']
    # 이음매 50 mm, 단면은 토치 앞 30 mm라 s 0.4 뒤로는 원래 단면이 없음 → 분실 주입은 s 0.1
    rec, scn_out, result = run_episode(link, stepper, scn, path, home_q=HOME, reset_id=7, max_time=120,
                                       log=lambda *a, **kw: None, make_driver=make_driver, full_cycle=True)
    assert result == expect, box['drv'].summary()['transitions']
    rows = rec.arrays()
    phase = rows['phase'].astype(str)
    seq = [phase[0]] + [p for a, p in zip(phase[:-1], phase[1:]) if p != a]
    if expect == 'done':
        mid = ['paused', 'approach', 'arc_on', 'weld'] if paused else []
        assert seq == ['approach', 'arc_on', 'weld', *mid, 'crater', 'retract', 'idle']
        # 끝은 홈 자세 근처, 홈 ↔ 대기 위치는 관절 이동 (역기구학 없이 관절 목표)
        assert np.abs(rows['q_meas'][-1] - HOME).max() < 0.05
        stage = rows['cycle_stage'].astype(str)
        status = rows['status'].astype(str)
        assert (status[stage == 'home'] == 'joint').all() and (stage == 'home').sum() > 10
        assert (status[stage == 'weld'] != 'joint').all()
        # Isaac 기록 요약 (cycle_reach --isaac)
        import cycle_reach
        f = tmp_path / 'x_cycle.npz'
        rec.save(str(f), scn_out, result=result, cycle=box['drv'].summary())
        summ = cycle_reach.main(['--isaac', str(tmp_path), '--home-q=' + ','.join(str(v) for v in HOME)])
        assert summ[0]['result'] == 'done' and summ[0]['stages']['approach:home']['joint'] > 10
        assert summ[0]['end_q_err_rad'] < 0.05
    else:
        assert seq[-1] == 'fault'
    pause = [x['reason'] for x in box['drv'].summary()['transitions'] if x['dst'] == 'paused']
    assert pause == paused
    # 아크 명령은 아크 단계에서만
    arc = rows['arc_cmd'].astype(bool)
    assert not (arc & ~np.isin(phase, ['arc_on', 'weld', 'crater'])).any()
    # 용접 행의 시작 자세: 접근이 끝난 뒤 실측 토치가 시작 목표 가까이
    weld = np.flatnonzero(rows['arc_on'].astype(bool))
    assert len(weld) > 10
    d = np.linalg.norm(rows['T_meas'][weld[0], :3, 3] - rows['T_target'][weld[0], :3, 3])
    assert d < 2e-3


def test_shared_full_cycle(tmp_path, monkeypatch):
    path, _ = short_scenario(tmp_path)
    scn_dir = os.path.dirname(path)
    monkeypatch.setattr(shared_to_sim, 'Keys', ScriptedKeys)     # s(시작) 뒤 클러치 c, 몇 번 뒤 c·r
    rx = FakeReceiver(('127.0.0.1', 19892), ('127.0.0.1', 19893))
    rx.start()
    out = tmp_path / 'out'
    argv = ['--policy', 'rule', '--scenarios', scn_dir, '--split', 'all', '--out', str(out), '--mock',
            '--mock-amp', '0.1', '--follower-urdf', os.path.join(HERE, 'test_arm.urdf'),
            '--follower-config', os.path.join(HERE, 'follower_test_arm.yaml'), f'--home-q={",".join(map(str, HOME))}',
            '--send', '127.0.0.1:19892', '--listen', '127.0.0.1:19893', '--max-time', '120', '--full-cycle']
    try:
        assert shared_to_sim.main(argv) == 0
    finally:
        rx.stop = True
        rx.join(2)
        rx.sock.close()
    files = sorted(out.glob('*.npz'))
    assert len(files) == 1 and not files[0].name.endswith('.failed.npz'), files
    rec, _, meta = load_episode(str(files[0]))
    assert meta['runner'] == 'isaac_shared_cycle' and meta['cycle']['result'] == 'done'
    phase = rec['phase'].astype(str)
    assert phase[0] in ('idle', 'approach') and phase[-1] == 'idle' and 'crater' in phase   # s는 첫 주기에 눌림
    st = intervention_stats(rec)                       # 용접 행만 본다 (NaN 없음)
    assert np.isfinite(st['human_lateral_max']) and st['n_clutch'] >= 1
    assert (out / 'eval_isaac.json').is_file()
