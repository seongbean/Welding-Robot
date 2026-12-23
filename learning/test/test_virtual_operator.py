"""가상 작업자와 운동학 공유 실행기, 손목 카메라 보정 오차 옵션."""
import copy
import dataclasses
import json

import numpy as np
import pytest
import yaml

from learning.evaluate import AXES, RulePolicy, closed_loop
from learning.features import load_episode
from learning.shared_control import HumanCorrection, residual_frames
from learning.shared_kinematic import main as kin_main
from learning.shared_kinematic import run_episode
from learning.virtual_operator import STYLES, OperatorStyle, VirtualOperator, make_style
from sim_errors.make_scenarios import DEFAULT_CFG, make_batch
from sim_errors.make_scenarios import main as scn_main
from sim_errors.part_errors import PartErrorModel, cam_bias, family_cfg, save_scenario, set_cam_bias, zero_errors

BIAS = [0.0, 0.5, 1.0, 0.0]          # 첫 잔차 실험: 높이 0.5 mm, 작업각 1°


def scenario(family='fillet_t', length=0.06, clean=False, seed=3):
    with open(DEFAULT_CFG, encoding='utf-8') as f:
        cfg = family_cfg(yaml.safe_load(f), family)
    scn = copy.deepcopy(make_batch(cfg, {'clean': 0, 'single': 0, 'mixed': 1, 'hard': 0}, seed=seed)[0][1])
    if clean:
        epi = scn['episode']
        scn = zero_errors(scn)
        scn['episode'] = dict(epi, start_offset=[0.0] * 4, perturb=False)
    if family != 'pipe_girth':
        scn['geometry']['length'] = length
    return scn


def test_cam_bias_shifts_section_measurement():
    scn = scenario()
    ref = PartErrorModel(scn).section_fit(0.5, 0.2)
    set_cam_bias(scn, BIAS)
    assert np.allclose(cam_bias(scn), [0, 0.5e-3, np.radians(1.0), 0])
    meas = PartErrorModel(scn).section_fit(0.5, 0.2)
    assert np.allclose(meas - ref, [0, 0.5e-3, 0, np.radians(1.0), 0], atol=1e-12)   # 틈새는 그대로
    set_cam_bias(scn, [0, 0, 0, 0])
    assert 'cam_bias' not in scn['sensors'] and np.allclose(PartErrorModel(scn).section_fit(0.5, 0.2), ref)


def test_make_scenarios_cam_bias_option(tmp_path):
    scn_main(['--batch', '--counts', '0,0,2,0', '--cam-bias', '0,0.5,1,0', '--out', str(tmp_path)])
    files = sorted(tmp_path.glob('*.json'))
    assert len(files) == 2
    for f in files:
        b = json.loads(f.read_text(encoding='utf-8'))['sensors']['cam_bias']
        assert np.allclose(b, [0, 0.5e-3, np.radians(1.0), 0])


def test_styles():
    rng = np.random.default_rng(0)
    assert make_style('standard', rng) == STYLES['standard']
    r = make_style('random', rng)
    assert 0.2 <= r.deadband_mm <= 0.5 and 0.3 <= r.delay_s <= 1.0 and r.release in ('quick', 'hold')
    assert make_style('mix:eager,lazy', rng).name in ('eager', 'lazy')
    with pytest.raises(ValueError):
        make_style('nope', rng)


def test_operator_leader_pose_maps_back_through_human_correction():
    """작업자가 낸 리더 포즈를 HumanCorrection이 읽으면 작업자가 의도한 보정이 된다 (리더 베이스를 돌려 놓아도)."""
    hc = HumanCorrection(leader_to_seam_rpy=(0.0, 0.0, np.pi / 2))
    op = VirtualOperator(dataclasses.replace(STYLES['standard'], tremor_mm=0.0, tremor_deg=0.0), hc)
    T0 = op.leader_pose()
    op.q = np.array([10.0, -5.0, 4.0, -2.0])               # 리더 y 10 mm, z −5 mm, 4°, −2°
    hc.step(0.01, T0, True)
    c = hc.step(10.0, op.leader_pose(), True)
    assert np.allclose(c, [1.0, -0.5, 1.0, -0.5], atol=2e-3)


def test_operator_cancels_camera_bias():
    """깨끗한 모재 + 카메라 보정 오차: 경로 오차 보정 모델은 치우친 단면을 그대로 따라가고, 작업자가 그만큼 되돌린다."""
    scn = set_cam_bias(scenario(length=0.12, clean=True), BIAS)
    hc = HumanCorrection().config()
    quiet = dataclasses.replace(STYLES['standard'], tremor_mm=0.0, tremor_deg=0.0)
    rec, result, cfg = run_episode(RulePolicy('rule'), scn, hc, quiet, sensor_seed=1, op_seed=2)
    R = {k: np.array(v) for k, v in rec.rows.items()}
    assert result == 'done' and cfg['tremor_mm'] == 0.0
    t = R['t']
    err = R['op_err']
    early = t < 0.4
    assert err[early, 1].mean() == pytest.approx(0.5, abs=0.05) and err[early, 2].mean() == pytest.approx(1.0, abs=0.1)
    late = t > t[-1] - 5.0
    assert np.abs(err[late, 1]).max() < 0.3 and np.abs(err[late, 2]).max() < 0.7      # 감지 문턱 안으로
    assert R['human_c'][late, 1].mean() == pytest.approx(-0.5, abs=0.2)
    assert R['human_c'][late, 2].mean() == pytest.approx(-1.0, abs=0.5)
    assert not R['clutch'][late].any()                                               # 고친 뒤 놓고 유지
    fr = residual_frames(R)
    assert np.allclose(fr['label'][fr['t'] > t[-1] - 5.0].mean(axis=0)[1:3], R['human_c'][late].mean(axis=0)[1:3],
                       atol=1e-3)
    assert set(np.unique(R['op_state'])) <= {0, 1, 2, 3, 4}


def test_reset_habit_when_cause_passes():
    """원인이 지나 유지 오프셋이 오히려 어긋남을 만들면 cause 작업자는 초기화 버튼을 누른다."""
    hc = HumanCorrection()
    op = VirtualOperator(dataclasses.replace(STYLES['standard'], tremor_mm=0.0, tremor_deg=0.0), hc)
    held = np.array([0.0, -0.8, 0.0, 0.0])
    resets = []
    for k in range(200):
        ctx = {'t': k * 0.01, 'dt': 0.01, 'err': held, 'human_c': held, 'human_held': held}
        resets.append(op(ctx)[2])
    assert sum(resets) == 1 and not op.clutch
    never = VirtualOperator(dataclasses.replace(STYLES['eager'], tremor_mm=0.0, tremor_deg=0.0), hc)
    out = [never({'t': k * 0.01, 'dt': 0.01, 'err': held, 'human_c': held, 'human_held': held}) for k in range(200)]
    assert not any(o[2] for o in out) and never.clutch


def test_no_operator_matches_kinematic_closed_loop():
    scn = set_cam_bias(scenario(), BIAS)
    rec, result, _ = run_episode(RulePolicy('rule'), scn, HumanCorrection().config(), 'none', sensor_seed=5)
    R = {k: np.array(v) for k, v in rec.rows.items()}
    k = closed_loop(RulePolicy('rule'), scn, sensor_seed=5)
    from learning.policy_driver import episode_metrics
    m = episode_metrics(R, scn)
    assert result == 'done' and not R['clutch'].any()
    for n in AXES:
        assert m['cmd_' + n] == pytest.approx(k[n], rel=1e-6, abs=1e-9), n
    assert k['height'] > 0.4                 # 보정 오차가 남음 (규칙은 치우친 단면을 그대로 씀)


def test_cli_writes_episodes_and_summary(tmp_path):
    batch = tmp_path / 'batch'
    batch.mkdir()
    for fam in ('fillet_t', 'butt_v'):
        scn = scenario(fam, length=0.04)
        scn['episode']['split'] = 'train'
        save_scenario(scn, str(batch / f'{fam}.json'))
    out = tmp_path / 'out'
    kin_main(['--policy', 'rule', '--scenarios', str(batch), '--cam-bias', '0,0.5,1,0', '--out', str(out),
              '--jobs', '2'])
    eps = sorted(out.glob('*.npz'))
    assert [p.name for p in eps] == ['butt_v.npz', 'fillet_t.npz']
    rows, scn, meta = load_episode(str(eps[0]))
    assert meta['runner'] == 'kinematic_shared' and meta['operator']['name'] == 'standard'
    assert np.allclose(meta['cam_bias'], [0, 0.5e-3, np.radians(1.0), 0]) and 'cam_bias' in scn['sensors']
    for k in ('shared_c', 'residual_event', 'op_err', 'op_state', 'human_c', 'obs'):
        assert k in rows
    res = json.loads((out / 'eval_shared.json').read_text(encoding='utf-8'))
    assert res['n'] == 2 and 'fam_butt_v' in res['groups'] and 'n_clutch' in res['groups']['all']
    assert json.loads((out / 'interventions.json').read_text(encoding='utf-8'))['n'] == 2
    mtime = eps[0].stat().st_mtime
    kin_main(['--policy', 'rule', '--scenarios', str(batch), '--out', str(out)])      # 있는 것은 건너뜀
    assert eps[0].stat().st_mtime == mtime
    kin_main(['--report-only', '--out', str(out)])


def test_operator_style_validation():
    with pytest.raises(ValueError):
        OperatorStyle(release='sometimes')
