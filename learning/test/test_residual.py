"""잔차 모델 학습·실행기·비교 실험 (learning/residual_*.py, train_residual.py)."""
import json
import os

import numpy as np
import pytest

torch = pytest.importorskip('torch')

from learning.evaluate import RulePolicy  # noqa: E402
from learning.features import OBS_NAMES, load_episode  # noqa: E402
from learning.residual_experiment import main as exp_main  # noqa: E402
from learning.residual_nets import DEFAULT_H, DEFAULT_OBS_STEPS, MODELS, build  # noqa: E402
from learning.residual_policy import ResidualPolicy, replay, residual_stats  # noqa: E402
from learning.shared_control import HumanCorrection  # noqa: E402
from learning.shared_kinematic import main as kin_main  # noqa: E402
from learning.shared_kinematic import random_bias, run_episode  # noqa: E402
from learning.test.test_virtual_operator import BIAS, scenario  # noqa: E402
from learning.train_residual import OBS_NAMES_RES, spread_order  # noqa: E402
from learning.train_residual import main as train_main  # noqa: E402
from sim_errors.part_errors import save_scenario, set_cam_bias  # noqa: E402


def make_ckpt(path, model, bias=(0.0, 0.0, 0.0, 0.0)):
    """학습 없이 무작위 가중치 체크포인트 (출력층 편향으로 정해진 값을 내게 할 수 있음)."""
    cfg = {'model': model, 'H': DEFAULT_H[model], 'n_obs': DEFAULT_OBS_STEPS[model], 'n_exec': 4,
           'obs_names': OBS_NAMES_RES, 'limit': [5.0, 5.0, 10.0, 10.0], 'fps': 10}
    torch.manual_seed(0)
    net = build(cfg)
    if model in ('mlp', 'chunk_mlp'):
        with torch.no_grad():
            net.head.weight.mul_(0.01)
            net.head.bias.copy_(torch.as_tensor(np.tile(np.arctanh(np.asarray(bias) / [5, 5, 10, 10]), cfg['H'])))
            net.gate.bias.fill_(5.0)
    torch.save({'cfg': cfg, 'state': net.state_dict(), 'mu': [0.0] * 61, 'sd': [1.0] * 61}, path)
    return path


def test_spread_order_balanced_and_nested():
    items = [(f'{f}_{k}_{i}', f, k) for f in ('a', 'b') for k, n in (('clean', 2), ('mixed', 8)) for i in range(n)]
    order = spread_order(items)
    assert sorted(order) == sorted(i[0] for i in items)
    first = order[:10]
    assert sum(n.startswith('a_') for n in first) == 5
    assert sum('_clean_' in n for n in first) == 2       # 강도 비율 2:8 유지
    assert spread_order(list(reversed(items))) == order


@pytest.mark.parametrize('model', MODELS)
def test_residual_policy_runs_and_resets(tmp_path, model):
    pol = ResidualPolicy(make_ckpt(str(tmp_path / 'r.pt'), model), gate=False, samples=4, ddim_steps=3)
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(12, len(OBS_NAMES))).astype(np.float32)
    outs = [pol(o, np.zeros(4)) for o in obs]
    assert all(o['c'].shape == (4,) and np.all(np.abs(o['pre']) <= np.array([5, 5, 10, 10]) + 1e-9) for o in outs)
    assert np.isfinite(outs[-1]['gate'])
    assert np.isnan(outs[0]['spread']).all() != (model == 'diffusion')
    pol.reset()
    again = [pol(o, np.zeros(4)) for o in obs]
    assert np.allclose([o['c'] for o in outs], [o['c'] for o in again])     # 같은 시드면 같은 출력
    assert len(pol.timings) == 24


def test_gate_hysteresis_and_ramp(tmp_path):
    pol = ResidualPolicy(make_ckpt(str(tmp_path / 'r.pt'), 'mlp', bias=(0, -0.5, -1.0, 0)))
    obs = np.zeros(len(OBS_NAMES), np.float32)
    c = [pol(obs, np.zeros(4))['c'] for _ in range(15)]
    assert np.allclose(c[0], [0, -0.05, -0.1, 0], atol=5e-3)          # 1초 램프의 첫 주기
    assert np.allclose(c[-1], [0, -0.5, -1.0, 0], atol=5e-3)
    pol.p = 0.0
    pol.gate_on = 2.0                                                  # 다음 주기에 게이트 0.99 < 2 → 그대로 켜짐 (히스테리시스)
    assert np.allclose(pol(obs, np.zeros(4))['c'], [0, -0.5, -1.0, 0], atol=5e-3)


def test_replay_matches_closed_loop_without_operator(tmp_path):
    scn = set_cam_bias(scenario('fillet_t', length=0.03), BIAS)
    human = HumanCorrection().config()
    ck = make_ckpt(str(tmp_path / 'r.pt'), 'chunk_mlp', bias=(0.1, -0.4, -0.8, 0.2))
    rec0, res0, _ = run_episode(RulePolicy('rule'), scn, human, operator='none', sensor_seed=5)
    rec1, res1, _ = run_episode(RulePolicy('rule'), scn, human, operator='none', sensor_seed=5,
                                residual=ResidualPolicy(ck))
    rows0 = {k: np.array(v) for k, v in rec0.rows.items()}
    rows1 = {k: np.array(v) for k, v in rec1.rows.items()}
    assert res0 == res1 == 'done'
    assert np.abs(rows1['residual_c']).max() > 0.3
    rep = replay(rows0, ResidualPolicy(ck), human)
    assert np.allclose(rep['policy_c'], rows1['policy_c'], atol=1e-9)
    assert np.allclose(rep['shared_c'], rows1['shared_c'], atol=1e-9)
    st = residual_stats(rows1, scn)
    assert 0 < st['res_active_frac'] <= 1 and st['res_mean_height'] < -0.2
    rows_op = dict(rows0, human_c=rows0['human_c'] + 1.0)
    with pytest.raises(ValueError):
        replay(rows_op, ResidualPolicy(ck), human)


def test_random_bias_fixed_per_name():
    a = random_bias('x', 0, [0.5, 0.5, 1, 1])
    assert np.allclose(a, random_bias('x', 0, [0.5, 0.5, 1, 1]))
    assert not np.allclose(a, random_bias('y', 0, [0.5, 0.5, 1, 1]))
    assert np.all(np.abs(a) <= [0.5, 0.5, 1, 1])


def write_batch(folder, n_per_split=2):
    folder.mkdir()
    for split in ('train', 'val', 'test'):
        for i in range(n_per_split):
            fam = ('fillet_t', 'butt_v')[i % 2]
            scn = scenario(fam, length=0.03, seed=10 + i + 5 * len(split))
            scn['episode']['split'] = split
            save_scenario(scn, str(folder / f'{split}_{fam}_{i}.json'))


def test_train_and_experiment_pipeline(tmp_path, monkeypatch):
    """작은 묶음으로 데이터 → 네 모델 학습(몇 단계) → 재계산·닫힌 루프 평가 → 보고서."""
    monkeypatch.setenv('WELD_OUTPUTS', str(tmp_path / 'outputs'))     # 하위 프로세스에도 전해짐
    X = tmp_path / 'outputs' / 'experiments' / '20990101-res'
    X.mkdir(parents=True)
    write_batch(X / 'batch')
    exp_main(['--exp', '20990101-res', '--policy', 'rule', '--base-tag', '', '--train-pick', '1', '--val-pick', '1',
              '--test-pick', '1', '--sizes', '2', '--seeds', '0', '--op-sizes', '2', '--judge-sizes', '2',
              '--op-residual-off', '0,3', '--latency-device', 'cpu', '--latency-calls', '12', '--latency-warmup', '2',
              '--latency-period', '0.01', '--unseen-bias', '0,0.3,-0.7,0',
              '--jobs', '1', '--steps-scale', '0.002'])
    assert (X / 'runs' / 'diffusion_n2_s0' / 'residual.pt').exists()
    log = json.loads((X / 'runs' / 'act_n2_s0' / 'train_log.json').read_text(encoding='utf-8'))
    assert log['offline']['n_frames'] > 0 and 'p99_ms' in log['offline']['timing']
    rep = json.loads((X / 'runs' / 'mlp_n2_s0' / 'replay_test_B.json').read_text(encoding='utf-8'))
    assert rep['n'] == 2 and 'res_harm_frac' in rep['groups']['all']
    assert (X / 'runs' / 'chunk_mlp_n2_s0' / 'test_A_op' / 'eval_shared.json').exists()
    _, _, meta0 = load_episode(str(next((X / 'runs' / 'act_n2_s0' / 'test_A_op').glob('*.npz'))))
    assert meta0['residual_off_s'] == 0 and meta0['residual']['model'] == 'act'     # 기본: 초기화는 사람 몫만
    _, _, meta3 = load_episode(str(next((X / 'runs' / 'act_n2_s0' / 'test_A_op_off3').glob('*.npz'))))
    assert meta3['residual_off_s'] == 3
    summary = json.loads((X / 'residual_summary.json').read_text(encoding='utf-8'))
    assert 'diffusion_n2' in summary['verdict']
    lat = json.loads((X / 'runs' / 'diffusion_n2_s0' / 'latency_cpu.json').read_text(encoding='utf-8'))
    assert lat['n'] == 12 and lat['device'] == 'cpu' and lat['p99_ms'] > 0
    assert summary['verdict']['diffusion_n2']['p99_ms'] == lat['p99_ms']
    text = (X / 'report.md').read_text(encoding='utf-8')
    assert 'R4 Diffusion' in text and '시험 B' in text and '제어 장치 추론 시간' in text
    # 학습에 안 쓴 치우침: R0 기록에 그 값, 모든 모델 재계산, 작업자 닫힌 루프, 보고서 표
    tag = 'U_0_0.3_-0.7_0'
    _, _, mu = load_episode(str(next((X / 'runs' / 'R0' / f'test_{tag}').glob('*.npz'))))
    assert np.allclose(mu['cam_bias'], [0, 0.3e-3, np.radians(-0.7), 0])
    assert (X / 'runs' / 'act_n2_s0' / f'replay_test_{tag}.json').exists()
    assert (X / 'runs' / 'act_n2_s0' / f'test_{tag}_op' / 'eval_shared.json').exists()
    assert (X / 'runs' / 'R0' / f'test_{tag}_op' / 'eval_shared.json').exists()
    assert '학습에 안 쓴 고정 치우침' in text and summary['runs']['act_n2_s0'][f'test_{tag}']
    # Isaac 렌더 중 잰 추론 시간(이름표)이 있으면 판단에 그 값을 먼저 씀
    exp_main(['--exp', '20990101-res', '--stage', 'latency,report', '--sizes', '2', '--seeds', '0', '--op-sizes', '2',
              '--judge-sizes', '2', '--models', 'diffusion', '--latency-device', 'cpu', '--latency-calls', '8',
              '--latency-warmup', '1', '--latency-period', '0', '--latency-label', 'isaac', '--unseen-bias', ''])
    lat_i = json.loads((X / 'runs' / 'diffusion_n2_s0' / 'latency_cpu_isaac.json').read_text(encoding='utf-8'))
    assert lat_i['label'] == 'isaac' and lat_i['n'] == 8
    summary = json.loads((X / 'residual_summary.json').read_text(encoding='utf-8'))
    assert list(summary['runs']['diffusion_n2_s0']['latency'])[0] == 'cpu_isaac'
    assert summary['runs']['diffusion_n2_s0'].get(f'test_{tag}')     # --unseen-bias ''여도 이미 돈 묶음은 보고서에 실림
    assert '학습에 안 쓴 고정 치우침' in (X / 'report.md').read_text(encoding='utf-8')
    _, scn, meta = load_episode(str(next((X / 'runs' / 'R0' / 'test_B').glob('*.npz'))))
    assert not np.allclose(meta['cam_bias'], [0, 0.5e-3, np.radians(1.0), 0])     # 에피소드별 치우침이 더해짐
    # 이미 있는 결과는 건너뜀
    mt = os.path.getmtime(X / 'runs' / 'mlp_n2_s0' / 'residual.pt')
    train_main([str(X / 'episodes' / 'train_standard'), '--model', 'mlp', '--max-train', '2',
                '--out', str(X / 'runs' / 'mlp_n2_s0')])
    assert os.path.getmtime(X / 'runs' / 'mlp_n2_s0' / 'residual.pt') == mt
    kin_main(['--report-only', '--out', str(X / 'runs' / 'chunk_mlp_n2_s0' / 'test_A_op')])
