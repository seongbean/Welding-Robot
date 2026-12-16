"""--seam-path가 운동학 실행기(평가, 공유 제어, 전체 사이클) 명령줄에서 시나리오 사본까지 이어지는지. 기본은 예전 그대로."""
import copy
import json

import numpy as np
import pytest
import yaml

from learning.features import load_episode
from seam_path.synth import load_camera_cfg
from sim_errors.make_scenarios import DEFAULT_CFG, make_batch
from sim_errors.part_errors import save_scenario


@pytest.fixture(scope='module')
def setup(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('runners')
    c = load_camera_cfg()
    c['camera'].update(width=480, height=270)
    cam = tmp / 'cam.yaml'
    cam.write_text(yaml.safe_dump(c), encoding='utf-8')
    with open(DEFAULT_CFG, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    batch = tmp / 'batch'
    batch.mkdir()
    for name, scn in make_batch(cfg, {'clean': 0, 'single': 0, 'mixed': 1, 'hard': 0}, seed=3):
        scn = copy.deepcopy(scn)
        scn['geometry']['length'] = 0.06
        scn['episode']['split'] = 'test'
        save_scenario(scn, str(batch / name))
    return tmp, batch, cam


def test_shared_kinematic(setup):
    from learning.shared_kinematic import main
    tmp, batch, cam = setup
    out0, out1 = tmp / 'shared0', tmp / 'shared1'
    main(['--policy', 'rule', '--scenarios', str(batch), '--split', 'test', '--operator', 'none', '--out', str(out0)])
    main(['--policy', 'rule', '--scenarios', str(batch), '--split', 'test', '--operator', 'none', '--out', str(out1),
          '--seam-path', 'synth-clean', '--seam-camera-cfg', str(cam)])
    (p0,), (p1,) = sorted(out0.glob('*.npz')), sorted(out1.glob('*.npz'))
    _, s0, _ = load_episode(str(p0))
    r1, s1, _ = load_episode(str(p1))
    assert 'seam_path' not in s0
    assert s1['seam_path']['mode'] == 'synth-clean' and s1['seam_path']['scenario_icp'] == s0['icp']
    assert s1['icp'] != s0['icp']


def test_cycle_kinematic(setup):
    from weld_cycle.run_kinematic import main
    tmp, batch, cam = setup
    out = tmp / 'cycle'
    assert main(['--scenarios', str(batch), '--weld', 'rule', '--out', str(out), '--seam-path', 'synth-clean',
                 '--seam-camera-cfg', str(cam)]) == 0
    rep = json.loads((out / 'cycle_report.json').read_text(encoding='utf-8'))
    assert rep['results'] == {'done': 1} and rep['seam_path']['mode'] == 'synth-clean'
    (p,) = sorted(out.glob('*.npz'))
    _, scn, _ = load_episode(str(p))
    assert scn['seam_path']['metrics']['lateral'] < 1.0


def test_evaluate_cli_writes_separate_file(setup, tmp_path, monkeypatch):
    """learning.evaluate --seam-path: 결과는 eval_seam_<모드>.json (eval.json을 덮지 않음), 경로 잔차 요약이 붙는다."""
    from common import paths
    from learning import evaluate as ev
    from learning.to_lerobot import main as to_lerobot
    from sim_errors.episode import run_kinematic
    from sim_errors.part_errors import load_scenario
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path / 'outputs'))
    _, batch, cam = setup
    eps = tmp_path / 'eps'
    eps.mkdir()
    for p in batch.glob('*.json'):
        scn = load_scenario(str(p))
        run_kinematic(scn).save(str(eps / (p.stem + '.npz')), scn)
    data = tmp_path / 'data'
    to_lerobot([str(eps), '--out', str(data), '--no-lerobot'])
    rd = tmp_path / 'runs'
    ev.main(['rule', '--data', str(data), '--episodes', str(eps), '--rule-dir', str(rd)])
    ev.main(['rule', '--data', str(data), '--episodes', str(eps), '--rule-dir', str(rd), '--seam-path', 'synth-clean',
             '--seam-camera-cfg', str(cam)])
    a = json.loads((rd / 'rule' / 'eval.json').read_text(encoding='utf-8'))
    b = json.loads((rd / 'rule' / 'eval_seam_synth-clean.json').read_text(encoding='utf-8'))
    assert 'seam_path' not in a and b['seam_path']['mode'] == 'synth-clean'
    assert set(b['seam_path_residual']) == {'fillet_t'}
    assert all('seam_path' in r for r in b['closed_loop_episodes'])
    assert np.isfinite(b['closed_loop']['all']['lateral'])
