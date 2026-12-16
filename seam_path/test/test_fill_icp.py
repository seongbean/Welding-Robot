"""seam_path.fill_icp: 시나리오 ICP 잔차를 합성 점군 ICP로 채우기. 빠르게 돌도록 저해상도 카메라를 쓴다."""
import copy
import json
import math

import numpy as np
import pytest
import yaml

from seam_path import fill_icp
from seam_path.cad import default_cad_gap
from seam_path.synth import PART_CFG, load_camera_cfg
from sim_errors.make_scenarios import make_batch
from sim_errors.part_errors import (PartErrorModel, family_cfg, load_scenario, sample_scenario, save_scenario,
                                    zero_errors)

MM, DEG = 1e-3, math.pi / 180


@pytest.fixture(scope='module')
def part_cfg():
    with open(PART_CFG, encoding='utf-8') as f:
        return yaml.safe_load(f)


@pytest.fixture(scope='module')
def cam_cfg():
    c = load_camera_cfg()
    c['camera'].update(width=640, height=360)
    c['noise'] = {'sigma_mm': 0.0, 'dropout': 0.0, 'specular_blobs': [0, 0], 'occluders': [0, 0],
                  'flying_pixel': 0.0, 'grazing_deg': 85}
    return c


def test_fill_rigid_only_gives_small_residual(part_cfg, cam_cfg):
    """형상 오차가 없으면 ICP가 실제 자세를 되찾으므로 채운 잔차가 작다. 뽑았던 값은 icp_fill.sampled에 남는다."""
    scn = sample_scenario(family_cfg(part_cfg, 'fillet_t'), np.random.default_rng(3), seed=3)
    place, icp0 = scn['place'], copy.deepcopy(scn['icp'])
    scn = zero_errors(scn)
    scn['place'], scn['icp'] = place, icp0
    new, cap = fill_icp.fill_one(scn, part_cfg, cam_cfg, np.random.default_rng(0))
    assert np.linalg.norm(new['icp']['xyz']) < 0.1 * MM
    assert np.linalg.norm(new['icp']['rotvec']) < 0.02 * DEG
    f = new['icp_fill']
    assert f['source'] == 'seam_path.fill_icp' and f['sampled'] == icp0
    assert f['metrics']['lateral'] < 0.1 and f['metrics_sampled']['lateral'] > f['metrics']['lateral']
    assert scn['icp'] == icp0                                  # 원본은 그대로
    # 추정 경로 = T_place · 채운 잔차: PartErrorModel이 그대로 읽는다
    m = PartErrorModel(json.loads(json.dumps(new)))
    assert np.abs(m.T_est - m.T_place).max() < 0.2 * MM
    assert cap['T_place'].shape == (4, 4)


def test_fill_corner_follows_web_square(part_cfg, cam_cfg):
    """코너 필릿 웹 직각도는 강체 ICP가 이음매 축 둘레 회전으로 흡수한다: 부호가 바뀌면 잔차 회전 부호도 바뀐다."""
    base = zero_errors(sample_scenario(family_cfg(part_cfg, 'fillet_corner'), np.random.default_rng(1), seed=1))
    rx = []
    for ws in (-2.0, 2.0):
        s = copy.deepcopy(base)
        s['shape']['web_square'] = ws * DEG
        new, _ = fill_icp.fill_one(s, part_cfg, cam_cfg, np.random.default_rng(0))
        rx.append(new['icp']['rotvec'][0])
        assert new['icp_fill']['metrics']['work'] > 0.2         # 학습 분포에 없던 상관된 작업각 잔차
    assert rx[0] * rx[1] < 0


def test_refill_starts_from_sampled(part_cfg, cam_cfg):
    scn = sample_scenario(family_cfg(part_cfg, 'butt_v'), np.random.default_rng(2), seed=2)
    scn['shape']['gap0'] = scn['shape']['gap1'] = default_cad_gap(part_cfg, 'butt_v')
    a, _ = fill_icp.fill_one(scn, part_cfg, cam_cfg, np.random.default_rng(0))
    b, _ = fill_icp.fill_one(a, part_cfg, cam_cfg, np.random.default_rng(0))
    assert b['icp_fill']['sampled'] == scn['icp']
    assert np.allclose(a['icp']['xyz'], b['icp']['xyz'])


def test_cli_fills_mixed_hard_only(tmp_path, monkeypatch, part_cfg, cam_cfg):
    """기본은 혼합·가혹만 채우고 깨끗함·단독은 그대로. --out이면 원래 폴더는 안 바뀐다. 다시 돌리면 건너뛴다."""
    from common import paths
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path / 'outputs'))
    cfg = family_cfg(part_cfg, 'fillet_t')
    batch = make_batch(cfg, {'clean': 1, 'single': 1, 'mixed': 2, 'hard': 1}, seed=0)
    src = tmp_path / 'batch'
    src.mkdir()
    for name, scn in batch:
        save_scenario(scn, str(src / name))
    cam = tmp_path / 'cam.yaml'
    cam.write_text(yaml.safe_dump(cam_cfg), encoding='utf-8')
    out = tmp_path / 'filled'
    args = ['--scenarios', str(src), '--out', str(out), '--camera-cfg', str(cam), '--stride', '2',
            '--keep-sampled', str(tmp_path / 'sampled')]
    fill_icp.main(args)
    filled = {p.name: load_scenario(str(p)) for p in out.glob('*.json')}
    assert set(filled) == {n for n, _ in batch}
    for name, scn in filled.items():
        kind = scn['episode']['kind']
        assert ('icp_fill' in scn) == (kind in ('mixed', 'hard')), name
        orig = load_scenario(str(src / name))
        assert 'icp_fill' not in orig
        if 'icp_fill' in scn:
            assert scn['icp_fill']['sampled'] == orig['icp']
        else:
            assert scn == orig
    assert not (out / 'fill_report.json').exists()               # 시나리오 폴더에는 시나리오만
    rep = json.loads((paths.scratch_dir('icp') / 'fill_report.json').read_text(encoding='utf-8'))
    assert rep['meta']['filled'] == 3 and rep['families']['fillet_t']['n'] == 3
    kept = {p.name: load_scenario(str(p)) for p in (tmp_path / 'sampled').glob('*.json')}
    assert set(kept) == {n for n, s in batch if s['episode']['split'] == 'test'}
    assert all('icp_fill' not in s for s in kept.values())
    before = {n: s['icp'] for n, s in filled.items()}
    fill_icp.main(['--scenarios', str(out), '--camera-cfg', str(cam), '--seed', '5'])   # 제자리, 이미 채움 → 건너뜀
    after = {p.name: load_scenario(str(p))['icp'] for p in out.glob('*.json')}
    assert after == before


def test_cli_split_copies_only_that_split(tmp_path, monkeypatch, part_cfg, cam_cfg):
    from common import paths
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path / 'outputs'))
    batch = make_batch(family_cfg(part_cfg, 'fillet_t'), {'clean': 0, 'single': 0, 'mixed': 5, 'hard': 1}, seed=0)
    src = tmp_path / 'batch'
    src.mkdir()
    for name, scn in batch:
        save_scenario(scn, str(src / name))
    cam = tmp_path / 'cam.yaml'
    cam.write_text(yaml.safe_dump(cam_cfg), encoding='utf-8')
    out = tmp_path / 'test_only'
    fill_icp.main(['--scenarios', str(src), '--out', str(out), '--split', 'test', '--camera-cfg', str(cam), '--stride', '2'])
    want = {n for n, s in batch if s['episode']['split'] == 'test'}
    assert want and {p.name for p in out.glob('*.json')} == want
    assert all('icp_fill' in load_scenario(str(out / n)) for n in want)
    with pytest.raises(SystemExit):              # 제자리 + --split은 막는다
        fill_icp.main(['--scenarios', str(src), '--split', 'test'])
