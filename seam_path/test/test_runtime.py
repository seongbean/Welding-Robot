"""seam_path.runtime: 실행기가 추정 경로를 이음매 경로 모듈에서 받는다. 빠르게 돌도록 저해상도 카메라를 쓴다."""
import copy
import json
import math

import numpy as np
import pytest
import yaml

from seam_path import fill_icp, runtime
from seam_path.io import save_capture
from seam_path.synth import PART_CFG, load_camera_cfg, synth_capture
from sim_errors.part_errors import PartErrorModel, family_cfg, make_T, rpy_to_R, sample_scenario, zero_errors

MM, DEG = 1e-3, math.pi / 180


@pytest.fixture(scope='module')
def part_cfg():
    with open(PART_CFG, encoding='utf-8') as f:
        return yaml.safe_load(f)


@pytest.fixture(scope='module')
def cam_path(tmp_path_factory):
    """저해상도, 노이즈는 config 그대로 (합성 노이즈 난수까지 fill_icp와 맞는지 본다)."""
    c = load_camera_cfg()
    c['camera'].update(width=640, height=360)
    p = tmp_path_factory.mktemp('cam') / 'cam.yaml'
    p.write_text(yaml.safe_dump(c), encoding='utf-8')
    return p


def _moved(scn: dict) -> dict:
    """실행기의 자동 배치처럼 명목 배치를 옮긴 사본."""
    s = copy.deepcopy(scn)
    s['T_nominal'] = (make_T(rpy_to_R([0.0, 0.0, 1.2]), [0.55, -0.1, 0.2]) @ np.asarray(scn['T_nominal'])).tolist()
    return s


def test_scenario_mode_is_noop(part_cfg):
    scn = sample_scenario(family_cfg(part_cfg, 'fillet_t'), np.random.default_rng(0), seed=0)
    m = PartErrorModel(copy.deepcopy(scn))
    T0 = m.T_est.copy()
    assert runtime.SeamPathSource('scenario').apply(m, 'x') is None
    assert np.array_equal(m.T_est, T0) and m.scn == scn
    with pytest.raises(ValueError):
        runtime.SeamPathSource('nope')


@pytest.mark.parametrize('family', ['fillet_corner', 'pipe_girth'])
def test_synth_matches_fill_icp_after_placement(part_cfg, cam_path, family):
    """synth 모드 = fill_icp를 실행 때 다시 계산한 것: 같은 (seed, 이름)이면 배치를 옮겨도 같은 잔차·같은 추정 경로."""
    scn = sample_scenario(family_cfg(part_cfg, family), np.random.default_rng(4), seed=4)
    name = f'{family}_hard_0004'
    filled, _ = fill_icp.fill_one(scn, part_cfg, load_camera_cfg(cam_path),
                                  np.random.default_rng([0, __import__('zlib').crc32(name.encode())]))
    src = runtime.SeamPathSource('synth', camera_cfg=cam_path)
    m = PartErrorModel(_moved(scn))
    info = src.apply(m, name)
    assert np.allclose(m.scn['icp']['xyz'], filled['icp']['xyz'], atol=2e-6)
    assert np.allclose(m.scn['icp']['rotvec'], filled['icp']['rotvec'], atol=2e-5)
    # 추정 경로는 T_place · 잔차: 같은 배치로 옮긴 fill 시나리오의 경로와 같다
    mf = PartErrorModel(_moved(filled))
    s = np.linspace(0, 1, 11)
    assert np.abs(m.seam_est(s)[0] - mf.seam_est(s)[0]).max() < 0.01 * MM
    assert info['scenario_icp'] == scn['icp'] and m.scn['seam_path']['mode'] == 'synth'
    for k in ('lateral', 'height', 'work', 'travel'):
        assert abs(info['metrics'][k] - filled['icp_fill']['metrics'][k]) < 0.01
    # 한 번 더 적용해도 원래 시나리오 잔차를 기억한다
    src.apply(m, name)
    assert m.scn['seam_path']['scenario_icp'] == scn['icp']


def test_synth_clean_recovers_rigid_placement(part_cfg, cam_path):
    """형상 오차가 없으면 깨끗한 점군 ICP가 실제 배치를 되찾아 추정 경로 = 실제 경로 (시나리오 icp 잔차는 버려짐)."""
    scn = sample_scenario(family_cfg(part_cfg, 'butt_v'), np.random.default_rng(3), seed=3)
    place, icp0 = scn['place'], copy.deepcopy(scn['icp'])
    scn = zero_errors(scn)
    scn['place'], scn['icp'] = place, icp0
    scn['shape']['gap0'] = scn['shape']['gap1'] = 0.002
    m = PartErrorModel(_moved(scn))
    before = m.label(0.5, 0.0)['e']
    info = runtime.SeamPathSource('synth-clean', camera_cfg=cam_path).apply(m, 'b')
    e = m.label(0.5, 0.0)['e']
    assert np.abs(before[1:]).max() > 0.2 * MM               # 뽑았던 icp 잔차는 컸다
    assert np.abs(e).max() < 0.1 * MM and info['metrics']['lateral'] < 0.1
    assert info['gap_mm'] == pytest.approx(2.0, abs=0.3)    # 맞대기 틈새도 잰다 (기록만)


def test_capture_file_from_other_placement(tmp_path, part_cfg, cam_path):
    """capture 모드(운동학): 이름으로 캡처 파일을 찾고, 다른 배치에서 찍은 캡처여도 모재 좌표계 잔차로 옮겨 쓴다.
    손목 기록 폴더는 무시한다."""
    scn = sample_scenario(family_cfg(part_cfg, 'fillet_t'), np.random.default_rng(5), seed=5)
    name = 'tee_mixed_0005'
    cap = synth_capture(scn, np.random.default_rng(1), load_camera_cfg(cam_path), clean=True)
    save_capture(tmp_path / 'depth' / 'fixed' / f'{name}_r77.npz', **cap)
    save_capture(tmp_path / 'depth' / 'wrist' / f'{name}_r99.npz', **cap)       # 손목 폴더는 고르지 않음
    src = runtime.SeamPathSource('capture', captures=tmp_path / 'depth')
    assert src.find_capture(name).endswith(f'{name}_r77.npz')
    m = PartErrorModel(_moved(scn))
    info = src.apply(m, name)
    ref = PartErrorModel(copy.deepcopy(scn))
    runtime.SeamPathSource('synth-clean', camera_cfg=cam_path).apply(ref, name)
    assert np.allclose(m.scn['icp']['xyz'], ref.scn['icp']['xyz'], atol=1e-5)
    assert info['capture'].endswith('_r77.npz') and info['seed'] is None
    with pytest.raises(FileNotFoundError):
        src.apply(PartErrorModel(copy.deepcopy(scn)), 'other_0000')
    bad = copy.deepcopy(scn)
    bad['geometry']['length'] += 0.01
    with pytest.raises(ValueError):
        src.apply(PartErrorModel(bad), name)


def test_closed_loop_uses_module_path(part_cfg, cam_path):
    """운동학 평가: 보정 0 기준선 오차가 이음매 경로 모듈 잔차로 바뀌고, 행에 경로 요약이 붙는다."""
    from learning.evaluate import RulePolicy, closed_loop
    scn = sample_scenario(family_cfg(part_cfg, 'fillet_t'), np.random.default_rng(6), seed=6)
    place = scn['place']
    scn = zero_errors(scn)
    scn['place'] = place
    scn['icp'] = {'xyz': [0.0, 2 * MM, 0.0], 'rotvec': [0.0, 0.0, 0.0]}
    scn['geometry']['length'] = 0.06
    scn.setdefault('episode', {})['mode'] = 'straight'
    a = closed_loop(RulePolicy(), copy.deepcopy(scn), sensor_seed=1)
    b = closed_loop(RulePolicy(), copy.deepcopy(scn), sensor_seed=1,
                    seam=runtime.SeamPathSource('synth-clean', camera_cfg=cam_path), name='t')
    assert a['lateral_base'] > 1.0 and 'seam_path' not in a       # 시나리오 icp 2 mm (이음매 좌표계에서 2·cos45°)
    assert b['lateral_base'] < 0.2 and b['seam_path']['mode'] == 'synth-clean'
    s = runtime.summarize([('fillet_t', b['seam_path'])])
    assert s['fillet_t']['n'] == 1 and s['fillet_t']['lateral']['max'] < 0.2


def test_from_args():
    import argparse
    ap = argparse.ArgumentParser()
    runtime.add_args(ap, isaac=True)
    ap.add_argument('--exp')
    assert runtime.from_args(ap.parse_args([])) is None
    src = runtime.from_args(ap.parse_args(['--seam-path', 'capture', '--exp', '20261217-x']))
    assert src.captures.replace('\\', '/').endswith('experiments/20261217-x/depth') and src.wait == 60.0
    with pytest.raises(SystemExit):
        runtime.from_args(ap.parse_args(['--seam-path', 'capture']))
    json.dumps(runtime.SeamPathSource('synth').config())
