"""replay_paths: 리더 없이(--operator none) 경로 오차 보정 모델 + 잔차로 돈 공유 제어 기록을 재생 경로로 바꾼다."""
import copy
import os

import numpy as np
import pytest
import yaml

pytest.importorskip('pinocchio')
from test_batch_link import FakeReceiver  # noqa: E402

import shared_to_sim  # noqa: E402
from learning.features import load_episode  # noqa: E402
from replay_paths import CURVES, episode_paths, seam_lines, timeline, value_table  # noqa: E402
from sim_errors.make_scenarios import DEFAULT_CFG, make_batch  # noqa: E402
from sim_errors.part_errors import MM, PartErrorModel, save_scenario  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
HOME = '-0.02,-1.557,2.039,-2.053,-1.571,-1.591'


@pytest.fixture(scope='module')
def shared_record(tmp_path_factory):
    tmp_path = tmp_path_factory.mktemp('replay')
    with open(DEFAULT_CFG, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    scn_dir = tmp_path / 'batch'
    scn_dir.mkdir()
    name, scn = make_batch(cfg, {'clean': 0, 'single': 0, 'mixed': 1, 'hard': 0}, seed=3)[0]
    scn = copy.deepcopy(scn)
    scn['geometry']['length'] = 0.05
    save_scenario(scn, str(scn_dir / name))

    class FakeResidual:
        """늘 좌우 +0.3, 높이 −0.5 mm를 내는 잔차 (torch 없이)."""
        device = 'cpu'

        def __init__(self, path, **kw):
            self.timings = []

        def __call__(self, obs, base_c):
            self.timings.append(0.001)
            return np.array([0.3, -0.5, 0.0, 0.0])

        def reset(self):
            pass

        def config(self):
            return {'path': 'fake', 'device': self.device}

    import learning.residual_policy as rp
    mp = pytest.MonkeyPatch()
    mp.setattr(rp, 'ResidualPolicy', FakeResidual)
    mp.setattr(shared_to_sim, 'Keys', lambda: pytest.fail('리더 없는 실행은 키보드를 읽으면 안 됨'))
    mp.setattr(shared_to_sim, 'build_leader', lambda args: pytest.fail('리더를 열면 안 됨'))
    res_path = tmp_path / 'residual.pt'
    res_path.write_bytes(b'x')
    out = tmp_path / 'out'
    argv = ['--policy', 'rule', '--scenarios', str(scn_dir), '--split', 'all', '--out', str(out),
            '--operator', 'none', '--cam-bias', '0,0.5,1,0', '--residual', str(res_path),
            '--follower-urdf', os.path.join(HERE, 'test_arm.urdf'),
            '--follower-config', os.path.join(HERE, 'follower_test_arm.yaml'), f'--home-q={HOME}',
            '--send', '127.0.0.1:19894', '--listen', '127.0.0.1:19895', '--max-time', '60']
    rx = FakeReceiver(('127.0.0.1', 19894), ('127.0.0.1', 19895))
    rx.start()
    try:
        assert shared_to_sim.main(argv) == 0
    finally:
        rx.stop = True
        rx.join(2)
        rx.sock.close()
        mp.undo()
    files = [f for f in sorted(out.glob('*.npz')) if not f.name.endswith('.failed.npz')]
    assert len(files) == 1
    return load_episode(str(files[0]))


def test_operator_none_records_residual_only(shared_record):
    rec, _, meta = shared_record
    assert meta['leader'] == 'virtual:none'
    assert np.allclose(rec['human_c'], 0.0)                         # 공유 제어 칸은 있지만 0
    weld = rec['arc_on'].astype(bool)
    assert np.isclose(rec['residual_c'][weld][-1], [0.3, -0.5, 0, 0]).all()
    assert np.allclose(rec['policy_c'], rec['base_c'] + rec['shared_c'], atol=1e-9)


def test_paths_gain_and_values(shared_record):
    rec, scn, _ = shared_record
    p1 = episode_paths(rec, scn, gain=1.0, lift=0.0)
    p10 = episode_paths(rec, scn, gain=10.0, lift=0.0)
    n = len(p1['idx'])
    assert n > 10 and set(p1['curves']) == set(CURVES)
    for k in CURVES:
        assert p1['curves'][k].shape == (n, 3) and np.isfinite(p1['curves'][k]).all(), k
    assert np.allclose(p1['curves']['est'], p10['curves']['est'])     # 추정 경로는 배율과 상관없음
    # 차이는 배율만큼 커짐
    for k in ('true', 'base', 'residual', 'final', 'measured'):
        d1 = p1['curves'][k] - p1['curves']['est']
        d10 = p10['curves'][k] - p10['curves']['est']
        assert np.allclose(d10, 10 * d1, atol=1e-9), k
    # 경로 오차 보정 모델 선과 잔차 선의 차이 = 잔차 출력 (추정 좌표계 좌우·높이)
    R = p1['R_est']
    d = np.einsum('nji,nj->ni', R, p1['curves']['residual'] - p1['curves']['base'])
    assert np.allclose(d[:, 1:] / MM, p1['values']['residual_c'][:, :2], atol=1e-6)
    assert np.allclose(d[:, 0], 0.0, atol=1e-12)
    # 실제 이음매 선: 추정 경로 + 정답 e
    dt = np.einsum('nji,nj->ni', R, p1['curves']['true'] - p1['curves']['est'])
    assert np.allclose(dt[:, 1:], rec['e'][p1['idx']][:, 1:], atol=1e-9)
    # 실측 토치는 명령 보정 근처 (가짜 receiver = 완벽 추종 근사)
    dm = np.linalg.norm(p1['curves']['measured'] - p1['curves']['final'], axis=1)
    assert np.median(dm) < 2 * MM
    lines = value_table(p1['values'], n - 1)
    assert lines[0].split() == ['좌우', 'mm', '높이', 'mm', '작업각°', '진행각°'] and len(lines) == 7


def test_seam_lines_full(shared_record):
    _, scn, _ = shared_record
    m = PartErrorModel(scn)
    a = seam_lines(m, 0.5, gain=1.0)
    b = seam_lines(m, 0.5, gain=5.0)
    assert a['true'].shape == (121, 3) and np.allclose(a['est'], b['est'])
    assert np.allclose(b['true'] - b['est'], 5 * (a['true'] - a['est']), atol=1e-9)
    c = seam_lines(m, 0.5, gain=5.0, lift=0.01)                  # 띄우면 두 선이 같이 이음매 높이 방향으로 10 mm
    _, R = m.seam_est(np.linspace(0, 1, 121))
    d = np.einsum('nji,nj->ni', R, c['est'] - b['est'])
    assert np.allclose(d, [0, 0, 0.01], atol=1e-12) and np.allclose(c['true'] - c['est'], b['true'] - b['est'])


def test_auto_lift_keeps_lines_out_of_plates(shared_record):
    """자동 lift: 키운 선이 모두 필릿 두 판 밖(|좌우| ≤ 높이)에 오고, 가접 높이보다 더 뜬다. 상대 위치는 lift 0과 같다."""
    rec, scn, _ = shared_record
    m = PartErrorModel(scn)
    assert not m.butt
    p0 = episode_paths(rec, scn, gain=5.0, lift=0.0)
    pa = episode_paths(rec, scn, gain=5.0)
    tack = max(t['height'] for t in scn['shape']['tacks'])
    assert pa['lift'] > tack
    R, e = pa['R_est'], rec['e'][pa['idx']]
    for k in CURVES:
        d = np.einsum('nji,nj->ni', R, pa['curves'][k] - p0['curves']['est'])     # 추정 경로(띄우기 전) 기준
        d[:, 1:] -= e[:, 1:]                                                       # 실제 이음매(판이 만나는 곳) 기준
        assert (np.abs(d[:, 1]) <= d[:, 2] + 1e-9).all(), k
        assert np.allclose(pa['curves'][k] - pa['curves']['est'], p0['curves'][k] - p0['curves']['est'], atol=1e-12)
    for a in (0.0, 0.5, 1.0):
        sl = seam_lines(m, a, gain=5.0, lift=pa['lift'])
        _, Rg = m.seam_est(np.linspace(0, 1, 121))
        dg = np.einsum('nji,nj->ni', Rg, sl['true'] - seam_lines(m, a, gain=0.0)['est'])
        assert (np.abs(dg[:, 1]) <= dg[:, 2]).all()


def test_timeline_full_cycle_rows():
    """전체 사이클 기록 시간표: 용접 전 행은 weld_i −1, 용접 뒤 행은 마지막 용접 행, 단계·사건·아크 명령을 그대로."""
    ph = ['approach'] * 3 + ['arc_on'] + ['weld'] * 4 + ['crater', 'retract', 'idle']
    n = len(ph)
    rows = {'s': np.linspace(0, 1, n), 's_arc': np.r_[np.zeros(4), np.linspace(0, 1, 4), np.ones(3)],
            't_sim': 10.0 + 0.1 * np.arange(n), 'phase': np.array(ph, dtype='U16'),
            'cycle_stage': np.array(['home', 'above', 'descend', 'arc_on'] + ['weld'] * 4 + ['crater', 'lift', 'park'],
                                    dtype='U16'),
            'arc_on': np.array([p == 'weld' for p in ph]), 'arc_cmd': np.array([p in ('arc_on', 'weld', 'crater') for p in ph]),
            'cycle_event': np.array(['trigger'] + [''] * (n - 1), dtype='U12'),
            'T_meas': np.tile(np.eye(4), (n, 1, 1))}
    weld = np.flatnonzero(rows['arc_on'])
    tl = timeline(rows, weld)
    assert np.allclose(tl['t'][[0, -1]], [0.0, 0.1 * (n - 1)])
    assert tl['weld_i'].tolist() == [-1, -1, -1, -1, 0, 1, 2, 3, 3, 3, 3]
    assert tl['in_weld'].sum() == 4 and tl['phase'][0] == 'approach' and tl['stage'][-1] == 'park'
    assert tl['event'][0] == 'trigger' and tl['arc'][8] and not tl['arc'][9]
    assert tl['tip'].shape == (n, 3)


def test_timeline_weld_only_record(shared_record):
    """용접 구간만 담은 기록 (--full-cycle 없음): 시간표 행 = 용접 행."""
    rec, scn, _ = shared_record
    tl = episode_paths(rec, scn, gain=5.0)['timeline']
    w = tl['in_weld']
    assert (tl['weld_i'][w] == np.arange(w.sum())).all() and tl['t'][0] == 0.0
