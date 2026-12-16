"""Isaac 실행기 --seam-path: 가짜 receiver가 고정 카메라 캡처(합성)를 depth 폴더에 쓰고, policy_to_sim이 그것을 받아
추정 경로를 이음매 경로 모듈로 계산한다. receiver(depth_capture.DepthRig)와 같은 규약: 새 (시나리오, reset_id) 장면 패킷이
오면 몇 스텝 뒤 <폴더>/fixed/<시나리오 이름>_r<reset_id>.npz."""
import copy
import json
import os

import numpy as np
import pytest
import yaml

pytest.importorskip('pinocchio')
from test_batch_link import FakeReceiver  # noqa: E402

import policy_to_sim  # noqa: E402
from seam_path.io import save_capture  # noqa: E402
from seam_path.synth import load_camera_cfg, synth_capture  # noqa: E402
from sim_errors.make_scenarios import DEFAULT_CFG, make_batch  # noqa: E402
from sim_errors.part_errors import load_scenario, save_scenario  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
HOME = '-0.02,-1.557,2.039,-2.053,-1.571,-1.591'


def small_cam(tmp_path):
    c = load_camera_cfg()
    c['camera'].update(width=480, height=270)
    p = tmp_path / 'cam.yaml'
    p.write_text(yaml.safe_dump(c), encoding='utf-8')
    return c, p


class CaptureReceiver(FakeReceiver):
    """새 (시나리오, reset_id) 장면을 받으면 10 스텝 뒤 합성 고정 카메라 캡처(노이즈 없음)를 쓴다 (한 번만)."""

    def __init__(self, *a, depth_dir, cam_cfg, **kw):
        super().__init__(*a, **kw)
        self.depth_dir, self.cam_cfg = depth_dir, cam_cfg
        self.key, self.key_seq, self.done_keys, self.scene = None, 0, set(), None
        self.written = []

    def handle(self, data):
        super().handle(data)
        msg = json.loads(data.decode())
        sc = msg.get('scene') or {}
        if sc.get('scenario'):
            key = (sc['scenario'], msg.get('reset_id'))
            if key != self.key:
                self.key, self.key_seq, self.scene = key, self.seq, sc

    def run(self):
        import threading

        def writer():
            while not self.stop:
                k = self.key
                if k and k not in self.done_keys and self.seq - self.key_seq >= 10:
                    self.done_keys.add(k)
                    scn = load_scenario(k[0])
                    scn['T_nominal'] = self.scene['T_nominal']
                    cap = synth_capture(scn, np.random.default_rng(0), self.cam_cfg, clean=True)
                    stem = os.path.splitext(os.path.basename(k[0]))[0]
                    p = save_capture(os.path.join(self.depth_dir, 'fixed', f'{stem}_r{k[1]}.npz'), **cap)
                    self.written.append(str(p))
                threading.Event().wait(0.01)
        threading.Thread(target=writer, daemon=True).start()
        super().run()


def batch(tmp_path):
    with open(DEFAULT_CFG, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    scn_dir = tmp_path / 'batch'
    scn_dir.mkdir()
    out = make_batch(cfg, {'clean': 0, 'single': 0, 'mixed': 2, 'hard': 0}, seed=2)
    for name, scn in out:
        scn = copy.deepcopy(scn)
        scn['geometry']['length'] = 0.05
        save_scenario(scn, str(scn_dir / name))
    return scn_dir, [os.path.splitext(n)[0] for n, _ in out]


def run(argv, rx):
    rx.start()
    try:
        return policy_to_sim.main(argv)
    finally:
        rx.stop = True
        rx.join(2)
        rx.sock.close()


def base_argv(scn_dir, out, port):
    return ['--policy', 'rule', '--scenarios', str(scn_dir), '--split', 'all', '--out', str(out),
            '--follower-urdf', os.path.join(HERE, 'test_arm.urdf'),
            '--follower-config', os.path.join(HERE, 'follower_test_arm.yaml'), f'--home-q={HOME}',
            '--send', f'127.0.0.1:{port}', '--listen', f'127.0.0.1:{port + 1}', '--max-time', '60']


def test_policy_runner_capture_mode(tmp_path):
    cam, _ = small_cam(tmp_path)
    scn_dir, names = batch(tmp_path)
    depth = tmp_path / 'depth'
    rx = CaptureReceiver(('127.0.0.1', 19890), ('127.0.0.1', 19891), depth_dir=str(depth), cam_cfg=cam)
    out = tmp_path / 'out'
    argv = base_argv(scn_dir, out, 19890) + ['--seam-path', 'capture', '--seam-captures', str(depth), '--seam-wait', '30']
    assert run(argv, rx) == 0
    assert len(rx.written) == len(names)              # 에피소드마다 한 장 (scan과 놓기가 같은 reset_id)
    assert rx.resets == len(names)
    for n in names:
        d = np.load(out / f'{n}.npz')
        scn = json.loads(str(d['scenario_json']))
        sp = scn['seam_path']
        assert sp['mode'] == 'capture' and os.path.basename(sp['capture']).startswith(n + '_r')
        assert sp['scenario_icp'] == load_scenario(str(scn_dir / f'{n}.json'))['icp']
        assert sp['icp']['converged'] or sp['icp']['rmse_mm'] < 0.5
        # 기록의 추정 경로(p_est)가 새 잔차로 계산한 것과 같다 (정답·오차 재계산이 같은 경로를 씀)
        from sim_errors.part_errors import PartErrorModel
        m = PartErrorModel(scn)
        s = np.asarray(d['s'], dtype=float)
        assert np.abs(m.seam_est(s[:5])[0] - d['p_est'][:5]).max() < 1e-9
    res = json.loads((out / 'eval_isaac.json').read_text(encoding='utf-8'))
    assert res['n'] == len(names) and not res['failed_runs']


def test_policy_runner_capture_timeout_is_retried(tmp_path):
    """receiver가 캡처를 안 쓰면 결과 scan: 기록도 skipped도 남기지 않아 다음 실행에서 다시 한다."""
    scn_dir, names = batch(tmp_path)
    rx = FakeReceiver(('127.0.0.1', 19894), ('127.0.0.1', 19895))
    out = tmp_path / 'out'
    argv = base_argv(scn_dir, out, 19894) + ['--seam-path', 'capture', '--seam-captures', str(tmp_path / 'none'),
                                             '--seam-wait', '0.5', '--limit', '1']
    assert run(argv, rx) == 0
    assert not list(out.glob('*.npz')) and not (out / 'skipped.json').exists()


def test_policy_runner_synth_mode(tmp_path):
    _, cam_path = small_cam(tmp_path)
    scn_dir, names = batch(tmp_path)
    rx = FakeReceiver(('127.0.0.1', 19892), ('127.0.0.1', 19893))
    out = tmp_path / 'out'
    argv = base_argv(scn_dir, out, 19892) + ['--seam-path', 'synth', '--seam-camera-cfg', str(cam_path), '--limit', '1']
    assert run(argv, rx) == 0
    d = np.load(out / f'{names[0]}.npz')
    sp = json.loads(str(d['scenario_json']))['seam_path']
    assert sp['mode'] == 'synth' and sp['capture'] is None and sp['seed'] == 0
