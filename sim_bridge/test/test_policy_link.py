"""policy_to_sim 통신 시험: 가짜 receiver(UDP)와 시험용 6축 팔로 규칙 기준선 모델이 에피소드를 몰고 요약을 낸다."""
import copy
import json
import os

import numpy as np
import pytest
import yaml

pytest.importorskip('pinocchio')
from test_batch_link import FakeReceiver  # noqa: E402

import policy_to_sim  # noqa: E402
from sim_errors.make_scenarios import DEFAULT_CFG, make_batch  # noqa: E402
from sim_errors.part_errors import save_scenario  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
HOME = '-0.02,-1.557,2.039,-2.053,-1.571,-1.591'


def test_policy_runner_with_fake_receiver(tmp_path):
    with open(DEFAULT_CFG, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    scn_dir = tmp_path / 'batch'
    scn_dir.mkdir()
    batch = make_batch(cfg, {'clean': 1, 'single': 0, 'mixed': 2, 'hard': 0}, seed=2)
    for name, scn in batch:
        scn = copy.deepcopy(scn)
        scn['geometry']['length'] = 0.05
        save_scenario(scn, str(scn_dir / name))
    (scn_dir / 'batch_report.json').write_text('{"episodes": []}')     # 시나리오가 아닌 파일은 건너뜀
    rx = FakeReceiver(('127.0.0.1', 19880), ('127.0.0.1', 19881))
    rx.start()
    out = tmp_path / 'out'
    argv = ['--policy', 'rule', '--scenarios', str(scn_dir), '--split', 'all', '--out', str(out),
            '--follower-urdf', os.path.join(HERE, 'test_arm.urdf'),
            '--follower-config', os.path.join(HERE, 'follower_test_arm.yaml'), f'--home-q={HOME}',
            '--send', '127.0.0.1:19880', '--listen', '127.0.0.1:19881', '--max-time', '60']
    try:
        assert policy_to_sim.main(argv) == 0
    finally:
        rx.stop = True
        rx.join(2)
        rx.sock.close()
    names = [os.path.splitext(n)[0] for n, _ in batch]
    assert sorted(p.stem for p in out.glob('*.npz')) == sorted(names)        # 모두 끝까지 감 (.failed 없음)
    assert [os.path.basename(s) for s in rx.scenarios] == [n + '.json' for n in sorted(names)]
    with open(out / 'eval_isaac.json', encoding='utf-8') as f:
        res = json.load(f)
    assert res['n'] == len(names) and not res['failed_runs']
    g = res['groups']['all']
    assert g['isaac']['done'] == 1.0
    assert g['track_p95_mm'] < 2.0
    for n in ('lateral', 'height'):     # 시험 팔도 모델을 따라가 보정 0보다 낫다
        assert g['isaac'][n] < g['isaac'][n + '_base']
        assert abs(g['isaac'][n] - g['isaac_cmd'][n]) < 0.5
    d = np.load(out / (names[0] + '.npz'))
    assert {'policy_c', 'policy_action', 'q_meas', 'T_meas'} <= set(d.files)
    # 다시 돌리면 건너뛰고, 요약만 다시 낼 수 있다
    assert policy_to_sim.main(argv[:4] + ['--out', str(out), '--report-only']) == 0


def test_select_reads_episode_npz_and_filters(tmp_path):
    """운동학 실험 에피소드 폴더(.npz + batch_report.json)에서 나눔·시편군 수로 고른다."""
    from sim_errors.episode import run_kinematic
    with open(DEFAULT_CFG, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    batch = make_batch(cfg, {'clean': 2, 'single': 0, 'mixed': 3, 'hard': 1}, seed=4)
    for name, scn in batch:
        scn = copy.deepcopy(scn)
        scn['geometry']['length'] = 0.03
        run_kinematic(scn).save(str(tmp_path / name.replace('.json', '.npz')), scn)
    (tmp_path / 'batch_report.json').write_text('{"episodes": []}')
    splits = {os.path.splitext(n)[0]: s['episode']['split'] for n, s in batch}
    got = policy_to_sim.select(str(tmp_path), 'test', None, None, None)
    assert [n for n, _ in got] == sorted(n for n, sp in splits.items() if sp == 'test')
    assert len(policy_to_sim.select(str(tmp_path), 'all', None, 2, None)) == 2          # 시편군 하나, 앞에서 2개
    assert [n for n, _ in policy_to_sim.select(str(tmp_path), 'all', 'hard', None, None)] == ['hard_0000']


class FakeWristReceiver(FakeReceiver):
    """가짜 receiver + 손목 depth (--wrist-live 흉내): 용접 중 period_steps마다 시험 팔 정기구학 자세에서 numpy 광선 추적으로
    손목 depth를 찍어 실시간 파일로 쓰고 답장에 알린다. 카메라 장착은 receiver와 같게 (첫 용접 목표의 툴 자세와 추정 경로 접선)."""

    def __init__(self, listen, reply, folder, kin, period_steps=6):
        super().__init__(listen, reply)
        self.folder, self.kin, self.period_steps = folder, kin, period_steps
        self.key, self.model, self.T_tool_cam, self.live, self.n_shot = None, None, None, None, 0

    def extra_reply(self):
        from sim_errors import depth_camera as dc
        from sim_errors.depth_section import raycast_depth, tack_triangles, workpiece_triangles
        from sim_errors.part_errors import PartErrorModel, load_scenario
        from sim_errors.wrist_sensing import live_path, save_live
        msg = self.last_msg or {}
        scene = msg.get('scene') or {}
        key = (scene.get('scenario'), self.reset_id)
        if scene.get('scenario') and key != self.key:
            self.key, self.T_tool_cam, self.live = key, None, None
            scn = load_scenario(scene['scenario'])
            self.model = PartErrorModel(scn)
            if 'T_nominal' in scene:
                self.model.set_nominal(np.asarray(scene['T_nominal']))
        if self.model is None or scene.get('phase') != 'weld' or self.seq % self.period_steps:
            return {'wrist': self.live} if self.live else {}
        spec = dc.spec(dc.WRIST, roi=96)
        u0, v0, w, h = dc.roi_window(spec)
        K = dc.crop_K(dc.intrinsics(spec), u0, v0)
        T_tool = self.kin.fk(self.q).homogeneous
        if self.T_tool_cam is None:
            az = dc.wrist_azimuth(T_tool[:3, :3], self.model.seam_est(np.array([0.0]))[1][0][:, 0])
            self.T_tool_cam, self.aim = dc.T_tool_wrist(spec, az), dc.aim_point_tool(spec, az)
        s_arc = float(scene.get('s_arc', 0.0))
        tris = np.concatenate([workpiece_triangles(self.model, s_arc), tack_triangles(self.model, s_arc)])
        depth = raycast_depth(tris, K, T_tool @ self.T_tool_cam, w, h,
                              center=T_tool[:3, :3] @ self.aim + T_tool[:3, 3], radius=0.03)
        path = live_path(self.folder, self.seq)
        save_live(path, depth, K, dc.T_tcp_tool() @ self.T_tool_cam, self.q, self.seq, self.seq * 1 / 60, s_arc, spec)
        self.live = {'seq': self.seq, 'path': path, 'q': self.q.tolist(), 't': self.seq / 60}
        self.n_shot += 1
        return {'wrist': self.live}


def test_policy_runner_render_sensor(tmp_path):
    """--sensor render: 가짜 receiver의 손목 depth 파일로 단면을 재서 모델이 몰고, 기록 meta에 센서 요약이 남는다."""
    from expert_to_sim import build_stepper
    with open(DEFAULT_CFG, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    scn_dir = tmp_path / 'batch'
    scn_dir.mkdir()
    name, scn = make_batch(cfg, {'clean': 0, 'single': 0, 'mixed': 1, 'hard': 0}, seed=2)[0]
    scn = copy.deepcopy(scn)
    scn['geometry']['length'] = 0.05
    save_scenario(scn, str(scn_dir / name))
    stepper = build_stepper(os.path.join(HERE, 'follower_test_arm.yaml'), os.path.join(HERE, 'test_arm.urdf'))
    rx = FakeWristReceiver(('127.0.0.1', 19882), ('127.0.0.1', 19883), str(tmp_path / 'wrist_live'), stepper.kin)
    rx.start()
    out = tmp_path / 'out'
    argv = ['--policy', 'rule', '--scenarios', str(scn_dir), '--split', 'all', '--out', str(out),
            '--follower-urdf', os.path.join(HERE, 'test_arm.urdf'),
            '--follower-config', os.path.join(HERE, 'follower_test_arm.yaml'), f'--home-q={HOME}',
            '--send', '127.0.0.1:19882', '--listen', '127.0.0.1:19883', '--max-time', '120', '--sensor', 'render']
    try:
        assert policy_to_sim.main(argv) == 0
    finally:
        rx.stop = True
        rx.join(2)
        rx.sock.close()
    assert rx.n_shot > 5
    d = np.load(out / (os.path.splitext(name)[0] + '.npz'))
    meta = json.loads(str(d['meta_json']))
    sen = meta['sensor']
    assert sen['sensor'] == 'render' and sen['frames'] >= 5 and sen['ok_rate'] > 0.8, sen
    laser = d['laser']
    assert np.isfinite(laser[:, 0]).sum() >= 5                  # 장을 받은 주기에만 단면 값
    with open(out / 'eval_isaac.json', encoding='utf-8') as f:
        res = json.load(f)
    g = res['groups']['all']
    assert g['isaac']['done'] == 1.0 and g['sensor_ok_rate'] > 0.8
    for n in ('lateral', 'height'):     # 렌더 단면으로도 모델이 이음매를 따라가 보정 0보다 낫다
        assert g['isaac'][n] < g['isaac'][n + '_base']
