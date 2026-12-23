"""sim_bridge/depth_capture.py (Isaac 쪽 depth 기록)의 좌표 규약·파일 형식 시험.

Isaac 대신 pxr(usd-core)로 실제 장면(posco_torch.usd + depth_cameras.usda)을 열고, Replicator는 가짜로 바꾼다.
가짜 camera_params는 USD 카메라 프림의 월드 자세로 cameraViewTransform을 만든다 (Replicator와 같은 행벡터 규약).
pxr가 없으면 (CI) 건너뛴다.
"""
import json
import os
import sys
import types

import numpy as np
import pytest

pxr = pytest.importorskip('pxr')
from pxr import Usd, UsdGeom  # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if REPO not in sys.path:
    sys.path.insert(0, REPO)

from sim_errors import depth_camera as dc  # noqa: E402
from sim_errors.part_errors import PartErrorModel, family_cfg, sample_scenario  # noqa: E402


EMPTY = {}     # 카메라 프림 경로 → 빈 depth를 돌려줄 남은 횟수 (렌더 제품을 막 켠 첫 장 흉내)


class _Annot:
    def __init__(self, name, stage):
        self.name, self.stage, self.rp = name, stage, None

    def attach(self, rps):
        self.rp = rps[0]

    def get_data(self):
        path, (w, h) = self.rp.path, self.rp.res
        if self.name == 'distance_to_image_plane':
            if EMPTY.get(path, 0) > 0:
                EMPTY[path] -= 1
                return np.zeros((0,), dtype=np.float32)
            return np.full((h, w), 0.12, dtype=np.float32)
        M = UsdGeom.Xformable(self.stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        T = np.array(M, dtype=float).T                       # 월드 기준 USD 카메라 자세
        view = np.linalg.inv(T).T                            # 월드→카메라, 행벡터 규약
        return {'cameraViewTransform': view.ravel(), 'cameraProjection': np.eye(4).ravel()}


def _fake_rep(stage):
    class RP:
        def __init__(self, path, res):
            self.path, self.res = path, res
            self.hydra_texture = types.SimpleNamespace(set_updates_enabled=lambda on: None)

    rep = types.ModuleType('omni.replicator.core')
    rep.create = types.SimpleNamespace(render_product=lambda path, res: RP(path, res))
    rep.AnnotatorRegistry = types.SimpleNamespace(get_annotator=lambda name: _Annot(name, stage))
    calls = {'step': [], 'capture_on_play': []}

    def step(**kw):
        calls['step'].append(kw)
        if STEP_FAILS:
            raise RuntimeError('no step')

    rep.orchestrator = types.SimpleNamespace(set_capture_on_play=lambda on: calls['capture_on_play'].append(on),
                                             step=step)
    rep.calls = calls
    return rep


STEP_FAILS = []     # 비어 있지 않으면 가짜 orchestrator.step이 실패 (옛 Replicator 흉내)


def test_rig_conventions_and_files(tmp_path, monkeypatch):
    stage = Usd.Stage.Open(os.path.join(REPO, 'assets', 'isaac', 'opti3_welding_scene', 'posco_torch.usd'))
    omni = types.ModuleType('omni')
    omni.replicator = types.ModuleType('omni.replicator')
    rep = _fake_rep(stage)
    omni.replicator.core = rep
    monkeypatch.setitem(sys.modules, 'omni', omni)
    monkeypatch.setitem(sys.modules, 'omni.replicator', omni.replicator)
    monkeypatch.setitem(sys.modules, 'omni.replicator.core', rep)
    from sim_bridge.depth_capture import DepthRig, scene_matrix

    UsdGeom.Sphere.Define(stage, '/World/teleop_marker')      # 목표 마커 흉내
    T_wb = scene_matrix(stage, '/World/indy/link0')
    rig = DepthRig(stage, T_wb, str(tmp_path), dc.spec(dc.WRIST, period=0.5, roi=64), dc.FIXED,
                   hide_paths=['/World/teleop_marker', '/World/workpiece_late/seam_true'], settle_steps=3, log=lambda *a: None)
    assert stage.GetPrimAtPath(dc.WRIST_PRIM).IsValid() and stage.GetPrimAtPath(dc.FIXED_PRIM).IsValid()

    cfg = __import__('yaml').safe_load(open(os.path.join(REPO, 'sim_errors', 'config', 'part_errors.yaml'), encoding='utf-8'))
    scn = sample_scenario(family_cfg(cfg), np.random.default_rng(0), 0)
    model = PartErrorModel(scn)
    workpiece = types.SimpleNamespace(path='/x/t_0001.json', model=model)
    # 지금 장면(USD 기본 자세)의 tcp에서 툴 자세 = 보낸 목표라고 둔다
    T_btcp = np.linalg.inv(T_wb) @ scene_matrix(stage, '/World/indy/link6/tcp')
    T_tool = T_btcp @ dc.T_tcp_tool()
    from sim_errors.part_errors import R_to_quat_xyzw
    target = list(T_tool[:3, 3]) + list(R_to_quat_xyzw(T_tool[:3, :3]))
    world = types.SimpleNamespace(render=lambda: None)
    for k in range(40):
        rig.on_packet({'scene': {'phase': 'weld', 's_arc': 0.01 * k}, 'reset_id': 7, 'target': target}, workpiece)
        rig.after_step(world, k + 1, (k + 1) / 60.0, np.zeros(6))
    assert not (tmp_path / 'wrist' / 't_0001_r7.npz').exists()
    # 용접이 끝난 패킷이 오면 receiver를 닫기 전에 바로 파일로
    rig.on_packet({'scene': {'phase': 'done', 's_arc': 0.4}, 'reset_id': 7, 'target': target}, workpiece)
    assert len(dc.load_wrist(str(tmp_path / 'wrist' / 't_0001_r7.npz'))['t']) == 2
    rig.flush()
    # 숨겼던 프림은 세션 층 값만 지워 원래 상태로 돌아감 (그사이 루트 층에서 보이게 바꾼 것도 살아 있음)
    assert UsdGeom.Imageable(stage.GetPrimAtPath('/World/indy')).ComputeVisibility() == UsdGeom.Tokens.inherited
    # 표시용 프림은 찍는 동안 내내 숨겨 둔다 (찍을 때만 숨기면 동기 캡처 영상에 남았음)
    marker = stage.GetPrimAtPath('/World/teleop_marker')
    assert UsdGeom.Imageable(marker).ComputeVisibility() == UsdGeom.Tokens.invisible
    # 리그보다 나중에 만들어지는 프림(이음매 선)도 숨겨진다
    curve = UsdGeom.BasisCurves.Define(stage, '/World/workpiece_late/seam_true')
    assert UsdGeom.Imageable(curve.GetPrim()).ComputeVisibility() == UsdGeom.Tokens.invisible

    w = dc.load_wrist(str(tmp_path / 'wrist' / 't_0001_r7.npz'))
    assert len(w['t']) == 2 and w['depth'].shape == (2, 64, 64)        # 40스텝(0.67 s), 0.5 s마다
    T_expect = T_tool @ dc.T_tool_wrist(dc.WRIST, float(w['azimuth']))
    np.testing.assert_allclose(w['T_base_cam'][0], T_expect, atol=1e-6)   # 렌더 자세 = 툴 자세 × 장착 자세
    np.testing.assert_allclose(w['depth'][0], 0.12, atol=1e-5)
    # 진행 방향(추정 경로 접선)이 카메라 쪽: 툴 좌표계의 장착 방향과 접선이 같은 쪽
    t_seam = model.seam_est(np.array([0.0]))[1][0][:, 0]
    a_tool = np.array([np.cos(w['azimuth']), np.sin(w['azimuth']), 0.0])
    assert (T_tool[:3, :3] @ a_tool) @ t_seam > 0.9

    f = np.load(tmp_path / 'fixed' / 't_0001_r7.npz')
    np.testing.assert_allclose(f['T_base_cam'], dc.T_base_fixed(dc.FIXED, model), atol=1e-6)
    np.testing.assert_allclose(f['T_base_cam'], f['T_base_cam_cmd'], atol=1e-6)
    assert json.loads(str(f['scenario']))['T_nominal'] == model.scn['T_nominal']
    assert f['depth'].shape == (dc.FIXED['height'], dc.FIXED['width'])
    np.testing.assert_allclose(f['T_place'], model.T_place)


def test_rig_survives_empty_and_failed_frames(tmp_path, monkeypatch):
    """depth가 처음 몇 번 비어 있으면 더 렌더해서 찍고, 끝내 비면 오류를 출력하고 넘어간다 (시뮬레이션은 계속)."""
    stage = Usd.Stage.Open(os.path.join(REPO, 'assets', 'isaac', 'opti3_welding_scene', 'posco_torch.usd'))
    omni = types.ModuleType('omni')
    omni.replicator = types.ModuleType('omni.replicator')
    rep = _fake_rep(stage)
    omni.replicator.core = rep
    monkeypatch.setitem(sys.modules, 'omni', omni)
    monkeypatch.setitem(sys.modules, 'omni.replicator', omni.replicator)
    monkeypatch.setitem(sys.modules, 'omni.replicator.core', rep)
    from sim_bridge.depth_capture import IDLE_STEPS, RETRY_RENDERS, DepthRig, scene_matrix

    EMPTY.clear()
    EMPTY[dc.WRIST_PRIM] = 2                        # 첫 장은 두 번 빈 뒤에 채워짐
    EMPTY[dc.FIXED_PRIM] = 10 ** 6                  # 고정은 끝내 빔
    logs = []
    T_wb = scene_matrix(stage, '/World/indy/link0')
    rig = DepthRig(stage, T_wb, str(tmp_path), dc.spec(dc.WRIST, period=0.5, roi=64), dc.FIXED,
                   settle_steps=3, extra_renders=0, log=logs.append)
    cfg = __import__('yaml').safe_load(open(os.path.join(REPO, 'sim_errors', 'config', 'part_errors.yaml'), encoding='utf-8'))
    model = PartErrorModel(sample_scenario(family_cfg(cfg), np.random.default_rng(0), 0))
    workpiece = types.SimpleNamespace(path='/x/t_0002.json', model=model)
    T_tool = np.linalg.inv(T_wb) @ scene_matrix(stage, '/World/indy/link6/tcp') @ dc.T_tcp_tool()
    from sim_errors.part_errors import R_to_quat_xyzw
    target = list(T_tool[:3, 3]) + list(R_to_quat_xyzw(T_tool[:3, :3]))
    world = types.SimpleNamespace(render=lambda: None)
    for k in range(40):
        rig.on_packet({'scene': {'phase': 'weld', 's_arc': 0.0}, 'reset_id': 1, 'target': target}, workpiece)
        rig.after_step(world, k + 1, (k + 1) / 60.0, np.zeros(6))
    # 보내는 쪽이 멈춘 뒤(패킷 없음)에는 마지막 패킷이 weld여도 더 찍지 않고, 바로 파일로 쓴다
    for k in range(40, 400):
        rig.after_step(world, k + 1, (k + 1) / 60.0, np.zeros(6))
    w = dc.load_wrist(str(tmp_path / 'wrist' / 't_0002_r1.npz'))
    assert w['t'].max() <= (40 + IDLE_STEPS + 1) / 60.0 and w['depth'].shape[1:] == (64, 64)
    rig.flush()
    assert not (tmp_path / 'fixed' / 't_0002_r1.npz').exists()
    fails = [m for m in logs if 'fixed 카메라 찍기 실패' in m]
    assert len(fails) == 1 and 'depth 크기 (0,)' in fails[0] and str(1 + RETRY_RENDERS) in fails[0]
    # 숨긴 로봇은 실패해도 원래대로
    assert UsdGeom.Imageable(stage.GetPrimAtPath('/World/indy')).ComputeVisibility() == UsdGeom.Tokens.inherited


def test_rig_waits_for_render(tmp_path, monkeypatch):
    """찍기는 orchestrator.step(wait_for_render=True, 물리·시간 진행 없음)으로, 못 쓰면 world.render() 반복으로."""
    stage = Usd.Stage.Open(os.path.join(REPO, 'assets', 'isaac', 'opti3_welding_scene', 'posco_torch.usd'))
    omni = types.ModuleType('omni')
    omni.replicator = types.ModuleType('omni.replicator')
    rep = _fake_rep(stage)
    omni.replicator.core = rep
    monkeypatch.setitem(sys.modules, 'omni', omni)
    monkeypatch.setitem(sys.modules, 'omni.replicator', omni.replicator)
    monkeypatch.setitem(sys.modules, 'omni.replicator.core', rep)
    from sim_bridge.depth_capture import DepthRig, scene_matrix

    EMPTY.clear()
    STEP_FAILS.clear()
    renders = []
    world = types.SimpleNamespace(render=lambda: renders.append(1))
    T_wb = scene_matrix(stage, '/World/indy/link0')
    logs = []
    rig = DepthRig(stage, T_wb, str(tmp_path), None, dc.FIXED, settle_steps=1, extra_renders=2, log=logs.append)
    assert rep.calls['capture_on_play'] == [False]
    seen = []
    world_v = types.SimpleNamespace(render=lambda: seen.append(
        UsdGeom.Imageable(stage.GetPrimAtPath('/World/indy')).ComputeVisibility()))
    rig._grab(world_v, 'fixed', hide_robot=True)      # 앞 렌더 때 이미 숨겨져 있어야 렌더러가 숨긴 장면을 찍는다
    assert seen == [UsdGeom.Tokens.invisible] * 2
    rep.calls['step'].clear()
    depth, T, _, _ = rig._grab(world, 'fixed')
    # 앞 렌더 2번(숨기기 등 USD 변경 넘김) 뒤 렌더 완료를 기다리는 step 한 번
    assert depth.shape == (dc.FIXED['height'], dc.FIXED['width']) and len(renders) == 2
    assert rep.calls['step'] == [dict(rt_subframes=1, delta_time=0.0, pause_timeline=False, wait_for_render=True)]

    STEP_FAILS.append(1)
    rig2 = DepthRig(stage, T_wb, str(tmp_path), None, dc.FIXED, settle_steps=1, extra_renders=2, log=logs.append)
    depth, T, _, _ = rig2._grab(world, 'fixed')
    assert depth.shape == (dc.FIXED['height'], dc.FIXED['width']) and len(renders) == 2 + 2 + 3 and not rig2.sync
    assert any('world.render() 반복' in m for m in logs) and rep.calls['capture_on_play'][-1] is True
    rig2._grab(world, 'fixed')                    # 한 번 실패하면 다시 시도하지 않음
    assert len(rep.calls['step']) == 2 and len(renders) == 10
    STEP_FAILS.clear()

    rig3 = DepthRig(stage, T_wb, str(tmp_path), None, dc.FIXED, settle_steps=1, extra_renders=2, sync=False,
                    log=logs.append)
    rig3._grab(world, 'fixed')                    # 예전 방식 (--depth-render-defaults)
    assert len(rep.calls['step']) == 2 and len(renders) == 13


def test_rig_repins_camera_moved_by_viewport(tmp_path, monkeypatch):
    """GUI 뷰포트에서 손목 카메라를 통해 보며 화면을 돌리면 카메라 프림이 옮겨진다. 찍기 직전에 장착 자세로 되돌리고 한 번 알린다."""
    stage = Usd.Stage.Open(os.path.join(REPO, 'assets', 'isaac', 'opti3_welding_scene', 'posco_torch.usd'))
    omni = types.ModuleType('omni')
    omni.replicator = types.ModuleType('omni.replicator')
    rep = _fake_rep(stage)
    omni.replicator.core = rep
    monkeypatch.setitem(sys.modules, 'omni', omni)
    monkeypatch.setitem(sys.modules, 'omni.replicator', omni.replicator)
    monkeypatch.setitem(sys.modules, 'omni.replicator.core', rep)
    from pxr import Gf
    from sim_bridge.depth_capture import DepthRig, scene_matrix

    EMPTY.clear()
    STEP_FAILS.clear()
    logs = []
    T_wb = scene_matrix(stage, '/World/indy/link0')
    rig = DepthRig(stage, T_wb, str(tmp_path), dc.spec(dc.WRIST, period=0.1, roi=64), None,
                   settle_steps=1, log=logs.append)
    cfg = __import__('yaml').safe_load(open(os.path.join(REPO, 'sim_errors', 'config', 'part_errors.yaml'), encoding='utf-8'))
    model = PartErrorModel(sample_scenario(family_cfg(cfg), np.random.default_rng(0), 0))
    workpiece = types.SimpleNamespace(path='/x/t_0003.json', model=model)
    T_tool = np.linalg.inv(T_wb) @ scene_matrix(stage, '/World/indy/link6/tcp') @ dc.T_tcp_tool()
    from sim_errors.part_errors import R_to_quat_xyzw
    target = list(T_tool[:3, 3]) + list(R_to_quat_xyzw(T_tool[:3, :3]))
    world = types.SimpleNamespace(render=lambda: None)

    def run(k0, k1):
        for k in range(k0, k1):
            rig.on_packet({'scene': {'phase': 'weld', 's_arc': 0.0}, 'reset_id': 3, 'target': target}, workpiece)
            rig.after_step(world, k + 1, (k + 1) / 60.0, np.zeros(6))

    run(0, 8)
    T_expect = T_tool @ dc.T_tool_wrist(dc.WRIST, float(rig.azimuth))
    # 뷰포트 조작 흉내: 세션 층에서 카메라를 뒤로 15 cm 빼고 20° 돌림 (Kit이 쓰는 것처럼 다른 변환 연산으로)
    prim = stage.GetPrimAtPath(dc.WRIST_PRIM)
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        x = UsdGeom.Xformable(prim)
        x.ClearXformOpOrder()
        x.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.05, 0.15))
        x.AddRotateXYZOp().Set(Gf.Vec3f(20.0, 0.0, 0.0))
    run(8, 30)
    rig.flush()
    w = dc.load_wrist(str(tmp_path / 'wrist' / 't_0003_r3.npz'))
    assert len(w['t']) >= 3
    for T in w['T_base_cam']:                                     # 옮긴 뒤 장도 렌더 자세 = 툴 자세 × 장착 자세
        np.testing.assert_allclose(T, T_expect, atol=1e-6)
    pins = [m for m in logs if '되돌렸습니다' in m]
    assert len(pins) == 1 and 'wrist' in pins[0] and 'Perspective' in pins[0]
