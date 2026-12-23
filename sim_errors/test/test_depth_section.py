"""렌더 depth 단면 (depth_camera, depth_section, compare_depth) 시험. Isaac 없이 numpy 광선 추적으로 확인한다."""
import copy
import json
import os

import numpy as np
import pytest
import yaml

from sim_errors import depth_camera as dc
from sim_errors.compare_depth import main as compare_main
from sim_errors.compare_depth import synthetic
from sim_errors.depth_section import CloudSection, raycast_depth, workpiece_triangles
from sim_errors.expert import ScriptedExpert
from sim_errors.part_errors import DEG, MM, PartErrorModel, family_cfg, sample_scenario, save_scenario, set_cam_bias

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
CFG = yaml.safe_load(open(os.path.join(REPO, 'sim_errors', 'config', 'part_errors.yaml'), encoding='utf-8'))
FAMILIES = ('fillet_t', 'fillet_corner', 'butt_v', 'pipe_girth')


def _scenario(fam: str, seed: int = 1) -> dict:
    scn = sample_scenario(family_cfg(CFG, None if fam == 'fillet_t' else fam), np.random.default_rng(seed), seed)
    scn['shape']['tacks'] = []          # numpy 광선 추적은 가접(캡슐)을 그리지 않는다
    return scn


def _wrist_frame(scn: dict, s: float, roi: int = 120):
    m = PartErrorModel(scn)
    ex = ScriptedExpert(m, np.eye(4))
    sp = dc.spec(dc.WRIST, roi=roi)
    T_tool = ex.seam_pose(s, s, 2 * MM)
    az = dc.wrist_azimuth(T_tool[:3, :3], m.seam_est(np.array([0.0]))[1][0][:, 0])
    T_cam = T_tool @ dc.T_tool_wrist(sp, az)
    u0, v0, w, h = dc.roi_window(sp)
    K = dc.crop_K(dc.intrinsics(sp), u0, v0)
    aim = T_tool[:3, :3] @ dc.aim_point_tool(sp, az) + T_tool[:3, 3]
    depth = raycast_depth(workpiece_triangles(m, s), K, T_cam, w, h, center=aim, radius=0.04)
    return m, sp, K, T_cam, T_tool, depth


@pytest.mark.parametrize('fam', FAMILIES)
def test_cloud_section_matches_computed(fam):
    """이상적 렌더 점군 단면 ≈ 계산 단면 (같은 메시·같은 측정 위치). 틈새는 픽셀(약 0.3 mm) 한계,
    맞대기·파이프 진행각은 모재 메시와 계산 단면의 해석적 면 모델 차이(카메라 위치와 무관)로 1° 안,
    파이프 작업각은 곡면 패치라 0.2° 안."""
    scn = _scenario(fam)
    m, sp, K, T_cam, T_tool, depth = _wrist_frame(scn, 0.4)
    assert (depth > 0).mean() > 0.9
    pts, pix = dc.depth_to_points(depth, K, T_cam, sp['min_z'], sp['max_z'])
    cs = CloudSection(scn)
    s_look = cs.s_look_from_tool(T_tool)
    # 팁을 추정 경로에 투영하므로 실제 진행도와는 배치·ICP 오차만큼 (몇 mm) 다르다
    assert s_look == pytest.approx(0.4 + scn['sensors']['laser_lookahead'] / m.L, abs=4 * MM / m.L)
    res = cs.measure(pts, s_look, pix)
    assert res['ok'], res.get('reason')
    d = res['section'] - m.section_fit(s_look, 0.4)
    assert abs(d[0]) < 0.02 * MM
    assert abs(d[1]) < 0.25 * MM
    assert abs(d[2]) < 0.3 * MM
    assert abs(d[3]) < (0.2 if m.pipe else 0.05) * DEG
    assert abs(d[4]) < (1.2 if m.butt else 0.1) * DEG
    pe = cs.plane_error(res, 0.4)
    assert max(v[1] for v in pe.values()) < 0.1 * MM


@pytest.mark.parametrize('fam', ('fillet_t', 'butt_v'))
def test_cam_bias_in_both_sections(fam):
    """손목 카메라 보정 오차(cam_bias)는 계산 단면과 렌더 점군 단면에 같이 들어가 렌더 − 계산 차이를 바꾸지 않는다."""
    scn = _scenario(fam)
    m, sp, K, T_cam, T_tool, depth = _wrist_frame(scn, 0.4)
    pts, pix = dc.depth_to_points(depth, K, T_cam, sp['min_z'], sp['max_z'])
    cs0 = CloudSection(scn)
    s_look = cs0.s_look_from_tool(T_tool)
    res0 = cs0.measure(pts, s_look, pix)
    d0 = res0['section'] - m.section_fit(s_look, 0.4)
    scn_b = set_cam_bias(copy.deepcopy(scn), [0.2, 0.5, 1.0, -0.5])
    m_b, cs_b = PartErrorModel(scn_b), CloudSection(scn_b)
    res_b = cs_b.measure(pts, s_look, pix)
    assert res0['ok'] and res_b['ok']
    bias = np.array([0.2 * MM, 0.5 * MM, 0.0, 1.0 * DEG, -0.5 * DEG])
    assert np.allclose(m_b.section_fit(s_look, 0.4) - m.section_fit(s_look, 0.4), bias, atol=1e-9)
    assert np.allclose(res_b['section'] - res0['section'], bias, atol=1e-9)
    assert np.allclose(res_b['section'] - m_b.section_fit(s_look, 0.4), d0, atol=1e-9)


@pytest.mark.parametrize('fam', ('butt_v', 'pipe_girth'))
def test_cloud_section_off_estimate(fam):
    """홈이 추정 위치에서 좌우 3 mm·위 1.5 mm 비켜 있고 틈새가 넓어도(4 mm) 반대쪽 개선 면을 끌어가지 않는다.
    점군을 추정 이음매 좌표로 옮기면 좌우·높이만 그만큼 바뀌어야 한다."""
    scn = _scenario(fam, 3)
    scn['shape'].update(gap0=4 * MM, gap1=4 * MM)
    m, sp, K, T_cam, T_tool, depth = _wrist_frame(scn, 0.5)
    pts, pix = dc.depth_to_points(depth, K, T_cam, sp['min_z'], sp['max_z'])
    cs = CloudSection(scn)
    s_look = cs.s_look_from_tool(T_tool)
    ref = cs.measure(pts, s_look, pix)
    assert ref['ok'], ref.get('reason')
    R = cs.model.seam_est(np.array([s_look]))[1][0]
    shift = R[:, 1] * 3 * MM + R[:, 2] * 1.5 * MM
    res = cs.measure(pts + shift, s_look, pix)
    assert res['ok'], res.get('reason')
    d = res['section'] - ref['section']
    assert d[0] == pytest.approx(3 * MM, abs=0.05 * MM)
    assert d[1] == pytest.approx(1.5 * MM, abs=0.05 * MM)
    assert abs(d[2]) < 0.05 * MM and abs(d[3]) < 0.05 * DEG and abs(d[4]) < 0.1 * DEG
    assert ref['section'][2] == pytest.approx(m.section_fit(s_look, 0.5)[2], abs=0.3 * MM)
    assert ref['section'][2] > 3 * MM


def test_measure_rejects_wrong_face():
    """바닥·웹 면을 못 찾으면(점군이 평판 하나) 값을 내지 않는다."""
    scn = _scenario('fillet_t')
    cs = CloudSection(scn)
    p, R = cs.model.seam_est(np.array([0.5]))
    y, x = np.meshgrid(np.linspace(-0.02, 0.02, 60), np.linspace(-0.004, 0.004, 9))
    tilt = np.deg2rad(45)
    flat = p[0] + np.outer(x.ravel(), R[0][:, 0]) + np.outer(y.ravel() * np.cos(tilt), R[0][:, 1]) \
        + np.outer(y.ravel() * np.sin(tilt) + 0.004, R[0][:, 2])
    res = cs.measure(flat, 0.5)
    assert not res['ok']


def test_measure_rejects_face_with_few_points():
    """한 면에 점이 몇 개뿐이면 (먼 쪽 개선 면이 거의 가려짐) 그 몇 점으로 맞춘 면이 크게 기울 수 있어 값을 내지 않는다.
    Isaac pipe_hard에서 이런 장이 높이 +150 mm 같은 값을 냈다 (20261204-depth-section 3단계)."""
    scn = _scenario('butt_v', 2)
    m, sp, K, T_cam, T_tool, depth = _wrist_frame(scn, 0.5)
    pts, pix = dc.depth_to_points(depth, K, T_cam, sp['min_z'], sp['max_z'])
    cs = CloudSection(scn)
    s_look = cs.s_look_from_tool(T_tool)
    res = cs.measure(pts, s_look, pix)
    assert res['ok']
    P, lab = res['points'], res['labels']
    gone = {tuple(x) for x in np.round(P[lab == 0][12:], 9)}       # 왼쪽 개선 면 점을 12개만 남기고 지움
    keep = np.array([tuple(x) not in gone for x in np.round(pts, 9)])
    res2 = cs.measure(pts[keep], s_look, pix[keep])
    assert not res2['ok'] and res2['reason'] == 'face_missing' and res2['counts']['base'] == 12


def test_cloud_section_with_noise():
    """D405급 깊이 노이즈(0.13 mm)와 구멍 5%에서도 좌우·높이 0.1 mm, 작업각 0.1° 안."""
    scn = _scenario('fillet_t', 2)
    m, sp, K, T_cam, T_tool, depth = _wrist_frame(scn, 0.6)
    noisy = dc.depth_noise(depth, np.random.default_rng(0), 0.13 * MM, 0.05)
    pts, pix = dc.depth_to_points(noisy, K, T_cam, sp['min_z'], sp['max_z'])
    cs = CloudSection(scn)
    s_look = cs.s_look_from_tool(T_tool)
    res = cs.measure(pts, s_look, pix)
    d = res['section'] - m.section_fit(s_look, 0.6)
    assert res['ok'] and abs(d[0]) < 0.1 * MM and abs(d[1]) < 0.1 * MM and abs(d[3]) < 0.1 * DEG


def test_measure_fails_without_points():
    scn = _scenario('fillet_t')
    cs = CloudSection(scn)
    res = cs.measure(np.zeros((0, 3)), 0.5)
    assert not res['ok'] and np.isnan(res['section']).all()


def test_view_matrix_roundtrip():
    T = dc.make_T(dc.rpy_to_R((0.3, -0.2, 1.1)), (0.4, -0.1, 0.9))
    view = np.linalg.inv(T).T.ravel()            # USD 행벡터 규약의 월드→카메라 행렬을 펼친 것
    np.testing.assert_allclose(dc.T_from_view(view), T, atol=1e-12)


def test_depth_points_roundtrip():
    sp = dc.spec(dc.WRIST, width=64, height=48)
    K = dc.intrinsics(sp)
    T = dc.look_at((0.1, 0.0, 0.3), (0.12, 0.01, 0.0), (1.0, 0.0, 0.0))
    # 카메라 앞 평면 z_cam = 0.2 위 점들을 투영해 depth를 만들고 되돌림
    v, u = np.mgrid[0:48, 0:64]
    depth = np.full((48, 64), 0.2)
    pts, pix = dc.depth_to_points(depth, K, T)
    Pc = (pts - T[:3, 3]) @ T[:3, :3]
    np.testing.assert_allclose(Pc[:, 2], 0.2)
    np.testing.assert_allclose(Pc[:, 0] / Pc[:, 2] * K[0, 0] + K[0, 2], pix[:, 0], atol=1e-9)
    # 가운데 픽셀 광선은 광축 (cx = (W-1)/2)
    assert K[0, 2] == pytest.approx(31.5)
    # 최소 거리보다 가까운 값은 버림
    assert len(dc.depth_to_points(depth, K, T, min_z=0.25)[0]) == 0


def test_depth_u16_roundtrip():
    d = np.array([[0.0, 0.1, 0.123456], [np.nan, 0.7, 0.5]])
    q = dc.encode_depth_u16(d)
    assert q.dtype == np.uint16 and q[1, 0] == 0 and q[1, 1] == 0     # 측정 없음, 범위 밖(0.655 m 넘음)
    np.testing.assert_allclose(dc.decode_depth_u16(q)[0], [0.0, 0.1, 0.12346], atol=1e-8)


def test_wrist_mount_looks_at_lookahead():
    for az in np.radians([0.0, 90.0, -135.0]):
        T = dc.T_tool_wrist(dc.WRIST, az)
        aim = dc.aim_point_tool(dc.WRIST, az)
        ray = aim - T[:3, 3]
        assert np.linalg.norm(ray) > dc.WRIST['min_z']
        np.testing.assert_allclose(T[:3, 2], ray / np.linalg.norm(ray), atol=1e-12)
        assert T[2, 3] < 0                    # 토치 축 위쪽(툴 -z)에 있음
        np.testing.assert_allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-12)
        assert np.linalg.det(T[:3, :3]) == pytest.approx(1.0)


@pytest.mark.parametrize('fam', FAMILIES)
def test_fixed_camera_sees_seam(fam):
    m = PartErrorModel(_scenario(fam))
    T = dc.T_base_fixed(dc.FIXED, m)
    K = dc.intrinsics(dc.FIXED)
    for s in (0.0, 0.5, 1.0):
        p = m.seam_true(np.array([s]), 0.0)[0][0]
        pc = (p - T[:3, 3]) @ T[:3, :3]
        assert dc.FIXED['min_z'] < pc[2] < dc.FIXED['max_z']
        u, v = K[0, 0] * pc[0] / pc[2] + K[0, 2], K[1, 1] * pc[1] / pc[2] + K[1, 2]
        assert 0 <= u < dc.FIXED['width'] and 0 <= v < dc.FIXED['height']


def test_tool_offset_matches_follower_config():
    with open(os.path.join(REPO, 'weld_teleop', 'config', 'follower_opti3.yaml'), encoding='utf-8') as f:
        fo = yaml.safe_load(f)
    p = next(v['ros__parameters'] for v in fo.values() if 'tool_xyz' in v.get('ros__parameters', {}))
    np.testing.assert_allclose(dc.TOOL_XYZ, p['tool_xyz'])
    np.testing.assert_allclose(dc.TOOL_RPY, p['tool_rpy'])


def test_usd_layer_matches_assumptions():
    """장면 폴더의 depth_cameras.usda가 가정값(depth_camera.py)에서 만든 것과 같다 (바꿨으면 tools/make_depth_camera_layer.py)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location('mk', os.path.join(REPO, 'tools', 'make_depth_camera_layer.py'))
    mk = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mk)
    scene = os.path.join(REPO, 'assets', 'isaac', 'opti3_welding_scene')
    with open(os.path.join(scene, 'depth_cameras.usda'), encoding='utf-8') as f:
        assert f.read() == mk.camera_layer()
    with open(os.path.join(scene, 'posco_torch_depth.usda'), encoding='utf-8') as f:
        assert f.read() == mk.scene_with_cameras()
    assert dc.WRIST_PRIM.rsplit('/', 1)[1] in mk.camera_layer()
    assert dc.FIXED_PRIM.rsplit('/', 1)[1] in mk.camera_layer()


def test_compare_synthetic_end_to_end(tmp_path):
    """합성 기록(운동학 전문가 + numpy 광선 추적) → compare_depth: 손목·고정 파일 형식과 요약."""
    scn = _scenario('fillet_t', 3)
    p = tmp_path / 'scn' / 't_0001.json'
    p.parent.mkdir()
    save_scenario(scn, str(p))
    out = tmp_path / 'depth'
    synthetic([str(p)], str(out), period=20.0, roi=100, fixed_size=(160, 90), log=lambda *a: None)
    fixed = np.load(out / 'fixed' / 't_0001_r0.npz')
    for k in ('depth', 'K', 'T_base_cam', 'scenario', 'T_place', 's_arc'):    # 이음매 경로 모듈과 맞춘 키
        assert k in fixed.files
    assert fixed['depth'].dtype == np.float32 and (fixed['depth'] > 0).mean() > 0.02   # 모재만 그림 (바닥 없음)
    assert json.loads(str(fixed['scenario']))['geometry']['joint'] == 'fillet_t'
    summ = compare_main([str(out), '--episodes', str(out / 'episodes')])
    s = summ['fillet_t']
    assert s['ok'] >= 2
    assert abs(s['diff']['lateral']['max_abs']) < 0.02 and abs(s['diff']['height']['max_abs']) < 0.25
    assert 'diff_recorded' in s
    res = json.load(open(out / 'compare.json', encoding='utf-8'))
    assert res['files'][0]['episode'] == 't_0001.npz'


def test_stale_render_pose_detected():
    """Isaac camera_params가 첫 자세에 멈춰 있으면(관절은 움직임) 알아챈다 → compare가 관절 정기구학 자세를 쓴다."""
    from sim_errors.compare_depth import stale_render_pose
    T = np.repeat(np.eye(4)[None], 3, axis=0)
    q = np.zeros((3, 6))
    assert not stale_render_pose({'T_base_cam': T, 'q': q})
    q[1:, 0] = 0.1
    assert stale_render_pose({'T_base_cam': T, 'q': q})
    T[2, 0, 3] = 0.01
    assert not stale_render_pose({'T_base_cam': T, 'q': q})
