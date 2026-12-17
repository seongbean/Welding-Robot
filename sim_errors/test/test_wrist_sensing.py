"""렌더 손목 depth 센서 (sim_errors/wrist_sensing.py)와 최종 검증 묶음(make_scenarios --holdout) 시험. Isaac 없이 numpy 광선 추적."""
import copy

import numpy as np
import pytest
import yaml

from sim_errors import depth_camera as dc
from sim_errors.depth_section import CloudSection, raycast_depth, tack_triangles, workpiece_triangles
from sim_errors.expert import ScriptedExpert
from sim_errors.make_scenarios import DEFAULT_CFG, HOLDOUT_KEY, make_batch
from sim_errors.part_errors import DEG, MM, PartErrorModel, family_cfg
from sim_errors.wrist_sensing import IsaacWristFeed, RaycastWristFeed, live_path, load_live, save_live

UNIT = np.array([MM, MM, MM, DEG, DEG])


def _cfg(fam='fillet_t'):
    with open(DEFAULT_CFG, encoding='utf-8') as f:
        return family_cfg(yaml.safe_load(f), fam)


def _scn(fam='fillet_t', tacks=False, seed=5):
    scn = copy.deepcopy(make_batch(_cfg(fam), {'clean': 0, 'single': 0, 'mixed': 1, 'hard': 0}, seed=seed)[0][1])
    if not tacks:
        scn['shape']['tacks'] = []
    return scn


@pytest.mark.parametrize('fam', ['fillet_t', 'butt_v'])
def test_raycast_section_matches_computed(fam):
    """가접이 없으면 광선 추적 depth → 점군 단면 = 계산 단면 (좌우·높이 0.05 mm, 각도 0.3° 안)."""
    m = PartErrorModel(_scn(fam))
    ex = ScriptedExpert(m, np.eye(4), weld_only=True)
    f = RaycastWristFeed(period=0.0)
    f.start(m.scn)
    for s in (0.1, 0.4):
        f.capture(s, ex.seam_pose(s, s, ex.ex['standoff_mm'] * MM), s)
        (s_look, sec), = f.pop()
        assert abs((s_look - s) * m.L - m.scn['sensors']['laser_lookahead']) < 1 * MM
        d = np.abs(sec - m.section_fit(s_look, s)) / UNIT
        assert d[0] < 0.05 and d[1] < 0.05 and d[3] < 0.3, d
    assert f.summary()['ok_rate'] == 1.0


def test_tack_seen_only_at_look_point():
    """가접 높이는 측정 위치 앞뒤 ±1 mm만 본다: 가접 앞 4 mm에서 재면 0 (패치 ±5 mm 안에 가접이 있어도)."""
    scn = _scn('fillet_t', tacks=True)
    scn['shape']['tacks'] = [{'s': 0.5, 'length': 0.010, 'height': 0.0015}]
    m = PartErrorModel(scn)
    cs = CloudSection(scn)
    ex = ScriptedExpert(m, np.eye(4), weld_only=True)
    spec = dc.spec(dc.WRIST, roi=128)
    u0, v0, w, h = dc.roi_window(spec)
    K = dc.crop_K(dc.intrinsics(spec), u0, v0)
    tris = np.concatenate([workpiece_triangles(m, 0.0), tack_triangles(m, 0.0)])
    look = scn['sensors']['laser_lookahead'] / m.L
    out = {}
    for name, s_look in (('before', 0.5 - 0.009 / m.L), ('on', 0.5)):
        s = s_look - look
        T_tool = ex.seam_pose(s, 0.0, ex.ex['standoff_mm'] * MM)
        az = dc.wrist_azimuth(T_tool[:3, :3], m.seam_est(np.array([0.0]))[1][0][:, 0])
        T_cam = T_tool @ dc.T_tool_wrist(spec, az)
        aim = T_tool[:3, :3] @ dc.aim_point_tool(spec, az) + T_tool[:3, 3]
        depth = raycast_depth(tris, K, T_cam, w, h, center=aim, radius=0.03)
        pts, pix = dc.depth_to_points(depth, K, T_cam, spec['min_z'], spec['max_z'])
        out[name] = cs.measure(pts, cs.s_look_from_tool(T_tool), pix)
    assert out['before']['ok'] and out['before']['tack'] == 0.0
    assert out['on']['ok'] and abs(out['on']['tack'] - 1.5 * MM) < 0.3 * MM


def test_live_file_and_isaac_feed(tmp_path):
    """receiver 실시간 파일 → IsaacWristFeed: FK 자세로 잰 단면이 광선 추적 센서와 같고, 같은 장은 한 번만, 덮어쓴 장은 놓침."""
    scn = _scn('fillet_t')
    m = PartErrorModel(scn)
    ex = ScriptedExpert(m, np.eye(4), weld_only=True)
    s = 0.3
    T_tool = ex.seam_pose(s, s, ex.ex['standoff_mm'] * MM)
    ray = RaycastWristFeed(period=0.0)
    ray.start(m.scn)
    ray.capture(0.0, T_tool, s)
    (s_ref, sec_ref), = ray.pop()
    # receiver가 쓰는 것과 같은 파일: depth는 잘라 낸 영역, T_tcp_cam = 툴 장착 × 손목 자세
    depth = raycast_depth(ray._triangles(s), ray.K, T_tool @ ray.T_tool_cam, ray.w, ray.h,
                          center=T_tool[:3, :3] @ ray.aim_tool + T_tool[:3, 3], radius=0.03)
    q = np.arange(6) * 0.1
    T_tcp_cam = dc.T_tcp_tool() @ ray.T_tool_cam
    path = live_path(str(tmp_path / 'wrist_live'), 17)
    save_live(path, depth, ray.K, T_tcp_cam, q, 17, 0.5, s, ray.spec)
    rec = load_live(path)
    assert rec['seq'] == 17 and np.allclose(rec['q'], q) and abs(rec['depth'].max() - depth.max()) < 1e-5

    feed = IsaacWristFeed()
    feed.start(m.scn, fk=lambda qq: T_tool)
    msg = {'q': q, 'wrist': {'seq': 17, 'path': path, 'q': q.tolist(), 't': 0.5}}
    feed.on_reply(msg)
    feed.on_reply(msg)                       # 같은 장 알림이 여러 답장에 붙어 와도 한 번만
    got = feed.pop()
    assert len(got) == 1
    s_look, sec = got[0]
    assert abs(s_look - s_ref) < 1e-9
    assert np.all(np.abs(sec - sec_ref) / UNIT < 0.02)
    feed.on_reply({'wrist': {'seq': 17 + 8, 'path': path}})   # 같은 고리 칸이 덮어쓰이기 전 파일(번호 17)을 읽음 → 놓침
    assert feed.pop() == [] and feed.stats['missed'] == 1


def test_holdout_batch_is_disjoint_and_marked():
    """--holdout 묶음: 나눔 final, 이름 final_<묶음>_, 같은 seed라도 학습 묶음과 다른 오차. --range-scale은 범위를 넓힌다."""
    cfg = _cfg('fillet_corner')
    counts = {'clean': 0, 'single': 0, 'mixed': 6, 'hard': 2}
    train = make_batch(cfg, counts, seed=0)
    final = make_batch(cfg, counts, seed=0, holdout=True, suite='in')
    assert all(n.startswith('final_in_corner_') for n, _ in final)
    assert {s['episode']['split'] for _, s in final} == {'final'}
    assert all(s['episode']['holdout'] and s['episode']['suite'] == 'in' for _, s in final)
    for (_, a), (_, b) in zip(train, final):
        assert a['episode']['perturb_seed'] != b['episode']['perturb_seed']
        assert a['place'] != b['place']
    wide = make_batch(cfg, {'clean': 0, 'single': 0, 'mixed': 40, 'hard': 0}, seed=1, holdout=True, suite='x2',
                      range_scale=2.0)
    base = make_batch(cfg, {'clean': 0, 'single': 0, 'mixed': 40, 'hard': 0}, seed=1, holdout=True)
    span = lambda b: np.max([np.abs(s['place']['xyz']).max() for _, s in b])   # noqa: E731
    assert span(wide) > 1.3 * span(base)
    assert wide[0][1]['episode']['range_scale'] == 2.0 and HOLDOUT_KEY
