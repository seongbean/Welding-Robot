"""seam_path: CAD, 최근접, ICP, 국소 단면, 캡처 파일, 비교 CLI. 빠르게 돌도록 저해상도 카메라를 쓴다."""
import copy
import json
import math

import numpy as np
import pytest
import yaml

from seam_path.cad import PartCAD, default_cad_gap, geometry_from_cfg
from seam_path.extract import estimate_seam, local_sections
from seam_path.icp import VoxelNN, _inv
from seam_path.io import depth_to_points, load_capture, save_capture
from seam_path.synth import PART_CFG, load_camera_cfg, synth_capture
from sim_errors.part_errors import PartErrorModel, R_to_rotvec, family_cfg, sample_scenario, zero_errors

MM, DEG = 1e-3, math.pi / 180
FAMILIES = ('fillet_t', 'fillet_corner', 'butt_v', 'pipe_girth')


@pytest.fixture(scope='module')
def part_cfg():
    with open(PART_CFG, encoding='utf-8') as f:
        return yaml.safe_load(f)


@pytest.fixture(scope='module')
def cam_cfg():
    c = load_camera_cfg()
    c['camera'].update(width=640, height=360)       # 테스트용 저해상도 (픽셀 약 2 mm)
    return c


def _clean(cam_cfg):
    c = copy.deepcopy(cam_cfg)
    c['noise'] = {'sigma_mm': 0.0, 'dropout': 0.0, 'specular_blobs': [0, 0], 'occluders': [0, 0],
                  'flying_pixel': 0.0, 'grazing_deg': 85}
    return c


def _scenario(part_cfg, fam, seed=0, rigid_only=False):
    scn = sample_scenario(family_cfg(part_cfg, fam), np.random.default_rng(seed), seed=seed)
    if rigid_only:     # 배치 오차만 남김
        place = scn['place']
        scn = zero_errors(scn)
        scn['place'] = place
    return scn


@pytest.mark.parametrize('fam', FAMILIES)
def test_cad_matches_part_model(part_cfg, fam):
    geom = geometry_from_cfg(part_cfg, fam)
    cad = PartCAD(geom, default_cad_gap(part_cfg, fam))
    V, F, tplate = cad.mesh()
    assert len(F) == len(tplate) and F.max() < len(V)
    P, N, _ = cad.surface_points(3 * MM)
    assert np.allclose(np.linalg.norm(N, axis=1), 1.0)
    # 바깥 법선: 표면 점에서 법선 쪽으로 조금 나간 점은 CAD 안이 아니어야 한다 → 가장 가까운 표면 점이 자기 자신 근처
    nn = VoxelNN(P, 5 * MM)
    _, d_out = nn.query(P + N * 1 * MM)
    assert np.median(d_out) > 0.5 * MM
    # 명목 이음매는 part_errors 것과 같다
    s = np.linspace(0, 1, 5)
    Pn, Rn = cad.seam(s)
    ref = PartErrorModel(cad.model.scn).nominal(s)
    assert np.allclose(Pn, ref[0]) and np.allclose(Rn, ref[1])
    # 펼친 좌표: 명목 이음매는 (sL, 0, 0)
    flat = cad.to_flat(Pn)
    assert np.allclose(flat, np.stack([s * cad.L, 0 * s, 0 * s], -1), atol=1e-9)


def test_voxel_nn_matches_brute_force():
    rng = np.random.default_rng(0)
    M = rng.uniform(0, 0.05, size=(3000, 3))
    q = rng.uniform(0, 0.05, size=(500, 3))
    idx, dist = VoxelNN(M, 0.004).query(q)
    d_all = np.linalg.norm(q[:, None] - M[None], axis=-1)
    ok = idx >= 0
    assert ok.mean() > 0.9
    assert np.allclose(dist[ok], d_all[ok].min(axis=1))
    assert np.all(d_all[~ok].min(axis=1) > 0.004)        # 못 찾은 것은 셀 크기보다 멀다


def test_capture_roundtrip(tmp_path, part_cfg, cam_cfg):
    scn = _scenario(part_cfg, 'fillet_t')
    cap = synth_capture(scn, np.random.default_rng(1), cam_cfg)
    p = save_capture(tmp_path / 'c.npz', **cap)
    back = load_capture(p)
    assert back['scenario']['seed'] == scn['seed'] and back['s_arc'] == 0.0
    assert np.allclose(back['T_place'], cap['T_place'])
    pts = depth_to_points(cap['depth'], cap['K'], cap['T_base_cam'])
    assert np.allclose(back['points'], pts, atol=1e-6) and len(pts) > 1000
    assert np.allclose(back['cam_pos'], cap['T_base_cam'][:3, 3])


@pytest.mark.parametrize('fam', ('fillet_t', 'butt_v'))
def test_icp_recovers_rigid_pose(part_cfg, cam_cfg, fam):
    """형상 오차 없이 배치 오차만 있는 모재, 노이즈 없는 캡처: ICP가 실제 자세를 되찾는다."""
    scn = _scenario(part_cfg, fam, seed=3, rigid_only=True)
    scn['shape']['gap0'] = scn['shape']['gap1'] = default_cad_gap(part_cfg, fam)
    cap = synth_capture(scn, np.random.default_rng(1), _clean(cam_cfg))
    P = depth_to_points(cap['depth'], cap['K'], cap['T_base_cam'])
    cad = PartCAD(scn['geometry'], default_cad_gap(part_cfg, fam))
    est = estimate_seam(P, cad, np.asarray(scn['T_nominal']), view_point=cap['T_base_cam'][:3, 3])
    E = _inv(cap['T_place']) @ est.T
    assert np.linalg.norm(E[:3, 3]) < 0.1 * MM
    assert np.linalg.norm(R_to_rotvec(E[:3, :3])) < 0.02 * DEG
    assert est.icp.n_frozen == 0
    # 강체 경로 = 실제 이음매
    pt, _ = PartErrorModel(json.loads(json.dumps(scn))).seam_true(est.s, 0.0)
    assert np.abs(est.p - pt).max() < 0.15 * MM


def test_pipe_axis_rotation_is_frozen(part_cfg, cam_cfg):
    """관 원주는 축 둘레 회전을 점군이 못 잡는다: 그 방향은 명목 배치에 남고 좌우·높이는 맞는다."""
    scn = _scenario(part_cfg, 'pipe_girth', seed=2, rigid_only=True)
    scn['place']['rpy'] = [0.0, 0.8 * DEG, 0.0]           # 모재 y = 관 축 둘레 0.8°
    scn['shape']['gap0'] = scn['shape']['gap1'] = default_cad_gap(part_cfg, 'pipe_girth')
    cap = synth_capture(scn, np.random.default_rng(1), _clean(cam_cfg))
    P = depth_to_points(cap['depth'], cap['K'], cap['T_base_cam'])
    cad = PartCAD(scn['geometry'], default_cad_gap(part_cfg, 'pipe_girth'))
    est = estimate_seam(P, cad, np.asarray(scn['T_nominal']), view_point=cap['T_base_cam'][:3, 3])
    assert est.icp.n_frozen >= 1
    E = _inv(cap['T_place']) @ est.T
    rv = R_to_rotvec(E[:3, :3])
    assert abs(abs(rv[1]) - 0.8 * DEG) < 0.1 * DEG          # 축 둘레는 배치 오차 그대로
    assert abs(rv[0]) < 0.05 * DEG and abs(rv[2]) < 0.05 * DEG
    # 추정 경로는 실제 원 위에 있다 (이음매 방향으로만 밀림): 좌우·높이 성분이 작다
    pt, _ = PartErrorModel(json.loads(json.dumps(scn))).seam_true(est.s, 0.0)
    e = np.einsum('nji,nj->ni', est.R, pt - est.p)
    assert np.abs(e[:, 1:]).max() < 0.2 * MM
    assert est.std[:, 0].max() > 1.0 * MM                  # 이음매 방향 불확실성이 크게 나온다


@pytest.mark.parametrize('fam', FAMILIES)
def test_local_sections_follow_shape_errors(part_cfg, cam_cfg, fam):
    """실제 자세를 알 때(ICP와 분리) 국소 단면 맞춤이 형상 오차를 포함한 실제 이음매·틈새를 잰다 (노이즈 없음, 기본 해상도)."""
    scn = _scenario(part_cfg, fam, seed=5)
    cap = synth_capture(scn, np.random.default_rng(1), _clean(load_camera_cfg()))
    P = depth_to_points(cap['depth'], cap['K'], cap['T_base_cam'])
    cad = PartCAD(scn['geometry'], default_cad_gap(part_cfg, fam))
    s = np.linspace(0.1, 0.9, 9)
    gap, off = local_sections(cad, cap['T_place'], P, s)
    m = PartErrorModel(json.loads(json.dumps(scn)))
    pt, _ = m.seam_true(s, 0.0)
    Rp = np.einsum('ij,njk->nik', m.T_place[:3, :3], cad.seam(s)[1])
    p0 = cad.seam(s)[0] @ m.T_place[:3, :3].T + m.T_place[:3, 3]      # 강체 경로 = T_place · p_nom
    e = np.einsum('nji,nj->ni', Rp, pt - p0)
    ok = np.isfinite(off).all(axis=1)
    assert ok.mean() >= 0.7
    assert np.abs(off[ok] - e[ok, 1:]).max() < 0.25 * MM
    if cad.butt:
        g = gap - m.gap(s, 0.0)
        assert np.nanmax(np.abs(g)) < 0.2 * MM
    else:
        assert np.isnan(gap).all()                         # 필릿 틈새는 고정 카메라로 재지 않음


def test_compare_cli_synthetic(tmp_path, cam_cfg):
    from seam_path import compare
    cfg = tmp_path / 'cam.yaml'
    cfg.write_text(yaml.safe_dump(cam_cfg), encoding='utf-8')
    compare.main(['--synthetic', '1', '--family', 'butt_v', '--camera-cfg', str(cfg), '--train-samples', '20',
                  '--out', str(tmp_path / 'icp')])
    rep = json.loads((tmp_path / 'icp' / 'icp_report.json').read_text(encoding='utf-8'))
    s = rep['families']['butt_v']
    assert s['n'] == 1 and s['lateral']['measured'] and s['lateral']['training']
    assert (tmp_path / 'icp' / 'icp_report.md').is_file()
    assert not (tmp_path / 'icp' / '_tmp').exists()


def test_compare_exp_reads_isaac_fixed_captures(tmp_path, monkeypatch, part_cfg, cam_cfg):
    """--exp만 주면 합성 captures/와 Isaac 렌더 고정 카메라 depth/fixed/(receiver --depth-out)를 모두 읽는다."""
    from common import paths
    from seam_path import compare
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path / 'outputs'))
    exp = '20261204-test'
    for sub, fam in (('captures/butt_v', 'butt_v'), ('depth/fixed', 'fillet_t')):
        c = synth_capture(_scenario(part_cfg, fam), np.random.default_rng(0), _clean(cam_cfg))
        save_capture(paths.exp_dir(exp) / sub / f'{fam}_0000.npz', **c)
    cfg = tmp_path / 'cam.yaml'
    cfg.write_text(yaml.safe_dump(cam_cfg), encoding='utf-8')
    compare.main(['--exp', exp, '--camera-cfg', str(cfg), '--train-samples', '20', '--stride', '2'])
    rep = json.loads((paths.exp_dir(exp, 'icp') / 'icp_report.json').read_text(encoding='utf-8'))
    assert set(rep['families']) == {'butt_v', 'fillet_t'}


def test_compare_synth_pairs_same_scenario(tmp_path, part_cfg, cam_cfg):
    """렌더 캡처 자리에 같은 config로 만든 노이즈 없는 합성 캡처를 두면 짝 비교(렌더 − clean)가 0이다."""
    from seam_path import compare_synth
    cfg = tmp_path / 'cam.yaml'
    cfg.write_text(yaml.safe_dump(cam_cfg), encoding='utf-8')
    c = synth_capture(_scenario(part_cfg, 'butt_v'), None, cam_cfg, clean=True)
    save_capture(tmp_path / 'caps' / 'butt_v_0000.npz', **c)
    compare_synth.main(['--captures', str(tmp_path / 'caps'), '--camera-cfg', str(cfg), '--noisy', '1',
                        '--stride', '2', '--out', str(tmp_path / 'pair')])
    rep = json.loads((tmp_path / 'pair' / 'pair_report.json').read_text(encoding='utf-8'))
    row = rep['captures'][0]
    assert row['cam_pose_diff'][0] < 1e-6
    assert max(row['render_vs_clean'][k] for k in ('lateral', 'height', 'along')) < 1e-3   # mm
    assert len(row['noisy']) == 1 and rep['families']['butt_v']['n'] == 1
    assert (tmp_path / 'pair' / 'pair_report.md').is_file()
