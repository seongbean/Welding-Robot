"""Isaac Sim 쪽: 에피소드 기록(.npz)을 다시 틀어 실제 이음매·추정 경로와 보정 출력을 3D 선으로 본다.

Isaac Sim 6.1 standalone 스크립트. Isaac Sim에 들어 있는 파이썬으로 실행한다 (추가 설치 없음, 실행기·receiver 필요 없음).
  C:\\isaacsim\\python.bat sim_bridge\\replay_in_isaac.py <기록.npz 또는 폴더> [--gain 5] [--speed 2]

- 장면(posco_torch.usd)을 열고 기록에 남은 시나리오(모재 배치, 실제로 쓴 추정 경로 icp)로 모재를 다시 놓는다.
  기록에 관절 실측(q_meas, Isaac 실행 기록)이 있으면 로봇을 그 관절값으로 움직인다 (물리로 따라가지 않고 순간 이동).
  운동학 실행 기록(관절 없음)은 로봇을 시작 자세에 두고 선만 그린다.
- 기록 전체를 재생한다. 전체 사이클 기록(--full-cycle)이면 홈 → 진입(approach) → 아크 켜기(arc_on) → 용접(weld) →
  크레이터(crater) → 후퇴(retract) → 대기(idle)와 일시정지·고장 단계가 다 나온다. 패널 둘째 줄과 콘솔에 단계·세부 단계
  (home, above, descend, lift 등)·아크 명령을 찍고, 단계가 바뀔 때마다 콘솔에 한 줄(전이 사건 포함)을 남긴다. 용접 밖 단계에서는
  보정 값 칸과 보정 벡터를 비우고 용접 자취는 그대로 둔다. 회색 선 = 토치 팁 실측 이동 경로 (실제 크기, 띄우지 않음).
  --weld-only면 예전처럼 용접 행만.
- 선 (sim_bridge/replay_paths.py): 빨강 = 실제 이음매, 파랑 = 추정 경로, 초록 = 경로 오차 보정 모델 출력,
  주황 = + 잔차 모델 출력, 자홍 = 최종(공유 제어 보정까지 더하고 한도를 적용한 합계), 흰색 = 실측 토치(위빙·토치 높이 뺌).
  초록·주황·자홍·흰색은 지금까지 지나온 자취, 빨강·파랑은 이음매 전체. 지금 위치에는 파랑 → 초록 → 주황 → 자홍
  순서로 이은 굵은 짧은 선(보정 벡터)을 그린다.
- --gain: 추정 경로 기준 좌우·높이 차이를 몇 배로 그릴지 (기본 5). 오차·보정이 0.1~5 mm라 1배로는 선 굵기에 묻힌다.
  모재·로봇은 실제 크기다.
- --lift: 모든 선(추정 경로 포함)을 이음매 높이 방향(필릿: 두 판의 이등분, 맞대기·파이프: 위)으로 같이 띄우는 높이 [mm].
  기본 auto = 키운 선이 모재에 묻히지 않고 가접 위로 지나가는 최소값 (기록마다 콘솔에 찍음). 선끼리의 상대 위치는 그대로이고
  띄운 만큼 토치 팁보다 위에 보인다. 0이면 이음매 위치 그대로 (묻힐 수 있음). --plates hide는 모재를 숨긴다.
- 값 패널(창 "Replay corrections"): 지금 행의 축별 값 [mm, mm, deg, deg] (정답, 경로 오차 보정 모델, 잔차 모델,
  공유 제어, 한도 후 합, 최종). 같은 표를 콘솔에도 0.5초마다 찍는다. 패널 글은 Kit 기본 글꼴에 한글이 없어 영어로 쓴다.
- Isaac 창의 일시정지(Pause)를 누르면 재생도 멈춘다. 끝나면 --hold초 기다린 뒤 다음 기록으로, 마지막 기록은 창을 닫을 때까지
  마지막 장면을 둔다 (--loop면 처음부터 다시, --exit-at-end면 끝냄). 시점은 Perspective 카메라를 이음매 쪽으로 맞춘다 (--no-view로 끔).
- depth 카메라를 쓰지 않으므로 선이 센서에 찍히는 문제는 없다 (실행 중 화면 표시와 다른 점).
"""
from __future__ import annotations

import argparse
import glob
import os
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_USD = os.path.join(REPO, 'assets', 'isaac', 'opti3_welding_scene', 'posco_torch.usd')

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('episodes', nargs='+', help='에피소드 기록 .npz 또는 그것이 든 폴더 (여러 개 가능)')
ap.add_argument('--only', help='파일 이름에 이 글자가 든 기록만')
ap.add_argument('--limit', type=int, help='앞에서 몇 개만')
ap.add_argument('--include-failed', action='store_true', help='.failed.npz 기록도 재생')
ap.add_argument('--gain', type=float, default=5.0, help='추정 경로 기준 좌우·높이 차이 배율 (기본 5)')
ap.add_argument('--lift', default='auto', help="선을 이음매 높이 방향으로 띄우는 높이 [mm] 또는 auto(기본: 모재에 안 묻히는 최소값)")
ap.add_argument('--plates', choices=('solid', 'hide'), default='solid', help='모재(판·가접) 표시: solid(기본) | hide')
ap.add_argument('--speed', type=float, default=1.0, help='재생 속도 배수 (시뮬레이션 시각 기준, 기본 1)')
ap.add_argument('--hold', type=float, default=3.0, help='기록 하나가 끝난 뒤 다음 기록까지 기다리는 시간 [s]')
ap.add_argument('--loop', action='store_true', help='마지막 기록 뒤 처음부터 다시')
ap.add_argument('--exit-at-end', action='store_true', help='마지막 기록이 끝나면 Isaac을 닫음')
ap.add_argument('--width', type=float, default=0.0006, help='선 굵기 [m] (기본 0.6 mm, 지금 위치의 보정 벡터는 2배)')
ap.add_argument('--weld-only', action='store_true',
                help='용접 구간(아크 ON)만 재생 (기본: 기록 전체. 전체 사이클 기록이면 홈 → 진입 → 아크 켜기 → 용접 → 크레이터 → 후퇴)')
ap.add_argument('--no-robot', action='store_true', help='관절 실측이 있어도 로봇을 움직이지 않음')
ap.add_argument('--no-panel', action='store_true', help='값 패널 창을 띄우지 않음')
ap.add_argument('--no-view', action='store_true', help='시점을 이음매 쪽으로 맞추지 않음')
ap.add_argument('--usd', default=DEFAULT_USD, help='posco_torch.usd 경로 (장면 폴더 구조 그대로)')
ap.add_argument('--prim', default='/World/indy')
ap.add_argument('--joints', default='joint0,joint1,joint2,joint3,joint4,joint5')
ap.add_argument('--base-link', default='/World/indy/link0', help='URDF base_frame(link0)에 해당하는 prim')
ap.add_argument('--tack-shape', choices=('capsule', 'ellipsoid'), default='capsule',
                help='가접 모양 (receiver --tack-shape와 같게: 최종 검증 기록은 ellipsoid)')
args = ap.parse_args()
if args.lift != 'auto':
    try:
        float(args.lift)
    except ValueError:
        ap.error('--lift는 숫자(mm) 또는 auto')


def find_files() -> list[str]:
    out = []
    for p in args.episodes:
        if os.path.isdir(p):
            out += sorted(glob.glob(os.path.join(glob.escape(p), '*.npz')))
        elif os.path.isfile(p):
            out.append(p)
        else:
            sys.exit(f'기록이 없습니다: {p}')
    if not args.include_failed:
        out = [f for f in out if not f.endswith('.failed.npz')]
    if args.only:
        out = [f for f in out if args.only in os.path.basename(f)]
    if args.limit:
        out = out[:args.limit]
    if not out:
        sys.exit('재생할 기록이 없습니다 (--only, --include-failed 확인)')
    return out


FILES = find_files()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({'headless': False})

import numpy as np  # noqa: E402
from isaacsim.core.api import World  # noqa: E402
from isaacsim.core.prims import SingleArticulation  # noqa: E402
from isaacsim.core.utils.stage import open_stage  # noqa: E402
from isaacsim.core.utils.types import ArticulationAction  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Usd, UsdGeom, Vt  # noqa: E402

sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from learning.features import load_episode  # noqa: E402
from replay_paths import CURVES, VALUES, episode_paths, seam_lines, value_table  # noqa: E402
from sim_errors.part_errors import PartErrorModel  # noqa: E402

COLORS = {'true': (1.0, 0.1, 0.1), 'est': (0.1, 0.3, 1.0), 'base': (0.1, 0.8, 0.2), 'residual': (1.0, 0.6, 0.0),
          'final': (0.9, 0.2, 0.9), 'measured': (0.95, 0.95, 0.95), 'tip': (0.45, 0.45, 0.45)}
PANEL_NAMES = {'truth': 'truth', 'base_c': 'path-error model', 'residual_c': 'residual model',
               'human_c': 'shared control', 'shared_c': 'res+shared (limited)', 'policy_c': 'final total'}
ROOT = '/World/replay'

args.usd = os.path.abspath(args.usd)
if not os.path.isfile(args.usd):
    sys.exit(f'장면 파일이 없습니다: {args.usd}')
if not open_stage(args.usd):
    sys.exit(f'장면 열기 실패: {args.usd}')
stage = omni.usd.get_context().get_stage()
PHYS_DT = 1.0 / 60.0
world = World(stage_units_in_meters=1.0, physics_dt=PHYS_DT, rendering_dt=PHYS_DT)
robot = world.scene.add(SingleArticulation(prim_path=args.prim, name='indy'))
JOINTS = args.joints.split(',')


def setup():
    world.reset()
    missing = [j for j in JOINTS if j not in robot.dof_names]
    if missing:
        sys.exit(f'{args.prim}에 없는 관절: {missing} (있는 관절: {robot.dof_names})')
    n = robot.num_dof
    robot.get_articulation_controller().set_gains(kps=np.full(n, 1e5), kds=np.full(n, 2e3))
    return [robot.dof_names.index(j) for j in JOINTS], robot.get_joint_positions().copy()


def base_matrix() -> Gf.Matrix4d:
    base = stage.GetPrimAtPath(args.base_link)
    if base.IsValid():
        return UsdGeom.Xformable(base).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    print(f'[replay] 경고: {args.base_link} 없음, 월드 원점 기준으로 그림')
    return Gf.Matrix4d(1.0)


def np_to_gf(T) -> Gf.Matrix4d:
    return Gf.Matrix4d(np.asarray(T, dtype=float).T.tolist())   # USD는 행벡터 규약


def make_curve(path: str, color, width: float):
    c = UsdGeom.BasisCurves.Define(stage, path)
    c.CreateTypeAttr('linear')
    c.CreateWidthsAttr([width])
    c.SetWidthsInterpolation(UsdGeom.Tokens.constant)
    c.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    c.CreateCurveVertexCountsAttr([0])
    c.CreatePointsAttr([])
    return c


def set_curve(c, P) -> None:
    P = np.asarray(P, dtype=float)
    P = P[np.isfinite(P).all(axis=1)] if len(P) else P
    if len(P) < 2:
        c.GetCurveVertexCountsAttr().Set([0])
        c.GetPointsAttr().Set(Vt.Vec3fArray())
        return
    c.GetCurveVertexCountsAttr().Set([len(P)])
    c.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(P.astype(np.float32)))


class Workpiece:
    """기록 시나리오의 모재 (link0 기준, 아크 진행도에 따른 변형). receiver의 Workpiece와 같은 메시·가접 (표시 전용)."""

    def __init__(self, model: PartErrorModel):
        self.model = model
        self.pts0, self.plate, counts, idx = model.nominal_meshes()
        self.meshes, self.tacks = [], []
        for pid, name, color in ((0, 'base_plate', (0.55, 0.57, 0.6)), (1, 'web_plate', (0.62, 0.6, 0.58))):
            sel = self.plate == pid
            remap = -np.ones(len(self.plate), dtype=int)
            remap[sel] = np.arange(sel.sum())
            k, f_counts, f_idx = 0, [], []
            for c in counts:
                face = idx[k:k + c]
                k += c
                if sel[face].all():
                    f_counts.append(int(c))
                    f_idx += remap[face].tolist()
            m = UsdGeom.Mesh.Define(stage, f'{ROOT}/workpiece/{name}')
            m.CreateFaceVertexCountsAttr(f_counts)
            m.CreateFaceVertexIndicesAttr(f_idx)
            m.CreateSubdivisionSchemeAttr('none')
            m.CreateDoubleSidedAttr(True)
            m.CreateDisplayColorAttr([Gf.Vec3f(*color)])
            self.meshes.append((m, sel))
        for i, t in enumerate(model.scn['shape']['tacks']):
            x = UsdGeom.Xform.Define(stage, f'{ROOT}/workpiece/tack{i}')
            op = x.AddTransformOp()
            if args.tack_shape == 'ellipsoid':
                c = UsdGeom.Sphere.Define(stage, f'{ROOT}/workpiece/tack{i}/bead')
                c.CreateRadiusAttr(1.0)
                c.AddScaleOp().Set(Gf.Vec3f(t['length'] / 2, t['height'], t['height']))
            else:
                c = UsdGeom.Capsule.Define(stage, f'{ROOT}/workpiece/tack{i}/bead')
                c.CreateAxisAttr('X')
                c.CreateRadiusAttr(t['height'])
                c.CreateHeightAttr(max(0.0, t['length'] - 2 * t['height']))
            c.CreateDisplayColorAttr([Gf.Vec3f(0.35, 0.3, 0.25)])
            self.tacks.append((op, t['s']))
        self.s_arc = None

    def update(self, s_arc: float) -> bool:
        if self.s_arc is not None and abs(s_arc - self.s_arc) < 2e-3:
            return False
        self.s_arc = s_arc
        P = self.model.deform_points(self.pts0, self.plate, s_arc).astype(np.float32)
        for m, sel in self.meshes:
            m.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(P[sel]))
        for op, s in self.tacks:
            p, R = self.model.seam_true(s, s_arc)
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R[0], p[0]
            op.Set(np_to_gf(T))
        return True


class Panel:
    """값 패널 (omni.ui 창). 만들지 못하면 콘솔 표만 쓴다."""

    def __init__(self):
        self.ok = False
        if args.no_panel:
            return
        try:
            import omni.ui as ui
            self.win = ui.Window('Replay corrections', width=560, height=300)
            self.cells = {}
            with self.win.frame:
                with ui.VStack(spacing=3):
                    self.head = ui.Label('')
                    self.phase = ui.Label('')
                    with ui.HStack(height=20):
                        ui.Label('[mm, mm, deg, deg]', width=190)
                        for a in ('lateral', 'height', 'work', 'travel'):
                            ui.Label(a, width=85)
                    for k in VALUES:
                        with ui.HStack(height=20):
                            ui.Label(PANEL_NAMES[k], width=190)
                            self.cells[k] = [ui.Label('-', width=85) for _ in range(4)]
                    ui.Label('lines: red true seam, blue estimated path, green path-error model, orange +residual, '
                             'magenta final, white measured torch (magnified, lifted together); '
                             'grey = torch tip path, real size (approach/retract)', word_wrap=True)
            self.ok = True
        except Exception as e:      # 패널은 보조: 실패해도 재생은 계속
            print(f'[replay] 값 패널을 만들지 못함 ({e}), 콘솔 표만 씁니다')

    def show(self, head: str, phase: str, vals: dict, i: int) -> None:
        """i < 0이면 값 칸을 비운다 (용접 밖 단계)."""
        if not self.ok:
            return
        self.head.text = head
        self.phase.text = phase
        for k in VALUES:
            for j, cell in enumerate(self.cells[k]):
                x = vals[k][i, j] if i >= 0 else np.nan
                cell.text = f'{x:+.2f}' if np.isfinite(x) else '-'


def look_at(P_world: np.ndarray) -> None:
    if args.no_view:
        return
    try:
        from isaacsim.core.utils.viewports import set_camera_view
        c = P_world.mean(axis=0)
        span = max(0.15, float(np.ptp(P_world, axis=0).max()))
        set_camera_view(eye=(c + np.array([0.9, -0.9, 0.8]) * span).tolist(), target=c.tolist(),
                        camera_prim_path='/OmniverseKit_Persp')
    except Exception as e:
        print(f'[replay] 시점 맞추기 실패 ({e})')


def to_world(T_wb: np.ndarray, P: np.ndarray) -> np.ndarray:
    return P @ T_wb[:3, :3].T + T_wb[:3, 3]


idx, full_q = setup()
base_m = base_matrix()
T_wb = np.array(base_m).T
panel = Panel()
print(f'[replay] 기록 {len(FILES)}개, 배율 x{args.gain:g}, 속도 x{args.speed:g}'
      + (', 용접 구간만' if args.weld_only else ', 기록 전체 (전체 사이클 기록이면 진입·후퇴 포함)'))
print('[replay] 선: 빨강 실제 이음매, 파랑 추정 경로, 초록 경로 오차 보정 모델, 주황 + 잔차 모델, 자홍 최종, 흰색 실측 토치, '
      '회색 토치 팁 이동 경로 (실제 크기)')


def phase_text(TL: dict, j: int) -> str:
    st = TL['stage'][j]
    ph = TL['phase'][j] or '-'
    return f'phase {ph}' + (f' / {st}' if st and st != ph else '') + f'   arc {"ON" if TL["arc"][j] else "off"}'


def load(path: str):
    rows, scn, meta = load_episode(path)
    P = episode_paths(rows, scn, gain=args.gain, lift=None if args.lift == 'auto' else float(args.lift) * 1e-3)
    if len(P['idx']) < 2:
        print(f'[replay] 건너뜀 (용접 행이 없음): {os.path.basename(path)}')
        return None
    TL = P['timeline']
    if args.weld_only:      # 예전처럼 용접 행만
        sel = TL['in_weld']
        TL = {k: v[sel] for k, v in TL.items()}
    TL['t'] = TL['t'] - TL['t'][0]
    if stage.GetPrimAtPath(ROOT).IsValid():
        stage.RemovePrim(ROOT)
    UsdGeom.Xform.Define(stage, ROOT).AddTransformOp().Set(base_m)
    model = PartErrorModel(scn)
    wp = Workpiece(model)
    if args.plates == 'hide':
        UsdGeom.Imageable(stage.GetPrimAtPath(f'{ROOT}/workpiece')).MakeInvisible()
    curves = {k: make_curve(f'{ROOT}/{k}', COLORS[k], args.width) for k in CURVES}
    curves['tip'] = make_curve(f'{ROOT}/tip', COLORS['tip'], args.width)
    vec = {k: make_curve(f'{ROOT}/now_{k}', COLORS[k], 2 * args.width) for k in ('base', 'residual', 'final')}
    q = None
    if 'q_meas' in rows and not args.no_robot:
        q = np.asarray(rows['q_meas'], dtype=float)
        if q.ndim != 2 or q.shape[1] != len(idx) or not np.isfinite(q).any():
            q = None
    if q is None:
        print('[replay] 관절 실측이 없어 로봇은 그대로 두고 선만 그립니다')
    look_at(to_world(T_wb, P['curves']['est']))
    res = meta.get('residual') if isinstance(meta.get('residual'), dict) else {}

    def short(p):     # 모델 파일 → 그 폴더 이름 (runs/<이름>/policy.pt)
        return os.path.basename(os.path.dirname(str(p).replace('\\', '/'))) or str(p) if p else '-'

    phases = list(dict.fromkeys(x for x in TL['phase'] if x))
    print(f'\n[replay] {os.path.basename(path)}: {len(TL["t"])}행 (용접 {len(P["idx"])}행), {TL["t"][-1]:.1f} s, '
          f'경로 오차 보정 모델 {meta.get("policy_tag") or short(meta.get("policy"))}, 잔차 {short(res.get("path"))}, '
          f'작업자 {meta.get("leader", "-")}, 카메라 보정 오차 {meta.get("cam_bias", "-")}, 결과 {meta.get("result", "-")}')
    print(f'[replay] 단계: {" → ".join(phases) or "-"}')
    print(f'[replay] 선 배율 x{args.gain:g}, 띄운 높이 {P["lift"] * 1e3:.1f} mm' + (' (auto)' if args.lift == 'auto' else ''))
    return {'name': os.path.basename(path), 'P': P, 'TL': TL, 'model': model, 'wp': wp, 'curves': curves, 'vec': vec,
            'q': q, 'seam_s_arc': None, 'wi_drawn': None, 'phase': None}


def draw(ep: dict, j: int) -> None:
    """시간표 j번째 행을 그린다: 로봇 관절, 모재 변형, 지나온 용접 자취, 지금 보정 벡터(용접 중만), 토치 팁 이동 경로."""
    P, TL = ep['P'], ep['TL']
    s_arc = float(TL['s_arc'][j])
    if ep['wp'].update(s_arc) or ep['seam_s_arc'] is None:
        lines = seam_lines(ep['model'], s_arc, gain=args.gain, lift=P['lift'])
        set_curve(ep['curves']['true'], lines['true'])
        set_curve(ep['curves']['est'], lines['est'])
        ep['seam_s_arc'] = s_arc
    wi = int(TL['weld_i'][j])
    if wi != ep['wi_drawn']:
        for k in ('base', 'residual', 'final', 'measured'):
            set_curve(ep['curves'][k], P['curves'][k][:wi + 1] if wi >= 0 else [])
        ep['wi_drawn'] = wi
    if TL['in_weld'][j] and wi >= 0:
        chain = [P['curves']['est'][wi]] + [P['curves'][k][wi] for k in ('base', 'residual', 'final')]
        for m, k in enumerate(('base', 'residual', 'final')):
            set_curve(ep['vec'][k], [chain[m], chain[m + 1]])
    else:
        for c in ep['vec'].values():
            set_curve(c, [])
    set_curve(ep['curves']['tip'], TL['tip'][:j + 1])
    row = int(TL['row'][j])
    if ep['q'] is not None and np.isfinite(ep['q'][row]).all():
        full_q[idx] = ep['q'][row]
        robot.set_joint_positions(full_q)
        robot.apply_action(ArticulationAction(joint_positions=full_q))


def run_episode(ep: dict) -> bool:
    """한 기록 재생. 창이 닫히면 False."""
    P, TL = ep['P'], ep['TL']
    t, n = TL['t'], len(TL['t'])
    t_play, wall_prev, t_print, j_drawn = 0.0, time.monotonic(), 0.0, -1
    end_wall = None
    global idx, full_q
    while app.is_running():
        now = time.monotonic()
        if world.is_stopped():                 # 창에서 Stop: Play를 누르면 로봇을 다시 잡고 이어서 재생
            world.step(render=True)
            if world.is_playing():
                idx, full_q = setup()
                j_drawn = -1
            wall_prev = time.monotonic()
            continue
        if world.is_playing():
            t_play += args.speed * (now - wall_prev)
        wall_prev = now
        j = max(0, int(min(n - 1, np.searchsorted(t, t_play, side='right') - 1)))
        if j != j_drawn:
            for jj in range(max(j_drawn + 1, 0), j + 1):      # 건너뛴 행의 단계 전이도 콘솔에 남김
                key = (TL['phase'][jj], TL['stage'][jj])
                if key != ep['phase'] or TL['event'][jj]:
                    ev = f' ({TL["event"][jj]})' if TL['event'][jj] else ''
                    print(f'[replay] t {t[jj]:6.1f} s  {phase_text(TL, jj)}{ev}', flush=True)
                    ep['phase'] = key
            draw(ep, j)
            j_drawn = j
        if now - t_print > 0.5:
            wi = int(TL['weld_i'][j]) if TL['in_weld'][j] else -1
            s_txt = f's {P["s"][wi]:.3f}' if wi >= 0 else f's_arc {TL["s_arc"][j]:.3f}'
            head = f'{ep["name"]}  t {t[j]:6.1f} s  {s_txt}  (lines x{args.gain:g}, lifted {P["lift"] * 1e3:.1f} mm)'
            panel.show(head, phase_text(TL, j), P['values'], wi)
            print(head + '  ' + phase_text(TL, j)
                  + ('\n  ' + '\n  '.join(value_table(P['values'], wi)) if wi >= 0 else ''), flush=True)
            t_print = now
        world.step(render=True)
        if j == n - 1:
            end_wall = end_wall or now
            if now - end_wall >= args.hold:
                return True
    return False


try:
    k = 0
    while app.is_running():
        ep = load(FILES[k])
        if ep is not None and not run_episode(ep):
            break
        k += 1
        if k >= len(FILES):
            if args.loop:
                k = 0
                continue
            break
    if not args.exit_at_end:
        print('[replay] 끝. 창을 닫으면 종료합니다 (마지막 장면 유지)', flush=True)
        while app.is_running():
            world.step(render=True)
except KeyboardInterrupt:
    pass
except BaseException:
    import traceback
    traceback.print_exc()
    sys.stderr.flush()
    sys.stdout.flush()
    raise
finally:
    app.close()
