"""렌더 손목 depth를 모델 관측(단면)으로 쓰는 센서 (numpy만 사용, Isaac 파이썬에서도 import).

지금까지 모델 실행기는 Isaac에서 돌려도 단면 관측을 계산 단면(part_errors.laser → section_fit: 실제 모재 면 위의 점을
직접 뽑아 평면 맞춤)으로 만들었다. 렌더 depth는 비교(compare_depth)에만 썼다. 최종 검증을 Isaac에서 하므로 관측도
렌더 영상에서 나와야 한다 (docs/final-validation.md). 이 모듈이 그 경로를 맡는다.

  손목 카메라 렌더 depth (Isaac receiver --wrist-live, 또는 numpy 광선 추적)
    → 찍은 순간 관절각의 정기구학 × 카메라 장착 자세로 점군 (Isaac camera_params 자세는 첫 장에 멈춰 있어 쓰지 않음)
    → CloudSection.measure (compare_depth와 같은 단면 측정, 로봇이 아는 값만 씀)
    → (측정 위치 진행도, 단면 5개) → 모델 단면 버퍼

센서 종류 (모델 실행기 --sensor)
- computed (기본): 예전과 같은 계산 단면. 이 모듈을 쓰지 않는다.
- render: Isaac receiver가 --wrist-live로 찍어 둔 손목 depth 파일을 받는다 (IsaacWristFeed). Isaac 실행기 전용.
- raycast: numpy 광선 추적으로 모재 메시와 가접 캡슐(receiver와 같은 모양)의 이상적 depth를 만든다 (RaycastWristFeed).
  Isaac 없이 운동학 평가에서 같은 단면 측정 경로를 시험한다. 토치·와이어 가림은 그리지 않는다.
렌더 depth는 이상적이므로 --render-noise-mm, --render-stereo(D405 스테레오 근사), --render-dropout으로 노이즈를 넣는다.

시작 구간 스캔(sensors.prescan)은 손목 카메라로 아크 전에 시작 30 mm를 훑는 동작인데, 실행기에는 그 동작이 없어
렌더 센서에서도 계산 단면으로 채운다 (알려진 차이, docs/final-validation.md "남은 차이").

실시간 파일 형식 (receiver → 실행기, 같은 PC): <depth>/wrist_live/<번호 % RING>.npz
  depth_u16 (h,w) [depth_scale m], depth_scale, K (3,3, 잘라 낸 영역 기준), T_tcp_cam (4,4), q (6,), seq, t, s_arc,
  min_z, max_z. receiver 답장에 'wrist': {'seq', 'path', 'q', 't'}를 붙여 마지막으로 찍은 장을 알린다.
"""
from __future__ import annotations

import math
import os
import time

import numpy as np

from . import depth_camera as dc
from .depth_section import TACK_SHAPES, CloudSection, raycast_depth, tack_triangles, workpiece_triangles
from .part_errors import MM

RING = 8                   # receiver가 돌려 쓰는 실시간 파일 수 (실행기가 늦게 읽어도 덮어쓰이지 않게)
D405_STEREO = {'baseline': 0.018, 'subpixel': 0.08}   # compare_depth와 같은 가정 (기준선 18 mm, 부화소 0.08 px)
SENSORS = ('computed', 'render', 'raycast')


# ----------------------------------------------------------------------------- 실시간 파일 (receiver 쪽에서도 씀)
def live_path(folder: str, seq: int) -> str:
    return os.path.join(folder, f'{int(seq) % RING}.npz')


def save_live(path: str, depth, K, T_tcp_cam, q, seq: int, t: float, s_arc: float, spec_used: dict,
              depth_scale: float = 1e-5) -> None:
    """손목 depth 한 장을 실행기가 읽을 파일로 쓴다. 다른 이름으로 쓴 뒤 바꿔 넣어 읽는 쪽이 덜 쓴 파일을 보지 않게 한다."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'wb') as f:
        np.savez(f, depth_u16=dc.encode_depth_u16(depth, depth_scale), depth_scale=depth_scale,
                 K=np.asarray(K, dtype=float), T_tcp_cam=np.asarray(T_tcp_cam, dtype=float),
                 q=np.asarray(q, dtype=float), seq=int(seq), t=float(t), s_arc=float(s_arc),
                 min_z=float(spec_used['min_z']), max_z=float(spec_used['max_z']))
    for k in range(20):          # Windows: 실행기가 같은 파일을 읽는 중이면 잠깐 막힐 수 있다
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.005 * (k + 1))
    raise PermissionError(f'실시간 손목 파일을 바꿔 넣지 못함: {path}')


def load_live(path: str) -> dict:
    with np.load(path, allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    out['depth'] = dc.decode_depth_u16(out.pop('depth_u16'), float(out['depth_scale']))
    out['seq'] = int(out['seq'])
    return out


# ----------------------------------------------------------------------------- 단면 측정
class WristSensor:
    """렌더 손목 depth 장 → (측정 위치 진행도, 단면 (5,) [m, rad]) 대기열. 모델 구동기가 pop()으로 꺼낸다.

    start(scn, fk)는 에피소드마다 (모재 배치·이음매 경로 모듈 반영 뒤) 부른다. fk(q) → 토치 팁(툴) 4×4 자세.
    noise_mm·stereo·dropout은 depth 노이즈 (compare_depth와 같은 모델)."""

    kind = 'render'

    def __init__(self, noise_mm: float = 0.0, stereo: bool = False, dropout: float = 0.0, stride: int = 1,
                 seed: int = 0, log=print):
        self.noise_mm, self.stereo, self.dropout, self.stride = float(noise_mm), bool(stereo), float(dropout), int(stride)
        self.seed = int(seed)
        self.log = log
        self.cs = None
        self.fk = None
        self.pending: list[tuple[float, np.ndarray]] = []
        self.stats: dict = {}

    def config(self) -> dict:
        return {'sensor': self.kind, 'noise_mm': self.noise_mm, 'stereo': self.stereo, 'dropout': self.dropout,
                'stride': self.stride}

    def start(self, scn: dict, fk=None, seed: int | None = None) -> None:
        self.cs = CloudSection(scn)
        self.fk = fk
        self.rng = np.random.default_rng([self.seed if seed is None else int(seed), 23])
        self.pending = []
        self.stats = {'frames': 0, 'ok': 0, 'reasons': {}, 'missed': 0, 'gap_held': 0}
        self.last_gap = None

    def measure(self, depth, K, T_base_cam, T_base_tool, min_z: float, max_z: float) -> tuple[float, np.ndarray, dict]:
        """한 장 → (s_look, 단면, measure 결과). 노이즈는 여기서 넣는다."""
        if self.noise_mm > 0 or self.stereo or self.dropout > 0:
            st = {**D405_STEREO, 'f_px': float(np.asarray(K)[0, 0])} if self.stereo else None
            depth = dc.depth_noise(depth, self.rng, self.noise_mm * MM, self.dropout, st)
        s_look = self.cs.s_look_from_tool(T_base_tool)
        pts, pix = dc.depth_to_points(depth, K, T_base_cam, min_z, max_z, self.stride)
        res = self.cs.measure(pts, s_look, pix)
        sec = np.array(res['section'], dtype=float)
        self.stats['frames'] += 1
        if res['ok']:
            self.stats['ok'] += 1
            # 가접이 측정 위치의 뿌리를 덮어 틈새가 안 보이면(가장 낮은 웹 점 = 가접 높이) 직전에 본 틈새를 이어 쓴다.
            # 계산 단면은 가접 아래 실제 틈새를 내고, 모델은 그것으로 학습했다.
            if res.get('gap_hidden') and self.last_gap is not None:
                sec[2] = self.last_gap
                self.stats['gap_held'] += 1
            elif not res.get('gap_hidden'):
                self.last_gap = float(sec[2])
        else:
            r = str(res.get('reason', 'fail'))
            self.stats['reasons'][r] = self.stats['reasons'].get(r, 0) + 1
        return s_look, sec, res

    def push(self, s_look: float, section: np.ndarray) -> None:
        self.pending.append((float(s_look), section))

    def pop(self) -> list[tuple[float, np.ndarray]]:
        out, self.pending = self.pending, []
        return out

    def summary(self) -> dict:
        st = dict(self.stats)
        n = st.get('frames', 0) - st.get('reasons', {}).get('out_of_seam', 0)   # 이음매 끝을 넘어 본 장은 빼고
        st['ok_rate'] = st['ok'] / n if n > 0 else float('nan')
        return {**self.config(), **st}


class IsaacWristFeed(WristSensor):
    """Isaac receiver(--wrist-live) 답장의 'wrist' 알림을 받아 그 파일을 읽고 단면을 잰다."""

    kind = 'render'

    def start(self, scn: dict, fk=None, seed: int | None = None) -> None:
        if fk is None:
            raise ValueError('렌더 센서는 관절 정기구학이 필요합니다 (fk(q) → 토치 팁 자세)')
        super().start(scn, fk, seed)
        self.last_seq = None

    def on_reply(self, msg: dict) -> None:
        """receiver 답장 하나. 새 손목 장이면 읽어서 잰다."""
        w = msg.get('wrist') if isinstance(msg, dict) else None
        if not isinstance(w, dict) or w.get('seq') is None or self.cs is None:
            return
        seq = int(w['seq'])
        if self.last_seq is not None and seq <= self.last_seq:
            return
        self.last_seq = seq
        try:
            rec = load_live(str(w['path']))
        except (OSError, ValueError, KeyError) as e:
            self.stats['missed'] += 1
            self.log(f'\n[렌더 센서] 손목 파일을 읽지 못함 {w.get("path")}: {e}')
            return
        if rec['seq'] != seq:          # 늦게 읽어 다음 장으로 덮어쓰임
            self.stats['missed'] += 1
            return
        q = np.asarray(rec['q'], dtype=float)
        T_tool = np.asarray(self.fk(q), dtype=float)
        T_cam = T_tool @ np.linalg.inv(dc.T_tcp_tool()) @ np.asarray(rec['T_tcp_cam'], dtype=float)
        s_look, sec, _ = self.measure(rec['depth'], np.asarray(rec['K'], dtype=float), T_cam, T_tool,
                                      float(rec['min_z']), float(rec['max_z']))
        self.push(s_look, sec)


class RaycastWristFeed(WristSensor):
    """numpy 광선 추적으로 손목 depth를 만들어 잰다 (Isaac 없이 운동학 평가에서). 카메라 가정값은 depth_camera.WRIST,
    장착 방향(azimuth)은 receiver처럼 첫 장의 토치 자세와 추정 경로 접선으로 정한다."""

    kind = 'raycast'

    def __init__(self, period: float = 0.25, roi: int = 128, radius: float = 0.03, tacks: bool = True,
                 tack_shape: str = 'capsule', **kw):
        super().__init__(**kw)
        self.tacks = bool(tacks)
        self.tack_shape = str(tack_shape)   # receiver --tack-shape와 같게
        self.period = float(period)
        self.radius = float(radius)        # 보는 점에서 이 거리 안 삼각형만 광선 추적 (속도)
        self.spec = dc.spec(dc.WRIST, roi=int(roi), period=self.period)
        u0, v0, self.w, self.h = dc.roi_window(self.spec)
        self.K = dc.crop_K(dc.intrinsics(self.spec), u0, v0)

    def config(self) -> dict:
        return {**super().config(), 'period': self.period, 'roi': int(self.spec['roi']), 'tack_shape': self.tack_shape}

    def start(self, scn: dict, fk=None, seed: int | None = None) -> None:
        super().start(scn, fk, seed)
        self.T_tool_cam = None
        self.next_t = 0.0
        self._tris = {}

    def _triangles(self, s_arc: float) -> np.ndarray:
        key = round(float(s_arc), 3)          # 변형은 진행도 0.001 단위로 다시 그림 (receiver는 0.002)
        if key not in self._tris:
            tris = workpiece_triangles(self.cs.model, key)
            if self.tacks:
                tris = np.concatenate([tris, tack_triangles(self.cs.model, key, shape=self.tack_shape)])
            self._tris = {key: tris}
        return self._tris[key]

    def capture(self, t: float, T_tool: np.ndarray, s_arc: float) -> bool:
        """주기가 됐으면 한 장 찍어 잰다. 찍었으면 True."""
        if self.cs is None or t + 1e-9 < self.next_t:
            return False
        self.next_t = t + self.period
        T_tool = np.asarray(T_tool, dtype=float)
        if self.T_tool_cam is None:
            t_seam = self.cs.model.seam_est(np.array([0.0]))[1][0][:, 0]
            az = dc.wrist_azimuth(T_tool[:3, :3], t_seam)
            self.T_tool_cam = dc.T_tool_wrist(self.spec, az)
            self.aim_tool = dc.aim_point_tool(self.spec, az)
        T_cam = T_tool @ self.T_tool_cam
        aim = T_tool[:3, :3] @ self.aim_tool + T_tool[:3, 3]
        depth = raycast_depth(self._triangles(s_arc), self.K, T_cam, self.w, self.h, center=aim, radius=self.radius)
        s_look, sec, _ = self.measure(depth, self.K, T_cam, T_tool, self.spec['min_z'], self.spec['max_z'])
        self.push(s_look, sec)
        return True


# ----------------------------------------------------------------------------- 실행기 옵션
def add_args(ap, kinds=SENSORS) -> None:
    g = ap.add_argument_group('단면 센서 (docs/final-validation.md)')
    g.add_argument('--sensor', choices=kinds, default='computed',
                   help='모델 단면 관측: computed = 계산 단면(기본, 예전과 같음), '
                        + ('render = Isaac 렌더 손목 depth (receiver --wrist-live 필요), ' if 'render' in kinds else '')
                        + ('raycast = numpy 광선 추적 depth' if 'raycast' in kinds else ''))
    g.add_argument('--render-noise-mm', type=float, default=0.0, help='렌더 depth에 넣을 고정 노이즈 표준편차 [mm]')
    g.add_argument('--render-stereo', action='store_true', help='스테레오 깊이 노이즈 근사 (D405 기준선 18 mm, 0.08 px)')
    g.add_argument('--render-dropout', type=float, default=0.0, help='픽셀 측정 구멍 확률')
    g.add_argument('--render-stride', type=int, default=1, help='점군을 만들 때 픽셀 간격 (속도)')
    if 'raycast' in kinds:
        g.add_argument('--raycast-period', type=float, default=0.25,
                       help='raycast 손목 장 주기 [s] (Isaac은 receiver --depth-period). 한 장 0.2~0.4 s CPU')
        g.add_argument('--raycast-roi', type=int, default=128, help='raycast 손목 영역 한 변 [픽셀] (128 = 약 33 mm)')
        g.add_argument('--raycast-tack-shape', choices=TACK_SHAPES, default='capsule',
                       help='raycast 가접 모양 (receiver --tack-shape와 같게). ellipsoid = 계산 단면과 같은 모양')


def from_args(args, log=print) -> WristSensor | None:
    """--sensor computed면 None (예전 경로)."""
    kind = getattr(args, 'sensor', 'computed')
    kw = dict(noise_mm=args.render_noise_mm, stereo=args.render_stereo, dropout=args.render_dropout,
              stride=args.render_stride, log=log)
    if kind == 'render':
        return IsaacWristFeed(**kw)
    if kind == 'raycast':
        return RaycastWristFeed(period=args.raycast_period, roi=args.raycast_roi,
                                tack_shape=getattr(args, 'raycast_tack_shape', 'capsule'), **kw)
    return None


def spec_dict(args) -> dict | None:
    """프로세스 사이로 넘길 센서 설정 (운동학 병렬 평가). None = computed."""
    if getattr(args, 'sensor', 'computed') == 'computed':
        return None
    return {'sensor': args.sensor, 'noise_mm': args.render_noise_mm, 'stereo': args.render_stereo,
            'dropout': args.render_dropout, 'stride': args.render_stride,
            'period': getattr(args, 'raycast_period', 0.25), 'roi': getattr(args, 'raycast_roi', 128),
            'tack_shape': getattr(args, 'raycast_tack_shape', 'capsule')}


def from_dict(d: dict | None, log=print) -> WristSensor | None:
    if not d:
        return None
    kw = dict(noise_mm=d.get('noise_mm', 0.0), stereo=d.get('stereo', False), dropout=d.get('dropout', 0.0),
              stride=d.get('stride', 1), log=log)
    if d['sensor'] == 'raycast':
        return RaycastWristFeed(period=d.get('period', 0.25), roi=d.get('roi', 128),
                                tack_shape=d.get('tack_shape', 'capsule'), **kw)
    if d['sensor'] == 'render':
        return IsaacWristFeed(**kw)
    return None


def nan_section() -> np.ndarray:
    return np.full(5, math.nan)
