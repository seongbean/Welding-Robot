"""실행 때 이음매 경로: 모델 실행기가 추정 경로를 시나리오의 ICP 잔차 대신 이음매 경로 모듈에서 받는다 (선택).

지금까지 모델 실행기(운동학 평가, Isaac 모델·공유 제어·전체 사이클)는 추정 경로를 시나리오에서 바로 만들었다:
p_est(s) = T_place · scn['icp'] · p_nom(s) (sim_errors.part_errors, 잔차는 make_scenarios가 뽑거나 fill_icp가 채운 값).
--seam-path를 주면 에피소드를 시작하기 전에 고정 카메라 점군 → ICP(estimate_seam) → 강체 경로를 계산해 그것을 추정 경로로 쓴다.

- scenario (기본): 예전 그대로. 시나리오의 icp를 쓴다.
- synth: 합성 고정 카메라 캡처(synth.py, 노이즈는 config/cell_camera.yaml 가정치). 난수는 (--seam-seed, 시나리오 이름)이라
  같은 시나리오면 fill_icp와 같은 점군이 나온다 (fill_icp로 채운 잔차를 실행 때 다시 계산하는 것과 같음).
- synth-clean: 노이즈·구멍·가림 없는 합성 캡처 (형상 오차 몫만, Isaac 렌더와 0.03 mm 안으로 같음: 20261217-render-icp).
- capture: 캡처 파일. Isaac 실행기는 receiver(--exp 또는 --depth-out)의 고정 카메라가 에피소드마다 찍는 파일
  <폴더>/fixed/<시나리오 이름>_r<reset_id>.npz를 기다려 읽는다. 운동학 실행기는 --seam-captures 폴더(하위 폴더 포함)에서
  <이름>.npz 또는 <이름>_r*.npz 중 가장 최근 것을 쓴다 (예: Isaac 실행에서 찍은 렌더 캡처를 운동학 평가에 다시 씀).

모델 관측은 그대로다 (단면은 추정 경로 좌표계, 토치 자세 없음). 바뀌는 것은 추정 경로 T_est 하나뿐이고, 그것을
모재 좌표계 잔차 inv(T_place) · T_icp로 바꿔 scn['icp']에 쓴다. 그래서 기록에 저장되는 시나리오로 다시 계산하는 정답·오차
(episode_metrics 등)도 같은 추정 경로를 쓴다. 원래 값과 ICP 요약은 scn['seam_path']에 남는다.
경로는 강체 경로 p(s) = T_icp · p_nom(s)다. 국소 단면 어긋남(est.local, p_local)은 기록만 하고 경로에 더하지 않는다
(base-v1은 강체 추정 경로 좌표계의 정답으로 학습했다).
"""
from __future__ import annotations

import copy
import json
import math
import os
import zlib
from pathlib import Path

import numpy as np
import yaml

from sim_errors.part_errors import PartErrorModel, R_to_rotvec

from .cad import PartCAD, default_cad_gap
from .compare import rigid_metrics
from .extract import estimate_seam
from .icp import _inv
from .io import depth_to_points, load_capture
from .synth import CFG_PATH, PART_CFG, load_camera_cfg, synth_capture

MM, DEG = 1e-3, math.pi / 180
MODES = ('scenario', 'synth', 'synth-clean', 'capture')
SOURCE = 'seam_path.runtime'


class SeamPathSource:
    """실행기가 에피소드마다 부르는 추정 경로 공급자. 프로세스 사이에 넘길 수 있게 설정 값만 들고, config는 처음 쓸 때 읽는다."""

    def __init__(self, mode: str = 'scenario', captures: str | None = None, seed: int = 0,
                 camera_cfg: str | os.PathLike = CFG_PATH, part_cfg: str | os.PathLike = PART_CFG, stride: int = 1,
                 wait: float = 60.0):
        if mode not in MODES:
            raise ValueError(f'알 수 없는 --seam-path {mode!r} (가능: {", ".join(MODES)})')
        self.mode = mode
        self.captures = str(captures) if captures else None
        self.seed = int(seed)
        self.camera_cfg = str(camera_cfg)
        self.part_cfg = str(part_cfg)
        self.stride = int(stride)
        self.wait = float(wait)
        self._cam = None
        self._part = None

    @property
    def active(self) -> bool:
        return self.mode != 'scenario'

    def config(self) -> dict:
        """기록용 설정 (manifest, eval.json)."""
        from common import paths
        return {'mode': self.mode, 'captures': self.captures, 'seed': self.seed, 'stride': self.stride,
                'camera_cfg_sha256': paths.file_sha256(self.camera_cfg) if self.mode.startswith('synth') else None,
                'part_cfg_sha256': paths.file_sha256(self.part_cfg)}

    def __getstate__(self):
        d = dict(self.__dict__)
        d['_cam'] = d['_part'] = None
        return d

    # --- config
    def cam_cfg(self) -> dict:
        if self._cam is None:
            self._cam = load_camera_cfg(self.camera_cfg)
        return self._cam

    def part_cfg_dict(self) -> dict:
        if self._part is None:
            with open(self.part_cfg, encoding='utf-8') as f:
                self._part = yaml.safe_load(f)
        return self._part

    # --- 캡처
    def rng(self, name: str) -> np.random.Generator:
        """합성 노이즈 난수: fill_icp와 같은 규칙 ([seed, crc32(이름)])."""
        return np.random.default_rng([self.seed, zlib.crc32(name.encode())])

    def find_capture(self, name: str) -> str:
        """운동학 실행기의 capture: --seam-captures 폴더(하위 포함)에서 이 이름의 캡처 (손목 기록은 뺌, 가장 최근 것)."""
        if not self.captures:
            raise ValueError('--seam-path capture에는 캡처 폴더(--seam-captures 또는 --exp)가 필요합니다')
        root = Path(self.captures)
        found = [p for pat in (f'{name}.npz', f'{name}_r*.npz') for p in root.rglob(pat) if 'wrist' not in p.parts]
        if not found:
            raise FileNotFoundError(f'{root} 아래에 {name}의 고정 카메라 캡처(.npz)가 없습니다')
        return str(max(found, key=lambda p: p.stat().st_mtime))

    def capture_for(self, scn: dict, name: str) -> dict:
        """이 시나리오(배치 반영)의 캡처 dict: points, cam_pos, scenario, T_place, path."""
        if self.mode in ('synth', 'synth-clean'):
            cap = synth_capture(scn, self.rng(name), self.cam_cfg(), clean=self.mode == 'synth-clean')
            cap['points'] = depth_to_points(cap['depth'], cap['K'], cap['T_base_cam'], self.stride)
            cap['cam_pos'] = np.asarray(cap['T_base_cam'])[:3, 3]
            cap['scenario'] = json.loads(cap['scenario'])
            cap['path'] = None
            return cap
        if self.mode == 'capture':
            return load_capture(self.find_capture(name), self.stride)
        raise ValueError('scenario 모드는 캡처가 없습니다')

    # --- 추정
    def estimate(self, scn: dict, cap: dict):
        """캡처 하나 → (모재 좌표계 잔차 E = inv(T_place_cap) · T_icp (4,4), SeamEstimate).
        ICP 초기값은 캡처 때의 명목 배치(캡처 시나리오의 T_nominal)라, 다른 배치에서 찍은 캡처도 잔차는 그대로 맞다."""
        cs = cap.get('scenario') or scn
        geo = scn['geometry']
        if cs['geometry'] != geo:
            raise ValueError(f'{cap.get("path")}: 캡처의 시나리오 치수가 실행 시나리오와 다릅니다')
        if cap.get('T_place') is None:
            raise ValueError(f'{cap.get("path")}: T_place가 없습니다')
        joint = geo.get('joint', 'fillet_t')
        cad = PartCAD(geo, default_cad_gap(self.part_cfg_dict(), joint))
        est = estimate_seam(cap['points'], cad, np.asarray(cs['T_nominal'], dtype=float), view_point=cap.get('cam_pos'))
        E = _inv(np.asarray(cap['T_place'], dtype=float)) @ est.T
        return E, est

    def apply(self, model: PartErrorModel, name: str, cap: dict | None = None) -> dict | None:
        """모델의 추정 경로를 이음매 경로 모듈 값으로 바꾼다 (model.scn['icp'], scn['seam_path'], T_est). 반환: 요약 dict.
        scenario 모드면 아무것도 안 하고 None."""
        if not self.active:
            return None
        if cap is None:
            cap = self.capture_for(model.scn, name)
        E, est = self.estimate(model.scn, cap)
        scn = model.scn
        before = copy.deepcopy(scn.get('seam_path', {}).get('scenario_icp', scn['icp']))
        scn['icp'] = {'xyz': E[:3, 3].tolist(), 'rotvec': R_to_rotvec(E[:3, :3]).tolist()}
        model.set_nominal(scn['T_nominal'])          # T_est = T_place · 새 잔차
        s = est.icp.summary()
        gap = est.gap[np.isfinite(est.gap)]
        loc = est.local[np.isfinite(est.local).all(axis=1)]
        info = {
            'source': SOURCE, 'mode': self.mode, 'capture': cap.get('path'), 'seed': self.seed if self.mode != 'capture' else None,
            'scenario_icp': before,
            'icp': {k: s[k] for k in ('rmse_mm', 'inlier_frac', 'n_points', 'iterations', 'converged', 'n_frozen')},
            'metrics': rigid_metrics(model, model.T_place, model.T_est),        # 실제 배치 대비 (compare.py 지표)
            'gap_mm': float(np.median(gap) / MM) if len(gap) else None,
            'local_rms_mm': (np.sqrt(np.mean(loc ** 2, axis=0)) / MM).tolist() if len(loc) else None,
        }
        scn['seam_path'] = info
        return info


def add_args(ap, isaac: bool = False) -> None:
    """실행기 명령줄 옵션. 기본(scenario)이면 예전과 똑같다."""
    g = ap.add_argument_group('이음매 경로 (seam_path.runtime)')
    g.add_argument('--seam-path', choices=MODES, default='scenario',
                   help='추정 경로: scenario(시나리오 icp, 기본) | synth | synth-clean(합성 고정 카메라 → ICP) | capture'
                        + (' (receiver 고정 카메라가 찍는 렌더 캡처)' if isaac else ' (캡처 파일)'))
    g.add_argument('--seam-captures', help=('receiver depth 기록 폴더 (receiver --depth-out, 기본 --exp면 <실험>/depth)' if isaac
                                            else '캡처 폴더 (하위 폴더 포함, 기본 --exp면 <실험>/depth)'))
    g.add_argument('--seam-seed', type=int, default=0, help='합성 캡처 노이즈 난수 (시나리오 이름과 섞음, fill_icp --seed와 같음)')
    g.add_argument('--seam-camera-cfg', default=str(CFG_PATH), help='합성 카메라 설정')
    if isaac:
        g.add_argument('--seam-wait', type=float, default=60.0, help='고정 카메라 캡처 파일을 기다리는 최대 시간 [s]')


def from_args(args) -> SeamPathSource | None:
    """명령줄 → 공급자 (scenario면 None)."""
    if getattr(args, 'seam_path', 'scenario') == 'scenario':
        return None
    captures = args.seam_captures
    if args.seam_path == 'capture' and not captures and getattr(args, 'exp', None):
        from common import paths
        captures = str(paths.exp_dir(args.exp, 'depth'))
    if args.seam_path == 'capture' and not captures:
        raise SystemExit('--seam-path capture에는 --seam-captures(캡처 폴더) 또는 --exp가 필요합니다')
    return SeamPathSource(args.seam_path, captures=captures, seed=args.seam_seed, camera_cfg=args.seam_camera_cfg,
                          wait=getattr(args, 'seam_wait', 60.0))


def describe(info: dict | None) -> str:
    """한 줄 요약 (실행기 출력용)."""
    if not info:
        return ''
    m, i = info['metrics'], info['icp']
    return (f'이음매 경로 {info["mode"]}: ICP rmse {i["rmse_mm"]:.2f} mm, 고정 방향 {i["n_frozen"]}, '
            f'실제 대비 좌우 {m["lateral"]:.2f} 높이 {m["height"]:.2f} 이음매 방향 {m["along"]:.2f} mm, '
            f'작업각 {m["work"]:.2f} 진행각 {m["travel"]:.2f}°')


def summarize(infos: list[tuple[str, dict]]) -> dict:
    """(시편군, info) 목록 → 시편군별 경로 잔차 지표 p50/p95/최대 (보고서용)."""
    out: dict = {}
    by: dict[str, list[dict]] = {}
    for fam, info in infos:
        if info:
            by.setdefault(fam, []).append(info)
    for fam, ii in sorted(by.items()):
        r = {'n': len(ii), 'not_converged': int(sum(not x['icp']['converged'] for x in ii))}
        for k in ('lateral', 'height', 'along', 'work', 'travel'):
            v = np.array([x['metrics'][k] for x in ii], dtype=float)
            r[k] = {'p50': float(np.percentile(v, 50)), 'p95': float(np.percentile(v, 95)), 'max': float(v.max())}
        out[fam] = r
    return out
