"""Isaac Sim 쪽 depth 카메라 기록 (isaac_opti3_receiver.py --depth-out에서만 import).

손목 카메라(토치에 붙음)는 용접 중 일정 시뮬레이션 시각마다, 고정 카메라는 에피소드마다 한 번(로봇을 숨기고) 렌더 depth를
찍어 저장한다. 카메라 가정값과 좌표 규약은 sim_errors/depth_camera.py, 비교는 sim_errors/compare_depth.py.

저장 (에피소드 = 시나리오 경로 + reset_id 하나)
- <out>/wrist/<시나리오 이름>_r<reset_id>.npz : depth_u16 (n,h,w) uint16 [depth_scale m], K (가운데 영역 기준),
  T_base_cam (n,4,4) 렌더 카메라 자세(OpenCV 광학, link0 기준, camera_params에서), T_tcp_cam (4,4) 장착 자세,
  azimuth, q (n,6) 찍은 순간 관절, seq, t, s_arc (n,), view (n,16)·proj (n,16) 원자료, scenario (JSON), spec (JSON)
- <out>/fixed/<시나리오 이름>_r<reset_id>.npz : 이음매 경로 모듈(ICP)과 맞춘 형식. depth (H,W) float32 m (0 = 없음),
  K, T_base_cam (4,4), scenario (JSON, 배치 반영), T_place (4,4), s_arc. 더해서 camera, seq, t, reset_id, q,
  T_base_cam_cmd (놓은 자세), view, proj
- live=True (receiver --wrist-live): 손목 장마다 <out>/wrist_live/<seq % RING>.npz도 바로 쓰고(sim_errors/wrist_sensing.py
  save_live), live_info()로 receiver 답장에 알린다. 모델 실행기 --sensor render가 이것을 단면 관측으로 쓴다.
"""
from __future__ import annotations

import json
import os

import numpy as np
from pxr import Gf, Usd, UsdGeom

from sim_errors import depth_camera as dc

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CAMERA_LAYER = os.path.join(REPO, 'assets', 'isaac', 'opti3_welding_scene', 'depth_cameras.usda')


MAX_ERRORS = 3          # 카메라마다 이만큼 연달아 실패하면 그 카메라를 끈다
IDLE_STEPS = 50         # 이만큼 물리 스텝 동안 패킷이 없으면 보내는 쪽이 멈춘 것으로 봄
SAVE_EVERY = 20         # 손목 장을 이만큼 찍을 때마다 파일을 다시 씀
RETRY_RENDERS = 5       # depth가 아직 비어 있을 때 더 렌더하는 횟수


def np_to_gf(T) -> Gf.Matrix4d:
    return Gf.Matrix4d(np.asarray(T, dtype=float).T.tolist())   # USD는 행벡터 규약


def gf_to_np(m) -> np.ndarray:
    return np.array(m, dtype=float).T


class DepthRig:
    def __init__(self, stage, T_world_base: np.ndarray, out_dir: str, wrist: dict | None, fixed: dict | None,
                 hide_paths=(), robot_path: str = '/World/indy', fixed_hide_robot: bool = True,
                 settle_steps: int = 30, extra_renders: int = 2, sync: bool = True, log=print, live: bool = False):
        import omni.replicator.core as rep
        self.rep = rep
        self.stage = stage
        self.T_wb = np.asarray(T_world_base, dtype=float)
        self.T_bw = np.linalg.inv(self.T_wb)
        self.out = out_dir
        self.hide_paths = list(hide_paths)
        self.robot_path = robot_path
        self.fixed_hide_robot = fixed_hide_robot
        self.settle_steps = settle_steps
        self.extra_renders = extra_renders
        self.log = log
        self.specs = {'wrist': wrist, 'fixed': fixed}
        self.spec0 = dict(self.specs)      # 실패로 카메라를 꺼도 이미 찍은 장을 저장할 때 쓰는 원래 사양
        if not (stage.GetPrimAtPath(dc.WRIST_PRIM).IsValid() and stage.GetPrimAtPath(dc.FIXED_PRIM).IsValid()):
            stage.GetSessionLayer().subLayerPaths.append(CAMERA_LAYER)    # 저장되지 않는 세션 층에만 더함
            log(f'[depth] 카메라 층 추가: {CAMERA_LAYER}')
        # 카메라 값은 세션 층에 쓴다: 카메라 층이 세션 층 아래에 있으면 루트 층에 쓴 값은 세션 층 값에 가려진다
        self.edit = stage.GetSessionLayer()
        # 표시용 프림(목표 마커, 이음매 선)은 처음부터 계속 숨긴다. 찍을 때만 숨기면 동기 캡처(orchestrator.step)에서
        # 숨김이 영상에 반영되지 않아 마커 구와 이음매 선이 손목 depth에 찍혔다 (20261204-depth-section 4단계 필릿 틈새)
        # 아직 없는 프림(이음매 선은 첫 에피소드에 생김)에도 세션 층에 over로 숨김 값을 남겨, 나중에 만들어져도 숨겨지게 한다
        with Usd.EditContext(stage, self.edit):
            for p in self.hide_paths:
                prim = stage.OverridePrim(p)
                UsdGeom.Imageable(prim).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        if self.hide_paths:
            log(f'[depth] depth를 찍는 동안 표시용 프림을 숨깁니다: {", ".join(self.hide_paths)}')
        # 찍기는 rep.orchestrator.step(wait_for_render=True)로 한다: 그 장의 렌더가 끝난 depth를 받는다.
        # 재생 중 자동 캡처는 끈다 (켜 두면 annotator 값이 앞서 렌더한 장의 것일 수 있다)
        self.sync = sync
        try:
            rep.orchestrator.set_capture_on_play(not sync)
        except Exception:
            pass
        self.cams = {}
        for name, path in (('wrist', dc.WRIST_PRIM), ('fixed', dc.FIXED_PRIM)):
            s = self.specs[name]
            if s is None:
                continue
            prim = stage.GetPrimAtPath(path)
            if not prim.IsValid():
                raise RuntimeError(f'카메라 프림이 없습니다: {path}')
            cam = UsdGeom.Camera(prim)
            lens = dc.usd_lens(s)
            with Usd.EditContext(stage, self.edit):
                cam.GetFocalLengthAttr().Set(lens['focalLength'])
                cam.GetHorizontalApertureAttr().Set(lens['horizontalAperture'])
                cam.GetVerticalApertureAttr().Set(lens['verticalAperture'])
                cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.01, float(s['max_z']) * 1.2))   # 최소 거리는 저장 때 0으로 (가림은 남김)
            rp = rep.create.render_product(path, (int(s['width']), int(s['height'])))
            depth = rep.AnnotatorRegistry.get_annotator('distance_to_image_plane')
            depth.attach([rp])
            params = rep.AnnotatorRegistry.get_annotator('camera_params')
            params.attach([rp])
            self.cams[name] = {'prim': prim, 'rp': rp, 'depth': depth, 'params': params}
            self._updates(name, False)
        self.key = None
        self.wrist_buf: dict[str, list] = {}
        self.azimuth = None
        self.steps_in_ep = 0
        self.last_packet_step = 0
        self.fixed_done = False
        self.last_wrist_t = -1e9
        self.phase = ''
        self.s_arc = 0.0
        self.scn = None
        self.T_place = None
        self.n_saved = {'wrist': 0, 'fixed': 0}
        self.errors: dict[str, int] = {}
        self.T_tcp_cam = None
        self.T_fixed_cmd = np.eye(4)
        self.fixed_local = None
        self.pin_warned: set[str] = set()    # 에피소드마다 카메라별로 한 번만 알림
        self.live = bool(live) and wrist is not None
        self.live_dir = os.path.join(out_dir, 'wrist_live')
        self._live = None              # 지금 에피소드의 마지막 실시간 장 {'seq', 'path', 'q', 't'}
        if self.live:
            log(f'[depth] 손목 장을 실시간으로 넘깁니다 → {self.live_dir} (모델 실행기 --sensor render)')

    # --- 렌더 제품 켜고 끄기 (찍을 때만 렌더해 속도 유지)
    def _updates(self, name: str, on: bool) -> None:
        try:
            self.cams[name]['rp'].hydra_texture.set_updates_enabled(on)
        except Exception:
            pass

    def _set_local(self, path: str, T_parent_child: np.ndarray) -> None:
        with Usd.EditContext(self.stage, self.edit):
            x = UsdGeom.Xformable(self.stage.GetPrimAtPath(path))
            ops = x.GetOrderedXformOps()
            op = ops[0] if len(ops) == 1 and ops[0].GetOpType() == UsdGeom.XformOp.TypeTransform else None
            if op is None:
                x.ClearXformOpOrder()
                op = x.AddTransformOp()
            op.Set(np_to_gf(T_parent_child))

    def _pin(self, name: str, path: str, T_parent_child: np.ndarray) -> None:
        """찍기 직전에 카메라를 놓은 자세로 되돌린다. GUI 뷰포트에서 이 카메라를 통해 보며 화면을 돌리거나 확대하면
        Kit이 카메라 프림 자체를 옮기는데, 실행기는 장착 자세가 그대로라고 보고 단면을 재므로 센서가 어긋난다
        (20261220-isaac-final 작업자 시험: 손목 카메라가 23° 돌고 바닥까지 거리가 0.11 → 0.25 m가 되어 단면을 잃음)."""
        prim = self.stage.GetPrimAtPath(path)
        T = np.asarray(T_parent_child, dtype=float)
        cur = gf_to_np(UsdGeom.Xformable(prim).GetLocalTransformation())
        if np.allclose(cur, T, atol=1e-7):
            return
        self._set_local(path, T)
        if name in self.pin_warned:
            return
        self.pin_warned.add(name)
        dT = np.linalg.inv(T) @ cur
        ang = np.degrees(np.arccos(np.clip((np.trace(dT[:3, :3]) - 1.0) / 2.0, -1.0, 1.0)))
        after = gf_to_np(UsdGeom.Xformable(prim).GetLocalTransformation())
        ok = np.allclose(after, T, atol=1e-6)
        self.log(f'[depth] {name} 카메라가 놓은 자세에서 {np.linalg.norm(dT[:3, 3]) * 1e3:.1f} mm, {ang:.1f}° 움직여 있어 '
                 + ('되돌렸습니다. 이 카메라를 통해 보며 화면을 돌리면 센서가 움직입니다: 보기는 Perspective 시점으로 하세요'
                    if ok else '되돌리려 했지만 더 강한 층의 값에 가려 되돌리지 못했습니다'))

    # --- 패킷마다
    def on_packet(self, msg: dict, workpiece) -> None:
        scene = msg.get('scene') if isinstance(msg, dict) else None
        if not isinstance(scene, dict) or workpiece is None:
            return
        key = (workpiece.path, msg.get('reset_id'))
        if key != self.key:
            self.flush()
            self.key = key
            self.wrist_buf = {}
            self.azimuth = None
            self.steps_in_ep = 0
            self.fixed_done = False
            self.last_wrist_t = -1e9
            self._live = None
            self.pin_warned = set()
        self.last_packet_step = self.steps_in_ep
        phase = str(scene.get('phase', ''))
        if self.phase == 'weld' and phase != 'weld':
            self._write_wrist()          # 용접이 끝나면 바로 파일로 (다음 에피소드·종료를 기다리지 않음)
        self.phase = phase
        self.s_arc = float(scene.get('s_arc', 0.0))
        self.scn = workpiece.model.scn
        self.T_place = workpiece.model.T_place
        if self.specs['fixed'] is not None and not self.fixed_done:
            T_cam = dc.T_base_fixed(self.specs['fixed'], workpiece.model)
            self.fixed_local = self.T_wb @ T_cam @ dc.FLIP
            self._set_local(dc.FIXED_PRIM, self.fixed_local)
            self.T_fixed_cmd = T_cam
        tgt = msg.get('target')
        if (self.specs['wrist'] is not None and self.azimuth is None and self.phase == 'weld'
                and isinstance(tgt, list) and len(tgt) == 7):
            R_tool = dc.quat_xyzw_to_R(tgt[3:])
            t_seam = workpiece.model.seam_est(np.array([0.0]))[1][0][:, 0]
            self.azimuth = dc.wrist_azimuth(R_tool, t_seam)
            self.T_tcp_cam = dc.T_tcp_tool() @ dc.T_tool_wrist(self.specs['wrist'], self.azimuth)
            self._set_local(dc.WRIST_PRIM, self.T_tcp_cam @ dc.FLIP)
            self.log(f'[depth] 손목 카메라 방향 {np.degrees(self.azimuth):.1f}° (툴 x축 기준)')

    # --- 물리 스텝마다 (step 직전): 이번 스텝에 렌더가 필요하면 True
    def want_render(self, t: float) -> bool:
        if self.key is None:
            return False
        return self._fixed_due() or self._wrist_due(t)

    def _fixed_due(self) -> bool:
        return self.specs['fixed'] is not None and not self.fixed_done and self.steps_in_ep >= self.settle_steps

    def _wrist_due(self, t: float) -> bool:
        s = self.specs['wrist']
        return (s is not None and self.azimuth is not None and self.phase == 'weld' and not self._sender_idle()
                and t - self.last_wrist_t >= float(s['period']) - 1e-9)

    def _sender_idle(self) -> bool:
        """보내는 쪽이 멈췄나 (에피소드가 끝나 패킷이 안 옴). 마지막 패킷이 weld여도 그 뒤로는 찍지 않는다."""
        return self.steps_in_ep - self.last_packet_step > IDLE_STEPS

    def after_step(self, world, seq: int, t: float, q: np.ndarray) -> None:
        """물리 스텝 뒤: 찍을 때가 되면 찍는다 (world.step(render=True) 뒤에 부름)."""
        if self.key is None:
            return
        self.steps_in_ep += 1
        if self.steps_in_ep - self.last_packet_step == IDLE_STEPS + 1:
            self._write_wrist()          # 보내는 쪽이 멈추면 바로 파일로
        for name, due, cap in (('fixed', self._fixed_due(), self._capture_fixed),
                               ('wrist', self._wrist_due(t), self._capture_wrist)):
            if not due:
                continue
            try:
                cap(world, seq, t, q)
            except Exception:   # 찍기 실패로 시뮬레이션(로봇 제어)이 꺼지지 않게: 원인을 출력하고, 거듭 실패하면 그 카메라만 끈다
                import traceback
                self.errors[name] = self.errors.get(name, 0) + 1
                self.log(f'[depth] {name} 카메라 찍기 실패 {self.errors[name]}번째:\n{traceback.format_exc()}')
                if self.errors[name] >= MAX_ERRORS:
                    self.specs[name] = None
                    self.log(f'[depth] {name} 카메라를 끕니다 ({MAX_ERRORS}번 실패). 위 오류를 보내 주세요.')

    def _render_sync(self, world) -> None:
        """렌더가 끝날 때까지 기다려 찍는다. 물리는 진행하지 않는다 (world.render()와 같은 설정으로 막음).

        rep.orchestrator.step을 못 쓰면 (옛 Replicator 등) 알리고 world.render() 반복으로 돌아간다."""
        try:
            import carb
            settings = carb.settings.get_settings()
        except Exception:
            settings = None
        key = '/app/player/playSimulations'
        old = settings.get(key) if settings is not None else None
        try:
            if settings is not None:
                settings.set_bool(key, False)
            self.rep.orchestrator.step(rt_subframes=1, delta_time=0.0,
                                       pause_timeline=False, wait_for_render=True)
        except Exception as e:
            self.sync = False
            self.log(f'[depth] rep.orchestrator.step 실패 ({e!r}): world.render() 반복으로 찍습니다')
            try:
                self.rep.orchestrator.set_capture_on_play(True)
            except Exception:
                pass
            for _ in range(1 + self.extra_renders):
                world.render()
        finally:
            if settings is not None:
                settings.set_bool(key, True if old is None else bool(old))

    def _grab(self, world, name: str, hide_robot: bool = False):
        hidden = []
        paths = [self.robot_path] if hide_robot else []
        with Usd.EditContext(self.stage, self.edit):
            for p in paths:
                prim = self.stage.GetPrimAtPath(p)
                if prim.IsValid():
                    img = UsdGeom.Imageable(prim)
                    hidden.append(img)
                    img.GetVisibilityAttr().Set(UsdGeom.Tokens.invisible)
        self._updates(name, True)
        try:
            c = self.cams[name]
            s = self.specs[name]
            want = (int(s['height']), int(s['width']))
            depth = None
            for k in range(1 + self.extra_renders + RETRY_RENDERS):   # 렌더 파이프라인 지연을 비움 (물리는 진행 안 함)
                if self.sync:
                    if k < self.extra_renders:
                        # 앞의 렌더는 숨기기·카메라 자세·렌더 제품 켜기 같은 USD 변경을 렌더러에 넘긴다.
                        # 이것 없이 바로 step하면 숨긴 이음매 선이 영상에 남았다 (20261204-depth-section 4단계 필릿 틈새)
                        world.render()
                        continue
                    self._render_sync(world)
                else:
                    world.render()
                    if k < self.extra_renders:
                        continue
                depth = np.squeeze(np.array(c['depth'].get_data(), dtype=np.float32))
                if depth.shape == want:     # 렌더 제품을 막 켠 첫 장은 빈 배열일 수 있다
                    break
            if depth is None or depth.shape != want:
                raise RuntimeError(f'{name} depth 크기 {None if depth is None else depth.shape}, 기대 {want} '
                                   f'(렌더 {1 + self.extra_renders + RETRY_RENDERS}번 뒤)')
            params = c['params'].get_data()
        finally:
            self._updates(name, False)
            with Usd.EditContext(self.stage, self.edit):
                for img in hidden:      # 세션 층 값만 지워 원래(루트 층) 표시 상태로 (그사이 바뀐 것도 살림)
                    img.GetVisibilityAttr().Clear()
        depth[~np.isfinite(depth)] = 0.0
        depth[(depth < s['min_z']) | (depth > s['max_z'])] = 0.0     # 너무 가깝거나 먼 것은 값 없음
        view = np.asarray(params['cameraViewTransform'], dtype=float).ravel()
        proj = np.asarray(params['cameraProjection'], dtype=float).ravel()
        T_base_cam = self.T_bw @ dc.T_from_view(view) @ dc.FLIP
        return depth, T_base_cam, view, proj

    def _capture_fixed(self, world, seq, t, q) -> None:
        self.fixed_done = True
        s = self.specs['fixed']
        if self.fixed_local is not None:
            self._pin('fixed', dc.FIXED_PRIM, self.fixed_local)
        depth, T_base_cam, view, proj = self._grab(world, 'fixed', hide_robot=self.fixed_hide_robot)
        path = os.path.join(self.out, 'fixed', self._stem() + '.npz')
        dc.save_fixed(path, depth, dc.intrinsics(s), T_base_cam, self.scn, self.T_place, self.s_arc,
                      T_base_cam_cmd=self.T_fixed_cmd, camera='fixed', seq=seq, t=t, reset_id=str(self.key[1]),
                      q=np.asarray(q), view=view, proj=proj, spec=json.dumps(s, ensure_ascii=False))
        self.n_saved['fixed'] += 1
        valid = float(np.mean(depth > 0))
        err = np.linalg.norm(T_base_cam[:3, 3] - self.T_fixed_cmd[:3, 3]) * 1e3
        self.log(f'[depth] 고정 카메라 {os.path.basename(path)} (값 있는 픽셀 {valid:.0%}, 놓은 자세와 차이 {err:.2f} mm)')

    def _capture_wrist(self, world, seq, t, q) -> None:
        self.last_wrist_t = t
        s = self.specs['wrist']
        self._pin('wrist', dc.WRIST_PRIM, self.T_tcp_cam @ dc.FLIP)
        depth, T_base_cam, view, proj = self._grab(world, 'wrist')
        u0, v0, w, h = dc.roi_window(s)
        b = self.wrist_buf
        for k, v in (('depth_u16', dc.encode_depth_u16(depth[v0:v0 + h, u0:u0 + w])), ('T_base_cam', T_base_cam),
                     ('q', np.asarray(q, dtype=float)), ('seq', seq), ('t', t), ('s_arc', self.s_arc),
                     ('view', view), ('proj', proj)):
            b.setdefault(k, []).append(v)
        if self.live:
            from sim_errors.wrist_sensing import live_path, save_live
            path = live_path(self.live_dir, seq)
            save_live(path, depth[v0:v0 + h, u0:u0 + w], dc.crop_K(dc.intrinsics(s), u0, v0), self.T_tcp_cam, q, seq, t,
                      self.s_arc, s)
            self._live = {'seq': int(seq), 'path': os.path.abspath(path), 'q': [float(x) for x in q], 't': float(t)}
        if len(b['t']) % SAVE_EVERY == 0:   # 중간에도 파일로 (receiver를 그냥 닫아도 남게)
            self._write_wrist()

    def live_info(self) -> dict | None:
        """답장에 붙일 마지막 실시간 손목 장 (없으면 None)."""
        return self._live if self.live else None

    def _stem(self) -> str:
        return f'{os.path.splitext(os.path.basename(self.key[0]))[0]}_r{self.key[1]}'

    def flush(self) -> None:
        """지금 에피소드의 손목 기록을 파일로 쓰고 비움 (에피소드가 바뀔 때와 끝낼 때)."""
        self._write_wrist()
        self.wrist_buf = {}

    def _write_wrist(self) -> None:
        """지금까지 찍은 손목 장 전부를 파일 하나로 (같은 에피소드면 덮어씀)."""
        if self.key is None or not self.wrist_buf.get('t'):
            return
        s = self.spec0['wrist']
        u0, v0, _, _ = dc.roi_window(s)
        path = os.path.join(self.out, 'wrist', self._stem() + '.npz')
        frames = {k: np.array(v) for k, v in self.wrist_buf.items()}
        dc.save_wrist(path, frames, dc.crop_K(dc.intrinsics(s), u0, v0), self.T_tcp_cam, self.azimuth, self.scn, s,
                      reset_id=str(self.key[1]), T_world_base=self.T_wb)
        self.log(f'[depth] 손목 카메라 {len(frames["t"])}장 → {path}')


def scene_matrix(stage, path: str) -> np.ndarray:
    prim = stage.GetPrimAtPath(path)
    if not prim.IsValid():
        return np.eye(4)
    return gf_to_np(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))

