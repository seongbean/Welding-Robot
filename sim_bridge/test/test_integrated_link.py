"""통합 실행 통신 시험: shared_to_sim에 --full-cycle, --residual, --sensor render, --seam-path capture를 한꺼번에 켠다.

가짜 receiver 하나가 receiver의 두 규약을 같이 흉내 낸다: 새 (시나리오, reset_id) 장면이면 고정 카메라 합성 캡처를 쓰고
(--seam-path capture), 용접 단계에서는 손목 depth를 광선 추적해 실시간 파일로 알린다 (--wrist-live).
잔차 모델은 torch 없이 도는 상수 잔차로 바꿔 끼운다 (실행기 배선만 본다). Isaac 통합 실행 전 연결 확인용."""
import json
import os

import numpy as np
import pytest

pytest.importorskip('pinocchio')
from test_policy_link import FakeWristReceiver  # noqa: E402
from test_seam_link import CaptureReceiver, small_cam  # noqa: E402
from test_shared_link import HOME  # noqa: E402

import shared_to_sim  # noqa: E402
from learning import residual_policy  # noqa: E402
from learning.features import load_episode  # noqa: E402
from test_cycle_link import short_scenario  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))


class IntegratedReceiver(CaptureReceiver, FakeWristReceiver):
    """고정 카메라 캡처(CaptureReceiver) + 손목 실시간 depth(FakeWristReceiver)."""

    def __init__(self, listen, reply, depth_dir, cam_cfg, kin):
        FakeWristReceiver.__init__(self, listen, reply, os.path.join(depth_dir, 'wrist_live'), kin)
        self.depth_dir, self.cam_cfg = depth_dir, cam_cfg
        self.cap_key, self.key_seq, self.done_keys, self.scene, self.written = None, 0, set(), None, []

    def handle(self, data):
        FakeWristReceiver.handle(self, data)
        msg = json.loads(data.decode())
        sc = msg.get('scene') or {}
        if sc.get('scenario'):
            key = (sc['scenario'], msg.get('reset_id'))
            if key != self.cap_key:
                self.cap_key, self.key_seq, self.scene = key, self.seq, sc

    def run(self):
        import threading

        from seam_path.io import save_capture
        from seam_path.synth import synth_capture
        from sim_errors.part_errors import load_scenario

        def writer():
            while not self.stop:
                k = self.cap_key
                if k and k not in self.done_keys and self.seq - self.key_seq >= 10:
                    self.done_keys.add(k)
                    scn = load_scenario(k[0])
                    scn['T_nominal'] = self.scene['T_nominal']
                    cap = synth_capture(scn, np.random.default_rng(0), self.cam_cfg, clean=True)
                    stem = os.path.splitext(os.path.basename(k[0]))[0]
                    self.written.append(str(save_capture(os.path.join(self.depth_dir, 'fixed', f'{stem}_r{k[1]}.npz'),
                                                         **cap)))
                threading.Event().wait(0.01)
        threading.Thread(target=writer, daemon=True).start()
        FakeWristReceiver.run(self)


class CycleKeys:
    """s(시작 트리거) 뒤 클러치 c를 켜 두고 놓지 않는다 (클러치는 용접 단계에서만 읽힌다)."""

    START = ['s', 'c']

    def __init__(self):
        self.pending = list(self.START)

    def take(self, ch):
        if ch in self.pending:
            self.pending.remove(ch)
            return True
        return False

    def clear(self):
        pass

    def push(self, ch):
        self.pending.append(ch)


class NoKeys(CycleKeys):
    """아무 키도 누르지 않는다 (--operator 무인 실행)."""

    START = []


class ConstResidual:
    """torch 없는 상수 잔차 (ResidualPolicy와 같은 겉모양)."""

    C = np.array([0.1, 0.05, 0.2, 0.0])

    def __init__(self, path, gate=True, spread=True, device='auto', **kw):
        self.path, self.device, self.timings, self.n_reset, self.n_call = path, 'cpu', [], 0, 0

    def config(self):
        return {'kind': 'const', 'path': self.path, 'device': self.device}

    def reset(self):
        self.n_reset += 1

    def __call__(self, obs, base_c):
        self.n_call += 1
        self.timings.append(1e-4)
        return {'c': self.C.copy()}


@pytest.mark.parametrize('operator', [None, 'none', 'standard'])
def test_integrated_full_cycle(tmp_path, monkeypatch, operator):
    """operator=None: 사람(mock 리더)이 s로 시작하고 클러치를 쥔다. 'none'·'standard': --operator로 사람 없이 시작 트리거 자동,
    단면 분실 고장으로 일시정지했다가 자동 재개한다 ('none'은 공유 제어 보정 0, 'standard'는 가상 작업자가 용접 단계에서만 개입)."""
    auto = operator is not None
    from expert_to_sim import build_stepper
    path, _ = short_scenario(tmp_path)
    scn_dir = os.path.dirname(path)
    cam, _ = small_cam(tmp_path)
    depth = tmp_path / 'depth'
    stepper = build_stepper(os.path.join(HERE, 'follower_test_arm.yaml'), os.path.join(HERE, 'test_arm.urdf'))
    monkeypatch.setattr(shared_to_sim, 'Keys', NoKeys if auto else CycleKeys)
    monkeypatch.setattr(residual_policy, 'ResidualPolicy', ConstResidual)
    (tmp_path / 'residual.pt').write_bytes(b'stub')
    rx = IntegratedReceiver(('127.0.0.1', 19896), ('127.0.0.1', 19897), str(depth), cam, stepper.kin)
    rx.start()
    out = tmp_path / 'out'
    argv = ['--policy', 'rule', '--scenarios', scn_dir, '--split', 'all', '--out', str(out), '--follower-urdf', os.path.join(HERE, 'test_arm.urdf'),
            '--follower-config', os.path.join(HERE, 'follower_test_arm.yaml'), f'--home-q={HOME}',
            '--send', '127.0.0.1:19896', '--listen', '127.0.0.1:19897', '--max-time', '120', '--full-cycle',
            '--residual', str(tmp_path / 'residual.pt'), '--sensor', 'render',
            '--seam-path', 'capture', '--seam-captures', str(depth), '--seam-wait', '30']
    if auto:      # 이음매 50 mm, 단면은 토치 앞 30 mm라 s 0.4 뒤로는 원래 단면이 없음 → 분실 주입은 s 0.1
        argv += ['--operator', operator, '--resume-after', '0.5', '--inject', 'seam_lost@0.1:1.0']
    else:
        argv += ['--mock', '--mock-amp', '0.1']
    try:
        assert shared_to_sim.main(argv) == 0
    finally:
        rx.stop = True
        rx.join(2)
        rx.sock.close()
    assert len(rx.written) == 1 and rx.n_shot > 3            # 고정 캡처 한 장, 손목 장 여러 장
    files = sorted(out.glob('*.npz'))
    assert len(files) == 1 and not files[0].name.endswith('.failed.npz'), files
    rec, scn, meta = load_episode(str(files[0]))
    # 용접 단계 전이 모듈: 홈 → 접근 → 점화 → 용접 → 크레이터 → 후퇴 → 홈
    assert meta['runner'] == 'isaac_shared_cycle' and meta['cycle']['result'] == 'done'
    phase = rec['phase'].astype(str)
    seq = [phase[0]] + [p for a, p in zip(phase[:-1], phase[1:]) if p != a]
    assert seq[-4:] == ['weld', 'crater', 'retract', 'idle'] and 'approach' in seq and 'arc_on' in seq
    pause = [x['reason'] for x in meta['cycle']['transitions'] if x['dst'] == 'paused']
    assert pause == (['seam_lost'] if auto else [])
    assert not (rec['arc_cmd'].astype(bool) & ~np.isin(phase, ['arc_on', 'weld', 'crater'])).any()
    # 이음매 경로: 렌더(여기서는 합성) 고정 캡처로 계산
    assert scn['seam_path']['mode'] == 'capture'
    # 렌더 손목 센서가 용접 단계 관측을 만들었다
    sen = meta['sensor']
    assert sen['sensor'] == 'render' and sen['frames'] >= 3 and sen['ok_rate'] > 0.8, sen
    weld = phase == 'weld'
    assert np.isfinite(rec['laser'][weld, 0]).sum() >= 3
    # 장 사이 주기(단면 NaN)는 단면 분실로 치지 않는다: 단면이 보여야 하는 앞부분(s < 0.3) 용접 행은 모두 유효
    front = weld & (rec['s'] < 0.3)
    if not auto:
        assert front.sum() > 20 and rec['section_valid'][front].astype(bool).all()
    # 잔차: 용접 행에서 켜져 있고 기록에 남았다 (상수 잔차, 합계 한도·변화율 제한 뒤)
    assert meta['residual']['kind'] == 'const' and meta['residual_timing']['n'] > 0
    rc = rec['residual_c'][weld]
    assert np.allclose(rc[-1], ConstResidual.C)
    assert np.allclose(rec['policy_c'][weld], rec['base_c'][weld] + rec['shared_c'][weld])
    # 사람 개입(mock 리더 + 클러치)도 같이. 작업자 none이면 공유 제어 보정 0, 용접 밖 행은 공유 제어 보정이 없음(NaN)
    if operator == 'none':
        assert np.abs(rec['human_c'][weld]).max() == 0.0
    elif operator is None:
        assert np.abs(rec['human_c'][weld]).max() > 0.01
    assert np.isnan(rec['human_c'][phase == 'approach']).all()
    if auto:
        assert meta['operator_spec'] == operator and meta['leader'] == f'virtual:{operator}'
    assert (out / 'eval_isaac.json').is_file() and (out / 'interventions.json').is_file()
    # 사이클 요약 (임계값 근거): 렌더 센서 meta도 모은다
    from weld_cycle import report
    assert report.main([str(out)]) == 0
    summ = json.loads((out / 'cycle_summary.json').read_text(encoding='utf-8'))
    assert summ['results'] == {'done': 1} and summ['arc_outside_arc_phases'] == 0
    assert summ['episodes'][0]['sensor']['sensor'] == 'render'
    if not auto:
        assert summ['evidence_no_fault']['section_lost_s_max'] < 0.2


@pytest.mark.parametrize('key,result', [('n', 'stopped'), ('x', 'fault:estop'), ('q', 'stopped')])
def test_human_cycle_ends_before_weld(tmp_path, monkeypatch, key, result):
    """작업자 시험 --full-cycle: 시작 전 대기에서 n(건너뜀)·x(비상정지)·q(끝내기)로 끝나도 실행기가 죽지 않는다
    (용접 단계가 없는 기록이라 개입 통계에서 clutch 필드가 없어 KeyError로 남은 시나리오가 모두 멈췄음)."""
    from expert_to_sim import build_stepper
    path, _ = short_scenario(tmp_path)
    scn_dir = os.path.dirname(path)
    cam, _ = small_cam(tmp_path)
    depth = tmp_path / 'depth'
    stepper = build_stepper(os.path.join(HERE, 'follower_test_arm.yaml'), os.path.join(HERE, 'test_arm.urdf'))

    class IdleKeys(CycleKeys):
        START = [key]

    monkeypatch.setattr(shared_to_sim, 'Keys', IdleKeys)
    rx = IntegratedReceiver(('127.0.0.1', 19898), ('127.0.0.1', 19899), str(depth), cam, stepper.kin)
    rx.start()
    out = tmp_path / 'out'
    argv = ['--policy', 'rule', '--scenarios', scn_dir, '--split', 'all', '--out', str(out), '--follower-urdf',
            os.path.join(HERE, 'test_arm.urdf'), '--follower-config', os.path.join(HERE, 'follower_test_arm.yaml'),
            f'--home-q={HOME}', '--send', '127.0.0.1:19898', '--listen', '127.0.0.1:19899', '--max-time', '60',
            '--full-cycle', '--seam-path', 'capture', '--seam-captures', str(depth), '--seam-wait', '30',
            '--mock', '--mock-amp', '0.1']
    try:
        assert shared_to_sim.main(argv) == 0
    finally:
        rx.stop = True
        rx.join(2)
        rx.sock.close()
    files = sorted(out.glob('*.npz'))
    assert len(files) == 1 and files[0].name.endswith('.failed.npz'), files
    rec, _, meta = load_episode(str(files[0]))
    assert meta['result'] == result and meta['cycle']['result'] == result
    assert set(rec['phase'].astype(str)) <= {'idle', 'fault'}
    assert json.loads((out / 'interventions.json').read_text(encoding='utf-8'))['n'] == 0
