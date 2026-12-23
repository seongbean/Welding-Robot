"""공유 제어 규칙(클러치·유지 오프셋·초기화·한도), 리더 매핑, 잔차 학습 프레임, 경로 오차 보정 모델 해시 확인."""
import copy
import json

import numpy as np
import pytest
import yaml

from learning.base_policy import identify
from learning.evaluate import RulePolicy
from learning.shared_control import (HumanCorrection, SharedDriver, chunk_labels, intervention_stats, leader_delta,
                                     residual_frames)
from sim_errors.expert import ScriptedExpert
from sim_errors.make_scenarios import DEFAULT_CFG, make_batch
from sim_errors.part_errors import DEG, MM, PartErrorModel, rotvec_to_R

DT = 0.01


def pose(dx=0.0, dy=0.0, dz=0.0, rx=0.0, ry=0.0):
    T = np.eye(4)
    T[:3, :3] = rotvec_to_R([rx * DEG, ry * DEG, 0.0])
    T[:3, 3] = [0.1 + dx * MM, 0.2 + dy * MM, 0.3 + dz * MM]
    return T


def run(h, T, clutch, n, reset_at=None):
    out = None
    for k in range(n):
        out = h.step(DT, T, clutch, reset=(k == reset_at))
    return out


def test_leader_delta_axes():
    d = leader_delta(pose(dx=3, dy=1, dz=2, rx=4, ry=-2), pose(), np.eye(3))
    assert np.allclose(d[:3], [3, 1, 2], atol=1e-9)
    assert np.allclose(d[3:], [4, -2, 0], atol=1e-6)
    # 리더 베이스를 z축으로 90° 돌려 놓으면 리더 x 이동 = 이음매 좌우
    R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    assert np.allclose(leader_delta(pose(dx=2), pose(), R)[:3], [0, 2, 0], atol=1e-9)


def test_clutch_adds_then_holds_after_release():
    h = HumanCorrection(pos_scale=0.25, ang_scale=0.5)
    assert np.allclose(run(h, pose(dy=100), False, 50), 0)            # 클러치 OFF면 리더가 움직여도 0
    run(h, pose(), True, 1)                                           # 클러치 ON: 이 자세가 기준
    c = run(h, pose(dy=8, dz=-4, dx=50, rx=6), True, 100)
    assert np.allclose(c, [2, -1, 3, 0], atol=1e-6)                   # 축척, 진행 방향 x는 버림
    c = run(h, pose(dy=40), False, 100)                               # 놓은 뒤: 리더를 움직여도 유지
    assert np.allclose(c, [2, -1, 3, 0], atol=1e-6) and np.allclose(h.held, c)
    run(h, pose(dy=40), True, 1)                                      # 다시 잡으면 유지 오프셋 위에 더함
    c = run(h, pose(dy=44), True, 100)
    assert np.allclose(c, [3, -1, 3, 0], atol=1e-6)


def test_reset_ramps_to_zero_without_jump():
    h = HumanCorrection(pos_scale=0.25, reset_time=1.0)
    run(h, pose(), True, 1)
    run(h, pose(dz=16), True, 100)
    run(h, pose(dz=16), False, 5)
    assert h.held[1] == pytest.approx(4.0)
    vals = []
    for k in range(150):
        vals.append(h.step(DT, None, False, reset=(k == 0))[1])
    vals = np.array(vals)
    assert vals[49] == pytest.approx(2.0, abs=0.05)                   # 1초에 걸쳐 일정하게 줄어듦
    assert np.all(np.diff(vals) <= 1e-12) and np.abs(np.diff(vals)).max() < 0.05
    assert vals[-1] == 0 and not h.resetting


def test_limit_rate_gain_and_leader_loss():
    h = HumanCorrection(gain=(1, 0, 1, 1), limit=(5, 5, 10, 10), max_rate=(20, 20, 30, 30))
    run(h, pose(), True, 1)
    c1 = h.step(DT, pose(dy=400, dz=40), True)
    assert c1[0] == pytest.approx(0.2) and c1[1] == 0                 # 주기당 20 mm/s × 0.01 s, 높이 권한 0
    c = run(h, pose(dy=400, dz=40), True, 100)
    assert c[0] == pytest.approx(5.0)                                 # 한도
    c = run(h, None, True, 10)                                        # 리더 끊김: 유지 오프셋으로
    assert c[0] == pytest.approx(5.0) and h.anchor is None
    h.step(DT, pose(dy=-1000), True)                                  # 다시 읽히면 그 자세에서 기준
    assert h.step(DT, pose(dy=-1000), True)[0] == pytest.approx(5.0)


def make_scn(length=0.04, seed=3):
    with open(DEFAULT_CFG, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    _, scn = make_batch(cfg, {'clean': 0, 'single': 0, 'mixed': 1, 'hard': 0}, seed=seed)[0]
    scn = copy.deepcopy(scn)
    scn['geometry']['length'] = length
    return scn


def test_shared_driver_records_labels_and_residual_frames():
    """사람이 1초부터 2초까지 높이를 올리고 놓은 뒤 3초에 초기화: 정답 = 적용 공유 제어 보정, 목표 = 모델 + 사람."""
    scn = make_scn()
    model = PartErrorModel(scn)
    expert = ScriptedExpert(model, np.eye(4), np.random.default_rng(0))
    h = HumanCorrection(pos_scale=0.25)
    clock = {'t': 0.0}

    def human_input():
        t = clock['t']
        clutch = 1.0 <= t < 2.0
        T = pose(dz=12 * min(max(t - 1.0, 0.0), 0.5) / 0.5)            # 0.5초 동안 리더 12 mm 올림 → 3 mm
        return T, clutch, abs(t - 3.0) < DT / 2, 0.1 if clutch else 0.5

    drv = SharedDriver(RulePolicy('rule'), model, expert, h, human_input, sensor_seed=1)
    rows = {k: [] for k in ('t', 'policy_tick', 'clutch', 'human_c', 'base_c', 'obs', 'reset_event', 'policy_c',
                            'T_target')}
    for _ in range(600):
        r = drv.step(DT, np.eye(4))
        clock['t'] += DT
        ex = r['extra']
        for k in rows:
            rows[k].append(r[k] if k in ('t', 'T_target') else ex[k])
        assert np.allclose(ex['policy_c'], ex['base_c'] + ex['residual_c'] + ex['human_c'])
        if drv.done:
            break
    t = np.array(rows['t'])
    hc = np.array(rows['human_c'])
    assert hc[t < 1.0].max() == 0
    assert hc[(t > 1.7) & (t < 2.95), 1] == pytest.approx(3.0, abs=1e-6)  # 놓은 뒤에도 유지 (정답에 포함)
    assert np.abs(hc[t > 4.1]).max() == 0                                # 초기화 뒤 0
    st = intervention_stats(rows)
    assert st['n_clutch'] == 1 and st['n_reset'] == 1 and st['human_height_max'] == pytest.approx(3.0)
    fr = residual_frames(rows)
    assert len(fr['obs']) == int(np.sum(rows['policy_tick'])) and np.isfinite(fr['obs']).all()
    assert not fr["keep"][fr["t"] < 0.99].any()   # 클러치 직전 2초 제외
    assert fr['keep'][fr['t'] >= 1.0].all()
    assert np.allclose(fr['label'], hc[np.array(rows['policy_tick'])])


def test_residual_frames_label_adds_residual_output():
    """잔차를 켜고 모은 기록: 정답 = 잔차 출력 + 공유 제어 보정 (사람이 잔차 위에 더한 값까지)."""
    scn = make_scn()
    model = PartErrorModel(scn)
    expert = ScriptedExpert(model, np.eye(4), np.random.default_rng(0))
    clock = {'t': 0.0}

    def human_input():
        t = clock['t']
        clutch = 1.0 <= t < 2.0
        return pose(dz=12 * min(max(t - 1.0, 0.0), 0.5) / 0.5), clutch, False, None

    drv = SharedDriver(RulePolicy('rule'), model, expert, HumanCorrection(pos_scale=0.25), human_input,
                       residual=lambda obs, base_c: np.array([0.5, 0.0, 0.0, 0.0]), sensor_seed=1)
    rows = {k: [] for k in ('t', 'policy_tick', 'clutch', 'human_c', 'residual_c', 'base_c', 'obs', 'shared_c')}
    for _ in range(300):
        r = drv.step(DT, np.eye(4))
        clock['t'] += DT
        for k in rows:
            rows[k].append(r[k] if k == 't' else r['extra'][k])
        if drv.done:
            break
    fr = residual_frames(rows)
    tick = np.array(rows['policy_tick'])
    hc, rc = np.array(rows['human_c'])[tick], np.array(rows['residual_c'])[tick]
    settled = fr['t'] > 0.05                                             # 잔차가 켜지는 첫 0.025초는 변화율 제한 중
    assert np.allclose(fr['label'][settled], (rc + hc)[settled]) and np.allclose(fr['residual_c'], rc)
    late = fr['t'] > 2.0
    assert fr['label'][late, 0] == pytest.approx(0.5) and fr['label'][late, 1] == pytest.approx(3.0, abs=1e-6)
    early = (fr['t'] > 0.15) & (fr['t'] < 1.0)                           # 잔차만 켜진 구간도 정답은 잔차 출력
    assert np.allclose(fr['label'][early], [0.5, 0, 0, 0]) and fr['human'][early].all()


def test_identify_policy_hash(tmp_path):
    p = tmp_path / 'policy.pt'
    p.write_bytes(b'abc')
    reg = {'base-v1': {'sha256': 'ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad'}}
    assert identify(str(p), registry=reg)[0] == 'base-v1'
    assert identify(str(p), 'base-v1', registry=reg)[0] == 'base-v1'
    p.write_bytes(b'abd')
    assert identify(str(p), registry=reg)[0] is None
    with pytest.raises(ValueError):
        identify(str(p), 'base-v1', registry=reg)
    assert identify('rule') == (None, '')
    with open('learning/base_policies.json', encoding='utf-8') as f:
        assert len(json.load(f)['base-v1']['sha256']) == 64


class StubResidual:
    """고정 출력 잔차 모델: reset() 호출을 센다."""

    def __init__(self, c, gate=None):
        self.c, self.gate, self.resets = np.asarray(c, float), gate, 0

    def reset(self):
        self.resets += 1

    def __call__(self, obs, base_c):
        if self.gate is None:
            return self.c
        return {'c': self.c, 'gate': self.gate, 'spread': np.full(4, 0.1)}


def drive_shared(human_input, residual, n=700, **kw):
    scn = make_scn()
    model = PartErrorModel(scn)
    expert = ScriptedExpert(model, np.eye(4), np.random.default_rng(0))
    drv = SharedDriver(RulePolicy('rule'), model, expert, HumanCorrection(pos_scale=0.25), human_input,
                       residual=residual, sensor_seed=1, **kw)
    out = []
    for _ in range(n):
        r = drv.step(DT, np.eye(4))
        out.append({'t': r['t'], **r['extra']})
        if drv.done:
            break
    return drv, {k: np.array([o[k] for o in out]) for k in out[0]}


def test_reset_button_clears_human_only_by_default():
    clock = {'k': 0}

    def human_input():
        clock['k'] += 1
        return pose(dy=8 * min(clock['k'], 50) / 50), clock['k'] < 60, clock['k'] == 101, None   # 쥐었다 놓고 1 s에 초기화

    res = StubResidual([1.0, 0.0, 2.0, 0.0], gate=0.9)
    drv, R = drive_shared(human_input, res, n=400)
    t = R['t']
    assert list(R['residual_event'][R['residual_event'] > 0]) == [1, 2] and res.resets == 2
    assert R['residual_scale'].min() == 1.0 and R['residual_enabled'].all()     # 잔차는 그대로
    assert R['human_held'][t < 0.99, 0].max() > 1.5                               # 사람 오프셋이 있었고
    assert np.abs(R['human_c'][t > 2.05]).max() < 1e-9                           # 초기화로 사람 몫만 0
    assert np.allclose(R['shared_c'][t > 2.5], [1.0, 0.0, 2.0, 0.0])


def test_residual_switch_turns_residual_off_until_turned_on():
    clock = {'k': 0}

    def enabled():
        return not (101 <= clock['k'] < 401)                             # 1 s에 끄고 4 s에 켬

    def human_input():
        clock['k'] += 1
        return None, False, False, None

    res = StubResidual([1.0, 0.0, 2.0, 0.0], gate=0.9)
    drv, R = drive_shared(human_input, res, residual_enabled=enabled)
    t = R['t']
    assert list(R['residual_event'][R['residual_event'] > 0]) == [1, 4, 5] and res.resets == 3
    assert not R['residual_enabled'][(t > 1.05) & (t < 3.95)].any() and R['residual_enabled'][t > 4.05].all()
    assert R['residual_scale'][(t > 2.05) & (t < 3.99)].max() == 0.0     # 1초 램프로 꺼져 다시 켤 때까지
    assert R['residual_scale'][t > 5.05].min() == 1.0
    assert np.all(np.diff(R['shared_c'][(t > 1.3) & (t < 1.7), 0]) < 0)  # 튀지 않고 줄어듦
    fr = residual_frames({**R, 'clutch': np.zeros(len(t), bool)})
    assert fr['residual_off'][(fr['t'] > 1.5) & (fr['t'] < 4.0)].all()


def test_old_rule_reset_turns_residual_off_for_3s_and_resets_model():
    clock = {'k': 0}

    def human_input():
        clock['k'] += 1
        return None, False, clock['k'] == 101, None                     # t = 1.0 s에 초기화 버튼

    res = StubResidual([1.0, 0.0, 2.0, 0.0], gate=0.9)
    drv, R = drive_shared(human_input, res, residual_off_s=3.0)
    t = R['t']
    assert res.resets == 2                                               # 에피소드 시작 + 초기화
    assert list(R['residual_event'][R['residual_event'] > 0]) == [1, 2]
    assert R['residual_scale'][t < 0.99].min() == 1.0
    assert R['residual_scale'][(t > 2.01) & (t < 3.99)].max() == 0.0     # 1초 램프 뒤 4초까지 꺼짐
    assert R['residual_scale'][t > 5.01].min() == 1.0                    # 다시 1초 램프로 켜짐
    mid = (t > 1.3) & (t < 1.7)
    assert np.all(np.diff(R['shared_c'][mid, 0]) < 0)                     # 튀지 않고 줄어듦
    assert np.allclose(R['residual_c'], R['residual_raw'] * R['residual_scale'][:, None])
    assert np.allclose(R['policy_c'], R['base_c'] + R['shared_c'])
    assert R['residual_gate'][t > 0.2][0] == pytest.approx(0.9)
    fr = residual_frames({**R, 'clutch': np.zeros(len(t), bool), 'reset_event': R['reset_event']})
    assert fr['residual_off'][(fr['t'] > 1.5) & (fr['t'] < 4.0)].all() and not fr['residual_off'][fr['t'] < 0.95].any()
    assert np.abs(fr['label'][(fr['t'] > 2.1) & (fr['t'] < 3.9)]).max() == 0   # 꺼진 구간 정답 0


def test_residual_plus_human_sum_is_clipped_to_human_limit():
    clock = {'t': 0.0}

    def human_input():
        clock['t'] += DT
        return pose(dy=16 * min(clock['t'], 1.0)), True, False, None     # 리더 16 mm → 사람 4 mm

    drv, R = drive_shared(human_input, StubResidual([3.0, 0.0, 0.0, 0.0]), n=300)
    end = R['t'] > 1.5
    assert R['human_c'][end, 0] == pytest.approx(3.96)                   # 첫 주기 자세가 기준 (16 − 0.16 mm)
    assert R['shared_c'][end, 0] == pytest.approx(5.0)                   # 잔차 3 + 사람 3.96 → 한도 5
    assert R['shared_clip'][end, 0] == pytest.approx(1.96)
    assert np.abs(np.diff(R['shared_c'][:, 0])).max() <= 20 * DT + 1e-9  # 합계 변화율 20 mm/s


def test_s_jump_resets_residual():
    res = StubResidual([0.0, 0.0, 0.0, 0.0])
    scn = make_scn()
    model = PartErrorModel(scn)
    drv = SharedDriver(RulePolicy('rule'), model, ScriptedExpert(model, np.eye(4), np.random.default_rng(0)),
                       HumanCorrection(), lambda: (None, False, False, None), residual=res, sensor_seed=1)
    ev = []
    for k in range(50):
        if k == 20:
            drv.s += 5 * MM / model.L                                    # 넘겨받았다 돌려줌: 진행도 5 mm 건너뜀
        ev.append(drv.step(DT, np.eye(4))['extra']['residual_event'])
    assert ev[0] == 1 and ev[20] == 3 and sum(e > 0 for e in ev) == 2 and res.resets == 2


def test_chunk_labels_pad_and_mask():
    lab = np.arange(5, dtype=float)[:, None] * np.ones(4)
    keep = np.array([True, True, False, True, True])
    ch, m = chunk_labels(lab, 3, keep)
    assert ch.shape == (5, 3, 4) and m.shape == (5, 3)
    assert np.allclose(ch[0, :, 0], [0, 1, 2]) and list(m[0]) == [True, True, False]   # 빠진 프레임 칸
    assert np.allclose(ch[4, :, 0], [4, 4, 4]) and list(m[4]) == [True, False, False]  # 끝을 넘는 칸
    assert chunk_labels(np.zeros((0, 4)), 3)[0].shape == (0, 3, 4)
