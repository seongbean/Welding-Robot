"""운동학 전체 사이클 시험: 짧은 시나리오로 규칙 전문가·규칙 기준선 사이클, 고장 주입, 기록 형식, CLI."""
import copy
import json

import numpy as np
import pytest
import yaml

from learning.evaluate import load_policy
from learning.policy_driver import PolicyDriver, episode_metrics
from sim_errors.episode import Recorder, default_home_pose
from sim_errors.expert import ScriptedExpert
from sim_errors.make_scenarios import DEFAULT_CFG, make_batch
from sim_errors.part_errors import PartErrorModel, save_scenario
from weld_cycle import run_kinematic as rk
from weld_cycle.driver import weld_rows


@pytest.fixture(scope='module')
def scn():
    with open(DEFAULT_CFG, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    _, s = make_batch(cfg, {'clean': 0, 'single': 0, 'mixed': 1, 'hard': 0}, seed=3)[0]
    s = copy.deepcopy(s)
    s['geometry']['length'] = 0.08
    return s


def phases(rows):
    ph = rows['phase'].astype(str)
    return [ph[0]] + [b for a, b in zip(ph[:-1], ph[1:]) if b != a]


def test_expert_cycle(scn):
    rec, drv = rk.run_episode(scn, 'expert')
    rows = rec.arrays()
    assert drv.result == 'done'
    assert phases(rows) == ['approach', 'arc_on', 'weld', 'crater', 'retract', 'idle']
    assert np.all(np.diff(rows['t']) > 0)                              # 사이클 시각
    stage = rows['cycle_stage'].astype(str)
    assert {'above', 'scan', 'descend', 'lift', 'park'} <= set(stage)
    # 끝은 대기 위치, 아크는 아크 단계에서만, 용접 행은 이음매 끝까지
    assert np.linalg.norm(rows['T_target'][-1, :3, 3] - drv.T_park[:3, 3]) < 1e-6
    arc = rows['arc_cmd'].astype(bool)
    assert not (arc & ~np.isin(rows['phase'].astype(str), ['arc_on', 'weld', 'crater'])).any()
    w = weld_rows(rows)
    assert w['s'][-1] == pytest.approx(1.0) and w['done'][-1]
    assert rows['done'][-1] and not rows['done'][0]


def test_rule_policy_weld_matches_weld_only(scn):
    """사이클 안의 용접 단계는 용접 구간만 실행(같은 센서 시드)과 같은 오차를 낸다."""
    pol = load_policy('rule')
    rec, drv = rk.run_episode(scn, 'rule', pol, sensor_seed=5)
    rows = rec.arrays()
    assert drv.result == 'done'
    assert np.isnan(rows['policy_c'][0]).all()                         # 용접 행이 아니면 NaN
    w = weld_rows(rows)
    m_cycle = episode_metrics(w, scn)
    model = PartErrorModel(scn)
    ex = ScriptedExpert(model, default_home_pose(), weld_only=True)
    d = PolicyDriver(pol, model, ex, sensor_seed=5)
    ref, T = Recorder(), ex.start_pose()
    while not d.done:
        r = d.step(0.01, T)
        T = r['T_target']
        ref.add_expert(r, T_meas=T, **r['extra'])
    m_ref = episode_metrics(ref.arrays(), scn)
    for k in ('lateral', 'height', 'work', 'travel'):
        assert m_cycle[k] == pytest.approx(m_ref[k], abs=0.02), k


@pytest.mark.parametrize('inject, result, path', [
    (['ignition_fail'], 'ignition_failed', ['approach', 'arc_on', 'retract', 'idle']),
    (['abort@0.3'], 'aborted', ['approach', 'arc_on', 'weld', 'paused', 'retract', 'idle']),
    (['estop@0.3'], 'fault:estop', ['approach', 'arc_on', 'weld', 'fault']),
    (['track@0.3:5'], 'done', ['approach', 'arc_on', 'weld', 'paused', 'approach', 'arc_on', 'weld', 'crater',
                               'retract', 'idle']),
])
def test_faults(scn, inject, result, path):
    rec, drv = rk.run_episode(scn, 'expert', faults=inject, resume_after=1.0)   # abort의 두 번째 중지(0.5 s)보다 늦게
    assert drv.result == result
    assert phases(rec.arrays()) == path


def test_resume_continues_progress(scn):
    rec, drv = rk.run_episode(scn, 'expert', faults=['stop@0.4'], resume_after=0.3)
    rows = rec.arrays()
    assert drv.result == 'done'
    w = weld_rows(rows)
    assert np.all(np.diff(w['s']) >= -1e-12)                           # 진행도는 되돌아가지 않음
    ph = rows['phase'].astype(str)
    i = np.flatnonzero(ph == 'paused')
    assert len(i) and not rows['arc_cmd'][i].any()
    s_pause = rows['s'][i[0]]
    first_after = np.flatnonzero((ph == 'weld') & (np.arange(len(ph)) > i[-1]))[0]
    assert rows['s'][first_after] == pytest.approx(s_pause, abs=2e-3)


def test_recorder_pads_missing_fields():
    rec = Recorder()
    rec.add(t=0.0, a=1.0)
    rec.add(t=0.1, b=np.ones(2), c=True, d='x', e=3)
    rec.add(t=0.2, a=2.0)
    out = rec.arrays()
    assert len(rec) == 3
    assert np.isnan(out['a'][1]) and out['a'][2] == 2.0
    assert out['b'].shape == (3, 2) and np.isnan(out['b'][0]).all()
    assert out['c'].tolist() == [False, True, False] and out['d'].tolist() == ['', 'x', '']
    assert out['e'].tolist() == [0, 3, 0]


def test_cli(tmp_path, scn):
    batch = tmp_path / 'batch'
    batch.mkdir()
    save_scenario(scn, str(batch / 'a.json'))
    out = tmp_path / 'out'
    assert rk.main(['--scenarios', str(batch), '--out', str(out), '--inject', 'seam_lost@0.2:1.0']) == 0
    rep = json.loads((out / 'cycle_report.json').read_text(encoding='utf-8'))
    assert rep['results'] == {'done': 1} and rep['arc_outside_arc_phases'] == 0
    assert rep['episodes'][0]['pause_reasons'] == ['seam_lost']
    d = np.load(out / 'a.npz')
    meta = json.loads(str(d['meta_json']))
    assert meta['runner'] == 'kinematic_cycle' and meta['cycle']['result'] == 'done'


class FrameSensor:
    """렌더 센서 흉내 (PolicyDriver sensor): every 주기마다 한 장, stop_s 진행도부터는 장이 끊김. 단면은 계산 단면."""

    def __init__(self, model, every=10, stop_s=None):
        self.m, self.every, self.stop_s, self.n, self.s = model, every, stop_s, 0, 0.0
        self.rng = np.random.default_rng(0)
        self.look = model.scn['sensors']['laser_lookahead'] / model.L

    def capture(self, t, T_tool, s):
        self.n += 1
        self.s = s

    def pop(self):
        if self.n % self.every or (self.stop_s is not None and self.s >= self.stop_s):
            return []
        return [(self.s + self.look, self.m.laser(self.s, self.s, self.rng))]


@pytest.mark.parametrize('stop_s, pauses', [(None, []), (0.2, ['seam_lost'])])
def test_render_frames_between_cycles_are_not_seam_lost(scn, stop_s, pauses):
    """렌더 센서는 장 사이 주기의 단면이 NaN이다. 그 주기는 단면 분실로 세지 않고(장 0.1 s 간격, seam_lost 0.5 s보다 짧지 않게
    0.1 s로 둠), 장이 아예 끊기면 section_stale_s 뒤부터 분실로 쳐서 일시정지한다."""
    from weld_cycle.driver import AutoInputs, CycleDriver
    model = PartErrorModel(scn)
    ex = ScriptedExpert(model, default_home_pose(), np.random.default_rng(0), weld_only=True)
    weld = PolicyDriver(load_policy('rule'), model, ex, sensor=FrameSensor(model, every=10, stop_s=stop_s))
    drv = CycleDriver(model, weld, inputs=AutoInputs(None))
    T_meas = drv.T_park.copy()
    rows = []
    while not drv.done:
        r = drv.step(0.01, T_meas)
        T_meas = r['T_target']
        rows.append((r['phase'], r['extra']['section_valid'], r['s'], r['t']))
    got = [x['reason'] for x in drv.summary()['transitions'] if x['dst'] == 'paused']
    assert got == pauses
    if stop_s is None:
        assert drv.result == 'done'
        v = [v for ph, v, s, t in rows if ph == 'weld' and s * model.L + model.scn['sensors']['laser_lookahead'] < model.L]
        assert len(v) > 100 and np.mean(v) > 0.9     # 장 사이 주기(10주기 중 9)는 유효 유지. 남은 것은 시나리오 단면 결측
    else:
        t_stop = [t for ph, v, s, t in rows if ph == 'weld' and s >= stop_s][0]
        t_pause = [t for ph, v, s, t in rows if ph == 'paused'][0]
        assert t_pause - t_stop == pytest.approx(0.3 + 0.5, abs=0.12)    # section_stale_s + seam_lost_s


def test_cycle_report_reads_folder(tmp_path, scn):
    """weld_cycle.report: 사이클 기록 폴더 → 결과별 수, 단계 시간, 임계값 근거 (고장 넣은 기록은 근거에서 뺌)."""
    from weld_cycle import report
    for name, inject in (('a', []), ('b', ['seam_lost@0.3:1.0'])):
        rec, drv = rk.run_episode(scn, 'expert', faults=inject)
        rec.save(str(tmp_path / f'{name}.npz'), scn, result=drv.result, runner='kinematic_cycle', cycle=drv.summary())
    assert report.main([str(tmp_path)]) == 0
    res = json.loads((tmp_path / 'cycle_summary.json').read_text(encoding='utf-8'))
    assert res['n'] == 2 and res['results'] == {'done': 2} and res['arc_outside_arc_phases'] == 0
    ev = res['evidence_no_fault']
    assert ev['n'] == 1 and ev['pauses'] == 0 and ev['section_lost_s_max'] < 0.1     # 시나리오 단면 결측 몇 주기
    assert ev['track_err_mm_max'] is not None and ev['track_err_mm_max'] < 3.0
    b = [e for e in res['episodes'] if e['file'] == 'b.npz'][0]
    assert b['pause_reasons'] == ['seam_lost'] and b['section_lost_s'] >= 0.45
    assert set(res['mean_phase_s_done']) >= {'approach', 'arc_on', 'weld', 'crater', 'retract'}

# --- 관절 공간 이동 (Isaac 실행기의 setup_joints): 장난감 팔 q = [위치 m, 회전벡터 rad]
def _toy_arm(max_lift_mm=None, seam_p=None, seam_n=None):
    from sim_errors.part_errors import R_to_rotvec, rotvec_to_R

    def fk(q):
        T = np.eye(4)
        T[:3, :3] = rotvec_to_R(np.asarray(q[3:6]))
        T[:3, 3] = q[:3]
        return T

    def ik(T, seed):
        if max_lift_mm is not None and float(np.dot(T[:3, 3] - seam_p, seam_n)) > max_lift_mm * 1e-3 + 1e-9:
            return np.asarray(seed, dtype=float), False, 0.01        # 이보다 위는 팔이 안 닿음
        return np.concatenate([T[:3, 3], R_to_rotvec(T[:3, :3])]), True, 0.0
    return fk, ik


class _StopAt(rk.AutoInputs):
    """t_stop초에 중지를 두 번 (두 번째는 재개 없이 후퇴)."""

    def __init__(self, t_stop):
        super().__init__(None)
        self.t_stop = t_stop

    def __call__(self, ctx):
        out = super().__call__(ctx)
        out['stop'] = self.t_stop <= ctx['t'] < self.t_stop + 0.05 or self.t_stop + 0.2 <= ctx['t'] < self.t_stop + 0.25
        return out


def _run_joint_cycle(scn, max_lift_mm=None, faults=(), dt=0.01, inputs=None):
    from weld_cycle.driver import CycleDriver, start_target
    from weld_cycle.faults import FaultPlan
    model = PartErrorModel(scn)
    drv = CycleDriver(model, rk.make_weld('expert', None, model, 0), inputs=inputs or rk.AutoInputs(1.0),
                      faults=FaultPlan.from_specs(faults))
    p0 = start_target(drv.weld, 0.0)[:3, 3]
    n0 = model.seam_est(0.0)[1][0][:, 2]
    fk, ik = _toy_arm(max_lift_mm, p0, n0)
    home_T = drv.T_park.copy()
    home_T[:3, 3] += np.array([0.0, 0.0, 0.2])
    from sim_errors.part_errors import R_to_rotvec
    q_home = np.concatenate([home_T[:3, 3], R_to_rotvec(home_T[:3, :3])])
    why = drv.setup_joints(fk, ik, q_home, ik(start_target(drv.weld, 0.0), q_home)[0])
    if why:
        return why, drv, None
    rec, q, qt_rows = Recorder(), q_home.copy(), []
    while not drv.done:
        drv.observe_q(q)
        r = drv.step(dt, fk(q))
        if r['q_target'] is not None:
            q = r['q_target']
            qt_rows.append(r['extra']['cycle_stage'])
        else:
            q = ik(r['T_target'], q)[0]
        rec.add_expert(r, T_meas=r['T_target'], status='ok', **r['extra'])
    return '', drv, (rec.arrays(), qt_rows, q, q_home)


def test_joint_moves_home_to_park(scn):
    why, drv, (rows, qt_stages, q_end, q_home) = _run_joint_cycle(scn)
    assert why == '' and drv.result == 'done'
    assert set(qt_stages) == {'home'}                                  # 관절 목표는 홈 ↔ 대기 위치 구간에서만
    stage = rows['cycle_stage'].astype(str)
    assert list(dict.fromkeys(stage[rows['phase'].astype(str) == 'retract'])) == ['lift', 'home']
    assert np.abs(q_end - q_home).max() < 1e-9                         # 홈 자세로 돌아옴
    assert np.linalg.norm(rows['T_target'][0, :3, 3] - q_home[:3]) < 0.01
    assert drv.park_lift_used_mm == pytest.approx(100.0)
    # 작업공간 상자는 홈 ↔ 대기 관절 이동 경로를 담는다
    assert drv.ptp_pts.shape == (21, 3)
    assert np.all(drv.ptp_pts >= drv.ws_lo) and np.all(drv.ptp_pts <= drv.ws_hi)


def test_joint_park_lowered_when_out_of_reach(scn):
    why, drv, _ = _run_joint_cycle(scn, max_lift_mm=35.0)
    assert why == '' and drv.result == 'done'
    assert drv.park_lift_used_mm == pytest.approx(30.0)                # 10 mm씩 올려 닿는 가장 높은 곳
    assert drv.approach_height_used_mm == pytest.approx(30.0)          # 스캔 높이도 그만큼
    why, drv, _ = _run_joint_cycle(scn, max_lift_mm=15.0)
    assert why.startswith('대기 위치 역기구학 실패')


def test_joint_stop_before_part_goes_home(scn):
    """대기 위치 전(홈 → 대기 관절 이동 중)에 멈추면 lift 없이 관절로 홈에 바로 간다."""
    why, drv, (rows, _, q_end, q_home) = _run_joint_cycle(scn, inputs=_StopAt(0.3))
    assert drv.result == 'aborted'
    stage = rows['cycle_stage'].astype(str)
    assert 'lift' not in set(stage) and 'above' not in set(stage)
    assert np.abs(q_end - q_home).max() < 1e-9


def test_wait_before_trigger_not_in_time_limit(scn):
    """사람이 s를 늦게 눌러도 시작 전 대기 시간은 사이클 시간 한도(t_max)에 들어가지 않는다 (Isaac 작업자 시험에서 대기만 하다 timeout)."""
    from weld_cycle.driver import CycleDriver
    from weld_cycle.run_kinematic import make_weld

    class Late:
        def __call__(self, ctx):
            return {'trigger': ctx['t'] >= 20.0}

    model = PartErrorModel(scn)
    drv = CycleDriver(model, make_weld('expert', None, model, 0), inputs=Late())
    drv.t_max = 15.0 + drv.t_max - 300.0     # 대기(20 s)보다 짧고 사이클 자체보다는 긴 한도
    T = drv.T_park.copy()
    while not drv.done:
        T = drv.step(0.01, T)['T_target']
    assert drv.result == 'done' and drv.t_wait == pytest.approx(20.0, abs=0.05)


def test_estop_while_idle_is_fault_result(scn):
    """시작 전 대기에서 비상정지: 끝난 사이클은 없지만 결과는 timeout이 아니라 fault:estop."""
    from weld_cycle.driver import CycleDriver
    from weld_cycle.run_kinematic import make_weld

    model = PartErrorModel(scn)
    drv = CycleDriver(model, make_weld('expert', None, model, 0), inputs=lambda ctx: {'estop': ctx['t'] >= 1.0})
    T = drv.T_park.copy()
    while not drv.done:
        T = drv.step(0.01, T)['T_target']
    assert drv.result == 'fault:estop' and drv.sm.cycles == 0
