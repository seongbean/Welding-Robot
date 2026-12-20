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
