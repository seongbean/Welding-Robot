"""용접 단계 전이 모듈 단위 시험: 입력 신호를 직접 넣어 전이 조건·타이머·인터록을 본다."""
import numpy as np
import pytest

from weld_cycle.faults import FaultPlan
from weld_cycle.state_machine import ARC_PHASES, CycleConfig, CycleStateMachine, Inputs
from weld_cycle.welder import VirtualWelder

DT = 0.01


def run(sm, n, **kw):
    for _ in range(n):
        sm.step(DT, Inputs(**kw))
    return sm.phase


def to_weld(sm):
    sm.step(DT, Inputs(trigger=True))
    assert sm.phase == 'approach'
    run(sm, 5, prescan_done=True, at_start=False)
    assert sm.phase == 'approach'
    run(sm, 25, prescan_done=True, at_start=True)            # start_settle_s 0.2 s
    assert sm.phase == 'arc_on' and sm.arc_cmd
    sm.step(DT, Inputs(arc_detected=True))
    assert sm.phase == 'weld'


def test_happy_path():
    sm = CycleStateMachine(CycleConfig())
    assert not sm.arc_cmd
    to_weld(sm)
    run(sm, 100, arc_detected=True)
    assert sm.phase == 'weld'
    sm.step(DT, Inputs(arc_detected=True, seam_end=True))
    assert sm.phase == 'crater' and sm.arc_cmd and sm.crater_cmd
    run(sm, 49, arc_detected=True)
    assert sm.arc_cmd                                            # 크레이터 0.5 s 동안 아크 유지
    run(sm, 2, arc_detected=True)
    assert sm.phase == 'crater' and not sm.arc_cmd and not sm.crater_cmd    # 아크 OFF 명령, 확인 대기
    sm.step(DT, Inputs(arc_detected=False))
    assert sm.phase == 'retract' and not sm.arc_cmd
    sm.step(DT, Inputs(at_park=True))
    assert sm.phase == 'idle' and sm.result == 'done' and sm.cycles == 1
    assert [t.dst for t in sm.transitions] == ['approach', 'arc_on', 'weld', 'crater', 'retract', 'idle']


def test_trigger_needs_path():
    sm = CycleStateMachine()
    sm.step(DT, Inputs(trigger=True, path_ready=False))
    assert sm.phase == 'idle' and sm.event == 'path_not_ready'


def test_ignition_timeout_retracts():
    sm = CycleStateMachine(CycleConfig(ignition_timeout_s=0.3))
    sm.step(DT, Inputs(trigger=True))
    run(sm, 25, prescan_done=True, at_start=True)
    assert sm.phase == 'arc_on'
    run(sm, 31)
    assert sm.phase == 'retract' and not sm.arc_cmd and sm.transitions[-1].reason == 'ignition_timeout'
    sm.step(DT, Inputs(at_park=True))
    assert sm.phase == 'idle' and sm.result == 'ignition_failed'


def test_tracking_error_must_persist():
    sm = CycleStateMachine(CycleConfig(track_err_mm=3.0, track_err_s=0.3))
    to_weld(sm)
    run(sm, 20, arc_detected=True, track_err_mm=5.0)          # 0.2 s: 짧은 튐은 넘김
    run(sm, 5, arc_detected=True, track_err_mm=0.5)
    assert sm.phase == 'weld'
    run(sm, 31, arc_detected=True, track_err_mm=5.0)
    assert sm.phase == 'paused' and sm.pause_reason == 'tracking_error' and not sm.arc_cmd


def test_seam_lost_only_where_expected():
    sm = CycleStateMachine(CycleConfig(seam_lost_s=0.5))
    to_weld(sm)
    run(sm, 100, arc_detected=True, section_valid=False, section_expected=False)   # 이음매 끝 30 mm
    assert sm.phase == 'weld'
    run(sm, 51, arc_detected=True, section_valid=False)
    assert sm.phase == 'paused' and sm.pause_reason == 'seam_lost'


def test_pause_resume_and_abort():
    sm = CycleStateMachine()
    to_weld(sm)
    sm.step(DT, Inputs(arc_detected=True, ik_ok=False))
    assert sm.phase == 'paused' and sm.paused_from == 'weld' and not sm.arc_cmd
    sm.step(DT, Inputs(trigger=True, arc_detected=True))     # 아크가 아직 꺼지지 않았으면 재개 안 함
    assert sm.phase == 'paused'
    sm.step(DT, Inputs(trigger=True))
    assert sm.phase == 'approach' and sm.event == 'resume'
    run(sm, 25, prescan_done=True, at_start=True)
    sm.step(DT, Inputs(arc_detected=True))
    assert sm.phase == 'weld'
    sm.step(DT, Inputs(arc_detected=True, stop=True))
    assert sm.phase == 'paused' and sm.pause_reason == 'stop'
    sm.step(DT, Inputs(stop=True))
    assert sm.phase == 'retract'
    sm.step(DT, Inputs(at_park=True))
    assert sm.result == 'aborted'


def test_retract_pause_resumes_retract():
    sm = CycleStateMachine()
    sm.step(DT, Inputs(trigger=True))
    sm.step(DT, Inputs(stop=True))
    sm.step(DT, Inputs(stop=True))
    assert sm.phase == 'retract'
    sm.step(DT, Inputs(ik_ok=False))
    assert sm.phase == 'paused' and sm.paused_from == 'retract'
    sm.step(DT, Inputs(trigger=True))
    assert sm.phase == 'retract'


def test_hard_interlock_latches():
    sm = CycleStateMachine()
    to_weld(sm)
    sm.step(DT, Inputs(arc_detected=True, estop=True))
    assert sm.phase == 'fault' and not sm.arc_cmd and sm.result == 'fault:estop'
    sm.step(DT, Inputs(estop=True, interlock_reset=True))     # 눌린 채로는 풀리지 않음
    assert sm.phase == 'fault'
    sm.step(DT, Inputs(trigger=True))                          # 트리거로도 안 풀림
    assert sm.phase == 'fault'
    sm.step(DT, Inputs(interlock_reset=True))
    assert sm.phase == 'idle'
    sm.step(DT, Inputs(trigger=True))
    assert sm.phase == 'approach'
    sm.step(DT, Inputs(workspace_ok=False))
    assert sm.phase == 'fault' and sm.fault_reason == 'workspace'


def test_arc_off_unconfirmed_faults():
    sm = CycleStateMachine(CycleConfig(crater_time_s=0.1, arc_off_timeout_s=0.2))
    to_weld(sm)
    sm.step(DT, Inputs(arc_detected=True, seam_end=True))
    run(sm, 40, arc_detected=True)                             # 아크 OFF를 보냈는데 전류가 남음
    assert sm.phase == 'fault' and sm.fault_reason == 'arc_off_unconfirmed'


def test_arc_only_in_arc_phases_random():
    """무작위 입력으로 오래 돌려도 아크 명령은 아크 단계에서만 나온다."""
    rng = np.random.default_rng(0)
    sm = CycleStateMachine(CycleConfig(start_settle_s=0.02, ignition_timeout_s=0.1, crater_time_s=0.05))
    names = ['trigger', 'stop', 'prescan_done', 'at_start', 'arc_detected', 'seam_end', 'section_valid', 'ik_ok',
             'at_park', 'interlock_reset']
    seen = set()
    for _ in range(20000):
        kw = {n: bool(rng.uniform() < (0.9 if n in ('ik_ok', 'section_valid') else 0.3)) for n in names}
        kw['estop'] = bool(rng.uniform() < 0.002)
        kw['track_err_mm'] = float(rng.uniform(0, 4))
        sm.step(DT, Inputs(**kw))
        seen.add(sm.phase)
        assert not sm.arc_cmd or sm.phase in ARC_PHASES
    assert {'approach', 'arc_on', 'weld', 'crater', 'retract', 'paused', 'fault', 'idle'} <= seen


def test_config_load(tmp_path):
    cfg = CycleConfig.load()
    assert cfg.crater_time_s == 0.5 and cfg.track_err_mm == 3.0
    assert CycleConfig.load(track_err_mm=2).track_err_mm == 2.0
    with pytest.raises(KeyError):
        CycleConfig.load(no_such=1)


def test_virtual_welder():
    w = VirtualWelder(ignite_delay_s=0.05, off_delay_s=0.03)
    assert not any(w.step(DT, True) for _ in range(4)) and w.step(DT, True)
    assert w.step(DT, False) and w.step(DT, False) and not w.step(DT, False)
    w.fail_ignition = True
    assert not any(w.step(DT, True) for _ in range(50))


def test_fault_plan():
    plan = FaultPlan.from_specs(['seam_lost@0.5:0.2,ik_fail@0.6', 'ignition_fail', 'abort@0.7'])
    assert plan.ignition_fail and len(plan.faults) == 3
    plan.update(0.0, 'weld', 0.4)
    assert plan.section_ok and plan.ik_ok
    plan.update(1.0, 'weld', 0.5)
    assert not plan.section_ok
    plan.update(1.3, 'weld', 0.6)
    assert plan.section_ok and not plan.ik_ok
    plan.update(2.0, 'weld', 0.7)
    assert plan.stop
    plan.update(2.2, 'paused', 0.7)
    assert not plan.stop
    plan.update(2.6, 'paused', 0.7)
    assert plan.stop                                           # abort: 0.5 s 뒤 두 번째 중지
    with pytest.raises(ValueError):
        FaultPlan.from_specs(['nope@0.1'])
