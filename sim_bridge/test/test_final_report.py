"""final_report 시험: 가짜 receiver로 만든 가상 작업자 공유 제어 기록과 꾸민 최종 묶음 요약으로 보고서·판단을 낸다."""
import copy
import json
import os

import pytest
import yaml

pytest.importorskip('pinocchio')
from test_batch_link import FakeReceiver  # noqa: E402
from test_shared_link import HOME, HERE, ScriptedKeys  # noqa: E402

import final_report  # noqa: E402
import shared_to_sim  # noqa: E402
from common import paths  # noqa: E402
from sim_errors.make_scenarios import DEFAULT_CFG, make_batch  # noqa: E402
from sim_errors.part_errors import save_scenario  # noqa: E402


def fake_row(name, fam, err, base=1.0, ok=0.99):
    r = {'file': name + '.npz', 'family': fam, 'kind': 'mixed', 'done': 1.0, 'speed_err': 0.0, 'weave_amp_err': 0.0,
         'weave_hz_err': 0.0, 'sensor_ok_rate': ok}
    for a in final_report.AXES:
        r[a], r[a + '_base'], r[a + '_p95'] = err, base, err * 2
    return r


def write_eval(folder, rows, sensor):
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, 'eval_isaac.json'), 'w', encoding='utf-8') as f:
        json.dump({'n': len(rows), 'failed_runs': [], 'skipped': {}, 'episodes': rows}, f)
    if sensor != 'computed':      # meta만 읽으므로 빈 기록에 sensor만 넣는다
        import numpy as np
        np.savez(os.path.join(folder, rows[0]['file']), meta_json=json.dumps({'sensor': sensor}))


class NoKeys(ScriptedKeys):
    def __init__(self):
        self.pending, self.calls = [], 0


def test_final_report(tmp_path, monkeypatch):
    monkeypatch.setenv(paths.ENV_VAR, str(tmp_path / 'outputs'))
    exp = '20261220-test-final'
    root = paths.exp_dir(exp, create=True)
    # 1. 최종 묶음: 시편군 둘, final_in 둘씩 + final_x2 하나
    batch = root / 'batch'
    batch.mkdir()
    names = []
    for fam in ('fillet_t', 'butt_v'):
        for k in range(2):
            names.append((f'final_in_{fam}_mixed_{k:04d}', fam))
        names.append((f'final_x2_{fam}_mixed_0000', fam))
    for n, _ in names:
        (batch / (n + '.json')).write_text('{}')
    rend = {'sensor': 'render', 'noise_mm': 0.0, 'ok_rate': 0.99}
    write_eval(root / 'runs' / 'base-v1-render' / 'isaac', [fake_row(n, f, 0.2) for n, f in names], rend)
    write_eval(root / 'runs' / 'base-v1-computed-isaac' / 'isaac', [fake_row(n, f, 0.15) for n, f in names], 'computed')
    write_eval(root / 'runs' / 'rule-computed-isaac' / 'isaac', [fake_row(n, f, 0.3) for n, f in names], 'computed')

    # 2. 잔차 폐루프: 규칙 정책으로 세 실행 × 작업자 둘 (잔차 없음 → 판단은 불합격이어야 함)
    with open(DEFAULT_CFG, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    scn_dir = tmp_path / 'rbatch'
    scn_dir.mkdir()
    name, scn = make_batch(cfg, {'clean': 1, 'single': 0, 'mixed': 0, 'hard': 0}, seed=2)[0]
    scn = copy.deepcopy(scn)
    scn['geometry']['length'] = 0.05
    save_scenario(scn, str(scn_dir / name))
    monkeypatch.setattr(shared_to_sim, 'Keys', NoKeys)
    for run in ('R0', 'mlp_n100_s0', 'act_n100_s0'):
        for op in ('none', 'standard'):
            rx = FakeReceiver(('127.0.0.1', 19894), ('127.0.0.1', 19895))
            rx.start()
            argv = ['--policy', 'rule', '--scenarios', str(scn_dir), '--split', 'all', '--exp', exp, '--run', run,
                    '--operator', op, '--cam-bias', '0,0.5,1,0', '--follower-urdf', os.path.join(HERE, 'test_arm.urdf'),
                    '--follower-config', os.path.join(HERE, 'follower_test_arm.yaml'), f'--home-q={HOME}',
                    '--send', '127.0.0.1:19894', '--listen', '127.0.0.1:19895', '--max-time', '60']
            try:
                assert shared_to_sim.main(argv) == 0
            finally:
                rx.stop = True
                rx.join(2)
                rx.sock.close()
            assert len(list((root / 'runs' / run / f'shared_{op}').glob('*.npz'))) == 1

    assert final_report.main(['--exp', exp]) == 0
    with open(root / 'final_summary.json', encoding='utf-8') as f:
        s = json.load(f)
    ch = s['final']['checks']
    assert ch['completion']['pass'] and ch['completion']['total'] == 4 and ch['completion']['batch_total'] == 4
    assert ch['sensor_ok']['pass'] and ch['vs_rule']['pass'] and ch['gain']['pass']
    assert ch['render_vs_computed']['pass']                  # 0.2 − 0.15 = 0.05 ≤ 0.1 mm, 0.3°
    assert s['final']['runs']['render']['x2']['all']['n'] == 2
    v = s['residual']['verdict']
    assert v['n_none'] == 1 and v['n_op'] == 1 and not v['pass']     # 잔차 없음: 오차 감소 0, p99 없음
    assert set(s['residual']['runs']['R0']) == {'shared_none', 'shared_standard'}
    text = (root / 'report.md').read_text(encoding='utf-8')
    assert '렌더 센서 최종 묶음' in text and '채택 판단' in text
    assert (root / 'runs' / 'R0' / 'shared_none' / 'final_rows.json').is_file()
