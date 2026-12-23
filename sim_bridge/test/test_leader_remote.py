"""원격 리더(노트북 송신기 → 데스크탑 NetDriver) 시험: 루프백 UDP로 관절·그리퍼·키 전달, 끊김, 키 중복·손실, 공유 제어 실행기 연결."""
import copy
import os
import socket
import sys
import threading
import time

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import leader_remote  # noqa: E402
from leader_remote import KeyLog, NetDriver, Sender, TeeStdout, decode, encode, fit  # noqa: E402


class FixedDriver:
    def __init__(self, q, aux=0.1):
        self.q, self.aux, self.fail = np.asarray(q, dtype=float), aux, False

    def read(self):
        if self.fail:
            raise IOError('서보 sync read 실패')
        return self.q.copy(), self.aux

    def close(self):
        pass


class KeySink:
    def __init__(self):
        self.got = []

    def push(self, ch):
        self.got.append(ch)


def free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(('127.0.0.1', 0))
    port = s.getsockname()[1]
    s.close()
    return port


def wait(cond, timeout=2.0):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if cond():
            return True
        time.sleep(0.005)
    return False


def read_ok(drv):
    try:
        drv.read()
        return True
    except IOError:
        return False


def test_packet_roundtrip_and_rejects_garbage():
    msg = decode(encode('abc', 7, [0.1, -0.2], 0.5, [(3, 's')], err=None))
    assert msg['seq'] == 7 and msg['q'] == [0.1, -0.2] and msg['aux'] == 0.5 and msg['keys'] == [[3, 's']]
    assert decode(b'not json') is None and decode(b'{"v": 99, "seq": 1}') is None and decode(b'\xff\xfe') is None


def test_keylog_repeats_then_expires_and_filters():
    kl = KeyLog(repeat_s=0.05)
    assert kl.push('S') and not kl.push('z') and not kl.push('ab')
    assert kl.recent() == [(0, 's')] and kl.recent() == [(0, 's')]       # 패킷마다 다시 실림
    time.sleep(0.07)
    assert kl.recent() == []


def test_sender_to_netdriver_joints_keys_ack_and_stale():
    port = free_port()
    drv = NetDriver(f'127.0.0.1:{port}', 6, log=lambda m: None)
    early = KeySink()
    src = FixedDriver([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], aux=0.15)
    snd = Sender(src, ('127.0.0.1', port), rate=200)
    stop = threading.Event()
    th = threading.Thread(target=snd.run, args=(stop,), daemon=True)
    try:
        th.start()
        assert wait(lambda: read_ok(drv))
        q, aux = drv.read()
        assert np.allclose(q, src.q) and aux == pytest.approx(0.15)
        snd.keylog.push('s')                    # keys를 붙이기 전에 온 키는 모아 두었다가 넣는다
        time.sleep(0.05)
        drv.keys = early
        assert wait(lambda: early.got == ['s'])
        for ch in 'rcq':
            snd.keylog.push(ch)
        time.sleep(leader_remote.KEY_REPEAT_S + 0.1)           # 같은 키가 여러 패킷에 실려도 한 번만
        assert early.got == ['s', 'r', 'c', 'q']
        assert wait(lambda: snd.desktop_ok)                    # 데스크탑 응답
        src.fail = True                                        # 노트북에서 서보 읽기 실패 → 값 없음
        assert wait(lambda: not read_ok(drv), timeout=1.0)
        src.fail = False
        assert wait(lambda: read_ok(drv))
        stop.set()
        th.join(1)
        assert wait(lambda: not read_ok(drv), timeout=1.0)    # 송신기가 멈추면 STALE_S 뒤 값 없음
        st = drv.take_stats()
        assert st['rx'] > 50 and st['lost'] == 0 and st['keys'] == 4 and st['read_err'] > 0
        assert st['gap_p99_ms'] is not None and st['peer'].startswith('127.0.0.1:')
        assert drv.take_stats()['rx'] == 0                     # 통계는 꺼낸 뒤 0
    finally:
        stop.set()
        snd.close()
        drv.close()


def test_netdriver_drops_old_counts_lost_and_new_session_keys():
    port = free_port()
    drv = NetDriver(f'127.0.0.1:{port}', 2, log=lambda m: None)
    sink = KeySink()
    drv.keys = sink
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    to = ('127.0.0.1', port)
    try:
        sock.sendto(encode('A', 10, [1.0, 2.0], 0.5, [(0, 's')]), to)      # 첫 패킷의 키는 이전 실행 것일 수 있어 넣지 않음
        assert wait(lambda: read_ok(drv))
        sock.sendto(encode('A', 11, [1.0, 2.0], 0.5, [(0, 's'), (1, 'r')]), to)
        sock.sendto(encode('A', 15, [3.0, 4.0], 0.5, [(1, 'r')]), to)       # 12~14 잃음
        sock.sendto(encode('A', 13, [9.0, 9.0], 0.5, []), to)               # 늦게 온 패킷은 버림
        sock.sendto(encode('A', 16, [3.0, float('nan')], 0.5, []), to)      # 잘못된 값 → 읽기 실패로 셈, 이전 값 유지
        sock.sendto(b'garbage', to)
        assert wait(lambda: drv.total['rx'] == 4 and drv.total['bad'] == 1)
        assert np.allclose(drv.read()[0], [3.0, 4.0])
        assert sink.got == ['r']
        sock.sendto(encode('B', 0, [5.0, 6.0], None, [(7, 'q')]), to)       # 송신기를 다시 켬: 새 세션
        assert wait(lambda: np.allclose(drv.read()[0], [5.0, 6.0]))
        sock.sendto(encode('B', 1, [5.0, 6.0], None, [(7, 'q'), (8, 'x')]), to)
        assert wait(lambda: sink.got == ['r', 'x'])
        assert drv.read()[1] is None
        st = drv.take_stats()
        assert st['lost'] == 3 and st['old'] == 1 and st['read_err'] == 1 and st['reconnect'] == 1
    finally:
        sock.close()
        drv.close()


def test_tee_splits_status_and_notes():
    class Out:
        def __init__(self):
            self.text = ''

        def write(self, s):
            self.text += s
            return len(s)

        def flush(self):
            pass

    class Drv:
        def __init__(self):
            self.status, self.notes = [], []

        def post_status(self, t):
            self.status.append(t.strip())

        def post_note(self, t):
            self.notes.append(t.strip())

    out, drv = Out(), Drv()
    tee = TeeStdout(out, drv)
    print('  준비됨: s = 시작', file=tee)
    print('\rweld s 0.1 | 클러치 OFF', end='', file=tee)
    print('\rweld s 0.2 | 클러치 ON', end='', file=tee)
    print('\n  결과 done, 10 주기', file=tee)
    assert out.text.startswith('  준비됨') and drv.notes == ['준비됨: s = 시작', '결과 done, 10 주기']
    assert drv.status[-1] == 'weld s 0.2 | 클러치 ON'


def test_fit_counts_wide_chars():
    assert fit('가나다', 4) == '가나' and fit('ab', 4) == 'ab  ' and fit('가a', 2) == '가'


def test_desktop_text_reaches_sender():
    port = free_port()
    drv = NetDriver(f'127.0.0.1:{port}', 6, log=lambda m: None)
    snd = Sender(FixedDriver([0.0] * 6), ('127.0.0.1', port), rate=200)
    stop = threading.Event()
    th = threading.Thread(target=snd.run, args=(stop,), daemon=True)
    try:
        drv.post_note('준비됨: s = 시작')
        drv.post_status('weld s 0.1')
        th.start()
        assert wait(lambda: snd.desk_status == 'weld s 0.1' and snd.new_notes == ['준비됨: s = 시작'])
        drv.post_note('결과 done')
        drv.post_note('기록 a.npz')
        assert wait(lambda: snd.new_notes == ['준비됨: s = 시작', '결과 done', '기록 a.npz'])   # 같은 줄은 한 번만
        assert not snd.desk_ended
        drv.post_note('결과 place')          # 끝나기 직전 줄도 닫을 때 마저 간다
        drv.close()
        assert wait(lambda: snd.desk_ended and snd.new_notes[-1] == '결과 place' and not snd.desktop_ok)
    finally:
        stop.set()
        th.join(1)
        snd.close()
        drv.close()


def test_sender_main_parses_address(monkeypatch):
    got = {}

    def fake_run(self, stop, status=None, status_period=0.5):
        got['to'] = self.to
        raise KeyboardInterrupt

    monkeypatch.setattr(leader_remote.Sender, 'run', fake_run)
    assert leader_remote.main(['--mock', '--to', '127.0.0.1']) == 0
    assert got['to'] == ('127.0.0.1', leader_remote.DEFAULT_PORT)
    assert leader_remote.main(['--mock', '--to', '127.0.0.1:19999']) == 0
    assert got['to'] == ('127.0.0.1', 19999)
    with pytest.raises(SystemExit):
        leader_remote.main(['--to', '127.0.0.1'])                         # --port나 --mock 없음


def test_shared_runner_with_remote_leader(tmp_path):
    """shared_to_sim --leader-udp: 노트북 송신기(mock 리더)가 보낸 관절과 키(s 시작, c 클러치, r 초기화)로 에피소드를 기록한다."""
    pytest.importorskip('pinocchio')
    import yaml
    from test_batch_link import FakeReceiver

    import shared_to_sim
    from learning.features import load_episode
    from sim_errors.make_scenarios import DEFAULT_CFG, make_batch
    from sim_errors.part_errors import save_scenario
    from weld_teleop.leader_drivers import MockDriver

    with open(DEFAULT_CFG, encoding='utf-8') as f:
        cfg = yaml.safe_load(f)
    scn_dir = tmp_path / 'batch'
    scn_dir.mkdir()
    name, scn = make_batch(cfg, {'clean': 1, 'single': 0, 'mixed': 0, 'hard': 0}, seed=2)[0]
    scn = copy.deepcopy(scn)
    scn['geometry']['length'] = 0.05
    save_scenario(scn, str(scn_dir / name))
    port = free_port()
    rx = FakeReceiver(('127.0.0.1', 19892), ('127.0.0.1', 19893))
    rx.start()
    snd = Sender(MockDriver(6, amplitude=0.1, has_aux=True), ('127.0.0.1', port), rate=100)
    stop = threading.Event()

    def operator():
        snd.run_thread = threading.Thread(target=snd.run, args=(stop,), daemon=True)
        snd.run_thread.start()
        time.sleep(1.5)                       # 실행기가 시작 자세에 놓고 s를 기다릴 때까지
        snd.keylog.push('s')
        time.sleep(0.6)
        snd.keylog.push('c')
        time.sleep(1.5)
        snd.keylog.push('c')
        time.sleep(0.6)
        snd.keylog.push('r')

    op = threading.Thread(target=operator, daemon=True)
    op.start()
    out = tmp_path / 'out'
    argv = ['--policy', 'rule', '--scenarios', str(scn_dir), '--split', 'all', '--out', str(out),
            '--leader-udp', f'127.0.0.1:{port}', '--clutch', 'key',
            '--follower-urdf', os.path.join(HERE, 'test_arm.urdf'),
            '--follower-config', os.path.join(HERE, 'follower_test_arm.yaml'),
            '--home-q=-0.02,-1.557,2.039,-2.053,-1.571,-1.591',
            '--send', '127.0.0.1:19892', '--listen', '127.0.0.1:19893', '--max-time', '60']
    try:
        assert shared_to_sim.main(argv) == 0
    finally:
        stop.set()
        rx.stop = True
        rx.join(2)
        rx.sock.close()
        snd.close()
    files = sorted(out.glob('*.npz'))
    assert len(files) == 1 and not files[0].name.endswith('.failed.npz')
    rec, _, meta = load_episode(str(files[0]))
    assert meta['leader'] == f'udp:127.0.0.1:{port}' and meta['clutch_source'] == 'key'
    net = meta['leader_net']
    assert net['rx'] > 100 and net['keys'] >= 1 and net['peer'].startswith('127.0.0.1:')
    clutch = rec['clutch'].astype(bool)
    assert clutch.any() and np.abs(rec['human_c']).max() > 0.01          # 원격 mock 리더 움직임이 공유 제어 보정이 됨
    assert any('준비됨' in n for n in snd.new_notes)                     # 실행기 콘솔 글이 노트북 창에도
    assert not isinstance(sys.stdout, TeeStdout)                         # 끝나면 콘솔을 되돌림
