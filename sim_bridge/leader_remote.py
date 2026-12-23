#!/usr/bin/env python3
"""리더 암을 다른 PC(노트북)에 꽂고 네트워크로 공유 제어에 쓰기: 노트북 송신기 + 데스크탑 수신 드라이버.

  [노트북]  SO-102 ─USB→ leader_remote.py ──UDP(관절·그리퍼·키, 100 Hz)──▶ [데스크탑] shared_to_sim.py --leader-udp
                                          ◀──────── 응답(0.25 s마다) ────────   (정기구학·모델·잔차·Isaac은 모두 데스크탑)

노트북 (저장소를 받아 두고, Python + numpy + pyyaml + feetech-servo-sdk만 있으면 됨. pinocchio·torch·GPU 필요 없음):
  python sim_bridge\\leader_remote.py --port COM5 --to 192.168.0.10:9880
  리더 없이 연결만 확인: --port 대신 --mock
데스크탑: shared_to_sim.py에 --port COM3 대신 --leader-udp 0.0.0.0:9880 (사용법은 docs/remote-leader.md)

- 노트북은 보정(offsets·signs, weld_teleop/config/leader_so101_7axis.yaml)을 적용한 관절각 [rad]과 그리퍼 값(0 닫힘~1 열림)을
  보낸다. 정기구학은 데스크탑이 한다 (공유 제어 계산은 리더를 직접 꽂았을 때와 같음).
- 키: 이 창에 포커스를 두고 누른 키(s 시작, r 초기화, q 멈춤, c 클러치, o 잔차, n 건너뜀, x 비상정지)를 데스크탑 실행기에
  그대로 넣는다. UDP는 잃을 수 있어 키 하나를 KEY_REPEAT_S초 동안 모든 패킷에 다시 싣고, 받는 쪽이 번호로 한 번만 넣는다.
  데스크탑 콘솔 키도 그대로 된다. 종료는 Ctrl+C.
- 화면: 데스크탑 실행기 콘솔에 나오는 글(준비됨·결과 줄과 상태 줄)을 응답에 실어 이 창에도 보여 준다. Isaac 화면은
  --livestream(WebRTC) 또는 원격 데스크탑으로 본다 (docs/remote-leader.md).
- 끊김: 데스크탑은 받은 시각으로 판단한다 (두 PC 시계를 맞출 필요 없음). STALE_S초 넘게 새 패킷이 없으면 리더 값이 없는
  것으로 보고, 실행기는 리더를 직접 꽂았을 때처럼 클러치를 놓은 것으로 본다 (보정 유지, 사람 입력만 멈춤).
- 패킷은 암호화·인증이 없다. 같은 집·사무실 네트워크나 VPN(Tailscale 등) 안에서만 쓴다. 공유기 포트를 열지 않는다.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import socket
import sys
import threading
import time
import unicodedata
from collections import deque

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PKG = os.path.join(REPO, 'weld_teleop')
for p in (REPO, PKG):
    if p not in sys.path:
        sys.path.insert(0, p)

PROTO = 1
DEFAULT_PORT = 9880
STALE_S = 0.15          # 수신 드라이버: 마지막 패킷이 이보다 오래되면 read()가 실패 (Leader 스레드 0.2 s와 합쳐 최대 0.35 s)
KEY_REPEAT_S = 0.5      # 송신기: 키 하나를 이 시간 동안 패킷마다 다시 싣는다
ACK_PERIOD_S = 0.25     # 수신 드라이버: 송신기에 응답하는 주기
LOST_PRINT_S = 1.0      # 수신 드라이버: 이만큼 끊기면 끊김을 알린다
NOTES_KEEP = 8          # 응답에 다시 싣는 최근 콘솔 줄 수
TEXT_MAX = 200          # 응답에 싣는 한 줄 최대 글자 수
KEYS = 'scrqonx'        # 넘기는 키 (그 밖의 글자는 버림)


def addr(s: str, default_host: str = '0.0.0.0') -> tuple[str, int]:
    """'host:port', ':port', 'port' → (host, port)."""
    s = s.strip()
    if ':' not in s:
        return default_host, int(s)
    host, port = s.rsplit(':', 1)
    return (host or default_host), int(port)


# ---------------------------------------------------------------- 패킷

def encode(sid: str, seq: int, q, aux, keys: list[tuple[int, str]], err: str | None = None) -> bytes:
    msg = {'v': PROTO, 'sid': sid, 'seq': int(seq), 't': time.monotonic(),
           'q': None if q is None else [round(float(x), 6) for x in q],
           'aux': None if aux is None else round(float(aux), 4), 'keys': [[int(i), c] for i, c in keys]}
    if err:
        msg['err'] = err[:120]
    return json.dumps(msg, separators=(',', ':')).encode('utf-8')


def decode(data: bytes) -> dict | None:
    try:
        msg = json.loads(data.decode('utf-8'))
    except (UnicodeDecodeError, ValueError):
        return None
    if not isinstance(msg, dict) or msg.get('v') != PROTO or not isinstance(msg.get('seq'), int):
        return None
    return msg


class KeyLog:
    """송신기 쪽: 누른 키에 번호를 붙여 KEY_REPEAT_S초 동안 패킷에 다시 싣는다."""

    def __init__(self, repeat_s: float = KEY_REPEAT_S):
        self.repeat_s = repeat_s
        self.lock = threading.Lock()
        self.events: deque[tuple[int, str, float]] = deque()
        self.next_id = 0

    def push(self, ch: str) -> bool:
        ch = ch.lower()
        if len(ch) != 1 or ch not in KEYS:
            return False
        with self.lock:
            self.events.append((self.next_id, ch, time.monotonic()))
            self.next_id += 1
        return True

    def recent(self) -> list[tuple[int, str]]:
        now = time.monotonic()
        with self.lock:
            while self.events and now - self.events[0][2] > self.repeat_s:
                self.events.popleft()
            return [(i, c) for i, c, _ in self.events]


# ---------------------------------------------------------------- 데스크탑: 수신 드라이버

class NetDriver:
    """weld_teleop LeaderDriver와 같은 모양: read() → (관절 rad[n], 그리퍼 0~1 | None). 노트북 송신기에서 받는다.

    받은 키는 keys(push(ch)가 있는 객체, shared_to_sim.Keys)에 넣는다. keys를 붙이기 전에 온 키는 모아 두었다가 넣는다.
    """

    def __init__(self, bind: str, n_joints: int, stale: float = STALE_S, log=print):
        self.n, self.stale, self.log = n_joints, stale, log
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(addr(bind))
        self.sock.settimeout(0.05)
        self.bound = self.sock.getsockname()
        self.lock = threading.Lock()
        self._keys = None
        self._key_buf: list[str] = []
        self.q, self.aux, self.t_rx = None, None, -1e9
        self.sid, self.seq, self.key_id, self.peer = None, -1, -1, None
        self.connected = False
        self._t_ack = 0.0
        self.status = ''
        self.notes: deque[tuple[int, str]] = deque(maxlen=NOTES_KEEP)
        self._note_id = 0
        self._reset_stats()
        self.total = {'rx': 0, 'lost': 0, 'old': 0, 'bad': 0, 'read_err': 0, 'keys': 0, 'reconnect': 0}
        self.stop = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    # -- 키
    @property
    def keys(self):
        return self._keys

    @keys.setter
    def keys(self, k) -> None:
        with self.lock:
            self._keys = k
            buf, self._key_buf = self._key_buf, []
        for ch in buf:
            k.push(ch)

    def _push_key(self, ch: str) -> None:
        with self.lock:
            k = self._keys
            if k is None:
                self._key_buf.append(ch)
                return
        k.push(ch)

    # -- 콘솔 글을 송신기에 (TeeStdout이 부름)
    def post_status(self, text: str) -> None:
        with self.lock:
            self.status = text.strip()[:TEXT_MAX]

    def post_note(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        with self.lock:
            self.notes.append((self._note_id, text[:TEXT_MAX]))
            self._note_id += 1

    # -- 통계
    def _reset_stats(self) -> None:
        self.st = {'rx': 0, 'lost': 0, 'old': 0, 'bad': 0, 'read_err': 0, 'keys': 0, 'reconnect': 0,
                   'gap_max_s': 0.0, 'gaps': []}

    def take_stats(self) -> dict:
        """지난 take_stats 뒤 통계 (받은 수, 잃은 수, 늦게 온 수, 최대·p99 도착 간격, 서보 읽기 실패, 키 수) 뒤 0으로."""
        with self.lock:
            st = self.st
            self._reset_stats()
        gaps = np.asarray(st.pop('gaps'), dtype=float)
        st['gap_p99_ms'] = round(float(np.percentile(gaps, 99)) * 1e3, 1) if len(gaps) else None
        st['gap_max_ms'] = round(st.pop('gap_max_s') * 1e3, 1)
        n = st['rx'] + st['lost']
        st['loss'] = round(st['lost'] / n, 4) if n else None
        st['peer'] = f'{self.peer[0]}:{self.peer[1]}' if self.peer else None
        return st

    # -- 수신
    def _run(self) -> None:
        while not self.stop:
            try:
                data, peer = self.sock.recvfrom(65536)
            except socket.timeout:
                self._check_lost()
                continue
            except OSError:
                if self.stop:
                    return
                time.sleep(0.01)          # Windows: 상대가 닫혀 ICMP를 받으면 recvfrom이 한 번 실패한다
                continue
            self._on_packet(decode(data), peer)
            self._check_lost()

    def _on_packet(self, msg: dict | None, peer) -> None:
        now = time.monotonic()
        if msg is None:
            with self.lock:
                self.st['bad'] += 1
                self.total['bad'] += 1
            return
        keys_new: list[str] = []
        with self.lock:
            new_session = msg.get('sid') != self.sid
            if new_session:
                if self.sid is not None:
                    self.st['reconnect'] += 1
                    self.total['reconnect'] += 1
                # 새 송신기(또는 다시 켠 송신기): 이 패킷에 이미 실린 키는 넣지 않는다 (이전 실행의 키가 다시 들어가지 않게)
                self.sid, self.seq = msg.get('sid'), msg['seq'] - 1
                ids = [k[0] for k in msg.get('keys') or [] if isinstance(k, list) and len(k) == 2]
                self.key_id = max(ids) if ids else -1
            if msg['seq'] <= self.seq:
                self.st['old'] += 1
                self.total['old'] += 1
                return
            lost = msg['seq'] - self.seq - 1
            if self.connected and self.t_rx > 0:
                gap = now - self.t_rx
                self.st['gaps'].append(gap)
                self.st['gap_max_s'] = max(self.st['gap_max_s'], gap)
            self.st['lost'] += lost
            self.total['lost'] += lost
            self.seq, self.peer = msg['seq'], peer
            self.st['rx'] += 1
            self.total['rx'] += 1
            for k in msg.get('keys') or []:
                if isinstance(k, list) and len(k) == 2 and isinstance(k[0], int) and k[0] > self.key_id:
                    self.key_id = k[0]
                    if isinstance(k[1], str) and len(k[1]) == 1 and k[1] in KEYS:
                        keys_new.append(k[1])
            self.st['keys'] += len(keys_new)
            self.total['keys'] += len(keys_new)
            q = msg.get('q')
            ok = (isinstance(q, list) and len(q) == self.n
                  and all(isinstance(x, (int, float)) and math.isfinite(x) for x in q))
            if ok:
                aux = msg.get('aux')
                self.q = np.asarray(q, dtype=float)
                self.aux = float(np.clip(aux, 0.0, 1.0)) if isinstance(aux, (int, float)) and math.isfinite(aux) else None
                self.t_rx = now
            else:
                self.st['read_err'] += 1
                self.total['read_err'] += 1
            first = not self.connected
            self.connected = True
            ack = now - self._t_ack >= ACK_PERIOD_S
            if ack:
                self._t_ack = now
                reply = self._reply_locked(msg['seq'], ok)
        if first:
            self.log(f'\n  [원격 리더] 연결됨: {peer[0]}:{peer[1]}' + ('' if ok else f' (서보 읽기 실패: {msg.get("err")})'))
        for ch in keys_new:
            self._push_key(ch)
        if ack:
            try:
                self.sock.sendto(json.dumps(reply, ensure_ascii=False, separators=(',', ':')).encode('utf-8'), peer)
            except OSError:
                pass

    def _reply_locked(self, seq: int, ok: bool, bye: bool = False) -> dict:
        r = {'v': PROTO, 'ack': seq, 'ok': ok, 'status': self.status, 'notes': [[i, t] for i, t in self.notes]}
        if bye:
            r['bye'] = True
        return r

    def _check_lost(self) -> None:
        with self.lock:
            lost = self.connected and time.monotonic() - self.t_rx > LOST_PRINT_S
            if lost:
                self.connected = False
        if lost:
            self.log('\n  [원격 리더] 끊김: 1초 넘게 받은 값이 없음 (클러치는 놓은 것으로 봄)')

    # -- LeaderDriver
    def read(self):
        with self.lock:
            if self.q is None or time.monotonic() - self.t_rx > self.stale:
                raise IOError('원격 리더 값 없음')
            return self.q.copy(), self.aux

    def close(self) -> None:
        """끝: 송신기에 남은 콘솔 줄과 '끝남'을 보낸다 (UDP라 세 번)."""
        self.stop = True
        self.thread.join(1.0)
        with self.lock:
            peer = self.peer
            reply = self._reply_locked(self.seq, self.q is not None, bye=True) if peer else None
        if reply is not None:
            data = json.dumps(reply, ensure_ascii=False, separators=(',', ':')).encode('utf-8')
            for _ in range(3):
                try:
                    self.sock.sendto(data, peer)
                except OSError:
                    break
                time.sleep(0.02)
        self.sock.close()


class TeeStdout:
    """실행기 콘솔 출력을 그대로 내보내면서 NetDriver에도 넘긴다: '\\r'로 다시 쓰는 줄 = 상태, 줄바꿈으로 끝난 줄 = 알림."""

    def __init__(self, stream, driver: NetDriver):
        self.stream, self.driver = stream, driver
        self.buf, self.in_status = '', False

    def write(self, s: str) -> int:
        n = self.stream.write(s)
        try:
            for ch in s:
                if ch == '\r':
                    if self.buf.strip():
                        (self.driver.post_status if self.in_status else self.driver.post_note)(self.buf)
                    self.buf, self.in_status = '', True
                elif ch == '\n':
                    if self.buf.strip():
                        (self.driver.post_status if self.in_status else self.driver.post_note)(self.buf)
                    self.buf, self.in_status = '', False
                else:
                    self.buf += ch
            if self.in_status and self.buf.strip():
                self.driver.post_status(self.buf)
        except Exception:
            pass                      # 콘솔 출력은 원격 전달 실패와 상관없이 그대로
        return n

    def flush(self) -> None:
        self.stream.flush()

    def __getattr__(self, name):
        return getattr(self.stream, name)


# ---------------------------------------------------------------- 노트북: 송신기

def load_leader_params(path: str) -> dict:
    import yaml
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)['leader_state_node']['ros__parameters']


def make_driver(args):
    from weld_teleop.leader_drivers import FeetechDriver, MockDriver
    st = load_leader_params(args.leader_config)
    aux_id = int(st['aux_servo_id'])
    if args.mock:
        return MockDriver(len(st['joint_names']), amplitude=args.mock_amp, has_aux=aux_id >= 0)
    return FeetechDriver(args.port, int(st['baudrate']), list(st['servo_ids']), list(st['offsets']),
                         list(st['signs']), aux_id=aux_id if aux_id >= 0 else None, aux_range=tuple(st['aux_range']))


def read_keys(keylog: KeyLog, stop: threading.Event) -> None:
    """키 입력 스레드. Windows는 키 하나씩(msvcrt), 다른 OS는 줄 단위(각 글자를 키로)."""
    try:
        import msvcrt
    except ImportError:
        msvcrt = None
    if msvcrt is not None:
        while not stop.is_set():
            if msvcrt.kbhit():
                keylog.push(msvcrt.getwch())
            else:
                time.sleep(0.01)
        return
    try:
        for line in sys.stdin:
            for ch in line.strip():
                keylog.push(ch)
    except (OSError, ValueError):
        pass


class Sender:
    """리더를 읽어 rate Hz로 보낸다. 데스크탑 응답을 받아 연결 상태를 알린다 (시험에서도 쓴다)."""

    def __init__(self, driver, to: tuple[str, int], rate: float = 100.0, keylog: KeyLog | None = None):
        self.driver, self.to, self.rate = driver, to, rate
        self.keylog = keylog or KeyLog()
        self.sid = f'{random.getrandbits(32):08x}'
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)
        self.seq = 0
        self.n_read_err = 0
        self.last_err = None
        self.t_ack = -1e9
        self.last = (None, None)
        self.desk_status = ''
        self.desk_ended = False         # 데스크탑 실행기가 끝났다고 알림 (다음 응답이 오면 다시 False)
        self.note_id = -1
        self.new_notes: list[str] = []

    def step(self) -> None:
        try:
            q, aux = self.driver.read()
            err = None
            self.last = (q, aux)
        except (IOError, KeyError, RuntimeError) as e:
            q, aux, err = None, None, str(e) or type(e).__name__
            self.n_read_err += 1
            self.last_err = err
        try:
            self.sock.sendto(encode(self.sid, self.seq, q, aux, self.keylog.recent(), err), self.to)
        except OSError as e:          # 네트워크가 잠깐 끊김 (Wi-Fi 등): 다음 주기에 다시
            self.last_err = f'보내기 실패: {e}'
        self.seq += 1
        self._read_acks()

    def _read_acks(self) -> None:
        while True:
            try:
                data, _ = self.sock.recvfrom(4096)
            except (BlockingIOError, InterruptedError):
                return
            except OSError:
                return                # Windows: 받는 쪽 포트가 닫혀 있으면 ICMP 때문에 실패 → 응답 없음으로 보임
            try:
                msg = json.loads(data.decode('utf-8'))
            except (UnicodeDecodeError, ValueError):
                continue
            if isinstance(msg, dict) and 'ack' in msg:
                self.desk_ended = bool(msg.get('bye'))
                self.t_ack = -1e9 if self.desk_ended else time.monotonic()
                if isinstance(msg.get('status'), str):
                    self.desk_status = msg['status']
                for n in msg.get('notes') or []:
                    if isinstance(n, list) and len(n) == 2 and isinstance(n[0], int) and n[0] > self.note_id:
                        self.new_notes.append(str(n[1]))
                        self.note_id = n[0]

    @property
    def desktop_ok(self) -> bool:
        return time.monotonic() - self.t_ack < 1.0

    def run(self, stop: threading.Event, status=None, status_period: float = 0.5) -> None:
        period = 1.0 / self.rate
        t_next = time.monotonic()
        t_status = 0.0
        while not stop.is_set():
            self.step()
            now = time.monotonic()
            if status is not None and now - t_status >= status_period:
                t_status = now
                status(self)
            t_next += period
            dt = t_next - time.monotonic()
            if dt > 0:
                time.sleep(dt)
            else:
                t_next = time.monotonic()      # 늦으면 따라잡지 않고 다시 맞춘다

    def close(self) -> None:
        self.sock.close()
        self.driver.close()


def fit(text: str, width: int) -> str:
    """화면 칸 수(한글 2칸)로 자르고 남는 칸은 공백으로 채운다 (상태 줄이 줄바꿈되지 않게)."""
    out, w = [], 0
    for ch in text:
        cw = 2 if unicodedata.east_asian_width(ch) in ('W', 'F') else 1
        if w + cw > width:
            break
        out.append(ch)
        w += cw
    return ''.join(out) + ' ' * (width - w)


def print_status(s: Sender) -> None:
    width = max(shutil.get_terminal_size((100, 20)).columns - 1, 20)
    notes, s.new_notes = s.new_notes, []
    for n in notes:                                           # 데스크탑 실행기 알림 (준비됨, 결과 등)
        print('\r' + fit('[데스크탑] ' + n, width))         # 공백으로 채워 앞 상태 줄 글자를 지운다
    q, aux = s.last
    grip = '--' if aux is None else f'{aux:4.2f}'
    keys = ''.join(c for _, c in s.keylog.recent())
    if s.desk_ended:
        head = '데스크탑 실행기 끝남 (다시 켜면 그대로 이어짐)'
    elif not s.desktop_ok:
        head = '데스크탑 응답 없음 (주소·방화벽·실행기 확인)'
    else:
        head = s.desk_status or '데스크탑 연결됨'
        i = head.find('클러치')
        if i > 0:                                             # 좁은 창에서도 클러치·공유 제어 보정이 먼저 보이게
            head = head[i:] + ' | ' + head[:i].rstrip(' |')
    err = f' | 읽기 실패 {s.n_read_err}회: {s.last_err}' if s.n_read_err else ''
    print('\r' + fit(f'그리퍼 {grip} 키 {keys or "-"} | {head}{err}', width), end='', flush=True)


def main(argv=None) -> int:
    for st in (sys.stdout, sys.stderr):
        try:
            st.reconfigure(encoding='utf-8')
        except Exception:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--to', required=True, help=f'데스크탑 IP[:포트] (예: 192.168.0.10:9880, 포트를 빼면 {DEFAULT_PORT})')
    ap.add_argument('--port', help='리더 시리얼 포트 (노트북의 COM 번호, 예: COM5)')
    ap.add_argument('--mock', action='store_true', help='리더 없이 사인파 (연결 확인용)')
    ap.add_argument('--mock-amp', type=float, default=0.05)
    ap.add_argument('--rate', type=float, default=100.0, help='보내는 횟수 [Hz]')
    ap.add_argument('--leader-config', default=os.path.join(PKG, 'config', 'leader_so101_7axis.yaml'))
    args = ap.parse_args(argv)
    if not args.mock and not args.port:
        ap.error('--port 또는 --mock 중 하나가 필요합니다')
    host, port = (args.to.rsplit(':', 1)[0], int(args.to.rsplit(':', 1)[1])) if ':' in args.to else (args.to, DEFAULT_PORT)
    if not host:
        ap.error('--to에 데스크탑 IP를 주세요 (예: 192.168.0.10:9880)')
    try:
        to = (socket.gethostbyname(host), port)
    except OSError as e:
        ap.error(f'주소를 찾지 못함: {host} ({e})')
    driver = make_driver(args)
    sender = Sender(driver, to, args.rate)
    stop = threading.Event()
    threading.Thread(target=read_keys, args=(sender.keylog, stop), daemon=True).start()
    print(f'리더 {"mock" if args.mock else args.port} → {to[0]}:{to[1]} ({args.rate:.0f} Hz). '
          f'이 창에서 키: s 시작, r 초기화, q 멈춤, c 클러치(--clutch key), o 잔차, n 건너뜀, x 비상정지. 종료 Ctrl+C')
    try:
        sender.run(stop, status=print_status)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        sender.close()
        print(f'\n끝: {sender.seq}개 보냄, 서보 읽기 실패 {sender.n_read_err}회')
    return 0


if __name__ == '__main__':
    sys.exit(main() or 0)
