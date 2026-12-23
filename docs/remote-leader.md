# 리더 암을 노트북에 꽂고 데스크탑 Isaac으로 공유 제어

SO-102 리더 암을 노트북에 꽂고, 리더 값과 키를 네트워크로 데스크탑에 보내 공유 제어(`shared_to_sim.py`)에 쓴다.
Isaac Sim, 경로 오차 보정 모델·잔차 모델, 실행기, 기록은 모두 데스크탑에서 리더를 직접 꽂았을 때와 똑같이 돈다.
Isaac 화면은 노트북에서 본다.

```
[노트북]                                             [데스크탑]
 SO-102 ─USB→ leader_remote.py ──UDP 9880──────────▶ shared_to_sim.py --leader-udp 0.0.0.0:9880
              (관절 rad·그리퍼·키, 100 Hz)              (정기구학, 공유 제어 보정, 보정 모델 + 잔차, 기록)
              ◀── 응답 0.25 s마다 (실행기 콘솔 글) ──        │ UDP 9870/9871 (그대로, 같은 PC)
 화면: Isaac Sim WebRTC Streaming Client ◀──────────── isaac_opti3_receiver.py --livestream
       또는 Moonlight(원격 데스크탑) ◀──────────────── (또는 평소대로 창을 띄우고 Sunshine)
```

## 무엇이 어디서 도나

| | 노트북 | 데스크탑 |
|---|---|---|
| 프로그램 | `sim_bridge/leader_remote.py` | Isaac 수신기, `shared_to_sim.py`, 모델 파일, 출력 |
| 필요한 것 | Python + numpy, pyyaml, feetech-servo-sdk, 이 저장소 | 지금과 같음 (conda weld, Isaac Sim 6.1) |
| 하는 일 | 서보 읽기 → 보정(offsets·signs) 적용한 관절각, 그리퍼 값, 누른 키 보내기 | 리더 정기구학부터 나머지 전부 |

노트북에는 pinocchio·torch·GPU가 필요 없다. 보정값은 노트북 저장소의 `weld_teleop/config/leader_so101_7axis.yaml`을 쓰므로
데스크탑과 같은 커밋으로 맞춰 둔다.

## 준비 (한 번만)

**노트북**
1. 저장소를 받는다: `git clone https://github.com/seongbean/Welding-Robot` (또는 데스크탑과 같은 커밋으로 `git pull`).
2. Python 3.10 이상에서 `pip install numpy pyyaml feetech-servo-sdk` (conda든 python.org 설치든 상관없음).
3. 리더를 꽂고 장치 관리자 → 포트(COM & LPT)에서 COM 번호를 확인한다. 데스크탑의 COM3과 다를 수 있다.

**데스크탑**
1. `ipconfig`로 IPv4 주소를 확인한다 (예: `192.168.0.10`). 공유기 설정에서 이 PC에 고정 IP(DHCP 예약)를 주면 매번 바뀌지 않는다.
2. 네트워크 프로필이 "개인"인지 확인한다 (설정 → 네트워크 및 인터넷 → 속성). "공용"이면 방화벽이 막는다.
3. 방화벽: `--leader-udp`로 처음 실행하면 Windows가 python 허용을 묻는다 → **개인 네트워크** 허용.
   묻지 않거나 이미 거부했다면 관리자 cmd에서:
   ```bat
   netsh advfirewall firewall add rule name="weld leader UDP 9880" dir=in action=allow protocol=UDP localport=9880 profile=private
   ```
   Isaac WebRTC 화면(아래 방법 A)도 쓰면 같이 연다:
   ```bat
   netsh advfirewall firewall add rule name="Isaac WebRTC TCP 49100" dir=in action=allow protocol=TCP localport=49100 profile=private
   netsh advfirewall firewall add rule name="Isaac WebRTC UDP 47998" dir=in action=allow protocol=UDP localport=47998 profile=private
   ```

## 화면 보기: 둘 중 하나

**방법 A: Isaac WebRTC 스트리밍 (Isaac 화면만)**
- 수신기에 `--livestream`을 붙인다. 데스크탑에는 창을 띄우지 않고 Isaac 화면(GUI 포함)을 내보내며, 매 스텝 렌더한다.
- 노트북에 **Isaac Sim WebRTC Streaming Client**를 설치한다 ([Isaac Sim 다운로드 페이지](https://docs.isaacsim.omniverse.nvidia.com/6.1.0/installation/download.html)의
  Latest Release, Windows용). 서버 칸에 데스크탑 IP만 넣고(포트를 붙이지 않음) Connect.
- 클라이언트는 한 대만 붙는다. 스트림은 암호화·인증이 없다 ([공식 문서](https://docs.isaacsim.omniverse.nvidia.com/6.1.0/installation/manual_livestream_clients.html)).
- 이 방법으로는 데스크탑 콘솔이 안 보이지만, `leader_remote.py` 창에 실행기 콘솔 글(준비됨·결과 줄, 상태 줄)이 같이 나온다.
- 데스크탑에서 명령 두 개를 켜는 일은 따로 해야 한다 (데스크탑 앞에서 `.bat`을 켜 두거나 방법 B로 잠깐 접속).

**방법 B: 원격 데스크탑 (코드 변경 없음, 화면 전체)**
- 데스크탑에 [Sunshine](https://github.com/LizardByte/Sunshine), 노트북에 [Moonlight](https://moonlight-stream.org)를 설치한다 (둘 다 무료,
  RTX 5060 Ti의 NVENC 인코더를 써서 지연이 낮다). Parsec도 된다.
- 수신기는 평소대로(창을 띄워서) 켠다. 데스크탑 콘솔과 Isaac 창이 다 보이고, 데스크탑에서 명령을 켜는 것도 노트북에서 한다.
- Windows 기본 원격 데스크톱(RDP)은 쓰지 않는다: Windows Home은 받는 쪽이 될 수 없고, RDP 세션에서는 GPU 렌더(RTX)가 제대로 돌지 않는다.

## 실행 순서

먼저 `--mock`으로 연결만 확인하고, 그다음 실제 리더로 한다.

```bat
:: 데스크탑 터미널 1: 수신기 (방법 A면 --livestream을 붙이고, 방법 B면 빼고 평소대로)
C:\isaacsim\python.bat sim_bridge\isaac_opti3_receiver.py --lockstep --livestream

:: 데스크탑 터미널 2 (conda activate weld): 지금 쓰는 명령에서 --port COM3만 --leader-udp 0.0.0.0:9880으로 바꾼다
set K=outputs\experiments\20261123-kin-4fam
python sim_bridge\shared_to_sim.py --policy %K%\runs\mlp_all\policy.pt --base-tag base-v1 ^
    --scenarios %K%\episodes --per-family 1 --leader-udp 0.0.0.0:9880 --clutch key --exp 20261221-remote ^
    --follower-urdf C:\workspace\indy-ros2-jazzy\indy_description\urdf_files\opti3.urdf

:: 노트북 (저장소 폴더): 먼저 --mock으로 연결 확인, 그다음 --port COM5처럼 노트북의 COM 번호로
python sim_bridge\leader_remote.py --mock --to 192.168.0.10:9880
python sim_bridge\leader_remote.py --port COM5 --to 192.168.0.10:9880
```

- `--residual`, `--full-cycle`, `--sensor render`, `--seam-path capture`, `--cam-bias` 등 다른 옵션은 그대로 같이 쓴다.
  통합 실행(20261220-integrated) 작업자 시험이면 `run_4_human.bat`의 `--port COM3`을 `--leader-udp 0.0.0.0:9880`으로 바꾼 명령이다.
- 연결되면 데스크탑에 `[원격 리더] 연결됨: <노트북 IP>`, 노트북 창에 `데스크탑 연결됨`이 뜬다. 노트북에 `데스크탑 응답 없음`이 계속
  뜨면 IP, 방화벽, 네트워크 프로필, 데스크탑 실행기가 켜져 있는지를 본다.
- 순서는 상관없다. 노트북 송신기를 먼저 켜도 되고, 중간에 껐다 켜도 이어진다 (키는 새로 누른 것만 들어간다).

## 조작

- **노트북의 `leader_remote.py` 창에 포커스를 두고** 키를 누른다: s 시작·재개, c 클러치(`--clutch key`), r 오프셋 초기화, q 멈춤,
  o 잔차 끄기/켜기, n 건너뜀, x 비상정지(`--full-cycle`). 뜻은 리더를 직접 꽂았을 때와 같다 (`sim_bridge/README.md` 6·7절).
- 데스크탑 콘솔 키도 그대로 된다. 방법 A의 스트리밍 창이나 Isaac 창에 누른 키는 실행기에 가지 않는다.
- 그리퍼 클러치(`--clutch grip`)도 되지만, SO-102 그리퍼가 쉴 때 ON으로 읽히는 문제는 그대로라 지금처럼 `--clutch key`를 권한다.
- 노트북 송신기 종료는 Ctrl+C.

## 끊김과 안전

- 데스크탑은 **받은 시각**으로 판단한다 (두 PC 시계를 맞출 필요 없음). 새 패킷이 0.15초 넘게 없으면 리더 값이 없는 것으로 보고,
  0.2초 뒤 실행기는 리더를 뽑았을 때처럼 **클러치를 놓은 것으로** 본다. 그때까지 넣은 보정은 유지 오프셋으로 남고, 경로 오차 보정 모델과
  잔차는 계속 용접한다. 1초 넘게 끊기면 데스크탑 콘솔(과 다시 붙으면 노트북 창)에 끊김을 알린다.
- 키는 UDP로 잃을 수 있어 0.5초 동안 패킷마다 다시 싣고 번호로 한 번만 넣는다. 0.5초 넘게 완전히 끊겼을 때 누른 키는 잃는다.
- 노트북에서 서보 읽기가 실패하면 그 패킷은 값 없이 가고, 데스크탑은 끊김과 똑같이 다룬다.
- 에피소드마다 통신 통계를 콘솔에 찍고 기록 meta `leader_net`에 남긴다: 받은 수, 잃은 수·비율, 늦게 온 수, 도착 간격 p99·최대 [ms],
  서보 읽기 실패, 키 수, 노트북 주소. 같은 공유기의 유선은 지연 1~3 ms, Wi-Fi는 5~30 ms에 가끔 튄다. 가능하면 노트북을 유선으로 꽂는다.
- 화면 지연(WebRTC·Moonlight)은 수십 ms다. 공유 제어 보정은 한도(±5 mm, ±10°)와 속도 제한(20 mm/s, 30°/s) 안에서만 들어간다.

## 다른 네트워크에서 (집 밖)

- 공유기 포트를 열지 않는다. 리더 패킷과 WebRTC 스트림 모두 암호화·인증이 없다.
- 두 PC에 [Tailscale](https://tailscale.com) 같은 VPN을 깔고, 데스크탑의 Tailscale 주소(100.x.y.z)를 `--to`와 스트리밍 클라이언트에 쓴다.
  스트리밍 클라이언트가 붙지 않으면 수신기에 `--livestream-ip 100.x.y.z`를 같이 준다. 방화벽 규칙의 `profile=private`는 Tailscale 연결에도 맞는지 확인한다.

## 확인 안 된 것

- `--livestream`은 Isaac Sim 예제(`standalone_examples/api/isaacsim.simulation_app/livestream.py`)와 같은 설정으로 만들었고 클라우드에는
  Isaac이 없어 돌려 보지 못했다. 데스크탑에서 처음 켤 때 `화면 스트리밍 켬` 줄이 나오는지, 클라이언트가 붙는지 본다. 안 되면 방법 B를 쓴다.
- 실제 Wi-Fi·유선에서의 지연과 손실은 첫 세션의 `leader_net` 기록으로 본다.
- `leader_to_sim.py`(모델 없는 단순 텔레오퍼레이션)는 아직 원격 리더를 받지 않는다. 필요하면 같은 `NetDriver`를 붙인다.
