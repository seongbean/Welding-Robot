# 리더 암 → Isaac Sim opti3 (ROS 없이)

리더 암(SO-102)으로 Isaac Sim 안의 opti3 토치를 움직여 보는 구성. 프로세스 두 개가 localhost UDP로 연결된다.

```
[leader_to_sim.py]  리더 서보 → 리더 FK → 클러치·상대 매핑 → opti3 IK ──관절 목표(9870)──▶ [isaac_opti3_receiver.py]
   (conda 환경)                                                        ◀──실측 관절(9871)──   (Isaac Sim 파이썬)
```

계산은 ROS 노드와 같은 코드·config(`weld_teleop/config/*.yaml`)를 쓴다. 추종 오차·입력 끊김 시 명령 정지도 같다.

## 1. 환경 준비 (한 번만)

pinocchio는 pip용 Windows 패키지(`pin`)가 없어서 conda-forge로 설치한다.

1. [Miniforge](https://github.com/conda-forge/miniforge) 설치
2. Miniforge Prompt에서:
   ```bat
   conda create -n weld -c conda-forge python=3.12 pinocchio numpy pyyaml
   conda activate weld
   pip install feetech-servo-sdk
   ```

Isaac Sim 쪽은 Isaac Sim에 들어 있는 파이썬을 쓰므로 설치할 것이 없다.

## 2. 실행

터미널 1: Isaac Sim (경로는 설치 위치에 맞게)
```bat
C:\isaacsim\python.bat C:\workspace\Welding-Robot\sim_bridge\isaac_opti3_receiver.py   # 장면 기본값 assets\isaac\opti3_welding_scene\posco_torch.usd
```
장면이 열리면 opti3가 시작 자세(토치가 로봇 앞에서 아래를 향함, `--initial-q`로 변경 가능)로 선다.

터미널 2: 리더 (`conda activate weld` 후, 저장소 루트에서)
```bat
python sim_bridge\leader_to_sim.py --mock --follower-urdf C:\workspace\indy-ros2-jazzy\indy_description\urdf_files\opti3.urdf
```
먼저 `--mock`(사인파 입력)으로 연결을 확인한 뒤, `--mock` 대신 `--port COM3`로 실제 리더를 쓴다.

## 3. 조작

- **Enter** = 클러치 ON/OFF (시작은 OFF). ON 순간의 리더·opti3 자세를 기준으로 리더의 상대 이동만 따라간다.
  OFF 상태에서 리더를 편한 자세로 옮긴 뒤 다시 ON 하면 튀지 않는다.
- **범위 밖**: 리더가 opti3 도달 범위 밖(또는 특이점 쪽)으로 가면 토치는 갈 수 있는 경계까지만 가서 멈추고
  상태가 `out_of_reach`가 된다. 리더를 안쪽으로 되돌리면 클러치를 다시 누르지 않아도 그 자리에서 바로 따라간다.
  (범위 밖에서 움직인 만큼은 버려지므로 리더와 토치의 상대 위치가 그만큼 바뀐다)
- **목표 마커**: Isaac Sim에 리더가 가리키는 토치 팁 목표 포즈가 축 마커로 보인다(x 빨강, y 초록, z 파랑 = 토치 방향,
  노란 공 = 팁). 마커와 토치 팁이 같이 움직이면 매핑이 맞는 것이다. 끄려면 receiver에 `--no-marker`.
- 상태 줄: `ok` 정상, `out_of_reach`(위 설명), `clutch_off`, `waiting`(Isaac Sim 실측 대기),
  `joint_state_timeout`(Isaac Sim 끊김), `tracking_error`(명령과 실측 차이가 큼 → 재동기화),
  `out_of_limits`(실측 관절이 URDF 리밋 밖), `leader_lost`(리더 읽기 실패)
- 그리퍼 %는 표시만 한다(용도 미정).

## 4. 모재 오차 시나리오와 규칙 전문가

`--scenario`로 모재 오차 시나리오를 주면 receiver가 모재(바닥 판·웹 판·가접)를 만들고, 리더 대신 `expert_to_sim.py`가 실제 이음매를 따라 토치를 움직이며 정답을 기록한다. 실행 순서와 기록 형식은 [sim_errors/README.md](../sim_errors/README.md).

학습용 묶음은 receiver를 `--scenario` 없이(대량이면 `--headless --lockstep`) 한 번 띄워 두고 `run_batch.py`로 연달아 만든다. 시나리오 교체와 로봇 바로 놓기는 패킷으로 한다. receiver 관절 게인 기본값은 검증한 `kp 1e5 / kd 2e3`이다. 이전 값이 필요하면 `--kp 1e4 --kd 1e3`.

**렌더 depth 기록:** receiver에 `--depth-out <폴더>`(또는 `--exp <ID>` → `outputs/experiments/<ID>/depth/`)를 주면 손목·고정 depth
카메라(`assets/isaac/opti3_welding_scene/depth_cameras.usda`, 세션 층에 얹음)로 렌더 depth를 기록한다(`depth_capture.py`).
손목 카메라는 용접 중 `--depth-period`(기본 0.5초)마다, 고정 카메라는 에피소드마다 한 번(로봇을 숨기고) 찍는다. 찍는 스텝에서만
렌더하므로 `--headless --lockstep`과 같이 쓸 수 있고, 보내는 쪽(`run_batch.py`, `expert_to_sim.py`, `policy_to_sim.py`)은 그대로다.
depth를 찍는 동안 목표 마커와 이음매 선(빨강·파랑)은 계속 숨긴다(찍을 때만 숨기면 동기 캡처 영상에 남았음).
찍기는 렌더가 끝날 때까지 기다린다(`rep.orchestrator.step(wait_for_render=True)`, 물리 진행 없음). depth를 기록할 때는
DLSS(시간 누적 업스케일)와 비동기 렌더를 끄고 띄운다: 기본값에서는 손목 영상이 기록 관절각보다 0~15 물리 스텝 늦은 자세를 보였다
(20261204-depth-section). 예전 방식으로 돌리려면 `--depth-render-defaults`. 비교는 [sim_errors/README.md](../sim_errors/README.md) "렌더 depth 단면 비교".
`--exp`/`--depth-out`이면 기본 장면에 카메라 층이 붙어 Stage 창에서 카메라가 보인다(그래서 `--usd`는 주지 않아도 된다). 카메라만 보려면 Isaac에서 `posco_torch_depth.usda`를 File > Open.

## 5. 학습 모델로 몰기 (Isaac 모델 실행기)

`policy_to_sim.py`는 규칙 전문가 대신 학습한 경로 오차 보정 모델(`learning.train_bc`의 `policy.pt`, 또는 규칙 기준선 `rule`)이 매 주기
토치 목표를 내서 opti3를 몬다. `expert_to_sim.run_episode`를 그대로 쓰고 목표를 내는 부분만 `learning/policy_driver.py`로 바꿔서,
모재 자동 배치·이음매 역기구학 도달 확인·시작 자세 바로 놓기·lockstep·기록은 `run_batch.py`와 같다. 모델 관측의 토치 자세는 Isaac 실측이다.

```bat
set K=outputs\experiments\20261123-kin-4fam
python sim_bridge\policy_to_sim.py --policy %K%\runs\mlp_all\policy.pt --scenarios %K%\episodes ^
    --kin-eval %K%\runs\mlp_all\eval.json --exp 20261125-isaac-policy --follower-urdf C:\...\opti3.urdf
```

- 모델은 CUDA가 보이면 GPU에서 돈다(`--policy-device`, 기본 auto, 시작할 때 `모델 장치:` 줄로 알림). `shared_to_sim.py`도 같고,
  잔차는 `--residual-device`(기본 auto).
- 시나리오는 `*.json` 또는 에피소드 `*.npz` 폴더에서 `--split`(기본 test)만 쓴다. 운동학 실험의 에피소드 폴더를 주면 운동학 평가와 같은 시험 시나리오다.
  `--only`, `--per-family N`, `--limit N`으로 줄인다. 화면 확인은 receiver를 `--headless` 없이 띄우고 `--only pipe_clean --limit 1`처럼.
- 출력은 `<실험>/runs/<모델 이름>/isaac/`: 에피소드 `.npz`(모델 보정 `policy_c`, 행동 `policy_action`, 관절 실측 포함), receiver가 읽는 시나리오 사본
  `scenarios/`, 요약 `eval_isaac.json`. 도달 실패로 시작 못 한 시나리오는 `skipped.json`에 남고 다음 실행에서 건너뛴다.
- 오차는 **측정**(실측 토치 정기구학 − 실제 이음매, 좌우는 명령한 위빙을 뺌)과 **명령**(모델 보정 − 실제 이음매, 운동학 평가와 같은 정의)
  두 가지다. `--kin-eval`을 주면 같은 에피소드의 운동학 오차를 옆에 놓는다. 추종 95%(실측 팁과 목표 거리)와 뒤짐(이음매 방향으로
  실측이 명령보다 늦은 평균)도 낸다. `--report-only`는 Isaac 없이 저장된 에피소드로 요약만 다시 낸다.
- 완벽 추종(실측 = 목표)이면 명령 오차가 운동학 닫힌 루프(`learning.evaluate`)와 똑같이 나온다 (`learning/test/test_policy_driver.py`).
- 위빙 모드는 실측이 위빙을 조금 늦게 따라가 측정 좌우 오차에 위빙 주파수 흔들림이 남는다. 위빙 한 주기 평균한 **위빙 중심 좌우**도 낸다.
- **추정 경로를 이음매 경로 모듈에서:** `--seam-path capture`면 에피소드마다 receiver 고정 카메라 렌더 캡처 → ICP로 추정 경로를 계산한다
  (receiver를 `--exp`로 띄워 고정 카메라를 켬). `synth`·`synth-clean`은 합성 캡처. 기본은 시나리오의 ICP 잔차 그대로.
  `shared_to_sim.py`, `expert_to_sim.py --full-cycle`도 같은 옵션. 자세한 것은 [seam_path/README.md](../seam_path/README.md) "모델 실행기에 연결".

**팔·토치–모재 간격 점검** (`clearance_check.py`): Isaac 장면의 모재는 표시 전용이라 충돌이 없다. 저장된 에피소드(`run_batch.py`,
`policy_to_sim.py`)의 관절 실측으로 토치·팔 표면 점에서 모재 판까지 최소 거리를 재고, 음수(뚫음)를 알려 준다.
팔·토치 모양은 장면의 표시 메시(`geometry/opti3_scene_points.npz`, `tools/extract_scene_points.py`로 `posco_torch.usd`에서 뽑음)이고,
장면의 링크·tcp·토치 팁 좌표계는 `opti3.urdf`와 같다(관절 0에서 확인). 모재는 명목 단면이고 변형(mm 단위)은 넣지 않는다.

```bat
python sim_bridge\clearance_check.py outputs\experiments\20261125-isaac-policy\runs\mlp_all\isaac --follower-urdf C:\...\opti3.urdf
```

## 6. 공유 제어: 경로 오차 보정 모델 + 리더 보정, 개입 기록

`shared_to_sim.py`는 모델 실행기와 같은 시나리오·배치·lockstep 위에서, 고정한 경로 오차 보정 모델(base-v1, [docs/policies.md](../docs/policies.md))이
용접하는 동안 SO-102 리더로 보정을 더하고 개입 에피소드를 기록한다. 규칙은 `learning/shared_control.py`.
로봇 보정 = 경로 오차 보정 모델 + 잔차 모델(아직 없음, 0) + 공유 제어 보정이고, 경로 오차 보정 모델은 개입 데이터로 다시 학습하지 않는다.

```bat
:: 터미널 1 (화면을 보며 조작하므로 --headless 없이)
C:\isaacsim\python.bat sim_bridge\isaac_opti3_receiver.py --lockstep
:: 터미널 2
set K=outputs\experiments\20261123-kin-4fam
python sim_bridge\shared_to_sim.py --policy %K%\runs\mlp_all\policy.pt --base-tag base-v1 ^
    --scenarios %K%\episodes --per-family 1 --port COM3 --exp 20261201-shared ^
    --follower-urdf C:\workspace\indy-ros2-jazzy\indy_description\urdf_files\opti3.urdf
```

- 조작 (터미널 2에 포커스): 로봇이 시작 자세에 놓이면 **s = 시작 트리거**, n = 건너뜀. 용접 중 **리더 그리퍼를 쥐고 있는 동안 클러치 ON**
  (`--clutch key`면 c로 켜고 끔, `--mock`은 항상 key), **r = 오프셋 초기화**(사람 오프셋만 1초 램프, 잔차는 그대로), **o = 잔차 끄기/켜기**(`--residual`일 때, 다시 누를 때까지),
  q = 멈춤(대기 중이면 종료). 예전처럼 초기화 뒤 잔차도 끄려면 `--residual-off 3`.
- 매핑: 클러치를 잡은 순간 대비 리더 끝 변화를 리더 베이스 축 그대로 이음매 좌표로 읽는다 (x 진행 = 버림, y 좌우, z 높이,
  x·y축 회전 = 작업각·진행각). 위치 0.1배, 회전 0.25배, 한도 ±5 mm, ±10°. 리더를 놓는 방향이 다르면 `--leader-to-seam-rpy`.
  `--gain 1,1,0,0`처럼 축별 권한을 끌 수 있다.
- 놓으면 그때 보정이 유지 오프셋으로 남는다. 리더 읽기가 끊겨도 유지하고, 다시 읽히면 그 자세에서 기준을 잡는다.
- 출력 `<실험>/runs/base-v1/shared/<시나리오>__<시각>.npz` (멈추거나 못 끝내면 `.failed.npz`). 경로 오차 보정 모델 `base_c`, 잔차 `residual_c`,
  공유 제어 보정 `human_c`(유지 오프셋 포함, 잔차 정답 = `residual_c + human_c`), 합계 `policy_c`, 클러치·초기화 표시, 10 Hz 모델 관측 `obs`와 meta의 모델 경로·sha256·
  고정 이름·공유 제어 보정 설정. 끝나면 `eval_isaac.json`(모델 실행기와 같은 오차, 명령 = 합계)과 `interventions.json`(클러치 횟수·시간, 초기화, 공유 제어 보정 크기).
- 리더 없이 확인: `--port COM3` 대신 `--mock` (사인파 리더, c로 클러치).
- 리더를 노트북에 꽂기: `--port COM3` 대신 `--leader-udp 0.0.0.0:9880`, 노트북에서 `python sim_bridge\leader_remote.py --port COM5 --to <데스크탑 IP>:9880`.
  키도 노트북 창에서 누르고, 실행기 콘솔 글이 노트북 창에 같이 나온다. Isaac 화면은 수신기 `--livestream`(WebRTC) 또는 원격 데스크탑으로 본다.
  준비·방화벽·끊김 규칙은 [docs/remote-leader.md](../docs/remote-leader.md).
- 사람 없이 묶음: `--operator standard`(가상 작업자, `learning/virtual_operator.py`) 또는 `--operator none`(개입 없음, 경로 오차 보정 모델 + 잔차만).
  리더·시작 키 없이 바로 시작하고 끝난 시나리오는 건너뛰므로 멈추면 같은 명령으로 이어진다 (`--overwrite`). 출력 `<실험>/runs/<--run>/shared_<성격>/`.
  작업자 난수는 `learning.shared_kinematic`과 같은 규칙이라 같은 시나리오의 운동학 실행과 비교된다. `--cam-bias 0,0.5,1,0`(손목 카메라 고정 치우침,
  리더 세션에도 씀), `--pick 4`(시편군마다 강도 비율대로 4개)와 같이 써서 Isaac 잔차 폐루프를 본다 ([최종 검증](../docs/final-validation.md) 5단계).
- 최종 검증 보고서: `python sim_bridge\final_report.py --exp <실험>` (렌더 센서 최종 묶음 합격 기준 + 잔차 채택 판단, Isaac 없이 기록만 읽음).

## 7. 전체 사이클: 용접 단계 전이 모듈 (--full-cycle)

`expert_to_sim.py`와 `shared_to_sim.py`에 `--full-cycle`을 주면 로봇이 홈 자세에서 출발해 접근 → 시작 구간 스캔 → 점화 → 용접 → 크레이터 →
후퇴 → 홈으로 한 사이클을 돈다. 단계와 전이 조건, 기록 필드, 고장 주입(`--inject`)은 [weld_cycle/README.md](../weld_cycle/README.md).
`expert_to_sim`은 트리거를 자동으로 누르고 일시정지 뒤 `--resume-after`초에 재개한다. `shared_to_sim`은 s = 시작·재개, q = 작업 중지(아크 끄고 일시정지,
일시정지에서 한 번 더 = 후퇴), x = 비상정지이고, 클러치와 r은 용접 중 그대로다. 옵션을 주지 않으면 예전과 똑같이 용접 구간만 돈다.
홈 ↔ 대기 위치는 관절 공간 이동(역기구학 없이 관절 목표, 기록 `status` = joint)이고 대기 위치부터 모재 쪽은 직선이다.

Isaac 없이 opti3 관절 수준으로 사이클 경로를 먼저 점검할 수 있다 (같은 배치·역기구학·60 Hz 관절 제한, 관절 추종은 완벽하다고 봄):

```bat
python sim_bridge\cycle_reach.py outputs\experiments\<실험>\batch --follower-urdf <opti3.urdf> --jobs 4 [--weld rule] [--ptp-off]
```

시나리오마다 결과, 단계별 역기구학 실패·근사 수, 최대 추종 오차, 관절 리밋 여유, 끝 자세와 홈의 차이, 쓴 대기 높이를 `cycle_reach.json`에 쓴다
(`--exp`면 `<실험>/reach/`). `--ptp-off`는 홈에서 직선 접근(예전 동작, 비교용).

**통합 실행:** `shared_to_sim.py --full-cycle`에 잔차(`--residual`), 렌더 손목 센서(`--sensor render`, receiver `--wrist-live`),
고정 카메라 경로(`--seam-path capture`)를 같이 줄 수 있다 (가짜 receiver 시험 `sim_bridge/test/test_integrated_link.py`).
`--operator`(가상 작업자, `none`이면 개입 없음)를 같이 주면 시작 트리거가 자동이고 일시정지 뒤 `--resume-after`초(기본 1)에 자동 재개해
여러 에피소드를 사람 없이 돈다 (가상 작업자는 용접 단계에서만 개입, 키보드는 읽지 않음, 출력 `shared_cycle_<성격>`). 작업자 시험은 `--port COM3`(또는 `--mock`)으로 s를 눌러 시작한다.
렌더 센서는 `--depth-period`마다 장이 오므로, 용접 단계 전이 모듈의 단면 분실(`seam_lost_s`)은 이음매 안을 본 새 장이 들어온 주기로만 판정한다
(장 사이 주기는 직전 판정 유지, 기록 `section_valid`도 같음). 새 장이 `section_stale_s`(0.3 s) 동안 없으면 단면 없음으로 친다.

## 8. 기록 재생: 경로와 보정 출력을 3D로 보기 (replay_in_isaac.py)

에피소드 기록(.npz)을 Isaac 화면에서 다시 튼다. 실행기·receiver는 필요 없고 Isaac 파이썬으로 바로 실행한다.

```bat
C:\isaacsim\python.bat sim_bridge\replay_in_isaac.py outputs\experiments\<실험>\runs\<모델>\shared_none [--only butt] [--gain 5] [--speed 2] [--tack-shape ellipsoid]
```

- 기록의 시나리오(Isaac 배치, 실제로 쓴 추정 경로)로 모재를 놓고, 관절 실측(`q_meas`)으로 로봇을 움직이며 선을 그린다.
  빨강 = 실제 이음매, 파랑 = 추정 경로, 초록 = 경로 오차 보정 모델 출력, 주황 = + 잔차 모델 출력, 자홍 = 최종
  (공유 제어 보정까지 더하고 한도를 적용한 합계), 흰색 = 실측 토치(위빙·토치 높이 뺌). 지금 위치에는 파랑 → 초록 → 주황 → 자홍을
  잇는 굵은 짧은 선(보정 벡터)이 있다.
- 오차·보정이 0.1~5 mm라 `--gain`(기본 5)배로 추정 경로 기준 좌우·높이 차이를 키워 그린다 (모재·로봇은 실제 크기).
  이음매는 판이 만나는 곳이라 키운 선이 판 안쪽으로 가면 묻힌다. 그래서 모든 선(추정 경로 포함)을 이음매 높이 방향(필릿: 두 판의
  이등분, 맞대기·파이프: 위)으로 같이 `--lift` 띄운다. 기본 auto = 선이 판 밖에 오고 가접 위로 지나가는 최소값 (기록마다 콘솔에
  찍음, 배율 5에서 15 mm 안팎). 선끼리의 상대 위치는 그대로이고 띄운 만큼 토치 팁보다 위에 보인다. `--lift 0`은 이음매 위치 그대로,
  `--plates hide`는 모재를 숨긴다. 선 굵기 `--width`(기본 0.6 mm).
- 값 패널 창 "Replay corrections"과 콘솔에 지금 행의 축별 값 [mm, mm, deg, deg]: 정답, 경로 오차 보정 모델, 잔차 모델, 공유 제어,
  잔차+공유(한도 후), 최종. 패널 글은 Kit 기본 글꼴에 한글이 없어 영어다.
- 기록 전체를 재생한다. 전체 사이클 기록(`--full-cycle`)이면 홈 → 진입 → 아크 켜기 → 용접 → 크레이터 → 후퇴 → 대기가 다 나오고,
  패널 둘째 줄과 콘솔에 단계·세부 단계(home, above, scan, descend, lift, park)·아크 명령, 단계가 바뀔 때마다 콘솔 한 줄(전이 사건
  trigger, at_start, arc_detected, seam_end, arc_off, at_park 등)이 남는다. 회색 선 = 토치 팁 실측 이동 경로 (실제 크기, 띄우지 않음).
  용접 밖 단계에서는 보정 값과 보정 벡터를 비운다. `--weld-only`면 용접 행만.
- Isaac 창의 Pause로 재생을 멈춘다. 기록 사이 `--hold`초(기본 3), 마지막 장면은 창을 닫을 때까지 둔다 (`--loop`, `--exit-at-end`).
- 리더 암 없이 경로 오차 보정 모델 + 잔차 모델만으로 기록을 만들려면 `shared_to_sim.py --operator none --residual <residual.pt>
  --cam-bias 0,0.5,1,0` (공유 제어 칸은 기록에 남고 0). 잔차 모델은 손목 카메라 보정 오차를 고치도록 학습해서 `--cam-bias`를 같이 준다.
- 선 계산은 `sim_bridge/replay_paths.py` (numpy, 시험 `sim_bridge/test/test_replay_paths.py`). 재생은 depth 카메라를 쓰지 않으므로
  선이 센서에 찍히는 문제가 없다. 실행 중 receiver 화면의 빨강·파랑 선은 depth 카메라를 켜면(`--exp`/`--depth-out`) 실행 내내 숨겨진다.

## 확인 안 된 것

- `opti3.urdf` 경로: indy-ros2-jazzy 안의 실제 위치로 바꿔 쓴다(xacro만 있으면 알려 줄 것).
- Isaac Sim 장면의 관절 영점·방향이 `opti3.urdf`와 같은지. 다르면 토치가 리더와 다른 방향으로 움직인다.
- 위치 스케일·베이스 방향은 `mapping.yaml`(`position_scale`, `leader_to_follower_rpy`)에서 조정.
