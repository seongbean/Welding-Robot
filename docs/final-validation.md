# 최종 검증: Isaac Sim

완성한 용접 로봇의 최종 검증은 실기(아크 없는 시연, 다른 팔로워 암)가 아니라 Isaac Sim에서 합니다 (사용자 결정, 2026-12-17).
이 문서는 그 전제로 무엇을 주장할 수 있는지, 시뮬레이션만으로 검증할 때의 위험과 대응, 검증 절차와 합격 기준(제안)을 정리합니다.
결정의 대안과 이유는 [설계 결정](design-decisions.md) "최종 검증 환경"에 있습니다.

## 무엇을 검증하나

| 주장할 수 있는 것 | 주장할 수 없는 것 |
| --- | --- |
| 모재 오차가 있는 시편에서 토치가 실제 이음매를 따라가는 기하 성능 (좌우·높이·작업각·진행각), 오차 분포 안과 밖 | 비드 품질, 용융지·열에 대한 반응 (Isaac에 없음) |
| 렌더 손목 depth → 단면 측정 → 모델 → 역기구학 → 물리 추종까지 이어진 전체 루프 | 실제 카메라의 노이즈·금속 반사·측정 구멍 (가정 모델로 민감도만 봄) |
| 공유 제어·잔차 모델의 동작 (가상 작업자, Isaac 화면을 보는 실제 사람) | 현장 작업자의 습관, 실제 클러치 장치 |
| 용접 단계 전이 모듈 전체 주기 (시작 → 접근 → 점화 → 용접 → 크레이터 → 후퇴, 고장 처리) | 실제 용접기 점화·크레이터 특성 |
| 토치·팔과 모재 사이 간섭 (관통 없음) | 오차 범위가 현실을 덮는지 (실측이 없음, 아래 "오차 범위의 근거") |

결과 보고에는 "기하 추종과 보정 성능 검증"으로 범위를 적습니다.

## 시뮬레이션만으로 검증할 때의 위험과 대응

| 위험 | 대응 |
| --- | --- |
| 모델 관측이 Isaac에서도 계산 단면(`part_errors.section_fit`, 실제 모재 면에서 점을 뽑음)이라 렌더 센서를 거치지 않음 | 렌더 센서 폐루프: receiver `--wrist-live` + 실행기 `--sensor render` (아래 절차 3). 운동학 사전 점검은 `--sensor raycast` |
| 학습과 시험이 같은 오차 생성기·같은 범위에서 나옴 | 따로 뗀 최종 묶음(분포 안, `make_scenarios --holdout`, 학습 묶음과 난수 열쇠가 겹치지 않음), 범위 2배 묶음(분포 밖, `--range-scale 2`), depth 노이즈 민감도(`--render-stereo`, `--render-dropout`) |
| 정답과 채점이 같은 기하 모델 기준 | 측정 오차는 명령이 아니라 Isaac 관절 실측의 정기구학으로 잼. 모델 자체의 틀림은 시뮬레이션 안에서 드러나지 않으므로 한계로 적음 |
| 가상 작업자는 실제 오차(특권 정보)를 봄 | 잔차·공유 제어 결과에 실제 사람이 SO-102 리더로 Isaac 화면을 보고 개입한 세션을 같이 냄 (특권 없는 유일한 증거) |
| 잔차가 배울 오차를 우리가 넣었으므로, 학습과 같은 값으로 시험하면 거의 당연히 통과 | 특권 정보 없는 작업자 시험을 같이 내고, 학습에 안 쓴 치우침 묶음에서 옛 잔차의 해로움을 보고 (5단계). 재보정하면 잔차를 다시 학습하는 운영 규칙 |
| lockstep은 실행기가 답할 때까지 물리를 멈춰 추론이 느려도 드러나지 않음, 렌더와 추론이 GPU 하나를 나눠 씀 | 추론 지연을 렌더를 켠 같은 PC에서 따로 잼 (6단계) |
| 렌더와 계산 단면의 가접 모양 차이 (Isaac 기본 캡슐은 계산 모델 타원보다 가접 끝에서 0.3~0.5 mm 높음) | 최종 검증은 receiver `--tack-shape ellipsoid`(반축 길이/2·높이·높이 = 계산 모델 `tack_height`와 같은 모양, 기본은 캡슐 그대로)로 돌림. 운동학 광선 추적은 `--raycast-tack-shape ellipsoid` |
| 오차 범위에 실측 근거가 없음 | 범위를 감당한다고 약속하는 공차 사양으로 두고 항목마다 근거를 적음([공차 사양](tolerance-spec.md)), 범위 2배 묶음으로 넘쳤을 때의 성능을 같이 보고 |

렌더 센서 쪽에서 이미 맞춘 것 (운동학 광선 추적으로 확인):

- **가접 높이를 잴 범위:** 측정 위치 앞뒤 ±1 mm에서만 잽니다(`depth_section.TACK_SLICE`). 패치 전체(±5 mm)로 재면 가접 앞뒤 5 mm부터
  가접 높이가 잡혀, 계산 단면으로 학습한 모델이 높이를 일찍 올렸습니다(T 필릿 높이 RMS 0.55 → 0.26 mm, 계산 단면 0.16 mm).
- **가접 그늘의 틈새:** 필릿에서 가접이 뿌리를 덮으면 가장 낮은 웹 점이 가접 높이까지 올라가 틈새가 가접 높이만큼(코너 2.7 mm) 부풀어
  보였습니다. 가접이 측정 위치의 뿌리를 덮으면 `WristSensor`가 직전 틈새를 이어 씁니다(계산 단면은 가접 아래 실제 틈새를 냄).
  가접 구간의 웹 점을 빼고 다시 재는 방법은 남은 점이 적을 때 틈새가 8 mm까지 튀어 base-v1 높이가 나빠져서(T 필릿 한 편 0.11 → 0.32 mm) 버렸습니다.
  base-v1에서는 이 보정의 효과가 거의 없었습니다(코너 가혹 한 편 0.388 대 0.391 mm).
- **가접 모양:** 위 표. 최종 묶음 분포 안 16개에서 base-v1 높이 RMS가 계산 단면 0.14, 캡슐 0.29, 타원체 0.23 mm였습니다
  ([20261217-final-sensing](experiments/20261217-final-sensing.md)). 남은 차이는 가접 근처에 몰려 있고 원인은 다 풀지 못했습니다.

## 검증 절차

실험 ID는 시작 날짜로 정합니다 (예: `20261218-final`, 아래 `E`). 명령은 저장소 루트, Windows PC 기준입니다.

1. **최종 묶음 만들기** (시편군마다, 학습 묶음과 겹치지 않음, 나눔 `final`)

   ```
   for %f in (fillet_t fillet_corner butt_v pipe_girth) do (
     python -m sim_errors.make_scenarios --batch --holdout --suite in --family %f --counts 0,0,15,5 --exp %E%
     python -m sim_errors.make_scenarios --batch --holdout --suite x2 --range-scale 2 --family %f --counts 0,0,8,0 --exp %E%
   )
   ```

   `in` = 학습 분포 안(혼합 15 + 가혹 5), `x2` = 오차 범위 2배(혼합 8). 이름은 `final_in_...`, `final_x2_...`.
   손목 카메라 보정 치우침을 넣은 잔차 시험 묶음은 같은 명령에 `--cam-bias 0,0.5,1,0 --suite bias --out outputs\experiments\%E%\batch_bias`처럼 다른 폴더에 만듭니다
   (운동학 `shared_kinematic`은 `--cam-bias`로 실행 때 넣어도 됨, 5단계).

2. **운동학 사전 점검** (Isaac 없이, CPU)

   ```
   python -m learning.shared_kinematic --policy <base-v1 policy.pt> --base-tag base-v1 --scenarios outputs\experiments\%E%\batch ^
       --split final --operator none --sensor computed --run base-v1-computed --exp %E% --jobs 8
   python -m learning.shared_kinematic ... --sensor raycast --raycast-tack-shape ellipsoid --run base-v1-raycast
   ```

   raycast는 numpy 광선 추적 손목 depth(가접 포함, 토치 가림 없음) → 렌더와 같은 단면 측정입니다. 한 장 0.2~0.4초라
   에피소드 하나에 1~4분 걸립니다(`--raycast-period` 기본 0.25 s).

3. **Isaac 렌더 센서 폐루프** (최종 결과)

   ```
   터미널 1: C:\isaacsim\python.bat sim_bridge\isaac_opti3_receiver.py --lockstep --headless --exp %E% --wrist-live --depth-period 0.1 --tack-shape ellipsoid
   터미널 2: python sim_bridge\policy_to_sim.py --policy <base-v1 policy.pt> --scenarios outputs\experiments\%E%\batch ^
       --split final --exp %E% --run base-v1-render --sensor render --seam-path capture --follower-urdf C:\...\opti3.urdf
   ```

   경로는 고정 카메라 렌더 → ICP(`--seam-path capture`), 용접 중 관측은 렌더 손목 depth(`--sensor render`)입니다. 같은 묶음을
   `--sensor computed`(`--run base-v1-computed-isaac`)와 규칙 기준선(`--policy rule`)으로도 돌려 나란히 둡니다.
   요약 `eval_isaac.json`에 단면 측정 성공률(`sensor_ok_rate`)이 더해집니다.

4. **노이즈 민감도**: 3단계를 `--render-stereo --render-dropout 0.02 --run base-v1-render-noise`로 한 번 더 (D405 스테레오 근사,
   116 mm에서 약 0.13 mm).

5. **잔차와 공유 제어**: 잔차 실험([잔차 모방학습 정책 설계](residual-imitation.md))에서 채택한 잔차 모델로
   - 가상 작업자, 운동학 광선 추적: `shared_kinematic --sensor raycast --cam-bias 0,0.5,1,0 --residual <residual.pt> --operator standard`
   - 가상 작업자, Isaac: `shared_to_sim --operator none|standard --cam-bias 0,0.5,1,0 --pick 4 --sensor render --seam-path capture --residual <residual.pt>`
     (리더·시작 키 없이 묶음으로 돌고, 멈추면 같은 명령으로 이어짐. 작업자 난수는 같은 시나리오의 `shared_kinematic`과 같음.
     결과 `<실험>/runs/<--run>/shared_<성격>/`). R0(잔차 없음), R1(MLP), 후보(ACT)를 같은 시나리오로 돌려 채택 기준을 Isaac 측정 오차로 다시 봅니다.
   - 실제 사람, Isaac: `shared_to_sim --sensor render --residual <residual.pt>`로 치우침 묶음을 (receiver는 3단계와 같게, `--cam-bias`로 치우침).
     클러치는 키보드(`--clutch key`)를 권장합니다 (SO-102 그리퍼는 쉴 때 클러치가 ON으로 읽힘).
   - 보정 치우침은 학습 값(높이 0.5 mm, 작업각 1°) 묶음과, 학습과 다른 크기·방향 묶음(재보정 흉내, 예: 0,0.3,-0.7,0)을 나눠 봅니다.
     운동학은 `residual_experiment --stage unseen,report`(`--unseen-bias`)가 한 번에 돕니다. 치우침은 관측에 보이지 않아 잔차는 학습 값에
     맞춘 보정을 그대로 내므로, 학습에 안 쓴 묶음은 합격선 없이 해로움(남은 오차, 해로운 보정 비율, 작업자 쥔 시간)을 보고합니다
     (2026-12-18 결정: 카메라를 재보정하면 잔차를 끄고 다시 학습). 에피소드마다 다른 치우침(시험 B)은 거짓 보정 확인용입니다.
   - 작업자 시험: 실기에서 모으려던 실제 리더 개입(미세조정 20~50개, 비교 50~100개)은 Isaac 화면을 보고 리더로 개입한 세션으로 대신합니다.
     잔차를 켠 세션과 끈 세션을 같은 시나리오로 모아 재개입 시간을 비교합니다. 작업자가 한 명이면 그 사실을 결과에 적습니다.

6. **추론 지연**: Isaac receiver를 3단계처럼 렌더(`--wrist-live`, 고정 카메라)를 켜고 돌리는 동안, 같은 PC에서
   `python -m learning.residual_experiment --exp <잔차 실험 ID> --stage latency,report --latency-label isaac`로 잔차 추론을 10 Hz로 불러 p99를 잽니다
   (결과 `latency_cuda_isaac.json`, 채택 판단에 이 값을 먼저 씀, 재는 동안 nvidia-smi GPU 메모리·사용률도 같이 적음)
   (이 단계는 기록된 경로 오차 보정 모델 출력을 넣으므로 경로 오차 보정 모델 MLP 시간은 들어가지 않습니다).
   lockstep 결과는 추론 시간을 드러내지 않으므로 이 값으로 판단합니다. 같은 시각 `nvidia-smi`로 GPU 메모리도 기록합니다
   (렌더 캡처 중 GPU 메모리 부족으로 receiver가 멈춘 적이 있음, [20261217-seam-runtime](experiments/20261217-seam-runtime.md)).

7. **전체 주기 (통합 실행)**: `shared_to_sim --full-cycle --residual <residual.pt> --sensor render --seam-path capture`로
   용접 단계 전이 모듈 + 경로 오차 보정 모델 + 잔차 + 사람 개입 + 렌더 센서 + 고정 카메라 경로를 한 번에 돕니다. 사람 없이 여러 개는 `--operator none`
   (개입 없음) 또는 `--operator standard`(가상 작업자, 시작 트리거 자동·일시정지 뒤 자동 재개), 작업자 시험은 `--port COM3 --clutch key`. 시편군마다 몇 개, 고장 주입(`--inject`) 포함.
   `expert_to_sim --full-cycle`은 규칙 전문가로 접근·후퇴 경로만 볼 때. 용접 단계 전이 모듈 임계값(`weld_cycle/config/cycle.yaml`)은 이 기록의
   추종 오차·단면 분실 분포로 확정합니다 (`python -m weld_cycle.report <사이클 기록 폴더>`가 고장 없는 기록에서 근거를 모음).

8. **간섭**: `python sim_bridge\clearance_check.py <3·7단계 기록 폴더> --follower-urdf C:\...\opti3.urdf`로 토치·팔 관통 여부.

9. **보고서**: `python sim_bridge\final_report.py --exp %E%`가 3·4단계(`base-v1-render`, `base-v1-computed-isaac`, `rule-computed-isaac`,
   `base-v1-render-noise`)와 5단계 Isaac·운동학 잔차 실행(`<run>/shared_none`, `shared_standard`, `kin_none`, `kin_standard`, 작업자 시험 `shared`)을
   읽어 아래 합격 기준과 잔차 채택 판단을 `<실험>/report.md`, `final_summary.json`으로 냅니다.

10. **기록**: `docs/experiments/<E>.md`에 결과를 적고 [실험 표](experiments/README.md) 맨 위에 한 줄.

## 합격 기준 (제안, 사용자 확정 필요)

| 항목 | 기준 |
| --- | --- |
| 완료 | `final_in` 전부 끝까지 (시간 한도·역기구학 실패 0, 예외는 이유를 기록) |
| 렌더 센서 | 단면 측정 성공률 95% 이상 (이음매 끝을 넘어 본 장 제외) |
| 렌더 대 계산 | 같은 묶음 Isaac 측정 오차가 계산 단면보다 좌우·높이 0.1 mm, 작업각·진행각 0.3° 넘게 나빠지지 않음 (가접 구간은 따로) |
| 분포 안 성능 | 시편군마다 보정 0 대비 좌우·높이 개선 60% 이상, 규칙 기준선보다 나쁘지 않음 |
| 분포 밖 (`x2`) | 합격선 없이 보고 (완료율, 성공률, 개선율) |
| 잔차 | 기존 채택 기준 (R1 대비 남은 오차 10% 또는 개입 시간 20% 감소, 거짓 보정 증가 없음)을 학습 치우침 묶음과 Isaac 작업자 시험에서 만족. 학습에 안 쓴 치우침은 합격선 없이 해로움을 보고하고 완료율 100%만 확인 |
| 추론 지연 | Isaac 렌더를 켠 같은 PC의 GPU에서 잔차 p99 20 ms 이하 (6단계) |
| 간섭 | 토치·손목·팔 관통 0, 노즐 여유 5 mm 이상 |

## 알려진 차이 (렌더 센서 폐루프에 아직 남은 것)

- **시작 구간 스캔:** 용접 전 시작 30 mm 스캔은 실행기에 그 동작이 없어 렌더 센서에서도 계산 단면으로 채웁니다.
- **가접 모양:** receiver 기본(캡슐)으로 돌리면 계산 모델 타원과 다름. 최종 검증은 `--tack-shape ellipsoid`.
- **가접 아래 틈새:** 가접이 측정 위치의 뿌리를 덮는 동안은 직전 틈새를 이어 씀(위). 계산 단면은 그 자리의 실제 틈새.
- **측정 주기:** 계산 단면은 물리 주기(Isaac 60 Hz, 운동학 100 Hz)마다, 렌더는 `--depth-period`(0.1 s 권장)마다. 버퍼는 이음매 거리
  1 mm 칸이라 5 mm/s에서 0.1 s 주기면 칸이 빠지지 않습니다.
- **기록의 단면 열:** 렌더 센서 기록의 `laser` 열은 장을 받은 주기에만 값이 있고(잰 위치는 찍은 순간 실측 토치 기준) 나머지는 NaN입니다.
  학습 데이터 변환(`to_lerobot`, `residual_frames`)은 계산 단면 기록을 가정하므로, 렌더 센서 기록은 평가에만 씁니다.
- **토치 가림:** Isaac 렌더에는 토치 와이어가 손목 영상 위쪽에 보이고, 운동학 광선 추적은 토치를 그리지 않습니다.

## 오차 범위의 근거

`sim_errors/config/part_errors.yaml`의 범위와 카메라 가정값(`sim_errors/depth_camera.py`)은 실측으로 맞추는 계획이 없어졌으므로,
이 로봇이 감당한다고 약속하는 공차 사양으로 둡니다. 항목별 범위와 근거 후보는 [공차 사양](tolerance-spec.md)에 있고, 지금은 모두
`가정` 상태입니다. 최종 결과는 "이 사양 안에서 이 성능"으로 적고, 근거가 약한 항목은 `x2` 묶음 결과로 여유를 봅니다.

## 결과에 따라 할 일

- 렌더 대 계산 합격선을 넘거나, `x2` 묶음에서 보정 0보다 나빠지는 축이 있거나, 공차 사양의 범위를 바꾸면 경로 오차 보정 모델 base-v2를 학습합니다
  ([설계 결정](design-decisions.md) "경로 오차 보정 모델 고정"의 재학습 기준). 렌더 단면으로 학습하지는 않습니다(같은 문서 "학습 센서와 시험 센서").
- 2026-12-21 축소 실행([20261220-isaac-final](experiments/20261220-isaac-final.md))에서 렌더 대 계산 높이(맞대기·파이프)와 파이프 진행각이 기준을 넘었지만,
  사용자 결정으로 base-v2 재학습은 보류하고 작업자 시험을 먼저 합니다.

## 관련 문서

[설계 결정](design-decisions.md) · [아키텍처](architecture.md) · [공차 사양](tolerance-spec.md) · [잔차 모방학습 정책 설계](residual-imitation.md) ·
[렌더 depth 단면 비교](experiments/20261204-depth-section.md) · [최종 묶음 운동학 점검](experiments/20261217-final-sensing.md) · [sim_errors/wrist_sensing.py](../sim_errors/wrist_sensing.py)
