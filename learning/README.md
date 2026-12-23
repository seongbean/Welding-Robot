# 경로 오차 보정 모델 학습 (learning)

시뮬레이션 규칙 전문가 에피소드 묶음으로 경로 오차 보정 모델(작은 MLP 행동 복제, GRU는 비교용 옵션)을 학습하고, 보정 0 기준선 대비 정답 오차로 평가한다. 설계 근거는 [아키텍처](../docs/architecture.md), Claude Doc "에피소드 생성 사양"의 "기록 형식"과 "구현 순서".

| 파일 | 하는 일 |
| --- | --- |
| `features.py` | 관측·행동 정의, 단면 거리 버퍼. 변환과 평가가 같은 코드를 쓴다 |
| `to_lerobot.py` | 에피소드 .npz(100 Hz) → `frames.npz`(10 Hz, 학습용)와 LeRobotDataset |
| `train_bc.py` | MLP 행동 복제(GRU는 비교용 옵션), 입력 묶음 선택, `policy.pt` 저장 |
| `evaluate.py` | 열린 루프(기록 관측으로 예측) + 닫힌 루프(운동학, 모델이 직접 토치를 몸) 평가. 모델 자리에 `rule`/`rule-noprescan`을 주면 학습 없는 규칙 기준선 |
| `report_evals.py` | 여러 `eval.json`을 표 하나로 (실험 워크플로 요약) |
| `policy_driver.py` | Isaac 모델 실행기(`sim_bridge/policy_to_sim.py`)의 모델 구동과 실측 기준 닫힌 루프 오차 |
| `shared_control.py` | 공유 제어 규칙(클러치, 유지 오프셋, 초기화, 축별 권한·한도), 구동기 `SharedDriver`(잔차 + 사람 합계 한도·변화율, 잔차 사건, 기록 필드), 잔차 학습 프레임 `residual_frames`, 묶음 정답 `chunk_labels` (공유 제어 실행기 `sim_bridge/shared_to_sim.py`가 씀) |
| `virtual_operator.py` | 가상 작업자: 실제 이음매 대비 토치 어긋남(특권 정보)을 지연·문턱을 두고 보고 리더를 움직여 보정. 성격 묶음 `standard`, `eager`, `lazy`, `random` |
| `shared_kinematic.py` | 운동학 공유 제어 실행기: Isaac 없이 고정한 경로 오차 보정 모델 + 가상 작업자로 합성 개입 에피소드를 만들고 오차·개입을 요약 |
| `residual_nets.py` | 잔차 모델 신경망 넷: MLP(R1), 묶음 MLP(R2), ACT(R3), Diffusion(R4). 입력 = 관측 57 + base_c, 출력 = 앞으로 H 주기 잔차 4축 + 게이트 |
| `train_residual.py` | 공유 제어 기록 → 잔차 모델 학습 (`residual.pt`), 검증 기록으로 오프라인 지표·CPU 추론 시간 |
| `residual_policy.py` | 잔차 실행기: 묶음 이어 붙이기(temporal ensembling, Diffusion 샘플 고르기), 게이트 히스테리시스·램프, 퍼짐 축소. `SharedDriver(residual=...)`와 `--residual`에 들어감. 작업자 없는 기록 다시 계산(`replay`), 헛보정 요약(`residual_stats`) |
| `residual_experiment.py` | 잔차 비교 R0~R4 한 명령: 데이터 → 학습(모델 × 학습 수 × 시드) → 시험 A(작업자 없음·있음)·시험 B(음성) → `report.md` |
| `base_policy.py`, `base_policies.json` | 고정한 경로 오차 보정 모델(base-v1) 이름과 sha256 확인 ([docs/policies.md](../docs/policies.md)) |

## 관측과 행동

관측 61개 (단위 mm, deg). 기본 입력은 `section,profile,progress,mode` (토치 자세는 뺌).

| 묶음 (`--obs`) | 개수 | 내용 |
| --- | --- | --- |
| `section` | 36 | 단면 거리 버퍼: 토치 뒤 10 mm ~ 앞 30 mm, 5 mm 간격 9점 × (좌우, 높이, 틈새 폭) + 9점 유효 표시. 단면은 토치 앞 30 mm에서만 재므로 잰 값을 이음매 위치와 함께 쌓아 꺼낸다. 값은 추정 경로 기준 편차(토치 기준 측정 + 그때 토치 자세) |
| `profile` | 18 | 같은 버퍼 9점 × (작업각, 진행각): 단면 패치의 두 판 면 평면 맞춤으로 구한 이음매 좌표계 회전 ([sim_errors/README.md](../sim_errors/README.md) "단면 센서 모델") |
| `torch` | 4 | 추정 경로 기준 토치 자세 어긋남 (좌우, 높이, 작업각, 진행각). 위빙·섭동·시작 어긋남 포함. 직전 정답을 따라 하는 지름길이 생겨 기본 입력에서 뺌 |
| `progress` | 1 | 진행도 s |
| `mode` | 2 | 위빙/직선 원핫 |

행동 7개 (정답 = 규칙 전문가): 좌우, 높이(CTWD, 가접 올림 포함) [mm], 작업각, 진행각 [deg], 진행 속도 [mm/s], 위빙 진폭 [mm], 위빙 주파수 [Hz].

## 실행 순서

저장소 루트에서. 학습·변환은 `pip install torch "lerobot[dataset]"` (lerobot은 Python 3.12 이상, conda `weld` 환경에서 됨). lerobot이 없으면 `frames.npz`만 만든다.

실험 ID를 주면(`--exp`) 모든 단계가 `outputs/experiments/<ID>/` 아래에 쓰고 `manifest.json`에 기록한다 ([산출물 규약](../docs/outputs.md)).
ID는 시작한 날짜 `YYYYMMDD-<이름>`. 경로를 따로 주면(`--out`, `--data` 등) 그 경로가 우선한다.

```bat
set E=20261201-weave
python -m sim_errors.make_scenarios --batch --scale 0.2 --exp %E%
python sim_bridge\run_batch.py --exp %E% --kinematic --jobs 4
python -m learning.to_lerobot --exp %E%
python -m learning.train_bc --exp %E% --run mlp --model mlp
python -m learning.train_bc --exp %E% --run mlp_noprofile --model mlp --obs section,progress,mode
python -m learning.train_bc --exp %E% --run gru --model gru
python -m learning.evaluate mlp mlp_noprofile gru rule --exp %E% --jobs 4
```

`train_bc`(와 `run_experiment`)는 CUDA가 보이면 GPU로 학습한다(`--device`, 기본 auto). 저장하는 `policy.pt`는 CPU 텐서라
GPU 없는 곳에서도 읽힌다. GPU와 CPU는 계산 순서가 달라 같은 시드라도 가중치가 조금 다르므로, 예전 결과를 그대로 다시 만들려면 `--device cpu`.
평가(`evaluate`, `shared_kinematic`)는 여러 프로세스로 돌기 때문에 CPU 그대로다.

두 번째 줄의 `--kinematic`은 Isaac 없이 완벽 추종을 가정한다. Isaac 기록은 `--kinematic` 대신 `--follower-urdf C:\...\opti3.urdf`를 주고
(`--group <군>`이면 `episodes_isaac/<군>/`에 씀, [sim_errors/README.md](../sim_errors/README.md) "Isaac 물리 검증"), 변환에 그 폴더를 준다
(`python -m learning.to_lerobot outputs\experiments\%E%\episodes_isaac\all --exp %E% --out outputs\experiments\%E%\data_isaac`).

비교용 명령: 시작 구간 스캔 없이 변환(`--no-prescan`), 학습 없는 규칙 기준선(`rule`, `rule-noprescan`), eval.json 여러 개를 표 하나로(`report_evals`).

```bat
set X=outputs\experiments\%E%
python -m learning.to_lerobot --exp %E% --out %X%\data_noscan --no-prescan
python -m learning.evaluate rule rule-noprescan --exp %E%
python -m learning.report_evals %X%\runs\mlp\eval.json %X%\runs\rule\eval.json %X%\runs\rule-noprescan\eval.json
```

### 시편군 (T 필릿, ㄱ자 코너 필릿, 맞대기 V홈, 파이프 원주)

시편군마다 `--family`로 묶음을 만들면 같은 `batch/`에 접두사(`corner_`, `butt_`, `pipe_`)를 달고 들어간다. 에피소드마다 시편군(`ep_family`)이 기록되어,
학습(`train_bc --family`)과 평가(`evaluate --family`)를 군별로 나눌 수 있다. 섞인 시험을 평가하면 표에 군별 줄
(`fam_fillet_t`, `fam_fillet_corner`, `fam_butt_v`, `fam_pipe_girth`, `fam_<군>_<강도>`)이 더해진다.

```bat
for %f in (fillet_t fillet_corner butt_v pipe_girth) do python -m sim_errors.make_scenarios --batch --family %f --exp %E%
python sim_bridge\run_batch.py --exp %E% --kinematic --jobs 8
python -m learning.to_lerobot --exp %E% --no-lerobot
python -m learning.train_bc --exp %E% --run mlp_all
python -m learning.train_bc --exp %E% --run mlp_pipe --family pipe_girth
python -m learning.evaluate mlp_all mlp_pipe rule --exp %E% --jobs 8
python -m learning.report_evals outputs\experiments\%E%\runs\*\eval.json --kind fam_pipe_girth
```

네 군 비교 실험(변환 → mlp_all, mlp_3, mlp_pipe, mlp_all_q, gru_all 학습 → 규칙 포함 평가 → `report.md`)은
`python -m learning.run_experiment --exp %E% --jobs 8` 한 줄로 돈다. 단계마다 결과가 있으면 건너뛰므로 멈춘 뒤 같은 명령으로 이어진다.
GitHub Actions의 "Experiment" 워크플로(`.github/workflows/experiment.yml`)도 같은 실험을 하지만, 2026-11-23에 Actions 예산이
떨어진 뒤로는 사용자 PC에서 `run_experiment`로 돌린다.

- 나눔은 시나리오의 `episode.split`(에피소드 단위 학습 80 · 검증 10 · 시험 10, 가혹은 모두 시험).
- 평가 결과는 `runs/<모델>/eval.json`(`--name X`면 `eval_X.json`, 규칙 기준선은 `runs/rule/eval.json`), 학습 곡선은 `train_log.json`.
- 높이 오차는 시작 30 mm와 나머지로도 나눠 나온다. 시작 구간 스캔으로 학습한 모델(`policy.pt`의 `prescan`)은 닫힌 루프에서도 스캔을 넣는다.
- 닫힌 루프 평가는 로봇이 명령을 바로 따라간다고 가정한다. Isaac 추종 오차는 들어가지 않는다.
- `--seam-path synth`(또는 `synth-clean`, `capture --seam-captures <폴더>`)면 닫힌 루프의 추정 경로를 시나리오의 ICP 잔차 대신
  이음매 경로 모듈(고정 카메라 점군 → ICP)로 에피소드마다 계산한다. 결과는 `eval_seam_<모드>.json`이고 시편군별 경로 잔차 요약이 붙는다
  ([seam_path/README.md](../seam_path/README.md) "모델 실행기에 연결"). `shared_kinematic`, `weld_cycle.run_kinematic`도 같은 옵션.
  Isaac에서 모델이 직접 opti3를 모는 닫힌 루프는 `sim_bridge/policy_to_sim.py` ([sim_bridge/README.md](../sim_bridge/README.md) "학습 모델로 몰기").

### 합성 개입 에피소드 (운동학 공유 제어)

잔차 모델 사전학습용 데이터다 ([docs/residual-imitation.md](../docs/residual-imitation.md) "데이터 부족 대응"). 고정한 경로 오차 보정 모델(base-v1,
[docs/policies.md](../docs/policies.md))이 용접하고, 가상 작업자가 Isaac 화면을 보는 사람처럼 실제 이음매 대비 토치 어긋남을 보고
리더를 움직인다. 리더 입력은 실제 리더와 같은 공유 제어 규칙(축척 0.1·0.25, 한도 ±5 mm·±10°, 초당 20 mm·30°, 클러치,
유지 오프셋, 초기화 버튼)을 거치고, 기록 형식은 Isaac 공유 제어(`sim_bridge/shared_to_sim.py`)와 같다. 로봇은 명령을 바로 따라간다고
가정한다(운동학 평가와 같음). 첫 잔차 실험은 손목 카메라 외부 보정 오차(높이 0.5 mm, 작업각 1°)를 모든 에피소드에 같게 넣는다.

```bat
set K=outputs\experiments\20261123-kin-4fam
set E=2026MMDD-residual-cam
python -m learning.shared_kinematic --policy %K%\runs\mlp_all\policy.pt --base-tag base-v1 --scenarios %K%\episodes ^
    --split train --cam-bias 0,0.5,1,0 --operator standard --exp %E% --jobs 8
python -m learning.shared_kinematic --policy %K%\runs\mlp_all\policy.pt --base-tag base-v1 --scenarios %K%\episodes ^
    --split test --cam-bias 0,0.5,1,0 --operator none --exp %E% --run base-v1-none --jobs 8
```

- 출력: `<실험>/runs/<--run>/shared_kin/<시나리오>.npz`, 오차 요약 `eval_shared.json`(시편군별, 명령 오차 = 운동학 평가 정의),
  개입 요약 `interventions.json`. 이미 있는 기록은 건너뛰므로 멈춘 뒤 같은 명령으로 이어진다. `--report-only --out <폴더>`로 요약만.
- `--operator none`은 개입 없이 경로 오차 보정 모델만 돈다 (잔차 비교의 R0). `--operator mix:eager,lazy`는 에피소드마다 두 성격 중 하나 (두 번째 실험).
- 작업자 난수와 단면 센서 노이즈는 시나리오 이름(+ `--seed`)으로 정해져, 다시 돌려도 같은 개입이 나온다.
- 잔차 학습 프레임은 `learning.shared_control.residual_frames(기록)`(정답 = 경로 오차 보정 모델 위에 실제로 더한 `shared_c`), 묶음 정답은
  `chunk_labels`. 학습은 아래 "잔차 모델 비교".
- `--residual <residual.pt>`: 학습한 잔차를 켜고 돈다 (`--no-gate`, `--no-spread`). `--cam-bias-random 0.5,0.5,1,1`: 에피소드마다
  ± 안에서 뽑은 치우침을 더함 (음성 시험 B). `--pick N`: 시편군마다 N개를 강도 비율대로 (`--per-family`는 이름순 앞 N개).
- 시간: 에피소드 하나에 CPU 한 코어로 20~40초 (클라우드 4코어에서 12개 1분 50초).

가상 작업자(`standard`)는 어긋남을 0.5초 늦게 0.5초 평균으로 보고, 좌우·높이 0.3 mm 또는 작업각·진행각 0.7°를 넘으면 클러치를 쥐고
넘은 축만 0.9배 되돌린 뒤(시간 상수 0.6초) 결과를 보고 다시 고치거나 놓는다. 유지 오프셋이 오히려 어긋남을 만들면(원인이 지남)
초기화 버튼을 누른다. 리더 손떨림(위치 1 mm, 회전 0.5°)은 축척을 거쳐 토치 보정 잡음이 된다. 다른 성격과 범위는 `virtual_operator.py`.

### 잔차 모델 비교 (R0~R4)

[docs/residual-imitation.md](../docs/residual-imitation.md) "평가 계획"을 운동학으로 돌린다. 경로 오차 보정 모델 base-v1 위에서 같은 합성 개입
데이터로 MLP(R1), 묶음 MLP(R2), ACT(R3), Diffusion(R4) 잔차를 학습해 잔차 없음(R0)과 비교한다. 시나리오와 base-v1을 놓은 뒤 한 명령이다.

```bat
set E=20261217-residual-cam
for %f in (fillet_t fillet_corner butt_v pipe_girth) do python -m sim_errors.make_scenarios --batch --family %f --exp %E%
mkdir outputs\experiments\%E%\runs\base-v1
copy outputs\experiments\20261123-kin-4fam\runs\mlp_all\policy.pt outputs\experiments\%E%\runs\base-v1\
python -m learning.residual_experiment --exp %E% --jobs 8
```

- 단계(`--stage data,train,eval,latency,unseen,report`, 기본 전부): 학습 기록(작업자 `standard`, 시편군마다 `--train-pick` 100), 검증(10), 시험
  시편군마다 `--test-pick` 12개를 작업자 없음(`R0/test_A`)·있음(`R0/test_A_op`)·에피소드별 치우침 더함(`R0/test_B`)으로 만들고,
  `--models` × `--sizes 25,50,100,200,400` × `--seeds 0,1,2`를 학습한다(`runs/<모델>_n<N>_s<시드>/residual.pt`).
- 작업자 없는 시험(A, B)은 R0 기록을 잔차를 켠 것처럼 다시 계산한다(`residual_policy.replay`). 잔차는 자기 관측을 바꾸지 않아
  닫힌 루프와 같고(테스트가 확인), 모델마다 수십 초면 된다. 작업자가 잔차 위에서 다시 개입하는 닫힌 루프는 `--op-sizes`·`--op-seeds`만.
- latency 단계: `--judge-sizes` × 첫 시드 모델을 제어 장치(`--latency-device`, 기본 auto = CUDA 있으면 GPU)에 올려 10 Hz로 600번
  부르고 p99를 잰다(입력 복사·동기화 포함, 모델당 약 1분). 채택 판단은 이 p99로, eval의 CPU 1스레드 p99는 참고로 적는다.
  Isaac 실행기(`shared_to_sim.py`)는 잔차와 경로 오차 보정 모델을 CUDA가 보이면 GPU에서 돌린다(`--residual-device`, `--policy-device`, 기본 auto).
  Isaac 렌더를 켠 채 같은 PC에서 잴 때는 `--stage latency --latency-label isaac`(→ `latency_cuda_isaac.json`, 판단에 먼저 씀).
  nvidia-smi가 있으면 재는 동안 GPU 메모리·사용률도 적는다.
- unseen 단계: 학습에 안 쓴 고정 치우침 묶음(`--unseen-bias`, 세미콜론으로 여럿, 기본 `0,0,0,0;0,0.25,0.5,0;0,1,2,0;0,0.3,-0.7,0`)마다
  같은 시험 시나리오로 R0 기록(`R0/test_U_<값>`)을 만들고 모든 모델을 다시 계산하며, `--op-sizes`·`--op-seeds`는 가상 작업자 닫힌 루프도
  돈다(`test_U_<값>_op`, `--unseen-op 0`이면 안 함). 치우침은 관측에 보이지 않아 잔차는 학습 값에 맞춘 보정을 그대로 낸다. 보고서에
  표로만 적고 채택 판단에는 넣지 않는다.
- 보고서 `<실험>/report.md`(+ `residual_summary.json`): 시험 A 남은 오차·헛보정·해로운 보정·추론 p99, 작업자 개입(클러치 횟수·쥔 시간),
  시험 B(배울 수 없는 몫을 건드리지 않나), 오프라인 지표, 채택 판단(R1 대비 높이·작업각 오차 10% 또는 쥔 시간 20% 감소, 헛보정 그대로,
  제어 장치 p99 20 ms 이하).
- 멈추면 같은 명령으로 이어진다(끝난 기록·모델·평가는 건너뜀). `--stage report`로 보고서만.
- 학습 하나: `python -m learning.train_residual <기록 폴더> --val <검증 폴더> --model diffusion --max-train 50 --exp %E%`.
  GPU가 있으면 쓴다(`--device`). CPU에서 ACT는 단계당 약 0.08초, Diffusion 약 0.09초(4코어).

### 최종 검증 (Isaac, 렌더 센서)

최종 검증은 Isaac에서 하고, 관측도 렌더 손목 depth로 만든다. 절차·합격 기준은 [docs/final-validation.md](../docs/final-validation.md).

- 최종 묶음 (학습과 겹치지 않음, 나눔 `final`): `python -m sim_errors.make_scenarios --batch --holdout --family <군> --counts 0,0,15,5 --exp %E%`,
  범위 2배는 `--suite x2 --range-scale 2`.
- 운동학 사전 점검: `python -m learning.shared_kinematic --policy <policy.pt> --base-tag base-v1 --scenarios outputs\experiments\%E%\batch
  --split final --operator none --sensor raycast --raycast-tack-shape ellipsoid --run base-v1-raycast --exp %E% --jobs 8` (`--sensor computed`와 나란히).
- Isaac: receiver `--exp %E% --wrist-live --depth-period 0.1 --tack-shape ellipsoid`, 실행기 `sim_bridge\policy_to_sim.py ... --split final --sensor render --seam-path capture`.

## 실험 결과

실험별 결과 기록은 [docs/experiments/](../docs/experiments/README.md)로 옮겼습니다 (2026-11-25).

## 다음 단계

- DAgger는 보류했다(사용자 결정). 지금 관측에서는 모델 출력이 다음 관측을 거의 바꾸지 않아([수량·섭동 비교](../docs/experiments/20261118-t-quantity-perturb.md)) 시뮬레이션 DAgger로 얻을 것이 적다. Isaac 닫힌 루프에서도 명령 오차가 운동학과 같았다([20261125-isaac-policy](../docs/experiments/20261125-isaac-policy.md)). 카메라 시야가 토치를 따라 움직이는 효과를 모델링하거나, 모델 출력에 따라 바뀌는 입력을 넣을 때 다시 본다.
- 최종 검증이 Isaac이라 실제 depth 카메라 측정은 범위 밖이다. 센서 노이즈는 렌더 센서 `--render-stereo`·`--render-dropout`으로 민감도만 본다.
- 이전 Isaac 기록은 `python -m sim_errors.resense`로 지금 센서 설정(스캔 포함)을 넣은 뒤 다시 변환한다.
- Isaac 기록(코너·V홈·파이프 1/5 묶음, [20261124-isaac-4fam](../docs/experiments/20261124-isaac-4fam.md))으로 학습·평가해 운동학 결과와 비교.
- 공용 MLP의 Isaac 닫힌 루프는 끝났다(시험 240개 모두 완료, 명령 오차 = 운동학, 뚫음 없음, [20261125-isaac-policy](../docs/experiments/20261125-isaac-policy.md)). 남은 것: 같은 실행기로 규칙 기준선.
- 공유 제어 실행기(`sim_bridge/shared_to_sim.py`, 규칙은 `learning/shared_control.py`)와 운동학 공유 제어 실행기(`shared_kinematic.py`, 가상 작업자)로 base-v1 위 개입 에피소드를 모은 뒤, `residual_frames`로 뽑은 프레임(정답 = 경로 오차 보정 모델 위에 실제로 더한 보정)으로 잔차 모델을 학습한다. 첫 비교(손목 카메라 고정 치우침, `residual_experiment.py`)는 [20261217-residual-cam](../docs/experiments/20261217-residual-cam.md), 설계는 [docs/residual-imitation.md](../docs/residual-imitation.md).
- 파이프의 다른 자세(관 아래쪽까지 5G 전체, 세운 관 2G).
