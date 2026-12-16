# 정책 실행기에 이음매 경로 모듈 연결 (--seam-path)

실험 ID `20261217-seam-runtime` · [실험 기록 목록](README.md) · 옵션 설명은 [seam_path/README.md](../../seam_path/README.md) "정책 실행기에 연결"

## 왜

정책 실행기(운동학 평가, Isaac 정책·공유 제어·전체 사이클)는 추정 경로를 시나리오에서 바로 만들었다:
p_est(s) = T_place · `scn['icp']` · p_nom(s). 잔차는 make_scenarios가 분포에서 뽑은 값이거나 `seam_path.fill_icp`로 채운 값이다.
실제 흐름은 "고정 카메라 점군 → ICP → 경로"이므로, 실행 때 이음매 경로 모듈([20261204-seam-icp](20261204-seam-icp.md))이
경로를 계산해 정책에 주도록 연결했다. 사용자 계획의 두 번째 단계다
(1 렌더 점군 ICP 확인 [20261217-render-icp](20261217-render-icp.md) → **2 연결** → 3 고정 base-v1 정책 평가).

## 무엇을 바꿨나

- `seam_path/runtime.py`: 실행기가 에피소드마다 부르는 추정 경로 공급자. 구동기를 만들기 전에 캡처 → `estimate_seam` → 강체 경로
  T_icp · p_nom(s)를 추정 경로로 쓴다. 모재 좌표계 잔차 inv(T_place) · T_icp를 `scn['icp']`에 써서, 기록에 저장되는 시나리오로 다시
  계산하는 정답·오차(`episode_metrics` 등)도 같은 경로를 쓴다. 원래 잔차·ICP 요약·실제 배치 대비 잔차 지표·잰 틈새는 `scn['seam_path']`.
- 옵션 `--seam-path` (기본 `scenario` = 예전 그대로):
  `synth`(합성 고정 카메라, 노이즈 가정치, 난수 = (`--seam-seed`, 시나리오 이름)이라 fill_icp와 같은 점군),
  `synth-clean`(노이즈 없음, Isaac 렌더와 0.03 mm 안으로 같음), `capture`(캡처 파일. Isaac은 receiver 고정 카메라 렌더).
- 연결한 실행기: `learning.evaluate`(닫힌 루프, 결과 `eval_seam_<모드>.json`과 시편군별 경로 잔차 요약), `learning.shared_kinematic`,
  `weld_cycle.run_kinematic`, `sim_bridge/policy_to_sim.py`, `shared_to_sim.py`, `expert_to_sim.py`(`--full-cycle` 포함).
- Isaac `capture`: 보내는 쪽이 새 reset_id로 장면 패킷만 보내 receiver(`--exp`, 고정 카메라 켬)가 로봇을 숨기고 찍게 하고,
  `<depth>/fixed/<시나리오>_r<reset_id>.npz`를 받아 ICP를 돌린 뒤 같은 reset_id로 로봇을 시작 자세에 놓는다 (receiver는 같은 에피소드로
  보고 다시 찍지 않음). 못 받으면 결과 `scan`, 기록 없이 다음 실행에서 다시 한다. receiver 코드는 바꾸지 않았다.
- 정책 관측·행동은 그대로다 (단면은 추정 경로 좌표계, 토치 자세 없음). 국소 단면 어긋남(`est.local`)은 기록만 하고 경로에 더하지 않는다.

## 확인 (클라우드, 2026-12-17)

- 시험: `seam_path/test/test_runtime.py`, `test_runtime_runners.py`, `sim_bridge/test/test_seam_link.py` 13개. 가짜 receiver가 합성
  고정 카메라 캡처를 depth 폴더에 쓰고 `policy_to_sim --seam-path capture`가 그것을 받아 에피소드를 끝까지 도는 것, 에피소드당 캡처가
  한 장인 것, 기록의 p_est가 새 잔차로 계산한 경로와 같은 것, 캡처가 안 오면 건너뛰고 다음에 다시 하는 것을 본다. 전체 pytest 268 통과.
- 1/5 묶음(네 군 268개) 시험 나눔 49개(T 12, 코너 12, V홈 12, 파이프 13)를 규칙 기준선으로 네 번 돌렸다
  (`learning.shared_kinematic --policy rule --operator none` = 운동학 닫힌 루프). base-v1은 torch가 없어 클라우드에서 돌리지 못했다.

```bash
E=20261217-seam-runtime; X=outputs/experiments/$E
for f in fillet_t fillet_corner butt_v pipe_girth; do python -m sim_errors.make_scenarios --batch --scale 0.2 --family $f --exp $E; done
python -m seam_path.fill_icp --exp $E --split test --out $X/batch_test --keep-sampled --jobs 4
for m in synth synth-clean; do
  python -m learning.shared_kinematic --policy rule --scenarios $X/batch_sampled --split test --operator none \
      --out $X/runs/rule/sk_$m --seam-path $m --jobs 4 --exp $E; done
python -m learning.shared_kinematic --policy rule --scenarios $X/batch_sampled --split test --operator none --out $X/runs/rule/sk_sampled --jobs 4 --exp $E
python -m learning.shared_kinematic --policy rule --scenarios $X/batch_test --split test --operator none --out $X/runs/rule/sk_filled --jobs 4 --exp $E
```

### 실행 때 계산 = fill_icp

혼합·가혹 40개에서 `--seam-path synth`(뽑은 시나리오에서 실행 때 계산)의 잔차는 fill_icp로 채운 시나리오의 잔차와 똑같았다
(차이 0.0 mm, 0.0°). 규칙 기준선 오차도 에피소드마다 같다. 즉 PC 20261216-icp-fill의 "채움" 평가는 이 연결로 실행 때 계산한 결과와 같다.

### 보정 0 오차(추정 경로 대비 실제 이음매)와 규칙 기준선 (닫힌 루프 RMS, 좌우·높이 mm / 작업각·진행각 °, 49개)

| 시편군 (n) | 보정 0: 뽑음 | 보정 0: synth (= 채움) | 보정 0: synth-clean | 규칙 (네 가지 모두) |
| --- | --- | --- | --- | --- |
| T 필릿 (12) | 1.29/1.31/0.23/0.68 | 0.75/1.07/0.04/0.67 | 0.75/1.08/0.02/0.66 | 0.19/0.20/0.15/0.30 |
| ㄱ자 코너 필릿 (12) | 1.17/1.37/0.67/0.75 | 1.16/2.22/0.35/0.72 | 0.89/2.09/0.26/0.72 | 0.25/0.28/0.15/0.30 |
| 맞대기 V홈 (12) | 1.36/1.71/0.23/0.41 | 1.15/0.93/0.20/0.35 | 1.12/0.93/0.20/0.35 | 0.32/0.15/0.21/0.47 |
| 파이프 원주 (13) | 1.17/1.01/0.26/0.51 | 0.61/0.79/0.18/0.84 | 0.61/0.80/0.18/0.84 | 0.13~0.14/0.14~0.15/0.21/0.45 |

- 규칙 기준선은 손목 단면 값을 그대로 쓰므로 추정 경로가 어디서 오든 같다 (파이프만 0.01 차이). 차이가 날 수 있는 것은 학습 정책(base-v1)이다.
- `synth-clean`(Isaac 렌더와 같은 깨끗한 점군)은 `synth`와 코너만 다르다 (좌우 1.16 → 0.89, 높이 2.22 → 2.09 mm). 20261217-render-icp의
  "fill 잔차와 렌더의 차이는 코너만 큼"과 같다.

경로 잔차 (이음매 41점 최대 절댓값의 p95, 좌우·높이·이음매 방향 mm / 작업각·진행각 °):

| 시편군 | synth | synth-clean |
| --- | --- | --- |
| T 필릿 | 0.72/0.79/0.09/0.07/0.14 | 0.56/0.63/0.06/0.03/0.08 |
| ㄱ자 코너 필릿 | 1.96/3.13/0.08/0.69/0.07 | 1.35/2.86/0.08/0.96/0.08 |
| 맞대기 V홈 | 0.76/1.04/0.07/0.33/0.09 | 0.80/1.02/0.05/0.32/0.08 |
| 파이프 원주 | 1.53/1.00/3.43/0.60/1.28 | 1.49/0.96/3.42/0.58/1.28 |

- ICP 반복 한도에서 끝난 것: 코너 가혹 1개(두 모드 모두, rmse 0.89 mm, 20261216-icp-fill과 같은 시나리오), synth-clean 파이프 3개
  (깨끗함·단독, 루트 틈새 0 mm: 20261217-render-icp의 축 방향 두 해 경우).
- 에피소드당 ICP 3–10초가 더 든다 (클라우드 4코어, 49개 한 번에 약 4분).

## PC에서 할 것

명령은 프로젝트 파일 `experiments/seam-runtime/PC_실행_명령.md`.

1. 운동학 평가: base-v1과 규칙, 시험 240개(20261216-icp-fill의 뽑음 묶음), `synth`와 `synth-clean`.
   `synth`의 혼합·가혹은 icp-fill 채움 평가와 같아야 한다.
2. Isaac 시험 4개 `--seam-path capture` (receiver `--exp 20261217-seam-runtime --no-wrist-cam`): 렌더 캡처 → ICP → 정책 흐름이 도는지.
3. (사용자 계획 3단계) Isaac 시험 240개 `capture`, 예전 Isaac 결과([20261125-isaac-policy](20261125-isaac-policy.md), 시나리오 잔차)와 비교.

## 한계

- 경로는 강체다. 코너 웹 직각도·파이프 축 둘레 회전처럼 강체 ICP가 흡수하는 형상 오차는 그대로 경로 잔차로 남는다 (20261204-seam-icp).
  국소 단면 경로(p_local)를 쓰려면 정답 정의와 학습 데이터도 같이 바꿔야 해서 하지 않았다.
- 파이프 루트 틈새 0 mm는 관 축 방향 해가 둘이다(±0.45 mm). 잰 틈새로 CAD 틈새를 바꿔 다시 맞추는 보정은 하지 않았다.
- 합성·렌더 모두 이 시뮬 모재 메시이고 카메라 노이즈는 가정치다. 실제 범위는 실제 카메라로 시편을 찍어야 안다.
