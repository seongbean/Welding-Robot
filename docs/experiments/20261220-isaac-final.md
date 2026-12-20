# Isaac 최종 검증: 렌더 센서 최종 묶음과 ACT 잔차 폐루프

실험 ID `20261220-isaac-final` · [실험 기록 목록](README.md) · 절차와 합격 기준은 [최종 검증](../final-validation.md) · 상태: **PC 실행 전**

## 왜

최종 검증은 Isaac Sim에서 한다 (설계 결정 "최종 검증 환경"). 운동학 점검([20261217-final-sensing](20261217-final-sensing.md))과
잔차 비교([20261217-residual-cam](20261217-residual-cam.md))가 끝났으므로, 같은 것을 Isaac 렌더 손목 depth 폐루프에서 확인한다.

1. 렌더 센서 최종 묶음: base-v1을 학습에 쓰지 않은 최종 묶음(`--holdout`)에서 렌더 단면으로 돌려 합격 기준(완료, 단면 성공률,
   렌더 대 계산, 분포 안 개선율, 규칙 기준선)을 본다. 범위 2배 묶음은 보고만.
2. 잔차 폐루프: 손목 카메라 고정 치우침(0, 0.5 mm, 1°, 0, 학습 값)을 넣은 같은 최종 묶음에서 R0(잔차 없음), R1(MLP), ACT를
   작업자 없음·가상 작업자로 돌려 잔차 채택 기준을 Isaac 측정 오차와 Isaac 렌더 중 추론 시간으로 다시 본다. 통과하면 실행기 잔차 기본값을
   MLP에서 ACT로 바꾸자고 제안하고, 사람 세션(SO-102 리더)으로 넘어간다.

## 방법

- 묶음: 시편군마다 `final_in` 혼합 15 + 가혹 5 (80개), `final_x2` 혼합 8 (32개, `--range-scale 2`). 나눔 `final`.
- 기본 정책: Release base-policy-v1 (`--base-tag base-v1`로 해시 확인). 잔차: 20261217-residual-cam의 `mlp_n100_s0`, `act_n100_s0`.
- receiver: `--lockstep --headless --wrist-live --depth-period 0.1 --tack-shape ellipsoid` (렌더 실행), 계산 단면 실행은 `--wrist-live` 없이.
  모든 Isaac 실행은 `--seam-path capture` (고정 카메라 렌더 → ICP 경로).
- 실행 (`<실험>/runs/`):

| 실행 | 명령 | 묶음 |
| --- | --- | --- |
| `base-v1-render` | `policy_to_sim --sensor render` | final 112 |
| `base-v1-computed-isaac` | `policy_to_sim` (계산 단면) | final 112 |
| `rule-computed-isaac` | `policy_to_sim --policy rule` | final_in 80 |
| `R0`, `mlp_n100_s0`, `act_n100_s0` / `shared_none`, `shared_standard` | `shared_to_sim --operator none·standard --cam-bias 0,0.5,1,0 --pick 4 --sensor render` | final_in 16 |
| 같은 이름 / `kin_none`, `kin_standard` | `learning.shared_kinematic` 같은 설정, `--seam-path synth-clean` (운동학 기준) | final_in 16 |
| `base-v1-render-noise` (선택) | `policy_to_sim --sensor render --render-stereo --render-dropout 0.02` | final_in 80 |

- 보고서: `python sim_bridge\final_report.py --exp 20261220-isaac-final` → `report.md`, `final_summary.json`.
- 새 코드: `shared_to_sim.py --operator`(가상 작업자 묶음, 끝난 시나리오 건너뜀), `--cam-bias`, `--pick`; `sim_bridge/final_report.py`.

## 결과

(PC 실행 뒤 채움)
