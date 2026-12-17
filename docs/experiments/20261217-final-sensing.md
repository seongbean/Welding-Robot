# 렌더 손목 단면을 정책 관측으로: 최종 묶음 운동학 점검 (base-v1, 광선 추적)

실험 ID `20261217-final-sensing` · [실험 기록 목록](README.md) · 절차와 옵션은 [최종 검증](../final-validation.md)

## 왜

최종 검증을 Isaac Sim에서 하기로 하면서(설계 결정 "최종 검증 환경"), 정책이 계산 단면(`part_errors.section_fit`) 대신 렌더 손목
depth에서 잰 단면을 받는 폐루프를 더했다 (receiver `--wrist-live` + 실행기 `--sensor render`). Isaac을 띄우기 전에, 같은 측정 경로를
numpy 광선 추적 depth(`--sensor raycast`)로 운동학 실행기에서 돌려 고정 base-v1이 렌더 단면에서 얼마나 달라지는지 본다.
시험 시나리오는 새 최종 묶음(`make_scenarios --holdout`, 학습 묶음과 난수 열쇠가 겹치지 않음)이다.

## 방법 (클라우드 4코어, 2026-12-17)

- 묶음: 시편군마다 분포 안 `in` = 혼합 3 + 가혹 1 (16개), 범위 2배 `x2` = 혼합 2 (8개, `--range-scale 2`). 나눔 `final`.
- 정책: Release base-policy-v1 (해시 확인), 작업자 없음, 잔차 없음. 운동학 `learning.shared_kinematic`.
- 센서 세 가지: `computed`(학습과 같은 계산 단면), `raycast` 캡슐 가접(receiver 기본 모양), `raycast` 타원체 가접
  (`--raycast-tack-shape ellipsoid`, 계산 모델 `tack_height`와 같은 모양). 광선 추적은 0.25 s마다 한 장, 영역 128 px.
- 캡슐 `in`은 틈새 보정(아래) 전 코드로 돌렸다. 범위 2배 캡슐은 버린 틈새 보정 첫 판으로 돌아 결과에서 뺐다.

```bash
E=20261217-final-sensing
for f in fillet_t fillet_corner butt_v pipe_girth; do
  python -m sim_errors.make_scenarios --batch --holdout --suite in --family $f --counts 0,0,3,1 --exp $E
  python -m sim_errors.make_scenarios --batch --holdout --suite x2 --range-scale 2 --family $f --counts 0,0,2,0 --exp $E
done
for s in "computed" "raycast" "raycast --raycast-tack-shape ellipsoid"; do
  python -m learning.shared_kinematic --policy <base-v1 policy.pt> --base-tag base-v1 --scenarios outputs/experiments/$E/batch \
      --split final --operator none --sensor $s --jobs 4 --exp $E --run <이름>
done
```

클라우드에서는 `--out /tmp/finalchk/...`로 돌렸고 산출물은 남기지 않았다 (요약 JSON만 공유 폴더 `experiments/final-sensing/`).

## 결과 (측정 오차 RMS, mm·°, 완료율 모두 100%)

| 묶음 | 센서 | 좌우 | 높이 | 높이 p95 | 작업각 | 진행각 | 높이 (보정 0) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| in 16 | 계산 단면 | 0.157 | 0.138 | 0.25 | 0.070 | 0.171 | 1.32 |
| in 16 | 광선 추적, 캡슐 가접 | 0.160 | 0.286 | 0.46 | 0.055 | 0.199 | 1.33 |
| in 16 | 광선 추적, 타원체 가접 | 0.157 | 0.225 | 0.35 | 0.053 | 0.197 | 1.32 |
| x2 8 | 계산 단면 | 0.317 | 0.221 | | 0.100 | 0.260 | 2.31 |
| x2 8 | 광선 추적, 타원체 가접 | 0.312 | 0.437 | | 0.129 | 0.403 | 2.31 |

시편군별 높이 (in, 계산 / 캡슐 / 타원체): T 0.14 / 0.29 / 0.19, 코너 0.16 / 0.28 / 0.25, V홈 0.13 / 0.29 / 0.26, 파이프 0.12 / 0.27 / 0.20.
파이프 진행각은 광선 추적에서 0.19 → 0.31°로 나빠졌다 (x2 0.27 → 0.62°). 좌우는 모든 경우 같다. 광선 추적 측정 실패는 이음매 끝을
넘어 본 장뿐이었다 (ok_rate 1.0, 가혹 T 한 편 0.99).

## 고친 것 (이 실험 중)

- **가접 모양 옵션:** receiver `--tack-shape capsule|ellipsoid`(기본 capsule), `tack_triangles(shape=)`, 실행기 `--raycast-tack-shape`.
  캡슐은 가접 끝에서 계산 모델보다 0.3~0.5 mm 높아, 렌더 단면을 받은 정책이 가접 앞뒤에서 토치를 더 올렸다. 타원체로 바꾸면
  분포 안 높이 RMS 0.29 → 0.23 mm, 위빙 폭·속도 오차도 계산 단면 수준(0.12 → 0.04, 0.16 → 0.07)으로 돌아온다.
- **가접 아래 틈새:** 필릿에서 가접이 측정 위치의 뿌리를 덮으면 가장 낮은 웹 점이 가접 높이라 틈새가 가접 높이만큼(코너 2.7 mm)
  부풀어 보인다. 이때 `WristSensor`가 직전 틈새를 이어 쓴다. 가접 구간 웹 점을 빼고 다시 재는 첫 판은 남은 점이 적을 때 틈새가
  8 mm까지 튀어 base-v1 높이를 나쁘게 해서(T 한 편 0.11 → 0.32 mm) 버렸다. 남긴 판의 효과는 base-v1에서 거의 없다
  (코너 가혹 한 편 0.388 대 0.391 mm).

## 결론

- 렌더 단면으로 바꿔도 base-v1은 끝까지 돌고 좌우·각도는 계산 단면과 같다. 높이는 분포 안에서 0.14 → 0.23 mm로 나빠지지만
  보정 0(1.32 mm) 대비 개선율은 90% → 83%로 크게 남는다.
- 남은 높이 차이는 가접 근처(가혹 시나리오와 V홈·코너)에 몰려 있고 원인은 다 풀지 못했다. 가접을 빼면 광선 추적과 계산 단면이
  같았으므로(T 0.121 대 0.127, V홈 0.179 대 0.214 mm, 규칙 기준선 한 편) 가접을 보는 방식의 차이로 보고 있다.
- 범위 2배에서는 차이가 커진다 (높이 0.22 → 0.44, 파이프 진행각 0.27 → 0.62°). [최종 검증](../final-validation.md)의
  "렌더 대 계산" 합격선(좌우·높이 0.1 mm, 각도 0.3°)을 분포 안 높이(+0.09 mm)는 겨우 넘지 않고, 파이프 진행각(+0.12°)도 안이다.
- Isaac 최종 검증은 receiver `--tack-shape ellipsoid`로 돌린다.

## 한계

- 광선 추적은 토치를 그리지 않고, 노이즈가 없고, 한 장 0.25 s다 (Isaac 권장 0.1 s). Isaac 렌더 결과는 사용자 PC에서 나온다.
- 묶음이 작다 (시편군당 4개, x2 2개). 수치는 방향만 본다.
- 시작 구간 스캔은 렌더 센서에서도 계산 단면으로 채운다.
