# 실험 기록

실험마다 결과와 결론을 파일 하나에 적습니다. 파일 이름은 실험 ID(`YYYYMMDD-<이름>`)이고, 로컬 산출물 폴더
`outputs/experiments/<ID>/`와 같은 ID를 씁니다 ([산출물 규약](../outputs.md)). 새 실험은 이 표 맨 위에 한 줄을 더합니다.

| 실험 ID | 내용 | 로컬 산출물 | GitHub 실행 |
| --- | --- | --- | --- |
| [20261220-integrated](20261220-integrated.md) | Isaac 전체 사이클 통합 실행 (용접 단계 전이 모듈 + base-v1 + MLP 잔차 + 렌더 센서 + 이음매 캡처 + 노트북 리더 작업자 시험): 스모크 1개 done(일시정지 0, 아크 단계 밖 아크 0, 홈 복귀, 좌우 0.10·높이 0.21 mm), 작업자 시험 시연 done 2개·q 두 번 후퇴·용접 중 비상정지 설계대로, 원격 리더 손실 0; 대기 중 끝난 에피소드에서 실행기가 멈추던 문제 수정(PR #79); 무인·고장 주입·리포트는 건너뜀 (임계값은 아직 가정) | `outputs/experiments/20261220-integrated/` | |
| [20261220-isaac-final](20261220-isaac-final.md) | Isaac 최종 검증 축소 실행: 렌더 센서 최종 묶음 28개(완료·단면 성공률 100%, 렌더 − 계산 높이 맞대기 +0.12·파이프 +0.16 mm, 파이프 진행각 +0.45°로 기준 넘음)와 손목 카메라 치우침 잔차 폐루프 8개(ACT 대 MLP 오차 −9%, 쥔 시간 −16%로 채택 기준 미달, ACT 해로움 2배; 잔차 기본값 MLP 유지; 작업자 시험은 기능 확인으로 마침: 리더 반영·클러치·원격 동작, MLP + 사람 1개 완료, 뷰포트로 손목 카메라를 돌리면 센서가 움직이던 문제 수정) | `outputs/experiments/20261220-isaac-final/` | |
| [20261217-final-sensing](20261217-final-sensing.md) | 렌더 손목 단면을 모델 관측으로, 최종 묶음 운동학 점검 (base-v1 광선 추적 대 계산 단면, 분포 안 16개: 좌우·각도 같음, 높이 0.14 → 0.23 mm (캡슐 가접 0.29), 범위 2배 0.22 → 0.44 mm; 가접 타원체 모양 옵션, 가접 아래 틈새 유지) | `outputs/experiments/20261217-final-sensing/` | |
| [20261217-residual-cam](20261217-residual-cam.md) | 잔차 비교 R0~R4, 손목 카메라 고정 치우침 (PC 정식: 학습 400개·시드 3, 높이 0.54 → 0.16~0.21 mm; ACT만 학습 50·100개 모두 채택 기준 통과(R1 대비 오차 −29·−17%, 쥔 시간 −29·−25%, GPU p99 8.5 ms), Diffusion은 정확도 이점 없고 GPU p99 50 ms; 초기화는 사람 몫만 지우는 새 규칙에서 개입 23.6 → 15.0~15.7%; Isaac 렌더 중 ACT p99 10.8~11.3 ms; 학습에 안 쓴 치우침에서는 학습 보정을 그대로 내 해로움, 재보정하면 다시 학습) | `outputs/experiments/20261217-residual-cam/` | |
| [20261217-seam-runtime](20261217-seam-runtime.md) | 모델 실행기에 이음매 경로 모듈 연결 (`--seam-path synth·synth-clean·capture`, 기본은 예전 그대로; 실행 때 계산한 잔차 = fill_icp 채움과 같음, PC 시험 240개 고정 base-v1: synth = 채움, synth-clean도 0.01 안; Isaac 렌더 캡처 → ICP 240개: 239 완료, 명령 오차 = 운동학, 예전 Isaac 대비 파이프 진행각 +0.04°만) | `outputs/experiments/20261217-seam-runtime/` | |
| [20261217-render-icp](20261217-render-icp.md) | Isaac 렌더 고정 카메라 40개로 이음매 경로 ICP 확인 (같은 시나리오 합성과 경로 차이 0.03 mm·0.01° 안, 잔차 분포는 20261204-seam-icp와 같음; 파이프 틈새 0 mm일 때 관 축 방향 두 해 ±0.45 mm) | `outputs/experiments/20261217-render-icp/` | |
| [20261216-cycle](20261216-cycle.md) | 용접 단계 전이 모듈 전체 사이클 (운동학 20개씩 규칙 전문가·규칙 기준선 모두 완료, 고장 8종 모두 설계대로 일시정지·후퇴·fault, 아크는 아크 단계에서만, 용접 오차는 용접만 실행과 같음; opti3 접근 경로: 홈에서 직선이면 T·코너가 용접 중 관절 리밋, 홈 ↔ 대기 위치 관절 이동으로 바꿔 1/5 묶음·최종 묶음 모두 완료, Isaac 물리 4개(T·코너·V홈·파이프) 모두 done, 일시정지 0) | `outputs/experiments/20261216-cycle/` | |
| [20261216-icp-fill](20261216-icp-fill.md) | 학습 데이터 ICP 잔차를 경로 모듈로 채우기 (코너·파이프 상관 들어감, 에피소드 모두 통과; 고정 base-v1 PC 시험 240개: 코너 좌우 +0.02 mm·파이프 진행각 +0.04°, T·V홈 그대로) | `outputs/experiments/20261216-icp-fill/` | |
| [20261204-depth-section](20261204-depth-section.md) | 손목·고정 depth 카메라(가정) 렌더 단면 대 계산 단면 (합성: 좌우·높이 0.08 mm 안; Isaac 40개: 좌우 95% 0.004~0.08 mm, 높이 0.002~0.06 mm, 틈새 0.06~0.72 mm, 고정 카메라 자세 일치) | `outputs/experiments/20261204-depth-section/` | |
| [20261204-seam-icp](20261204-seam-icp.md) | 이음매 경로 모듈: 합성 고정 카메라 ICP 잔차 대 학습 분포 (T·V홈 안, 코너·파이프 벗어남) | `outputs/experiments/20261204-seam-icp/` | |
| [20261125-shared](20261125-shared.md) | 공유 제어 첫 실기 리더 조작 (동작 확인, 클러치 늘 ON, 보정 포화 → 축척 0.1배) | `outputs/experiments/20261125-shared/` | |
| [20261125-isaac-policy](20261125-isaac-policy.md) | 공용 MLP가 Isaac opti3를 직접 모는 닫힌 루프 (명령 = 운동학, 뚫음 없음) | `outputs/experiments/20261125-isaac-policy/` | |
| [20261124-isaac-4fam](20261124-isaac-4fam.md) | 코너·V홈·파이프 Isaac 물리 검증 (1/5 묶음, 모두 통과, 필릿 배치 수정) | `outputs/experiments/20261124-isaac-4fam/` | |
| [20261123-kin-4fam](20261123-kin-4fam.md) | 파이프 원주 추가, 네 군 공용 MLP (운동학, 사용자 PC) | `outputs/experiments/20261123-kin-4fam/` | |
| [20261119-butt-v](20261119-butt-v.md) | 맞대기 V홈 추가, 단차 대조와 보정 | | [44470621849](https://github.com/seongbean/Welding-Robot/actions/runs/44470621849), [44480051785](https://github.com/seongbean/Welding-Robot/actions/runs/44480051785), [44492062655](https://github.com/seongbean/Welding-Robot/actions/runs/44492062655) |
| [20261119-corner](20261119-corner.md) | ㄱ자 코너 필릿 추가, T/코너 교차 학습·수량 대조 | | [44453804249](https://github.com/seongbean/Welding-Robot/actions/runs/44453804249), [44460136780](https://github.com/seongbean/Welding-Robot/actions/runs/44460136780) |
| [20261118-t-start-zone](20261118-t-start-zone.md) | 남은 높이 오차 원인(시작 30 mm), 시작 구간 스캔 | | [44306322946](https://github.com/seongbean/Welding-Robot/actions/runs/44306322946) |
| [20261118-t-quantity-perturb](20261118-t-quantity-perturb.md) | 학습 수량·섭동 비교 (T 330개) | | |
| [20261118-t-isaac](20261118-t-isaac.md) | Isaac 기록으로 같은 비교 | `outputs/experiments/20261118-t-small/` | |
| [20261118-t-profile](20261118-t-profile.md) | 단면 프로파일 입력 추가, 토치 자세 입력 제외 | `outputs/experiments/20261118-t-small/` | |
| [20261117-t-first-loop](20261117-t-first-loop.md) | T 필릿 첫 한 바퀴 (MLP/GRU) | `outputs/experiments/20261118-t-small/` | |

- 내려받은 CI 평가 결과는 로컬 `outputs/ci/<실행 ID>/`에 있습니다.
- 2026-11-25 전 기록은 `learning/README.md`에서 옮겨 왔습니다. 그래서 일부 ID는 기록 날짜로 붙였고, 11-17~18 T 실험들은 산출물 폴더 하나(`20261118-t-small`)를 같이 씁니다.
