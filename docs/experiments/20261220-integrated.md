# Isaac 전체 사이클 통합 실행

실험 ID `20261220-integrated` · [실험 기록 목록](README.md) · 절차는 [최종 검증](../final-validation.md) 7단계 ·
상태: **끝 (2026-12-23): 스모크와 사람 세션 시연만, 무인·고장 주입·리포트는 사용자 결정으로 건너뜀**

## 왜

상태기계([20261216-cycle](20261216-cycle.md)), base-v1, 잔차, 사람 개입, 렌더 손목 센서, 이음매 경로 캡처를 Isaac에서 한 번에 켠다.
홈 출발 → 접근 → 점화 → 용접 → 크레이터 → 후퇴 → 홈 복귀가 한 실행으로 이어지는지 본다.

## 방법

- 실행기: `sim_bridge/shared_to_sim.py --full-cycle --sensor render --seam-path capture --residual <mlp_n100_s0> --cam-bias 0,0.5,1,0`,
  기본 정책 base-v1(`--base-tag base-v1`). 묶음은 20261220-isaac-final의 `final_in`.
- receiver: `--lockstep --exp 20261220-integrated --wrist-live --depth-period 0.1 --tack-shape ellipsoid`.
- 잔차는 MLP다. [20261220-isaac-final](20261220-isaac-final.md)에서 ACT가 채택 기준에 못 미쳐 기본값을 MLP로 유지했기 때문이다.
- PC에서는 `.bat` 파일로만 돌렸다 (`outputs/experiments/20261220-integrated/run_*.bat`). 여러 줄을 붙여 넣으면 키 입력으로 먹힌다.
- 계획한 단계: 0 접근 확인(실험 20261216-cycle), 1 스모크 1개, 2 무인 16개(가상 작업자 standard·none `--pick 2`),
  3 고장 주입 12개(seam_lost·track·estop `--pick 1`), 4 사람 세션 4개(노트북 리더 `--leader-udp`, `--clutch key`), 5 리포트.
  사용자가 시간 때문에 2·3·5를 건너뛰고 1 → 4로 갔다. 0은 따로 돌려 상태기계 실험 기록에 넘겼다.

## 결과

### 스모크 (`runs/smoke/shared_cycle_none`, final_in_butt_hard_0000, 작업자 없음)

- 결과 done, 일시정지 0. 단계 시간: 접근 8.5 s, 점화 0.2 s, 용접 78 s, 크레이터 0.6 s, 후퇴 2.5 s.
- 아크 명령은 아크 단계(arc_on·weld·crater) 밖에서 0 주기. IK 실패 0, 작업 영역 이탈 0. 끝 관절과 처음 관절의 차이 0.005 rad.
- 측정 RMS 좌우 0.10, 높이 0.21 mm, 작업각 0.21°, 진행각 0.28° (보정 0 대비 좌우 +68%, 높이 +77%). 추종 p95 0.29 mm.
- 렌더 센서 성공률 100%. 용접 행의 `section_valid`는 92%였지만, 단면 분실로 일시정지한 적은 없다.
- 잔차 평균 (좌우, 높이, 작업각, 진행각) = (+0.06, −0.46 mm, −0.81°, −0.04°). 카메라 치우침(높이 +0.5 mm, 작업각 +1°)을 되돌리는 쪽이다.

### 사람 세션 시연 (`runs/mlp-human/shared_cycle`, 노트북 SO-102 리더 → 데스크톱, Tailscale)

사용자가 기능 시연으로 돌렸다. 리더 동작은 숙련 용접사의 보정이 아니라 기능 확인이므로 학습이나 평가에 쓰지 않는다.

| 시나리오 | 결과 | 내용 |
| --- | --- | --- |
| final_in_butt_mixed_0000 (09:14) | done | 클러치 0회. 홈 복귀 0.005 rad |
| final_in_mixed_0000 (T, 10:19) | done | 클러치 1회(용접 시간 8%), 사람 보정이 한도(±5 mm)까지 감. 그래서 오차(좌우 1.2, 높이 1.4 mm)는 품질 지표가 아니다 |
| final_in_butt_mixed_0000 (09:44) | fault:estop | 용접 40 s에서 x. 그 자리에서 멈춤 (홈과 0.46 rad 차이, 설계대로) |
| final_in_butt_mixed_0000 (10:12), corner_mixed_0000 (10:15) | aborted | 용접 중 q → 일시정지(아크 끔) → q 한 번 더 → 후퇴 → 홈 |
| 나머지 대기 기록 | stopped·timeout | 대기 중 n(건너뜀)이나 s 없이 대기 한도에 걸린 것. 파이프는 용접까지 가지 않았다 |

- 원격 리더는 모든 에피소드에서 패킷 손실 0이었다. 도착 간격 p99는 32 ms였고, 최대 간격은 대부분 47~110 ms였다. 첫 세션 한 번만
  노트북 서보 읽기 실패 7011회, 최대 간격 1.0 s가 나왔다.
- 렌더 센서 성공률은 99~100%였고, 아크 단계 밖 아크 명령은 모두 0이었다.

### 접근 확인 (0단계, 실험 20261216-cycle, 규칙 전문가)

- 관절 단위 112개(`reach/cycle_reach_final.json`): 112/112 done, 일시정지 0, IK 실패 0, 끝 관절-홈 0 rad, 리밋 여유 최소 0.71 rad.
- Isaac 4개(`runs/isaac_cycle/summary.json`, T·코너·맞대기·파이프 혼합): 모두 done, 일시정지 0, IK 실패 0, 끝 관절-홈 0.004~0.006 rad.
  실측 대 목표 최대: 관절 이동 2.7~7.2 mm, 용접 0.44~1.48 mm (파이프가 가장 큼).

## 찾은 문제와 수정

- 렌더 센서는 장(frame) 사이 주기에 단면이 NaN이다. 상태기계가 이걸 단면 분실로 셌다 → `section_fresh`와 `section_stale_s` 0.3 s로 고침 (PR #71).
- 사람 세션에서 용접 전 대기 중에 에피소드가 끝나면 개입 통계(`KeyError: 'clutch'`) 때문에 실행기가 죽어 남은 시나리오가 돌지 않았다.
  또 `s`를 기다린 시간이 사이클 시간 한도에 들어갔다 → PR #79: 통계 예외 처리, 대기 시간을 한도에서 뺌, 대기 중 n = 건너뜀·q = 끝내기,
  대기 중 비상정지는 결과 `fault:estop`.
- Moonlight로 데스크톱을 볼 때 누른 키는 노트북 리더 창이 아니라 데스크톱 콘솔로 들어간다. 이 경우 노트북이 받은 키 수는 0으로 찍힌다.
  키를 길게 누르면 반복 입력이 쌓여 다음 시나리오까지 건너뛸 수 있다.
- `cycle_reach.py`는 112개를 다 끝낸 뒤에야 결과를 출력한다 (10~30분 동안 아무 출력이 없음).

## 남은 것

- 무인 16개, Isaac 고장 주입 12개, `weld_cycle.report`·`clearance_check` 리포트는 돌리지 않았다. 그래서 상태기계 임계값
  (추종 3 mm × 0.3 s, 단면 분실 0.5 s, 렌더 장 끊김 0.3 s)은 아직 가정값이다. `.bat`(`run_2_unattended`, `run_3_faults`, `run_5_report`,
  축소판 `run_final`)은 PC에 있다.
- 단면을 모두 잃었을 때 정책 출력을 묶어 두는 안전 장치는 제안만 했다 (base_c에 한도가 없음, 20261220-isaac-final 사람 세션).
