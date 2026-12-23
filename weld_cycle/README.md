# 용접 단계 전이 모듈: 용접 한 사이클

시작 트리거를 한 번 누르면 대기 → 접근 → 아크 ON → 용접 → 크레이터 → 후퇴 → 대기를 사람 승인 없이 넘기고,
조건이 어긋나면 아크를 끄고 일시정지하는 용접 단계 전이 모듈입니다. 설계는 [아키텍처](../docs/architecture.md)
"용접 단계 전이 모듈", 정하지 않은 부분의 가정은 [설계 결정](../docs/design-decisions.md) "일시정지와 재개" 등에 있습니다.
모델과 공유 제어는 지금처럼 용접 단계만 맡고, 이 모듈이 그 앞뒤 단계를 감쌉니다.

| 파일 | 내용 |
| --- | --- |
| [`state_machine.py`](state_machine.py) | 단계와 전이 조건, 타이머, 하드 인터록 잠금, 아크 명령 (numpy도 안 씀. 실기에 그대로 옮길 부분) |
| [`driver.py`](driver.py) | `CycleDriver`: 용접 단계 전이 모듈 + 접근·후퇴 경로 + 용접 단계 구동기(규칙 전문가, 모델, 공유 제어) + 가상 용접기. `make_cycle`(Isaac 실행기용), `KeyInputs`(키보드) |
| [`welder.py`](welder.py) | 가상 용접기: 점화 확인·아크 OFF 확인을 타이머로 대신 (실제 용접기는 같은 인터페이스로 감쌈) |
| [`faults.py`](faults.py) | 시험용 고장 주입 `--inject` (단면 분실, 추종 오차, 역기구학 실패, 아크 끊김, 비상정지, 작업 중지, 점화 실패) |
| [`run_kinematic.py`](run_kinematic.py) | Isaac 없이 도는 전체 사이클 실행기 |
| [`report.py`](report.py) | 사이클 기록 폴더 요약 `python -m weld_cycle.report <폴더>...`: 결과별 수, 단계 시간, 일시정지 이유, 고장 없는 기록의 추종 오차·단면 없음 최장 시간·시작 자세 오차 (임계값 근거, `cycle_summary.json`) |
| [`config/cycle.yaml`](config/cycle.yaml) | 임계값·시간·이동 속도 (모두 가정값) |

## 단계와 전이

```mermaid
stateDiagram-v2
    [*] --> idle
    idle --> approach: 시작 트리거 + 경로 준비
    approach --> arc_on: 시작 구간 스캔 끝 + 시작 자세 도달 0.2 s 유지
    arc_on --> weld: 점화 확인
    arc_on --> retract: 1 s 안에 점화 안 됨 (ignition_failed)
    weld --> crater: 진행도 s = 1
    crater --> retract: 크레이터 0.5 s 뒤 아크 OFF 확인
    retract --> idle: 대기 위치 도달
    approach --> paused: 역기구학 실패, 시간 초과, 작업 중지
    arc_on --> paused: 역기구학 실패, 작업 중지
    weld --> paused: 추종 오차 3 mm 0.3 s, 단면 분실 0.5 s, 아크 끊김 0.2 s, 역기구학 실패, 작업 중지
    retract --> paused: 역기구학 실패, 시간 초과
    paused --> approach: 시작 트리거 (멈춘 진행도로 다시 내려가 재점화)
    paused --> retract: 작업 중지 한 번 더 (aborted)
    crater --> fault: 아크 OFF 뒤 1 s 넘게 전류 남음
    fault --> idle: 인터록이 풀린 뒤 해제 입력
```

- **하드 인터록**(비상정지, 충돌, 작업공간 이탈)은 어느 단계에서든 최우선입니다. 아크를 끄고 `fault`에 잠기며, 시작 트리거로는 풀리지 않습니다.
  실행기는 fault가 되면 그 에피소드를 끝냅니다. 작업공간은 (대기 위치 + 추정 이음매, Isaac은 홈 자세와 관절 이동 경로까지) 상자에 150 mm 여유를 둔 것입니다 (시뮬레이션 대용, 실기는 로봇 제어기 안전 구역).
- **아크 명령**은 `arc_on`·`weld`·크레이터 시간 동안만 참입니다. 그 밖의 단계에서 아크를 켜는 경로는 코드에 없습니다.
- **단면 분실**은 단면이 보여야 하는 구간에서만 셉니다. 손목 단면은 토치 앞 30 mm에서 재므로 이음매 끝 30 mm에서는 원래 없습니다.
  렌더 손목 센서(`--sensor render`·`raycast`)는 `--depth-period`마다 한 장이라 장 사이 주기의 단면은 NaN입니다. 그 주기는 직전 판정을
  유지하고, 이음매 안을 본 새 장이 `section_stale_s`(0.3 s, 가정) 동안 없으면 단면 없음으로 칩니다 (렌더가 멈추면 0.3 + 0.5 s 뒤 일시정지).
- **재개**는 아크가 꺼진 것이 확인된 뒤에만 됩니다. 접근은 멈춘 진행도의 용접 자세로 바로 내려가고(스캔 버퍼는 이미 있음), 같은 진행도에서 다시 점화합니다.
- 접근 목표는 용접 구동기의 시작 목표입니다: 모델·공유 제어는 추정 경로(CAD + ICP) 위 보정 0 자세, 규칙 전문가는 실제 이음매(특권).

## 기록

`phase` 필드가 용접 단계 전이 모듈 단계입니다. `arc_on` 필드는 예전처럼 "용접 단계 행" 표시라서 기존 평가·변환(`episode_metrics`, `to_lerobot`,
`intervention_stats`, `residual_frames`)은 용접 행만 봅니다. 실제 용접기 명령은 `arc_cmd`, 전류 감지는 `arc_detected`입니다.
더하는 필드: `cycle_stage`(above, scan, descend, lift, park, hold 등), `crater_cmd`, `cycle_event`(그 주기 전이 이유), `track_err_mm`,
`section_valid`, `ik_ok`, `workspace_ok`, `estop`, 용접 행의 `weld_t`(용접 구동기 자체 시각). 용접 구동기 필드(`policy_c` 등)는 용접 행에만 있고 나머지는 NaN입니다.
meta의 `cycle`에 결과, 전이 목록, 설정이 있습니다. 사이클 기록은 시연과 용접 단계 전이 모듈 확인용이고 학습 데이터가 아닙니다.

## 쓰는 법

Isaac 없이 (CPU만, 규칙 전문가·규칙 기준선은 numpy만, 학습 모델은 torch):

```bash
E=20261216-cycle
python -m weld_cycle.run_kinematic --exp $E --scenarios outputs/experiments/$E/batch --split test --per-family 5 --jobs 4
python -m weld_cycle.run_kinematic --exp $E --scenarios outputs/experiments/$E/batch --weld rule --per-family 1 \
    --inject seam_lost@0.5:1.0 --run rule_seam_lost
python -m weld_cycle.run_kinematic --scenarios <폴더> --weld <policy.pt> --base-tag base-v1   # 고정한 경로 오차 보정 모델
```

- 출력: `--exp`면 `<실험>/runs/<--run>/cycle_kin/`, 아니면 `outputs/scratch/cycle_kin/<--run>/`. `<시나리오>.npz`(done이 아니면 `.failed.npz`)와 `cycle_report.json`
  (결과별 수, 완료 사이클 단계별 평균 시간, 아크 단계 밖 아크 명령 수, 에피소드별 전이 목록과 용접 오차).
- `--resume-after 1.0`: 일시정지 뒤 시작 트리거를 다시 누르기까지 [s] (음수면 재개 안 함). `--set track_err_mm=2`로 설정 하나를 바꿉니다.

Isaac Sim (`sim_bridge/`, 옵션을 주지 않으면 예전과 같음):

```bat
:: 규칙 전문가로 전체 사이클 하나 (트리거 자동, 고장 주입 가능)
python sim_bridge\expert_to_sim.py --scenario <시나리오.json> --follower-urdf <opti3.urdf> --full-cycle [--inject seam_lost@0.5:1.0]
:: 공유 제어로 전체 사이클 (s = 시작·재개, q = 작업 중지·후퇴, x = 비상정지, 클러치·r은 용접 중 그대로)
python sim_bridge\shared_to_sim.py --policy %K%\runs\mlp_all\policy.pt --base-tag base-v1 --scenarios %K%\episodes ^
    --per-family 1 --port COM3 --exp 20261216-cycle --follower-urdf <opti3.urdf> --full-cycle
```

로봇은 홈 자세(`--home-q`)에서 시작해 홈 자세로 돌아옵니다. 홈 ↔ 대기 위치는 관절 공간 이동(`cycle_stage` = home, 기록 `status` = joint)이고
대기 위치부터 모재 쪽(above, scan, descend, lift)은 직선입니다. 대기 위치의 관절 자세는 용접 경로의 시작점 해에서 10 mm씩 위로 이어 풀고,
팔이 `park_lift_mm`까지 안 닿으면 닿는 가장 높은 곳(최소 20 mm)을 쓰며 시작점 위 높이도 그만큼 줄입니다. 후퇴는 lift 뒤 관절로 홈. 출력은 `expert_to_sim`이 `<시나리오>_cycle.npz`, `shared_to_sim`이
`<실험>/runs/<run>/shared_cycle/`입니다. 전체 종료는 Ctrl+C.

## 아직 없는 것

- 실기 장치 연결: 시작 트리거·작업 중지·비상정지 버튼(풋페달, 손잡이 버튼, PLC 중 미정), 용접기 I/O(점화·전류 감지·크레이터), 로봇 제어기 안전 구역.
- 충돌 인터록은 입력만 있고 시뮬레이션에서 계산하지 않습니다 (`sim_bridge/clearance_check.py`는 기록을 사후 점검).
- 접근·후퇴는 관절 보간(홈 ↔ 대기 위치)과 직선 보간입니다. 지그·모재와의 충돌 회피 경로 계획은 없습니다.
- 재개 때 겹침(멈춘 점보다 조금 뒤에서 다시 점화)은 없습니다.
- 임계값은 가정값입니다. Isaac 실행 기록(`track_err_mm`, `section_valid`)의 분포를 보고 정합니다.
