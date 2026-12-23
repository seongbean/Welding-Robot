# 용접 로봇 (Welding-Robot)

이종 매니퓰레이터 텔레오퍼레이션과 모방학습을 이용한 고정형 용접 로봇입니다. 계산된 이음매 경로 위에서 학습 모델이 보정값만 내고, 숙련공은 언제든 리더 암(SO-102)으로 보정을 더합니다. 경로와 용접 단계 전이는 계산과 규칙이, 안전은 안전 층이 맡고, 학습은 경로 오차 보정 모델과 잔차 모델 두 곳에만 씁니다.
설계는 [아키텍처](docs/architecture.md), 설계마다 검토한 대안과 이유는 [설계 결정](docs/design-decisions.md)에 있습니다. 최종 검증은 Isaac Sim에서 합니다 ([최종 검증](docs/final-validation.md)).

## 폴더

| 폴더 | 내용 |
| --- | --- |
| [`weld_teleop/`](weld_teleop/README.md) | ROS2 텔레오퍼레이션 패키지: 리더 암(SO-101/102) → opti3 팔로워, 역기구학과 안전 |
| [`sim_bridge/`](sim_bridge/README.md) | Isaac Sim 연결: 수신기, 리더·전문가 송신기, 시나리오 묶음 실행(`run_batch.py`), 모델 실행기(`policy_to_sim.py`), 공유 제어 실행기(`shared_to_sim.py`), 기록 재생(`replay_in_isaac.py`) |
| [`sim_errors/`](sim_errors/README.md) | 모재 오차 모델, 시나리오 생성, 규칙 전문가, 에피소드 기록·점검 |
| [`seam_path/`](seam_path/README.md) | 이음매 경로 계산: 모재 CAD + 고정 depth 카메라 점군 → ICP → 경로 p(s)·이음매 좌표계·틈새 폭, ICP 잔차 대 학습 분포 비교. 모델 실행기는 `--seam-path`로 이 경로를 씀 |
| [`weld_cycle/`](weld_cycle/README.md) | 용접 단계 전이 모듈: 시작 트리거 → 접근 → 아크 ON → 용접 → 크레이터 → 후퇴, 일시정지·재개, 하드 인터록, 가상 용접기, 운동학 전체 사이클 실행기 |
| [`learning/`](learning/README.md) | 에피소드 → 학습 데이터 변환, 경로 오차 보정 모델(MLP 행동 복제), 닫힌 루프 평가, 공유 제어 규칙과 잔차 학습 프레임 |
| `common/` | 공용 코드 (산출물 경로 규약 `paths.py`) |
| `tools/` | 하드웨어 점검 스크립트 (`leader_probe.py`, `so102_urdf_check.py`) |
| `assets/isaac/` | Isaac Sim 장면 (`opti3_welding_scene/posco_torch.usd`) |
| `docs/` | [아키텍처](docs/architecture.md), [설계 결정](docs/design-decisions.md), [최종 검증 (Isaac)](docs/final-validation.md), [공차 사양](docs/tolerance-spec.md), [잔차 모방학습 설계](docs/residual-imitation.md), [고정한 경로 오차 보정 모델](docs/policies.md), [산출물 규약](docs/outputs.md), [실험 기록](docs/experiments/README.md) |
| `outputs/` | 실행 산출물 (git에 넣지 않음, [산출물 규약](docs/outputs.md)) |

## 빠른 시작

저장소 루트에서. Isaac 없이 운동학으로 생성 → 변환 → 학습 → 평가를 한 바퀴 돌립니다 (`pip install numpy pyyaml pin torch`).

```bash
E=20261201-try
python -m sim_errors.make_scenarios --batch --scale 0.2 --exp $E
python sim_bridge/run_batch.py --exp $E --kinematic --jobs 4
python -m learning.run_experiment --exp $E --jobs 4      # → outputs/experiments/$E/report.md
```

Isaac Sim 실행, 시편군별 묶음, 비교 실험은 각 폴더 README에 있습니다.

## 확인

```bash
ruff check .
pytest            # ROS 없이 돌아감 (설정은 pyproject.toml)
```
