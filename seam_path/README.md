# 이음매 경로 계산 (seam_path)

모재 CAD + 셀 고정 depth 카메라 점군 → ICP → 이음매 경로 p(s)·이음매 좌표계·틈새 폭을 내는 독립 모듈입니다
([아키텍처](../docs/architecture.md) "상위 층: 이음매 경로는 계산한다"). numpy만 씁니다.

학습 데이터(`sim_errors`)는 기본으로 실제 경로에 ICP 잔차를 분포에서 뽑아 추정 경로를 만들고, 이 모듈은 그 분포가 맞는지 재는 데
씁니다 (`compare.py`, [실험 20261204-seam-icp](../docs/experiments/20261204-seam-icp.md)). 선택으로 `fill_icp.py`가 묶음 시나리오의
ICP 잔차를 이 모듈로 실제 계산한 값으로 바꿉니다 ([실험 20261216-icp-fill](../docs/experiments/20261216-icp-fill.md)).
정책 실행기는 `--seam-path`를 주면 에피소드마다 이 모듈로 추정 경로를 계산해 씁니다 (`runtime.py`, 아래 "정책 실행기에 연결",
[실험 20261217-seam-runtime](../docs/experiments/20261217-seam-runtime.md)). 기본은 예전처럼 시나리오의 잔차입니다.

| 파일 | 하는 일 |
| --- | --- |
| `cad.py` | 네 시편군(T 필릿, ㄱ자 코너 필릿, 맞대기 V홈, 파이프 원주)의 명목 CAD: 삼각형 메시, 표면 점·바깥 법선, 명목 이음매, 파이프 펼친 좌표. 형상은 `sim_errors.part_errors`의 단면 정의를 그대로 씀 |
| `icp.py` | 점-평면 ICP: 복셀 격자 최근접(scipy 없음), 거친→고운 3단계, Huber 가중, 지그 배치 사전분포, 카메라 쪽 면만 대응, 못 잡는 방향 고정, 사후 표준편차 |
| `extract.py` | `estimate_seam`: ICP 자세 → 강체 경로 p(s)·이음매 좌표계, 이음매 방향 띠마다 국소 단면 맞춤 → 틈새 폭과 국소 뿌리 어긋남 |
| `synth.py` | 합성 고정 카메라 캡처: 변형된 모재 메시(Isaac과 같은 `deform_points` 메시) 래스터화 + 노이즈·구멍·가림·튀는 점 |
| `io.py` | 캡처 파일(.npz) 형식. Isaac 렌더 캡처(렌더 depth 비교 작업의 고정 카메라)와 같은 키 |
| `fill_icp.py` | 묶음 시나리오마다 합성 고정 카메라 점군 → ICP → 잔차를 `scn['icp']`에 씀 (선택 단계, 뽑았던 값은 `icp_fill.sampled`) |
| `compare.py` | 캡처 여러 개에 ICP를 돌려 잔차를 학습 분포(config `icp_xyz_mm`·`icp_rot_deg`)와 같은 지표로 비교, `icp_report.md` |
| `runtime.py` | 정책 실행기의 `--seam-path`: 에피소드 시작 전에 고정 카메라 캡처(합성 또는 Isaac 렌더) → ICP → 강체 경로를 추정 경로로 (`scn['icp']`를 바꾸고 원래 값은 `scn['seam_path']`) |
| `compare_synth.py` | 렌더(Isaac) 캡처마다 같은 시나리오 합성 캡처(노이즈 없음·있음)를 만들어 ICP 결과를 짝지어 비교, `pair_report.md` ([실험 20261217-render-icp](../docs/experiments/20261217-render-icp.md)) |
| `config/cell_camera.yaml` | 합성 카메라 배치·내부 값·노이즈 (모두 가정치) |

## 쓰는 법

```python
from seam_path import PartCAD, estimate_seam
from seam_path.io import load_capture

cap = load_capture('capture.npz')                       # depth + K + T_base_cam → 베이스 기준 점군
cad = PartCAD(cap['scenario']['geometry'], gap=0.002)   # 치수(geometry 사전)와 CAD 루트 틈새
est = estimate_seam(cap['points'], cad, T_init, view_point=cap['cam_pos'])
est.p, est.R          # 진행도 격자(기본 31점)의 경로 점·이음매 좌표계 (베이스 기준, x 진행 · y 좌우 · z 토치 반대)
est.path(s)           # 임의 s의 강체 경로
est.gap               # 틈새 폭 [m] (필릿은 NaN)
est.local, est.p_local   # 국소 단면에서 잰 뿌리 어긋남 [좌우, 높이]과 그것을 더한 경로
est.std               # 경로 점 사후 표준편차 [진행, 좌우, 높이] (점군 노이즈만 넣은 하한)
est.icp.summary()     # rmse, 인라이어 비율, 고정한 방향 수(n_frozen) 등
```

`T_init`은 지그 위 명목 배치(시나리오의 `T_nominal`)입니다. 실기에서는 같은 geometry 사전을 도면 치수로 채우고, 카메라 외부 값
(`T_base_cam`, hand-eye)을 미리 맞춰 둡니다.

명령줄 (저장소 루트, `conda activate weld`):

```bash
E=20261204-seam-icp
python -m seam_path.synth --family butt_v --n 20 --exp $E                 # 합성 캡처 → captures/butt_v/
python -m seam_path.compare --exp $E                                        # captures/, depth/fixed/ 아래 모두 → icp/icp_report.md
python -m seam_path.compare --synthetic 20 --exp $E                         # 합성을 바로 만들어 비교 (네 군)
python -m seam_path.compare --captures <Isaac 캡처 폴더> --out <폴더>        # Isaac 렌더 캡처 (receiver --exp면 <실험>/depth/fixed/, 위 --exp가 같이 읽음)
python -m seam_path.compare_synth --captures <Isaac 캡처 폴더> --exp $E --jobs 4   # 같은 시나리오 합성과 짝 비교 → icp/pair_report.md
```

학습 데이터의 ICP 잔차를 이 모듈로 채우기 (make_scenarios 다음, run_batch 전):

```bash
E=20261216-icp-fill
for f in fillet_t fillet_corner butt_v pipe_girth; do python -m sim_errors.make_scenarios --batch --scale 0.2 --family $f --exp $E; done
python -m seam_path.fill_icp --exp $E --jobs 4            # <실험>/batch/*.json 제자리 수정 → 보고서 <실험>/icp/fill_report.md
python sim_bridge/run_batch.py --exp $E --kinematic --jobs 4
```

- 기본은 혼합·가혹 시나리오만 채웁니다. 깨끗함·단독은 오차를 하나씩 떼어 보는 묶음이라 그대로 둡니다 (`--kinds all`이면 모두, 단독 `icp`는 늘 그대로).
- 시나리오당 3–10초 (클라우드 4코어, `--jobs 4`로 1/5 묶음 188개 2분 반). 이미 채운 것은 건너뜁니다 (`--overwrite`).
- 시나리오에 `icp_fill`이 붙습니다: `sampled`(뽑았던 잔차), `icp`(rmse, 수렴, 고정한 방향 수), `metrics`·`metrics_sampled`(compare.py 지표).
- 잔차는 모재 좌표계 값이라 run_batch의 자동 배치 뒤에도 그대로 맞습니다. 노이즈는 `config/cell_camera.yaml` 가정치입니다.

## 정책 실행기에 연결 (--seam-path)

정책 실행기는 기본으로 추정 경로를 시나리오에서 만듭니다: p_est(s) = T_place · `scn['icp']` · p_nom(s). `--seam-path`를 주면 에피소드를
시작하기 전에(구동기를 만들기 전에) 고정 카메라 캡처로 `estimate_seam`을 돌려 그 강체 경로를 추정 경로로 씁니다. 정책 관측과 행동은
그대로이고(단면은 추정 경로 좌표계), 바뀌는 것은 T_est 하나입니다. 모재 좌표계 잔차 inv(T_place) · T_icp를 `scn['icp']`에 써서,
기록에 저장되는 시나리오로 다시 계산하는 정답·오차도 같은 경로를 씁니다. 원래 잔차·ICP 요약·실제 배치 대비 잔차 지표·잰 틈새는 `scn['seam_path']`.

| `--seam-path` | 캡처 | 쓰임 |
| --- | --- | --- |
| `scenario` (기본) | 없음 | 예전 그대로 (시나리오의 뽑은 잔차 또는 fill_icp로 채운 잔차) |
| `synth` | 합성 고정 카메라, 노이즈 `config/cell_camera.yaml` (가정치) | 난수가 (`--seam-seed`, 시나리오 이름)이라 같은 시나리오면 `fill_icp`와 같은 잔차. 즉 fill_icp를 실행 때 하는 것 |
| `synth-clean` | 합성, 노이즈·구멍·가림 없음 | 형상 오차 몫만. Isaac 렌더와 0.03 mm 안으로 같음 ([20261217-render-icp](../docs/experiments/20261217-render-icp.md)) |
| `capture` | Isaac: receiver 고정 카메라 렌더 캡처. 운동학: `--seam-captures` 폴더의 `<이름>.npz` 또는 `<이름>_r*.npz` | 실제 실행 흐름 (카메라 → ICP → 경로) |

쓸 수 있는 실행기: `learning.evaluate`(닫힌 루프만, 결과 `eval_seam_<모드>.json`), `learning.shared_kinematic`, `weld_cycle.run_kinematic`,
`sim_bridge/policy_to_sim.py`, `sim_bridge/shared_to_sim.py`, `sim_bridge/expert_to_sim.py`(`--full-cycle` 포함).

Isaac `capture`는 receiver를 `--exp <ID>`(또는 `--depth-out`)로 띄워 고정 카메라를 켭니다 (손목 카메라가 필요 없으면 `--no-wrist-cam`).
보내는 쪽은 새 reset_id로 장면 패킷만 보내고(로봇은 그대로 두고 receiver가 로봇을 숨기고 찍음) `<depth>/fixed/<시나리오>_r<reset_id>.npz`가
생길 때까지 기다린 뒤(`--seam-wait`, 기본 60초) ICP를 돌리고, 같은 reset_id로 로봇을 시작 자세에 놓습니다. receiver는 같은 에피소드로 보고
다시 찍지 않습니다. 캡처를 못 받으면 결과 `scan`으로 기록 없이 넘어가고 다음 실행에서 다시 합니다. `--seam-captures` 기본은 `--exp`의 `depth/`.

```bat
:: 터미널 1
C:\isaacsim\python.bat sim_bridge\isaac_opti3_receiver.py --lockstep --headless --exp 2026MMDD-이름 --no-wrist-cam
:: 터미널 2
python sim_bridge\policy_to_sim.py --policy <policy.pt> --scenarios <에피소드 폴더> --exp 2026MMDD-이름 ^
    --follower-urdf C:\...\opti3.urdf --seam-path capture
:: 운동학 평가 (Isaac 없이)
python -m learning.evaluate <policy.pt> rule --data <data> --episodes <episodes> --seam-path synth --jobs 8
```

- 경로는 강체 경로 p(s) = T_icp · p_nom(s)입니다. 국소 단면 어긋남(`est.local`)은 기록만 하고 경로에 더하지 않습니다 (base-v1은 강체 추정
  경로 좌표계의 정답으로 학습).
- 에피소드마다 ICP 3–10초가 더 걸립니다 (Isaac은 그동안 receiver가 그대로 돎).
- 파이프 루트 틈새 0 mm(깨끗함·단독 일부, CAD 틈새 3 mm)는 관 축 방향 ICP 해가 둘이라(±0.45 mm, 20261217-render-icp) 렌더·합성에 따라 다른 쪽으로 갈 수 있습니다.

## 캡처 파일 (.npz)

| 키 | 뜻 |
| --- | --- |
| `depth` (H,W) float32 | 광축 방향 거리 m, 0 또는 NaN = 측정 없음 |
| `K` (3,3) | OpenCV 핀홀 내부 행렬 |
| `T_base_cam` (4,4) | 카메라 광학 좌표계(OpenCV: x 오른쪽, y 아래, z 앞)의 로봇 베이스(link0) 기준 자세. USD 카메라면 `T_base_usdcam @ diag(1,-1,-1,1)` |
| `points` (N,3) | (선택) depth 대신 베이스 기준 점군 |
| `scenario` str | 실제로 쓴 시나리오 JSON (자동 배치 뒤 `T_nominal`) |
| `T_place` (4,4) | 실제 모재 자세 = `T_nominal @ place` (ICP 정답) |
| `s_arc` | 캡처 때 아크 진행도 (용접 전 스캔은 0) |

## 고정 카메라 배치

명목 모재 좌표계에서 이음매 시작점 기준 위치, 이음매 가운데를 봅니다. 렌더 depth 쪽(Isaac)도 같은 값을 씁니다.

| 시편군 | 위치 (x 이음매, y 토치 쪽이 -, z 위) | 이유 |
| --- | --- | --- |
| T·코너 필릿 | (-0.25, -0.25, +0.55) m | 이음매 뿌리가 토치 쪽(-y)에만 보임. 웹 뒤에서 보면 뿌리 옆 바닥 판이 58–104 mm 가려짐 |
| 맞대기 V홈 | (-0.25, 0.0, +0.60) m | 토치 쪽에서 보면 먼 쪽 개선 면이 84° 비스듬해 점이 거의 안 찍힘 |
| 파이프 원주 | (+0.116, 0.0, +0.654) m = 관 꼭대기 바로 위 0.6 m | 축 둘레 회전은 어차피 못 잡음. 시작 끝 바깥에서 보면 반대쪽 끝(꼭대기에서 +38° 너머, 호의 17%)이 안 보임 |

판 시편에서 시작 끝 바깥 0.25 m는 끝 면을 보이게 하려는 것입니다. 판은 이음매 방향으로 압출된 모양이라 끝 면이 아니면 그 방향을 잡을 데가 없습니다
(0.1 m에서는 끝 면이 80° 비스듬해 이음매 방향 오차 0.2–1.3 mm, 0.25 m에서 0.05–0.07 mm).

## ICP에서 알아 둘 것

- **못 잡는 방향:** 관 원주는 축 둘레로 돌려도 모양이 같아 그 회전을 점군이 잡지 못합니다. 정보 행렬 고유값이 최대의 1e-4보다 작은
  방향은 움직이지 않고 명목 배치에 둡니다(`n_frozen`). 그래서 파이프 추정 경로는 실제 원 위에 있지만 이음매 방향으로 지그 배치 오차
  (±1°, 루트 반지름 151 mm에서 ±2.6 mm)만큼 밀려 있고, 같은 s끼리 비교한 진행각에 그만큼 나옵니다. 시작점은 다른 기준(표시, 가접
  위치, 손목 카메라 시작 구간 스캔)으로 잡아야 합니다.
- **형상 오차를 강체로 흡수:** ICP는 오차 없는 CAD를 강체로 맞추므로, 모재 전체 모양을 바꾸는 오차는 자세 오차로 번집니다. 코너 필릿의
  웹 직각도(±2°)가 그래서 높이 최대 2.7 mm, 작업각 0.8°의 강체 잔차를 만듭니다. 국소 단면(`est.local`)은 이것을 따라갑니다.
- **사후 표준편차는 하한:** 점 노이즈만 넣어 계산하므로, 형상 오차·상관 노이즈가 만드는 치우침은 빠집니다.
- **틈새 폭:** 맞대기·파이프만 잽니다 (두 루트 끝 좌우 거리). 필릿 웹 아래 틈(0–2 mm)은 고정 카메라 픽셀(약 1 mm)과 노이즈로 보이지 않아
  NaN이고, 손목 단면 센서가 잽니다.
- **개선 면은 방향을 CAD로 고정:** 띠 하나(20 mm)에 개선 면 점이 40개 안팎이라 기울기까지 맞추면 루트까지 늘여 그을 때 틈새가
  0.5 mm 작게 나왔습니다. 방향은 CAD, 위치만 잽니다.

## 한계

- 합성 캡처와 Isaac 렌더는 모두 이 모델이 만든 모재 메시라, 파이프라인이 도는지만 확인합니다. 잔차 범위가 실제와 맞는지는 실제 카메라로
  시편을 찍어야 압니다 (노이즈 수치 `config/cell_camera.yaml`은 가정치).
- 가접은 합성 메시에 없습니다 (Isaac 렌더에는 캡슐로 있음).
- 다음 패스(잔류 각변형)·용접 중 스캔은 다루지 않았습니다. 용접 전(`s_arc = 0`) 한 번입니다.
