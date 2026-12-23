"""이음매 경로 계산 모듈: 모재 CAD + 고정 셀 depth 점군 → ICP → 이음매 경로 p(s)·이음매 좌표계·틈새 폭.

numpy만 쓴다. 학습 데이터는 기본으로 sim_errors가 ICP 잔차를 분포에서 뽑고, fill_icp.py를 돌리면 이 모듈 값으로 바뀐다.
모델 실행기는 --seam-path(runtime.py)를 주면 에피소드마다 이 모듈로 추정 경로를 계산한다 (기본은 시나리오 잔차 그대로).

- cad.py: 시편군 네 개(T 필릿, ㄱ자 코너 필릿, 맞대기 V홈, 파이프 원주)의 명목 CAD 메시·표면 점·명목 이음매
- icp.py: 점-평면 ICP (복셀 격자 최근접, 배치 사전분포, 방향별 관측 가능성)
- extract.py: ICP 자세 → p(s)·이음매 좌표계, 점군 국소 평면 맞춤 → 틈새 폭·국소 이음매 어긋남
- synth.py: 합성 고정 카메라 depth (래스터화, 노이즈·구멍·가림·튀는 점)
- io.py: 캡처 파일(.npz) 형식 읽기·쓰기 (Isaac 렌더 캡처와 같은 형식)
- fill_icp.py: 묶음 시나리오의 ICP 잔차를 합성 점군 ICP로 채움 (선택 단계, 기본 데이터는 그대로)
- compare.py: 캡처 여러 개에 ICP를 돌려 잔차를 학습 분포(config icp_xyz_mm·icp_rot_deg)와 비교
- runtime.py: 모델 실행기가 실행 때 추정 경로를 받는 공급자 (--seam-path synth | synth-clean | capture)
"""
from .cad import PartCAD                      # noqa: F401
from .extract import SeamEstimate, estimate_seam   # noqa: F401
from .icp import IcpResult, icp_point_to_plane     # noqa: F401
