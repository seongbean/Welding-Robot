OPTi3 + 용접 토치(OPTi3_weld_torch_short) 장면

열기: Isaac Sim 5.1 에서 File > Open → 이 폴더의 posco_torch.usd
  - 폴더 구조를 바꾸지 말고 통째로 두고 열어야 한다 (내부 파일을 상대 경로로 참조함).
  - 로봇: /World/indy (Neuromeka OPTi3, 관절 joint0~joint5)
  - 토치: /World/indy/link6/tcp/OPTi3_weld_torch_short (손목 끝면, link6 기준 z=0.0477 m)
  - 토치 끝(와이어 끝) 프레임: /World/indy/link6/tcp/weld_tip

주의: 임포트된 관절 Drive 강성이 매우 낮아 그냥 Play 하면 로봇이 중력에 처진다.
      코드에서 게인을 kp=1e4, kd=1e3 (rad 기준) 정도로 올려서 쓴다.

depth 카메라 (렌더 depth 단면 비교용, sim_errors/depth_camera.py 가정값에서 생성)
  - depth_cameras.usda : /World/indy/link6/tcp/wrist_depth_cam (손목, 토치와 같이 움직임), /World/cell_depth_cam (셀 고정)
  - posco_torch_depth.usda : depth_cameras.usda + posco_torch.usd. GUI에서 카메라를 볼 때 연다
  - 다시 만들기: python tools/make_depth_camera_layer.py (가정값을 바꾼 뒤)
  - receiver --depth-out 은 posco_torch.usd를 열고 depth_cameras.usda를 세션 층에 얹어 에피소드마다 카메라 자세를 놓는다
