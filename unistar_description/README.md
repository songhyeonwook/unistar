# unistar_description

다섯 다리 불가사리 로봇 unistar(DYNAMIXEL XL330-M288-T 15개, 다리당 3관절)의 ROS 2 description 패키지예요.

## 구성

- `urdf/unistar.urdf.xacro`: 원본. 수정은 이 파일과 `unistar_macros.xacro`에서 합니다.
- `urdf/unistar_macros.xacro`: 치수, 관절 한계, 재질, 다리 매크로.
- `urdf/unistar.urdf`: xacro를 기본 인자로 변환한 결과.
- `meshes/`: Fusion 모델(unistar_3dof)에서 링크 좌표계로 내보낸 STL 17개(단위 m).
- `cad/`: Fusion 원본(`unistar_3dof.f3d`)과 STEP(`unistar_3dof.step`).
- `launch/display.launch.py`: robot_state_publisher, 관절 슬라이더, RViz 실행.
- `rviz/display.rviz`: RViz 설정.

## 실행

```bash
sudo apt install ros-$ROS_DISTRO-xacro ros-$ROS_DISTRO-robot-state-publisher \
  ros-$ROS_DISTRO-joint-state-publisher-gui ros-$ROS_DISTRO-rviz2
cd ~/ros2_ws/src && git clone https://github.com/songhyeonwook/unistar.git
cd ~/ros2_ws && colcon build --packages-select unistar_description
source install/setup.bash
ros2 launch unistar_description display.launch.py
# 로봇팔 쪽 도킹 어댑터까지 표시
ros2 launch unistar_description display.launch.py with_arm_adapter:=true
```

## TF 트리

TF는 robot_state_publisher가 URDF와 `/joint_states`로 발행해요.

```
base_link
└── body
    ├── imu_link
    ├── dock_link
    │   └── dock_adapter        (with_arm_adapter:=true)
    └── hip_i      (yaw_i,   i = 1..5)
        └── thigh_i    (pitch_i)
            └── shin_i     (knee_i)
                └── sole_i
```

- `base_link`: 몸통 중심(두 판 사이). +z가 윗면(도킹 쪽)이고, 다리는 36°, 108°, 180°, 252°, 324° 방향이에요.
- `yaw_i`: 몸통 z축 회전, 반시계 방향이 +, 범위 ±74°.
- `pitch_i`: 힙 y축 회전, +가 발이 배 쪽으로 가는 방향, 범위 −110°~+120°.
- `knee_i`: 허벅지 y축 회전, +가 발이 배 쪽으로 가는 방향, 범위 ±100°.
- 길이: 몸통 중심→J1 74 mm, J1→J2 37 mm, J2→J3 44 mm, J3→발바닥 72 mm.
- `sole_i`: 발바닥 중심. z축이 발바닥 바깥 법선이에요.
- `imu_link`: myAHRS+ 자리(몸통 중심 아래 10.5 mm). `dock_link`: 도킹 뚜껑 윗면.
- 관절 번호는 Fusion 모델과 몸체에 새긴 다리 번호와 같아요.

## xacro 인자

- `with_arm_adapter` (기본 false): 도킹 어댑터 링크 추가.
- `use_ros2_control` (기본 false): `mock_components/GenericSystem` 하드웨어로 `ros2_control` 태그 추가(관절 15개, 위치 명령).

## 가정값

- 질량: XL330 20 g, 출력 부품 0.76 g/cm³(인필 가정), TPU 부품 1.21 g/cm³, 전장은 구매 목록 기준(배터리 100 g 가정), 볼트·배선 50 g을 몸통에 합산. 합계 0.901 kg(어댑터 제외).
- 관성은 메시에서 계산했고, 충돌 형상은 원통과 상자로 단순화했어요.
- 보드·배터리·변환기는 자리표시 형상이에요.

## URDF 다시 만들기

```bash
xacro urdf/unistar.urdf.xacro > urdf/unistar.urdf
```
