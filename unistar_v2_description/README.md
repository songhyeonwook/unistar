# unistar_v2_description

다섯 다리 불가사리 로봇 unistar의 두 번째 모델(v2)을 담은 ROS 2 description 패키지예요. DYNAMIXEL XL330-M288-T 15개(다리당 3관절)를 쓰고, 그리퍼 겸 보행 로봇으로 설계했어요. 첫 모델(v1)은 같은 저장소의 `unistar_description`에 그대로 있어요.

## v1에서 달라진 점

- 몸통: hip 반지름 74 → 60 mm. 배터리 통(아래)과 전장 돔(위)의 2단 구조.
- yaw 범위: ±74° → ±95°.
- pitch 축: yaw 중간면보다 3 mm 위(윗면 쪽)에 있어요.
- 정강이: C자 띠 → 대칭 사다리꼴 X자 트러스. 발목은 M3 나사 3개와 사각너트로 고정.
- 발: 불가사리형 판에 TPU 덧신 4개와 발끝 패드를 더한 고무 접지 5점. 패드가 판보다 0.8 mm 나와 있어요.

## 구성

- `urdf/unistar_v2.urdf.xacro`: 원본. 수정은 이 파일과 `unistar_v2_macros.xacro`에서 합니다.
- `urdf/unistar_v2_macros.xacro`: 치수, 관절 한계, 재질, 다리 매크로.
- `urdf/unistar_v2.urdf`: xacro를 기본 인자로 변환한 결과.
- `meshes/`: Fusion 모델(unistar_v2)에서 링크 좌표계로 내보낸 STL 16개(단위 m).
- `cad/`: Fusion 원본(`unistar_v2.f3d`)과 STEP(`unistar_v2.step`). 기어가는 자세로 내보냈어요.
- `launch/display.launch.py`: robot_state_publisher, 관절 슬라이더, RViz 실행.
- `rviz/display.rviz`: RViz 설정.

## 실행

```bash
sudo apt install ros-$ROS_DISTRO-xacro ros-$ROS_DISTRO-robot-state-publisher \
  ros-$ROS_DISTRO-joint-state-publisher-gui ros-$ROS_DISTRO-rviz2
cd ~/ros2_ws/src && git clone -b unistar_v2 https://github.com/songhyeonwook/unistar.git
cd ~/ros2_ws && colcon build --packages-select unistar_v2_description
source install/setup.bash
ros2 launch unistar_v2_description display.launch.py
# 로봇팔 쪽 도킹 어댑터까지 표시
ros2 launch unistar_v2_description display.launch.py with_arm_adapter:=true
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

- `base_link`: 몸통 중심(yaw 모터 중간면). +z가 윗면(도킹 쪽)이고, 다리는 36°, 108°, 180°, 252°, 324° 방향이에요.
- `yaw_i`: 몸통 z축 회전, 반시계 방향이 +, 범위 ±95°.
- `pitch_i`: 힙 y축 회전, +가 발이 배 쪽으로 가는 방향, 범위 −115°~+118°.
- `knee_i`: 허벅지 y축 회전, +가 발이 배 쪽으로 가는 방향, 범위 ±100°.
- 길이: 몸통 중심→J1 60 mm, J1→J2 37 mm(위로 3 mm), J2→J3 44 mm, J3→발바닥 패드 72.8 mm.
- `sole_i`: 발바닥 중심(패드 바닥면). z축이 발바닥 바깥 법선이에요.
- `imu_link`: myAHRS+ 자리(몸통 좌표 0, −20.5, 21.5 mm). `dock_link`: 도킹 뚜껑 윗면(z = 59 mm).
- 관절 번호는 Fusion 모델의 다리 번호와 같아요.

## xacro 인자

- `with_arm_adapter` (기본 false): 도킹 어댑터 링크 추가.
- `use_ros2_control` (기본 false): `mock_components/GenericSystem` 하드웨어로 `ros2_control` 태그 추가(관절 15개, 위치 명령).

## 가정값

- 질량: XL330 20 g, 출력 부품 0.76 g/cm³(인필 가정), TPU 부품 1.21 g/cm³, 전장 235 g(배터리 100 g, DC-DC 65 g, 방열판 18 g 등 가정), 볼트·배선 50 g을 몸통에 합산. 합계 0.878 kg(어댑터 제외).
- 무게중심: 다리를 폈을 때 pitch 평면보다 윗면 쪽으로 약 5.8 mm 치우쳐 있어요.
- 관성은 메시에서 계산했고, 충돌 형상은 원통과 상자로 단순화했어요.
- 보드·배터리·변환기는 자리표시 형상이고, 모터 고정 나사 같은 체결 상세는 모델에 없어요.
- URDF의 관절 위치와 방향은 Fusion 모델과 두 가지 자세에서 일치하는 것을 확인했어요.

## URDF 다시 만들기

```bash
xacro urdf/unistar_v2.urdf.xacro > urdf/unistar_v2.urdf
```
