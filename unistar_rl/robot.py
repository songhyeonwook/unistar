"""unistar 로봇 정의 (mjlab Entity).

URDF(unistar_description)는 수정하지 않고 메모리에서 MjSpec으로 읽어
floating base, 충돌 형상 이름, IMU/발바닥 site와 센서를 붙인다.

액추에이터: DYNAMIXEL XL330-M288-T, 5 V, Position Control 모드.
  XL330 펌웨어는 '위치 오차 x P gain -> PWM(전압)' 구조라서 MuJoCo <dcmotor>의
  POSITION 모드(전압 = kp*오차, 전원 전압으로 제한, tau = Kt(V - Ke w)/R)와 같다.
  모터 상수는 Rhoban BAM의 XL330 시스템 식별값을 쓴다.
    https://github.com/Rhoban/bam (bam/params/xl330/m1.json, arXiv 2410.08650)
  펌웨어 Position P gain은 ROBOTIS OMX ros2_control 설정(P=1000)을 따른다.
    open_manipulator_description/ros2_control/omx_f.ros2_control.xacro
  -> 실제 로봇에서도 P=1000, I=0, D=0, Profile Velocity/Acceleration=0 으로 맞출 것.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import mujoco

from mjlab.actuator import BuiltinDcMotorActuatorCfg
from mjlab.actuator.builtin_actuator import DcMotorInputMode, DcMotorPhysicalParams
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

REPO_ROOT = Path(__file__).resolve().parents[1]
DESC_DIR = REPO_ROOT / "unistar_description"
URDF_PATH = DESC_DIR / "urdf" / "unistar.urdf"

NUM_LEGS = 5
LEG_IDS = tuple(range(1, NUM_LEGS + 1))
SHIN_LENGTH = 0.072  # J3 -> 발바닥 [m]

##
# XL330-M288-T 모델 (BAM m1 + ROBOTIS e-manual)
##

XL330_KT = 0.3706          # 토크 상수 [N·m/A] (출력축 기준, BAM)
XL330_R = 3.452            # 권선 저항 [Ω] (BAM)
XL330_ARMATURE = 0.0016    # 기어비 반영 회전자 관성 [kg·m²] (BAM, 모델 6종 모두 0.0015~0.0016)
XL330_FRICTION = 0.019     # 쿨롱 마찰 [N·m] (BAM m1)
XL330_VISCOUS = 0.0039     # 점성 마찰 [N·m·s/rad] (BAM m1). 역기전력은 dcmotor가 따로 계산
SUPPLY_VOLTAGE = 5.0       # Cincon CQB150W-24S05 (5 V / 30 A)
FIRMWARE_P_GAIN = 1000     # DYNAMIXEL Position P Gain 레지스터 값

# 레지스터 P -> 전압 게인 [V/rad].
#   duty = (P / 256) * err_tick / 885,  err_tick = err_rad * 4096 / 2π
#   나눗셈 계수 256 확인 (2026-11-28): BAM XL330 원자료 358개(P=50~300)의 준정적 샘플 4.7만 개에서
#   D = P*err_tick/PresentPWM 중앙값 257 (p10~p90 255.7~259.7). e-manual의 128은 맞지 않는다.
#   bam/dynamixel/actuator.py: XL330_KP_DIVISOR = 256 ("Empirically observed ... manual mentions 128").
#   오픈덕·microduck(XL330 x14, mjlab+BAM)도 같은 식. P=1000은 검증 범위 밖이라 실기에서 한 번 확인할 것.
XL330_KP_VOLT = FIRMWARE_P_GAIN / 256 * (4096 / (2 * math.pi)) / 885 * SUPPLY_VOLTAGE
STALL_TORQUE = SUPPLY_VOLTAGE * XL330_KT / XL330_R  # ≈ 0.537 N·m (데이터시트 0.52)
# 토크 상한 (전류 제한에 해당): 반동·충격으로 관절이 밀릴 때(역기전력으로 제동)도 이 이상은 내지 않는다.
# 사용자 지시 (2026-11-25): 서보 한계는 절대 넘지 않게 한다.
XL330_TORQUE_LIMIT = 0.52  # [N·m] 데이터시트 정지 토크 @ 5 V
XL330_MAX_SPEED = 10.8     # [rad/s] 데이터시트 무부하 속도 @ 5 V (103 rpm)

XL330_ACTUATOR_CFG = BuiltinDcMotorActuatorCfg(
  target_names_expr=(r"(yaw|pitch|knee)_\d",),
  motor_params=DcMotorPhysicalParams(kt=XL330_KT, ke=XL330_KT, resistance=XL330_R),
  mode=DcMotorInputMode.POSITION,
  stiffness=XL330_KP_VOLT,
  damping=0.0,                      # Position D gain = 0
  voltage_limit=SUPPLY_VOLTAGE,     # PWM 100% = 전원 전압
  effort_limit=XL330_TORQUE_LIMIT,  # 토크 상한 (제동 시 포함)
  armature=XL330_ARMATURE,
  frictionloss=XL330_FRICTION,
  viscous_damping=XL330_VISCOUS,
  # Pi Zero 2 W -> USB -> OpenRB-150 -> TTL 버스 지연 + 서보 내부 지연(BAM command_delay 6~10 ms).
  # 물리 스텝(5 ms) 단위: 2~6 = 10~30 ms, 지연은 대부분 유지 (2026-11-28, 이전 1~4를 매 스텝 다시 뽑음).
  # microduck·mjlab_microban(XL330)은 3~6. 실측(쓰기 -> Present PWM 변화) 뒤에 좁힌다.
  delay_min_lag=2,
  delay_max_lag=6,
  delay_hold_prob=0.9,
)

# 관절 목표 범위 (2026-11-28): URDF 한계에서 0.05 rad 안쪽. 행동이 잘리지 않아 목표가 한계 밖으로 나가면
# 서보가 한계에서 전압 포화로 계속 민다 (걷기 정지 명령에서 yaw 4개가 ±1.29에 박혀 0.52 N·m 유지,
# microduck의 "hip_yaw slammed to ±limit"과 같은 현상). 실기에서는 같은 값을 서보 Min/Max Position Limit
# (주소 52/48)에 넣어 펌웨어도 목표를 자르게 한다. 모드별 기본 자세(2족·롤링)는 모두 이 범위 안이다.
JOINT_TARGET_CLIP = {
  r"yaw_\d": (-1.24, 1.24),      # 한계 ±1.2915
  r"pitch_\d": (-1.87, 2.04),    # 한계 -1.9199 ~ 2.0944
  r"knee_\d": (-1.69, 1.69),     # 한계 ±1.7453
}

##
# 기본 자세 (서 있기): 정강이가 수직, 몸통 바닥 지상고 약 66 mm
##

STAND_PITCH = 0.3
STAND_KNEE = 1.27
NOMINAL_BASE_HEIGHT = 0.084  # 평지에서 stand 자세의 base_link 높이 [m]

INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, NOMINAL_BASE_HEIGHT + 0.01),
  joint_pos={r"yaw_\d": 0.0, r"pitch_\d": STAND_PITCH, r"knee_\d": STAND_KNEE},
  joint_vel={".*": 0.0},
)

##
# 충돌 설정
##

# 발 접지 형상 (foot.stl 실측, shin 좌표계 [m]):
#   중앙 원판(지름 26 mm)이 x=72.0 mm에서 닿고, X자 팔 4개(대각선, 반경 ~28 mm)는
#   약 1 mm 들려 있어 발이 3° 이상 기울면 닿는다. -> 구 5개로 근사.
#   (URDF의 52x60 mm 판 box는 heightfield와 접촉점 1개만 만들어 쓰지 않는다)
_PAD_R = 0.003
FOOT_PADS = ((0.0720 - 0.004, 0.0, 0.0, 0.004),) + tuple(
  (0.0709 - _PAD_R, 0.0198 * sy, 0.0198 * sz, _PAD_R) for sy in (1, -1) for sz in (1, -1))
PADS_PER_FOOT = len(FOOT_PADS)
FOOT_GEOMS = tuple(f"foot_{i}_{k}_collision" for i in LEG_IDS for k in range(PADS_PER_FOOT))
FOOT_SITES = tuple(f"foot_{i}" for i in LEG_IDS)

_FOOT = r"foot_\d_\d_collision"
COLLISION_CFG = CollisionCfg(
  geom_names_expr=(r".*_collision",),
  contype=1,
  conaffinity=1,
  # 발: condim 4 = 미끄럼 마찰 + 비틀림(수직축) 마찰 (2026-11-27).
  # condim 3에서는 패드 구 하나로 한 발 지지할 때 수직축 저항이 0이라, 0.03 N·m만 걸려도 1 s에 6 rad/s로
  # 돈다 (2족에서 발을 들자마자 수직축으로 돌며 넘어진 원인 후보). 실제 발은 지름 26 mm 원판이라
  # 비틀림 계수 ≈ (2/3)·μ·R = (2/3)·0.8·0.013 ≈ 0.007 m. 기본 0.005, DR 0.002~0.008 (walk_env_cfg).
  condim={_FOOT: 4, r".*_collision": 1},  # 발 외에는 마찰 없음
  priority={_FOOT: 1, ".*": 0},
  friction={_FOOT: (0.8, 0.005, 0.0001)},
)


def get_spec() -> mujoco.MjSpec:
  urdf = URDF_PATH.read_text()
  urdf = urdf.replace("package://unistar_description/meshes/", "")
  # base_link(빈 링크) - body_joint(항등 고정) - body 구조를 하나로 합쳐
  # 질량·충돌 형상을 가진 몸통이 곧 루트 바디(base_link)가 되게 한다.
  urdf = re.sub(r'\s*<link name="base_link"/>', "", urdf, count=1)
  urdf = re.sub(r'\s*<joint name="body_joint" type="fixed">.*?</joint>', "", urdf,
                count=1, flags=re.S)
  urdf = urdf.replace('<link name="body">', '<link name="base_link">')
  urdf = urdf.replace('<parent link="body"/>', '<parent link="base_link"/>')
  head = (
    '<robot name="unistar">\n'
    f'  <mujoco><compiler meshdir="{DESC_DIR / "meshes"}" discardvisual="false" '
    'balanceinertia="true" fusestatic="true"/></mujoco>\n'
    '  <link name="world"/>\n'
    '  <joint name="root" type="floating"><parent link="world"/><child link="base_link"/></joint>'
  )
  spec = mujoco.MjSpec.from_string(urdf.replace('<robot name="unistar">', head, 1))

  base = spec.body("base_link")
  base.pos = [0, 0, NOMINAL_BASE_HEIGHT + 0.01]  # qpos0에서 지형에 묻히지 않도록
  # 시각 메시는 group 2(충돌 없음), 충돌 형상은 이름을 붙여 group 3에 둔다.
  for body in spec.bodies:
    colliders = [g for g in body.geoms if g.contype != 0]
    for k, g in enumerate(colliders):
      if body.name == "base_link":
        g.name = f"base_{k}_collision"
      elif body.name.startswith("shin_"):
        i = body.name.split("_")[1]
        if g.type == mujoco.mjtGeom.mjGEOM_BOX:  # 발바닥 판 -> 아래에서 구 5개로 교체
          spec.delete(g)
          continue
        g.name = f"shin_{i}_collision"
      else:
        g.name = f"{body.name}_collision"
      g.group = 3
    for g in body.geoms:
      if g.contype == 0:
        g.group = 2

  for i in LEG_IDS:
    shin = spec.body(f"shin_{i}")
    for k, (x, y, z, r) in enumerate(FOOT_PADS):
      shin.add_geom(name=f"foot_{i}_{k}_collision", type=mujoco.mjtGeom.mjGEOM_SPHERE,
                    size=[r, 0, 0], pos=[x, y, z], group=3, contype=1, conaffinity=1,
                    rgba=[0.1, 0.6, 0.5, 1])

  # IMU (myAHRS+) 자리: 몸통 중심 아래 10.5 mm
  base.add_site(name="imu", pos=[0, 0, -0.0105])
  spec.add_sensor(name="imu_ang_vel", type=mujoco.mjtSensor.mjSENS_GYRO,
                  objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")
  spec.add_sensor(name="imu_lin_vel", type=mujoco.mjtSensor.mjSENS_VELOCIMETER,
                  objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")
  # 발바닥 중심 site (URDF sole_i와 같은 위치·방향: z = 발바닥 바깥 법선)
  for i in LEG_IDS:
    spec.body(f"shin_{i}").add_site(name=f"foot_{i}", pos=[SHIN_LENGTH, 0, 0],
                                    quat=[0.70710678, 0, 0.70710678, 0], size=[0.006, 0, 0])
  return spec


ARTICULATION = EntityArticulationInfoCfg(
  actuators=(XL330_ACTUATOR_CFG,),
  soft_joint_pos_limit_factor=0.95,
)


def get_unistar_robot_cfg() -> EntityCfg:
  return EntityCfg(
    init_state=INIT_STATE,
    collisions=(COLLISION_CFG,),
    spec_fn=get_spec,
    articulation=ARTICULATION,
  )
