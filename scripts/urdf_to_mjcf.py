"""unistar_description의 URDF를 MuJoCo 학습용 MJCF로 변환.

URDF는 수정하지 않고, 메모리 안에서 다음을 덧붙여 mjcf/unistar.xml을 만든다.
  - floating base (freejoint): URDF 루트가 그대로면 MuJoCo가 몸통을 world에 고정함
  - XL330-M288-T 위치제어 액추에이터 15개 (토크 한계 0.52 N·m)
  - IMU / 발바닥(sole) site, IMU 센서, 바닥·조명

사용법 (xacro를 고친 뒤 URDF를 다시 만들었다면 이것도 다시 실행):
    python scripts/urdf_to_mjcf.py
"""
import os
import re

import mujoco

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DESC = os.path.join(ROOT, "unistar_description")
OUT = os.path.join(ROOT, "mjcf", "unistar.xml")

# ---- 실측 전 가정값: 실제 서보와 비교(시스템 식별)해서 맞춰야 함 -------------
SERVO_KP = 3.0          # 위치 게인 [N·m/rad]
SERVO_KV = 0.05         # 속도 감쇠 [N·m·s/rad]
JOINT_ARMATURE = 2e-4   # 기어비 288:1 반영 회전자 관성 [kg·m²]
JOINT_DAMPING = 0.01
JOINT_FRICTIONLOSS = 0.005
TIMESTEP = 0.002
# -----------------------------------------------------------------------------

# 서 있는 자세: pitch로 허벅지를 약간 내리고, knee로 정강이를 수직으로 세운다.
STAND_PITCH = 0.3
STAND_KNEE = 1.27


def load_urdf_spec():
    with open(os.path.join(DESC, "urdf", "unistar.urdf")) as f:
        urdf = f.read()
    torque = float(re.search(r'effort="([\d.]+)"', urdf).group(1))
    # MuJoCo는 package:// 경로를 모름 -> 파일명만 남기고 meshdir로 찾게 한다.
    urdf = urdf.replace("package://unistar_description/meshes/", "")
    # 루트(base_link) 위에 world와 floating joint를 끼워 넣어 freejoint를 만든다.
    head = (
        '<robot name="unistar">\n'
        f'  <mujoco><compiler meshdir="{DESC}/meshes" discardvisual="false" '
        'balanceinertia="true" fusestatic="true"/></mujoco>\n'
        '  <link name="world"/>\n'
        '  <joint name="root" type="floating"><parent link="world"/><child link="base_link"/></joint>'
    )
    urdf = urdf.replace('<robot name="unistar">', head, 1)
    return mujoco.MjSpec.from_string(urdf), torque


def build():
    spec, torque = load_urdf_spec()
    spec.modelname = "unistar"
    spec.option.timestep = TIMESTEP
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST

    base = spec.body("base_link")
    base.pos = [0, 0, 0.12]

    # 시각/충돌 그룹: URDF visual은 group 1(contype 0), collision은 group 0으로 들어온다.
    # 충돌 형상은 기본 숨김(group 3)으로 옮겨, 뷰어에서 메시만 보이게 한다.
    for g in spec.geoms:
        if g.contype != 0:
            g.group = 3
            g.friction = [1.0, 0.02, 0.01]

    # ---- sites & sensors (URDF의 빈 링크는 fusestatic으로 사라지므로 다시 만든다)
    base.add_site(name="imu", pos=[0, 0, -0.0105])
    for i in range(1, 6):
        # sole: shin +x로 72 mm, z축 = 발바닥 바깥 법선 (URDF sole_i와 동일)
        spec.body(f"shin_{i}").add_site(
            name=f"sole_{i}", pos=[0.072, 0, 0], euler=[0, 90, 0],
            size=[0.006, 0, 0], rgba=[0.1, 0.6, 0.5, 0.5])
    for kind, name in [(mujoco.mjtSensor.mjSENS_GYRO, "imu_gyro"),
                       (mujoco.mjtSensor.mjSENS_ACCELEROMETER, "imu_acc"),
                       (mujoco.mjtSensor.mjSENS_FRAMEQUAT, "imu_quat")]:
        spec.add_sensor(name=name, type=kind, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")

    # ---- joints & actuators
    for j in spec.joints:
        if j.type != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        j.armature = JOINT_ARMATURE
        j.damping = [JOINT_DAMPING, 0, 0]  # MuJoCo 4: [선형, 2차, 3차] 감쇠 계수
        j.frictionloss = JOINT_FRICTIONLOSS
        act = spec.add_actuator(name=j.name, target=j.name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        act.set_to_position(kp=SERVO_KP, kv=SERVO_KV)
        act.ctrllimited = True
        act.ctrlrange = j.range
        act.forcelimited = True
        act.forcerange = [-torque, torque]

    # ---- world: 바닥, 조명, 하늘
    spec.add_texture(name="skybox", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.3, 0.5, 0.7], rgb2=[0, 0, 0], width=512, height=512)
    spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.2, 0.3, 0.4], rgb2=[0.1, 0.2, 0.3], width=300, height=300,
                     mark=mujoco.mjtMark.mjMARK_EDGE, markrgb=[0.8, 0.8, 0.8])
    mat = spec.add_material(name="grid", texrepeat=[10, 10], reflectance=0.1)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE,
                            size=[0, 0, 0.05], material="grid", condim=3)
    spec.worldbody.add_light(pos=[0, 0, 1.5], dir=[0, 0, -1],
                            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720

    # ---- keyframe: 서 있는 자세
    model = spec.compile()
    qpos = model.qpos0.copy()
    qpos[2] = 0.11
    for i in range(1, 6):
        qpos[model.joint(f"pitch_{i}").qposadr[0]] = STAND_PITCH
        qpos[model.joint(f"knee_{i}").qposadr[0]] = STAND_KNEE
    ctrl = [qpos[model.jnt_qposadr[model.actuator_trnid[a, 0]]] for a in range(model.nu)]
    spec.add_key(name="stand", qpos=qpos.tolist(), ctrl=ctrl)
    return spec


def main():
    spec = build()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    model = spec.compile()
    # 저장 파일은 저장소를 어디로 옮겨도 동작하도록 meshdir를 상대경로로 기록
    abs_dir = os.path.join(DESC, "meshes")
    rel_dir = os.path.relpath(abs_dir, os.path.dirname(OUT))
    xml = spec.to_xml().replace(f'meshdir="{abs_dir}', f'meshdir="{rel_dir}', 1)
    with open(OUT, "w") as f:
        f.write(xml)
    print(f"saved {OUT}")
    print(f"  bodies={model.nbody} joints={model.njnt} actuators={model.nu} "
          f"mass={model.body_subtreemass[1]:.3f} kg")


if __name__ == "__main__":
    main()
