"""Mode 1: 전방향 보행 + 험지 (Walk-These-Ways 방식 행동 명령).

Unistar-Walk-Rough : 축소 험지(계단/경사/거친 지면/파도) + 지형 커리큘럼
Unistar-Walk-Flat  : 평지 (빠른 확인·디버깅용)

actor 관측은 실제 로봇 센서만 쓴다: myAHRS+ (중력 방향, 각속도), XL330 (관절 위치·속도),
직전 행동, 명령, 위상 clock. 5프레임 이력을 함께 넣는다.
critic은 시뮬레이션 전용 특권 정보(실제 속도, 접촉, 지형 높이)를 추가로 본다.
"""
from __future__ import annotations

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers.command_manager import CommandTermCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.scene import SceneCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
  ObjRef,
  RingPatternCfg,
  TerrainHeightSensorCfg,
)
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.terrains import TerrainEntityCfg
from mjlab.terrains.config import (
  flat,
  hf_pyramid_slope,
  hf_pyramid_slope_inv,
  pyramid_stairs,
  pyramid_stairs_inv,
  random_rough,
  wave_terrain,
)
from mjlab.terrains.terrain_generator import TerrainGeneratorCfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise
from mjlab.viewer import ViewerConfig

from unistar_rl import mdp
from unistar_rl.robot import (
  FOOT_GEOMS,
  FOOT_PADS,
  FOOT_SITES,
  LEG_IDS,
  NOMINAL_BASE_HEIGHT,
  STALL_TORQUE,
  XL330_MAX_SPEED,
  get_unistar_robot_cfg,
)

BASE = "base_link"
# 관절 과속 종료 기준: 14 rad/s에서 시작해 1000 iteration(x24 스텝)까지 10.8 rad/s로 낮춘다
OVERSPEED_SCHEDULE = {"term_name": "joint_overspeed", "start": 14.0, "end": XL330_MAX_SPEED,
                      "start_step": 200 * 24, "end_step": 1000 * 24}

# Go1용 mjlab 지형을 로봇 크기(약 1/4)에 맞게 축소. 높이 단위 m.
# 주의: 설정마다 새 객체를 만든다. 모듈 전역 하나를 공유하면 play 설정에서 바꾼 값
# (curriculum=False, 5x5)이 학습 설정에도 그대로 적용된다.
def make_terrains_cfg() -> TerrainGeneratorCfg:
  return TerrainGeneratorCfg(
    size=(3.0, 3.0),
    border_width=3.0,
    num_rows=10,   # 난이도 단계
    num_cols=16,
    curriculum=True,
    # 계단 최소 높이 > 0: mjlab 계단은 높이 0일 때 두께 2 µm 상자를 만들어 발이 빠지고,
    # 레벨 0에 갇힌 로봇이 다시 올라오지 못한다.
    sub_terrains={
      "flat": flat(proportion=0.15),
      "stairs_up": pyramid_stairs(
        proportion=0.15, step_height_range=(0.005, 0.04), step_width=0.15,
        platform_width=0.8, border_width=0.2),
      "stairs_down": pyramid_stairs_inv(
        proportion=0.15, step_height_range=(0.005, 0.04), step_width=0.15,
        platform_width=0.8, border_width=0.2),
      "slope_up": hf_pyramid_slope(
        proportion=0.1, slope_range=(0.0, 0.35), platform_width=0.6, border_width=0.1,
        horizontal_scale=0.05, vertical_scale=0.002),
      "slope_down": hf_pyramid_slope_inv(
        proportion=0.1, slope_range=(0.0, 0.35), platform_width=0.6, border_width=0.1,
        horizontal_scale=0.05, vertical_scale=0.002),
      "rough": random_rough(
        proportion=0.2, noise_range=(0.002, 0.03), noise_step=0.002,
        horizontal_scale=0.04, vertical_scale=0.001, border_width=0.1,
        scale_with_difficulty=True),
      "waves": wave_terrain(
        proportion=0.15, amplitude_range=(0.0, 0.04), num_waves=6,
        horizontal_scale=0.05, vertical_scale=0.001, border_width=0.1),
    },
    add_lights=True,
  )


def unistar_walk_env_cfg(play: bool = False, rough: bool = True) -> ManagerBasedRlEnvCfg:
  ##
  # Sensors
  ##
  terrain = ContactMatch(mode="body", pattern="terrain")
  feet_contact = ContactSensorCfg(
    name="feet_contact", primary=ContactMatch(mode="geom", pattern=FOOT_GEOMS, entity="robot"),
    secondary=terrain, fields=("found", "force"), reduce="netforce", num_slots=1,
    track_air_time=True, global_frame=True)
  leg_names = tuple(f"{p}_{i}_collision" for p in ("hip", "thigh", "shin") for i in LEG_IDS)
  leg_ground = ContactSensorCfg(
    name="leg_ground", primary=ContactMatch(mode="geom", pattern=leg_names, entity="robot"),
    secondary=terrain, fields=("found", "force"), reduce="none", num_slots=1,
    history_length=4)
  base_ground = ContactSensorCfg(
    name="base_ground",
    primary=ContactMatch(mode="geom", pattern=("base_0_collision", "base_1_collision"),
                         entity="robot"),
    secondary=terrain, fields=("found", "force"), reduce="none", num_slots=1,
    history_length=4)
  self_collision = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern=BASE, entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern=BASE, entity="robot"),
    fields=("found", "force"), reduce="none", num_slots=1, history_length=4)
  foot_height = TerrainHeightSensorCfg(
    name="foot_height",
    frame=tuple(ObjRef(type="site", name=s, entity="robot") for s in FOOT_SITES),
    pattern=RingPatternCfg.single_ring(radius=0.02, num_samples=4),
    ray_alignment="yaw", max_distance=0.5, exclude_parent_body=True,
    include_geom_groups=(0,))
  # 보상 전용: 발 주변 4.5 cm 안에서 가장 높은 지형 기준 지상고.
  # 턱에 다가가면 위 단 기준으로 재므로 '턱 근처에서 더 높이 들기'를 유도한다 (정책 입력 아님).
  foot_clearance = TerrainHeightSensorCfg(
    name="foot_clearance",
    frame=tuple(ObjRef(type="site", name=s, entity="robot") for s in FOOT_SITES),
    pattern=RingPatternCfg.single_ring(radius=0.045, num_samples=8),
    ray_alignment="yaw", max_distance=0.5, exclude_parent_body=True,
    include_geom_groups=(0,))
  base_height = TerrainHeightSensorCfg(
    name="base_height", frame=(ObjRef(type="body", name=BASE, entity="robot"),),
    pattern=RingPatternCfg.single_ring(radius=0.06, num_samples=6), reduction="mean",
    ray_alignment="yaw", max_distance=0.5, exclude_parent_body=True,
    include_geom_groups=(0,))

  ##
  # Observations
  ##
  # WTW와 같게: 각속도 제외, 직전 행동 2개(a_t, a_t-1), 30프레임 이력 (사용자 결정 2026-11-25)
  actor_terms = {
    "projected_gravity": ObservationTermCfg(
      func=mdp.projected_gravity, noise=Unoise(n_min=-0.03, n_max=0.03)),
    "joint_pos": ObservationTermCfg(
      func=mdp.joint_pos_rel, params={"biased": True}, noise=Unoise(n_min=-0.01, n_max=0.01)),
    "joint_vel": ObservationTermCfg(
      func=mdp.joint_vel_rel, noise=Unoise(n_min=-0.3, n_max=0.3)),
    "actions": ObservationTermCfg(func=mdp.last_action),
    "prev_actions": ObservationTermCfg(func=mdp.prev_action),
    "twist": ObservationTermCfg(func=mdp.generated_commands, params={"command_name": "twist"}),
    "behavior": ObservationTermCfg(
      func=mdp.generated_commands, params={"command_name": "behavior"}),
    "clock": ObservationTermCfg(func=mdp.behavior_clock, params={"command_name": "behavior"}),
  }
  critic_terms = {
    **{k: ObservationTermCfg(func=v.func, params=v.params) for k, v in actor_terms.items()},
    "joint_pos": ObservationTermCfg(func=mdp.joint_pos_rel),
    "base_ang_vel": ObservationTermCfg(   # critic 전용 (정책 입력에는 없음)
      func=mdp.builtin_sensor, params={"sensor_name": "robot/imu_ang_vel"}),
    "base_lin_vel": ObservationTermCfg(
      func=mdp.builtin_sensor, params={"sensor_name": "robot/imu_lin_vel"}),
    "base_height": ObservationTermCfg(
      func=mdp.foot_height, params={"sensor_name": "base_height"}),
    "foot_height": ObservationTermCfg(func=mdp.foot_height, params={"sensor_name": "foot_height"}),
    "foot_contact": ObservationTermCfg(func=mdp.foot_contact, params={"sensor_name": "feet_contact"}),
    "foot_forces": ObservationTermCfg(
      func=mdp.foot_contact_forces, params={"sensor_name": "feet_contact"}),
    "desired_contact": ObservationTermCfg(
      func=mdp.desired_contact_states, params={"command_name": "behavior"}),
  }
  observations = {
    "actor": ObservationGroupCfg(terms=actor_terms, enable_corruption=True, history_length=30),
    "critic": ObservationGroupCfg(terms=critic_terms, enable_corruption=False),
    # WTW식 추정기의 정답값 (정책 입력 아님): 몸통 선속도 3 + 발 마찰계수 1 (estimator.py)
    "estimator_target": ObservationGroupCfg(terms={
      "base_lin_vel": ObservationTermCfg(
        func=mdp.builtin_sensor, params={"sensor_name": "robot/imu_lin_vel"}),
      "foot_friction": ObservationTermCfg(
        func=mdp.foot_friction, params={"asset_cfg": SceneEntityCfg("robot", geom_names=FOOT_GEOMS)}),
    }, enable_corruption=False),
  }

  ##
  # Actions: 기본 자세 + 0.4 rad * a  -> XL330 Goal Position
  ##
  actions = {
    "joint_pos": JointPositionActionCfg(
      entity_name="robot", actuator_names=(".*",), scale=0.4, use_default_offset=True),
  }

  ##
  # Commands
  ##
  commands: dict[str, CommandTermCfg] = {
    "twist": UniformVelocityCommandCfg(
      entity_name="robot", resampling_time_range=(4.0, 8.0),
      rel_standing_envs=0.1, rel_heading_envs=0.2, heading_command=True,
      heading_control_stiffness=1.0, debug_vis=True,
      ranges=UniformVelocityCommandCfg.Ranges(
        lin_vel_x=(-0.4, 0.4), lin_vel_y=(-0.4, 0.4), ang_vel_z=(-2.0, 2.0),
        heading=(-math.pi, math.pi)),
      viz=UniformVelocityCommandCfg.VizCfg(z_offset=0.12, scale=1.0)),
    # kappa: WTW 0.07은 스윙 50% 기준. 스윙이 주기의 15~45%라 경계를 더 날카롭게
    "behavior": mdp.BehaviorCommandCfg(
      resampling_time_range=(4.0, 8.0), kappa=0.04,
      swing_height_range=(0.015, 0.07),   # 험지 장애물(최대 4 cm)보다 높이 들 수 있게
      body_height_range=(-0.01, 0.025),   # 몸을 높여 허벅지·배가 장애물에 닿지 않게
      # 패턴별 최대 속도는 고정값 대신 커리큘럼으로 찾는다 (WTW gaitwise curriculum)
      speed_curriculum=True,
      pitch_range=(-0.15, 0.15), roll_range=(-0.15, 0.15)),   # 몸통 기울기 명령 (WTW)
  }

  ##
  # Events: 초기화 + domain randomization (실기 전이용)
  ##
  robot_all = SceneEntityCfg("robot", joint_names=(".*",))
  events = {
    "reset_base": EventTermCfg(
      func=mdp.reset_root_state_uniform, mode="reset",
      params={"pose_range": {"x": (-0.3, 0.3), "y": (-0.3, 0.3), "z": (0.005, 0.02),
                             "yaw": (-math.pi, math.pi)},
              "velocity_range": {}}),
    "reset_joints": EventTermCfg(
      func=mdp.reset_joints_by_offset, mode="reset",
      params={"position_range": (-0.1, 0.1), "velocity_range": (0.0, 0.0),
              "asset_cfg": robot_all}),
    "push": EventTermCfg(
      func=mdp.push_by_setting_velocity, mode="interval", interval_range_s=(3.0, 6.0),
      params={"velocity_range": {"x": (-0.15, 0.15), "y": (-0.15, 0.15), "z": (-0.1, 0.1),
                                 "roll": (-0.3, 0.3), "pitch": (-0.3, 0.3),
                                 "yaw": (-0.5, 0.5)}}),
    "foot_friction": EventTermCfg(
      func=dr.geom_friction, mode="startup",
      params={"asset_cfg": SceneEntityCfg("robot", geom_names=FOOT_GEOMS),
              "operation": "abs", "ranges": (0.4, 1.2), "shared_random": True}),
    "base_mass": EventTermCfg(  # 배터리·배선 편차
      func=dr.body_mass, mode="startup",
      params={"asset_cfg": SceneEntityCfg("robot", body_names=(BASE,)),
              "operation": "add", "ranges": (-0.05, 0.15)}),
    "base_com": EventTermCfg(
      func=dr.body_com_offset, mode="startup",
      params={"asset_cfg": SceneEntityCfg("robot", body_names=(BASE,)), "operation": "add",
              "ranges": {0: (-0.01, 0.01), 1: (-0.01, 0.01), 2: (-0.005, 0.005)}}),
    "encoder_bias": EventTermCfg(  # 서보 혼 조립 오차
      func=dr.encoder_bias, mode="startup",
      params={"asset_cfg": SceneEntityCfg("robot"), "bias_range": (-0.02, 0.02)}),
    "servo_gain": EventTermCfg(  # P gain 환산 불확실성(BAM /256 vs e-manual /128) 일부
      func=dr.pd_gains, mode="startup",
      params={"asset_cfg": SceneEntityCfg("robot", actuator_names=(".*",)),
              "kp_range": (0.75, 1.25), "kd_range": (1.0, 1.0), "operation": "scale"}),
    "joint_friction": EventTermCfg(
      func=dr.joint_friction, mode="startup",
      params={"asset_cfg": robot_all, "operation": "scale", "ranges": (0.6, 1.6)}),
    "joint_armature": EventTermCfg(
      func=dr.joint_armature, mode="startup",
      params={"asset_cfg": robot_all, "operation": "scale", "ranges": (0.8, 1.2)}),
  }

  ##
  # Rewards (mjlab은 weight x dt 로 적분)
  ##
  feet = SceneEntityCfg("robot", site_names=FOOT_SITES)
  rewards = {
    # 과제
    "track_lin_vel": RewardTermCfg(
      func=mdp.track_linear_velocity, weight=2.0,
      params={"command_name": "twist", "std": 0.1}),
    "track_ang_vel": RewardTermCfg(
      func=mdp.track_angular_velocity, weight=1.5,
      params={"command_name": "twist", "std": 0.4}),
    # 진행 보상 (2026-11-26, 사용자 승인): 명령 방향으로 조금만 움직여도 보상 (0~1).
    # 정밀 추종(std 0.1)만으로는 처음부터 학습할 때 제자리걸음에 머물렀다 (walk_cap_v2, 실제 속도 0)
    "lin_progress": RewardTermCfg(
      func=mdp.lin_vel_progress, weight=1.5, params={"command_name": "twist", "min_cmd": 0.02}),
    "yaw_progress": RewardTermCfg(
      func=mdp.yaw_rate_progress, weight=1.0, params={"command_name": "twist", "min_cmd": 0.1}),
    # 행동 명령 (WTW)
    "gait_swing_force": RewardTermCfg(
      func=mdp.gait_swing_force, weight=-2.0,
      params={"command_name": "behavior", "sensor_name": "feet_contact", "force_scale": 1.0}),
    "gait_stance_vel": RewardTermCfg(
      func=mdp.gait_stance_velocity, weight=-2.0,
      params={"command_name": "behavior", "asset_cfg": feet,
              # WTW(Go1, σ=10 (m/s)²)를 속도 규모(~1/10)로 환산
              "vel_scale": 0.3}),
    # 발 높이: 궤적 모양은 정하지 않는다. 스윙 1회의 최고 높이만 착지 순간 평가.
    # 높이 = 발의 최저점(패드 5개 중) 기준 - 발바닥 중심 기준은 기울어진 발의 X자 팔 끝
    # (약 2 cm 아래)을 놓친다. 지면 = 발 주변 4.5 cm 최고점. 낮으면 강하게, 높으면 0.1배.
    # (이전 시도: 사인 목표 추종 = 사용 안 함, v9 '움직이는 동안만 높이' = 발을 천천히 옮겨 실패)
    "swing_peak": RewardTermCfg(  # -0.5에서는 최저점이 명령보다 1~1.5 cm 낮았음 (v11)
      func=mdp.swing_peak_clearance, weight=-2.0,
      params={"command_name": "behavior", "contact_sensor_name": "feet_contact",
              "height_sensor_name": "foot_clearance", "height_scale": 0.02,
              "below_weight": 1.0, "above_weight": 0.1,
              "asset_cfg": SceneEntityCfg("robot", site_names=FOOT_SITES, geom_names=FOOT_GEOMS),
              "pad_radii": tuple(p[3] for p in FOOT_PADS) * len(LEG_IDS)}),
    "base_height": RewardTermCfg(
      func=mdp.base_height_tracking, weight=0.5,
      params={"command_name": "behavior", "height_sensor_name": "base_height",
              "nominal_height": NOMINAL_BASE_HEIGHT, "std": 0.015}),
    # 자세·안정
    "orientation_cmd": RewardTermCfg(func=mdp.orientation_tracking_l2, weight=-2.0,
                                     params={"command_name": "behavior"}),
    "lin_vel_z": RewardTermCfg(func=mdp.base_lin_vel_z_l2, weight=-0.5, params={"scale": 0.1}),
    "ang_vel_xy": RewardTermCfg(func=mdp.base_ang_vel_xy_l2, weight=-0.05),
    "pose": RewardTermCfg(
      func=mdp.variable_posture, weight=0.5,
      params={"asset_cfg": robot_all, "command_name": "twist",
              "std_standing": {r"yaw_\d": 0.05, r"(pitch|knee)_\d": 0.1},
              "std_walking": {r"yaw_\d": 0.5, r"(pitch|knee)_\d": 0.6},
              "std_running": {r"yaw_\d": 0.5, r"(pitch|knee)_\d": 0.6},
              "walking_threshold": 0.02, "running_threshold": 1.0}),
    # 부드러움·서보 보호
    "action_rate": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.05),
    "action_acc": RewardTermCfg(func=mdp.action_acc_l2, weight=-0.02),
    # 관절 떨림 방지 (WTW dof_acc, 사용자 지시 2026-11-26): WTW -2.5e-7은 unistar에서 스텝당 ~0.01로 너무 작아 4배
    "joint_acc": RewardTermCfg(func=mdp.joint_acc_l2_policy, weight=-1e-6),
    "joint_vel": RewardTermCfg(func=mdp.joint_vel_l2, weight=-1e-4),
    "torque": RewardTermCfg(
      func=mdp.normalized_torque_l2, weight=-0.5, params={"max_torque": STALL_TORQUE}),
    "joint_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-1.0),
    "joint_speed_excess": RewardTermCfg(func=mdp.joint_speed_excess, weight=-0.5,
                                        params={"soft_limit": 8.0}),
    # 충돌
    "feet_stumble": RewardTermCfg(  # 발이 계단 턱 옆면을 참 (수평 힘 > 2 x 수직 힘)
      func=mdp.feet_stumble, weight=-1.0,
      params={"sensor_name": "feet_contact", "ratio": 2.0, "min_force": 0.2}),
    "leg_ground": RewardTermCfg(
      func=mdp.self_collision_cost, weight=-1.0,
      params={"sensor_name": "leg_ground", "force_threshold": 0.5}),
    "self_collision": RewardTermCfg(
      func=mdp.self_collision_cost, weight=-0.5,
      params={"sensor_name": "self_collision", "force_threshold": 0.2}),
    "terminated": RewardTermCfg(func=mdp.is_terminated, weight=-10.0),
  }

  ##
  # Terminations
  ##
  terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "fell_over": TerminationTermCfg(
      func=mdp.bad_orientation, params={"limit_angle": math.radians(60.0)}),
    "base_contact": TerminationTermCfg(  # 배(몸통)가 땅에 닿으면 실패
      func=mdp.illegal_contact, params={"sensor_name": "base_ground", "force_threshold": 1.0}),
    "out_of_bounds": TerminationTermCfg(func=mdp.out_of_terrain_bounds, time_out=True),
    # 서보 한계는 절대 넘지 않는다 (기준은 아래 커리큘럼이 14 -> 10.8 rad/s로 낮춤)
    "joint_overspeed": TerminationTermCfg(func=mdp.joint_overspeed,
                                          params={"limit": XL330_MAX_SPEED}),
  }

  ##
  # Curriculum
  ##
  curriculum = {
    "terrain_levels": CurriculumTermCfg(  # 추종 품질 기반 (curriculum.py 참고)
      func=mdp.terrain_levels_tracking,
      # 학습 중 점수는 행동 노이즈·외란·DR 때문에 실제 성능보다 낮게 나온다
      # (평지 결정적 실행 ~0.9 vs 학습 중 ~0.55). 기준을 그 분포에 맞춘다.
      params={"reward_name": "track_lin_vel", "up_score": 0.55, "down_score": 0.35}),
    # (속도 범위는 BehaviorCommand의 패턴별 커리큘럼이 정한다)
    "overspeed": CurriculumTermCfg(func=mdp.overspeed_limit_schedule, params=OVERSPEED_SCHEDULE),
  }

  cfg = ManagerBasedRlEnvCfg(
    scene=SceneCfg(
      entities={"robot": get_unistar_robot_cfg()},
      terrain=TerrainEntityCfg(
        terrain_type="generator", terrain_generator=make_terrains_cfg(),
        max_init_terrain_level=3),
      sensors=(feet_contact, leg_ground, base_ground, self_collision, foot_height,
               foot_clearance, base_height),
      num_envs=1,
      extent=1.0,
    ),
    observations=observations,
    actions=actions,
    commands=commands,
    events=events,
    rewards=rewards,
    terminations=terminations,
    curriculum=curriculum,
    viewer=ViewerConfig(
      origin_type=ViewerConfig.OriginType.ASSET_BODY, entity_name="robot", body_name=BASE,
      distance=0.9, elevation=-20.0, azimuth=135.0),
    sim=SimulationCfg(
      nconmax=100,
      njmax=600,
      contact_sensor_maxmatch=200,
      mujoco=MujocoCfg(timestep=0.005, iterations=10, ls_iterations=20,
                       cone="elliptic", impratio=10, ccd_iterations=100),
    ),
    decimation=4,           # 0.005 s x 4 = 50 Hz 정책
    episode_length_s=20.0,
  )

  if not rough:
    assert cfg.scene.terrain is not None
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.curriculum.pop("terrain_levels")
    cfg.terminations.pop("out_of_bounds")

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push")
    cfg.terminations.pop("out_of_bounds", None)
    cfg.curriculum = {}
    if rough and cfg.scene.terrain and cfg.scene.terrain.terrain_generator:
      gen = cfg.scene.terrain.terrain_generator
      gen.curriculum = False
      gen.num_rows = gen.num_cols = 5
      cfg.events["randomize_terrain"] = EventTermCfg(
        func=mdp.randomize_terrain, mode="reset", params={})
    twist = cfg.commands["twist"]
    assert isinstance(twist, UniformVelocityCommandCfg)
    twist.ranges.lin_vel_x = twist.ranges.lin_vel_y = (-0.25, 0.25)
    twist.ranges.ang_vel_z = (-1.0, 1.0)
  return cfg
