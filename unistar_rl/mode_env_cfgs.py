"""Mode 2-b 2족 보행, Mode 3 롤링 (둘 다 평지, 2족으로 선 자세에서 시작).

Unistar-Biped-Flat : 지지 쌍(아래쪽 인접 두 다리)으로 번갈아 걷기. 앞 = 윗면이 보는 방향.
Unistar-Roll-Flat  : 원판이 선 채 바퀴처럼 구르기. 방향 전환은 정책이 찾는다
                     (사용자 예상: 무게중심을 옮겨 원판을 기울여 조향).
공통: 서보 한계(토크 상한 0.52 N·m, 관절 10.8 rad/s 초과 시 실패), 외력 DR(지속 힘 + 순간 밀기).
관측·행동 공간은 걷기·자세 전환 과제와 같다 (모드 one-hot으로 구분).
"""
from __future__ import annotations

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

from unistar_rl import mdp
from unistar_rl.mdp import posture as P
from unistar_rl.posture_env_cfg import unistar_posture_env_cfg
from unistar_rl.walk_env_cfg import OVERSPEED_SCHEDULE
from unistar_rl.robot import (
  FOOT_GEOMS,
  FOOT_PADS,
  FOOT_SITES,
  LEG_IDS,
  STALL_TORQUE,
  XL330_MAX_SPEED,
)

BASE = SceneEntityCfg("robot", body_names=("base_link",))


def _external_force_dr(cfg: ManagerBasedRlEnvCfg, force: float, torque: float, push_v: float) -> None:
  """외력 DR: 무작위 지속 힘(0.05~0.4 s, 1~4 s 간격) + 순간 밀기(속도 변화)."""
  cfg.events["impulse"] = EventTermCfg(
    func=mdp.apply_body_impulse, mode="step",
    params={"force_range": (-force, force), "torque_range": (-torque, torque),
            "duration_s": (0.05, 0.4), "cooldown_s": (1.0, 4.0), "asset_cfg": BASE})
  cfg.events["push"] = EventTermCfg(
    func=mdp.push_by_setting_velocity, mode="interval", interval_range_s=(3.0, 6.0),
    params={"velocity_range": {"x": (-push_v, push_v), "y": (-push_v, push_v), "z": (-0.05, 0.05),
                               "roll": (-0.4, 0.4), "pitch": (-0.4, 0.4), "yaw": (-0.5, 0.5)}})


def _common_penalties() -> dict[str, RewardTermCfg]:
  return {
    "action_rate": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.05),
    "action_acc": RewardTermCfg(func=mdp.action_acc_l2, weight=-0.02),
    "joint_acc": RewardTermCfg(func=mdp.joint_acc_l2_policy, weight=-1e-6),   # 관절 떨림 방지 (WTW dof_acc)
    "joint_vel": RewardTermCfg(func=mdp.joint_vel_l2, weight=-1e-4),
    "torque": RewardTermCfg(func=mdp.normalized_torque_l2, weight=-0.3,
                            params={"max_torque": STALL_TORQUE}),
    "joint_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-1.0),
    "joint_speed_excess": RewardTermCfg(func=P.joint_speed_excess, weight=-0.5,
                                        params={"soft_limit": 8.0}),
    "leg_ground": RewardTermCfg(func=mdp.self_collision_cost, weight=-0.5,
                                params={"sensor_name": "leg_ground", "force_threshold": 0.5}),
    "self_collision": RewardTermCfg(func=mdp.self_collision_cost, weight=-0.5,
                                    params={"sensor_name": "self_collision", "force_threshold": 0.2}),
    "terminated": RewardTermCfg(func=mdp.is_terminated, weight=-10.0),
  }


def _common_terminations() -> dict[str, TerminationTermCfg]:
  return {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "base_contact": TerminationTermCfg(func=mdp.illegal_contact,
                                       params={"sensor_name": "base_ground", "force_threshold": 1.0}),
    "upside_down": TerminationTermCfg(func=P.upside_down, params={"threshold": 0.7}),
    "joint_overspeed": TerminationTermCfg(func=P.joint_overspeed, params={"limit": XL330_MAX_SPEED}),
  }


def unistar_biped_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unistar_posture_env_cfg(play=False)
  cfg.commands["twist"] = UniformVelocityCommandCfg(
    entity_name="robot", resampling_time_range=(4.0, 8.0), rel_standing_envs=0.2,
    heading_command=False, debug_vis=False,
    ranges=UniformVelocityCommandCfg.Ranges(lin_vel_x=(-0.1, 0.1), lin_vel_y=(-0.05, 0.05),
                                            ang_vel_z=(-0.5, 0.5)))
  cfg.commands["behavior"] = mdp.BehaviorCommandCfg(
    resampling_time_range=(4.0, 8.0), mode_probs={"biped": 1.0}, kappa=0.04,
    swing_height_range=(0.015, 0.035))
  cfg.events["reset_posture"].params["biped_prob"] = 1.0
  _external_force_dr(cfg, force=1.5, torque=0.03, push_v=0.15)
  # 단계적 학습 (사용자 지시): 제자리 서기 -> 걷기 -> 외란. 진행도는 생존 시간으로 자동 조정.
  # 시작 값은 서기 100%, 외란 0 (커리큘럼이 첫 리셋 때 덮어쓴다)
  cfg.commands["twist"].rel_standing_envs = 1.0
  cfg.curriculum["biped_progress"] = CurriculumTermCfg(
    func=P.biped_progress_curriculum,
    params={"lin_x": 0.1, "lin_y": 0.05, "ang_z": 0.5, "standing_min": 0.2,
            "force": 1.5, "torque": 0.03, "push_v": 0.15})

  feet = SceneEntityCfg("robot", site_names=FOOT_SITES)
  cfg.rewards = {
    "track_lin_vel": RewardTermCfg(func=P.track_lin_vel_biped, weight=2.0,
                                   params={"command_name": "twist", "std": 0.1}),
    "track_yaw": RewardTermCfg(func=P.track_yaw_rate_world, weight=1.0,
                               params={"command_name": "twist", "std": 0.3}),
    "orientation": RewardTermCfg(func=P.posture_orientation, weight=1.0,
                                 params={"command_name": "behavior", "std": 0.5}),
    "height": RewardTermCfg(func=P.posture_height, weight=0.5, params={"command_name": "behavior"}),
    # 두 발바닥 전체로 딛기 (사용자 정의) + 세 번째 발 짚기 벌점
    "sole_flat": RewardTermCfg(func=P.support_sole_flat, weight=1.0,
                               params={"command_name": "behavior", "sensor_name": "feet_contact",
                                       "asset_cfg": SceneEntityCfg("robot", site_names=FOOT_SITES)}),
    "third_foot": RewardTermCfg(func=P.non_support_contact, weight=-1.0,
                                params={"command_name": "behavior", "sensor_name": "feet_contact"}),
    # 딛고 있는 다리는 쫙 펴기 (무릎 0), 드는 다리는 자유 (사용자 결정, 2026-11-25)
    "stance_straight": RewardTermCfg(func=P.stance_knee_straight, weight=2.0,
                                     params={"command_name": "behavior", "std": 0.2}),
    # 지지 쌍 번갈아 딛기 (WTW 접촉 스케줄), 나머지 다리는 땅에 닿으면 벌점
    "gait_swing_force": RewardTermCfg(func=mdp.gait_swing_force, weight=-1.0,
                                      params={"command_name": "behavior", "sensor_name": "feet_contact",
                                              "force_scale": 1.0}),
    "gait_stance_vel": RewardTermCfg(func=mdp.gait_stance_velocity, weight=-1.0,
                                     params={"command_name": "behavior", "vel_scale": 0.3,
                                             "asset_cfg": feet}),
    "swing_peak": RewardTermCfg(
      func=mdp.swing_peak_clearance, weight=-1.0,
      params={"command_name": "behavior", "contact_sensor_name": "feet_contact",
              "height_sensor_name": "foot_clearance", "height_scale": 0.02,
              "below_weight": 1.0, "above_weight": 0.1,
              "asset_cfg": SceneEntityCfg("robot", site_names=FOOT_SITES, geom_names=FOOT_GEOMS),
              "pad_radii": tuple(p[3] for p in FOOT_PADS) * len(LEG_IDS)}),
    **_common_penalties(),
  }
  cfg.terminations = {
    **_common_terminations(),
    "fallen": TerminationTermCfg(func=P.biped_fallen, params={"max_err": 0.7}),
  }
  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    for k in ("push", "impulse"):
      cfg.events.pop(k, None)
  return cfg


def unistar_roll_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unistar_posture_env_cfg(play=False)
  # 굴러가는 명령 |vx| 0.4 m/s 이상(앞/뒤 반반) + 정지 명령 25% (출발·정지도 학습, 사용자 결정 2026-11-25).
  # 처음 범위 0.4~0.6 m/s -> 커리큘럼이 상한을 1.0 m/s까지 늘린다.
  # rolling_start_prob: 굴러가는 상태로 시작하는 학습 보조. 커리큘럼이 0.7 -> 0 으로 줄인다.
  cfg.commands["twist"] = P.RollVelocityCommandCfg(
    entity_name="robot", resampling_time_range=(4.0, 8.0), rel_standing_envs=0.25,
    heading_command=False, debug_vis=False, min_speed=0.4, rolling_start_prob=0.7,
    ranges=UniformVelocityCommandCfg.Ranges(lin_vel_x=(-0.6, 0.6), lin_vel_y=(0.0, 0.0),
                                            ang_vel_z=(-0.5, 0.5)))
  cfg.commands["behavior"] = mdp.BehaviorCommandCfg(
    resampling_time_range=(4.0, 8.0), mode_probs={"roll": 1.0})
  cfg.events["reset_posture"].params.update(biped_prob=1.0, roll_pose=True)
  _external_force_dr(cfg, force=1.5, torque=0.03, push_v=0.15)
  # 단계적 학습 (사용자 지시, 2026-11-25): 외란 0에서 시작, 버티는 시간(+ 진행 속도 추종)에 따라
  # 속도 범위 ±0.3 -> ±1.0 m/s, 그다음 외란을 단계적으로. 외란 초기값 0은 커리큘럼이 첫 리셋 때 넣는다.
  # (이전: iteration 수로 고정된 속도 단계 + 처음부터 최대 외란 -> 평균 1.5 s 만에 옆으로 쓰러짐)
  cfg.curriculum = {
    "roll_progress": CurriculumTermCfg(
      func=P.roll_progress_curriculum,
      params={"lin_x_start": 0.6, "lin_x_end": 1.0, "ang_z_start": 0.5, "ang_z_end": 0.8,
              "rolling_start_init": 0.7,
              "force": 1.5, "torque": 0.03, "push_v": 0.15, "track_min": 0.5}),
    "overspeed": CurriculumTermCfg(func=mdp.overspeed_limit_schedule, params=OVERSPEED_SCHEDULE)}
  cfg.rewards = {
    "track_lin_vel": RewardTermCfg(func=P.track_lin_vel_roll, weight=3.0,
                                   params={"command_name": "twist", "std": 0.15}),
    # 멈춘 채 버티지 않고 실제로 구르게 하는 진행 보상 + 다리 편 자세 (사용자 구상, 2026-11-25)
    "progress": RewardTermCfg(func=P.roll_progress, weight=2.0, params={"command_name": "twist"}),
    "leg_straight": RewardTermCfg(func=P.roll_leg_straight, weight=0.5, params={"std": 0.5}),
    "track_yaw": RewardTermCfg(func=P.track_yaw_rate_world, weight=1.0,
                               params={"command_name": "twist", "std": 0.3}),
    # 방향 전환 진행 보상 (2026-11-26, 사용자 승인): 명령 방향으로 조금만 돌아도 보상 (0~1, 월드 수직축).
    # track_yaw(std 0.3)만으로는 학습 중 보상 ~0.04로 신호가 없어 명령과 무관하게 -0.2 rad/s로 돌았다
    "yaw_progress": RewardTermCfg(func=mdp.yaw_rate_progress, weight=1.0,
                                  params={"command_name": "twist", "min_cmd": 0.1, "world": True}),
    "upright": RewardTermCfg(func=P.roll_upright, weight=1.0, params={"std": 0.4}),
    "height": RewardTermCfg(func=P.min_height, weight=0.5, params={"target": 0.17}),
    **_common_penalties(),
  }
  cfg.rewards["action_rate"].weight = -0.02   # 구르려면 빠른 다리 동작이 필요
  cfg.rewards["action_acc"].weight = -0.01
  cfg.rewards["joint_acc"].weight = -5e-7     # 다리마다 미는 동작은 빨라야 하므로 절반
  cfg.terminations = {
    **_common_terminations(),
    "fallen": TerminationTermCfg(func=P.roll_fallen, params={"max_axis_z": 0.85}),
  }
  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.curriculum = {}
    cfg.commands["twist"].rolling_start_prob = 0.0   # 재생·평가는 항상 선 자세에서 출발
    for k in ("push", "impulse"):
      cfg.events.pop(k, None)
  return cfg
