"""Mode 2-b 2족 보행, Mode 3 롤링 (둘 다 평지, 2족으로 선 자세에서 시작).

Unistar-Biped-Flat : 지지 쌍(아래쪽 인접 두 다리)으로 번갈아 걷기. 앞 = 윗면이 보는 방향.
Unistar-Roll-Flat  : 원판이 선 채 바퀴처럼 구르기. 방향 전환은 정책이 찾는다
                     (사용자 예상: 무게중심을 옮겨 원판을 기울여 조향).
공통: 서보 한계(토크 상한 0.52 N·m, 관절 10.8 rad/s 초과 시 실패), 외력 DR(지속 힘 + 순간 밀기).
관측·행동 공간은 걷기·자세 전환 과제와 같다 (모드 one-hot으로 구분).
"""
from __future__ import annotations

import os
from pathlib import Path

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

from unistar_rl import mdp
from unistar_rl.mdp import posture as P
from unistar_rl.posture_env_cfg import unistar_posture_env_cfg
from unistar_rl.walk_env_cfg import OVERSPEED_SCHEDULE, protect_ramp
from unistar_rl.robot import (
  FOOT_GEOMS,
  FOOT_PADS,
  FOOT_SITES,
  LEG_IDS,
  STALL_TORQUE,
  XL330_MAX_SPEED,
  XL330_TORQUE_LIMIT,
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


PROTECT = {"torque_excess": -2.0, "motor_over_limit": -20.0}


def _common_penalties() -> dict[str, RewardTermCfg]:
  return {
    "action_rate": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.05),
    "action_acc": RewardTermCfg(func=mdp.action_acc_l2, weight=-0.02),
    "joint_acc": RewardTermCfg(func=mdp.joint_acc_l2_policy, weight=-1e-6),   # 관절 떨림 방지 (WTW dof_acc)
    "joint_vel": RewardTermCfg(func=mdp.joint_vel_l2, weight=-1e-4),
    "torque": RewardTermCfg(func=mdp.normalized_torque_l2, weight=-0.3,
                            params={"max_torque": STALL_TORQUE}),
    # 서보 보호 (2026-11-28): 2족 걷기가 한 관절을 0.5 N·m RMS로, 롤링 대기가 yaw를 0.52 N·m로 계속 버텼다.
    # 가중치는 protect_ramp가 25% -> 100%로 올린다 (PROTECT 상수와 같게).
    "torque_excess": RewardTermCfg(func=mdp.torque_excess, weight=PROTECT["torque_excess"],
                                   params={"max_torque": STALL_TORQUE, "threshold": 0.4}),
    "motor_over_limit": RewardTermCfg(func=mdp.motor_torque_over_limit, weight=PROTECT["motor_over_limit"],
                                      params={"limit": XL330_TORQUE_LIMIT}),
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
  cfg.events["reset_posture"].params["roll_pose_prob"] = 0.0   # 자세 정책 전용 (롤링 자세 시작)
  # 공중 다리 3개 무작위 시작 (v5, 2026-11-27): 자세 전환 정책에서 넘겨받을 때를 대비
  cfg.events["reset_posture"].params["free_leg_noise"] = 1.2
  # 자세 정책이 일어선 순간의 실제 상태에서 시작 (v7, 2026-11-28): 넘겨받은 뒤 0.3 s 만에 넘어지는 문제.
  # 파일이 있을 때만 (rl/collect_handoff_states.py로 만든다)
  _ho = Path(__file__).resolve().parent / "data" / "handoff_states.pt"
  if _ho.exists():
    cfg.events["reset_posture"].params.update(handoff_prob=0.5, handoff_file=str(_ho))
  cfg.events.pop("stand_assist", None)          # 자세 전환 전용 (외란 힘과 같은 몸통 외력을 덮어쓴다)
  cfg.curriculum.pop("stand_assist", None)
  _external_force_dr(cfg, force=1.5, torque=0.03, push_v=0.15)
  # 단계적 학습 (사용자 지시): 제자리 서기 -> 제자리 걸음(F) -> 걷기 -> 외란. 진행도는 생존 시간으로 자동 조정.
  # 생존 기준 0.6/0.4 (G, 2026-11-26). 시작 값은 서기 100%, 외란 0 (커리큘럼이 첫 리셋 때 덮어쓴다)
  cfg.commands["twist"].rel_standing_envs = 1.0
  # N2 (2026-11-27): 진행도는 생존 + 발 들기 스케줄 준수(스윙 구간에 실제로 뗀 비율 > 0.7)로만 올린다.
  # 처음부터 30%는 제자리 걸음 명령 (서기만 하던 정책이 발 들기를 바로 연습).
  cfg.curriculum.update(protect_ramp(PROTECT))   # 자세 과제의 약한 가중치(-0.5)를 2족 값으로 덮는다
  cfg.curriculum["biped_progress"] = CurriculumTermCfg(
    func=P.biped_progress_curriculum,
    params={"lin_x": 0.1, "lin_y": 0.05, "ang_z": 0.5, "standing_min": 0.2, "step_max": 0.7,
            "force": 1.5, "torque": 0.03, "push_v": 0.15, "up": 0.6, "down": 0.4,
            "step_min": 0.5, "comp_up": 0.6, "comp_down": 0.3,
            "freq_easy": (1.0, 1.75), "freq_full": (1.5, 2.5),
            # 이어 학습 시작 진행도 (환경변수, 기본 0)
            "p_init": float(os.environ.get("UNISTAR_BIPED_P_INIT", "0")),
            "p_resume": 0.85})   # 이어 학습하면 진행도 0.85에서 (v1·v2 최종 0.85~0.87)

  feet = SceneEntityCfg("robot", site_names=FOOT_SITES)
  cfg.rewards = {
    "track_lin_vel": RewardTermCfg(func=P.track_lin_vel_biped, weight=2.0,
                                   params={"command_name": "twist", "std": 0.1}),
    # 회전 (v5, 2026-11-28): weight 1·std 0.3 하나로는 제자리 회전 0.5 명령에 0.01 rad/s (v4).
    # 걷기·롤링 K와 같게 좁은 + 넓은 커널 + 회전 진행 보상 (월드 수직축)
    "track_yaw": RewardTermCfg(func=P.track_yaw_rate_world, weight=2.0,
                               params={"command_name": "twist", "std": 0.3}),
    "track_yaw_wide": RewardTermCfg(func=P.track_yaw_rate_world, weight=1.0,
                                    params={"command_name": "twist", "std": 0.6}),
    "yaw_progress": RewardTermCfg(func=mdp.yaw_rate_progress, weight=1.0,
                                  params={"command_name": "twist", "min_cmd": 0.1, "world": True}),
    # 진행 보상 (N2): 명령(<= 0.1 m/s)이 작아 정밀 추종만으로는 서 있어도 보상 대부분을 받는다
    "lin_progress": RewardTermCfg(func=P.biped_lin_progress, weight=1.0, params={"command_name": "twist"}),
    "orientation": RewardTermCfg(func=P.posture_orientation, weight=1.0,
                                 params={"command_name": "behavior", "std": 0.5}),
    "height": RewardTermCfg(func=P.posture_height, weight=0.5, params={"command_name": "behavior"}),
    # 두 발바닥 전체로 딛기 (사용자 정의) + 세 번째 발 짚기 벌점
    # 접촉 스케줄의 지지 구간인 발만 센다 (N2): 스윙 구간에 발을 들어도 손해가 없게
    "sole_flat": RewardTermCfg(func=P.support_sole_flat, weight=1.0,
                               params={"command_name": "behavior", "sensor_name": "feet_contact",
                                       "asset_cfg": SceneEntityCfg("robot", site_names=FOOT_SITES),
                                       "schedule_aware": True}),
    # 접촉 스케줄 일치 양의 보상 (N2): 스윙 구간에 떼고 지지 구간에 디디면 1. 제자리 걸음 명령에 서 있기만
    # 하면 0.6~0.7 -> 초당 1.5~2.0 손해 (+ gait_swing_force 0.5). 서기 명령에서는 두 발 딛기 = 1.
    "swing_unloaded": RewardTermCfg(func=P.biped_swing_unloaded, weight=5.0,
                                    params={"command_name": "behavior", "sensor_name": "feet_contact"}),
    # 발 들기 명령 중 스케줄 위반 벌점 (N2 v3): 양의 보상만으로는 넘어질 위험 때문에 다시 서 있기로 수렴했다.
    # 서 있기 -15 x 0.35 = -5.25/s, 스케줄대로 -0.9/s. 서 있는 상태의 가치를 낮춰 발 들기 시도가 손해가 아니게.
    "gait_violation": RewardTermCfg(func=P.biped_gait_violation, weight=-15.0,
                                    params={"command_name": "behavior", "sensor_name": "feet_contact"}),
    # 관절 과속 종료는 따로 크게 (N2 v4): 공통 terminated -10은 weight x dt라 1회 -0.2뿐이다. v3에서 발 들기 명령 중
    # 과속 종료가 0.9 -> 4.2로 늘며 행동 std가 커졌다 (자세 v4의 '일부러 과속시켜 끝내기'와 같은 양상).
    # -500 -> 1회 -10. 넘어짐 종료는 그대로 둔다 (발 들기 시도를 너무 겁내지 않게).
    "overspeed_term": RewardTermCfg(func=P.terminated_by, weight=-500.0, params={"term_name": "joint_overspeed"}),
    "third_foot": RewardTermCfg(func=P.non_support_contact, weight=-1.0,
                                params={"command_name": "behavior", "sensor_name": "feet_contact"}),
    # 딛고 있는 다리는 쫙 펴기 (무릎 0), 드는 다리는 자유 (사용자 결정, 2026-11-25)
    "stance_straight": RewardTermCfg(func=P.stance_knee_straight, weight=2.0,
                                     params={"command_name": "behavior", "std": 0.2}),
    # 지지 쌍 번갈아 딛기 (WTW 접촉 스케줄), 나머지 다리는 땅에 닿으면 벌점
    # 다리 5개 평균이라 실제로는 지지 쌍 2개분: -1에서는 서 있어도 초당 0.16뿐이었다 -> -3 (N2)
    "gait_swing_force": RewardTermCfg(func=mdp.gait_swing_force, weight=-3.0,
                                      params={"command_name": "behavior", "sensor_name": "feet_contact",
                                              "force_scale": 1.0}),
    "gait_stance_vel": RewardTermCfg(func=mdp.gait_stance_velocity, weight=-1.0,
                                     params={"command_name": "behavior", "vel_scale": 0.3,
                                             "asset_cfg": feet}),
    # 발 높이 (착지 때 스윙 최고 높이 vs 명령): -1/2 cm에서는 1 mm만 떼도 보상을 다 받아 0.4~0.5 cm만 들었다
    # (명령 평균 1 cm) -> -10, 1 cm 기준. 1 cm 모자라면 착지당 -0.2 (초당 약 -0.8)
    "swing_peak": RewardTermCfg(
      func=mdp.swing_peak_clearance, weight=-10.0,
      params={"command_name": "behavior", "contact_sensor_name": "feet_contact",
              "height_sensor_name": "foot_clearance", "height_scale": 0.01,
              "below_weight": 1.0, "above_weight": 0.1,
              "asset_cfg": SceneEntityCfg("robot", site_names=FOOT_SITES, geom_names=FOOT_GEOMS),
              "pad_radii": tuple(p[3] for p in FOOT_PADS) * len(LEG_IDS)}),
    **_common_penalties(),
  }
  cfg.terminations = {
    **_common_terminations(),
    "fallen": TerminationTermCfg(func=P.biped_fallen, params={"max_err": 0.7}),
  }
  # 추정기 정답값에 월드 수직축 회전 속도 (N2, 롤링과 같음): 한 발 지지에서 도는 것을 알 수 있게.
  # 자이로는 정책 입력이 아니다. 기존 체크포인트는 rl/expand_estimator.py로 출력 1개를 늘려 이어 학습.
  cfg.observations["estimator_target"].terms["base_yaw_rate"] = ObservationTermCfg(
    func=mdp.base_yaw_rate, params={"world": True})
  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    for k in ("push", "impulse"):
      cfg.events.pop(k, None)
  return cfg


ROLL_GROUND_HEIGHT = P.ROLL_GROUND_HEIGHT   # ROLL_POSE로 원판을 세워 땅에 선 몸통 높이 [m]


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
  cfg.events["reset_posture"].params.update(biped_prob=1.0, roll_pose=True, roll_pose_prob=0.0)
  # 출발 상태 (v3, 2026-11-28): 떨어뜨리기(0.23 m, 3.5 cm 낙하)만 배워서 땅에 선 정지 상태(실기 진입)에서
  # 5/8 넘어졌다 (deploy sim2sim roll_settled). 절반은 땅에 선 채(ROLL_POSE 몸통 높이 0.195 m + 2~6 mm, 속도 0),
  # 그리고 자세 정책이 일어선 직후 상태(2족 자세, 일어서기 -> 롤링 진입) 25%.
  cfg.events["reset_posture"].params.update(ground_prob=0.5, ground_height=ROLL_GROUND_HEIGHT)
  _ho = Path(__file__).resolve().parent / "data" / "handoff_states.pt"
  if _ho.exists():
    cfg.events["reset_posture"].params.update(handoff_prob=0.25, handoff_file=str(_ho))
  cfg.events.pop("stand_assist", None)          # 자세 전환 전용
  _external_force_dr(cfg, force=1.5, torque=0.03, push_v=0.15)
  # 단계적 학습 (사용자 지시, 2026-11-25): 외란 0에서 시작, 버티는 시간(+ 진행 속도 추종)에 따라
  # 속도 범위 ±0.3 -> ±1.0 m/s, 그다음 외란을 단계적으로. 외란 초기값 0은 커리큘럼이 첫 리셋 때 넣는다.
  # (이전: iteration 수로 고정된 속도 단계 + 처음부터 최대 외란 -> 평균 1.5 s 만에 옆으로 쓰러짐)
  cfg.curriculum = {
    "roll_progress": CurriculumTermCfg(
      func=P.roll_progress_curriculum,
      params={"lin_x_start": 0.6, "lin_x_end": 1.0, "ang_z_start": 0.5, "ang_z_end": 0.8,
              "rolling_start_init": 0.7,
              "force": 1.5, "torque": 0.03, "push_v": 0.15, "track_min": 0.5,
              "p_resume": 0.9}),   # 이어 학습하면 진행도 0.9에서 (매번 0부터 다시 오르던 문제)
    "overspeed": CurriculumTermCfg(func=mdp.overspeed_limit_schedule, params=OVERSPEED_SCHEDULE),
    **protect_ramp(PROTECT)}
  cfg.rewards = {
    "track_lin_vel": RewardTermCfg(func=P.track_lin_vel_roll, weight=3.0,
                                   params={"command_name": "twist", "std": 0.15}),
    # 멈춘 채 버티지 않고 실제로 구르게 하는 진행 보상 + 다리 편 자세 (사용자 구상, 2026-11-25)
    "progress": RewardTermCfg(func=P.roll_progress, weight=2.0, params={"command_name": "twist"}),
    "leg_straight": RewardTermCfg(func=P.roll_leg_straight, weight=0.5, params={"std": 0.5}),
    # K (2026-11-27): 0.22 rad/s 치우침의 손해가 초당 0.42뿐이었다. 좁은 std 0.2 x 2.0 + 넓은 std 0.6 x 1.5
    # (좁은 항 하나만 쓰면 좌회전 오차 ~0.56 rad/s에서 기울기가 거의 0)
    "track_yaw": RewardTermCfg(func=P.track_yaw_rate_world, weight=2.0,
                               params={"command_name": "twist", "std": 0.2}),
    "track_yaw_wide": RewardTermCfg(func=P.track_yaw_rate_world, weight=1.5,
                                    params={"command_name": "twist", "std": 0.6}),
    # 방향 전환 진행 보상 (2026-11-26, 사용자 승인): 명령 방향으로 조금만 돌아도 보상 (0~1, 월드 수직축).
    # track_yaw(std 0.3)만으로는 학습 중 보상 ~0.04로 신호가 없어 명령과 무관하게 -0.2 rad/s로 돌았다
    "yaw_progress": RewardTermCfg(func=mdp.yaw_rate_progress, weight=1.0,
                                  params={"command_name": "twist", "min_cmd": 0.1, "world": True}),
    "upright": RewardTermCfg(func=P.roll_upright, weight=1.0, params={"std": 0.4}),
    "height": RewardTermCfg(func=P.min_height, weight=0.5, params={"target": 0.17}),
    **_common_penalties(),
  }
  # 추정기 정답값에 월드 수직축 회전 속도 추가 (J, 2026-11-27): 앞으로 구를 때 -0.3 rad/s로 돌고 좌회전을 못 했다
  cfg.observations["estimator_target"].terms["base_yaw_rate"] = ObservationTermCfg(
    func=mdp.base_yaw_rate, params={"world": True})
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
