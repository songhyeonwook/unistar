"""Mode 2-a: 자세 전환 (5족 엎드림 <-> 2족 서기), 평지 전용.

Unistar-Posture-Flat
  - 모드 명령(walk = 5족, biped = 2족)이 5~10초마다 바뀐다 -> 일어나기·눕기를 둘 다 학습.
  - 리셋 시 30%는 2족 자세에서 시작 (눕기를 처음부터 연습).
  - 관측·행동 공간은 걷기 과제와 같다 (나중에 하나의 정책으로 합치기 위해).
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
from unistar_rl.robot import FOOT_SITES, JOINT_TARGET_CLIP, STALL_TORQUE, XL330_MAX_SPEED, XL330_TORQUE_LIMIT
from unistar_rl.walk_env_cfg import OVERSPEED_SCHEDULE, protect_ramp, unistar_walk_env_cfg


def unistar_posture_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = unistar_walk_env_cfg(play=False, rough=False)   # 평지, 걷기와 같은 관측·행동

  # ---- 명령: 이동 없음, 모드만 바뀜
  cfg.commands["twist"] = UniformVelocityCommandCfg(
    entity_name="robot", resampling_time_range=(1e6, 1e6), rel_standing_envs=1.0,
    heading_command=False, debug_vis=False,
    ranges=UniformVelocityCommandCfg.Ranges(lin_vel_x=(0.0, 0.0), lin_vel_y=(0.0, 0.0),
                                            ang_vel_z=(0.0, 0.0)))
  cfg.commands["behavior"] = mdp.BehaviorCommandCfg(
    resampling_time_range=(5.0, 10.0), mode_probs={"walk": 0.5, "biped": 0.5})
  # 역순 커리큘럼 (2026-11-26): 처음엔 일부를 반쯤 일어선 자세에서 시작, 잘 서면 시작 자세를 낮춘다
  cfg.curriculum = {"overspeed": CurriculumTermCfg(func=mdp.overspeed_limit_schedule,
                                                   params=OVERSPEED_SCHEDULE),
                    # 도달 기준 (v6, 2026-11-27): 유지율은 거의 0이라 s_min이 0.8에서 움직이지 않았다
                    "start_pose": CurriculumTermCfg(func=P.posture_start_curriculum,
                                                    params={"mid_prob": 0.5, "s_min_start": 0.8,
                                                            "metric": "reach"})}
  # (보조 힘 HoST식 v6·v7은 유지율이 오르지 않아 뺐다. 자세 v8은 일어서기 성공 종료 + 2족 정책 넘겨주기)

  # ---- 행동: 모드별 기본 자세 기준 (2족 자세 유지에 큰 행동값이 필요 없게)
  cfg.actions["joint_pos"] = P.ModeJointPositionActionCfg(
    entity_name="robot", actuator_names=(".*",), scale=0.4, use_default_offset=True,
    command_name="behavior", target_clip=JOINT_TARGET_CLIP)

  # ---- 리셋: 30%는 2족 자세에서 시작, 나머지 5족 시작 중 일부는 중간 자세 (커리큘럼이 조정)
  for k in ("reset_base", "reset_joints"):
    cfg.events.pop(k, None)
  cfg.events["reset_posture"] = EventTermCfg(
    func=P.reset_posture, mode="reset",
    # biped_prob 0.3 -> 0.4, 그중 1/3은 롤링 자세로 땅에 선 채 (자세 v2, 2026-11-28): 롤링을 멈춘 뒤 눕기(뒤집힘 62%)·2족 서기
    params={"biped_prob": 0.4, "roll_pose_prob": 1.0 / 3.0, "mid_prob": 0.5, "mid_range": (0.8, 1.0)})
  cfg.events["push"] = EventTermCfg(
    func=mdp.push_by_setting_velocity, mode="interval", interval_range_s=(5.0, 10.0),
    params={"velocity_range": {"x": (-0.08, 0.08), "y": (-0.08, 0.08),
                               "roll": (-0.2, 0.2), "pitch": (-0.2, 0.2), "yaw": (-0.3, 0.3)}})

  # ---- 보상
  robot_all = SceneEntityCfg("robot", joint_names=(".*",))
  cfg.rewards = {
    # 목표 자세
    # 2족 방향 보상은 몸통 높이 0.09 -> 0.21 m 에 비례 (바닥에 댄 채 원판만 세우면 0, 사용자 결정 2026-11-26)
    "orientation": RewardTermCfg(func=P.posture_orientation, weight=3.0,
                                 params={"command_name": "behavior", "std": 1.0,
                                         "biped_height_gate": (0.09, P.BIPED_HEIGHT)}),
    "height": RewardTermCfg(func=P.posture_height, weight=1.5, params={"command_name": "behavior"}),
    "foot_contact": RewardTermCfg(func=P.posture_foot_contact, weight=1.0,
                                  params={"command_name": "behavior", "sensor_name": "feet_contact"}),
    # 성공(2족) = 다리 쫙 펴고 + 두 발바닥 평평 + 높이 0.19 m 이상 + 다른 발은 떠 있음
    "success": RewardTermCfg(func=P.posture_success, weight=2.0,
                             params={"command_name": "behavior", "sensor_name": "feet_contact"}),
    # 사용자 정의 (2026-11-25): 다리를 쫙 펴고 두 발바닥 전체로 딛고 일어난다 + 세 번째 발 짚기 벌점
    "leg_straight": RewardTermCfg(func=P.support_leg_straight, weight=2.0,
                                  params={"command_name": "behavior", "std": 0.25, "gate_std": 0.5}),
    # 넓은 폭 (v10, 2026-11-27): std 0.25 하나는 무릎을 1.4 rad 굽힌 자세(옛 일어나기 정책)에서 값·기울기가 ~0이라
    # 펴는 방향을 알려주지 못했다 (v9: leg_straight 0.003). std 0.8: 1.4 rad 0.05, 0.7 rad 0.47, 0.3 rad 0.87
    "leg_straight_wide": RewardTermCfg(func=P.support_leg_straight, weight=2.0,
                                       params={"command_name": "behavior", "std": 0.8, "gate_std": 0.5}),
    # 서 있을 때 공중 다리 정리 (v12): 넘겨주기 전에 기본 자세 쪽으로
    "free_leg_pose": RewardTermCfg(func=P.biped_free_leg_pose, weight=1.5,
                                   params={"command_name": "behavior", "std": 0.8}),
    "sole_flat": RewardTermCfg(func=P.support_sole_flat, weight=1.5,
                               params={"command_name": "behavior", "sensor_name": "feet_contact",
                                       "asset_cfg": SceneEntityCfg("robot", site_names=FOOT_SITES)}),
    # 세 번째 발 벌점은 거의 다 일어섰을 때만 (높이 > 0.17 m, 2족 방향 오차 < 0.5 ~ 29°)
    "third_foot": RewardTermCfg(func=P.non_support_contact, weight=-2.0,
                                params={"command_name": "behavior", "sensor_name": "feet_contact",
                                        "min_height": 0.17, "max_ori_err": 0.5}),
    # 다리 접고 엎드린 채 가만히 있기 벌점 (사용자 지시 2026-11-26): 2족 명령 1 s 뒤에도 낮으면
    # -1에서는 누워 있어도 초당 +1.0이라 뒤로 눕는 쪽을 택했다 -> -3 (I, 2026-11-26)
    "not_rising": RewardTermCfg(func=P.biped_not_rising, weight=-3.0,
                                params={"command_name": "behavior", "grace_s": 1.0}),
    "joint_pose": RewardTermCfg(func=P.posture_joint_pose, weight=0.5,
                                params={"command_name": "behavior", "std": 0.5}),
    # 안정·부드러움·서보 보호
    "lin_vel_xy": RewardTermCfg(func=P.base_lin_vel_xy_l2, weight=-2.0),
    "action_rate": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.05),
    "action_acc": RewardTermCfg(func=mdp.action_acc_l2, weight=-0.02),
    "joint_acc": RewardTermCfg(func=mdp.joint_acc_l2_policy, weight=-1e-6),   # 관절 떨림 방지 (WTW dof_acc)
    "joint_vel": RewardTermCfg(func=mdp.joint_vel_l2, weight=-1e-4),
    "torque": RewardTermCfg(func=mdp.normalized_torque_l2, weight=-0.5,
                            params={"max_torque": STALL_TORQUE}),
    # 서보 보호 (2026-11-28): 일어서기는 짧게 큰 토크가 필요하므로 지속 토크 벌점은 약하게 (microduck:
    # 버팀 벌점 x3이 일어서기를 '튕겨 오르기'로 만들었다). 0.52 N·m 초과(제동 포함)는 걷기와 같게.
    "torque_excess": RewardTermCfg(func=mdp.torque_excess, weight=-0.5,
                                   params={"max_torque": STALL_TORQUE, "threshold": 0.4}),
    "motor_over_limit": RewardTermCfg(func=mdp.motor_torque_over_limit, weight=-20.0,
                                      params={"limit": XL330_TORQUE_LIMIT}),
    "joint_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-1.0),
    # 충돌: 몸통이 땅에 닿으면 큰 벌점, 다리 몸체는 약하게
    "base_ground": RewardTermCfg(func=mdp.self_collision_cost, weight=-1.0,
                                 params={"sensor_name": "base_ground", "force_threshold": 1.0}),
    "leg_ground": RewardTermCfg(func=mdp.self_collision_cost, weight=-0.2,
                                params={"sensor_name": "leg_ground", "force_threshold": 0.5}),
    "self_collision": RewardTermCfg(func=mdp.self_collision_cost, weight=-0.5,
                                    params={"sensor_name": "self_collision", "force_threshold": 0.2}),
    # 서보 속도 한계: 8 rad/s부터 벌점, 10.8 rad/s 초과는 종료(아래)
    "joint_speed_excess": RewardTermCfg(func=P.joint_speed_excess, weight=-0.5,
                                        params={"soft_limit": 8.0}),
    # 종료 벌점 (M, 2026-11-27): mjlab은 weight x dt라 -10은 종료 1회에 -0.2뿐이었다. not_rising(-3)으로
    # 누워 있기가 할인 가치 약 -4.9가 되자 일부러 관절을 과속시켜 끝냈다(v4). -500 -> 종료 1회 -10.
    # 실패 종료만 벌점 (v8): 일어서기 성공 종료(stood_up)는 벌점이 아니라 보너스다.
    "fail_upside_down": RewardTermCfg(func=P.terminated_by, weight=-500.0, params={"term_name": "upside_down"}),
    "fail_overspeed": RewardTermCfg(func=P.terminated_by, weight=-500.0, params={"term_name": "joint_overspeed"}),
    # 일어서기 성공 보너스: 1회 +20 (weight x dt). 계속 서 있는 할인 가치(~14)보다 커야 성공 종료를 택한다
    "stood_up_bonus": RewardTermCfg(func=P.terminated_by, weight=1000.0, params={"term_name": "stood_up"}),
  }
  del robot_all

  # ---- 종료: 시간 초과, 배가 위로 뒤집힘 (2족은 90° 서므로 일반 기울기 종료는 쓰지 않음)
  cfg.terminations = {
    "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
    "upside_down": TerminationTermCfg(func=P.upside_down, params={"threshold": 0.7}),
    # 서보 한계는 절대 넘지 않는다: 관절 속도가 XL330 무부하 최고속도를 넘으면 실패
    "joint_overspeed": TerminationTermCfg(func=P.joint_overspeed, params={"limit": XL330_MAX_SPEED}),
    # 일어서기 성공 (v8): 넘겨줄 수 있는 2족 자세를 0.3 s 유지하면 끝 (이후는 2족 정책 몫)
    # 학습 중 행동 잡음(관절 목표 ~0.2 rad) 아래에서도 닿을 수 있게 완화 (v9): 0.3 s·속도 0.15 조건은 450 it 동안 0회
    "stood_up": TerminationTermCfg(func=P.stood_up, params={
      "command_name": "behavior", "hold_s": 0.1, "min_height": 0.17, "max_ori_err": 0.35,
      # v13: 다리 0.35 -> 0.3 rad, 지지 발바닥 28° 이내 추가 (사용자 정의 2족 자세에 더 가깝게 넘겨준다)
      "max_leg_err": 0.3, "sole_tol_deg": 28.0, "max_lin_vel": 0.3, "max_ang_vel": 1.5,
      # 공중 다리도 기본 자세 근처 (v11 0.5 -> v12 0.9 rad): 넘겨줄 때 ~1.4 rad 벗어나 2족 정책이 0.3 s 만에 넘어졌다.
      # 0.5는 한 번도 만족 못 해 보너스 신호가 없었다. 2족 v5는 공중 다리 ±1.2 rad 무작위 시작으로 학습.
      "max_free_err": 0.9}),
  }

  # 추정기의 회전 속도 정답값은 5족 걷기·롤링에서만 (자세·2족 체크포인트와 차원을 맞춘다)
  cfg.observations["estimator_target"].terms.pop("base_yaw_rate", None)
  cfg.curriculum.update(protect_ramp({"torque_excess": -0.5, "motor_over_limit": -20.0}))

  cfg.viewer.distance = 0.9
  cfg.viewer.elevation = -12.0

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push", None)
    cfg.events["reset_posture"].params["mid_prob"] = 0.0
    cfg.curriculum.pop("start_pose", None)
  return cfg
