"""자세·모드별 MDP 항: 5족(walk) / 2족(biped) / 롤링(roll). 평지 전용.

2족 자세: 인접한 두 다리(지지 쌍)로 서고 몸통 원판을 세운다 (stance.py).
  어느 쌍이든 될 수 있다. 구르거나 넘어진 뒤에는 아래로 오는 쌍이 달라지므로,
  목표 자세·접촉·관절 기준 자세 모두 '지금 가장 아래에 가까운 쌍' 기준으로 평가한다.
  윗면(+z_b)이 보는 수평 방향이 2족의 '앞'이다.
눕기 = 정상 5족 자세(배가 아래)로 돌아가기. 배가 위로 뒤집힘은 실패로 처리한다.
롤링: 원판이 선 채로 바퀴처럼 구른다. 축 = 몸통 법선(z_b), 진행 방향 = 축 x 위쪽(e_z).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.envs.mdp.actions.actions import JointPositionAction
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse, quat_mul
from mjlab.tasks.velocity.mdp import UniformVelocityCommand, UniformVelocityCommandCfg

from .gait import MODE_BIPED, MODE_ROLL, MODE_WALK, NUM_LEGS, BehaviorCommand
from .stance import (
  BIPED_POSES,
  NUM_PAIRS,
  PAIR_DIRS,
  PAIR_MASKS,
  ROLL_POSE,
  WALK_POSE,
  biped_quat,
  nearest_pair,
)

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

WALK, BIPED, ROLL = MODE_WALK, MODE_BIPED, MODE_ROLL
WALK_GRAVITY_B = (0.0, 0.0, -1.0)
WALK_HEIGHT = 0.084        # 5족 서기 몸통 높이 [m]
# 2족 서기 몸통 높이 목표 [m]. 사용자 정의(2026-11-25): 다리를 쫙 펴고 두 발바닥 전체로 딛고 선다.
# 지지 다리를 곧게 모은 자세(BIPED_POSES)로 서면 0.212 m (정적 확인). 무릎 굽힌 자세(~0.16)는 목표가 아니다.
BIPED_HEIGHT = 0.21
BIPED_SUCCESS_HEIGHT = 0.19   # 성공 판정 최소 높이
STRAIGHT_TOL = 0.2            # 성공 판정: 지지 다리 관절이 곧은 자세에서 벗어난 허용치 [rad] (약 11°)
BIPED_SPAWN_HEIGHT = 0.23  # 2족 자세로 시작할 때 몸통 높이 (2~3 cm 떨어뜨림)
_BIPED_QUATS = tuple(tuple(float(x) for x in biped_quat(k)) for k in range(NUM_PAIRS))
# 중간 자세 시작(역순 커리큘럼)용 몸통 높이 [쌍 5 x 일어선 정도 s = 0, 0.1, ..., 1].
# 5족(s=0) -> 2족(s=1) 보간 자세에서 충돌 형상의 최저점이 바닥에 닿는 높이다.
# rl/calc_mid_spawn_height.py로 계산 (2026-11-26). s=0은 WALK_HEIGHT, s=1은 곧게 선 2족 높이와 맞는다.
_MID_SPAWN_H = (
  (0.085, 0.109, 0.132, 0.153, 0.172, 0.188, 0.201, 0.210, 0.215, 0.215, 0.213),
  (0.085, 0.111, 0.135, 0.159, 0.180, 0.198, 0.212, 0.221, 0.224, 0.221, 0.213),
  (0.085, 0.111, 0.135, 0.159, 0.180, 0.198, 0.212, 0.221, 0.224, 0.221, 0.213),
  (0.085, 0.109, 0.132, 0.153, 0.172, 0.188, 0.201, 0.210, 0.215, 0.215, 0.213),
  (0.085, 0.105, 0.124, 0.143, 0.160, 0.176, 0.189, 0.200, 0.207, 0.211, 0.213),
)
MID_SPAWN_CLEARANCE = 0.012   # 중간 자세 시작 때 바닥에서 띄우는 높이 [m]


def _cmd(env: ManagerBasedRlEnv, command_name: str) -> BehaviorCommand:
  return env.command_manager.get_term(command_name)  # type: ignore[return-value]


def _gravity(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  return asset.data.projected_gravity_b


def _foot_contact(env: ManagerBasedRlEnv, sensor_name: str) -> torch.Tensor:
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  return (sensor.data.found.view(env.num_envs, NUM_LEGS, -1) > 0).any(-1).float()  # [B, 5]


def _biped_target(g_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  """가장 가까운 지지 쌍과 그 쌍의 목표 중력 방향."""
  k = nearest_pair(g_b)
  dirs = torch.tensor(PAIR_DIRS, device=g_b.device, dtype=g_b.dtype)
  return k, dirs[k]


def _body_z_world(asset: Entity) -> torch.Tensor:
  q = asset.data.root_link_quat_w
  return quat_apply(q, torch.tensor([0.0, 0.0, 1.0], device=q.device).expand(q.shape[0], 3))


##
# Events
##


def _slerp_from_identity(q1: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
  """단위 쿼터니언에서 q1까지 s(0~1)만큼 (최단 경로)."""
  q1 = torch.where(q1[:, :1] < 0, -q1, q1)
  th = torch.acos(q1[:, 0].clamp(-1.0, 1.0))
  sin_th = torch.sin(th).clamp(min=1e-6)
  a = torch.where(th < 1e-6, 1.0 - s, torch.sin((1 - s) * th) / sin_th)
  b = torch.where(th < 1e-6, s, torch.sin(s * th) / sin_th)
  q = b.unsqueeze(-1) * q1
  q[:, 0] += a
  return q / torch.norm(q, dim=-1, keepdim=True)


def _mid_spawn_height(pair: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
  table = torch.tensor(_MID_SPAWN_H, device=s.device)[pair]          # [n, 11]
  x = s.clamp(0.0, 1.0) * (table.shape[1] - 1)
  lo = x.floor().long().clamp(max=table.shape[1] - 2)
  f = x - lo
  h = table.gather(1, lo[:, None])[:, 0] * (1 - f) + table.gather(1, lo[:, None] + 1)[:, 0] * f
  return h + MID_SPAWN_CLEARANCE


def reset_posture(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor, biped_prob: float,
  joint_noise: float = 0.05, roll_pose: bool = False,
  mid_prob: float = 0.0, mid_range: tuple[float, float] = (0.0, 1.0),
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
  """리셋: biped_prob 확률로 2족(지지 쌍은 다섯 중 무작위), 나머지는 5족. yaw 무작위.

  roll_pose=True: 원판을 세운 채 모든 다리를 곧게 편 자세로 시작 (롤링 기준 자세와 같게 해서
  첫 스텝에 목표각이 크게 튀어 관절 과속으로 끝나는 것을 막는다).
  mid_prob: 5족 시작 중 이 비율은 '반쯤 일어선' 중간 자세에서 시작한다 (역순 커리큘럼, 2026-11-26).
    일어선 정도 s ~ U(mid_range): 몸통 방향은 5족 -> 2족 회전의 s만큼, 관절은 5족·2족 자세를 s로 보간.
    정지 상태로 놓이므로 정책이 밀어 올리지 않으면 다시 눕는다. posture_start_curriculum이 범위를 조정한다.
  """
  if env_ids is None or len(env_ids) == 0:
    return
  robot: Entity = env.scene[asset_cfg.name]
  n, dev = len(env_ids), env.device
  biped = torch.rand(n, device=dev) < biped_prob
  mid = (~biped) & (torch.rand(n, device=dev) < mid_prob)
  s = torch.empty(n, device=dev).uniform_(*mid_range)
  s = torch.where(mid, s, biped.float())          # 2족 1, 5족 0, 중간 s
  pair = torch.randint(0, NUM_PAIRS, (n,), device=dev)
  yaw = (torch.rand(n, device=dev) * 2 - 1) * math.pi
  q_yaw = torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw),
                       torch.sin(yaw / 2)], -1)
  q_b = torch.tensor(_BIPED_QUATS, device=dev)[pair]
  quat = quat_mul(q_yaw, _slerp_from_identity(q_b, s))
  pos = env.scene.env_origins[env_ids].clone()
  pos[:, 2] += torch.where(biped, BIPED_SPAWN_HEIGHT,
                           torch.where(mid, _mid_spawn_height(pair, s), WALK_HEIGHT + 0.01))
  robot.write_root_state_to_sim(torch.cat([pos, quat, torch.zeros(n, 6, device=dev)], -1),
                                env_ids=env_ids)
  walk_pose = torch.tensor(WALK_POSE, device=dev).expand(n, 15)
  biped_pose = torch.tensor(BIPED_POSES, device=dev)[pair]
  if roll_pose:
    biped_pose = torch.tensor(ROLL_POSE, device=dev).expand(n, 15)
  qpos = walk_pose + s.unsqueeze(-1) * (biped_pose - walk_pose)
  qpos = qpos + (torch.rand(n, 15, device=dev) * 2 - 1) * joint_noise
  robot.write_joint_state_to_sim(qpos, torch.zeros_like(qpos), env_ids=env_ids)
  # 중간 자세에서 시작해 첫 명령이 2족인 에피소드의 성공 비율을 커리큘럼이 본다 (posture_success가 누적)
  tr = env.__dict__.get("_posture_mid_track")
  if tr is None:
    B = env.num_envs
    tr = {"track": torch.zeros(B, dtype=torch.bool, device=dev),
          "ok": torch.zeros(B, device=dev), "n": torch.zeros(B, device=dev)}
    env.__dict__["_posture_mid_track"] = tr
  tr["track"][env_ids] = mid
  tr["ok"][env_ids] = 0.0
  tr["n"][env_ids] = 0.0


##
# Actions: 모드별 기준 자세
##


class ModeJointPositionAction(JointPositionAction):
  """목표 관절각 = 모드별 기본 자세 + scale * 행동.

  walk: 5족 기본 자세 (일반 JointPositionAction과 동일)
  biped: 지금 지지 쌍의 2족 기본 자세 (몸통이 아직 수평이라 쌍이 정해지지 않았으면 5족 자세)
  roll: 다리를 모두 곧게 편 자세
  모드가 바뀔 때 기준 자세가 한 번에 튀면(무릎 1.27 rad) 관절이 과속하므로, 기준 자세는
  시정수 cfg.blend_time으로 부드럽게 옮겨 간다. 리셋 직후에도 지금 관절각에서 출발한다.
  """

  cfg: ModeJointPositionActionCfg

  def __init__(self, cfg: ModeJointPositionActionCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    walk = torch.tensor(WALK_POSE, device=self.device)
    self._biped_delta = torch.tensor(BIPED_POSES, device=self.device) - walk   # [5 쌍, 15]
    self._roll_delta = torch.tensor(ROLL_POSE, device=self.device) - walk
    self._delta = torch.zeros(self.num_envs, 15, device=self.device)
    self._alpha = min(1.0, env.step_dt / max(cfg.blend_time, 1e-6))

  def process_actions(self, actions: torch.Tensor):
    super().process_actions(actions)
    term: BehaviorCommand = self._env.command_manager.get_term(self.cfg.command_name)  # type: ignore[assignment]
    zero = torch.zeros_like(self._roll_delta)
    biped = ((term.mode == BIPED) & term.pair_valid).unsqueeze(-1)
    roll = (term.mode == ROLL).unsqueeze(-1)
    target = torch.where(biped, self._biped_delta[term.support_pair], zero)
    target = torch.where(roll, self._roll_delta, target)
    just_reset = (self._env.episode_length_buf == 0).unsqueeze(-1)
    # 리셋 직후에는 지금 관절각에서 출발해 기준 자세로 옮겨 간다 (중간 자세 시작 때 목표각이 튀어
    # 첫 스텝에 관절이 과속하는 것을 막는다. 기준 자세에서 시작하면 거의 차이 없음)
    start = self._entity.data.joint_pos[:, self._target_ids] - self._offset
    base = torch.where(just_reset, start, self._delta)
    self._delta = base + self._alpha * (target - base)
    self._processed_actions = self._processed_actions + self._delta


@dataclass(kw_only=True)
class ModeJointPositionActionCfg(JointPositionActionCfg):
  command_name: str = "behavior"
  blend_time: float = 0.3   # 모드 전환 시 기준 자세 이동 시정수 [s]

  def build(self, env: ManagerBasedRlEnv) -> ModeJointPositionAction:
    return ModeJointPositionAction(self, env)


##
# 자세 전환 보상 (walk <-> biped)
##


def _posture_target(env: ManagerBasedRlEnv, command_name: str, g: torch.Tensor) -> torch.Tensor:
  mode = _cmd(env, command_name).mode
  _, g_biped = _biped_target(g)
  g_walk = torch.tensor(WALK_GRAVITY_B, device=env.device).expand_as(g)
  return torch.where((mode == BIPED).unsqueeze(-1), g_biped, g_walk)


def posture_orientation(env: ManagerBasedRlEnv, command_name: str, std: float,
                        biped_height_gate: tuple[float, float] | None = None,
                        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """몸통 방향: walk는 배가 아래, biped는 가장 가까운 지지 쌍이 아래. exp(-|g - g*|^2/std^2).

  biped_height_gate=(h0, h1): 2족 방향 보상에 몸통 높이 배율 clamp((h-h0)/(h1-h0), 0, 1)을 곱한다
  (사용자 결정, 2026-11-26). 다리를 접고 몸통을 바닥에 댄 채 원판만 세우는 편법(높이 ~0.08 m)은
  보상 0. 자세 전환 처음부터 학습(model_2400)이 이 편법에 머물렀다.
  """
  g = _gravity(env, asset_cfg)
  target = _posture_target(env, command_name, g)
  r = torch.exp(-torch.sum(torch.square(g - target), -1) / std**2)
  if biped_height_gate is not None:
    h0, h1 = biped_height_gate
    h = env.scene[asset_cfg.name].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
    gate = torch.clamp((h - h0) / (h1 - h0), 0.0, 1.0)
    r = torch.where(_cmd(env, command_name).mode == BIPED, r * gate, r)
  return r


def biped_not_rising(env: ManagerBasedRlEnv, command_name: str, grace_s: float = 1.0,
                     asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """2족 명령인데 일어나지 않고 낮게 머물면 벌점 값 (사용자 지시 2026-11-26: 다리 접고 가만히 있기 벌점).

  2족 명령을 받은 지 grace_s가 지난 뒤부터 1 - clamp((h - WALK_HEIGHT)/(BIPED_HEIGHT - WALK_HEIGHT), 0, 1).
  엎드림(0.084 m) 1 -> 곧게 선 높이(0.21 m) 0. 일어나는 도중의 다리 모양은 제약하지 않는다.
  바닥에 댄 채 원판만 세우는 편법(~0.09 m)도 거의 최대 벌점이다.
  """
  mode = _cmd(env, command_name).mode
  st = env.__dict__.get("_biped_cmd_timer")
  if st is None or st["t"].shape[0] != env.num_envs:
    st = {"t": torch.zeros(env.num_envs, device=env.device), "prev": mode.clone(), "step": -1}
    env.__dict__["_biped_cmd_timer"] = st
  if st["step"] != env.common_step_counter:    # 한 스텝에 여러 번 불려도 시간은 한 번만 센다
    st["step"] = env.common_step_counter
    restart = (mode != st["prev"]) | (env.episode_length_buf <= 1)
    st["t"] = torch.where(restart, torch.zeros_like(st["t"]), st["t"] + env.step_dt)
    st["prev"] = mode.clone()
  h = env.scene[asset_cfg.name].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  low = 1.0 - torch.clamp((h - WALK_HEIGHT) / (BIPED_HEIGHT - WALK_HEIGHT), 0.0, 1.0)
  return torch.where((mode == BIPED) & (st["t"] > grace_s), low, torch.zeros_like(low))


def posture_height(env: ManagerBasedRlEnv, command_name: str,
                   asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """몸통 높이. biped: 목표까지 선형 증가(일어나는 도중에도 기울기), walk: 기본 높이 근처 최대."""
  asset: Entity = env.scene[asset_cfg.name]
  mode = _cmd(env, command_name).mode
  h = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  biped_r = torch.clamp(h / BIPED_HEIGHT, 0.0, 1.0)
  walk_r = torch.exp(-torch.square((h - WALK_HEIGHT) / 0.02))
  return torch.where(mode == BIPED, biped_r, walk_r)


def posture_foot_contact(env: ManagerBasedRlEnv, command_name: str, sensor_name: str,
                         asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """발 접촉 패턴 (-1~+1). biped: 지지 쌍만 닿고 나머지는 떠 있어야 함, walk: 다섯 발 모두."""
  mode = _cmd(env, command_name).mode
  contact = _foot_contact(env, sensor_name)
  k, _ = _biped_target(_gravity(env, asset_cfg))
  support = torch.tensor(PAIR_MASKS, device=env.device)[k]
  biped_r = (contact * (2 * support - 1)).sum(-1) / NUM_LEGS
  return torch.where(mode == BIPED, biped_r, contact.mean(-1))


def posture_joint_pose(env: ManagerBasedRlEnv, command_name: str, std: float,
                       asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """모드별 관절 기본 자세(biped는 가장 가까운 지지 쌍 기준)에 가까울수록 보상."""
  asset: Entity = env.scene[asset_cfg.name]
  mode = _cmd(env, command_name).mode
  k, _ = _biped_target(asset.data.projected_gravity_b)
  walk = torch.tensor(WALK_POSE, device=env.device).expand(env.num_envs, 15)
  biped_pose = torch.tensor(BIPED_POSES, device=env.device)[k]
  pose = torch.where((mode == BIPED).unsqueeze(-1), biped_pose, walk)
  return torch.exp(-torch.mean(torch.square(asset.data.joint_pos - pose), -1) / std**2)


def posture_success(env: ManagerBasedRlEnv, command_name: str, sensor_name: str,
                    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """목표 자세 도달 (몸통 방향 오차 < 0.35, 접촉 패턴 일치). 모드별 비율을 로그."""
  g = _gravity(env, asset_cfg)
  mode = _cmd(env, command_name).mode
  ori_ok = torch.norm(g - _posture_target(env, command_name, g), dim=-1) < 0.35
  score = posture_foot_contact(env, command_name, sensor_name, asset_cfg)
  # 2족: 두 지지 발바닥이 평평하게(20° 이내) 닿고 다른 발은 떠 있어야 성공 (사용자 정의)
  k, _ = _biped_target(g)
  mask = torch.tensor(PAIR_MASKS, device=env.device)[k]
  feet = SceneEntityCfg("robot", site_names=tuple(f"foot_{i}" for i in range(1, NUM_LEGS + 1)))
  feet.resolve(env.scene)
  flat_ok = ((_sole_down_cos(env, feet) > math.cos(math.radians(20.0))) | (mask == 0)).all(-1)
  # 2족: 다리를 쫙 펴고(지지 다리 관절이 곧은 자세에서 STRAIGHT_TOL 이내) 충분히 높이 서야 성공 (사용자 정의)
  straight_ok = _support_leg_error(env, k).amax(-1) < STRAIGHT_TOL
  h = env.scene[asset_cfg.name].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  biped_ok = (score >= 0.39) & flat_ok & straight_ok & (h > BIPED_SUCCESS_HEIGHT)
  ok = ori_ok & torch.where(mode == BIPED, biped_ok, score >= 0.99)
  tr = env.__dict__.get("_posture_mid_track")
  if tr is not None:   # 중간 자세 시작 + 첫 명령 2족 구간만 (첫 모드 변경 전까지)
    tr["track"] &= mode == BIPED
    tr["ok"] += (ok & tr["track"]).float()
    tr["n"] += tr["track"].float()
  log = env.extras.setdefault("log", {})
  for m, name in ((WALK, "walk"), (BIPED, "biped")):
    sel = mode == m
    if sel.any():
      log[f"Metrics/posture_ok_{name}"] = ok[sel].float().mean()
  return ok.float()


def base_lin_vel_xy_l2(env: ManagerBasedRlEnv,
                       asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  return torch.sum(torch.square(asset.data.root_link_lin_vel_w[:, :2]), -1)


##
# 2족 보행: 윗면이 보는 수평 방향이 '앞'
##


def _biped_heading(asset: Entity) -> tuple[torch.Tensor, torch.Tensor]:
  """2족 기준 앞(f)·왼쪽(l) 수평 단위벡터 (월드). 앞 = 몸통 +z(윗면)의 수평 성분."""
  zb = _body_z_world(asset)
  f = torch.nn.functional.normalize(zb[:, :2], dim=-1)
  return f, torch.stack([-f[:, 1], f[:, 0]], -1)


def track_lin_vel_biped(env: ManagerBasedRlEnv, command_name: str, std: float,
                        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """2족 기준 (앞, 왼쪽) 속도가 twist 명령 (vx, vy)를 따르도록."""
  asset: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)
  f, l = _biped_heading(asset)
  v = asset.data.root_link_lin_vel_w[:, :2]
  err = torch.square((v * f).sum(-1) - cmd[:, 0]) + torch.square((v * l).sum(-1) - cmd[:, 1])
  return torch.exp(-err / std**2)


def track_yaw_rate_world(env: ManagerBasedRlEnv, command_name: str, std: float,
                         asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """월드 수직축 회전 속도가 명령 wz를 따르도록 (2족·롤링 공통)."""
  asset: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)
  return torch.exp(-torch.square(asset.data.root_link_ang_vel_w[:, 2] - cmd[:, 2]) / std**2)


def biped_fallen(env: ManagerBasedRlEnv, max_err: float,
                 asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """종료: 가장 가까운 2족 자세에서 몸통 방향이 max_err 이상 벗어남."""
  g = _gravity(env, asset_cfg)
  _, target = _biped_target(g)
  return torch.norm(g - target, dim=-1) > max_err


##
# 롤링: 원판이 선 채로 바퀴처럼 구르기
##


def _roll_frame(asset: Entity) -> tuple[torch.Tensor, torch.Tensor]:
  """롤링 축 a(몸통 z_b, 월드)와 진행 방향 f = normalize(a x e_z)의 수평 성분."""
  a = _body_z_world(asset)
  f = torch.stack([a[:, 1], -a[:, 0]], -1)          # a x e_z 의 xy
  return a, torch.nn.functional.normalize(f, dim=-1)


def track_lin_vel_roll(env: ManagerBasedRlEnv, command_name: str, std: float,
                       asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """진행 방향 속도가 명령 vx를 따르고, 축 방향(옆) 미끄러짐은 0이 되도록."""
  asset: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)
  a, f = _roll_frame(asset)
  v = asset.data.root_link_lin_vel_w[:, :2]
  side = torch.nn.functional.normalize(a[:, :2], dim=-1)
  err = torch.square((v * f).sum(-1) - cmd[:, 0]) + torch.square((v * side).sum(-1))
  return torch.exp(-err / std**2)


def roll_progress(env: ManagerBasedRlEnv, command_name: str,
                  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """롤링 진행 보상: 명령 방향으로 구르는 속도 / 명령 속도, 0~1로 자름.

  멈춰 있으면 0, 명령 속도에 도달하면 1. 정밀 추종 보상 exp(-err^2/std^2)은 오차가 크면 0이라
  멈춘 채 버티는 정책이 나왔다(2026-11-25, model_1600). 이 항은 조금만 굴러도 보상이 생긴다.
  """
  asset: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)[:, 0]
  _, f = _roll_frame(asset)
  v = (asset.data.root_link_lin_vel_w[:, :2] * f).sum(-1)
  safe = torch.where(cmd.abs() < 0.05, torch.full_like(cmd, 0.05), cmd)
  return torch.where(cmd.abs() < 0.05, torch.zeros_like(cmd), torch.clamp(v / safe, 0.0, 1.0))


def roll_leg_straight(env: ManagerBasedRlEnv, std: float = 0.5,
                      asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """롤링: 다리를 쫙 편 바퀴살 자세(ROLL_POSE)에 가까울수록 보상 (사용자 구상, 2026-11-25).

  사용자 구상: 기본은 다리를 편 채 구르고, 방향 전환 때 반동을 주거나 원하는 쪽으로 다리를 약간
  오므린다. 그래서 허용 폭을 넓게(std 0.5 rad) 둔다: 0.2 rad 0.85, 0.5 rad 0.37.
  """
  asset: Entity = env.scene[asset_cfg.name]
  pose = torch.tensor(ROLL_POSE, device=env.device)
  return torch.exp(-torch.mean(torch.square(asset.data.joint_pos - pose), -1) / std**2)


class RollVelocityCommand(UniformVelocityCommand):
  """롤링 속도 명령 + 출발·정지 학습 (사용자 결정, 2026-11-25).

  - 굴러가는 명령: 진행 속도 크기를 [min_speed, 범위 상한]에서 뽑고 앞/뒤는 반반 (0 근처 저속은 뽑지 않음).
  - 정지 명령: rel_standing_envs 비율로 0 (구르다 멈춰 선 채로 버티기). 재샘플링(4~8 s)마다 바뀌므로
    한 에피소드 안에서 출발(0 -> v)과 정지(v -> 0)가 모두 나온다.
  - 굴러가는 상태로 시작(학습 보조): 리셋 때 rolling_start_prob 확률로, 명령 속도로 미끄러짐 없이
    구르는 속도(진행 v, 원판 축 회전 v/R)를 준다. 구르는 동작을 먼저 익히게 하고, 커리큘럼이 이 비율을
    0까지 줄여 마지막에는 모든 에피소드가 2족으로 선 정지 상태에서 출발한다.
  """

  cfg: RollVelocityCommandCfg

  def __init__(self, cfg: RollVelocityCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    self.rolling_start_prob = cfg.rolling_start_prob   # 커리큘럼이 바꾼다

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    super()._resample_command(env_ids)
    n = len(env_ids)
    lo = self.cfg.min_speed
    hi = max(self.cfg.ranges.lin_vel_x[1], lo)
    speed = torch.empty(n, device=self.device).uniform_(lo, hi)
    sign = torch.where(torch.rand(n, device=self.device) < 0.5, -1.0, 1.0)
    self.vel_command_b[env_ids, 0] = sign * speed
    self.vel_command_w[env_ids] = self.vel_command_b[env_ids]

  def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
    extras = super().reset(env_ids)          # 명령 재샘플링 포함
    if self.rolling_start_prob <= 0.0 or not isinstance(env_ids, torch.Tensor) or len(env_ids) == 0:
      return extras
    vx = self.vel_command_b[env_ids, 0]
    sel = ((torch.rand(len(env_ids), device=self.device) < self.rolling_start_prob)
           & ~self.is_standing_env[env_ids] & (vx.abs() > 0.05))
    ids = env_ids[sel]
    if len(ids) == 0:
      return extras
    # 리셋 직후라 data의 자세는 갱신 전: 방금 쓴 qpos에서 자세를 읽는다
    q = self.robot.data.data.qpos[ids][:, self.robot.indexing.free_joint_q_adr[3:7]]
    up_b = quat_apply_inverse(q, torch.tensor([0.0, 0.0, 1.0], device=self.device).expand(len(ids), 3))
    # 진행 방향 f = a x e_z (a = 몸통 z축). 몸통 기준: (0,0,1) x up_b = (-up_y, up_x, 0)
    f_b = torch.nn.functional.normalize(torch.stack([-up_b[:, 1], up_b[:, 0], torch.zeros_like(up_b[:, 0])], -1), dim=-1)
    # 시작 속도는 명령과 같은 방향, 크기는 rolling_start_speed 범위. 다리 편 바퀴살 5개는 바퀴 테가 없는
    # 바퀴처럼 다리를 넘을 때마다 크게 감속해서, 0.6 m/s로는 첫 다리도 못 넘고 되돌아온다
    # (정책 없이 측정: 1.0 m/s 1개, 1.5 m/s 2개, 2.5 m/s 약 5개, 2026-11-25). 그래서 명령보다 빠르게 준다.
    lo, hi = self.cfg.rolling_start_speed
    v = torch.sign(vx[sel]) * torch.empty(len(ids), device=self.device).uniform_(lo, hi)
    vel = torch.zeros(len(ids), 6, device=self.device)
    vel[:, :3] = v.unsqueeze(-1) * f_b
    vel[:, 5] = v / self.cfg.rolling_radius      # 미끄러짐 없는 구르기: 접지점 속도 0
    self.robot.write_root_link_velocity_b_to_sim(vel, env_ids=ids)
    return extras


@dataclass(kw_only=True)
class RollVelocityCommandCfg(UniformVelocityCommandCfg):
  min_speed: float = 0.4            # 굴러가는 명령의 최소 속도 [m/s]
  rolling_start_prob: float = 0.0   # 굴러가는 상태로 시작할 확률 (초기값, 커리큘럼이 조정)
  rolling_radius: float = 0.21      # 다리 편 바퀴의 구름 반지름 ~ 2족으로 선 몸통 높이 [m]
  rolling_start_speed: tuple[float, float] = (1.0, 1.5)   # 굴러가는 시작 속도 크기 [m/s]

  def build(self, env: ManagerBasedRlEnv) -> RollVelocityCommand:
    return RollVelocityCommand(self, env)


def roll_upright(env: ManagerBasedRlEnv, std: float,
                 asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """원판이 서 있도록 (축이 수평). 방향 전환을 위한 기울임은 std 정도 허용."""
  a, _ = _roll_frame(env.scene[asset_cfg.name])
  return torch.exp(-torch.square(a[:, 2]) / std**2)


def roll_fallen(env: ManagerBasedRlEnv, max_axis_z: float,
                asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """종료: 원판이 눕다시피 기욺 (축의 수직 성분 > max_axis_z)."""
  a, _ = _roll_frame(env.scene[asset_cfg.name])
  return a[:, 2].abs() > max_axis_z


##
# Terminations / 서보 한계
##


def upside_down(env: ManagerBasedRlEnv, threshold: float = 0.7,
                asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """배가 위로 뒤집힘 (몸통 기준 중력의 z 성분 > threshold). 어느 모드에서도 목표가 아님."""
  return _gravity(env, asset_cfg)[:, 2] > threshold


def joint_overspeed(env: ManagerBasedRlEnv, limit: float,
                    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """종료: 어느 관절이든 |속도| > limit (XL330 무부하 최고속도). 서보 한계는 절대 넘지 않게."""
  asset: Entity = env.scene[asset_cfg.name]
  return (asset.data.joint_vel.abs() > limit).any(dim=-1)


def joint_speed_excess(env: ManagerBasedRlEnv, soft_limit: float,
                       asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """soft_limit을 넘는 관절 속도의 제곱합 (한계에 다가가기 전에 미리 억제)."""
  asset: Entity = env.scene[asset_cfg.name]
  qd = asset.data.joint_vel.abs()
  log = env.extras.setdefault("log", {})
  log["Metrics/joint_speed_max"] = qd.amax()
  log["Metrics/joint_torque_max"] = asset.data.actuator_force.abs().amax()
  return torch.sum(torch.square(torch.relu(qd - soft_limit)), dim=-1)


def min_height(env: ManagerBasedRlEnv, target: float,
               asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """몸통 높이가 target까지 올라갈수록 보상 (0~1). 롤링에서 원판이 서 있도록."""
  asset: Entity = env.scene[asset_cfg.name]
  h = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  return torch.clamp(h / target, 0.0, 1.0)


def overspeed_limit_schedule(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor, term_name: str, start: float, end: float,
  start_step: int, end_step: int,
) -> dict[str, torch.Tensor]:
  """관절 과속 종료 기준을 start -> end 로 선형으로 낮춘다 (end_step 이후는 end 고정).

  처음부터 10.8 rad/s 종료를 걸면 자세 전환 학습이 거의 진행되지 않았다(2026-11-25, posture v2).
  최종 정책은 end(XL330 무부하 최고속도)를 지키도록 학습 후반 내내 end로 학습한다.
  """
  del env_ids
  t = (env.common_step_counter - start_step) / max(end_step - start_step, 1)
  limit = start + (end - start) * min(max(t, 0.0), 1.0)
  env.termination_manager.get_term_cfg(term_name).params["limit"] = limit
  return {"limit": torch.tensor(limit)}


def biped_progress_curriculum(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor,
  lin_x: float = 0.1, lin_y: float = 0.05, ang_z: float = 0.5, standing_min: float = 0.2,
  force: float = 1.5, torque: float = 0.03, push_v: float = 0.15,
  up: float = 0.8, down: float = 0.5, delta: float = 0.01, update_every: int = 24,
) -> dict[str, torch.Tensor]:
  """2족 보행 단계적 학습: 제자리 서기 -> 걷기 -> 외란 (사용자 지시, 2026-11-25).

  진행도 p(0~1)는 에피소드 평균 생존 비율(길이/최대)로 조정한다: > up 이면 +delta, < down 이면 -delta
  (update_every 스텝마다 한 번).
    p 0~0.5 : 걷기 명령 비율·범위 0 -> 최대 (서기 비율 100% -> standing_min)
    p 0.5~1 : 외란(지속 힘·순간 밀기) 0 -> 최대
  """
  st = env.__dict__.setdefault("_biped_curr", {"p": 0.0, "last": 0, "surv": [], "m": 0.0})
  if env_ids is not None and len(env_ids) > 0 and env.common_step_counter > 0:
    surv = env.episode_length_buf[env_ids].float() / env.max_episode_length
    st["surv"].append(surv.mean().item())
  if env.common_step_counter - st["last"] >= update_every and st["surv"]:
    st["m"] = sum(st["surv"]) / len(st["surv"])
    st["surv"].clear()
    st["last"] = env.common_step_counter
    if st["m"] > up:
      st["p"] = min(1.0, st["p"] + delta)
    elif st["m"] < down:
      st["p"] = max(0.0, st["p"] - delta)
  p = st["p"]
  c, d = min(2 * p, 1.0), max(2 * p - 1, 0.0)   # 명령 단계, 외란 단계

  twist = env.command_manager.get_term("twist").cfg
  twist.ranges.lin_vel_x = (-lin_x * c, lin_x * c)
  twist.ranges.lin_vel_y = (-lin_y * c, lin_y * c)
  twist.ranges.ang_vel_z = (-ang_z * c, ang_z * c)
  twist.rel_standing_envs = 1.0 - (1.0 - standing_min) * c
  _set_disturbance(env, d, force, torque, push_v)
  dev = env.device
  return {"progress": torch.tensor(p, device=dev), "command_scale": torch.tensor(c, device=dev),
          "disturbance_scale": torch.tensor(d, device=dev), "survival": torch.tensor(st["m"], device=dev)}


def posture_start_curriculum(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor,
  mid_prob: float = 0.5, s_min_start: float = 0.8,
  up: float = 0.5, down: float = 0.25, delta: float = 0.02, update_every: int = 24,
  event_name: str = "reset_posture",
) -> dict[str, torch.Tensor]:
  """자세 전환 역순 커리큘럼 (2026-11-26): 거의 선 자세 시작 -> 엎드린 자세 시작.

  처음부터 학습하면 바닥에서 원판을 처음 들어 올리는 구간에 보상이 거의 없어(높이 비례 방향 보상)
  다리를 접고 엎드린 채 머문다(model_3999). 그래서 5족 시작 중 mid_prob는 중간 자세에서 시작하고,
  일어선 정도 s ~ U(s_min, 1)의 하한 s_min을 s_min_start -> 0으로 낮춘다. 보상은 바꾸지 않는다.
  진행도 p(0~1): 중간 자세에서 시작해 첫 명령이 2족인 구간의 성공(posture_success) 비율이
  > up 이면 +delta, < down 이면 -delta (update_every 스텝마다). s_min = s_min_start * (1 - p).
  p = 1이면 s ~ U(0, 1)이고, 나머지 5족 시작은 평평한 엎드림 자세 그대로다.
  """
  st = env.__dict__.setdefault("_posture_curr", {"p": 0.0, "last": 0, "ok": 0.0, "n": 0.0, "m": 0.0})
  tr = env.__dict__.get("_posture_mid_track")
  if tr is not None and env_ids is not None and len(env_ids) > 0:
    st["ok"] += tr["ok"][env_ids].sum().item()
    st["n"] += tr["n"][env_ids].sum().item()
  if env.common_step_counter - st["last"] >= update_every and st["n"] > 0:
    st["m"] = st["ok"] / st["n"]
    st["ok"], st["n"], st["last"] = 0.0, 0.0, env.common_step_counter
    if st["m"] > up:
      st["p"] = min(1.0, st["p"] + delta)
    elif st["m"] < down:
      st["p"] = max(0.0, st["p"] - delta)
  s_min = s_min_start * (1.0 - st["p"])
  prm = env.event_manager.get_term_cfg(event_name).params
  prm["mid_prob"] = mid_prob
  prm["mid_range"] = (s_min, 1.0)
  dev = env.device
  return {"progress": torch.tensor(st["p"], device=dev), "mid_s_min": torch.tensor(s_min, device=dev),
          "mid_stand_rate": torch.tensor(st["m"], device=dev)}


def _set_disturbance(env: ManagerBasedRlEnv, d: float, force: float, torque: float, push_v: float) -> None:
  """외력 DR 세기를 최대치의 d배(0~1)로 (지속 힘 'impulse' + 순간 밀기 'push')."""
  em = env.event_manager
  if "impulse" in em.active_terms.get("step", []):
    prm = em.get_term_cfg("impulse").params
    prm["force_range"] = (-force * d, force * d)
    prm["torque_range"] = (-torque * d, torque * d)
  if "push" in em.active_terms.get("interval", []):
    vr = em.get_term_cfg("push").params["velocity_range"]
    for k, lim in (("x", push_v), ("y", push_v), ("z", 0.05), ("roll", 0.4), ("pitch", 0.4), ("yaw", 0.5)):
      vr[k] = (-lim * d, lim * d)


def roll_progress_curriculum(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor,
  lin_x_start: float = 0.6, lin_x_end: float = 1.0, ang_z_start: float = 0.5, ang_z_end: float = 0.8,
  rolling_start_init: float = 0.7,
  force: float = 1.5, torque: float = 0.03, push_v: float = 0.15,
  up: float = 0.8, down: float = 0.5, track_min: float = 0.5, track_term: str = "track_lin_vel",
  delta: float = 0.01, update_every: int = 24,
) -> dict[str, torch.Tensor]:
  """롤링 단계적 학습 (사용자 지시, 2026-11-25): 굴러가기 -> 출발 -> 속도 확대 -> 외란.

  진행도 p(0~1), update_every 스텝마다 그동안 끝난 에피소드로 판정:
    생존 비율(길이/최대) 평균 > up  이고  속도 추종 평균 > track_min  이면 +delta
    생존 비율 평균 < down 이면 -delta
  추종 조건: 버팀대처럼 기대어 버티기만 해서 다음 단계로 가는 것을 막는다 (추종 = track_lin_vel 스텝 평균).
    p 0~1/3   : 굴러가는 상태로 시작하는 비율 rolling_start_init -> 0 (마지막엔 모두 선 자세에서 출발)
    p 1/3~2/3 : 진행 속도 명령 상한 lin_x_start -> lin_x_end, 회전 ang_z_start -> ang_z_end
    p 2/3~1   : 외란(지속 힘·순간 밀기) 0 -> 최대
  정지 명령(속도 0) 비율은 명령 설정(rel_standing_envs)대로 항상 섞는다.
  """
  st = env.__dict__.setdefault("_roll_curr", {"p": 0.0, "last": 0, "surv": [], "track": [], "m": 0.0, "t": 0.0})
  if env_ids is not None and len(env_ids) > 0 and env.common_step_counter > 0:
    # 커리큘럼은 보상 합계를 지우기 전에 호출된다 (ManagerBasedRlEnv._reset_idx)
    steps = env.episode_length_buf[env_ids].float()
    st["surv"].append((steps / env.max_episode_length).mean().item())
    rm = env.reward_manager
    scale = env.step_dt if rm._scale_by_dt else 1.0
    w = rm.get_term_cfg(track_term).weight * scale
    st["track"].append((rm._episode_sums[track_term][env_ids] / (w * steps.clamp(min=1))).mean().item())
  if env.common_step_counter - st["last"] >= update_every and st["surv"]:
    st["m"] = sum(st["surv"]) / len(st["surv"])
    st["t"] = sum(st["track"]) / len(st["track"])
    st["surv"].clear()
    st["track"].clear()
    st["last"] = env.common_step_counter
    if st["m"] > up and st["t"] > track_min:
      st["p"] = min(1.0, st["p"] + delta)
    elif st["m"] < down:
      st["p"] = max(0.0, st["p"] - delta)
  p = st["p"]
  r = min(3 * p, 1.0)                    # 출발 단계 (굴러가는 시작 비율 줄이기)
  c = min(max(3 * p - 1, 0.0), 1.0)      # 속도 단계
  d = min(max(3 * p - 2, 0.0), 1.0)      # 외란 단계

  term = env.command_manager.get_term("twist")
  if hasattr(term, "rolling_start_prob"):
    term.rolling_start_prob = rolling_start_init * (1.0 - r)
  vx = lin_x_start + (lin_x_end - lin_x_start) * c
  wz = ang_z_start + (ang_z_end - ang_z_start) * c
  term.cfg.ranges.lin_vel_x = (-vx, vx)
  term.cfg.ranges.ang_vel_z = (-wz, wz)
  _set_disturbance(env, d, force, torque, push_v)
  dev = env.device
  return {"progress": torch.tensor(p, device=dev),
          "rolling_start_prob": torch.tensor(rolling_start_init * (1.0 - r), device=dev),
          "lin_vel_x_max": torch.tensor(vx, device=dev),
          "disturbance_scale": torch.tensor(d, device=dev), "survival": torch.tensor(st["m"], device=dev),
          "tracking": torch.tensor(st["t"], device=dev)}



##
# 2족: 두 발바닥 전체로 딛기 (사용자 정의, 2026-11-25)
##


def _sole_down_cos(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  """발바닥 법선(발 site의 z축)이 아래(-z)를 향하는 정도 cos [B, 5]."""
  asset: Entity = env.scene[asset_cfg.name]
  q = asset.data.site_quat_w[:, asset_cfg.site_ids]                     # [B, 5, 4]
  ez = torch.tensor([0.0, 0.0, 1.0], device=q.device).expand(q.shape[:-1] + (3,))
  return -quat_apply(q, ez)[..., 2]


def _biped_support_mask(env: ManagerBasedRlEnv, command_name: str) -> tuple[torch.Tensor, torch.Tensor]:
  """(2족 모드 여부 [B], 가장 가까운 지지 쌍 마스크 [B, 5])."""
  mode = _cmd(env, command_name).mode
  k = nearest_pair(env.scene["robot"].data.projected_gravity_b)
  return mode == BIPED, torch.tensor(PAIR_MASKS, device=env.device)[k]


def support_sole_flat(env: ManagerBasedRlEnv, command_name: str, sensor_name: str,
                      asset_cfg: SceneEntityCfg, power: float = 4.0) -> torch.Tensor:
  """2족: 지지 발이 땅에 닿아 있고 발바닥이 평평할수록 보상 (0~1, 두 발 평균).

  평평함 = cos(발바닥 법선과 아래 방향 사이 각)^power. power 4: 10° 0.94, 20° 0.78, 36° 0.43.
  """
  biped, mask = _biped_support_mask(env, command_name)
  contact = _foot_contact(env, sensor_name)
  flat = torch.clamp(_sole_down_cos(env, asset_cfg), min=0.0) ** power
  r = (mask * contact * flat).sum(-1) / 2.0
  return torch.where(biped, r, torch.zeros_like(r))


def _support_leg_error(env: ManagerBasedRlEnv, k: torch.Tensor) -> torch.Tensor:
  """지지 쌍 k의 두 다리 관절 6개가 곧은 2족 자세(BIPED_POSES: yaw ±36°, pitch 0, knee 0)에서
  벗어난 크기 |q - q*| [B, 6]."""
  q = env.scene["robot"].data.joint_pos.view(env.num_envs, NUM_LEGS, 3)
  pose = torch.tensor(BIPED_POSES, device=env.device)[k].view(env.num_envs, NUM_LEGS, 3)
  mask = torch.tensor(PAIR_MASKS, device=env.device)[k].bool()
  return (q - pose).abs()[mask].view(env.num_envs, 6)


def support_leg_straight(env: ManagerBasedRlEnv, command_name: str, std: float = 0.25,
                         gate_std: float = 0.5,
                         asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """2족: 지지 다리를 쫙 펴고 나란히 세울수록 보상 (사용자 정의, 2026-11-25).

  exp(-평균(|q - q*|^2)/std^2) x (몸통이 2족 방향에 가까운 정도). 몸통이 아직 누워 있을 때는
  꺼서, 일어나는 도중 다리를 굽혀 미는 동작은 막지 않는다. std 0.25 rad: 0.1 rad 0.85, 0.25 rad 0.37.
  """
  g = _gravity(env, asset_cfg)
  k, target = _biped_target(g)
  e = torch.mean(torch.square(_support_leg_error(env, k)), -1)
  gate = torch.exp(-torch.sum(torch.square(g - target), -1) / gate_std**2)
  r = torch.exp(-e / std**2) * gate
  return torch.where(_cmd(env, command_name).mode == BIPED, r, torch.zeros_like(r))


def stance_knee_straight(env: ManagerBasedRlEnv, command_name: str, std: float = 0.2,
                         asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """2족 보행: 딛고 있는 다리는 쫙 편다 (사용자 결정, 2026-11-25). 드는 다리는 자유.

  딛는 구간 = 접촉 스케줄의 지지 구간(desired_contact, 지지 쌍만 1, 서기 명령이면 두 다리 모두).
  곧음 = 무릎 각 0 (고관절 yaw·pitch는 몸을 앞으로 보내려면 움직여야 하므로 제약하지 않는다).
  보상 = 딛는 다리들의 exp(-knee^2/std^2) 가중 평균. std 0.2 rad: 0.1 rad 0.78, 0.2 rad 0.37.
  """
  asset: Entity = env.scene[asset_cfg.name]
  cmd = _cmd(env, command_name)
  knee = asset.data.joint_pos.view(env.num_envs, NUM_LEGS, 3)[..., 2]
  w = cmd.desired_contact
  wsum = w.sum(-1)
  r = (w * torch.exp(-torch.square(knee) / std**2)).sum(-1) / wsum.clamp(min=1e-3)
  r = torch.where(wsum > 1e-3, r, torch.zeros_like(r))
  return torch.where(cmd.mode == BIPED, r, torch.zeros_like(r))


def non_support_contact(env: ManagerBasedRlEnv, command_name: str, sensor_name: str,
                        min_height: float = 0.0, max_ori_err: float = 10.0,
                        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """2족: 지지 쌍이 아닌 다리(세 번째 발 등)가 땅에 닿은 개수 (벌점용).

  min_height, max_ori_err: 거의 다 일어섰을 때(몸통 높이 > min_height, 2족 방향 오차 |g-g*| < max_ori_err)만
  센다 (사용자 결정, 2026-11-26). 일어나는 도중에는 다른 다리로 짚어도 벌점이 없다. 기본값은 항상 센다.
  """
  biped, mask = _biped_support_mask(env, command_name)
  n = ((1 - mask) * _foot_contact(env, sensor_name)).sum(-1)
  g = _gravity(env, asset_cfg)
  _, target = _biped_target(g)
  h = env.scene[asset_cfg.name].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  near_up = (h > min_height) & (torch.norm(g - target, dim=-1) < max_ori_err)
  return torch.where(biped & near_up, n, torch.zeros_like(n))
