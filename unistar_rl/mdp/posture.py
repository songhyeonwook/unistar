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
ROLL_GROUND_HEIGHT = 0.195  # ROLL_POSE로 원판을 세워 땅에 선 몸통 높이 [m] (deploy transitions.body_height 순기구학, 0.19497)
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
  free_leg_noise: float = 0.0, handoff_prob: float = 0.0, handoff_file: str | None = None,
  ground_prob: float = 0.0, ground_height: float = 0.0, roll_pose_prob: float = 0.0,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
  """리셋: biped_prob 확률로 2족(지지 쌍은 다섯 중 무작위), 나머지는 5족. yaw 무작위.

  roll_pose=True: 원판을 세운 채 모든 다리를 곧게 편 자세로 시작 (롤링 기준 자세와 같게 해서
  첫 스텝에 목표각이 크게 튀어 관절 과속으로 끝나는 것을 막는다).
  mid_prob: 5족 시작 중 이 비율은 '반쯤 일어선' 중간 자세에서 시작한다 (역순 커리큘럼, 2026-11-26).
    일어선 정도 s ~ U(mid_range): 몸통 방향은 5족 -> 2족 회전의 s만큼, 관절은 5족·2족 자세를 s로 보간.
    정지 상태로 놓이므로 정책이 밀어 올리지 않으면 다시 눕는다. posture_start_curriculum이 범위를 조정한다.
  handoff_prob, handoff_file: 2족 시작 중 이 비율은 자세 정책이 일어서기에 성공한 순간의 실제 상태
    (rl/collect_handoff_states.py, 속도 포함)에서 무작위 yaw로 시작한다 (2족 정책이 넘겨받기를 배우게, 2026-11-28).
  ground_prob, ground_height: 2족(롤링) 시작 중 이 비율은 BIPED_SPAWN_HEIGHT에서 떨어뜨리지 않고 땅에 선 채
    (몸통 높이 ground_height + 2~6 mm, 속도 0) 시작한다. 실기는 사람이 세워 놓거나 일어선 뒤 멈춘 상태에서 출발한다
    (deploy sim2sim roll_settled: 떨어뜨리는 시작만 배운 롤링 정책이 땅에 선 정지 상태에서 5/8 넘어짐, 2026-11-28).
  roll_pose_prob: 2족 시작 중 이 비율은 ROLL_POSE로 땅에 선 채 (몸통 ROLL_GROUND_HEIGHT + 2~6 mm, 속도 0) 시작한다.
    자세 정책이 롤링을 멈춘 상태에서 눕기(5족)·2족 서기를 배우게 (롤링 자세에서 눕기 38%, 62% 뒤집힘, 2026-11-28).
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
  if ground_prob > 0.0:
    gnd = biped & (torch.rand(n, device=dev) < ground_prob)
    h = env.scene.env_origins[env_ids, 2] + ground_height + torch.empty(n, device=dev).uniform_(0.002, 0.006)
    pos[:, 2] = torch.where(gnd, h, pos[:, 2])
  rollp = biped & (torch.rand(n, device=dev) < roll_pose_prob) if roll_pose_prob > 0.0 else torch.zeros_like(biped)
  if rollp.any():
    h = env.scene.env_origins[env_ids, 2] + ROLL_GROUND_HEIGHT + torch.empty(n, device=dev).uniform_(0.002, 0.006)
    pos[:, 2] = torch.where(rollp, h, pos[:, 2])
  robot.write_root_state_to_sim(torch.cat([pos, quat, torch.zeros(n, 6, device=dev)], -1),
                                env_ids=env_ids)
  walk_pose = torch.tensor(WALK_POSE, device=dev).expand(n, 15)
  biped_pose = torch.tensor(BIPED_POSES, device=dev)[pair]
  if roll_pose:
    biped_pose = torch.tensor(ROLL_POSE, device=dev).expand(n, 15)
  if rollp.any():
    biped_pose = torch.where(rollp.unsqueeze(-1), torch.tensor(ROLL_POSE, device=dev).expand(n, 15), biped_pose)
  qpos = walk_pose + s.unsqueeze(-1) * (biped_pose - walk_pose)
  qpos = qpos + (torch.rand(n, 15, device=dev) * 2 - 1) * joint_noise
  if free_leg_noise > 0.0:
    # 2족 시작 때 공중 다리 3개를 무작위 자세로 (2026-11-27): 자세 전환 정책이 일어선 직후 공중 다리는
    # 기본 자세에서 ~1.4 rad 벗어나 있고, 그 상태로 넘겨받은 2족 정책은 다리를 급히 되돌리다 0.3 s 만에 넘어졌다.
    free = (1.0 - torch.tensor(PAIR_MASKS, device=dev)[pair].repeat_interleave(3, -1)) * (biped & ~rollp).float().unsqueeze(-1)
    qpos = qpos + free * (torch.rand(n, 15, device=dev) * 2 - 1) * free_leg_noise
    lim = robot.data.joint_pos_limits[env_ids]
    qpos = torch.maximum(torch.minimum(qpos, lim[..., 1]), lim[..., 0])
  qvel = torch.zeros_like(qpos)
  if handoff_prob > 0.0 and handoff_file is not None:
    ho = biped & (torch.rand(n, device=dev) < handoff_prob)
    if ho.any():
      cache = env.__dict__.setdefault("_handoff_states", {})
      if handoff_file not in cache:
        cache[handoff_file] = torch.load(handoff_file, map_location=dev, weights_only=False)["states"].to(dev)
      S = cache[handoff_file]
      m = int(ho.sum().item())
      row = S[torch.randint(0, S.shape[0], (m,), device=dev)]
      y = (torch.rand(m, device=dev) * 2 - 1) * math.pi
      qy = torch.stack([torch.cos(y / 2), torch.zeros_like(y), torch.zeros_like(y), torch.sin(y / 2)], -1)
      cy, sy = torch.cos(y), torch.sin(y)

      def rot(v: torch.Tensor) -> torch.Tensor:   # 월드 z축 yaw 회전
        return torch.stack([cy * v[:, 0] - sy * v[:, 1], sy * v[:, 0] + cy * v[:, 1], v[:, 2]], -1)

      ids = env_ids[ho]
      p_ = env.scene.env_origins[ids].clone()
      p_[:, 2] += row[:, 2]
      root = torch.cat([p_, quat_mul(qy, row[:, 3:7]), rot(row[:, 7:10]), rot(row[:, 10:13])], -1)
      robot.write_root_state_to_sim(root, env_ids=ids)
      qpos[ho] = row[:, 13:28]
      qvel[ho] = row[:, 28:43]
  robot.write_joint_state_to_sim(qpos, qvel, env_ids=env_ids)
  # 중간 자세에서 시작해 첫 명령이 2족인 에피소드의 성공 비율을 커리큘럼이 본다 (posture_success가 누적)
  tr = env.__dict__.get("_posture_mid_track")
  if tr is None:
    B = env.num_envs
    tr = {"track": torch.zeros(B, dtype=torch.bool, device=dev),
          "ok": torch.zeros(B, device=dev), "n": torch.zeros(B, device=dev),
          "reach": torch.zeros(B, dtype=torch.bool, device=dev)}
    env.__dict__["_posture_mid_track"] = tr
  tr["track"][env_ids] = mid
  tr["ok"][env_ids] = 0.0
  tr["n"][env_ids] = 0.0
  tr["reach"][env_ids] = False
  # stood_up 종료용: 낮은 자세(엎드림·중간)에서 시작했는지, 안정 자세 연속 스텝 수
  su = env.__dict__.get("_stood_up")
  if su is None:
    su = {"was_low": torch.zeros(env.num_envs, dtype=torch.bool, device=dev),
          "count": torch.zeros(env.num_envs, device=dev)}
    env.__dict__["_stood_up"] = su
  su["was_low"][env_ids] = ~biped
  su["count"][env_ids] = 0.0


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
    # 최종 목표(기준 자세 + 행동) 범위. mjlab의 cfg.clip은 기준 자세를 더하기 전(5족 기준)에 잘라서
    # 2족 지지 무릎(기준 -1.27 이동) 목표가 -2.96 rad까지 나갈 수 있다 -> 기준 자세를 더한 뒤에 자른다.
    self._target_lo = self._target_hi = None
    if cfg.target_clip is not None:
      from mjlab.utils.lab_api.string import resolve_matching_names_values
      idx, _, vals = resolve_matching_names_values(cfg.target_clip, self._target_names)
      lo = torch.full((15,), -float("inf"), device=self.device)
      hi = torch.full((15,), float("inf"), device=self.device)
      v = torch.tensor(vals, device=self.device, dtype=torch.float)
      lo[idx], hi[idx] = v[:, 0], v[:, 1]
      self._target_lo, self._target_hi = lo, hi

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
    if self._target_lo is not None:
      self._processed_actions = torch.clamp(self._processed_actions, self._target_lo, self._target_hi)


@dataclass(kw_only=True)
class ModeJointPositionActionCfg(JointPositionActionCfg):
  command_name: str = "behavior"
  blend_time: float = 0.3   # 모드 전환 시 기준 자세 이동 시정수 [s]
  target_clip: dict[str, tuple[float, float]] | None = None   # 최종 목표 관절각 범위 (robot.JOINT_TARGET_CLIP)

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
  # 서 있음 = 높이 > 0.17 m 이고 2족 방향 오차 < 0.35. 엄격한 성공(지지 관절 6개 모두 0.2 rad 이내)은
  # 학습 중 행동 잡음(약 0.2 rad)에 묻혀 0.1%대라 커리큘럼 기준으로 못 쓴다 (자세 v6·v7, 2026-11-27).
  stand = (h > 0.17) & (torch.norm(g - _biped_target(g)[1], dim=-1) < 0.35)
  if tr is not None and "reach" in tr:
    # 도달 = 2족 명령 구간 시작 1.5 s 뒤에도 서 있음 (거의 선 자세 시작은 시작 순간 바로 '서 있음'이므로)
    tr["reach"] |= stand & tr["track"] & (tr["n"] >= 75)
  hs = env.__dict__.get("_posture_hold_stats")   # 보조 힘 커리큘럼용: 2족 명령 스텝 중 '서 있음' 비율
  if hs is not None:
    b = mode == BIPED
    hs["ok"] += (stand & b).float().sum().item()
    hs["n"] += b.float().sum().item()
  log = env.extras.setdefault("log", {})
  for m, name in ((WALK, "walk"), (BIPED, "biped")):
    sel = mode == m
    if sel.any():
      log[f"Metrics/posture_ok_{name}"] = ok[sel].float().mean()
  return ok.float()


def stood_up(env: ManagerBasedRlEnv, command_name: str = "behavior", hold_s: float = 0.3,
             min_height: float = 0.18, max_ori_err: float = 0.3, max_leg_err: float = 0.3,
             max_lin_vel: float = 0.15, max_ang_vel: float = 1.0, low_height: float = 0.12,
             max_free_err: float | None = None, sole_tol_deg: float | None = None,
             sensor_name: str = "feet_contact",
             asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """일어서기 성공 종료 (2026-11-27, 자세 v8): 2족 명령 중 낮은 자세에서 일어나 '2족 정책에 넘겨줄 수 있는' 자세를
  hold_s 동안 유지하면 에피소드를 끝낸다 (성공 보너스는 보상 terminated_by('stood_up')).

  넘겨줄 수 있는 자세: 높이 > min_height, 2족 방향 오차 < max_ori_err, 지지 다리 관절 오차 < max_leg_err,
  두 지지 발 접지, 몸통 선속도 < max_lin_vel, 각속도 < max_ang_vel. 서 있기·걷기는 2족 정책이 맡는다
  (Lee et al. 2019 ANYmal 넘어짐 복구, HumanUP처럼 일어서기와 이동을 다른 정책으로). 자세 정책을 2족 정책으로
  시작해도 자세 과제 학습 중 균형 능력을 잃었다 (v7: 2족 자세 시작 8 s 유지 8%).
  낮은 자세 = 엎드림·중간 자세 시작이거나 에피소드 중 높이 < low_height (2족 자세 시작은 눕고 다시 일어나야 성공).
  """
  su = env.__dict__.get("_stood_up")
  if su is None:
    return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
  asset: Entity = env.scene[asset_cfg.name]
  g = _gravity(env, asset_cfg)
  k, tgt = _biped_target(g)
  h = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  # 낮은 자세 = 배가 아래로 엎드림 (원판을 세운 채 가장자리로 앉았다 서는 꼼수는 제외, 코드 검토 2026-11-28)
  su["was_low"] |= (h < low_height) & (g[:, 2] < -0.8)
  mask = torch.tensor(PAIR_MASKS, device=env.device)[k]
  contact = _foot_contact(env, sensor_name)
  ok = ((_cmd(env, command_name).mode == BIPED) & su["was_low"]
        & (h > min_height) & (torch.norm(g - tgt, dim=-1) < max_ori_err)
        & (_support_leg_error(env, k).amax(-1) < max_leg_err)
        & ((mask * contact).sum(-1) >= 2)
        & (torch.norm(asset.data.root_link_lin_vel_w, dim=-1) < max_lin_vel)
        & (torch.norm(asset.data.root_link_ang_vel_w, dim=-1) < max_ang_vel))
  if sole_tol_deg is not None:
    # 지지 발바닥도 평평 (코드 검토 2026-11-28: 검사가 없어 넘겨주기 상태의 98%가 20° 넘게 기울어 있었다)
    feet = SceneEntityCfg("robot", site_names=tuple(f"foot_{i}" for i in range(1, NUM_LEGS + 1)))
    feet.resolve(env.scene)
    ok = ok & ((_sole_down_cos(env, feet) > math.cos(math.radians(sole_tol_deg))) | (mask == 0)).all(-1)
  if max_free_err is not None:
    # 공중 다리 3개도 2족 기본 자세 근처 (2족 정책이 넘겨받아 급히 되돌리다 넘어지지 않게, 2026-11-27)
    pose = torch.tensor(BIPED_POSES, device=env.device)[k]
    free = 1.0 - mask.repeat_interleave(3, -1)
    ok = ok & (((asset.data.joint_pos - pose).abs() * free).amax(-1) < max_free_err)
  su["count"] = torch.where(ok, su["count"] + 1.0, torch.zeros_like(su["count"]))
  done = su["count"] >= max(1, round(hold_s / env.step_dt))   # 정수 스텝 비교 (float 반올림으로 1스텝 더 걸리던 것)
  tr = env.__dict__.get("_posture_mid_track")
  if tr is not None and "reach" in tr:
    tr["reach"] |= done & tr["track"]
  return done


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
  step_max: float = 0.7, behavior_name: str = "behavior",
  force: float = 1.5, torque: float = 0.03, push_v: float = 0.15,
  up: float = 0.6, down: float = 0.4, delta: float = 0.01, update_every: int = 24,
  swing_easy: tuple[float, float] = (0.005, 0.015), swing_full: tuple[float, float] = (0.015, 0.035),
  duty_easy: tuple[float, float] = (0.65, 0.75), duty_full: tuple[float, float] = (0.55, 0.65),
  freq_easy: tuple[float, float] | None = None, freq_full: tuple[float, float] = (1.5, 2.5),
  step_min: float = 0.0, comp_up: float | None = None, comp_down: float | None = None,
  p_init: float = 0.0, p_resume: float | None = None,
) -> dict[str, torch.Tensor]:
  """2족 보행 단계적 학습: 서기 -> 제자리 걸음 -> 걷기 -> 외란 (사용자 지시 2026-11-25, F·G 2026-11-26).

  진행도 p(0~1)는 에피소드 평균 생존 비율(길이/최대)로 조정한다: > up 이면 +delta, < down 이면 -delta
  (update_every 스텝마다 한 번). 기준은 0.8/0.5였으나 걷기 명령이 나오면 생존 0.5~0.67이라 진행도가
  0.1에 6000 it 정체 -> 0.6/0.4 (G).
    p 0~1/3   : 제자리 걸음 비율 0 -> step_max (속도 0이어도 보행 시계로 두 발을 번갈아 듦, F).
                서기만 하던 정책은 한 발 서기를 연습할 기회가 없어 걷기 명령에 바로 넘어졌다.
    p 1/3~2/3 : 걷기 명령 비율·범위 0 -> 최대 (서기 비율 100% -> standing_min)
    p 2/3~1   : 외란(지속 힘·순간 밀기) 0 -> 최대
  제자리 걸음 난이도 (N, 2026-11-27): 1단계에서 발 드는 높이 swing_easy -> swing_full,
  지지 비율 duty_easy -> duty_full (두 발 동시 지지 30~50% -> 10~30%). 처음부터 1.5~3.5 cm 높이·짧은
  이중 지지로 하자 제자리 걸음이 약 2 s 만에 넘어져 4000 it 동안 1단계에 정체했다(model_11997).
  스케줄 준수 조건 (N2, 2026-11-27): 생존만 보면 발을 안 들고 서 있는 정책도 진행도가 올랐다
  (model_15996: 진행도 0.89, 한 발 지지 0%). comp_up이 주어지면 '발을 들어야 할 때 실제로 뗀 비율'
  (biped_swing_unloaded가 누적)이 comp_up 이상이어야 올리고, comp_down 미만이면 내린다 (WTW: 접촉 준수 0.9).
  step_min: 진행도 0에서도 제자리 걸음 명령 비율 (처음부터 발 들기를 연습).
  """
  # p_init: 이어 학습할 때 이전 진행도에서 시작 (진행도는 프로세스 안에만 있어 재시작하면 0이 된다)
  st = env.__dict__.setdefault("_biped_curr", {"p": float(p_init), "last": 0, "surv": [], "m": 0.0,
                                               "cn": 0.0, "cd": 0.0, "c": -1.0, "prev": 0})
  # p_resume: 이어 학습(카운터가 한 번에 5000 넘게 뜀)을 감지하면 진행도를 p_resume에서 (환경변수 없이도, 2026-11-28:
  # v1·v2 이어 학습이 0부터 다시 올라 500~1000 it를 쉬운 단계에서 보냈다). 롤링 roll_progress_curriculum과 같다.
  if p_resume is not None and env.common_step_counter - st["prev"] > 5000:
    st["p"] = max(st["p"], p_resume)
    st["last"] = env.common_step_counter
    # 이어 학습 직후 한 에피소드 길이 동안은 넘어져 일찍 끝난 에피소드만 집계돼 생존이 낮게 보인다
    # (2족 v3: 0.85 -> 0.35, 롤링 v2: 0.9 -> 0.14) -> 그동안 진행도를 바꾸지 않는다
    st["warm_until"] = env.common_step_counter + int(env.max_episode_length)
    st["surv"].clear()
  st["prev"] = env.common_step_counter
  if env.common_step_counter < st.get("warm_until", 0):
    st["surv"].clear()
    if "track" in st:
      st["track"].clear()
    st["last"] = env.common_step_counter        # 이 동안은 진행도 갱신 안 함 (아래 갱신 조건이 성립하지 않게)
  if env_ids is not None and len(env_ids) > 0 and env.common_step_counter > 0:
    surv = env.episode_length_buf[env_ids].float() / env.max_episode_length
    st["surv"].append(surv.mean().item())
    ss = env.__dict__.get("_biped_step_stats")
    if ss is not None:
      st["cn"] += ss["num"][env_ids].sum().item()
      st["cd"] += ss["den"][env_ids].sum().item()
      ss["num"][env_ids] = 0.0
      ss["den"][env_ids] = 0.0
  if env.common_step_counter - st["last"] >= update_every and st["surv"]:
    st["m"] = sum(st["surv"]) / len(st["surv"])
    st["c"] = st["cn"] / st["cd"] if st["cd"] > 1.0 else -1.0     # -1 = 아직 발 들기 명령 없음
    st["surv"].clear()
    st["cn"], st["cd"] = 0.0, 0.0
    st["last"] = env.common_step_counter
    has_c = comp_up is not None and st["c"] >= 0.0
    comp_ok = (not has_c) or st["c"] > comp_up
    comp_bad = has_c and comp_down is not None and st["c"] < comp_down
    if st["m"] > up and comp_ok:
      st["p"] = min(1.0, st["p"] + delta)
    elif st["m"] < down or comp_bad:
      st["p"] = max(0.0, st["p"] - delta)
  p = st["p"]
  s_, c, d = (min(max(3 * p - i, 0.0), 1.0) for i in range(3))   # 제자리 걸음, 걷기 명령, 외란 단계

  bcfg = _cmd(env, behavior_name).cfg
  bcfg.step_in_place_prob = step_min + (step_max - step_min) * s_
  lerp = lambda a, b: tuple(x + (y - x) * s_ for x, y in zip(a, b))  # noqa: E731
  bcfg.swing_height_range = lerp(swing_easy, swing_full)
  bcfg.biped_duty_range = lerp(duty_easy, duty_full)
  if freq_easy is not None:   # 쉬운 단계는 느리게: 높은 duty에서도 스윙 시간이 짧아지지 않게 (코드 검토 2026-11-27)
    bcfg.biped_freq_range = lerp(freq_easy, freq_full)
  twist = env.command_manager.get_term("twist").cfg
  twist.ranges.lin_vel_x = (-lin_x * c, lin_x * c)
  twist.ranges.lin_vel_y = (-lin_y * c, lin_y * c)
  twist.ranges.ang_vel_z = (-ang_z * c, ang_z * c)
  twist.rel_standing_envs = 1.0 - (1.0 - standing_min) * c
  _set_disturbance(env, d, force, torque, push_v)
  dev = env.device
  return {"progress": torch.tensor(p, device=dev), "step_in_place": torch.tensor(bcfg.step_in_place_prob, device=dev),
          "command_scale": torch.tensor(c, device=dev), "disturbance_scale": torch.tensor(d, device=dev),
          "survival": torch.tensor(st["m"], device=dev),
          "step_compliance": torch.tensor(st["c"], device=dev),
          "swing_height_max": torch.tensor(bcfg.swing_height_range[1], device=dev),
          "duty_min": torch.tensor(bcfg.biped_duty_range[0], device=dev)}


def posture_start_curriculum(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor,
  mid_prob: float = 0.5, s_min_start: float = 0.8,
  up: float = 0.5, down: float = 0.25, delta: float = 0.02, update_every: int = 24,
  event_name: str = "reset_posture", metric: str = "hold",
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
    if metric == "reach":
      # 도달 기준 (2026-11-27): 성공 자세에 한 번이라도 닿은 비율. 유지율(hold)은 거의 0이라
      # s_min이 0.8에 머물러 엎드림에서 일어나기를 한 번도 연습하지 못했다 (자세 v2).
      was = tr["n"][env_ids] > 0
      st["ok"] += (tr["reach"][env_ids] & was).float().sum().item()
      st["n"] += was.float().sum().item()
    else:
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


def stand_assist_force(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, max_force: float,
                       command_name: str = "behavior",
                       asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", body_names=("base_link",))) -> None:
  """일어서기 보조 힘 (HoST, Huang et al. 2025 '수직으로 당기는 힘 커리큘럼'): 2족 명령 중 몸통을 월드 위로
  max_force x level 만큼 당긴다. level은 posture_assist_curriculum이 1 -> 0으로 줄인다 (학습 보조, 최종 0).
  매 스텝 다시 쓴다 (xfrc_applied는 다음 쓰기까지 유지)."""
  del env_ids
  level = env.__dict__.get("_stand_assist_level", 1.0)
  asset: Entity = env.scene[asset_cfg.name]
  on = (_cmd(env, command_name).mode == BIPED).float() * (level * max_force)
  n_b = len(asset_cfg.body_ids) if isinstance(asset_cfg.body_ids, list) else 1
  forces = torch.zeros(env.num_envs, n_b, 3, device=env.device)
  forces[:, 0, 2] = on
  asset.write_external_wrench_to_sim(forces, torch.zeros_like(forces), body_ids=asset_cfg.body_ids)


def posture_assist_curriculum(
  env: ManagerBasedRlEnv, env_ids: torch.Tensor, level_start: float = 1.0,
  up: float = 0.45, down: float = 0.2, delta: float = 0.005, update_every: int = 24,
) -> dict[str, torch.Tensor]:
  """보조 힘 세기 커리큘럼: 2족 명령 스텝 중 '서 있음'(높이 > 0.17, 2족 방향 오차 < 0.35) 비율이 up보다 높으면
  줄이고, down보다 낮으면 늘린다. 비율은 posture_success가 누적한다."""
  del env_ids
  st = env.__dict__.setdefault("_assist_curr", {"last": 0, "m": 0.0})
  env.__dict__.setdefault("_stand_assist_level", level_start)
  hs = env.__dict__.setdefault("_posture_hold_stats", {"ok": 0.0, "n": 0.0})
  if env.common_step_counter - st["last"] >= update_every and hs["n"] > 0:
    st["m"] = hs["ok"] / hs["n"]
    hs["ok"], hs["n"] = 0.0, 0.0
    st["last"] = env.common_step_counter
    lv = env.__dict__["_stand_assist_level"]
    if st["m"] > up:
      lv = max(0.0, lv - delta)
    elif st["m"] < down:
      lv = min(1.0, lv + delta)
    env.__dict__["_stand_assist_level"] = lv
  dev = env.device
  return {"level": torch.tensor(env.__dict__["_stand_assist_level"], device=dev),
          "biped_ok_rate": torch.tensor(st["m"], device=dev)}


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
  delta: float = 0.01, update_every: int = 24, p_resume: float | None = None,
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
  st = env.__dict__.setdefault("_roll_curr", {"p": 0.0, "last": 0, "surv": [], "track": [], "m": 0.0, "t": 0.0,
                                             "prev": 0})
  # 이어 학습(resume)하면 common_step_counter가 iteration x 24로 한 번에 뛴다. 진행도는 체크포인트에 없어서
  # 0부터 다시 오르느라 수백 iteration 동안 쉬운 분포만 봤다 (2026-11-28) -> 뛰면 p_resume에서 시작.
  if p_resume is not None and env.common_step_counter - st["prev"] > 5000:
    st["p"] = max(st["p"], p_resume)
    st["last"] = env.common_step_counter
    # 이어 학습 직후 한 에피소드 길이 동안은 넘어져 일찍 끝난 에피소드만 집계돼 생존이 낮게 보인다
    # (2족 v3: 0.85 -> 0.35, 롤링 v2: 0.9 -> 0.14) -> 그동안 진행도를 바꾸지 않는다
    st["warm_until"] = env.common_step_counter + int(env.max_episode_length)
    st["surv"].clear()
  st["prev"] = env.common_step_counter
  if env.common_step_counter < st.get("warm_until", 0):
    st["surv"].clear()
    if "track" in st:
      st["track"].clear()
    st["last"] = env.common_step_counter        # 이 동안은 진행도 갱신 안 함 (아래 갱신 조건이 성립하지 않게)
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
                      asset_cfg: SceneEntityCfg, power: float = 4.0,
                      gate_std: float | None = 0.5, schedule_aware: bool = False) -> torch.Tensor:
  """2족: 지지 발이 땅에 닿아 있고 발바닥이 평평할수록 보상 (0~1, 두 발 평균).

  평평함 = cos(발바닥 법선과 아래 방향 사이 각)^power. power 4: 10° 0.94, 20° 0.78, 36° 0.43.
  gate_std: 몸통이 2족 방향에 가까운 정도 exp(-|g - g*|^2/gate_std^2)를 곱한다 (H, 2026-11-26).
    없을 때는 5족으로 엎드려 있어도 발바닥이 평평해 초당 1.46을 받아, 2족 명령에 눕는 것이 덜 손해였다.
  """
  biped, mask = _biped_support_mask(env, command_name)
  contact = _foot_contact(env, sensor_name)
  flat = torch.clamp(_sole_down_cos(env, asset_cfg), min=0.0) ** power
  if schedule_aware:
    # 2족 보행 (2026-11-27): 접촉 스케줄의 지지 구간인 발만 센다. 이전에는 스윙이어야 할 발도 딛고 있으면
    # 보상(+0.5/s)을 받아, 발을 들면 초당 약 0.4를 잃었다 (서기 +7.32 vs 제자리 걸음 +6.97의 원인).
    w = mask * _cmd(env, command_name).desired_contact
    r = (w * contact * flat).sum(-1) / w.sum(-1).clamp(min=1e-3)
  else:
    r = (mask * contact * flat).sum(-1) / 2.0
  if gate_std is not None:
    g = _gravity(env, asset_cfg)
    _, target = _biped_target(g)
    r = r * torch.exp(-torch.sum(torch.square(g - target), -1) / gate_std**2)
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


def biped_swing_unloaded(env: ManagerBasedRlEnv, command_name: str, sensor_name: str,
                         asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """2족 보행: 지지 쌍 두 발의 접촉 스케줄 일치율 (0~1, 양의 보상, 2026-11-27).

  값 = 두 발 평균 [(1 - C_des)(1 - 접촉) + C_des * 접촉]  (WTW·Humanoid-Gym식 대칭 접촉 일치).
  스윙 구간에 떼면 +, 지지 구간에 디디면 +. 가만히 서기 명령(C_des = 1)이면 두 발 딛기가 1.
  제자리 걸음 명령에서 서 있기만 하면 약 1 - (1 - duty) = 0.6~0.7, 스케줄대로 디디면 1.
  근거: 기준 궤적 없는 2족 학습은 모두 '발을 떼야만 받는 양의 보상'을 둔다 (Booster T1 feet_swing,
    legged_gym Cassie no_fly, Isaac Lab feet_air_time_positive_biped, Humanoid-Gym contact match).
    벌점만 있으면 두 발을 붙인 채 서 있는 쪽이 이득이었다 (model_15996).
  (첫 버전은 스윙 발만 num/den으로 정규화해, 두 발 지지 구간에 발을 떼거나 두 발을 다 띄우는 쪽이
   초당 0.3~0.5 더 받았다 -> 대칭 일치로 바꿈. 코드 검토 2026-11-27)
  발 궤적·높이는 정하지 않는다 (사용자 규칙: 사인 목표 금지). 접촉 스케줄만 쓴다.
  커리큘럼용 '스케줄 준수'(스윙 구간에 실제로 뗀 비율)를 env별로 누적한다 (biped_progress_curriculum).
  """
  cmd = _cmd(env, command_name)
  biped, mask = _biped_support_mask(env, command_name)
  contact = _foot_contact(env, sensor_name)
  c_des = cmd.desired_contact
  match = (1.0 - c_des) * (1.0 - contact) + c_des * contact
  r = (mask * match).sum(-1) / mask.sum(-1).clamp(min=1.0)
  sw = (1.0 - c_des) * mask
  stepping = biped & ~cmd.still
  st = env.__dict__.get("_biped_step_stats")
  if st is None or st["num"].shape[0] != env.num_envs:
    st = {"num": torch.zeros(env.num_envs, device=env.device), "den": torch.zeros(env.num_envs, device=env.device)}
    env.__dict__["_biped_step_stats"] = st
  st["num"] += torch.where(stepping, (sw * (1.0 - contact)).sum(-1), torch.zeros_like(r))
  st["den"] += torch.where(stepping, sw.sum(-1), torch.zeros_like(r))
  return torch.where(biped, r, torch.zeros_like(r))


def biped_gait_violation(env: ManagerBasedRlEnv, command_name: str, sensor_name: str) -> torch.Tensor:
  """2족 발 들기 명령 중 접촉 스케줄 위반 정도 (0~1, 벌점용, 2026-11-27).

  값 = 1 - (지지 쌍 대칭 접촉 일치율), 제자리 걸음·걷기 명령(still 아님)일 때만. 서기 명령이면 0.
  양의 보상(swing_unloaded)만 키우면 '살아 있는 가치'도 같이 커져서, 발을 들다 넘어지는 위험 대비 이득 비율이
  거의 그대로다. 실제로 v2(+5)는 발 들기 준수가 0.42 -> 0.17로 떨어지며 서 있기로 돌아갔다.
  WTW(위반 시 양의 보상 전체를 exp로 줄임)·CyberDog2(동적 배율)처럼, 명령을 무시하고 서 있는 상태 자체의
  가치를 낮춘다: 서 있기 1 - 0.65 = 0.35, 스케줄대로 0.06 (kappa 평활 때문에 0이 아님).
  """
  cmd = _cmd(env, command_name)
  biped, mask = _biped_support_mask(env, command_name)
  contact = _foot_contact(env, sensor_name)
  c_des = cmd.desired_contact
  match = (mask * ((1.0 - c_des) * (1.0 - contact) + c_des * contact)).sum(-1) / mask.sum(-1).clamp(min=1.0)
  v = 1.0 - match
  return torch.where(biped & ~cmd.still, v, torch.zeros_like(v))


def biped_free_leg_pose(env: ManagerBasedRlEnv, command_name: str, std: float = 0.8, min_height: float = 0.15,
                        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """2족으로 서 있을 때 공중 다리 3개가 2족 기본 자세(BIPED_POSES)에 가까울수록 보상 (0~1, 2026-11-28).

  exp(-(공중 다리 관절 최대 오차)^2 / std^2), 2족 명령이고 높이 > min_height일 때만. 일어선 직후 공중 다리가
  ~1.4 rad 벗어나 있으면 넘겨받은 2족 정책이 다리를 급히 되돌리다 넘어진다. std 0.8: 1.4 rad 0.05, 0.9 rad 0.28,
  0.5 rad 0.68. (성공 종료 조건만으로는 한 번도 만족하지 못해 신호가 없었다, 자세 v11)
  """
  asset: Entity = env.scene[asset_cfg.name]
  g = _gravity(env, asset_cfg)
  k, _ = _biped_target(g)
  pose = torch.tensor(BIPED_POSES, device=env.device)[k]
  free = 1.0 - torch.tensor(PAIR_MASKS, device=env.device)[k].repeat_interleave(3, -1)
  err = ((asset.data.joint_pos - pose).abs() * free).amax(-1)
  h = asset.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  r = torch.exp(-torch.square(err) / std**2)
  on = (_cmd(env, command_name).mode == BIPED) & (h > min_height)
  return torch.where(on, r, torch.zeros_like(r))


def handoff_reset(env: ManagerBasedRlEnv, env_ids: torch.Tensor, action_name: str = "joint_pos") -> None:
  """정책을 바꿀 때(자세 -> 2족 넘겨주기) 리셋 직후와 같은 입력·행동 상태로 맞춘다 (2026-11-28, 코드 검토).

  2족 정책은 리셋 직후를 이렇게 학습했다: (1) 관절 목표 기준(ModeJointPositionAction._delta)이 '현재 관절각'에서
  출발해 0.3 s 시정수로 2족 기본 자세로 옮겨 감, (2) 직전 행동 a_t, a_t-1 = 0, (3) 관측 이력 30프레임 = 현재 프레임.
  넘겨줄 때 이걸 맞추지 않으면 기준이 이미 2족 기본 자세라 관절 목표가 0.3~0.9 rad 튀어 넘어졌다.
  실기 배포 코드도 정책을 바꿀 때 같은 세 가지를 하면 된다.
  """
  term = env.action_manager.get_term(action_name)
  robot: Entity = env.scene["robot"]
  term._delta[env_ids] = robot.data.joint_pos[env_ids][:, term._target_ids] - term._offset[env_ids]
  am = env.action_manager
  for buf in ("_action", "_prev_action", "_prev_prev_action"):
    if hasattr(am, buf):
      getattr(am, buf)[env_ids] = 0.0
  env.observation_manager.compute(update_history=True, env_ids=env_ids)


def terminated_by(env: ManagerBasedRlEnv, term_name: str) -> torch.Tensor:
  """특정 종료 항목으로 끝났는지 (0/1). 종료 원인별로 벌점을 다르게 줄 때 쓴다.
  평가 스크립트가 그 종료 항목을 뺐으면 0."""
  tm = env.termination_manager
  if term_name not in tm._term_dones:
    return torch.zeros(env.num_envs, device=env.device)
  return tm.get_term(term_name).float()


def biped_lin_progress(env: ManagerBasedRlEnv, command_name: str, min_cmd: float = 0.02, tau: float = 0.5,
                       asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """2족 진행 보상: 2족 기준 (앞, 왼쪽) 속도의 명령 방향 성분 / 명령 크기, 0~1 (5족 lin_vel_progress와 같은 식).
  명령이 작아(<= 0.1 m/s) 정밀 추종 std 0.1에서는 서 있어도 보상 대부분을 받는다.
  속도는 시정수 tau(약 한 보행 주기) 지수 평균을 쓴다: 순간 속도를 0~1로 자르면 제자리에서 앞뒤로
  흔들기만 해도 앞으로 가는 반주기만 보상받는다 (코드 검토 2026-11-27)."""
  asset: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)[:, :2]
  f, l = _biped_heading(asset)
  v = asset.data.root_link_lin_vel_w[:, :2]
  vb = torch.stack([(v * f).sum(-1), (v * l).sum(-1)], -1)
  ema = env.__dict__.get("_biped_v_ema")
  if ema is None or ema.shape != vb.shape:
    ema = vb.clone()
  fresh = (env.episode_length_buf <= 1).unsqueeze(-1)
  ema = torch.where(fresh, vb, ema + min(1.0, env.step_dt / tau) * (vb - ema))
  env.__dict__["_biped_v_ema"] = ema
  mag = torch.norm(cmd, dim=-1)
  r = (ema * cmd).sum(-1) / mag.clamp(min=min_cmd) ** 2
  return torch.where(mag < min_cmd, torch.zeros_like(mag), r.clamp(0.0, 1.0))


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
