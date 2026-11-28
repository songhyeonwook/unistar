"""로봇 크기에 맞춘 지형 커리큘럼.

mjlab의 terrain_levels_vel은 '타일 절반(size/2) 이상 이동하면 승급'인데, 이는 Go1
(속도 ±1 m/s, 타일 8 m) 기준이다. unistar(±0.15~0.3 m/s, 타일 3 m)는 명령을 완벽히
따라도 거의 승급하지 못하므로 승급 거리를 따로 받는다.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.scene_entity_config import SceneEntityCfg

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv


def terrain_levels_distance(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  command_name: str,
  up_distance: float,
  down_ratio: float = 0.5,
  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> dict[str, torch.Tensor]:
  """에피소드 종료 시 이동 거리로 난이도 조정.

  승급: 출발점에서 up_distance [m] 이상 멀어짐
  강등: 명령 속도로 갔어야 할 거리의 down_ratio 배도 못 감 (넘어진 경우 포함)
  """
  asset: Entity = env.scene[asset_cfg.name]
  terrain = env.scene.terrain
  assert terrain is not None
  command = env.command_manager.get_command(command_name)
  assert command is not None

  distance = torch.norm(
    asset.data.root_link_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1)
  move_up = distance > up_distance
  required = torch.norm(command[env_ids, :2], dim=1) * env.max_episode_length_s * down_ratio
  move_down = (distance < required) & ~move_up
  if env.common_step_counter == 0:  # 첫 reset에서는 위치가 의미 없음
    move_up = torch.zeros_like(move_up)
    move_down = torch.zeros_like(move_down)
  terrain.update_env_origins(env_ids, move_up, move_down)

  levels = terrain.terrain_levels.float()
  return {"mean": torch.mean(levels), "max": torch.max(levels)}


def terrain_levels_tracking(
  env: ManagerBasedRlEnv,
  env_ids: torch.Tensor,
  reward_name: str = "track_lin_vel",
  up_score: float = 0.7,
  down_score: float = 0.45,
  min_episode_ratio: float = 0.5,
) -> dict[str, torch.Tensor]:
  """에피소드 동안의 속도 추종 품질로 난이도 조정.

  명령이 4~8초마다 방향을 바꾸므로 '순 이동거리' 기준은 잘 걷는 로봇도 강등시킨다.
  대신 추종 보상의 에피소드 평균 커널값(0~1)을 쓴다.
    승급: 평균 추종 > up_score, 넘어지지 않음, 에피소드를 min_episode_ratio 이상 진행
    강등: 넘어짐(시간 초과 외 종료) 또는 평균 추종 < down_score
  """
  terrain = env.scene.terrain
  assert terrain is not None
  rm = env.reward_manager
  weight = rm.get_term_cfg(reward_name).weight
  ep_len = env.episode_length_buf[env_ids].float()
  ep_s = (ep_len * env.step_dt).clamp(min=1e-6)
  # _episode_sums = Σ raw * weight * dt  ->  평균 raw (커널값)
  score = rm._episode_sums[reward_name][env_ids] / (weight * ep_s)
  fell = env.termination_manager.terminated[env_ids]
  long_enough = ep_len >= min_episode_ratio * env.max_episode_length
  move_up = (score > up_score) & ~fell & long_enough
  move_down = (fell | (score < down_score)) & ~move_up
  if env.common_step_counter == 0:
    move_up = torch.zeros_like(move_up)
    move_down = torch.zeros_like(move_down)
  terrain.update_env_origins(env_ids, move_up, move_down)
  levels = terrain.terrain_levels.float()
  return {"mean": torch.mean(levels), "max": torch.max(levels),
          "track_score": torch.mean(score)}


class reward_ramp_from_start:
  """mjlab reward_curriculum과 같지만 단계 step을 '이 프로세스가 처음 호출된 시점'부터 센다 (2026-11-28).

  체크포인트에서 이어 학습하면 env.common_step_counter가 iteration x 24부터 시작해서 mjlab
  reward_curriculum의 단계(예: 24 x 1000)를 첫 호출에 모두 지나 버린다 -> 서보 보호 벌점이 25%가 아니라
  처음부터 100%로 들어갔다 (스모크 학습에서 확인).
  """

  def __init__(self, cfg, env):
    from mjlab.envs.mdp.curriculums import _validate_stages
    self._term_cfg = env.reward_manager.get_term_cfg(cfg.params["reward_name"])
    _validate_stages(self._term_cfg, cfg.params["reward_name"], cfg.params["stages"])
    self._start: int | None = None
    self._last = 0

  def __call__(self, env, env_ids, reward_name, stages):
    from mjlab.envs.mdp.curriculums import _apply_stages
    del env_ids, reward_name
    now = int(env.common_step_counter)
    # 첫 호출은 환경 생성 때(카운터 0)이고, 이어 학습하면 그 뒤 카운터가 iteration x 24로 뛴다.
    # 호출 사이 간격은 에피소드 길이(<= 1000 스텝)보다 작으므로 5000 넘게 뛰면 기준점을 다시 잡는다.
    if self._start is None or now - self._last > 5000:
      self._start = now
    self._last = now
    return _apply_stages(self._term_cfg, now - self._start, stages)
