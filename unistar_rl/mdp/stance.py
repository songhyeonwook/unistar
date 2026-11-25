"""5다리 로봇의 2족 지지 쌍 기하 (회전 대칭).

다리 i(1~5)의 방향: a_i = 36° + 72°(i-1).  인접한 두 다리(k, k+1)가 아래로 가면 2족 자세.
쌍 k(0부터, 다리 k+1과 k+2) 사이 방향 d_k = 72°(k+1):
  k=0: 1·2번(72°)  k=1: 2·3번(144°)  k=2: 3·4번(216°)  k=3: 4·5번(288°)  k=4: 5·1번(0°)
2족으로 서 있을 때 몸통 기준 중력 방향 = (cos d_k, sin d_k, 0).

구르거나 넘어진 뒤에는 어느 쌍이 아래로 오는지 달라지므로, 몸통 기준 중력과 가장 가까운
쌍을 그때그때 지지 쌍으로 쓴다 (사용자 지적, 2026-11-25).
"""
from __future__ import annotations

import math

import numpy as np
import torch

NUM_LEGS = 5
NUM_PAIRS = 5
PAIR_ANGLES = tuple(math.radians(72.0 * (k + 1)) for k in range(NUM_PAIRS))
PAIR_DIRS = tuple((math.cos(a), math.sin(a), 0.0) for a in PAIR_ANGLES)  # 몸통 기준 '아래'
PAIR_LEGS = tuple((k, (k + 1) % NUM_LEGS) for k in range(NUM_PAIRS))     # 0부터 다리 번호

WALK_POSE = (0.0, 0.3, 1.27) * NUM_LEGS          # 5족 서기 (yaw, pitch, knee) x 5
# 지지 다리를 서로 쪽으로 모으는 yaw [rad]. 36°(=0.628)면 두 다리가 나란히 수직이 되어
# 발바닥이 땅에 평평하게 닿는다 (사용자 정의: 2족 서기 = 두 발바닥 전체로 딛기, 2026-11-25).
# 발바닥 법선 = 정강이 방향이고, 2족 자세에서 다리 기울기를 바꾸는 관절은 yaw뿐이다.
SUPPORT_YAW = math.radians(36.0)
ROLL_POSE = (0.0, 0.0, 0.0) * NUM_LEGS            # 롤링: 모든 다리를 바퀴살처럼 곧게


def _biped_pose(k: int) -> tuple[float, ...]:
  """쌍 k로 설 때 관절 기본 자세: 지지 다리는 곧게 펴고 서로 쪽으로 모은다."""
  pose = list(WALK_POSE)
  a, b = PAIR_LEGS[k]
  pose[3 * a:3 * a + 3] = [+SUPPORT_YAW, 0.0, 0.0]   # 앞 번호 다리: 반시계(+)로 모음
  pose[3 * b:3 * b + 3] = [-SUPPORT_YAW, 0.0, 0.0]
  return tuple(pose)


BIPED_POSES = tuple(_biped_pose(k) for k in range(NUM_PAIRS))


def pair_masks() -> tuple[tuple[float, ...], ...]:
  out = []
  for a, b in PAIR_LEGS:
    m = [0.0] * NUM_LEGS
    m[a] = m[b] = 1.0
    out.append(tuple(m))
  return tuple(out)


PAIR_MASKS = pair_masks()


def pair_gait_offsets() -> tuple[tuple[float, ...], ...]:
  """2족 보행 위상: 지지 다리 두 개가 0, 0.5 (번갈아), 나머지는 0."""
  out = []
  for a, b in PAIR_LEGS:
    o = [0.0] * NUM_LEGS
    o[b] = 0.5
    out.append(tuple(o))
  return tuple(out)


PAIR_GAIT_OFFSETS = pair_gait_offsets()


def nearest_pair(gravity_b: torch.Tensor) -> torch.Tensor:
  """몸통 기준 중력과 가장 가까운 지지 쌍 번호 [B]."""
  dirs = torch.tensor(PAIR_DIRS, device=gravity_b.device, dtype=gravity_b.dtype)
  return torch.argmax(gravity_b @ dirs.T, dim=-1)


def biped_quat(k: int) -> np.ndarray:
  """쌍 k로 선 몸통 쿼터니언 (w, x, y, z): d_k -> -z, 윗면(+z_b) -> +x."""
  from mjlab.utils.lab_api.math import quat_from_matrix

  d = np.array(PAIR_DIRS[k])
  zb = np.array([0.0, 0.0, 1.0])
  t = np.cross(zb, d)
  body = np.column_stack([d, zb, t])
  world = np.column_stack([[0, 0, -1.0], [1.0, 0, 0], [0, 1.0, 0]])
  return quat_from_matrix(torch.tensor(world @ body.T, dtype=torch.float32)).numpy()
