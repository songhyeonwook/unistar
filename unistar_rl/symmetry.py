"""좌우 거울 대칭 데이터 증강 (Mittal et al., ICRA 2024 "Symmetry Considerations for Learning Task
Symmetric Robot Policies", rsl_rl Symmetry 확장).

unistar는 몸통 x-z 평면에 대해 거울 대칭이다 (다리 1<->5, 2<->4, 3<->3; 질량·질량중심 확인 2026-11-27).
PPO 미니배치마다 관측·행동을 거울로 뒤집은 표본을 덧붙여, 정책이 "왼쪽으로 돌기 = 오른쪽으로 돌기의 거울"을
배우게 한다. 롤링이 오른쪽으로만 돌고(-0.5 명령 -> -0.41) 왼쪽으로 못 도는(+0.5 -> -0.06) 치우침 대응.

거울 변환 (모두 몸통 좌표, 프레임마다):
  관절 15개   : 다리 순서 [5,4,3,2,1], yaw 부호 반대, pitch·knee 그대로 (mjcf 축으로 운동학 검증, 오차 0)
  발 패드 5개 : [중앙, (+y,+z), (+y,-z), (-y,+z), (-y,-z)] -> 정강이 y 반대 [0, 3, 4, 1, 2]
  중력·선속도 : y 반대.  각속도(유사벡터): x, z 반대
  twist       : 5족·2족 (vx, -vy, -wz), 롤링 (-vx, vy, -wz)  (롤링 진행 방향 f = 축 x 위쪽이 거울에서 반대,
                옆 = 수평 축 방향은 그대로). 즉 롤링 거울은 '앞으로+좌회전' <-> '뒤로+우회전'을 짝짓는다.
  behavior    : roll 명령 반대 (pitch 그대로)
  clock, desired_contact: 5족·2족은 다리 순서만 바꾼다. 롤링은 그대로 둔다: 롤링의 보행 시계는 걷기 패턴
                (모두 반시계 순서)에서 오고 보상·종료·동역학에 쓰이지 않는다. 다리 순서를 뒤집으면 실제로 나오지
                않는 시계 순서가 되어 거울 표본이 원본과 쉽게 구분된다 (코드 검토 2026-11-27).
  발 접촉력(월드 좌표, critic 전용): 다리·패드 순서를 바꾸고 월드 y 성분을 뒤집는다 (yaw가 균일 무작위라
                월드 반사 S_w = diag(1,-1,1)로 잡아도 된다. sign·log1p는 홀함수).
  롤링 직진 치우침(앞 -0.20 / 뒤 +0.22 rad/s)은 이 거울로 서로 짝이라 거울로는 없어지지 않는다 (K 보상 몫).
  대신 뒤로 구를 때의 조향(좌 +0.92, 우 -0.46)이 앞으로 구를 때(좌 -0.07, 우 -0.34)로 옮겨질 수 있다.
정책 입력에는 각속도가 없다 (사용자 규칙). critic·추정기 정답값에서만 쓴다.
"""
from __future__ import annotations

import torch
from tensordict import TensorDict

LEG_PERM = (4, 3, 2, 1, 0)
PAD_PERM = (0, 3, 4, 1, 2)
JOINT_PERM = tuple(3 * LEG_PERM[leg] + k for leg in range(5) for k in range(3))
JOINT_SIGN = (-1.0, 1.0, 1.0) * 5
ROLL_ONE_HOT = 2     # behavior 명령의 모드 one-hot 중 roll 자리 (gait.MODES)
BEH_ROLL = 8         # behavior 명령: [one-hot 3, freq, duty, swing_h, body_h, pitch, roll]

# 항목별 한 프레임 크기 (이력이 있으면 크기 = 이력 x 프레임)
FRAME_DIM = {
  "projected_gravity": 3, "joint_pos": 15, "joint_vel": 15, "actions": 15, "prev_actions": 15,
  "twist": 3, "behavior": 9, "clock": 10, "base_ang_vel": 3, "base_lin_vel": 3, "base_height": 1,
  "foot_height": 5, "foot_contact": 25, "foot_forces": 75, "desired_contact": 5, "foot_friction": 1,
  "base_yaw_rate": 1,
}


def _joints(x: torch.Tensor) -> torch.Tensor:
  sign = torch.tensor(JOINT_SIGN, device=x.device, dtype=x.dtype)
  return x[..., list(JOINT_PERM)] * sign


def _flip(x: torch.Tensor, idx: tuple[int, ...]) -> torch.Tensor:
  y = x.clone()
  y[..., list(idx)] = -y[..., list(idx)]
  return y


def _legs(x: torch.Tensor, per_leg: int = 1) -> torch.Tensor:
  return x.view(*x.shape[:-1], 5, per_leg)[..., list(LEG_PERM), :].reshape(x.shape)


def _mirror_frame(name: str, x: torch.Tensor, roll: torch.Tensor | None) -> torch.Tensor:
  """x: [..., 프레임 크기]. roll: [...] 롤링 모드 여부 (twist에만 필요)."""
  if name in ("projected_gravity", "base_lin_vel"):
    return _flip(x, (1,))
  if name == "base_ang_vel":
    return _flip(x, (0, 2))
  if name in ("joint_pos", "joint_vel", "actions", "prev_actions"):
    return _joints(x)
  if name == "twist":
    y = _flip(x, (2,))
    if roll is None:
      y[..., 1] = -y[..., 1]
    else:   # 롤링: vx 반대, vy 그대로 / 5족·2족: vx 그대로, vy 반대
      y[..., 0] = torch.where(roll, -y[..., 0], y[..., 0])
      y[..., 1] = torch.where(roll, y[..., 1], -y[..., 1])
    return y
  if name == "behavior":
    return _flip(x, (BEH_ROLL,))
  if name == "clock":   # [sin x5, cos x5]
    y = torch.cat([_legs(x[..., :5]), _legs(x[..., 5:])], -1)
    return y if roll is None else torch.where(roll.unsqueeze(-1), x, y)
  if name == "desired_contact":
    y = _legs(x)
    return y if roll is None else torch.where(roll.unsqueeze(-1), x, y)
  if name == "foot_height":
    return _legs(x)
  if name == "foot_contact":   # [다리 5, 패드 5]
    y = x.view(*x.shape[:-1], 5, 5)[..., list(LEG_PERM), :][..., list(PAD_PERM)]
    return y.reshape(x.shape)
  if name == "foot_forces":    # [다리 5, 패드 5, 3], 월드 좌표
    y = x.view(*x.shape[:-1], 5, 5, 3)[..., list(LEG_PERM), :, :][..., list(PAD_PERM), :].clone()
    y[..., 1] = -y[..., 1]
    return y.reshape(x.shape)
  if name in ("base_height", "foot_friction"):
    return x
  if name == "base_yaw_rate":
    return -x
  raise KeyError(f"거울 변환이 정의되지 않은 관측 항목: {name}")


def _plan(env, group: str) -> list[tuple[str, int, int, int]]:
  """(항목, 시작, 크기, 프레임 크기) 목록. 이력은 항목별로 [이력 x 프레임]이 이어 붙어 있다."""
  cache = getattr(env, "_mirror_plan", None)
  if cache is None:
    cache = {}
    env._mirror_plan = cache
  if group not in cache:
    om = env.unwrapped.observation_manager
    out, start = [], 0
    for name, dims in zip(om.active_terms[group], om.group_obs_term_dim[group]):
      size = int(torch.tensor(dims).prod().item())
      fd = FRAME_DIM[name]
      assert size % fd == 0, (group, name, size, fd)
      out.append((name, start, size, fd))
      start += size
    cache[group] = out
  return cache[group]


def mirror_group(env, group: str, x: torch.Tensor) -> torch.Tensor:
  plan = _plan(env, group)
  n = x.shape[0]
  roll = None
  for name, s, size, fd in plan:
    if name == "behavior":
      roll = x[:, s:s + size].view(n, size // fd, fd)[..., ROLL_ONE_HOT] > 0.5   # [N, 이력]
  y = torch.empty_like(x)
  for name, s, size, fd in plan:
    frames = x[:, s:s + size].view(n, size // fd, fd)
    r = roll if (roll is not None and roll.shape[1] == size // fd) else None
    y[:, s:s + size] = _mirror_frame(name, frames, r).reshape(n, size)
  return y


def mirror_obs_actions(env, obs: TensorDict | None = None, actions: torch.Tensor | None = None):
  """rsl_rl Symmetry의 data_augmentation_func: 원본 뒤에 거울 표본을 붙여 배치를 2배로 만든다."""
  obs_out, act_out = None, None
  if obs is not None:
    mirrored = obs.clone()
    for group in obs.keys():
      mirrored[group] = mirror_group(env, group, obs[group])
    obs_out = torch.cat([obs, mirrored], dim=0)
  if actions is not None:
    act_out = torch.cat([actions, _joints(actions)], dim=0)
  return obs_out, act_out
