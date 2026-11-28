"""actor 관측: 한 프레임 85차원 + 30프레임 이력 (SPEC 3장).

프레임 항목 순서 (walk_env_cfg.py actor_terms):
  projected_gravity 3 | joint_pos 15 (q - WALK_POSE) | joint_vel 15 | actions 15 (a_t 원값) |
  prev_actions 15 (a_{t-1}) | twist 3 | behavior 9 | clock 10
이력 배치: 항목 우선(term-major), 각 항목 안에서 오래된 것 -> 최신 (mjlab CircularBuffer + 평탄화).
리셋(정책 활성화) 때: 첫 프레임을 30칸 모두에 복사 (a_t = a_{t-1} = 0인 프레임).
잡음은 넣지 않는다 (학습 때만).

관측 지연 (SPEC 3.3): 학습은 중력 0~1 스텝, 관절 속도 1 스텝(20 ms) 지연을 넣었다 (json obs.train_delays).
런타임은 기본으로 지연을 흉내 내지 않는다 (실기 센서는 원래 늦다: XL330 Present Velocity 필터 약 30 ms, BAM).
관절 속도만 joint_vel_pad_steps (runtime.yaml obs, 0 또는 1)로 그만큼 이전 정책 스텝의 측정값을 넣을 수 있다
(실측 지연 hw_check vel_lag가 10 ms 미만일 때 1). mjlab DelayBuffer와 같은 규칙: 활성화(리셋) 프레임은 지금 값,
그 뒤로는 pad 스텝 전 값 (활성화 뒤 쌓인 값이 모자라면 가장 오래된 값).
"""
from __future__ import annotations

import numpy as np

DOWN_WORLD = np.array([0.0, 0.0, -1.0])


def quat_to_rotmat(q_wxyz) -> np.ndarray:
  """단위 쿼터니언 (w, x, y, z) -> 회전 행렬 (몸통 -> 월드)."""
  w, x, y, z = np.asarray(q_wxyz, dtype=np.float64) / np.linalg.norm(q_wxyz)
  return np.array([
    [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
    [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
    [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
  ])


def projected_gravity(q_wxyz, down_world=DOWN_WORLD) -> np.ndarray:
  """몸통 기준 중력 단위벡터 g_b = R_wbᵀ · ĝ_world (mjlab projected_gravity_b와 같은 정의).

  down_world: 쿼터니언 기준 월드 좌표의 '아래' (z 위쪽 좌표 (0,0,-1), NED라면 (0,0,1))."""
  return quat_to_rotmat(q_wxyz).T @ np.asarray(down_world, dtype=np.float64)


class ObsBuilder:
  def __init__(self, spec: dict, joint_vel_pad_steps: int = 0):
    o = spec["obs"]
    self.joint_vel_pad = int(joint_vel_pad_steps)
    if self.joint_vel_pad < 0:
      raise ValueError(f"joint_vel_pad_steps {self.joint_vel_pad} < 0")
    self._vel_hist: list[np.ndarray] = []     # 활성화 뒤 관절 속도 원값 (지난 스텝들, 최대 pad개)
    self._vel_in: np.ndarray | None = None     # 이번 frame()의 원값
    if o["layout"] != "term_major_oldest_first":
      raise ValueError(f"지원하지 않는 관측 배치: {o['layout']}")
    self.terms = [(name, int(dim)) for name, dim in o["terms"]]
    self.history = int(o["history_length"])
    self.frame_dim = sum(d for _, d in self.terms)
    assert self.frame_dim == o["frame_dim"] and self.frame_dim * self.history == o["dim"]
    self.default_joint_pos = np.asarray(spec["action"]["offset"], dtype=np.float64)
    bounds, s = [], 0
    for _, d in self.terms:
      bounds.append((s, s + d))
      s += d
    self._bounds = bounds
    self._hist = np.zeros((self.history, self.frame_dim))
    self._ready = False

  def frame(self, gravity_b, joint_pos, joint_vel, last_action, prev_action, twist, behavior, clock
            ) -> np.ndarray:
    """센서·명령 값 -> 한 프레임 [85]. joint_pos는 서보 엔코더 각 (영점 보정 후, rad).
    joint_vel은 측정 원값. joint_vel_pad > 0이면 프레임에는 pad 스텝 전 값이 들어간다 (push 기준. reset()이면 지금 값)."""
    self._vel_in = np.asarray(joint_vel, dtype=np.float64).reshape(-1).copy()
    parts = {
      "projected_gravity": gravity_b,
      "joint_pos": np.asarray(joint_pos) - self.default_joint_pos,
      "joint_vel": self._delayed_vel(),
      "actions": last_action,
      "prev_actions": prev_action,
      "twist": twist,
      "behavior": behavior,
      "clock": clock,
    }
    out = np.empty(self.frame_dim)
    for (name, dim), (a, b) in zip(self.terms, self._bounds):
      v = np.asarray(parts[name], dtype=np.float64).reshape(-1)
      if v.shape[0] != dim:
        raise ValueError(f"관측 항목 {name}: 차원 {v.shape[0]} != {dim}")
      out[a:b] = v
    return out

  def _delayed_vel(self) -> np.ndarray:
    if self.joint_vel_pad == 0 or not self._ready:
      return self._vel_in
    cand = self._vel_hist + [self._vel_in]
    return cand[max(len(cand) - 1 - self.joint_vel_pad, 0)]

  def reset(self, frame: np.ndarray) -> None:
    """활성화: 첫 프레임을 이력 전체에 복사. 관절 속도 패딩 기록도 지금 값에서 다시 (mjlab 지연 버퍼 리셋과 같음)."""
    frame = np.array(frame, dtype=np.float64)
    if self.joint_vel_pad and self._vel_in is not None:
      frame[self.term_slice("joint_vel")] = self._vel_in
    self._hist[:] = frame
    self._ready = True
    self._vel_hist = [self._vel_in] if (self.joint_vel_pad and self._vel_in is not None) else []

  def push(self, frame: np.ndarray) -> None:
    if not self._ready:
      self.reset(frame)
      return
    self._hist[:-1] = self._hist[1:]
    self._hist[-1] = frame
    if self.joint_vel_pad and self._vel_in is not None:
      self._vel_hist.append(self._vel_in)
      del self._vel_hist[:-self.joint_vel_pad]

  def vector(self) -> np.ndarray:
    """정책 입력 [history x 85] (항목 우선, 오래된 것부터)."""
    return np.concatenate([self._hist[:, a:b].reshape(-1) for a, b in self._bounds])

  @property
  def latest(self) -> np.ndarray:
    return self._hist[-1].copy()

  def term_slice(self, name: str) -> slice:
    """최신 프레임 안에서 항목 위치 (85 기준)."""
    i = [n for n, _ in self.terms].index(name)
    return slice(*self._bounds[i])
