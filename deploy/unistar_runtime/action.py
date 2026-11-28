"""행동 -> 관절 목표 (SPEC 6장).

walk  (JointPositionAction):     q* = WALK_POSE + 0.4·a
roll·biped·posture (ModeJointPositionAction, unistar_rl/mdp/posture.py):
  q* = WALK_POSE + 0.4·a + δ
  δ_target = BIPED_POSES[k] - WALK_POSE   (2족 모드이고 지지 쌍 유효)
           = ROLL_POSE - WALK_POSE        (롤링 모드)
           = 0                            (그 외, 5족 모드)
  δ ← δ + α·(δ_target - δ),  α = min(1, dt / blend_time) = 0.02 / 0.3
  활성화 때 δ = q_meas - WALK_POSE (handoff_reset, 리셋 직후와 같음)
행동(정책 출력)은 자르지 않는다. 관측의 a_t는 자르기 전 원값.
관절 목표 자르기 (SPEC 6.3): json action.target_clip(학습 env 설정 = unistar_rl robot.JOINT_TARGET_CLIP, URDF 한계 0.05 rad
안쪽)으로 process()에서 자른다. 순서도 학습과 같다: walk는 기준 자세 + 0.4·a 뒤 (mjlab JointPositionAction.clip),
모드 정책은 δ 혼합 뒤 (ModeJointPositionAction.target_clip). 서보 Min/Max Position Limit도 같은 범위다 (servo.yaml).
clamp()는 안전층의 마지막 자르기: URDF 한계(- 여유) ∩ 목표 자르기 범위 ∩ (주어지면) 서보 위치 한계. HOLD 목표에도 쓴다.
"""
from __future__ import annotations

import numpy as np

from .commands import MODE_BIPED, MODE_ROLL


class ActionMapper:
  def __init__(self, spec: dict, limit_margin: float = 0.0, servo_limits: dict | None = None):
    """servo_limits: {"lower": [15], "upper": [15]} 서보 Min/Max Position Limit [rad] (실기, servo.yaml). None이면 없음."""
    a = spec["action"]
    self.kind = a["kind"]                       # "joint_position" | "mode_joint_position"
    self.scale = float(a["scale"])
    self.offset = np.asarray(a["offset"], dtype=np.float64)
    self.alpha = min(1.0, float(spec["step_dt"]) / max(float(a.get("blend_time") or 0.0), 1e-6))
    poses = spec["poses"]
    self.biped_delta = np.asarray(poses["biped"], dtype=np.float64) - self.offset   # [5, 15]
    self.roll_delta = np.asarray(poses["roll"], dtype=np.float64) - self.offset
    tc = a.get("target_clip")                   # 학습 때 관절 목표 자르기 (있을 때만, 정책 계산의 일부)
    self.target_lo = np.asarray(tc["lower"], dtype=np.float64) if tc else None
    self.target_hi = np.asarray(tc["upper"], dtype=np.float64) if tc else None
    lim = spec["joint_limits"]
    self.lower = np.asarray(lim["lower"], dtype=np.float64) + limit_margin
    self.upper = np.asarray(lim["upper"], dtype=np.float64) - limit_margin
    for extra in ((self.target_lo, self.target_hi) if tc else None,
                  (np.asarray(servo_limits["lower"], dtype=np.float64), np.asarray(servo_limits["upper"], dtype=np.float64))
                  if servo_limits else None):
      if extra is not None:
        self.lower, self.upper = np.maximum(self.lower, extra[0]), np.minimum(self.upper, extra[1])
    if np.any(self.lower >= self.upper):
      raise ValueError(f"관절 목표 범위가 비었음: {self.lower} / {self.upper}")
    n = self.offset.shape[0]
    self.last_action = np.zeros(n)              # a_t   (관측 'actions')
    self.prev_action = np.zeros(n)              # a_{t-1} (관측 'prev_actions')
    self.delta = np.zeros(n)

  @property
  def uses_delta(self) -> bool:
    return self.kind == "mode_joint_position"

  def handoff_reset(self, joint_pos: np.ndarray) -> None:
    """정책 활성화 (리셋·넘겨주기 공통, posture.py handoff_reset): 행동 버퍼 0, δ = 지금 관절각 - 기준 자세."""
    self.last_action[:] = 0.0
    self.prev_action[:] = 0.0
    self.delta = np.asarray(joint_pos, dtype=np.float64) - self.offset

  def delta_target(self, mode: int, support_pair: int, pair_valid: bool) -> np.ndarray:
    if mode == MODE_ROLL:
      return self.roll_delta
    if mode == MODE_BIPED and pair_valid:
      return self.biped_delta[support_pair]
    return np.zeros_like(self.offset)

  def process(self, action: np.ndarray, mode: int = 0, support_pair: int = 0,
              pair_valid: bool = False) -> np.ndarray:
    """정책 출력(원값) -> 관절 목표 (자르기 전). 행동 버퍼도 한 칸 민다."""
    a = np.asarray(action, dtype=np.float64).reshape(-1)
    self.prev_action = self.last_action
    self.last_action = a.copy()
    target = self.offset + self.scale * a
    if self.uses_delta:
      self.delta = self.delta + self.alpha * (self.delta_target(mode, support_pair, pair_valid) - self.delta)
      target = target + self.delta
    if self.target_lo is not None:
      target = np.minimum(np.maximum(target, self.target_lo), self.target_hi)
    return target

  def clamp(self, target: np.ndarray) -> np.ndarray:
    """안전층 자르기: URDF 한계 - 여유 ∩ 학습 목표 자르기 ∩ 서보 위치 한계."""
    return np.minimum(np.maximum(target, self.lower), self.upper)
