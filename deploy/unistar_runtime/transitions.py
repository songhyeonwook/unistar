"""모드 전환: 기구학(FK), stood_up 판정(실기 센서판), 넘어짐 판정, 상태 기계 (SPEC 8장).

FK (SPEC 1.3, unistar_rl/robot.py, MJCF와 1e-7 이내로 같음을 deploy/tools/check_runtime_against_sim.py가 확인):
  R_hip = Rz(ψ_i + q_yaw),  p_hip = 0.074 (cos ψ_i, sin ψ_i, 0),  ψ_i = 36° + 72°(i-1)
  R_thigh = R_hip Ry(q_pitch),  p_thigh = p_hip + R_hip (0.037, 0, 0)
  R_shin = R_thigh Ry(q_knee),  p_knee = p_thigh + R_thigh (0.044, 0, 0),  발바닥 중심 = p_knee + R_shin (0.072, 0, 0)
월드 수직 성분은 중력만으로 정해진다: g_b = R_wbᵀ(0,0,-1) 이므로 (R_wb v)_z = -g_b·v (yaw 불필요).

상태 기계 (권장안 SPEC 8.4, 학습된 전환만 자동):
  HOLD(walk 자세) --walk--> WALK            HOLD(walk) --biped--> STAND_UP (posture, 2족 모드)
  STAND_UP --stood_up--> BIPED (넘겨주기)   BIPED --rest/walk--> LIE_DOWN (posture, 5족 모드)
  LIE_DOWN --엎드림 도착--> HOLD(walk)      WALK --rest/biped--> HOLD(walk) (자세 보간 후 다음 단계)
  HOLD(roll 자세, 사람이 세워 잡음) --roll--> ROLL (allow_roll일 때만)   ROLL --그 외--> HOLD(roll) (사람이 회수)
  어느 상태든 넘어짐·안전 위반 -> SAFE (토크 끔). SAFE --reset--> HOLD(walk, 부드러운 시작)
HOLD는 정책이 아니라 관절 공간 직선 보간 + 자세 유지다 (발 궤적 지정 아님, Open Duck turn_on 같은 시작·대기 절차,
부드러운 시작은 목표 고정 P 올리기 -> 보간 순서, HoldTrajectory).
실기 문턱 (cfg, loop.gate_hardware가 채움): imu_verified / allow_biped / allow_roll이 거짓이면 HOLD에서 그 목표를 보류(blocked).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

# ---- 기구학 상수 (unistar_rl/robot.py, MJCF)
LEG_ANGLES = np.radians(36.0 + 72.0 * np.arange(5))
HIP_RADIUS, HIP_LEN, THIGH_LEN, SHIN_LEN = 0.074, 0.037, 0.044, 0.072
# 발 패드 (정강이 좌표 중심, 반지름): 중앙 원판 + X자 팔 끝 4개 (robot.py FOOT_PADS)
FOOT_PADS = np.array([[0.068, 0.0, 0.0],
                      [0.0679, 0.0198, 0.0198], [0.0679, 0.0198, -0.0198],
                      [0.0679, -0.0198, 0.0198], [0.0679, -0.0198, -0.0198]])
FOOT_PAD_R = np.array([0.004, 0.003, 0.003, 0.003, 0.003])


def leg_kinematics(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
  """관절각 [15] -> (무릎 위치 [5,3], 정강이 회전 [5,3,3]) (몸통 좌표)."""
  q = np.asarray(q, dtype=np.float64).reshape(5, 3)
  yaw = LEG_ANGLES + q[:, 0]
  cy, sy = np.cos(yaw), np.sin(yaw)

  def rz_ry(theta):          # Rz(yaw) Ry(theta) [5,3,3]
    c, s = np.cos(theta), np.sin(theta)
    return np.stack([np.stack([cy * c, -sy, cy * s], -1),
                     np.stack([sy * c, cy, sy * s], -1),
                     np.stack([-s, np.zeros(5), c], -1)], -2)

  p_hip = HIP_RADIUS * np.stack([np.cos(LEG_ANGLES), np.sin(LEG_ANGLES), np.zeros(5)], -1)
  p_thigh = p_hip + HIP_LEN * np.stack([cy, sy, np.zeros(5)], -1)
  r_thigh = rz_ry(q[:, 1])
  p_knee = p_thigh + THIGH_LEN * r_thigh[:, :, 0]
  r_shin = rz_ry(q[:, 1] + q[:, 2])
  return p_knee, r_shin


def foot_sites(q: np.ndarray) -> np.ndarray:
  """발바닥 중심 [5,3] (몸통 좌표, MJCF foot_i site)."""
  p_knee, r_shin = leg_kinematics(q)
  return p_knee + SHIN_LEN * r_shin[:, :, 0]


def foot_pads(q: np.ndarray) -> np.ndarray:
  """발 패드 중심 [5 다리, 5 패드, 3] (몸통 좌표)."""
  p_knee, r_shin = leg_kinematics(q)
  return p_knee[:, None, :] + np.einsum("lij,pj->lpi", r_shin, FOOT_PADS)


def foot_lowest_z(gravity_b: np.ndarray, q: np.ndarray) -> np.ndarray:
  """다리별 발 최저점의 월드 수직 높이 [5] (몸통 원점 기준, 아래가 음수)."""
  z = -foot_pads(q) @ np.asarray(gravity_b, dtype=np.float64) - FOOT_PAD_R   # [5, 5]
  return z.min(-1)


def sole_down_cos(gravity_b: np.ndarray, q: np.ndarray) -> np.ndarray:
  """발바닥 법선(정강이 방향)이 아래를 향하는 정도 cos [5] = g_b · (R_shin e_x)."""
  _, r_shin = leg_kinematics(q)
  return r_shin[:, :, 0] @ np.asarray(gravity_b, dtype=np.float64)


def body_height(gravity_b: np.ndarray, q: np.ndarray) -> tuple[float, np.ndarray]:
  """평지 가정 몸통 높이 = -(가장 낮은 발 최저점). (높이, 다리별 최저점 z) 반환."""
  z = foot_lowest_z(gravity_b, q)
  return float(-z.min()), z


# ---- 넘어짐 판정 (정책별 학습 종료 조건, SPEC 10.4-7)

def fall_reason(policy: str, gravity_b: np.ndarray, term: dict, pair_dirs: np.ndarray) -> str | None:
  g = np.asarray(gravity_b, dtype=np.float64)
  if g[2] > term["upside_down_gz"]:
    return f"뒤집힘 g_z={g[2]:.2f}"
  if policy == "walk" and g[2] > -math.cos(term["walk_max_tilt_rad"]):
    return f"5족 기울기 {math.degrees(math.acos(min(1.0, -g[2]))):.0f}°"
  if policy == "biped":
    k = int(np.argmax(pair_dirs @ g))
    err = float(np.linalg.norm(g - pair_dirs[k]))
    if err > term["biped_max_ori_err"]:
      return f"2족 방향 오차 {err:.2f}"
  if policy == "roll" and abs(g[2]) > term["roll_max_axis_z"]:
    return f"롤링 원판 축 기울기 |a_z|={abs(g[2]):.2f}"
  return None


# ---- stood_up (posture.py stood_up의 실기 센서판, SPEC 8.2·8.3)

class StoodUpDetector:
  """자세 정책 -> 2족 정책 넘겨주기 판정.

  시뮬레이션과 다른 점 (센서가 없어서 대리값):
    높이 h        : FK 평지 가정 (가장 낮은 발 최저점)
    두 지지 발 접지: FK, 두 지지 발 최저점이 전체 최저점에서 contact_eps 안
    선속도        : 자세 정책 추정기 출력 0~2 (IMU site 선속도, 몸통 좌표) 노름
    각속도        : 자이로 노름 (정책 입력이 아니라 판정에만 씀)
  """

  def __init__(self, params: dict, spec: dict, hold_steps: int | None = None, contact_eps: float = 0.006):
    self.p = dict(params)
    self.pair_dirs = np.asarray(spec["pairs"]["dirs"], dtype=np.float64)
    self.pair_legs = [tuple(x) for x in spec["pairs"]["legs"]]
    self.biped_poses = np.asarray(spec["poses"]["biped"], dtype=np.float64)
    self.hold_steps = hold_steps or max(1, round(self.p["hold_s"] / spec["step_dt"]))
    self.contact_eps = contact_eps
    self.cos_sole = math.cos(math.radians(self.p["sole_tol_deg"]))
    self.was_low = False
    self.count = 0
    self.info: dict = {}

  def reset(self, was_low: bool) -> None:
    self.was_low = was_low
    self.count = 0

  def update(self, biped_mode: bool, gravity_b, joint_pos, gyro, lin_vel) -> bool:
    p = self.p
    g = np.asarray(gravity_b, dtype=np.float64)
    q = np.asarray(joint_pos, dtype=np.float64)
    k = int(np.argmax(self.pair_dirs @ g))        # 기울기 조건 없이 가장 가까운 쌍
    a, b = self.pair_legs[k]
    h, z = body_height(g, q)
    self.was_low |= (h < p["low_height"]) and (g[2] < -0.8)
    support = np.zeros(15, dtype=bool)
    support[3 * a:3 * a + 3] = support[3 * b:3 * b + 3] = True
    err = np.abs(q - self.biped_poses[k])
    sole = sole_down_cos(g, q)
    zmin = z.min()
    lin = float(np.linalg.norm(lin_vel)) if lin_vel is not None else float("inf")
    checks = {
      "mode": biped_mode,
      "was_low": self.was_low,
      "height": h > p["min_height"],
      "ori": float(np.linalg.norm(g - self.pair_dirs[k])) < p["max_ori_err"],
      "leg": float(err[support].max()) < p["max_leg_err"],
      "contact": (z[a] - zmin < self.contact_eps) and (z[b] - zmin < self.contact_eps),
      "lin_vel": lin < p["max_lin_vel"],
      "ang_vel": float(np.linalg.norm(gyro)) < p["max_ang_vel"],
      "sole": bool(sole[a] > self.cos_sole and sole[b] > self.cos_sole),
      "free": float(err[~support].max()) < p["max_free_err"],
    }
    ok = all(checks.values())
    self.count = self.count + 1 if ok else 0
    self.info = {"pair": k, "h": h, "count": self.count, **checks}
    return self.count >= self.hold_steps


# ---- HOLD: 관절 공간 직선 보간 + 유지

class HoldTrajectory:
  """현재 관절각에서 목표 자세까지 관절마다 같은 시간에 직선 보간 (최대 관절 속도 speed).

  soft=True (시작·SAFE 해제): 먼저 목표를 '토크 켤 때 잰 관절각'에 고정한 채 P를 p_from -> 1 (p_low -> p_high)로
  p_ramp_s 동안 직선으로 올린다 (오차 0이라 움직이지 않고 제자리에서 굳는다). 그다음 p_high로 보간 -> settle_s 대기.
  (Open Duck turn_on은 낮은 P로 자세 보간 뒤 높은 P로 한 번에 올린다. unistar sim2sim에서 P 150으로 보간하면 관절이
  0.3~0.8 rad 처졌다가 P 1000 계단에서 최대 8 rad/s·1.4 A로 튀어서, P를 먼저 고정 자세에서 올리는 순서로 바꿈.)
  p_frac(t): 0 = p_low, 1 = p_high."""

  def __init__(self, q_start, pose, pose_name: str, t0: float, speed: float, settle_s: float,
               soft: bool = False, p_ramp_s: float = 0.0, p_from: float = 0.0):
    self.q0 = np.asarray(q_start, dtype=np.float64).copy()
    self.pose = np.asarray(pose, dtype=np.float64).copy()
    self.pose_name = pose_name
    self.t0 = t0
    self.duration = float(np.abs(self.pose - self.q0).max()) / max(speed, 1e-6)
    self.settle_s = settle_s
    self.soft = soft
    self.p_from = float(min(max(p_from, 0.0), 1.0)) if soft else 1.0
    self.p_ramp_s = max(float(p_ramp_s), 0.0) * (1.0 - self.p_from) if soft else 0.0
    self.t_move = t0 + self.p_ramp_s          # 보간 시작 시각 (P 올리기 끝)

  def p_frac(self, t: float) -> float:
    if self.p_ramp_s <= 0:
      return 1.0
    return self.p_from + (1.0 - self.p_from) * min(max((t - self.t0) / self.p_ramp_s, 0.0), 1.0)

  def target(self, t: float) -> np.ndarray:
    s = 1.0 if self.duration <= 0 else min(max((t - self.t_move) / self.duration, 0.0), 1.0)
    if t < self.t_move:
      s = 0.0
    return self.q0 + s * (self.pose - self.q0)

  def ramp_done(self, t: float) -> bool:
    return t - self.t_move >= self.duration

  def done(self, t: float) -> bool:
    return t - self.t_move >= self.duration + self.settle_s


# ---- 상태 기계

class State:
  HOLD = "hold"
  WALK = "walk"
  STAND_UP = "stand_up"
  BIPED = "biped"
  LIE_DOWN = "lie_down"
  ROLL = "roll"
  SAFE = "safe"


POLICY_OF_STATE = {State.WALK: "walk", State.STAND_UP: "posture", State.LIE_DOWN: "posture",
                   State.BIPED: "biped", State.ROLL: "roll"}
POSTURE_MODE = {State.STAND_UP: "biped", State.LIE_DOWN: "walk"}
GOALS = ("rest", "walk", "biped", "roll_prep", "roll", "reset")


@dataclass
class Perception:
  t: float
  gravity_b: np.ndarray
  joint_pos: np.ndarray
  gyro: np.ndarray
  est: np.ndarray | None = None        # 지금 정책의 추정기 출력 (직전 스텝)


@dataclass
class Transition:
  state: str
  kind: str            # activate (새 정책, 리셋과 같게) / handoff (2족 넘겨받기) / mode (같은 정책 안 모드 전환) / hold / safe
  reason: str
  info: dict = field(default_factory=dict)


class ModeMachine:
  def __init__(self, cfg: dict, specs: dict[str, dict]):
    self.cfg = cfg
    self.specs = specs
    any_spec = next(iter(specs.values()))
    self.pair_dirs = np.asarray(any_spec["pairs"]["dirs"], dtype=np.float64)
    self.poses = {"walk": np.asarray(any_spec["poses"]["walk"], dtype=np.float64),
                  "roll": np.asarray(any_spec["poses"]["roll"], dtype=np.float64)}
    self.stood_up = None
    if "posture" in specs:
      self.stood_up = StoodUpDetector(specs["posture"]["stood_up"], specs["posture"],
                                      hold_steps=cfg.get("stood_up_hold_steps"),
                                      contact_eps=cfg["contact_eps"])
    self.state = State.SAFE
    self.goal = "rest"
    self.hold: HoldTrajectory | None = None
    self.t_enter = 0.0
    self._lie_since: float | None = None
    self.history: list[tuple[float, str, str, str]] = []
    self.blocked: str | None = None      # HOLD에서 목표 정책을 막은 이유 (Controller가 한 번 기록)

  # -- 조종기
  def request(self, goal: str) -> None:
    if goal not in GOALS:
      raise ValueError(f"알 수 없는 목표 {goal} (가능: {GOALS})")
    self.goal = goal

  @property
  def policy(self) -> str | None:
    return POLICY_OF_STATE.get(self.state)

  @property
  def posture_mode(self) -> str | None:
    return POSTURE_MODE.get(self.state)

  def desired_p_gain(self, t: float, p_low: int, p_high: int) -> int:
    """HOLD의 부드러운 시작 동안 p_low -> p_high 직선 (정수), 그 밖은 p_high."""
    if self.state == State.HOLD and self.hold is not None:
      return int(round(p_low + (p_high - p_low) * self.hold.p_frac(t)))
    return p_high

  # -- 전환
  def _go(self, t: float, state: str, kind: str, reason: str, **info) -> Transition:
    self.history.append((t, self.state, state, reason))
    self.state = state
    self.t_enter = t
    self._lie_since = None
    return Transition(state, kind, reason, info)

  def start_hold(self, t: float, joint_pos, pose_name: str = "walk", soft: bool = False,
                 reason: str = "시작") -> Transition:
    c = self.cfg
    p_from = 0.0
    if self.state == State.HOLD and self.hold is not None and self.hold.p_frac(t) < 1.0:
      soft, p_from = True, self.hold.p_frac(t)   # P 올리는 중에 목표가 바뀜: 지금 P에서 이어서 올린다 (계단 없음)
    self.hold = HoldTrajectory(joint_pos, self.poses[pose_name], pose_name, t, c["hold_ramp_speed"],
                               c["hold_settle_s"], soft=soft, p_ramp_s=float(c.get("p_ramp_s", 1.0)),
                               p_from=p_from)
    return self._go(t, State.HOLD, "hold", reason, pose=pose_name)

  def force_safe(self, t: float, reason: str) -> Transition | None:
    if self.state == State.SAFE:
      return None
    self.goal = "rest"
    return self._go(t, State.SAFE, "safe", reason)

  def update(self, p: Perception) -> Transition | None:
    c, s, t = self.cfg, self.state, p.t
    g = np.asarray(p.gravity_b, dtype=np.float64)
    if s == State.SAFE:
      if self.goal == "reset":
        self.goal = "rest"
        return self.start_hold(t, p.joint_pos, "walk", soft=True, reason="SAFE 해제 (조종기)")
      return None
    pol = self.policy
    if pol is not None:
      term = self.specs[pol]["terminations"]
      why = fall_reason(pol, g, term, self.pair_dirs)
      if why:
        return self.force_safe(t, f"넘어짐 ({pol}): {why}")
    elif g[2] > self.specs[next(iter(self.specs))]["terminations"]["upside_down_gz"]:
      return self.force_safe(t, "뒤집힘 (HOLD)")
    gyro = float(np.linalg.norm(p.gyro))

    if s == State.HOLD:
      hold = self.hold
      want = "roll" if self.goal in ("roll_prep", "roll") else "walk"
      if hold.pose_name != want:
        return self.start_hold(t, p.joint_pos, want, reason=f"목표 {self.goal}: {want} 자세로")
      settled = (hold.done(t) and float(np.abs(p.joint_pos - hold.pose).max()) < c["hold_pose_tol"]
                 and gyro < c["still_gyro"])
      if not settled:
        return None
      if self.goal in ("walk", "biped", "roll") and not c.get("imu_verified", True):
        self.blocked = "IMU 장착·쿼터니언 규약 미확인 (runtime.yaml imu.verified: false) -> 정책 시작 안 함"
        return None
      if self.goal == "biped" and not c.get("allow_biped", True):
        self.blocked = c.get("biped_block_reason") or "2족 금지 (machine.allow_biped: false)"
        return None
      if self.goal == "roll" and not c["allow_roll"]:
        self.blocked = "ROLL 금지 (machine.allow_roll: false, 땅에 선 상태에서 시작하는 학습이 없음)"
        return None
      self.blocked = None
      level = g[2] < c["level_gz"]
      if hold.pose_name == "walk" and level and self.goal == "walk" and "walk" in self.specs:
        return self._go(t, State.WALK, "activate", "5족 보행 시작")
      if hold.pose_name == "walk" and level and self.goal == "biped" and self.stood_up is not None:
        self.stood_up.reset(was_low=True)
        return self._go(t, State.STAND_UP, "activate", "일어서기 시작 (5족 엎드림)")
      upright = abs(g[2]) < c["roll_upright_gz"]      # 원판이 서 있음 (사람이 세워 잡음)
      if hold.pose_name == "roll" and self.goal == "roll" and upright and "roll" in self.specs:
        return self._go(t, State.ROLL, "activate", "롤링 시작 (ROLL_POSE로 세운 상태)")
      return None

    if s == State.WALK:
      if self.goal != "walk":
        return self.start_hold(t, p.joint_pos, "walk", reason=f"보행 정지 (목표 {self.goal})")
      return None

    if s in (State.STAND_UP, State.LIE_DOWN):
      done = False
      if self.stood_up is not None:
        lin = p.est[:3] if p.est is not None else None
        done = self.stood_up.update(s == State.STAND_UP, g, p.joint_pos, p.gyro, lin)
      if s == State.STAND_UP:
        if self.goal != "biped":
          return self._go(t, State.LIE_DOWN, "mode", f"눕기로 전환 (목표 {self.goal})")
        if done:
          if "biped" in self.specs:
            return self._go(t, State.BIPED, "handoff", "일어서기 완료 -> 2족 정책", **self.stood_up.info)
          return None
        if t - self.t_enter > c["stand_timeout_s"]:
          self.goal = "rest"
          return self._go(t, State.LIE_DOWN, "mode", f"일어서기 {c['stand_timeout_s']} s 초과 -> 눕기")
        return None
      if self.goal == "biped":
        return self._go(t, State.STAND_UP, "mode", "다시 일어서기")
      h, _ = body_height(g, p.joint_pos)
      lying = g[2] < c["level_gz"] and gyro < c["still_gyro"] and h < c["lie_height_max"]
      if not lying:
        self._lie_since = None
        return None
      if self._lie_since is None:
        self._lie_since = t
      if t - self._lie_since >= c["lie_done_s"]:
        return self.start_hold(t, p.joint_pos, "walk", reason="5족 엎드림 도착")
      return None

    if s == State.BIPED:
      if self.goal != "biped":
        return self._go(t, State.LIE_DOWN, "activate", f"2족 -> 눕기 (목표 {self.goal})")
      return None

    if s == State.ROLL:
      if self.goal != "roll":
        return self.start_hold(t, p.joint_pos, "roll", reason="롤링 정지: ROLL_POSE 유지 (사람이 회수)")
      return None
    return None
