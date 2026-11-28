"""조종 명령 -> 정책 입력 (twist 3, behavior 9, clock 10).

GaitClock은 unistar_rl/mdp/gait.py BehaviorCommand._update_command와 같은 순서로 계산한다 (SPEC 4장):
  1. twist를 보행 패턴 상한으로 자름 (선속도는 방향 유지 비례 축소, wz는 ±상한)
  2. standing = |twist| < 0.02,  still = standing AND NOT step_in_place
  3. (활성화 직후 첫 스텝이 아니면) 위상 φ ← (φ + f·dt·(NOT still)) mod 1
  4. 지지 쌍: g_b,z > -0.7일 때만 k = argmax(g_b · PAIR_DIRS[k]), pair_valid = True
  5. 다리 위상 φ_i = (φ + o_i) mod 1,  o = (2족 모드 AND pair_valid) ? PAIR_GAIT_OFFSETS[k] : 보행 패턴 오프셋
  6. clock = [sin 2πφ_i, cos 2πφ_i] x (NOT still)

CommandLimiter는 조종기 값을 정책별 학습 범위(json 'commands', 커리큘럼 최종값)로 자른다.
학습 범위 밖 명령은 분포 밖이므로 BehaviorCommand의 자르기와 별도로 먼저 적용한다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, fields, replace

import numpy as np

MODES = ("walk", "biped", "roll")
MODE_WALK, MODE_BIPED, MODE_ROLL = 0, 1, 2


@dataclass
class OperatorCommand:
  """조종기 입력. None인 칸은 정책별 기본값(json commands.defaults)으로 채운다."""

  vx: float = 0.0            # [m/s]  walk: 몸통 x_b / biped: 앞(윗면이 보는 수평 방향) / roll: 구르는 방향
  vy: float = 0.0            # [m/s]  walk: 몸통 y_b / biped: 왼쪽 / roll: 쓰지 않음(항상 0)
  wz: float = 0.0            # [rad/s] walk: 몸통 z축 / biped·roll: 월드 수직축
  gait: str | None = None    # wave / crawl / ripple (walk·roll), 2족은 무시
  frequency: float | None = None
  duty: float | None = None
  swing_height: float | None = None
  body_height: float | None = None
  pitch: float | None = None
  roll: float | None = None
  step_in_place: bool | None = None   # 2족: twist 0이어도 시계를 돌려 제자리 걸음

  def updated(self, **kw) -> "OperatorCommand":
    names = {f.name for f in fields(self)}
    return replace(self, **{k: v for k, v in kw.items() if k in names})


@dataclass
class PolicyCommand:
  """정책 하나가 받는 명령 (학습 범위로 자른 뒤, 빈 칸 없음)."""

  mode: int
  gait: str
  vx: float
  vy: float
  wz: float
  frequency: float
  duty: float
  swing_height: float
  body_height: float
  pitch: float
  roll: float
  step_in_place: bool


def _clip(x: float, r) -> float:
  return float(min(max(x, r[0]), r[1]))


class CommandLimiter:
  """정책별 학습 범위로 자르기 (json 'commands'). posture는 twist·clock 0 고정."""

  def __init__(self, spec: dict):
    self.policy = spec["mode"]
    self.c = spec["commands"]
    self.gaits = spec["behavior"]["gaits"]
    self.biped_gait = spec["behavior"]["biped_gait"]

  def __call__(self, cmd: OperatorCommand, mode: str | None = None) -> PolicyCommand:
    c = self.c
    mode = mode or c["modes"][0]
    if mode not in c["modes"]:
      raise ValueError(f"{self.policy} 정책은 {mode} 모드를 학습하지 않았다 (가능: {c['modes']})")
    d = dict(c["defaults"][mode])
    for k in ("gait", "frequency", "duty", "swing_height", "body_height", "pitch", "roll", "step_in_place"):
      v = getattr(cmd, k)
      if v is not None:
        d[k] = v
    gait = d["gait"] if d["gait"] in c["gaits"] else c["defaults"][mode]["gait"]
    if mode == "biped":
      f_rng, duty_rng = c.get("frequency", self.biped_gait["frequency_range"]), c.get("duty", self.biped_gait["duty_range"])
    else:
      f_rng, duty_rng = self.gaits[gait]["frequency_range"], self.gaits[gait]["duty_range"]
    vx, vy, wz = self._twist(cmd, mode)
    step = bool(d["step_in_place"]) and c.get("step_in_place_allowed", False)
    return PolicyCommand(
      mode=MODES.index(mode), gait=gait, vx=vx, vy=vy, wz=wz,
      frequency=_clip(d["frequency"], f_rng), duty=_clip(d["duty"], duty_rng),
      swing_height=_clip(d["swing_height"], c["swing_height"]),
      body_height=_clip(d["body_height"], c["body_height"]),
      pitch=_clip(d["pitch"], c["pitch"]) if mode == "walk" else 0.0,
      roll=_clip(d["roll"], c["roll"]) if mode == "walk" else 0.0,
      step_in_place=step)

  def _twist(self, cmd: OperatorCommand, mode: str) -> tuple[float, float, float]:
    t = self.c["twist"]
    kind = t["kind"]
    if kind == "zero":                       # posture: twist 분산 0 칸
      return 0.0, 0.0, 0.0
    if kind == "roll":                       # (0,0,0) 또는 |vx| ∈ [0.4, 1.0], vy = 0, |wz| ≤ 0.8
      lo, hi = t["vx_abs"]
      if abs(cmd.vx) < t["vx_zero_below"]:
        return 0.0, 0.0, 0.0                 # 제자리 회전(vx 0, wz≠0)은 학습되지 않음
      return math.copysign(_clip(abs(cmd.vx), (lo, hi)), cmd.vx), 0.0, _clip(cmd.wz, t["wz"])
    return _clip(cmd.vx, t["vx"]), _clip(cmd.vy, t["vy"]), _clip(cmd.wz, t["wz"])


class GaitClock:
  """BehaviorCommand의 실기판: twist 자르기, still 판정, 위상, 지지 쌍, clock."""

  def __init__(self, spec: dict, step_dt: float | None = None):
    b, p = spec["behavior"], spec["pairs"]
    self.dt = float(step_dt if step_dt is not None else spec["step_dt"])
    self.gait_offsets = {g: np.asarray(v["offsets"], dtype=np.float64) for g, v in b["gaits"].items()}
    self.gait_caps = {g: (v["max_lin_vel"], v["max_ang_vel"]) for g, v in b["gaits"].items()}
    self.biped_caps = (b["biped_gait"]["max_lin_vel"], b["biped_gait"]["max_ang_vel"])
    self.standing_threshold = float(b["standing_threshold"])
    self.pair_dirs = np.asarray(p["dirs"], dtype=np.float64)
    self.pair_offsets = np.asarray(p["gait_offsets"], dtype=np.float64)
    self.pair_update_gz = float(p["update_gravity_z"])
    self.phase = 0.0
    self.support_pair = 0
    self.pair_valid = False
    self.standing = True
    self.still = True
    self.leg_phase = np.zeros(5)

  def reset(self, phase: float | None = None, rng: np.random.Generator | None = None) -> None:
    """정책 활성화(리셋과 같게): 위상 새로 (학습은 U(0,1)), 지지 쌍 무효."""
    if phase is None:
      phase = (rng or np.random.default_rng()).uniform()
    self.phase = float(phase) % 1.0
    self.pair_valid = False

  def update(self, cmd: PolicyCommand, gravity_b: np.ndarray, advance: bool = True
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """한 스텝 명령 갱신 -> (twist [3], behavior [9], clock [10])."""
    twist = np.array([cmd.vx, cmd.vy, cmd.wz], dtype=np.float64)
    if cmd.mode == MODE_BIPED:
      max_lin, max_ang = self.biped_caps
    elif cmd.mode == MODE_ROLL:
      max_lin, max_ang = 1e3, 1e3            # 롤링은 보행 패턴 상한 없음
    else:
      max_lin, max_ang = self.gait_caps[cmd.gait]
    lin = max(float(np.linalg.norm(twist[:2])), 1e-6)
    twist[:2] *= min(max_lin / lin, 1.0)
    twist[2] = min(max(twist[2], -max_ang), max_ang)
    self.standing = bool(np.linalg.norm(twist) < self.standing_threshold)
    self.still = self.standing and not cmd.step_in_place
    if advance:
      self.phase = (self.phase + cmd.frequency * self.dt * (0.0 if self.still else 1.0)) % 1.0
    g = np.asarray(gravity_b, dtype=np.float64)
    if g[2] > self.pair_update_gz:
      self.support_pair = int(np.argmax(self.pair_dirs @ g))
      self.pair_valid = True
    if cmd.mode == MODE_BIPED and self.pair_valid:
      offsets = self.pair_offsets[self.support_pair]
    else:
      offsets = self.gait_offsets[cmd.gait]
    self.leg_phase = np.mod(self.phase + offsets, 1.0)
    ang = 2.0 * math.pi * self.leg_phase
    clock = np.concatenate([np.sin(ang), np.cos(ang)]) * (0.0 if self.still else 1.0)
    behavior = np.zeros(9)
    behavior[cmd.mode] = 1.0
    behavior[3:] = (cmd.frequency, cmd.duty, cmd.swing_height, cmd.body_height, cmd.pitch, cmd.roll)
    return twist, behavior, clock
