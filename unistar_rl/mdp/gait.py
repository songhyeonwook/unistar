"""Walk-These-Ways 방식의 행동(behavior) 명령과 그에 딸린 관측·보상.

WTW(Margolis & Agrawal, CoRL 2022)처럼 하나의 정책이 '명령'으로 행동을 바꾼다.
  - twist 명령 (vx, vy, wz)        : mjlab UniformVelocityCommand
  - behavior 명령 (이 파일)         : 모드, 보행 주파수, duty, 발 들기 높이, 몸통 높이
  - 다리별 위상 clock               : 정책 입력 (sin, cos) x 5

모드(walk / biped / roll)는 one-hot으로 명령에 들어간다. 지금은 walk만 학습하고,
나머지 모드는 같은 정책 구조에 보상·종료 조건을 모드별로 추가해 확장한다.

접촉 스케줄 (다리 i의 위상 φ_i ∈ [0, 1)):
  φ < duty  -> 지지(stance),  φ ≥ duty -> 스윙(swing)
  원하는 접촉 C_i(φ)는 경계를 정규분포 CDF(표준편차 kappa)로 부드럽게 만든 값 (WTW와 동일).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch

from mjlab.entity import Entity
from mjlab.managers.command_manager import CommandTerm, CommandTermCfg
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv

MODES = ("walk", "biped", "roll")
NUM_LEGS = 5


@dataclass(frozen=True)
class GaitSpec:
  """보행 패턴: 다리별 위상 오프셋(1~5번 다리, 반시계 순서), duty·주파수 범위, 속도 한계.

  속도 한계는 XL330 속도(무부하 10.8 rad/s)로 낼 수 있는 범위로 잡는다.
  스윙 발의 몸통 대비 속도 ≈ v * duty / (1 - duty) 이므로 duty가 큰 패턴은 느려야 한다.
  (wave, duty 0.8: 스윙 발이 몸통 속도의 4배 -> 0.25 m/s면 관절 ~10 rad/s로 불가능)
  """

  offsets: tuple[float, float, float, float, float]
  duty_range: tuple[float, float]
  frequency_range: tuple[float, float]  # [Hz]
  max_lin_vel: float                    # [m/s] twist 명령을 이 크기로 제한
  max_ang_vel: float                    # [rad/s]


# 5다리용 기본 보행 패턴
GAITS: dict[str, GaitSpec] = {
  # 한 번에 한 다리씩 반시계 방향으로 스윙. 항상 4다리 이상 지지 (정적 안정, 험지·저속용)
  "wave": GaitSpec(offsets=(0.0, 0.2, 0.4, 0.6, 0.8), duty_range=(0.75, 0.85),
                   frequency_range=(1.0, 2.0), max_lin_vel=0.12, max_ang_vel=0.8),
  # 험지 전용: wave와 같은 순서지만 느리게(0.5~1 Hz) 걸어 스윙 시간 0.2~0.35 s 확보
  # -> 발을 4~5 cm 높이 들 수 있다. 항상 4다리 지지. (wave 1~2 Hz는 스윙 0.1~0.2 s라
  #    서보 속도 한계로 발을 3 cm대까지만 든다: 2026-11-25 측정)
  "crawl": GaitSpec(offsets=(0.0, 0.2, 0.4, 0.6, 0.8), duty_range=(0.8, 0.85),
                    frequency_range=(0.5, 1.0), max_lin_vel=0.08, max_ang_vel=0.5),
  # 이웃하지 않은 다리를 1-4-2-5-3 순서로 스윙. 2다리까지 동시에 떠서 더 빠름
  # 주파수 하한 1.25 Hz: 발을 6~7 cm 들 때 스윙 시간을 확보 (2 Hz는 스윙 ~0.19 s로
  # 7 cm를 들었다 내리려면 관절 ~10 rad/s 필요 -> XL330 한계)
  "ripple": GaitSpec(offsets=(0.0, 0.4, 0.8, 0.2, 0.6), duty_range=(0.55, 0.70),
                     frequency_range=(1.25, 2.5), max_lin_vel=0.30, max_ang_vel=1.5),
}


# 2족 보행: 지지 쌍(아래쪽 인접 두 다리, stance.py)만 번갈아 딛고 나머지는 항상 들어 둔다.
# 지지 쌍은 몸통 방향으로 매 순간 정한다 (구른 뒤에는 쌍이 바뀜). offsets는 쓰지 않음.
BIPED_GAIT = GaitSpec(offsets=(0.0,) * 5, duty_range=(0.55, 0.65),
                      frequency_range=(1.5, 2.5), max_lin_vel=0.15, max_ang_vel=0.8)
MODE_WALK, MODE_BIPED, MODE_ROLL = 0, 1, 2
PAIR_UPDATE_GRAVITY_Z = -0.7   # 몸통이 이보다 기울면(약 45° 이상) 지지 쌍을 갱신


class BehaviorCommand(CommandTerm):
  cfg: BehaviorCommandCfg

  def __init__(self, cfg: BehaviorCommandCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    n, dev = self.num_envs, self.device
    self.gait_names = list(cfg.gaits.keys())
    self._gait_offsets = torch.tensor(
      [cfg.gaits[g].offsets for g in self.gait_names], device=dev)
    self._gait_duty = torch.tensor(
      [cfg.gaits[g].duty_range for g in self.gait_names], device=dev)
    self._gait_freq = torch.tensor(
      [cfg.gaits[g].frequency_range for g in self.gait_names], device=dev)
    self._gait_max_lin = torch.tensor(
      [cfg.gaits[g].max_lin_vel for g in self.gait_names], device=dev)
    self._gait_max_ang = torch.tensor(
      [cfg.gaits[g].max_ang_vel for g in self.gait_names], device=dev)
    self._mode_probs = torch.tensor(
      [cfg.mode_probs.get(m, 0.0) for m in MODES], device=dev)
    from .stance import PAIR_GAIT_OFFSETS, PAIR_MASKS
    self._pair_offsets = torch.tensor(PAIR_GAIT_OFFSETS, device=dev)   # [5 쌍, 5 다리]
    self._pair_masks = torch.tensor(PAIR_MASKS, device=dev)
    self.support_pair = torch.zeros(n, dtype=torch.long, device=dev)
    self.pair_valid = torch.zeros(n, dtype=torch.bool, device=dev)

    self.mode = torch.zeros(n, dtype=torch.long, device=dev)
    self.gait = torch.zeros(n, dtype=torch.long, device=dev)
    self.frequency = torch.zeros(n, device=dev)
    self.duty = torch.zeros(n, device=dev)
    self.swing_height = torch.zeros(n, device=dev)
    self.body_height = torch.zeros(n, device=dev)
    self.pitch = torch.zeros(n, device=dev)          # 몸통 기울기 명령 [rad] (WTW)
    self.roll = torch.zeros(n, device=dev)
    self.phase = torch.zeros(n, device=dev)
    self.leg_phase = torch.zeros(n, NUM_LEGS, device=dev)
    self.desired_contact = torch.ones(n, NUM_LEGS, device=dev)
    self.standing = torch.ones(n, dtype=torch.bool, device=dev)
    # 제자리 걸음 (2026-11-26, 사용자 승인 F): 속도 명령 0이어도 보행 시계를 돌려 발을 번갈아 든다 (WTW와 같음).
    # 재샘플링 때 cfg.step_in_place_prob 확률로 켠다 (2족 커리큘럼이 조정). 5족 걷기는 0.
    self.step_in_place = torch.zeros(n, dtype=torch.bool, device=dev)

    self.metrics["standing_ratio"] = torch.zeros(n, device=dev)

    # 패턴별 속도 커리큘럼 (WTW gaitwise curriculum 단순화): 현재 상한을 성공 여부로 조정
    G = len(self.gait_names)
    if cfg.speed_curriculum_init is None:
      # 패턴별 시작 상한 = GaitSpec.max_*_vel (예전 고정 상한으로 실제로 걸었던 값). 커리큘럼은 여기서
      # 올리기만 한다: 시작 상한 아래로 내리면 작은 명령에서 서 있기만 해도 추종 보상을 받아 걷기를
      # 배우지 않고 상한도 0.05~0.12 m/s에 갇혔다 (walk 2026-11-25_20-56-30, 6000 it).
      init = torch.tensor([(cfg.gaits[g].max_lin_vel, cfg.gaits[g].max_ang_vel) for g in self.gait_names],
                          device=dev)
      self._cap_floor = init.clone()
    else:
      init = torch.tensor([cfg.speed_curriculum_init] * G, device=dev)
      self._cap_floor = torch.tensor([(0.05, 0.2)] * G, device=dev)
    self.cap_lin = init[:, 0].clone()
    self.cap_ang = init[:, 1].clone()
    self._cap_bound = torch.tensor(
      [cfg.speed_curriculum_bounds.get(g, (cfg.gaits[g].max_lin_vel, cfg.gaits[g].max_ang_vel))
       for g in self.gait_names], device=dev)                                   # [G, 2]
    self._seg_steps = torch.zeros(n, device=dev)
    self._seg_lin = torch.zeros(n, device=dev)       # 선속도 추종 점수 합
    self._seg_ang = torch.zeros(n, device=dev)
    self._seg_cmd_lin = torch.zeros(n, device=dev)   # 명령 크기 합
    self._seg_cmd_ang = torch.zeros(n, device=dev)
    self._seg_gait = torch.zeros(n, device=dev)      # 접촉 스케줄 준수 점수 합
    self._foot_site_ids = None

  @property
  def command(self) -> torch.Tensor:
    """정책에 들어가는 행동 명령: [mode one-hot(3), freq, duty, swing_h, body_h, pitch, roll]."""
    one_hot = torch.nn.functional.one_hot(self.mode, len(MODES)).float()
    return torch.cat([
      one_hot,
      self.frequency.unsqueeze(-1),
      self.duty.unsqueeze(-1),
      self.swing_height.unsqueeze(-1),
      self.body_height.unsqueeze(-1),
      self.pitch.unsqueeze(-1),
      self.roll.unsqueeze(-1),
    ], dim=-1)

  @property
  def desired_gravity_b(self) -> torch.Tensor:
    """명령 pitch·roll일 때 몸통 기준 중력 방향. R = Ry(pitch) Rx(roll) -> g_b = R^T (0,0,-1)."""
    cp, sp = torch.cos(self.pitch), torch.sin(self.pitch)
    cr, sr = torch.cos(self.roll), torch.sin(self.roll)
    return torch.stack([sp, -cp * sr, -cp * cr], dim=-1)

  @property
  def clock(self) -> torch.Tensor:
    """다리별 위상 clock [sin(2πφ_i), cos(2πφ_i)]. 서 있을 때는 0 (실기에서도 동일하게)."""
    ang = 2 * math.pi * self.leg_phase
    clk = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
    return clk * (~self.still).float().unsqueeze(-1)

  @property
  def still(self) -> torch.Tensor:
    """보행 시계를 멈추고 모든 발을 딛는 '가만히 서기' (속도 명령 0이고 제자리 걸음도 아님)."""
    return self.standing & ~self.step_in_place

  @property
  def swing_progress(self) -> torch.Tensor:
    """스윙 구간에서 0→1로 진행하는 값 (지지 구간에서는 0)."""
    d = self.duty.unsqueeze(-1)
    s = (self.leg_phase - d) / (1.0 - d)
    return torch.where(self.leg_phase >= d, s, torch.zeros_like(s))

  def _update_metrics(self) -> None:
    self.metrics["standing_ratio"] = self.standing.float()

  def _update_speed_curriculum(self, env_ids: torch.Tensor) -> None:
    """직전 구간(walk 모드, 1초 이상)에서 상한 근처 속도를 잘 따랐으면 그 패턴의 상한을 올리고,
    못 따랐으면 내린다. 선속도·회전을 따로 평가한다."""
    cfg = self.cfg
    steps = self._seg_steps[env_ids]
    valid = (steps * self._env.step_dt >= 1.0) & (self.mode[env_ids] == MODE_WALK)
    if valid.any():
      ids, st = env_ids[valid], steps[valid]
      g = self.gait[ids]
      up_thr, down_thr = cfg.speed_curriculum_thresholds
      d_lin, d_ang = cfg.speed_curriculum_step
      # WTW처럼 접촉 스케줄도 지켜야 성공: 패턴을 무시하고 속도만 맞추면 올리지 않는다
      gait_ok = (self._seg_gait[ids] / st) > cfg.speed_curriculum_gait_threshold
      for name, score, cmd, cap, step, col in (
          ("lin", self._seg_lin[ids] / st, self._seg_cmd_lin[ids] / st, self.cap_lin, d_lin, 0),
          ("ang", self._seg_ang[ids] / st, self._seg_cmd_ang[ids] / st, self.cap_ang, d_ang, 1)):
        near = cmd >= 0.7 * cap[g]                   # 상한 근처를 시험한 구간만
        vote = ((score > up_thr) & gait_ok).float() - ((score < down_thr) | ~gait_ok).float()
        num = torch.zeros_like(cap).index_add_(0, g[near], vote[near])
        cnt = torch.zeros_like(cap).index_add_(0, g[near], torch.ones_like(vote[near]))
        cap += step * num / cnt.clamp(min=1)
        torch.maximum(cap, self._cap_floor[:, col], out=cap)
        torch.minimum(cap, self._cap_bound[:, col], out=cap)
      log = self._env.extras.setdefault("log", {})
      for i, gname in enumerate(self.gait_names):
        log[f"Curriculum/gait_cap_lin/{gname}"] = self.cap_lin[i]
        log[f"Curriculum/gait_cap_ang/{gname}"] = self.cap_ang[i]
    for buf in (self._seg_steps, self._seg_lin, self._seg_ang, self._seg_cmd_lin, self._seg_cmd_ang,
                self._seg_gait):
      buf[env_ids] = 0.0

  def _resample_command(self, env_ids: torch.Tensor) -> None:
    if self.cfg.speed_curriculum:
      self._update_speed_curriculum(env_ids)
    k = len(env_ids)
    r = torch.empty(k, device=self.device)
    self.mode[env_ids] = torch.multinomial(self._mode_probs, k, replacement=True)
    self.gait[env_ids] = torch.randint(0, len(self.gait_names), (k,), device=self.device)
    lo, hi = self._gait_duty[self.gait[env_ids]].unbind(-1)
    self.duty[env_ids] = lo + (hi - lo) * r.uniform_(0, 1)
    flo, fhi = self._gait_freq[self.gait[env_ids]].unbind(-1)
    self.frequency[env_ids] = flo + (fhi - flo) * r.uniform_(0, 1)
    biped = self.mode[env_ids] == MODE_BIPED
    if biped.any():
      ids = env_ids[biped]
      m = len(ids)
      lo_d, hi_d = self.cfg.biped_duty_range or BIPED_GAIT.duty_range
      lo_f, hi_f = self.cfg.biped_freq_range or BIPED_GAIT.frequency_range
      self.duty[ids] = lo_d + (hi_d - lo_d) * torch.rand(m, device=self.device)
      self.frequency[ids] = lo_f + (hi_f - lo_f) * torch.rand(m, device=self.device)
    self.swing_height[env_ids] = r.uniform_(*self.cfg.swing_height_range)
    self.step_in_place[env_ids] = torch.rand(k, device=self.device) < self.cfg.step_in_place_prob
    self.body_height[env_ids] = r.uniform_(*self.cfg.body_height_range)
    walk = (self.mode[env_ids] == MODE_WALK).float()   # 2족·롤링에서는 아직 0
    self.pitch[env_ids] = r.uniform_(*self.cfg.pitch_range) * walk
    self.roll[env_ids] = r.uniform_(*self.cfg.roll_range) * walk

  def reset(self, env_ids: torch.Tensor | slice | None) -> dict[str, float]:
    extras = super().reset(env_ids)
    assert isinstance(env_ids, torch.Tensor)
    # 에피소드마다 시작 위상을 무작위로 (특정 위상에서만 출발하는 편향 방지)
    self.phase[env_ids] = torch.rand(len(env_ids), device=self.device)
    self.pair_valid[env_ids] = False
    return extras

  def _update_command(self, env_ids: torch.Tensor | None) -> None:
    # 보행 패턴이 낼 수 있는 속도로 twist 명령을 제한 (twist 항이 먼저 계산된 뒤 호출됨)
    twist = self._env.command_manager.get_command(self.cfg.twist_command_name)
    if self.cfg.speed_curriculum:
      max_lin, max_ang = self.cap_lin[self.gait], self.cap_ang[self.gait]
    else:
      max_lin, max_ang = self._gait_max_lin[self.gait], self._gait_max_ang[self.gait]
    is_biped, is_roll = self.mode == MODE_BIPED, self.mode == MODE_ROLL
    max_lin = torch.where(is_biped, BIPED_GAIT.max_lin_vel, max_lin)
    max_ang = torch.where(is_biped, BIPED_GAIT.max_ang_vel, max_ang)
    max_lin = torch.where(is_roll, 1e3, max_lin)   # 롤링은 보행 패턴 상한 없음
    max_ang = torch.where(is_roll, 1e3, max_ang)
    lin = torch.norm(twist[:, :2], dim=-1).clamp(min=1e-6)
    twist[:, :2] *= (max_lin / lin).clamp(max=1.0).unsqueeze(-1)
    twist[:, 2] = torch.maximum(torch.minimum(twist[:, 2], max_ang), -max_ang)
    self.standing = torch.norm(twist, dim=-1) < self.cfg.standing_threshold
    if env_ids is None and self.cfg.speed_curriculum:  # 커리큘럼 평가용 누적 (5족, 몸통 기준)
      robot = self._env.scene[self.cfg.entity_name]
      v_err = torch.sum(torch.square(robot.data.root_link_lin_vel_b[:, :2] - twist[:, :2]), -1)
      w_err = torch.square(robot.data.root_link_ang_vel_b[:, 2] - twist[:, 2])
      self._seg_lin += torch.exp(-v_err / 0.1**2)
      self._seg_ang += torch.exp(-w_err / 0.4**2)
      self._seg_cmd_lin += torch.norm(twist[:, :2], dim=-1)
      self._seg_cmd_ang += twist[:, 2].abs()
      self._seg_steps += 1.0
      # 접촉 스케줄 준수 = 1 - (스윙 다리 접촉력 벌점) - (지지 다리 미끄러짐 벌점), 보상과 같은 식
      if self._foot_site_ids is None:
        self._foot_site_ids = robot.find_sites(tuple(f"foot_{i}" for i in range(1, NUM_LEGS + 1)))[0]
      f = self._env.scene[self.cfg.contact_sensor_name].data.force.view(self.num_envs, NUM_LEGS, -1, 3).sum(2)
      v = robot.data.site_lin_vel_w[:, self._foot_site_ids]
      swing_cost = ((1 - self.desired_contact) * (1 - torch.exp(-torch.sum(f**2, -1) / 1.0**2))).mean(-1)
      stance_cost = (self.desired_contact * (1 - torch.exp(-torch.sum(v**2, -1) / 0.3**2))).mean(-1)
      self._seg_gait += 1.0 - swing_cost - stance_cost
    if env_ids is None:  # 매 스텝: 위상 진행 (서 있는 동안은 멈춤)
      adv = self.frequency * self._env.step_dt * (~self.still).float()
      self.phase = torch.remainder(self.phase + adv, 1.0)
    # 지지 쌍: 몸통이 충분히 기울었을 때만 갱신 (수평일 땐 모호하므로 직전 값 유지)
    from .stance import nearest_pair
    g_b = self._env.scene[self.cfg.entity_name].data.projected_gravity_b
    tilted = g_b[:, 2] > PAIR_UPDATE_GRAVITY_Z
    self.support_pair = torch.where(tilted, nearest_pair(g_b), self.support_pair)
    self.pair_valid = self.pair_valid | tilted
    biped_m = (self.mode == MODE_BIPED) & self.pair_valid
    biped = biped_m.unsqueeze(-1)
    offsets = torch.where(biped, self._pair_offsets[self.support_pair], self._gait_offsets[self.gait])
    self.leg_phase = torch.remainder(self.phase.unsqueeze(-1) + offsets, 1.0)
    self.desired_contact = _smoothed_contact(self.leg_phase, self.duty, self.cfg.kappa)
    self.desired_contact[self.still] = 1.0
    # 2족: 지지 다리(3·4)만 접촉 스케줄, 나머지는 항상 공중
    self.desired_contact = torch.where(biped, self.desired_contact * self._pair_masks[self.support_pair],
                                       self.desired_contact)


def _smoothed_contact(phi: torch.Tensor, duty: torch.Tensor, kappa: float) -> torch.Tensor:
  normal = torch.distributions.Normal(0.0, kappa)
  d = duty.unsqueeze(-1)
  cdf = normal.cdf
  return cdf(phi) * (1 - cdf(phi - d)) + cdf(phi - 1) * (1 - cdf(phi - 1 - d))


@dataclass(kw_only=True)
class BehaviorCommandCfg(CommandTermCfg):
  twist_command_name: str = "twist"
  entity_name: str = "robot"
  mode_probs: dict[str, float] = field(default_factory=lambda: {"walk": 1.0})
  gaits: dict[str, GaitSpec] = field(default_factory=lambda: dict(GAITS))
  swing_height_range: tuple[float, float] = (0.015, 0.035)  # [m]
  body_height_range: tuple[float, float] = (-0.01, 0.01)    # 기본 높이 대비 [m]
  pitch_range: tuple[float, float] = (0.0, 0.0)             # 몸통 pitch 명령 [rad]
  roll_range: tuple[float, float] = (0.0, 0.0)              # 몸통 roll 명령 [rad]
  standing_threshold: float = 0.02  # |twist|가 이보다 작으면 제자리 서기
  step_in_place_prob: float = 0.0   # 속도 명령 0일 때 제자리 걸음 비율 (2족 커리큘럼이 조정)
  biped_duty_range: tuple[float, float] | None = None   # 2족 지지 비율. None: BIPED_GAIT 값 (2족 커리큘럼이 조정)
  biped_freq_range: tuple[float, float] | None = None   # 2족 보행 주파수 [Hz]. None: BIPED_GAIT 값 (커리큘럼이 조정)
  kappa: float = 0.07               # 접촉 스케줄 경계의 부드러움 (WTW)
  # 패턴별 속도 커리큘럼 (켜면 GaitSpec.max_*_vel 대신 학습 중 조정되는 상한을 쓴다)
  speed_curriculum: bool = False
  # 시작 상한 (m/s, rad/s). None: 패턴별 GaitSpec.max_*_vel에서 시작하고 그 아래로는 내리지 않는다.
  # (사용자 지시 "패턴별 속도 상한을 적절히 조정", 2026-11-26)
  speed_curriculum_init: tuple[float, float] | None = None
  # 넘을 수 없는 상한 (m/s, rad/s): 스윙 시간·XL330 속도 한계로 잡은 값
  #   wave  : 한 번에 한 다리, 1~2 Hz, 지지 75~85% -> 시작 0.12, 최대 0.20
  #   crawl : 험지용 0.5~1 Hz 느린 걸음        -> 시작 0.08, 최대 0.12
  #   ripple: 두 다리씩, 1.25~2.5 Hz            -> 시작 0.30, 최대 0.40 (예전 측정 최고 ~0.3, 관절 속도 한계)
  speed_curriculum_bounds: dict[str, tuple[float, float]] = field(default_factory=lambda: {
    "wave": (0.20, 1.2), "crawl": (0.12, 0.8), "ripple": (0.40, 2.0)})
  speed_curriculum_step: tuple[float, float] = (0.01, 0.05)       # 한 번에 조정하는 양
  speed_curriculum_thresholds: tuple[float, float] = (0.6, 0.4)   # (올림, 내림) 추종 점수
  # 접촉 스케줄 준수 점수 하한. 0.85는 너무 높아 상한이 1281 iteration 내내 최저에 묶였음 (준수 ~0.79)
  speed_curriculum_gait_threshold: float = 0.7
  contact_sensor_name: str = "feet_contact"

  def build(self, env: ManagerBasedRlEnv) -> BehaviorCommand:
    return BehaviorCommand(self, env)


##
# Observations
##


def behavior_clock(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  term: BehaviorCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
  return term.clock


def desired_contact_states(env: ManagerBasedRlEnv, command_name: str) -> torch.Tensor:
  term: BehaviorCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
  return term.desired_contact


##
# Rewards (모두 양수 크기를 반환. 페널티는 음수 weight로 건다)
##


def gait_swing_force(
  env: ManagerBasedRlEnv, command_name: str, sensor_name: str, force_scale: float
) -> torch.Tensor:
  """스윙이어야 할 다리가 땅을 누르면 페널티 (WTW tracking_contacts_shaped_force)."""
  term: BehaviorCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.force is not None
  # 발마다 패드 여러 개 -> 다리별 합력
  f = sensor.data.force.view(env.num_envs, NUM_LEGS, -1, 3).sum(dim=2)
  f2 = torch.sum(torch.square(f), dim=-1)
  cost = (1 - term.desired_contact) * (1 - torch.exp(-f2 / force_scale**2))
  return cost.mean(dim=-1)


def gait_stance_velocity(
  env: ManagerBasedRlEnv, command_name: str, vel_scale: float, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
  """지지해야 할 다리가 움직이면(미끄러지면) 페널티 (WTW tracking_contacts_shaped_vel)."""
  term: BehaviorCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
  asset: Entity = env.scene[asset_cfg.name]
  v = asset.data.site_lin_vel_w[:, asset_cfg.site_ids]  # [B, 5, 3]
  v2 = torch.sum(torch.square(v), dim=-1)
  cost = term.desired_contact * (1 - torch.exp(-v2 / vel_scale**2))
  return cost.mean(dim=-1)


def foot_lowest_clearance(
  env: ManagerBasedRlEnv, height_sensor_name: str, asset_cfg: SceneEntityCfg, pad_radii: torch.Tensor,
) -> torch.Tensor:
  """발의 가장 낮은 점(패드 5개 중 최저점)의 지형 위 높이 [B, 5].

  발바닥 중심(site) 높이만 보면, 스윙 중 정강이와 발판이 기울어 X자 팔 끝이 중심보다
  약 2 cm 아래로 처진 것을 놓친다 (2026-11-25 측정: 중심 5.8 cm일 때 최저점 3.8 cm).
  지형 높이는 센서 기준(site 아래 주변 최고 지면)을 그대로 쓴다.
  """
  asset: Entity = env.scene[asset_cfg.name]
  site_z = asset.data.site_pos_w[:, asset_cfg.site_ids, 2]                      # [B, 5]
  pad_z = asset.data.geom_pos_w[:, asset_cfg.geom_ids, 2] - pad_radii           # [B, 25]
  low_z = pad_z.view(env.num_envs, NUM_LEGS, -1).min(dim=-1).values             # [B, 5]
  site_clear = env.scene[height_sensor_name].data.heights                        # site - 지면
  return site_clear - (site_z - low_z)


def swing_height_error(
  env: ManagerBasedRlEnv, command_name: str, height_sensor_name: str, height_scale: float,
  below_weight: float = 1.0, above_weight: float = 1.0,
  asset_cfg: SceneEntityCfg | None = None, pad_radii: tuple[float, ...] | None = None,
) -> torch.Tensor:
  """스윙 중 발 높이가 명령 궤적 h·sin(π s)를 따르도록 (WTW feet_clearance_cmd).

  below_weight / above_weight: 목표보다 낮을 때 / 높을 때의 벌점 배율.
  턱에 걸리는 건 낮을 때뿐이므로 above_weight를 작게 두면 '더 높이 들기'를 허용한다.
  height_sensor_name이 발 주변 넓은 반경의 최소 지상고면, 턱 근처에서 위 단 기준으로 잰다.
  """
  term: BehaviorCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
  if asset_cfg is not None and pad_radii is not None:   # 발의 최저점 기준
    radii = torch.tensor(pad_radii, device=env.device)
    heights = foot_lowest_clearance(env, height_sensor_name, asset_cfg, radii)
  else:                                                   # 발바닥 중심 기준
    heights = env.scene[height_sensor_name].data.heights
  target = term.swing_height.unsqueeze(-1) * torch.sin(math.pi * term.swing_progress)
  err = (heights - target) / height_scale
  sq = torch.where(err < 0, below_weight, above_weight) * torch.square(err)
  cost = (1 - term.desired_contact) * sq
  return cost.mean(dim=-1)


def base_height_tracking(
  env: ManagerBasedRlEnv, command_name: str, height_sensor_name: str,
  nominal_height: float, std: float,
) -> torch.Tensor:
  """몸통 지상고를 (기본 높이 + 명령 오프셋)으로 유지."""
  term: BehaviorCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
  h = env.scene[height_sensor_name].data.heights[:, 0]
  target = nominal_height + term.body_height
  return torch.exp(-torch.square((h - target) / std))


def base_lin_vel_z_l2(env: ManagerBasedRlEnv, scale: float,
                      asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  return torch.square(asset.data.root_link_lin_vel_b[:, 2] / scale)


def base_ang_vel_xy_l2(env: ManagerBasedRlEnv,
                       asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  asset: Entity = env.scene[asset_cfg.name]
  return torch.sum(torch.square(asset.data.root_link_ang_vel_b[:, :2]), dim=-1)


def lin_vel_progress(env: ManagerBasedRlEnv, command_name: str, min_cmd: float = 0.02,
                     asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """진행 보상 (2026-11-26, 사용자 승인): 명령 방향 몸통 속도 / 명령 속도, 0~1로 자름.

  정밀 추종 exp(-err^2/0.1^2)은 명령(0.08~0.30 m/s)에서 멀면 서 있을 때와 차이가 없어
  처음부터 학습하면 제자리걸음에 머물렀다(walk_cap_v2). 이 항은 조금만 나아가도 보상이 생긴다.
  명령 크기가 min_cmd 미만(정지)이면 0. 명령보다 빠른 것은 보상하지 않는다.
  """
  asset: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)[:, :2]
  mag = torch.norm(cmd, dim=-1)
  v = (asset.data.root_link_lin_vel_b[:, :2] * cmd).sum(-1) / mag.clamp(min=min_cmd) ** 2
  return torch.where(mag < min_cmd, torch.zeros_like(mag), v.clamp(0.0, 1.0))


def yaw_rate_progress(env: ManagerBasedRlEnv, command_name: str, min_cmd: float = 0.1,
                      world: bool = False,
                      asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """회전 진행 보상 (2026-11-26, 사용자 승인): 명령 방향 회전 속도 / 명령 회전 속도, 0~1로 자름.

  world=True: 월드 수직축 회전 (롤링·2족처럼 몸통이 선 자세), False: 몸통 z축 (5족).
  명령 크기가 min_cmd 미만이면 0.
  """
  asset: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)[:, 2]
  wz = asset.data.root_link_ang_vel_w[:, 2] if world else asset.data.root_link_ang_vel_b[:, 2]
  r = wz * torch.sign(cmd) / cmd.abs().clamp(min=min_cmd)
  return torch.where(cmd.abs() < min_cmd, torch.zeros_like(cmd), r.clamp(0.0, 1.0))


def joint_acc_l2_policy(env: ManagerBasedRlEnv,
                        asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """관절 가속도 벌점 (WTW/legged_gym dof_acc 방식): sum(((qd_t - qd_{t-1}) / dt_policy)^2).

  관절 떨림 방지 (사용자 지시, 2026-11-26). mjlab joint_acc_l2는 물리 스텝 순간 가속도(qacc)라
  발 충돌 때 크게 튄다. WTW처럼 정책 주기(0.02 s) 관절 속도 변화로 계산한다.
  리셋 직후 첫 스텝은 이전 속도가 다른 에피소드 값이므로 0.
  """
  asset: Entity = env.scene[asset_cfg.name]
  qd = asset.data.joint_vel
  prev = env.__dict__.get("_prev_joint_vel_acc")
  env.__dict__["_prev_joint_vel_acc"] = qd.clone()
  if prev is None or prev.shape != qd.shape:
    return torch.zeros(env.num_envs, device=env.device)
  r = torch.sum(torch.square((qd - prev) / env.step_dt), dim=-1)
  return torch.where(env.episode_length_buf > 1, r, torch.zeros_like(r))


def normalized_torque_l2(env: ManagerBasedRlEnv, max_torque: float,
                         asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """관절 토크 / 정지 토크 의 제곱 평균. XL330 발열·전류 억제."""
  asset: Entity = env.scene[asset_cfg.name]
  return torch.mean(torch.square(asset.data.actuator_force / max_torque), dim=-1)


def torque_excess(env: ManagerBasedRlEnv, max_torque: float, threshold: float = 0.4,
                  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """정지 토크 대비 threshold를 넘는 토크의 제곱 합 (관절마다). 버팀·발열 억제 (2026-11-28).

  normalized_torque_l2(15관절 평균, -0.5)로는 yaw 4개를 정지 토크로 계속 버텨도 초당 -0.13뿐이라
  걷기 정책이 정지 명령에서 관절 한계까지 비튼 채 버텼다 (rl/eval_servo_load.py). 낮은 토크는 그대로 두고
  높은 토크만 관절마다 벌한다: 정지 토크면 (1 - 0.4)^2 = 0.36, 0.3 N·m(이동 중 RMS 수준)면 0.03.
  """
  asset: Entity = env.scene[asset_cfg.name]
  r = asset.data.actuator_force.abs() / max_torque
  return torch.sum(torch.square(torch.clamp(r - threshold, min=0.0)), dim=-1)


def motor_em_torque(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """dcmotor(POSITION) 전자기 토크를 출력 한계로 자르기 전 값으로 다시 계산 [B, 15].

  V = clip(kp (ctrl - q), ±vmax), tau = Kt/R (V - Ke qd)  (gainprm = [R, K, -, -, kp, ki, kd, vmax, mode]).
  시뮬레이션은 이 값을 effort_limit 0.52로 자르지만(제동 포함), 실제 XL330 위치 모드에서는 역구동될 때
  전류가 (V + Ke|w|)/R까지 커져 10.8 rad/s에서 약 0.97 N·m가 된다 (BAM 식, 오픈덕 조사 2026-11-28).
  actuator_force와 자르지 않은 구간에서 6e-8 이내로 같다 (scratchpad tau_em_check.py).
  """
  asset: Entity = env.scene[asset_cfg.name]
  act = asset.actuators[0]
  ids = act.global_ctrl_ids
  gp = env.sim.model.actuator_gainprm
  g = gp[:, ids] if gp.dim() == 3 else gp[ids].unsqueeze(0)
  R, K, kp, vmax = g[..., 0], g[..., 1], g[..., 4], g[..., 7]
  ctrl = env.sim.data.ctrl[:, ids]
  q = asset.data.joint_pos[:, act.target_ids]
  qd = asset.data.joint_vel[:, act.target_ids]
  V = torch.maximum(torch.minimum(kp * (ctrl - q), vmax), -vmax)
  return K / R * (V - K * qd)


def motor_torque_over_limit(env: ManagerBasedRlEnv, limit: float,
                            asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """자르기 전 모터 토크가 limit [N·m]을 넘는 양의 합 (관절마다). 사용자 규칙 '0.52 N·m 절대 초과 금지'를
  실기 기준으로 지키게 한다: 시뮬레이션은 제동 토크를 잘라 보여 주지 않으므로 학습에서 직접 벌한다."""
  return torch.sum(torch.clamp(motor_em_torque(env, asset_cfg).abs() - limit, min=0.0), dim=-1)


@requires_model_fields("actuator_gainprm")
def servo_supply_gain(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None,
                      kp_range: tuple[float, float], supply_range: tuple[float, float],
                      asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> None:
  """서보 게인 + 전원 전압 DR (startup, 기본값 기준이라 누적되지 않음).

  dcmotor POSITION의 kp [V/rad]는 레지스터 P x 전원 전압에 비례하고, 출력 전압 상한 vmax도 전원 전압이다.
  전원 배율 s ~ U(supply_range) (5 V 기준, 배선 강하)는 env마다 하나, 게인 배율은 관절마다:
    kp = kp0 * U(kp_range) * s,  vmax = vmax0 * s
  (microduck vin_range, ToddlerBot '배터리가 낮으면 큰 토크 동작 불가' 교훈.) dr.pd_gains를 대신한다
  (둘 다 gainprm[4]를 기본값 기준으로 덮어쓰므로 함께 쓰면 안 된다).
  """
  asset: Entity = env.scene[asset_cfg.name]
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
  else:
    env_ids = env_ids.to(env.device, dtype=torch.int)
  ids = asset.actuators[0].global_ctrl_ids
  default = env.sim.get_default_field("actuator_gainprm")
  n, m = len(env_ids), len(ids)
  s = torch.empty(n, 1, device=env.device).uniform_(*supply_range)
  kps = torch.empty(n, m, device=env.device).uniform_(*kp_range)
  env.sim.model.actuator_gainprm[env_ids[:, None], ids, 4] = default[ids, 4] * kps * s
  env.sim.model.actuator_gainprm[env_ids[:, None], ids, 7] = default[ids, 7] * s


def stand_still_joint_deviation(env: ManagerBasedRlEnv, command_name: str, threshold: float = 0.02,
                                asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
                                deadband: float = 0.0) -> torch.Tensor:
  """속도 명령이 0일 때 기본 자세에서 벗어난 관절 각 L1 합 (MuJoCo Playground joystick의 stand_still 비용).

  variable_posture(지수 커널, yaw std 0.05)는 한번 크게 벗어나면 기울기가 0이라 되돌릴 이유가 없다.
  L1은 어디서나 같은 기울기를 준다. asset_cfg로 대상 관절을 고른다 (걷기: yaw만 - 몸통 높이·기울기 명령은
  pitch·knee로 만든다).
  deadband: 관절마다 이만큼은 벌점 없음 (pitch·knee: 몸통 높이·기울기 명령에 필요한 범위는 허용하고, 다리를 한계까지
  접어 올리는 것만 막는다. 걷기 v2, 2026-11-28: 정지 명령에서 다리 하나를 pitch -1.87 / knee 1.69로 접어 4족으로 섰다).
  """
  asset: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)
  dev = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
  still = (torch.norm(cmd[:, :3], dim=-1) < threshold).float()
  return torch.sum(torch.relu(dev.abs() - deadband), dim=-1) * still



def stand_still_feet_air(env: ManagerBasedRlEnv, command_name: str, sensor_name: str,
                         threshold: float = 0.02) -> torch.Tensor:
  """속도 명령이 0일 때 땅에 닿지 않은 발의 비율 (0~1).

  걷기 v3 (2026-11-28): 다리를 접어 올리는 것은 막았지만 2·5번 무릎을 한계(1.69)까지 굽혀 그 발을 띄우고
  세 다리로 섰다 (정지 중 28~34% 로봇). 서기 = 다섯 발 모두 디딤.
  """
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.found is not None
  contact = (sensor.data.found.view(env.num_envs, 5, -1) > 0).any(-1).float()
  cmd = env.command_manager.get_command(command_name)
  still = (torch.norm(cmd[:, :3], dim=-1) < threshold).float()
  return (1.0 - contact).mean(-1) * still

def feet_stumble(
  env: ManagerBasedRlEnv, sensor_name: str, ratio: float = 2.0, min_force: float = 0.2
) -> torch.Tensor:
  """발이 계단 턱 옆면을 차는 접촉(수평 힘이 수직 힘의 ratio배 이상)이 있는 다리 비율.

  센서는 global_frame=True 여야 한다 (힘이 월드 좌표).
  """
  sensor: ContactSensor = env.scene[sensor_name]
  assert sensor.data.force is not None
  f = sensor.data.force.view(env.num_envs, NUM_LEGS, -1, 3)  # [B, 다리, 패드, 3]
  fxy = torch.norm(f[..., :2], dim=-1)
  fz = f[..., 2].abs()
  hit = (fxy > ratio * fz) & (fxy > min_force)
  return hit.any(dim=-1).float().mean(dim=-1)


def swing_clearance_while_moving(
  env: ManagerBasedRlEnv, command_name: str, height_sensor_name: str, height_scale: float,
  vel_scale: float, asset_cfg: SceneEntityCfg, above_weight: float = 0.1,
) -> torch.Tensor:
  """궤적 모양을 정하지 않는 발 높이 보상 (legged_gym·mjlab feet_clearance 계열).

  스윙 다리가 앞뒤로 움직이는 동안에만 '명령 높이 이상'을 요구한다 (수평 속도에 비례).
  제자리에서 수직으로 들거나 내리는 동안은 벌점이 없어서, 정책이 스스로
  '들고 -> 옮기고 -> 내리기' 궤적을 찾게 된다. 목표보다 높을 때는 above_weight 배만 벌한다.
  """
  term: BehaviorCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
  asset: Entity = env.scene[asset_cfg.name]
  heights = env.scene[height_sensor_name].data.heights            # [B, 5] 주변 최고 지면 기준
  v_xy = torch.norm(asset.data.site_lin_vel_w[:, asset_cfg.site_ids, :2], dim=-1)  # [B, 5]
  err = (heights - term.swing_height.unsqueeze(-1)) / height_scale
  sq = torch.where(err < 0, 1.0, above_weight) * torch.square(err)
  cost = (1 - term.desired_contact) * sq * (v_xy / vel_scale)
  return cost.mean(dim=-1)


class swing_peak_clearance:
  """궤적 모양을 정하지 않는 발 높이 보상: 스윙 1회의 '최고 높이'만 본다.

  - 높이 = 발의 최저점(패드 5개 중 가장 낮은 점)의 지상고. 지면은 발 주변 최고점(센서).
  - 발이 땅에서 떨어져 있는 동안 최고값을 기록하고, 착지하는 순간 명령 높이와 비교한다.
    낮으면 below_weight, 높으면 above_weight 배로 (오차/height_scale)^2 벌점.
  - 언제 들고 어떻게 옮기는지, 발 속도와는 무관하다 (v9처럼 발을 천천히 옮길 유인이 없음).
  - 제자리 서기(standing) 동안은 계산하지 않는다.
  - 공중에 min_air_time 이상 떠 있었던 스윙만 평가한다. 발이 잠깐 들썩였다 닿는
    접촉 끊김까지 세면 높이 ~0인 '스윙'이 대량으로 벌점을 받는다 (2026-11-25 확인:
    평균 최고 높이가 1 cm로 찍힘). 발을 끌고 가는 경우는 gait_swing_force가 막는다.
  """

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    n = env.num_envs
    self.peak = torch.zeros(n, NUM_LEGS, device=env.device)
    self.prev_contact = torch.ones(n, NUM_LEGS, dtype=torch.bool, device=env.device)
    self.air_time = torch.zeros(n, NUM_LEGS, device=env.device)
    self.radii = torch.tensor(cfg.params["pad_radii"], device=env.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None:
      env_ids = slice(None)
    self.peak[env_ids] = 0.0
    self.prev_contact[env_ids] = True
    self.air_time[env_ids] = 0.0

  def __call__(
    self, env: ManagerBasedRlEnv, command_name: str, contact_sensor_name: str,
    height_sensor_name: str, height_scale: float, below_weight: float, above_weight: float,
    asset_cfg: SceneEntityCfg, pad_radii: tuple[float, ...], min_air_time: float = 0.06,
  ) -> torch.Tensor:
    del pad_radii  # __init__에서 텐서로 보관
    term: BehaviorCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
    sensor: ContactSensor = env.scene[contact_sensor_name]
    assert sensor.data.found is not None
    contact = (sensor.data.found.view(env.num_envs, NUM_LEGS, -1) > 0).any(dim=-1)  # [B, 5]
    low = foot_lowest_clearance(env, height_sensor_name, asset_cfg, self.radii)    # [B, 5]
    self.peak = torch.where(~contact, torch.maximum(self.peak, low), self.peak)
    self.air_time = torch.where(~contact, self.air_time + env.step_dt, self.air_time)
    landed = contact & ~self.prev_contact
    touchdown = landed & (self.air_time >= min_air_time)   # 진짜 스윙만
    err = (self.peak - term.swing_height.unsqueeze(-1)) / height_scale
    sq = torch.where(err < 0, below_weight, above_weight) * torch.square(err)
    active = (~term.still).float().unsqueeze(-1)
    cost = (sq * touchdown.float() * active).sum(dim=-1)
    n_td = touchdown.float().sum()
    if n_td > 0:
      env.extras.setdefault("log", {})["Metrics/swing_peak_lowest_cm"] = (
        (self.peak * touchdown.float()).sum() / n_td * 100)
    self.peak = torch.where(landed, torch.zeros_like(self.peak), self.peak)
    self.air_time = torch.where(landed, torch.zeros_like(self.air_time), self.air_time)
    self.prev_contact = contact
    return cost


def prev_action(env: ManagerBasedRlEnv) -> torch.Tensor:
  """직전 행동의 하나 전 (WTW처럼 a_t, a_{t-1} 두 개를 넣기 위해)."""
  return env.action_manager.prev_action


def orientation_tracking_l2(env: ManagerBasedRlEnv, command_name: str,
                            asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """몸통 기울기가 명령 pitch·roll을 따르도록 (WTW orientation_control). |g_xy - g*_xy|^2."""
  term: BehaviorCommand = env.command_manager.get_term(command_name)  # type: ignore[assignment]
  asset: Entity = env.scene[asset_cfg.name]
  diff = asset.data.projected_gravity_b[:, :2] - term.desired_gravity_b[:, :2]
  return torch.sum(torch.square(diff), dim=-1)


def base_yaw_rate(env: ManagerBasedRlEnv, world: bool = False,
                  asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """몸통 회전 속도 [B, 1]. 추정기의 정답값 (J, 2026-11-27, 사용자 승인). 정책 입력이 아니다:
  정책은 자이로 없이 관측 이력으로 추정기가 낸 값만 받는다. 실기 배포에도 자이로가 필요 없다.
  world=False: 몸통 z축 회전 (5족), True: 월드 수직축 회전 (롤링, 몸통 z축이 구르는 축이라서)."""
  asset: Entity = env.scene[asset_cfg.name]
  w = asset.data.root_link_ang_vel_w if world else asset.data.root_link_ang_vel_b
  return w[:, 2:3]


def foot_friction(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg) -> torch.Tensor:
  """발 마찰계수 (도메인 무작위화로 정해진 값, 발 패드 평균) [B, 1]. 추정기의 정답값."""
  asset: Entity = env.scene[asset_cfg.name]
  ids = asset.indexing.geom_ids[asset_cfg.geom_ids]
  fr = env.sim.model.geom_friction[:, ids, 0]
  if fr.dim() == 1:            # 무작위화 전(모든 env 공유)일 때
    fr = fr.unsqueeze(0).expand(env.num_envs, -1)
  return fr.mean(dim=-1, keepdim=True)


def track_yaw_rate(env: ManagerBasedRlEnv, command_name: str, std: float, world: bool = False,
                   asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """회전 속도 추종 exp(-(wz_cmd - wz)^2/std^2), yaw만 (2026-11-27, 코드 검토).

  mjlab track_angular_velocity는 지수 안에 몸통 롤·피치 각속도(wx^2 + wy^2)도 넣는다. 걷기 K에서 std를
  0.25로 좁히자 회전 보상이 사실상 흔들림 벌점이 됐다 (흔들림 평균 0.64 (rad/s)^2 >> 0.0625).
  롤·피치 흔들림은 ang_vel_xy 항이 따로 맡는다. world=True: 월드 수직축 (롤링·2족).
  좁은 std 하나는 큰 오차(> ~0.4 rad/s)에서 기울기가 거의 0이므로 넓은 std 항을 함께 쓴다.
  """
  asset: Entity = env.scene[asset_cfg.name]
  cmd = env.command_manager.get_command(command_name)[:, 2]
  wz = asset.data.root_link_ang_vel_w[:, 2] if world else asset.data.root_link_ang_vel_b[:, 2]
  return torch.exp(-torch.square(cmd - wz) / std**2)


@requires_model_fields("geom_friction")
def foot_torsion_from_mu(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None,
                         ratio_range: tuple[float, float] = (0.006, 0.010),
                         asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor | None:
  """발 비틀림 마찰 [m] = 미끄럼 마찰 μ x U(ratio_range) (startup, foot_friction 이벤트 뒤에 실행).

  원판 발(반지름 R, 균일 압력)의 비틀림 계수는 약 (2/3)·μ·R (R = 13 mm -> μ x 0.0087 m).
  μ와 따로 뽑으면 미끄러운 바닥에 지름 6 cm 발 같은 수직축 마찰이 생겨 한 발 지지가 그것에 기댈 수 있다
  (코드 검토 2026-11-27). env마다 하나의 비율을 모든 발 패드에 쓴다.
  """
  asset: Entity = env.scene[asset_cfg.name]
  ids = asset.indexing.geom_ids[asset_cfg.geom_ids]
  if env_ids is None:
    env_ids = torch.arange(env.num_envs, device=env.device)
  fr = env.sim.model.geom_friction
  e, g = torch.meshgrid(env_ids.long(), torch.as_tensor(ids, device=env.device).long(), indexing="ij")
  ratio = torch.empty(len(env_ids), 1, device=env.device).uniform_(*ratio_range)
  fr[e, g, 1] = fr[e, g, 0] * ratio
  return None
