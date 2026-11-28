"""서보 부하·발열 감시: Present PWM으로 모터 상 전류·토크를 추정한다 (SPEC 10.6).

XL330 위치 제어 모드(3)는 전류를 제한하지 않고 (Current Limit(38)은 위치 모드에서 적용되지 않음, e-manual),
Present Current(126)는 서보 입력(전원) 쪽 전류라 모터 상 전류(= 토크)가 아니다 (뜻은 실기 시험대로 확인할 것).
그래서 Present Current는 기록만 하고, 판정은 Present PWM(124, ±885 = ±100%)과 입력 전압(144)으로 한다.
학습 모델(unistar_rl/robot.py: MuJoCo dcmotor POSITION, BAM XL330 식별값)과 같은 식:
  V    = PWM/885 · Vin                    모터에 걸린 평균 전압 [V]
  I_ph = (V - Ke·ω) / R                   Ke = Kt = 0.3706 V·s/rad, R = 3.452 Ω, ω = 관절(출력축) 속도
  τ    = Kt · I_ph                        전자기 토크 [N·m] (마찰 전)
  P_cu = I_ph² · R                        구리 손실 [W]
ω는 위치 차분(지난 update와의 차, 약 10 ms 늦음)을 쓴다 (Present Velocity는 펌웨어 필터로 약 30 ms 늦다, BAM).
역구동(제동)일 때는 V와 -Ke·ω가 같은 부호라 |τ|가 정지 토크 0.52 N·m를 넘을 수 있다. 학습 sim은 0.52로 자르고
(robot.py effort_limit) 학습 보상 motor_over_limit이 벌점을 주었을 뿐이라, 런타임은 막지 못하고 감시·기록만 한다.

감시 (관절마다, 토크 켠 동안 매 루프):
  - 창 RMS 토크: rms_window_s(10 s) 창의 sqrt(mean τ²) > rms_warn_nm(0.25) -> 경고
    (ROBOTIS 연속 부하 지침은 정지 토크의 약 1/5 ≈ 0.1 N·m. 0.25는 짧은 동작 여유를 둔 경고 문턱)
  - 지속 고토크: |τ| > tau_high_nm(0.4)가 tau_high_warn_s(2 s) 넘게 이어지면 경고, tau_high_fault_s(> 0일 때) 넘으면 고장
  - 멈춤(stall) 고장: |τ| > stall_tau_nm(0.45) 또는 |PWM| >= stall_pwm_frac(0.95) x 885 가 stall_fault_s(3 s) 넘게
    이어지면 고장 -> SAFE. sim2sim 전 경우(walk·standup·roll·roll_settled)의 최장 연속은 0.82 s (2026-11-28 체크포인트).
    펌웨어 보호(Shutdown 63 = 53: 과부하·과열·전압·전기 충격)와 온도 고장(65 °C) 앞의 런타임 쪽 보호
  - 한계 초과: |τ| > tau_limit_nm(0.52) 스텝 수·최고값 기록, 경고 (역구동 제동·충격)
  - 1차 열 모델 (기록용, 값은 hw_check.py thermal로 맞출 것): d(ΔT)/dt = (P_cu·R_th - ΔT) / τ_th
    thermal_rise_warn_k > 0이면 ΔT 추정 > 그 값에서 경고 (기본 끔)
온도 고장(Present Temperature >= 65 °C, 경고 60 °C)은 SafetyMonitor가 한다 (실측이 우선).
"""
from __future__ import annotations

import math

import numpy as np

DEFAULTS = dict(kt=0.3706, ke=0.3706, resistance=3.452, pwm_full=885, v_nominal=5.0,
                rms_window_s=10.0, rms_warn_nm=0.25, tau_high_nm=0.4, tau_high_warn_s=2.0, tau_high_fault_s=0.0,
                tau_limit_nm=0.52, thermal_r_k_per_w=8.0, thermal_tau_s=120.0, thermal_rise_warn_k=0.0,
                stall_tau_nm=0.45, stall_pwm_frac=0.95, stall_fault_s=3.0)


def phase_current(pwm, vin, omega, ke: float = 0.3706, resistance: float = 3.452, pwm_full: float = 885.0):
  """Present PWM(관절 부호 적용, ±885), 입력 전압 [V], 관절 속도 [rad/s] -> 모터 상 전류 [A]."""
  v = np.asarray(pwm, dtype=np.float64) / pwm_full * np.asarray(vin, dtype=np.float64)
  return (v - ke * np.asarray(omega, dtype=np.float64)) / resistance


class ServoLoadMonitor:
  def __init__(self, cfg: dict | None = None, n: int = 15, dt: float = 0.02):
    c = dict(DEFAULTS)
    c.update({k: v for k, v in (cfg or {}).items() if v is not None})
    self.c = c
    self.n = n
    self.dt = dt
    self.win = max(int(round(float(c["rms_window_s"]) / dt)), 1)
    self.reset()

  def reset(self) -> None:
    n = self.n
    self._sq = np.zeros((self.win, n))           # τ² 고리 버퍼 (창 RMS)
    self._sq_sum = np.zeros(n)
    self._k = 0
    self._filled = 0
    self._q_prev: np.ndarray | None = None
    self._t_prev: float | None = None
    self.vin = np.full(n, float(self.c["v_nominal"]))
    self.omega = np.zeros(n)
    self.i_ph = np.zeros(n)
    self.tau = np.zeros(n)
    self.p_cu = np.zeros(n)
    self.rms = np.zeros(n)
    self.high_s = np.zeros(n)                    # |τ| > tau_high 연속 시간
    self.stall_s = np.zeros(n)                   # 멈춤 조건 (|τ| > stall_tau 또는 PWM 포화) 연속 시간
    self.stall_peak = 0.0                        # 그 최장 [s] (실행 정리)
    self.d_temp = np.zeros(n)                    # 1차 열 모델 온도 상승 추정 [K]
    self.over_limit_steps = np.zeros(n, dtype=np.int64)
    self.tau_peak = np.zeros(n)
    self.steps = 0

  def note_voltage(self, voltage) -> None:
    """느린 읽기(144)의 입력 전압 [V] (관절마다)."""
    if voltage is not None:
      v = np.asarray(voltage, dtype=np.float64)
      self.vin = np.where(np.isfinite(v) & (v > 1.0), v, self.vin)

  def update(self, t: float, pwm, joint_pos, joint_vel=None, voltage=None) -> list[tuple[str, str, str]]:
    """한 루프. pwm: 관절 부호를 적용한 Present PWM [±885]. -> [(종류, 내용, 'warn'|'fault')]."""
    c = self.c
    self.note_voltage(voltage)
    q = np.asarray(joint_pos, dtype=np.float64)
    if self._q_prev is not None and self._t_prev is not None and 0.0 < t - self._t_prev < 0.1:
      self.omega = (q - self._q_prev) / (t - self._t_prev)
    elif joint_vel is not None:
      self.omega = np.asarray(joint_vel, dtype=np.float64)
    else:
      self.omega = np.zeros(self.n)
    dt = (t - self._t_prev) if (self._t_prev is not None and 0.0 < t - self._t_prev < 0.1) else self.dt
    self._q_prev, self._t_prev = q.copy(), float(t)
    self.i_ph = phase_current(pwm, self.vin, self.omega, c["ke"], c["resistance"], c["pwm_full"])
    self.tau = c["kt"] * self.i_ph
    self.p_cu = self.i_ph ** 2 * c["resistance"]
    sq = self.tau ** 2
    self._sq_sum += sq - self._sq[self._k]
    self._sq[self._k] = sq
    self._k = (self._k + 1) % self.win
    self._filled = min(self._filled + 1, self.win)
    self.rms = np.sqrt(np.maximum(self._sq_sum, 0.0) / self.win)      # 창이 덜 찬 동안은 0으로 채운 창 (작게 나옴)
    a = np.abs(self.tau)
    self.high_s = np.where(a > c["tau_high_nm"], self.high_s + dt, 0.0)
    sat = np.abs(np.asarray(pwm, dtype=np.float64)) >= float(c["stall_pwm_frac"]) * float(c["pwm_full"])
    self.stall_s = np.where((a > c["stall_tau_nm"]) | sat, self.stall_s + dt, 0.0)
    self.stall_peak = max(self.stall_peak, float(self.stall_s.max()))
    over = a > c["tau_limit_nm"]
    self.over_limit_steps += over
    self.tau_peak = np.maximum(self.tau_peak, a)
    th = max(float(c["thermal_tau_s"]), 1e-3)
    self.d_temp += (self.p_cu * float(c["thermal_r_k_per_w"]) - self.d_temp) * (1.0 - math.exp(-dt / th))
    self.steps += 1
    out = []
    j = int(np.argmax(self.rms))
    if self._filled >= self.win and self.rms[j] > c["rms_warn_nm"]:
      out.append(("load_rms", f"관절 {j} 토크 RMS {self.rms[j]:.2f} N·m ({c['rms_window_s']:.0f} s 창, PWM 추정) "
                              f"> {c['rms_warn_nm']} (발열: 정지·대기 시간을 줄일 것)", "warn"))
    j = int(np.argmax(self.stall_s))
    if c["stall_fault_s"] and self.stall_s[j] > c["stall_fault_s"]:
      out.append(("load_stall", f"관절 {j} 멈춤: |τ| > {c['stall_tau_nm']} N·m 또는 PWM 포화가 {self.stall_s[j]:.1f} s 연속 "
                                f"(추정 |τ| {a[j]:.2f} N·m, PWM 추정)", "fault"))
    j = int(np.argmax(self.high_s))
    if c["tau_high_fault_s"] and self.high_s[j] > c["tau_high_fault_s"]:
      out.append(("load_high", f"관절 {j} |τ| > {c['tau_high_nm']} N·m {self.high_s[j]:.1f} s 연속 (PWM 추정)", "fault"))
    elif self.high_s[j] > c["tau_high_warn_s"]:
      out.append(("load_high", f"관절 {j} |τ| > {c['tau_high_nm']} N·m {self.high_s[j]:.1f} s 연속 (PWM 추정)", "warn"))
    if over.any():
      k = int(np.argmax(np.where(over, a, 0.0)))
      out.append(("load_limit", f"관절 {k} |τ| {a[k]:.2f} N·m > {c['tau_limit_nm']} (역구동·충격, 학습 sim은 자름)", "warn"))
    if c["thermal_rise_warn_k"] and float(self.d_temp.max()) > c["thermal_rise_warn_k"]:
      k = int(np.argmax(self.d_temp))
      out.append(("load_thermal", f"관절 {k} 온도 상승 추정 {self.d_temp[k]:.0f} K (1차 열 모델)", "warn"))
    return out

  def update_idle(self, t: float) -> None:
    """토크 끈 루프: 토크·손실 0으로 창과 열 모델을 진행한다 (지속 시간 초기화)."""
    dt = (t - self._t_prev) if (self._t_prev is not None and 0.0 < t - self._t_prev < 0.1) else self.dt
    self._q_prev, self._t_prev = None, float(t)
    self.tau[:] = 0.0
    self.i_ph[:] = 0.0
    self.p_cu[:] = 0.0
    self._sq_sum -= self._sq[self._k]
    self._sq[self._k] = 0.0
    self._k = (self._k + 1) % self.win
    self._filled = min(self._filled + 1, self.win)
    self.rms = np.sqrt(np.maximum(self._sq_sum, 0.0) / self.win)
    self.high_s[:] = 0.0
    self.stall_s[:] = 0.0
    self.d_temp -= self.d_temp * (1.0 - math.exp(-dt / max(float(self.c["thermal_tau_s"]), 1e-3)))

  def summary(self) -> dict:
    return {"rms_max": float(self.rms.max()), "tau_peak": self.tau_peak.tolist(),
            "over_limit_steps": self.over_limit_steps.tolist(), "d_temp_max": float(self.d_temp.max()),
            "stall_s_peak": float(self.stall_peak),
            "steps": int(self.steps)}
