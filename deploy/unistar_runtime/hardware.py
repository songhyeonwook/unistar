"""하드웨어 경계: 백엔드 인터페이스, DYNAMIXEL 버스(XL330 x 15), myAHRS+ IMU, 안전 감시.

백엔드(RobotBackend)는 하드웨어(HardwareBackend)와 sim2sim(deploy/sim2sim/backend.py MujocoBackend)이
같은 메서드를 가진다. loop.py는 이 메서드만 쓴다:
  open() / read() -> SensorState / write_goal(q) / set_p_gain(P) / set_torque(on) / torque_on(q, P) / housekeeping() /
  advance() / close()
  쓰기 메서드는 성공 여부(bool)를 돌려준다. set_torque(on)는 '켬·끔이 다시 읽어 확인됨'일 때만 True (하드웨어).
  torque_on(q, P): 시작·SAFE 해제 때 (하드웨어: 워치독 해제 -> P -> Goal -> Goal 다시 읽기 -> 토크 켬 -> 확인).

모터 쪽은 Open Duck Mini v2 런타임을 따른다 (SPEC 10.1): 위치 P만 (D=0), 낮은 P로 시작 -> 높은 P,
관절 영점은 설정 파일, IMU는 별도 스레드에서 최신 값만, 학습에 없던 필터 없음.
레지스터 값은 deploy/config/servo.yaml (모터 조사 결과로 채울 TODO 칸이 있다).
dynamixel_sdk·pyserial은 open() 안에서 import한다 (sim2sim에는 필요 없음).
"""
from __future__ import annotations

import math
import sys
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from .observation import quat_to_rotmat
from .servo_load import ServoLoadMonitor

TICK_PER_RAD = 4096 / (2 * math.pi)        # XL330 위치 분해능 (0.088°)
VEL_UNIT = 0.229 * 2 * math.pi / 60        # Present Velocity 1 LSB = 0.229 rpm = 0.0239808 rad/s
PWM_FULL = 885                             # Present PWM 885 = 100% (PWM Limit 기본값)

# XL330-M288-T 제어표 (ROBOTIS e-manual https://emanual.robotis.com/docs/en/dxl/x/xl330-m288/, Protocol 2.0, 2026-11-28 대조):
# 이름 -> (주소, 바이트). EEPROM 0~63 (토크 끈 상태에서만 쓰기), RAM 64~ (전원 끄면 초기값).
XL330 = {
  "model_number": (0, 2), "firmware_version": (6, 1), "id": (7, 1),
  "baud_rate": (8, 1), "return_delay_time": (9, 1), "drive_mode": (10, 1), "operating_mode": (11, 1),
  "homing_offset": (20, 4), "temperature_limit": (31, 1), "max_voltage_limit": (32, 2), "min_voltage_limit": (34, 2),
  "pwm_limit": (36, 2), "current_limit": (38, 2), "velocity_limit": (44, 4),
  "max_position_limit": (48, 4), "min_position_limit": (52, 4), "startup_configuration": (60, 1),
  "pwm_slope": (62, 1), "shutdown": (63, 1),
  "torque_enable": (64, 1), "led": (65, 1), "status_return_level": (68, 1), "hardware_error_status": (70, 1),
  "position_d_gain": (80, 2), "position_i_gain": (82, 2), "position_p_gain": (84, 2),
  "feedforward_2nd_gain": (88, 2), "feedforward_1st_gain": (90, 2), "bus_watchdog": (98, 1),
  "goal_pwm": (100, 2),
  "profile_acceleration": (108, 4), "profile_velocity": (112, 4), "goal_position": (116, 4),
  "present_pwm": (124, 2), "present_current": (126, 2), "present_velocity": (128, 4),
  "present_position": (132, 4), "present_input_voltage": (144, 2), "present_temperature": (146, 1),
}
# 토크를 끈 상태에서만 쓸 수 있는 EEPROM 영역
EEPROM_REGS = ("baud_rate", "return_delay_time", "drive_mode", "operating_mode", "homing_offset", "temperature_limit",
               "max_voltage_limit", "min_voltage_limit", "pwm_limit", "current_limit",
               "max_position_limit", "min_position_limit", "startup_configuration", "pwm_slope", "shutdown")
# 시작 때 쓰는 목록 (servo.yaml registers, null = 건드리지 않음). EEPROM은 다를 때만 쓰고(쓰기 수명), RAM은 매번 쓴다.
# 모두 다시 읽어 확인한다. baud_rate는 쓰지 않고 확인만 (다르면 그 보레이트로는 통신 자체가 안 된다).
# 위치 읽기에 영향을 주는 것(operating_mode·drive_mode·homing_offset)은 영점 보정 전에도 맞춘다 (POSITION_REGS, hw_check zero).
# startup_configuration(60)은 펌웨어 v46부터 있다 (그 아래 펌웨어 서보는 건너뜀).
INIT_EEPROM = ("operating_mode", "return_delay_time", "drive_mode", "homing_offset", "pwm_limit", "pwm_slope",
               "startup_configuration", "temperature_limit", "current_limit", "max_voltage_limit", "min_voltage_limit",
               "shutdown")
INIT_RAM = ("goal_pwm", "position_p_gain", "position_i_gain", "position_d_gain", "feedforward_1st_gain",
            "feedforward_2nd_gain", "profile_acceleration", "profile_velocity")
POSITION_REGS = ("operating_mode", "drive_mode", "homing_offset", "return_delay_time")
# 부호 있는 레지스터 (2의 보수). 나머지는 부호 없음 (예: PWM Slope 140, Shutdown 53을 음수로 읽지 않게)
SIGNED_REGS = ("homing_offset", "bus_watchdog", "goal_pwm", "goal_position", "present_pwm", "present_current",
               "present_velocity", "present_position")
STARTUP_CONFIG_MIN_FW = 46
# 매 루프 빠른 읽기: Present PWM(124,2) Current(126,2) Velocity(128,4) Position(132,4) = 124~135 연속 12 byte
FAST_ADDR, FAST_LEN = 124, 12
FAST_SYNC_MIN_FW = 46                      # Fast Sync Read(0x8A): XL330 펌웨어 v46 이상 (Protocol 2.0 e-manual)
RDT_US_PER_UNIT = 2.0                      # Return Delay Time 1 = 2 µs (기본 250 = 500 µs)


def joint_type_limits(table: dict, joint_names: list[str]) -> dict:
  """servo.yaml position_limits_rad {yaw: [lo, hi], pitch: .., knee: ..} -> {"lower": [15], "upper": [15]} (관절 순서)."""
  lo, hi = [], []
  for n in joint_names:
    r = table[n.split("_")[0]]
    lo.append(float(r[0]))
    hi.append(float(r[1]))
  return {"lower": lo, "upper": hi}


@dataclass
class SensorState:
  t: float                                  # [s] 백엔드 시계 (하드웨어: 단조 시계, sim: 시뮬레이션 시간)
  joint_pos: np.ndarray                     # [15] rad, 서보 엔코더 (영점·방향 보정 후)
  joint_vel: np.ndarray                     # [15] rad/s
  gravity_b: np.ndarray                     # [3] 몸통 기준 중력 단위벡터 (정책 입력)
  gyro_b: np.ndarray                        # [3] rad/s 몸통 좌표 (정책 입력 아님: 판정·안전용)
  quat_wxyz: np.ndarray | None = None       # 몸통 자세 (IMU 월드 기준, yaw는 의미 없음)
  accel_b: np.ndarray | None = None         # [3] m/s² 비력
  current: np.ndarray | None = None         # [15] A  Present Current (XL330: 입력 쪽 전류, 기록만)
  pwm: np.ndarray | None = None             # [15] Present PWM (±885 = ±100%, 관절 방향 부호 적용). 상 전류·토크 추정용
  temperature: np.ndarray | None = None     # [15] °C (느린 주기 읽기, 이번 루프에 없으면 None)
  voltage: np.ndarray | None = None         # [15] V
  hw_error: np.ndarray | None = None        # [15] Hardware Error Status
  watchdog: np.ndarray | None = None        # [15] Bus Watchdog(98) 값 (-1 = 워치독 오류: Goal 쓰기가 거부됨)
  torque_enable: np.ndarray | None = None   # [15] Torque Enable(64) (느린 읽기, hw_error 묶음 64~70)
  watchdog_expected: int | None = None      # servo.yaml registers.bus_watchdog (서보 리셋 감지: 값이 0으로 돌아감)
  slow_age: dict | None = None              # {느린 묶음: 마지막 성공 읽기 뒤 시간 [s]} (하드웨어만)
  joint_vel_fd: np.ndarray | None = None    # [15] rad/s 위치 차분 속도 (안전 감시 과속 보조 판정·로그, 정책 입력 아님)
  comm_ok: bool = True                      # 이번 Sync Read 성공 여부
  imu_age: float = 0.0                      # [s] IMU 최신 값의 나이
  truth: dict = field(default_factory=dict) # sim2sim 참값 (평가·로그용, 하드웨어에는 없음)


class RobotBackend:
  """하드웨어·sim2sim 공통 인터페이스."""

  realtime = True        # True: 루프가 벽시계로 50 Hz를 맞춘다. sim2sim은 advance()가 시간을 진행.

  def open(self) -> None: ...
  def read(self) -> SensorState: raise NotImplementedError
  def write_goal(self, q: np.ndarray) -> bool: raise NotImplementedError
  def set_p_gain(self, p: int) -> bool: return True
  def set_torque(self, on: bool) -> bool: return True

  def torque_on(self, q: np.ndarray, p: int) -> bool:
    """토크 켜기 (시작·SAFE 해제): P -> Goal = q -> 토크 켬. 하드웨어는 워치독 해제·Goal 다시 읽기·토크 확인을 더한다."""
    ok = lambda r: r is None or bool(r)  # noqa: E731
    return ok(self.set_p_gain(p)) and ok(self.write_goal(q)) and ok(self.set_torque(True))

  def housekeeping(self) -> None: ...
  def advance(self) -> None: ...
  def close(self) -> None: ...


def _signed(v: int, nbytes: int) -> int:
  bits = 8 * nbytes
  return v - (1 << bits) if v >= (1 << (bits - 1)) else v


def rpy_matrix(rpy_deg) -> np.ndarray:
  """R = Rz(yaw) Ry(pitch) Rx(roll) [deg]."""
  r, p, y = np.radians(np.asarray(rpy_deg, dtype=np.float64))
  rx = np.array([[1, 0, 0], [0, math.cos(r), -math.sin(r)], [0, math.sin(r), math.cos(r)]])
  ry = np.array([[math.cos(p), 0, math.sin(p)], [0, 1, 0], [-math.sin(p), 0, math.cos(p)]])
  rz = np.array([[math.cos(y), -math.sin(y), 0], [math.sin(y), math.cos(y), 0], [0, 0, 1]])
  return rz @ ry @ rx


##
# DYNAMIXEL 버스
##


class DynamixelBus:
  """XL330 15축: 매 루프 빠른 읽기 한 번(PWM·전류·속도·위치 124~135, 12 byte) + Sync Write(Goal Position).
  빠른 읽기는 Fast Sync Read(0x8A, 상태 패킷 하나에 15개, 펌웨어 v46 이상 + dynamixel_sdk 4.x fastSyncRead)를 쓰고,
  안 되면 보통 Sync Read(0x82, 서보마다 상태 패킷)로 같은 12 byte를 읽는다 (servo.yaml read.fast_sync_read: auto).
  느린 레지스터(전압·온도 144~146, Torque Enable 64 ~ Hardware Error 70, Bus Watchdog 98)는 housekeeping에서 돌아가며
  하나씩 읽는다 (서보 리셋 감지: 토크 켠 동안 Torque Enable 0 또는 워치독이 설정값이 아니면 SAFE).

  상태 패킷 시간 초과: dynamixel_sdk 기본은 LATENCY_TIMER 16 ms(FTDI U2D2 값)로 Sync Read 한 번에
  (11 + 길이) x 15 x 0.01 + 2 x 16 + 2 ≈ 37 ms를 기다린다 (OpenRB-150은 USB CDC). 패킷 하나만 빠져도 루프 주기 고장이
  나므로 txPacket 뒤 setPacketTimeoutMillis(전송 시간 + read.timeout_margin_ms)로 직접 정한다 (timeout_ms).
  port.is_using: SDK는 Sync Read 송신 ~ 첫 상태 패킷 사이에 True다. 버스는 주 스레드 하나만 쓰므로 거래를 시작할 때
  True면 끊긴 거래의 흔적이다 -> 풀고(stale_busy 횟수) 진행한다 (안 풀면 토크 끔이 COMM_PORT_BUSY로 조용히 버려진다).

  서보 위치 한계 (Min/Max Position Limit 52/48) = 학습 관절 목표 범위 JOINT_TARGET_CLIP (servo.yaml position_limits_rad,
  URDF 한계 0.05 rad 안쪽). 방향 부호 -1이면 tick 하한·상한이 바뀐다. e-manual: Goal Position 범위 = Min~Max Position Limit
  (범위 밖 쓰기의 응답은 문서에 없음. 거부(Data Range Error)되면 Sync Write는 상태 패킷이 없어 조용히 버려진다)
  -> write_goal이 tick을 같은 범위로 자른다."""

  SLOW_GROUPS = ("volt_temp", "hw_error", "watchdog")

  def __init__(self, cfg: dict, joint_names: list[str]):
    self.cfg = cfg
    self.joint_names = list(joint_names)
    js = cfg["joints"]
    self.ids = [int(js[n][0]) for n in self.joint_names]
    self.sign = np.array([float(js[n][1]) for n in self.joint_names])
    self.zero = np.array([float(js[n][2]) for n in self.joint_names])
    rd = cfg.get("read") or {}
    self.slow_every = int(rd.get("slow_every", 10))
    self.margin_ms = float(rd.get("timeout_margin_ms", 4.0))
    self.fast_cfg = rd.get("fast_sync_read", "auto")           # auto / true / false
    self.fast_min_fw = int(rd.get("fast_min_firmware", FAST_SYNC_MIN_FW))
    self.fast_mode = False                                     # open() 뒤: True = Fast Sync Read, False = 보통 Sync Read
    self.firmware: list[int] = []
    # 위치 한계 [rad] (관절 좌표) -> tick (서보 좌표)
    if cfg.get("position_limits") is not None:
      lim = cfg["position_limits"]
    elif cfg.get("position_limits_rad") is not None:
      lim = joint_type_limits(cfg["position_limits_rad"], self.joint_names)
    else:
      lim = None
    self.limits_rad = lim
    self.tick_lo, self.tick_hi, self.limit_error = self.position_limit_ticks(lim)
    self._n = 0
    self._dxl = None
    self.rdt_us = 0.0            # 서보 Return Delay Time 최댓값 [µs] (open()이 읽음, 설정 뒤 0). 시간 초과 계산에 넣는다
    self.stale_busy = 0          # 끊긴 거래 흔적(is_using)을 푼 횟수
    self.read_fail = 0           # Sync Read 실패 누적
    self.write_fail = 0          # Sync Write 실패 누적
    self.last_read_ms = 0.0
    self.config_report: dict = {}

  # -- 변환
  def ticks_to_rad(self, ticks: np.ndarray) -> np.ndarray:
    return self.sign * (ticks - self.zero) / TICK_PER_RAD

  def rad_to_ticks(self, q: np.ndarray) -> np.ndarray:
    return np.round(self.zero + self.sign * np.asarray(q) * TICK_PER_RAD).astype(np.int64)

  def position_limit_ticks(self, lim: dict | None):
    """관절 위치 한계 [rad] -> (tick 하한 [15], tick 상한 [15], 오류 문자열|None). 안쪽으로 올림/내림
    (tick 범위가 rad 범위를 넘지 않게). 부호 -1이면 두 끝이 바뀐다. 0~4095를 넘으면(영점이 끝에 가까움) 오류."""
    if lim is None:
      return np.zeros(len(self.ids), dtype=np.int64), np.full(len(self.ids), 4095, dtype=np.int64), None
    ends = self.zero + self.sign * np.array([lim["lower"], lim["upper"]]) * TICK_PER_RAD     # [2, 15]
    lo = np.ceil(ends.min(0) - 1e-6).astype(np.int64)
    hi = np.floor(ends.max(0) + 1e-6).astype(np.int64)
    bad = [self.joint_names[k] for k in range(len(self.ids)) if lo[k] < 0 or hi[k] > 4095 or lo[k] >= hi[k]]
    err = (f"관절 {bad}: 위치 한계가 tick 0~4095를 넘음 (영점을 2048 근처로, 혼 위치 조정)" if bad else None)
    return np.clip(lo, 0, 4095), np.clip(hi, 0, 4095), err

  def timeout_ms(self, data_length: int, n: int | None = None, fast: bool = False) -> float:
    """Sync Read 상태 패킷 전송 시간 + 서보 응답 지연(Return Delay Time) + 여유 [ms] (1 byte = 10 bit).
    보통 Sync Read: 서보마다 상태 패킷 (11 + 길이) byte x n.
    Fast Sync Read: 상태 패킷 하나 = 머리 7 + 명령 1 + n x (오류 1 + ID 1 + 길이 + CRC 2) byte (마지막 CRC가 패킷 CRC).
    응답 지연은 서보마다 한 번으로 잡는다 (Fast는 문서에 없음 -> 보수적으로 같게). 설정(RDT 0) 뒤에는 0."""
    n = len(self.ids) if n is None else n
    nbytes = (8 + n * (data_length + 4)) if fast else (11 + data_length) * n
    return nbytes * 10.0 / float(self.cfg["baudrate"]) * 1e3 + n * self.rdt_us * 1e-3 + self.margin_ms

  # -- 연결·설정
  def open(self, configure: bool = True) -> None:
    """configure=False: 레지스터를 쓰지 않고 연결만 (점검용. 영점 보정은 normalize_position_registers() 뒤에).
    순서: ping -> 펌웨어·Return Delay Time 읽기 -> (configure) 레지스터 설정 -> 읽기 묶음(시간 초과 = 지금 RDT 기준)
    -> 빠른 읽기 방식 시험. Fast Sync Read 시험은 설정 뒤 (공장 RDT 250 = 500 µs/서보면 시험이 시간 초과로 실패해
    세션 내내 보통 Sync Read로 떨어졌다)."""
    import dynamixel_sdk as dxl   # pip install dynamixel-sdk
    c = self.cfg
    self._dxl = dxl
    self.port = dxl.PortHandler(c["port"])
    self.packet = dxl.PacketHandler(float(c["protocol"]))
    if not self.port.openPort():
      raise IOError(f"포트를 열 수 없음: {c['port']}")
    if not self.port.setBaudRate(int(c["baudrate"])):
      raise IOError(f"보레이트 설정 실패: {c['baudrate']}")
    missing = [i for i in self.ids if self.packet.ping(self.port, i)[1] != dxl.COMM_SUCCESS]
    if missing:
      raise IOError(f"응답 없는 서보 ID: {missing}")
    self.firmware = [self.read_reg(i, "firmware_version") for i in self.ids]
    want = self.fast_cfg.strip().lower() if isinstance(self.fast_cfg, str) else self.fast_cfg
    if (want is True or want == "true") and min(self.firmware) < self.fast_min_fw:
      old = {self.joint_names[k]: f for k, f in enumerate(self.firmware) if f < self.fast_min_fw}
      raise IOError(f"read.fast_sync_read: true 인데 펌웨어 v{self.fast_min_fw} 미만 서보 {old} "
                    "(Fast Sync Read 불가: auto 또는 false로, 또는 펌웨어 갱신)")
    self.update_return_delay()
    self._goal = dxl.GroupSyncWrite(self.port, self.packet, 116, 4)
    self._build_groups()
    if configure:
      self.configure()
    self._setup_fast_read()

  def update_return_delay(self) -> None:
    """서보 Return Delay Time(9)을 읽어 시간 초과 계산에 쓴다 (공장값 250 = 500 µs면 15축 7.5 ms 더 기다림)."""
    rdt = [self.read_reg(i, "return_delay_time") for i in self.ids]
    self.rdt_us = float(max(rdt)) * RDT_US_PER_UNIT

  def _build_groups(self) -> None:
    """느린 읽기·확인용 묶음 (시간 초과가 RDT에 따라 바뀌므로 RDT를 바꾸면 다시 만든다)."""
    self._slow = {"volt_temp": self._group_read(144, 3),      # 전압 2 + 온도 1
                  "hw_error": self._group_read(64, 7),        # Torque Enable(64) ~ Hardware Error Status(70)
                  "watchdog": self._group_read(98, 1)}        # Bus Watchdog (-1 = 오류)
    self._torque_rd = self._group_read(64, 1)                 # Torque Enable 확인용
    self._goal_rd = self._group_read(116, 4)                  # Goal Position 다시 읽기 (토크 켜기 전 확인)

  def _setup_fast_read(self) -> None:
    """빠른 읽기 방식: Fast Sync Read는 펌웨어 v46 이상(모든 서보) + SDK fastSyncRead 있을 때. auto면 한 번 시험해 보고
    실패하면 보통 Sync Read로 (OpenRB-150 브리지·펌웨어 문제). true면 실패 시 오류 (펌웨어 부족은 open()이 먼저 막음)."""
    sdk_ok = hasattr(self._dxl.GroupSyncRead, "fastSyncReadTxPacket")
    fw_ok = bool(self.firmware) and min(self.firmware) >= self.fast_min_fw
    want = self.fast_cfg
    if isinstance(want, str):
      want = want.strip().lower()
    use = (want is True or want == "true") or (want == "auto" and sdk_ok and fw_ok)
    if use and not sdk_ok:
      raise IOError("read.fast_sync_read: true 인데 dynamixel_sdk에 fastSyncRead가 없음 (dynamixel-sdk 4.x 필요)")
    self.fast_mode = bool(use)
    self._fast = self._group_read(FAST_ADDR, FAST_LEN, fast=self.fast_mode)
    why = (f"펌웨어 {sorted(set(self.firmware))}" + ("" if fw_ok else f" (< v{self.fast_min_fw})")
           + ("" if sdk_ok else ", SDK에 fastSyncRead 없음") + f", 응답 지연 {self.rdt_us:.0f} µs")
    if self.fast_mode and want == "auto" and not self._sync_read(self._fast):
      self.read_fail -= 1                                      # 시험 실패는 루프 실패로 세지 않는다
      print(f"Fast Sync Read 시험 실패 -> 보통 Sync Read로 ({why}; OpenRB-150 브리지·펌웨어 확인)",
            file=sys.stderr, flush=True)
      self.fast_mode = False
      self._fast = self._group_read(FAST_ADDR, FAST_LEN, fast=False)
    self.fast_info = (f"{'Fast Sync Read(0x8A)' if self.fast_mode else 'Sync Read(0x82)'} {FAST_ADDR}~"
                      f"{FAST_ADDR + FAST_LEN - 1} x {len(self.ids)}, 시간 초과 {self._fast.timeout:.2f} ms, {why}")

  def _group_read(self, addr: int, n: int, fast: bool = False):
    g = self._dxl.GroupSyncRead(self.port, self.packet, addr, n)
    for i in self.ids:
      g.addParam(i)
    g.timeout = self.timeout_ms(n, fast=fast)
    g.fast = bool(fast)
    return g

  def _free_port(self) -> None:
    if self.port.is_using:
      self.stale_busy += 1
      self.port.is_using = False

  def _sync_read(self, g) -> bool:
    """txPacket -> 시간 초과를 직접 정함 -> rxPacket (Fast Sync Read면 fastSyncRead*Packet). 성공 여부."""
    self._free_port()
    t0 = time.perf_counter()
    fast = getattr(g, "fast", False)
    ok = (g.fastSyncReadTxPacket() if fast else g.txPacket()) == self._dxl.COMM_SUCCESS
    if ok:
      self.port.setPacketTimeoutMillis(g.timeout)
      ok = (g.fastSyncReadRxPacket() if fast else g.rxPacket()) == self._dxl.COMM_SUCCESS
    self.port.is_using = False
    self.last_read_ms = (time.perf_counter() - t0) * 1e3
    if not ok:
      self.read_fail += 1
    return ok

  def write_reg(self, dxl_id: int, name: str, value: int) -> None:
    addr, n = XL330[name]
    fn = {1: self.packet.write1ByteTxRx, 2: self.packet.write2ByteTxRx, 4: self.packet.write4ByteTxRx}[n]
    self._free_port()
    res, err = fn(self.port, dxl_id, addr, int(value) & ((1 << (8 * n)) - 1))
    if res != self._dxl.COMM_SUCCESS or err != 0:
      raise IOError(f"ID {dxl_id} {name}={value} 쓰기 실패: {self.packet.getTxRxResult(res)} / "
                    f"{self.packet.getRxPacketError(err)}")

  def read_reg(self, dxl_id: int, name: str) -> int:
    addr, n = XL330[name]
    fn = {1: self.packet.read1ByteTxRx, 2: self.packet.read2ByteTxRx, 4: self.packet.read4ByteTxRx}[n]
    self._free_port()
    val, res, err = fn(self.port, dxl_id, addr)
    if res != self._dxl.COMM_SUCCESS:
      raise IOError(f"ID {dxl_id} {name} 읽기 실패: {self.packet.getTxRxResult(res)}")
    return _signed(val, n) if name in SIGNED_REGS else int(val)

  def wanted_registers(self, k: int, names: tuple | None = None) -> dict:
    """관절 k 서보에 시작 때 맞출 값 {이름: 값} (servo.yaml registers, null 제외 + 위치 한계 tick).
    names가 있으면 그 레지스터만 (위치 한계·워치독 제외). startup_configuration은 펌웨어 v46 이상 서보만."""
    regs = self.cfg["registers"]
    old_fw = bool(self.firmware) and self.firmware[k] < STARTUP_CONFIG_MIN_FW
    want = {name: int(regs[name]) for name in (names or INIT_EEPROM + INIT_RAM) if regs.get(name) is not None
            and not (name == "startup_configuration" and old_fw)}
    if names is not None:
      return want
    if self.limits_rad is not None and regs.get("set_position_limits", True):
      want["min_position_limit"], want["max_position_limit"] = int(self.tick_lo[k]), int(self.tick_hi[k])
    if regs.get("bus_watchdog") is not None:
      want["bus_watchdog"] = int(regs["bus_watchdog"])
    return want

  def configure(self) -> dict:
    """시작 레지스터 설정 (매 부팅): 토크 끔 확인 -> EEPROM (다를 때만 쓰기) -> RAM (매번) -> 모두 다시 읽어 확인.
    RAM(Goal PWM·P/I/D·피드포워드·프로파일·워치독)은 전원을 끄면 초기값(P 400 등)으로 돌아가므로 매번 써야 한다.
    Operating Mode를 바꾸면 프로파일이 0으로 바뀌므로 EEPROM 다음에 RAM을 쓴다. 맞지 않으면 IOError. -> 보고 dict.
    끝나면 Return Delay Time을 다시 읽고 읽기 묶음의 시간 초과를 다시 계산한다."""
    regs = self.cfg["registers"]
    if self.limits_rad is not None and regs.get("set_position_limits", True) and self.limit_error:
      raise IOError(self.limit_error)
    if not self.set_torque(False):
      raise IOError("레지스터 설정 전 토크 끔 확인 실패 (EEPROM은 토크를 끈 상태에서만 써진다)")
    rep = {"eeprom_written": 0, "eeprom_same": 0, "ram_written": 0, "mismatch": [], "baud_mismatch": []}
    for k, i in enumerate(self.ids):
      if regs.get("baud_rate") is not None and self.read_reg(i, "baud_rate") != int(regs["baud_rate"]):
        rep["baud_mismatch"].append(self.joint_names[k])
      want = self.wanted_registers(k)
      for name in INIT_EEPROM + ("min_position_limit", "max_position_limit"):
        if name in want:
          if self.read_reg(i, name) == want[name]:
            rep["eeprom_same"] += 1
          else:
            self.write_reg(i, name, want[name])
            rep["eeprom_written"] += 1
      for name in INIT_RAM:
        if name in want:
          self.write_reg(i, name, want[name])
          rep["ram_written"] += 1
      if "bus_watchdog" in want:
        self.write_reg(i, "bus_watchdog", 0)            # 이전 실행의 워치독 오류(-1) 해제 (e-manual: 0을 써야 풀림)
        self.write_reg(i, "bus_watchdog", want["bus_watchdog"])
    rep["mismatch"] = self.verify_registers()
    self.config_report = rep
    self.update_return_delay()
    self._build_groups()
    if rep["mismatch"] or rep["baud_mismatch"]:
      raise IOError(f"서보 레지스터 확인 실패: {rep['mismatch'][:6]} 보레이트 코드 다름 {rep['baud_mismatch']}")
    return rep

  def normalize_position_registers(self) -> list[tuple[str, str, int, int]]:
    """영점 보정·점검 전: 위치 읽기에 영향을 주는 EEPROM(Operating Mode·Drive Mode·Homing Offset)과 Return Delay Time을
    servo.yaml 값으로 맞추고 다시 읽어 확인한다 (토크 끔 확인 뒤, 다를 때만 쓰기). 매 부팅 configure()가 같은 값을 쓰므로,
    여기서 맞추지 않고 잰 영점은 다른 Drive Mode(역방향 bit0)·Homing Offset 아래 값이 되어 조용히 틀린다.
    -> [(관절, 레지스터, 전 값, 새 값)] (바꾼 것). 확인 실패면 IOError."""
    if not self.set_torque(False):
      raise IOError("토크 끔 확인 실패 (EEPROM은 토크를 끈 상태에서만 써진다)")
    changed = []
    for k, i in enumerate(self.ids):
      for name, v in self.wanted_registers(k, POSITION_REGS).items():
        old = self.read_reg(i, name)
        if old != v:
          self.write_reg(i, name, v)
          changed.append((self.joint_names[k], name, old, v))
        got = self.read_reg(i, name)
        if got != v:
          raise IOError(f"{self.joint_names[k]} {name}: 썼지만 {got} != {v}")
    self.update_return_delay()
    self._build_groups()
    if hasattr(self, "_fast"):
      self._fast = self._group_read(FAST_ADDR, FAST_LEN, fast=self.fast_mode)
    return changed

  def verify_registers(self) -> list[tuple[str, str, int, int]]:
    """시작 목록 다시 읽기 -> [(관절, 레지스터, 읽은 값, 원하는 값)] (다른 것만)."""
    bad = []
    for k, i in enumerate(self.ids):
      for name, v in self.wanted_registers(k).items():
        got = self.read_reg(i, name)
        if got != v:
          bad.append((self.joint_names[k], name, got, v))
    return bad

  # -- 매 루프
  def read_fast(self):
    """빠른 읽기 124~135 -> (q [15] rad, q̇ [15] rad/s, 전류 [15] A, PWM [15] ±885) 또는 통신 실패 시 None.
    모두 관절 방향 부호를 적용한다 (PWM·전류 부호 = 관절 토크 방향)."""
    g = self._fast
    if not self._sync_read(g):
      return None
    n = len(self.ids)
    pwm, cur, vel, pos = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    for k, i in enumerate(self.ids):
      if not g.isAvailable(i, FAST_ADDR, FAST_LEN):
        return None
      pwm[k] = _signed(g.getData(i, 124, 2), 2)
      cur[k] = _signed(g.getData(i, 126, 2), 2)
      vel[k] = _signed(g.getData(i, 128, 4), 4)
      pos[k] = _signed(g.getData(i, 132, 4), 4)
    return (self.ticks_to_rad(pos), self.sign * vel * VEL_UNIT, self.sign * cur * 1e-3,   # XL330 전류 1 mA/LSB
            self.sign * pwm)

  def read_group(self, name: str) -> dict | None:
    """느린 레지스터 한 묶음 -> {칸: [15]} 또는 실패 시 None."""
    g = self._slow[name]
    if not self._sync_read(g):
      return None
    if name == "volt_temp":
      return {"voltage": np.array([g.getData(i, 144, 2) * 0.1 for i in self.ids]),
              "temperature": np.array([g.getData(i, 146, 1) for i in self.ids], dtype=np.float64)}
    if name == "hw_error":
      return {"hw_error": np.array([g.getData(i, 70, 1) for i in self.ids], dtype=np.int64),
              "torque_enable": np.array([g.getData(i, 64, 1) for i in self.ids], dtype=np.int64)}
    return {"watchdog": np.array([_signed(g.getData(i, 98, 1), 1) for i in self.ids], dtype=np.int64)}

  def read_slow(self) -> tuple[str, dict | None] | None:
    """slow_every 루프마다 느린 묶음 3개(전압·온도 / 토크 켬·오류 / 워치독)를 한 루프에 하나씩 돌아가며 읽는다.
    루프 하나의 버스 시간이 커지지 않게 (묶음 하나 ≤ 약 3 ms + USB 왕복). -> (묶음 이름, 값 또는 실패 시 None),
    이번 루프에 읽을 차례가 없으면 None."""
    k = self._n % self.slow_every
    self._n += 1
    if k >= len(self.SLOW_GROUPS):
      return None
    name = self.SLOW_GROUPS[k]
    return name, self.read_group(name)

  def read_goal_ticks(self) -> np.ndarray | None:
    """Goal Position(116) [15] tick (서보 좌표) 또는 읽기 실패 시 None."""
    g = self._goal_rd
    if not self._sync_read(g):
      return None
    return np.array([_signed(g.getData(i, 116, 4), 4) for i in self.ids], dtype=np.int64)

  def write_goal(self, q: np.ndarray) -> bool:
    ticks = np.clip(self.rad_to_ticks(q), self.tick_lo, self.tick_hi)     # 서보 위치 한계 밖 Goal은 거부되므로
    self._goal.clearParam()
    for i, t in zip(self.ids, ticks):
      self._goal.addParam(i, list(int(t).to_bytes(4, "little")))
    self._free_port()
    ok = self._goal.txPacket() == self._dxl.COMM_SUCCESS
    if not ok:
      self.write_fail += 1
    return ok

  def _sync_write_all(self, name: str, values) -> bool:
    addr, n = XL330[name]
    w = self._dxl.GroupSyncWrite(self.port, self.packet, addr, n)
    for i, v in zip(self.ids, values):
      w.addParam(i, list((int(v) & ((1 << (8 * n)) - 1)).to_bytes(n, "little")))
    self._free_port()
    ok = w.txPacket() == self._dxl.COMM_SUCCESS
    if not ok:
      self.write_fail += 1
    return ok

  def torque_states(self) -> np.ndarray | None:
    """Torque Enable [15] (응답 없는 서보는 -1) 또는 Sync Read 전체 실패 시 None."""
    g = self._torque_rd
    ok = self._sync_read(g)
    out = np.full(len(self.ids), -1, dtype=np.int64)
    if ok:
      for k, i in enumerate(self.ids):
        out[k] = g.getData(i, 64, 1)
      return out
    for k, i in enumerate(self.ids):        # 일부만 응답: 하나씩
      self._free_port()
      v, res, _ = self.packet.read1ByteTxRx(self.port, i, 64)
      if res == self._dxl.COMM_SUCCESS:
        out[k] = v
    return out

  def set_torque(self, on: bool, tries: int = 3) -> bool:
    """켬·끔 모두: 최대 tries번 Sync Write로 보내고 Torque Enable을 다시 읽어 15개 모두 원하는 값이어야 True.
    Sync Write로 확인 안 된 서보는 하나씩 응답 있는 쓰기(write1ByteTxRx)로 다시 보낸다.
    (켬 확인: Hardware Error가 걸린 서보·전원이 순간 끊겨 리셋된 서보는 켜지지 않는다 -> 한 다리만 힘이 빠진 채 시작하지 않게)"""
    v = 1 if on else 0
    bad = list(range(len(self.ids)))
    for _ in range(tries):
      self._sync_write_all("torque_enable", [v] * len(self.ids))
      st = self.torque_states()
      bad = [k for k in range(len(self.ids)) if st is None or st[k] != v]
      if not bad:
        return True
      for k in bad:
        self._free_port()
        self.packet.write1ByteTxRx(self.port, self.ids[k], 64, v)
    st = self.torque_states()
    bad = [k for k in range(len(self.ids)) if st is None or st[k] != v]
    if not bad:
      return True
    print(f"!!! 토크 {'켬' if on else '끔'} 확인 실패: 관절 {[self.joint_names[k] for k in bad]} "
          f"(ID {[self.ids[k] for k in bad]}) !!!", file=sys.stderr, flush=True)
    return False

  def torque_on_at(self, q: np.ndarray, p: int, tol_ticks: int = 2) -> bool:
    """시작·SAFE 해제 때 토크 켜기: 워치독 오류 해제 -> P -> Goal = q (서보 위치 한계로 자름) -> Goal 다시 읽어 확인
    -> 토크 켬 -> Torque Enable 확인. 워치독 오류(-1) 동안 Goal 쓰기는 거부되므로 해제가 먼저다
    (예전: Goal을 먼저 쓰고 토크 켤 때 해제 -> 쓰기가 버려져 무너지기 전 자세(묵은 Goal)로 토크가 켜졌다)."""
    if not self.reset_watchdog():
      return False
    if not self.set_p_gain(int(p)):
      return False
    want = np.clip(self.rad_to_ticks(q), self.tick_lo, self.tick_hi)
    if not self.write_goal(q):
      return False
    got = self.read_goal_ticks()
    if got is None or np.any(np.abs(got - want) > tol_ticks):
      bad = "읽기 실패" if got is None else {self.joint_names[k]: (int(got[k]), int(want[k]))
                                          for k in np.nonzero(np.abs(got - want) > tol_ticks)[0]}
      print(f"Goal Position 확인 실패 (읽은 값, 쓴 값): {bad} -> 토크 켜지 않음", file=sys.stderr, flush=True)
      return False
    return self.set_torque(True)

  def set_p_gain(self, p: int) -> bool:
    return self._sync_write_all("position_p_gain", [p] * len(self.ids))

  def reset_watchdog(self) -> bool:
    """토크 켜기 전: Bus Watchdog 오류(-1) 해제 = 0 쓰기 -> 설정값 쓰기 -> 다시 읽어 설정값인지 확인 (Sync, 수 ms)."""
    val = self.cfg["registers"].get("bus_watchdog")
    if val is None:
      return True
    ok = self._sync_write_all("bus_watchdog", [0] * len(self.ids))
    ok = self._sync_write_all("bus_watchdog", [int(val)] * len(self.ids)) and ok
    r = self.read_group("watchdog")
    good = ok and r is not None and bool(np.all(r["watchdog"] == int(val)))
    if not good:
      print(f"Bus Watchdog 재설정 확인 실패: {None if r is None else r['watchdog'].tolist()}", file=sys.stderr, flush=True)
    return good

  def reboot(self, dxl_id: int) -> None:
    """Hardware Error 해제는 Reboot instruction으로만 된다."""
    self._free_port()
    self.packet.reboot(self.port, dxl_id)

  def close(self) -> None:
    if self._dxl is not None:
      try:
        self.set_torque(False)
      finally:
        self.port.closePort()


##
# myAHRS+ IMU
##


def nmea_xor(text: str) -> int:
  """myAHRS+ ASCII 체크섬: '*' 앞 모든 글자(맨 앞 '$'·'@' 포함)의 XOR (withrobot/myAHRS_plus myahrs_plus.hpp
  parse_message·send_command, '*%02X')."""
  c = 0
  for ch in text.encode("ascii", errors="replace"):
    c ^= ch
  return c


class MyAhrsImu:
  """myAHRS+ (Withrobot) 시리얼 ASCII 출력을 별도 스레드에서 읽어 최신 값만 보관 (Open Duck raw_imu 방식).

  출력 줄: '$QUATIMU,seq,qx,qy,qz,qw,ax,ay,az,gx,gy,gz,mx,my,mz,temp*CS' (myAHRS+ SDK: 쿼터니언은 x,y,z,w 순서,
  IMU 10개는 ax..temp 순서). 체크섬(imu.checksum: xor)이 틀린 줄은 버린다 (깨진 줄이 틀린 쿼터니언이 되지 않게).
  명령도 SDK처럼 '*XX' 체크섬을 붙여 보낸다. 단위(g, deg/s)·포트·월드 '아래'·장착 회전은 config/runtime.yaml imu 칸
  (TODO: 실기 장치로 확인, hw_check.py imu --tilt 통과 후 imu.verified: true).
  장착 회전 R_bi (IMU 좌표 -> base_link): v_b = R_bi v_i,  g_b = R_bi R_wiᵀ ĝ_world (SPEC 9.1).
  """

  def __init__(self, cfg: dict):
    self.cfg = cfg
    self.r_bi = rpy_matrix(cfg.get("mount_rpy_deg", [0, 0, 0]))
    self.down_world = np.asarray(cfg.get("down_world", [0, 0, -1]), dtype=np.float64)
    self.fields = list(cfg["fields"])
    self.gyro_scale = math.radians(1.0) if cfg.get("gyro_unit", "deg/s") == "deg/s" else 1.0
    self.accel_scale = 9.81 if cfg.get("accel_unit", "g") == "g" else 1.0
    self.checksum = str(cfg.get("checksum", "xor"))
    self._lock = threading.Lock()
    self._latest = None
    self._stop = threading.Event()
    self.n_bad = 0               # 해석 실패 줄
    self.n_crc = 0               # 그중 체크섬 틀림

  @staticmethod
  def with_checksum(cmd: str) -> str:
    return f"{cmd}*{nmea_xor(cmd):02X}\r\n"

  def open(self) -> None:
    import serial   # pip install pyserial
    c = self.cfg
    self.ser = serial.Serial(c["port"], int(c["baudrate"]), timeout=0.1)
    for cmd in (c.get("init_commands") or "").split(";"):
      if cmd.strip():
        self.ser.write(self.with_checksum(cmd.strip()).encode())
        time.sleep(0.05)
    self.ser.reset_input_buffer()
    self._thread = threading.Thread(target=self._run, daemon=True)
    self._thread.start()

  def parse(self, line: str):
    """한 줄 -> (q_wxyz, gyro_i, accel_i) 또는 None (머리·체크섬·칸 수·숫자 오류)."""
    if not line.startswith(self.cfg["line_prefix"]):
      return None
    body, star, cs = line.partition("*")
    if self.checksum == "xor":
      try:
        if not star or int(cs.strip()[:2], 16) != nmea_xor(body):
          self.n_crc += 1
          return None
      except ValueError:
        self.n_crc += 1
        return None
    parts = body.split(",")[1:]
    if len(parts) < len(self.fields):
      return None
    try:
      v = {name: float(x) for name, x in zip(self.fields, parts)}
    except ValueError:
      return None
    q = np.array([v["qw"], v["qx"], v["qy"], v["qz"]])
    if not (np.all(np.isfinite(q)) and 0.9 < float(np.linalg.norm(q)) < 1.1):
      return None
    gyro = np.array([v["gx"], v["gy"], v["gz"]]) * self.gyro_scale
    acc = np.array([v.get("ax", 0.0), v.get("ay", 0.0), v.get("az", 0.0)]) * self.accel_scale
    return q, gyro, acc

  def _run(self) -> None:
    while not self._stop.is_set():
      raw = self.ser.readline()
      if not raw:
        continue
      r = self.parse(raw.decode(errors="ignore").strip())
      if r is None:
        self.n_bad += 1
        continue
      with self._lock:
        self._latest = (time.monotonic(), *r)

  def latest(self):
    """(나이 [s], g_b, gyro_b, accel_b, q_wxyz(IMU)) 또는 아직 값이 없으면 None."""
    with self._lock:
      s = self._latest
    if s is None:
      return None
    t, q, gyro, acc = s
    g_b = self.r_bi @ (quat_to_rotmat(q).T @ self.down_world)
    return time.monotonic() - t, g_b / np.linalg.norm(g_b), self.r_bi @ gyro, self.r_bi @ acc, q

  def close(self) -> None:
    self._stop.set()
    if hasattr(self, "ser"):
      self.ser.close()


class HardwareBackend(RobotBackend):
  """루프 한 번: read() = 빠른 Sync Read 바로 뒤 IMU 최신 값 (같은 시점), 정책, write_goal(),
  그다음 housekeeping() = 느린 레지스터 한 묶음 (쓰기 뒤 남는 시간, 결과는 다음 read()의 SensorState에 붙는다).
  빠른 읽기가 실패한 루프는 housekeeping을 건너뛴다 (시간 초과가 겹치지 않게)."""

  realtime = True

  def __init__(self, servo_cfg: dict, imu_cfg: dict, joint_names: list[str], joint_limits: dict | None = None):
    cfg = dict(servo_cfg)
    cfg["joint_limits"] = joint_limits        # URDF 한계 (기록용). 서보 위치 한계는 servo.yaml position_limits_rad
    self.bus = DynamixelBus(cfg, joint_names)
    self.imu = MyAhrsImu(imu_cfg)
    self.imu_verified = bool(imu_cfg.get("verified", False))
    self.t0 = time.monotonic()
    self._last = None
    self._last_t = None
    self._fast_ok = False
    self._pending: dict = {}
    wd = (servo_cfg.get("registers") or {}).get("bus_watchdog")
    self.watchdog_expected = None if wd is None else int(wd)
    self._slow_t: dict[str, float] = {}

  def open(self) -> None:
    self.imu.open()
    self.bus.open()
    t_end = time.monotonic() + 2.0
    while self.imu.latest() is None:          # IMU 첫 값 대기
      if time.monotonic() > t_end:
        raise IOError(f"IMU 값이 2 s 동안 들어오지 않음 (해석 실패 {self.imu.n_bad}, 체크섬 틀림 {self.imu.n_crc})")
      time.sleep(0.01)
    now = time.monotonic() - self.t0
    self._slow_t = {g: now for g in self.bus.SLOW_GROUPS}   # 느린 묶음 나이는 열린 뒤부터 센다

  def read(self) -> SensorState:
    fast = self.bus.read_fast()
    imu = self.imu.latest()                    # 관절 표본 바로 뒤 (느린 읽기는 housekeeping으로 옮김)
    t = time.monotonic() - self.t0
    age, g_b, gyro, acc, q_imu = imu
    self._fast_ok = fast is not None
    dq_fd = None
    if fast is None:                            # 통신 실패: 직전 값으로 넘기고 안전 감시가 횟수를 센다
      if self._last is None:
        raise IOError("첫 Sync Read 실패")
      q, dq, cur, pwm = self._last
    else:
      q, dq, cur, pwm = fast
      if self._last is not None and self._last_t is not None and t > self._last_t:
        dq_fd = (q - self._last[0]) / (t - self._last_t)
      self._last, self._last_t = fast, t
    s = SensorState(t=t, joint_pos=q, joint_vel=dq, gravity_b=g_b, gyro_b=gyro, accel_b=acc,
                    quat_wxyz=q_imu, current=cur, pwm=pwm, comm_ok=fast is not None, imu_age=age, joint_vel_fd=dq_fd,
                    watchdog_expected=self.watchdog_expected,
                    slow_age={g: t - t1 for g, t1 in self._slow_t.items()} if self._slow_t else None)
    for k, v in self._pending.items():
      setattr(s, k, v)
    self._pending = {}
    return s

  def housekeeping(self) -> None:
    if not self._fast_ok:
      return
    r = self.bus.read_slow()
    if r is not None:
      name, data = r
      if data is not None:
        self._pending.update(data)
        self._slow_t[name] = time.monotonic() - self.t0

  def write_goal(self, q: np.ndarray) -> bool:
    return self.bus.write_goal(q)

  def set_p_gain(self, p: int) -> bool:
    return self.bus.set_p_gain(p)

  def set_torque(self, on: bool) -> bool:
    if on and not self.bus.reset_watchdog():      # 워치독 오류가 남아 있으면 Goal이 거부된다 -> 켜지 않음
      return False
    return self.bus.set_torque(on)

  def torque_on(self, q: np.ndarray, p: int) -> bool:
    return self.bus.torque_on_at(q, p)

  def close(self) -> None:
    try:
      self.bus.close()
    finally:
      self.imu.close()


##
# 안전 감시 (SPEC 10.4)
##


class SafetyMonitor:
  """매 루프 센서·목표를 보고 경고/고장을 낸다. 고장이면 loop가 SAFE(토크 끔)로 보낸다.

  넘어짐(정책별 학습 종료 조건)은 transitions.ModeMachine이 따로 본다."""

  def __init__(self, cfg: dict, step_dt: float = 0.02):
    self.c = cfg
    self.dt = step_dt
    self.over_count = 0
    self.over_count_fd = 0
    self.comm_fail = 0
    self.load = ServoLoadMonitor(cfg.get("load"), dt=step_dt)   # PWM 기반 상 전류·토크·발열 (servo_load.py)
    self.temperature: np.ndarray | None = None      # 마지막으로 읽은 온도 (느린 읽기)
    self.voltage: np.ndarray | None = None
    self.voltage_min_seen: np.ndarray | None = None  # 관절별 최저 입력 전압 (배선 전압 강하 크기 확인용)
    self._v_bad_since: float | None = None
    self.peak_vel = 0.0                              # 토크 켠 동안 최고 |Present Velocity| [rad/s]
    self.peak_vel_fd = 0.0                           #                최고 |위치 차분 속도| [rad/s]
    self.imu_age_max = 0.0
    self.imu_age_over = 0                            # imu_warn_age_s 넘은 스텝 수
    self.imu_age_n = 0
    self._imu_old = 0
    self.fault: str | None = None
    self.warnings: list[tuple[float, str]] = []     # (시각, 내용), loop가 pop_warnings()로 가져가 기록
    self._warn_last: dict[str, float] = {}
    self._t = 0.0
    self.estop = False
    self.write_fail = 0
    self.imu_bad_s = 0.0          # IMU 중력과 가속도계 방향이 어긋난 채 조용한 시간 누적
    self.imu_angle_deg = float("nan")
    self._gw: list = []           # (t, g_b, gyro_b) 최근 창 (자이로 운동학 검사)
    self.imu_gyro_bad = 0
    self.imu_gyro_err_deg = float("nan")

  def trigger_estop(self, why: str = "e-stop") -> None:
    self.estop = True
    self.fault = self.fault or why

  def _warn(self, key: str, msg: str, every_s: float = 2.0) -> None:
    """같은 종류 경고는 every_s마다 한 번만."""
    if self._t - self._warn_last.get(key, -1e9) >= every_s:
      self._warn_last[key] = self._t
      self.warnings.append((self._t, msg))

  def pop_warnings(self) -> list[tuple[float, str]]:
    out, self.warnings = self.warnings, []
    return out

  def _fault(self, msg: str) -> None:
    if self.fault is None:
      self.fault = msg

  def check_sensors(self, s: SensorState, torque_on: bool) -> str | None:
    c = self.c
    self._t = s.t
    if self.estop:
      self._fault("e-stop")
    self.comm_fail = 0 if s.comm_ok else self.comm_fail + 1
    if self.comm_fail >= c["comm_fail_max"]:
      self._fault(f"Sync Read {self.comm_fail}회 연속 실패")
    # IMU 나이: 학습 중력 지연은 0~1 정책 스텝(0~20 ms). imu_warn_age_s(25 ms)를 imu_warn_steps 연속 넘으면 경고,
    # imu_max_age_s(100 ms) 넘으면 고장. 나이는 매 스텝 기록(loop 로그 imu_age)하고 분포를 루프 통계에 낸다.
    age = float(s.imu_age)
    warn_age = float(c.get("imu_warn_age_s", 0.025))
    self.imu_age_n += 1
    self.imu_age_max = max(self.imu_age_max, age)
    self.imu_age_over += int(age > warn_age)
    self._imu_old = self._imu_old + 1 if age > warn_age else 0
    if age > c["imu_max_age_s"]:
      self._fault(f"IMU 값이 {age * 1e3:.0f} ms 동안 갱신 안 됨")
    elif self._imu_old >= int(c.get("imu_warn_steps", 5)):
      self._warn("imu_age", f"IMU 나이 {age * 1e3:.0f} ms > {warn_age * 1e3:.0f} ms가 {self._imu_old} 스텝 연속 "
                            f"(학습 중력 지연 0~20 ms 밖: 출력률·시리얼 확인)")
    if not (np.all(np.isfinite(s.joint_pos)) and np.all(np.isfinite(s.gravity_b))):
      self._fault("센서 값 NaN")
    if torque_on:
      v = float(np.abs(s.joint_vel).max())
      self.peak_vel = max(self.peak_vel, v)
      self.over_count = self.over_count + 1 if v > c["max_joint_vel"] else 0
      if v > c["hard_joint_vel"]:
        self._fault(f"관절 속도 {v:.1f} rad/s > {c['hard_joint_vel']}")
      elif self.over_count >= c["overspeed_steps"]:
        self._fault(f"관절 속도 > {c['max_joint_vel']} rad/s {self.over_count} 스텝 연속")
      # 위치 차분 속도: Present Velocity는 펌웨어 필터로 약 30 ms 늦고 짧은 튐이 깎인다 (BAM). 같은 '3 스텝 연속' 규칙으로
      # 고장, 한 번 12 rad/s 넘는 것은 경고만 (위치 값 한 번 튐은 +/- 두 스텝 큰 값을 만들지만 3 스텝 연속은 아님)
      if c.get("fd_check", True) and s.joint_vel_fd is not None and np.all(np.isfinite(s.joint_vel_fd)):
        vf = float(np.abs(s.joint_vel_fd).max())
        self.peak_vel_fd = max(self.peak_vel_fd, vf)
        self.over_count_fd = self.over_count_fd + 1 if vf > c["max_joint_vel"] else 0
        if self.over_count_fd >= c["overspeed_steps"]:
          self._fault(f"관절 위치 차분 속도 > {c['max_joint_vel']} rad/s {self.over_count_fd} 스텝 연속")
        elif vf > c["hard_joint_vel"]:
          self._warn("vel_fd", f"관절 위치 차분 속도 {vf:.1f} rad/s > {c['hard_joint_vel']} (1 스텝)")
    else:
      self.over_count_fd = 0
    # 느린 읽기 나이: 온도·전압·오류·워치독 묶음이 계속 실패하면 그 고장 판정이 조용히 멈춘다 -> 토크 켠 동안 고장
    if torque_on and s.slow_age:
      g, a = max(s.slow_age.items(), key=lambda kv: kv[1])
      if a > float(c.get("slow_max_age_s", 1.0)):
        self._fault(f"느린 레지스터 묶음 '{g}' {a:.1f} s 동안 읽기 실패 (온도·전압·오류 감시 불가)")
    # 부하·발열: Present PWM -> 상 전류·토크 추정 (Present Current는 입력 쪽 전류라 기록만, 판정에 안 씀)
    if s.voltage is not None:
      self.voltage = np.asarray(s.voltage, dtype=np.float64)
      self.load.note_voltage(self.voltage)
    if torque_on and s.pwm is not None and s.comm_ok:
      for key, msg, level in self.load.update(s.t, s.pwm, s.joint_pos, s.joint_vel):
        if level == "fault":
          self._fault(msg)
        else:
          self._warn(key, msg, every_s=float((c.get("load") or {}).get("warn_every_s", 2.0)))
    elif not torque_on:
      self.load.update_idle(s.t)
    if s.temperature is not None:
      self.temperature = np.asarray(s.temperature, dtype=np.float64)
      tmax = float(np.max(s.temperature))
      if tmax >= c["temp_fault"]:
        self._fault(f"서보 온도 {tmax:.0f} °C")
      elif tmax >= c["temp_warn"]:
        self._warn("temp", f"서보 온도 {tmax:.0f} °C")
    if s.voltage is not None:
      self._check_voltage(np.asarray(s.voltage, dtype=np.float64), s.t)
    if s.hw_error is not None and np.any(s.hw_error != 0):
      bad = {int(k): int(e) for k, e in enumerate(s.hw_error) if e}
      self._fault(f"서보 Hardware Error (관절: 값) {bad}")
    if s.watchdog is not None:
      if np.any(s.watchdog < 0):
        self._fault(f"서보 Bus Watchdog 오류 (Goal 거부됨): 관절 {np.nonzero(s.watchdog < 0)[0].tolist()}")
      elif torque_on and s.watchdog_expected is not None and np.any(s.watchdog != s.watchdog_expected):
        bad = np.nonzero(s.watchdog != s.watchdog_expected)[0].tolist()
        self._fault(f"서보 Bus Watchdog 값 {s.watchdog[bad].tolist()} != 설정 {s.watchdog_expected}: 관절 {bad} "
                    "(서보 리셋: 전원 순간 끊김? RAM이 초기값으로 돌아감 - 토크 꺼짐·P 400)")
    if torque_on and s.torque_enable is not None and np.any(s.torque_enable == 0):
      bad = np.nonzero(s.torque_enable == 0)[0].tolist()
      self._fault(f"토크가 꺼진 서보: 관절 {bad} (서보 리셋·전원 순간 끊김·펌웨어 보호 차단?)")
    self._check_imu_accel(s)
    self._check_imu_gyro(s)
    return self.fault

  def _check_voltage(self, v: np.ndarray, t: float) -> None:
    """서보 입력 전압 (느린 읽기, 0.1 V 분해능, 약 0.2 s마다). 학습 전원 DR 4.6~5.1 V (5 V x 0.92~1.02).
    voltage_min~voltage_max 밖: 경고, voltage_fault_s(1 s) 넘게 이어지면 고장. voltage_fault_min/max 밖: 바로 고장
    (서기·2족 중 짧은 전압 강하 한 번으로 토크를 끄면 0.21 m에서 떨어진다). 관절별 최저 전압을 기록한다."""
    c = self.c
    fin = np.isfinite(v)
    if not fin.any():
      return
    self.voltage_min_seen = v.copy() if self.voltage_min_seen is None else np.fmin(self.voltage_min_seen, v)
    vmin, vmax = float(np.min(v[fin])), float(np.max(v[fin]))
    lo, hi = float(c["voltage_min"]), float(c["voltage_max"])
    hard_lo, hard_hi = float(c.get("voltage_fault_min", lo)), float(c.get("voltage_fault_max", hi))
    if vmin < hard_lo or vmax > hard_hi:
      self._fault(f"서보 전압 {vmin:.2f}~{vmax:.2f} V (즉시 고장 {hard_lo}~{hard_hi} V 밖)")
      return
    if vmin < lo or vmax > hi:
      self._v_bad_since = t if self._v_bad_since is None else self._v_bad_since
      dur = t - self._v_bad_since
      if dur >= float(c.get("voltage_fault_s", 0.0)):
        self._fault(f"서보 전압 {vmin:.2f}~{vmax:.2f} V가 {lo}~{hi} V 밖으로 {dur:.1f} s 이어짐")
      else:
        k = int(np.argmin(np.where(fin, v, np.inf))) if vmin < lo else int(np.argmax(np.where(fin, v, -np.inf)))
        self._warn("voltage", f"서보 전압 {vmin:.2f}~{vmax:.2f} V (관절 {k}), 학습 전원 범위 {lo}~{hi} V 밖")
    else:
      self._v_bad_since = None

  def summary(self) -> dict:
    """실행 정리 (루프 끝에 출력·로그): 최고 속도 (Present Velocity / 위치 차분), IMU 나이, 관절별 최저 전압, 부하."""
    return {"peak_vel": self.peak_vel, "peak_vel_fd": self.peak_vel_fd, "imu_age_max_ms": self.imu_age_max * 1e3,
            "imu_age_over_frac": self.imu_age_over / max(self.imu_age_n, 1),
            "voltage_min_seen": None if self.voltage_min_seen is None else self.voltage_min_seen.tolist(),
            "load": self.load.summary()}

  @staticmethod
  def _angle(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    return math.degrees(math.acos(float(np.clip(np.dot(a, b) / max(na * nb, 1e-12), -1.0, 1.0))))

  def _check_imu_gyro(self, s: SensorState) -> None:
    """움직이는 동안의 쿼터니언 규약 감시: 몸통 중력은 ġ_b = -ω_b × g_b 로만 돈다 (g_w 고정).
    창(imu_gyro_window 스텝) 처음의 g_b를 자이로로 적분해 예측한 방향과 지금 g_b의 각 차가 imu_gyro_err_deg와
    (그 창의 회전량 x 0.5)보다 크면 나쁜 창. 회전량이 imu_gyro_min_rot_deg 이상인 창만 본다 (작은 회전은 잡음).
    나쁜 창이 imu_gyro_bad_steps번 연속이면 고장. 켤레 쿼터니언·값 순서 오류는 몸을 기울이며 움직이면 바로 드러난다
    (가속도계 검사는 조용할 때만 되므로 일어서기 중 몸부림에서는 못 잡는다). 장착 회전 오차·down_world 부호는
    이 검사로 안 보인다 (가속도계 검사·hw_check imu --tilt)."""
    c = self.c
    if not c.get("imu_gyro_check", True):
      return
    win = int(c.get("imu_gyro_window", 10))
    if self._gw and not (0.0 < s.t - self._gw[-1][0] < 0.1):
      self._gw = []                                  # 시간이 끊김 (재시작 등)
    self._gw.append((float(s.t), np.asarray(s.gravity_b, dtype=np.float64).copy(),
                     np.asarray(s.gyro_b, dtype=np.float64).copy()))
    if len(self._gw) > win + 1:
      self._gw.pop(0)
    if len(self._gw) < win + 1:
      return
    g = self._gw[0][1] / max(float(np.linalg.norm(self._gw[0][1])), 1e-12)
    for (t0, _, w0), (t1, _, w1) in zip(self._gw[:-1], self._gw[1:]):
      v = -0.5 * (w0 + w1) * (t1 - t0)                # 회전 벡터 (g를 -ω dt만큼 돌림)
      th = float(np.linalg.norm(v))
      if th > 1e-12:
        k = v / th
        g = g * math.cos(th) + np.cross(k, g) * math.sin(th) + k * float(np.dot(k, g)) * (1 - math.cos(th))
    g_now = self._gw[-1][1]
    rot = max(self._angle(self._gw[0][1], g_now), self._angle(self._gw[0][1], g))
    if rot < c.get("imu_gyro_min_rot_deg", 20.0):
      return
    err = self._angle(g, g_now)
    self.imu_gyro_err_deg = err
    bad = err > max(c.get("imu_gyro_err_deg", 15.0), 0.5 * rot)
    self.imu_gyro_bad = self.imu_gyro_bad + 1 if bad else 0
    if self.imu_gyro_bad >= c.get("imu_gyro_bad_steps", 5):
      self._fault(f"IMU 중력 변화가 자이로와 안 맞음 (창 {win} 스텝, 각 차 {err:.0f}° / 회전 {rot:.0f}°, "
                  f"{self.imu_gyro_bad}회 연속: 쿼터니언 규약·값 순서 확인)")

  def _check_imu_accel(self, s: SensorState) -> None:
    """쿼터니언 규약·장착 회전 오류 감시 (수평일 때는 켤레 쿼터니언도 g_b = (0,0,-1)이라 안 보인다).
    조용할 때(||a| - g| < imu_accel_tol, |자이로| < imu_still_gyro) g_b와 -a/|a| 사이 각이 imu_accel_angle_deg를
    넘은 시간이 imu_accel_fault_s를 넘으면 고장. 조용하고 맞으면 누적을 0으로, 조용하지 않으면 그대로 둔다."""
    c = self.c
    if s.accel_b is None or not c.get("imu_accel_check", True):
      return
    a = np.asarray(s.accel_b, dtype=np.float64)
    na = float(np.linalg.norm(a))
    quiet = abs(na - 9.81) < c.get("imu_accel_tol", 0.5) and float(np.linalg.norm(s.gyro_b)) < c.get("imu_still_gyro", 0.3)
    if not quiet or na < 1e-6:
      return
    cosang = float(np.clip(np.dot(s.gravity_b, -a / na) / max(float(np.linalg.norm(s.gravity_b)), 1e-9), -1.0, 1.0))
    self.imu_angle_deg = math.degrees(math.acos(cosang))
    if self.imu_angle_deg > c.get("imu_accel_angle_deg", 10.0):
      self.imu_bad_s += self.dt
      if self.imu_bad_s > c.get("imu_accel_fault_s", 0.2):
        self._fault(f"IMU 중력 g_b와 가속도계 -a/|a| 방향 차 {self.imu_angle_deg:.0f}° {self.imu_bad_s:.2f} s "
                    f"(쿼터니언 규약·down_world·mount_rpy_deg 확인)")
    else:
      self.imu_bad_s = 0.0

  def note_write(self, ok: bool) -> str | None:
    """서보 쓰기(Sync Write) 결과. comm_fail_max번 연속 실패면 고장."""
    self.write_fail = 0 if ok else self.write_fail + 1
    if self.write_fail >= self.c["comm_fail_max"]:
      self._fault(f"서보 쓰기 {self.write_fail}회 연속 실패")
    return self.fault

  def check_command(self, action: np.ndarray | None, goal: np.ndarray | None) -> str | None:
    for name, x in (("행동", action), ("관절 목표", goal)):
      if x is not None and not np.all(np.isfinite(x)):
        self._fault(f"{name} NaN/Inf")
    return self.fault

  def check_period(self, period_s: float) -> str | None:
    ms = period_s * 1e3
    if ms > self.c["loop_fault_ms"]:
      self._fault(f"루프 주기 {ms:.1f} ms")
    elif ms > self.c["loop_warn_ms"]:
      self._warn("period", f"루프 주기 {ms:.1f} ms")
    return self.fault

  def clear(self) -> None:
    """조종기 reset: e-stop·고장 해제 (원인은 사람이 확인)."""
    self.fault = None
    self.estop = False
    self.over_count = 0
    self.over_count_fd = 0
    self.comm_fail = 0
    self.write_fail = 0
    self.imu_bad_s = 0.0
    self._gw = []
    self.imu_gyro_bad = 0
    self._imu_old = 0
    self._v_bad_since = None
    self.load.high_s[:] = 0.0          # 발열 상태(RMS 창·열 모델)는 물리량이라 그대로 둔다
    self.load.stall_s[:] = 0.0
