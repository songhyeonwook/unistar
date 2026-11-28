"""시험용 가짜 dynamixel_sdk·pyserial (하드웨어 없이 deploy/unistar_runtime/hardware.py를 돌린다).

dynamixel_sdk 4.1.0(protocol2_packet_handler.py, group_sync_read.py, port_handler.py)의 동작 중 런타임에 중요한 것만
같은 규칙으로 흉내 낸다 (코드 사본이 아니라 규칙만):
  - port.is_using: txPacket에서 이미 True면 COMM_PORT_BUSY (아무것도 보내지 않음), 아니면 True로.
    브로드캐스트(Sync Write)는 보내고 바로 False. 읽기는 상태 패킷 하나를 받는(또는 시간 초과) rxPacket 끝에서 False.
  - Sync Read txPacket: setPacketTimeout((11 + 길이) x n) = 바이트 x 0.01 ms + 2 x LATENCY_TIMER(16) + 2 ms.
  - GroupSyncRead.rxPacket: ID 순서대로 하나씩 받고, 첫 실패에서 그 결과를 돌려준다.
  - GroupSyncRead.fastSyncReadTxPacket / fastSyncReadRxPacket (Fast Sync Read 0x8A): 상태 패킷 하나에 모든 서보
    (8 + n x (길이 + 4) byte). 펌웨어 < v46 서보가 있거나 한 서보라도 빠지면 패킷 전체가 시간 초과 / 깨짐.
  - 상태 패킷 전송 시간: 바이트 x 10 bit / baud + 서보 Return Delay Time(9, 2 µs 단위, 공장값 250 = 500 µs) 만큼 실제로
    기다린다. 그 시간이 패킷 시간 초과 안에 끝나지 않으면 시간 초과 (Fast Sync Read는 서보마다 RDT를 더한다고 본다: 문서에 없음).
가짜 서보 (XL330-M288-T 제어표를 바이트 단위로, 기본값은 e-manual 초기값): Model Number 1200, Firmware Version,
  Torque Enable, Goal/Present Position·Velocity·Current·PWM, 전압·온도·Hardware Error, P gain(초기 400), Bus Watchdog
  (토크 켬 + 마지막 통신 뒤 값 x 20 ms 지나면 -1, 그동안 Goal 쓰기 무시, 0을 써야 풀림).
  - EEPROM(주소 < 64)은 토크 켠 동안 쓰기 거부 (Access Error 7). Goal Position이 Min/Max Position Limit 밖이면 거부
    (Data Limit Error 6, e-manual 범위 = Min~Max Position Limit). Sync Write는 상태 패킷이 없어 조용히 버려진다.
  - 위치는 토크 켬이면 목표로 1차 지연(시정수 tau) 추종, World.sag[id] tick만큼 처진 곳에서 멈춤 (정적 부하 흉내).
  - Present PWM = clip(P/256 x (목표 - 위치) [tick], ±PWM Limit) (BAM 실측 나눗셈 256, 학습 모델과 같음).
  - 온도: 1차 열 모델 (구리 손실 x World.r_th, 시정수 World.tau_th, World.heat_speed배 빠르게).
고장 주입: World.drop[id] = n (그 ID의 다음 n번 상태 패킷 없음, drop_fast는 빠른 읽기(124~)만), World.ignore_torque_off[id] = n (토크 끔 n번 무시),
  World.power_glitch(ids) (전원 순간 끊김: 서보 리셋 -> RAM 초기값, 토크 끔·워치독 0·P 400), World.factory_reset(ids) (EEPROM도 공장값).
"""
from __future__ import annotations

import math
import threading
import time
import types

COMM_SUCCESS = 0
COMM_PORT_BUSY = -1000
COMM_TX_FAIL = -1001
COMM_RX_FAIL = -1002
COMM_TX_ERROR = -2000
COMM_RX_WAITING = -3000
COMM_RX_TIMEOUT = -3001
COMM_RX_CORRUPT = -3002
COMM_NOT_AVAILABLE = -9000
BROADCAST_ID = 0xFE
LATENCY_TIMER = 16
ERR_DATA_LIMIT = 6
ERR_ACCESS = 7

TICK_PER_RAD = 4096 / (2 * math.pi)
VEL_UNIT = 0.229 * 2 * math.pi / 60

# XL330 제어표 주소 -> 크기 (byte). 기본값 (e-manual 초기값, 보레이트는 시험 버스에 맞춰 3 = 1 Mbps)
SIZES = {0: 2, 6: 1, 7: 1, 8: 1, 9: 1, 10: 1, 11: 1, 20: 4, 31: 1, 32: 2, 34: 2, 36: 2, 38: 2, 44: 4, 48: 4, 52: 4,
         60: 1, 62: 1, 63: 1, 64: 1, 65: 1, 68: 1, 70: 1, 80: 2, 82: 2, 84: 2, 88: 2, 90: 2, 98: 1, 100: 2, 108: 4, 112: 4,
         116: 4, 124: 2, 126: 2, 128: 4, 132: 4, 144: 2, 146: 1}
DEFAULTS = {0: 1200, 8: 3, 9: 250, 10: 0, 11: 3, 20: 0, 31: 70, 32: 70, 34: 35, 36: 885, 38: 1750, 44: 445, 48: 4095,
            52: 0, 60: 0, 62: 140, 63: 53, 68: 2, 84: 400, 100: 885, 144: 50, 146: 35}
RAM_DEFAULTS = {64: 0, 65: 0, 70: 0, 80: 0, 82: 0, 84: 400, 88: 0, 90: 0, 98: 0, 100: 885, 108: 0, 112: 0}


class RegView:
  """서보 메모리를 '주소 -> 정수' dict처럼 (크기는 SIZES)."""

  def __init__(self, mem: bytearray):
    self.mem = mem

  def __getitem__(self, a: int) -> int:
    n = SIZES.get(a, 1)
    v = int.from_bytes(self.mem[a:a + n], "little")
    return v - (1 << (8 * n)) if (a in (124, 126, 128, 132, 20) and v >= 1 << (8 * n - 1)) else v

  def __setitem__(self, a: int, v: int) -> None:
    n = SIZES.get(a, 1)
    self.mem[a:a + n] = (int(v) & ((1 << (8 * n)) - 1)).to_bytes(n, "little")

  def get(self, a: int, d=0) -> int:
    return self[a] if a in SIZES else d


class Servo:
  def __init__(self, dxl_id: int, pos_tick: float, firmware: int = 46):
    self.id = dxl_id
    self.mem = bytearray(160)
    self.reg = RegView(self.mem)
    for a, v in DEFAULTS.items():
      self.reg[a] = v
    self.reg[6] = firmware
    self.reg[7] = dxl_id
    self.reg[116] = int(pos_tick)
    self.pos = float(pos_tick)
    self.vel = 0.0
    self.temp = 35.0
    self.t_last = time.monotonic()
    self.t_comm = time.monotonic()
    self.wd_error = False
    self.sag = 0.0                               # 정적 부하로 처지는 양 [tick] (목표 - 멈춘 위치)
    self.rejected = 0                            # 거부된 쓰기 수 (EEPROM·범위)

  @property
  def firmware(self) -> int:
    return self.reg[6]

  @property
  def rdt_s(self) -> float:
    return self.reg[9] * 2e-6

  def ram_reset(self) -> None:
    """전원 순간 끊김 -> 서보 재시작: RAM 초기값 (토크 끔, 워치독 0, P 400, Goal = 지금 위치)."""
    for a, v in RAM_DEFAULTS.items():
      self.reg[a] = v
    self.reg[116] = int(round(self.to_view(self.pos)))
    self.wd_error = False

  def pwm(self) -> int:
    if not self.reg[64] or self.wd_error:
      return 0
    err = self.from_view(self.reg[116]) - self.pos
    lim = min(self.reg[36], abs(self.reg[100]))        # 위치 모드 PWM 출력 = Goal PWM으로 자름
    return int(max(-lim, min(lim, round(self.reg[84] / 256.0 * err))))

  def phase_current(self) -> float:
    v = self.pwm() / 885.0 * self.reg[144] * 0.1
    return (v - 0.3706 * self.vel / TICK_PER_RAD) / 3.452

  def step(self, now: float, tau: float, world=None) -> None:
    dt = max(now - self.t_last, 0.0)
    self.t_last = now
    if self.reg[64] and not self.wd_error:
      wd = self.reg[98]
      if wd > 0 and now - self.t_comm > wd * 0.020:
        self.wd_error = True                     # Bus Watchdog 오류: 멈춤, 98 = -1
        self.reg[116] = int(round(self.to_view(self.pos)))
      a = 1.0 - math.exp(-dt / tau)
      new = self.pos + a * (self.from_view(self.reg[116]) - self.sag - self.pos)
      self.vel = (new - self.pos) / dt if dt > 0 else 0.0
      self.pos = new
    else:
      self.vel = 0.0
    if world is not None and dt > 0:            # 1차 열 모델 (가속 가능)
      i = self.phase_current()
      k = 1.0 - math.exp(-dt * world.heat_speed / world.tau_th)
      self.temp += (world.t_amb + i * i * 3.452 * world.r_th - self.temp) * k

  @property
  def view_sign(self) -> int:
    return -1 if (self.reg[10] & 1) else 1          # Drive Mode bit0 역방향

  def to_view(self, raw: float) -> float:
    """실제 위치 -> 보고 위치 (Drive Mode bit0 역방향이면 부호 반대, Homing Offset을 더함; 가짜 모델)."""
    return self.view_sign * raw + self.reg[20]

  def from_view(self, v: float) -> float:
    return self.view_sign * (v - self.reg[20])

  def read(self, addr: int, n: int) -> list[int]:
    self.reg[124] = self.view_sign * self.pwm()
    self.reg[126] = int(round(self.view_sign * self.phase_current() * 1000.0))       # 전류 (mA, 대충: 상 전류 모델)
    self.reg[128] = int(round(self.view_sign * self.vel / TICK_PER_RAD / VEL_UNIT))
    self.reg[132] = int(round(self.to_view(self.pos)))
    self.reg[146] = int(round(self.temp))
    self.mem[98] = 0xFF if self.wd_error else self.mem[98]
    return list(self.mem[addr:addr + n])

  def write(self, addr: int, data: list[int]) -> int:
    """-> 오류 코드 (0 = 성공). EEPROM은 토크 켠 동안 거부, Goal은 위치 한계 밖이면 거부."""
    v = int.from_bytes(bytes(data), "little")
    if addr < 64 and self.reg[64]:
      self.rejected += 1
      return ERR_ACCESS
    if addr == 116:
      if self.wd_error:
        return 0                                 # 워치독 오류 중 Goal 거부 (e-manual: 오류 동안 Goal 무시)
      if not (self.reg[52] <= v <= self.reg[48]):
        self.rejected += 1
        return ERR_DATA_LIMIT
    if addr == 98 and v == 0:
      self.wd_error = False
    if addr == 98 and self.wd_error:
      return 0
    self.mem[addr:addr + len(data)] = bytes(data)
    return 0


class World:
  """가짜 버스 전체 (서보 + 고장 주입 + 거래 기록)."""

  def __init__(self, ids, init_ticks, baud: int = 1_000_000, tau: float = 0.03, firmware=46):
    fw = firmware if isinstance(firmware, dict) else {i: firmware for i in ids}
    self.servos = {i: Servo(i, t, fw.get(i, 46)) for i, t in zip(ids, init_ticks)}
    self.baud = baud
    self.tau = tau
    self.t_amb, self.r_th, self.tau_th, self.heat_speed = 35.0, 8.0, 120.0, 1.0
    self.drop: dict[int, int] = {}
    self.drop_fast: dict[int, int] = {}
    self.drop_addr: dict[int, int] = {}           # 시작 주소 -> 남은 횟수: 그 주소 Sync Read가 시간 초과 (느린 묶음 고장)
    self.ignore_torque_off: dict[int, int] = {}
    self.ignore_torque_on: dict[int, int] = {}    # ID -> 남은 횟수: 토크 켜기 무시 (Hardware Error 걸린 서보 흉내)
    self.log: list[tuple[float, str, int]] = []      # (시각, 종류, 주소)
    self.lock = threading.Lock()

  def touch(self, ids) -> None:
    now = time.monotonic()
    for i in ids:
      s = self.servos.get(i)
      if s is not None:
        s.step(now, self.tau, self)
        s.t_comm = now

  def byte_time(self, nbytes: int) -> float:
    return nbytes * 10.0 / self.baud

  def torque(self) -> dict[int, int]:
    return {i: s.reg[64] for i, s in self.servos.items()}

  def power_glitch(self, ids) -> None:
    for i in ids:
      self.servos[i].ram_reset()

  def factory_reset(self, ids) -> None:
    """공장 초기값 (EEPROM 포함, ID·펌웨어는 그대로): RDT 250, Drive Mode 0, Homing Offset 0, 위치 한계 0~4095 등."""
    for i in ids:
      s = self.servos[i]
      for a, v in DEFAULTS.items():
        s.reg[a] = v
      s.ram_reset()


WORLD: World | None = None


def _wait(sec: float) -> None:
  t_end = time.perf_counter() + sec
  while time.perf_counter() < t_end:
    pass


def _wait_within(port, sec: float) -> bool:
  """sec 동안 기다려 패킷 시간 초과 안에 끝나면 True (기다림), 아니면 False (기다리지 않음: 호출자가 시간 초과까지 기다림)."""
  left_ms = port.packet_timeout - (port.getCurrentTime() - port.packet_start_time)
  if sec * 1e3 > left_ms:
    return False
  _wait(sec)
  return True


class PortHandler:
  def __init__(self, port_name):
    self.port_name = port_name
    self.is_using = False
    self.is_open = False
    self.baudrate = 1_000_000
    self.packet_start_time = 0.0
    self.packet_timeout = 0.0
    self.tx_time_per_byte = 0.01

  def openPort(self):
    self.is_open = True
    return True

  def closePort(self):
    self.is_open = False

  def setBaudRate(self, b):
    self.baudrate = int(b)
    self.tx_time_per_byte = (1000.0 / self.baudrate) * 10.0
    return True

  def getCurrentTime(self):
    return time.perf_counter() * 1000.0

  def setPacketTimeout(self, packet_length):
    self.packet_start_time = self.getCurrentTime()
    self.packet_timeout = self.tx_time_per_byte * packet_length + LATENCY_TIMER * 2.0 + 2.0

  def setPacketTimeoutMillis(self, msec):
    self.packet_start_time = self.getCurrentTime()
    self.packet_timeout = msec

  def isPacketTimeout(self):
    if self.getCurrentTime() - self.packet_start_time > self.packet_timeout:
      self.packet_timeout = 0
      return True
    return False


class PacketHandler:
  def __init__(self, protocol):
    self.protocol = protocol

  def getProtocolVersion(self):
    return 2.0

  def getTxRxResult(self, res):
    return {COMM_SUCCESS: "성공", COMM_PORT_BUSY: "포트 사용 중", COMM_RX_TIMEOUT: "시간 초과"}.get(res, str(res))

  def getRxPacketError(self, err):
    return str(err)

  # -- 단일 거래 (상태 패킷 1개)
  def _tx(self, port) -> int:
    if port.is_using:
      return COMM_PORT_BUSY
    port.is_using = True
    return COMM_SUCCESS

  def _rx_one(self, port, dxl_id: int, length: int, fast: bool = False) -> int:
    """상태 패킷 하나: 서보가 없거나 빠지면 시간 초과까지 실제로 기다린다.
    drop은 모든 읽기, drop_fast는 빠른 Sync Read(126~)에만 적용."""
    w = WORLD
    s = w.servos.get(dxl_id)
    table = w.drop_fast if fast and w.drop_fast.get(dxl_id, 0) > 0 else w.drop
    missing = s is None or table.get(dxl_id, 0) > 0
    if s is not None and table.get(dxl_id, 0) > 0:
      table[dxl_id] -= 1
    if missing or not _wait_within(port, w.byte_time(11 + length) + s.rdt_s):
      while not port.isPacketTimeout():
        pass
      port.is_using = False
      return COMM_RX_TIMEOUT
    port.is_using = False
    return COMM_SUCCESS

  def _txrx(self, port, dxl_id, length, setup) -> int:
    r = self._tx(port)
    if r != COMM_SUCCESS:
      return r
    port.setPacketTimeout(length + 11)
    setup()
    return self._rx_one(port, dxl_id, length)

  def ping(self, port, dxl_id):
    res = self._txrx(port, dxl_id, 3, lambda: None)
    return (1200 if res == COMM_SUCCESS else 0), res, 0

  def _write(self, port, dxl_id, addr, n, value):
    data = list(int(value).to_bytes(n, "little"))
    s = WORLD.servos.get(dxl_id)
    err = {"e": 0}

    def do():
      if s is not None:
        WORLD.touch([dxl_id])
        if addr == 64 and data[0] == 0 and WORLD.ignore_torque_off.get(dxl_id, 0) > 0:
          WORLD.ignore_torque_off[dxl_id] -= 1
          return
        if addr == 64 and data[0] == 1 and WORLD.ignore_torque_on.get(dxl_id, 0) > 0:
          WORLD.ignore_torque_on[dxl_id] -= 1
          return
        err["e"] = s.write(addr, data)
        WORLD.log.append((time.perf_counter(), "write", addr))
    res = self._txrx(port, dxl_id, 0, do)
    return res, err["e"]

  def write1ByteTxRx(self, port, dxl_id, addr, v):
    return self._write(port, dxl_id, addr, 1, v)

  def write2ByteTxRx(self, port, dxl_id, addr, v):
    return self._write(port, dxl_id, addr, 2, v)

  def write4ByteTxRx(self, port, dxl_id, addr, v):
    return self._write(port, dxl_id, addr, 4, v)

  def _read(self, port, dxl_id, addr, n):
    out = {}

    def do():
      s = WORLD.servos.get(dxl_id)
      if s is not None:
        WORLD.touch([dxl_id])
        out["d"] = s.read(addr, n)
    res = self._txrx(port, dxl_id, n, do)
    d = out.get("d", [0] * n) if res == COMM_SUCCESS else [0] * n
    return d, res

  def readTxRx(self, port, dxl_id, addr, n):
    d, res = self._read(port, dxl_id, addr, n)
    return d, res, 0

  def read1ByteTxRx(self, port, dxl_id, addr):
    d, res = self._read(port, dxl_id, addr, 1)
    return d[0], res, 0

  def read2ByteTxRx(self, port, dxl_id, addr):
    d, res = self._read(port, dxl_id, addr, 2)
    return int.from_bytes(bytes(d), "little"), res, 0

  def read4ByteTxRx(self, port, dxl_id, addr):
    d, res = self._read(port, dxl_id, addr, 4)
    return int.from_bytes(bytes(d), "little"), res, 0

  def reboot(self, port, dxl_id):
    return self._txrx(port, dxl_id, 0, lambda: None), 0


class GroupSyncRead:
  def __init__(self, port, ph, start_address, data_length):
    self.port, self.ph = port, ph
    self.start_address, self.data_length = start_address, data_length
    self.ids: list[int] = []
    self.data: dict[int, list[int]] = {}
    self.last_result = False

  def addParam(self, dxl_id):
    if dxl_id in self.ids:
      return False
    self.ids.append(dxl_id)
    return True

  def txPacket(self):
    if not self.ids:
      return COMM_NOT_AVAILABLE
    if self.port.is_using:
      return COMM_PORT_BUSY
    self.port.is_using = True
    WORLD.touch(self.ids)
    WORLD.log.append((time.perf_counter(), "sync_read", self.start_address))
    self._snap = {i: WORLD.servos[i].read(self.start_address, self.data_length)
                  for i in self.ids if i in WORLD.servos}
    self.port.setPacketTimeout((11 + self.data_length) * len(self.ids))
    return COMM_SUCCESS

  def rxPacket(self):
    self.last_result = False
    result = COMM_RX_FAIL
    if WORLD.drop_addr.get(self.start_address, 0) > 0:
      WORLD.drop_addr[self.start_address] -= 1
      while not self.port.isPacketTimeout():
        pass
      self.port.is_using = False
      return COMM_RX_TIMEOUT
    for i in self.ids:
      result = self.ph._rx_one(self.port, i, self.data_length, fast=self.start_address in (124, 126))
      if result != COMM_SUCCESS:
        return result
      self.data[i] = self._snap[i]
    self.last_result = True
    return result

  # -- Fast Sync Read (0x8A): 상태 패킷 하나에 모든 서보
  def fastSyncReadTxPacket(self):
    if not self.ids:
      return COMM_NOT_AVAILABLE
    if self.port.is_using:
      return COMM_PORT_BUSY
    self.port.is_using = True
    WORLD.touch(self.ids)
    WORLD.log.append((time.perf_counter(), "fast_sync_read", self.start_address))
    self._snap = {i: WORLD.servos[i].read(self.start_address, self.data_length)
                  for i in self.ids if i in WORLD.servos}
    self.port.setPacketTimeout((11 + self.data_length) * len(self.ids))   # SDK syncReadTx와 같음
    return COMM_SUCCESS

  def fastSyncReadRxPacket(self):
    """한 서보라도 없거나(빠짐·펌웨어 < 46) 하면 패킷이 끝나지 않아 시간 초과까지 기다린다 (첫 서보부터면 TIMEOUT,
    중간이면 CORRUPT). 아니면 8 + n x (길이 + 4) byte 전송 시간."""
    w = WORLD
    self.last_result = False
    ok_before = 0
    for i in self.ids:
      s = w.servos.get(i)
      table = w.drop_fast if w.drop_fast.get(i, 0) > 0 else w.drop
      dropped = s is not None and table.get(i, 0) > 0
      if dropped:
        table[i] -= 1
      if s is None or dropped or s.firmware < 46:
        while not self.port.isPacketTimeout():
          pass
        self.port.is_using = False
        return COMM_RX_TIMEOUT if ok_before == 0 else COMM_RX_CORRUPT
      ok_before += 1
    rdt = sum(w.servos[i].rdt_s for i in self.ids)
    if not _wait_within(self.port, w.byte_time(8 + len(self.ids) * (self.data_length + 4)) + rdt):
      while not self.port.isPacketTimeout():
        pass
      self.port.is_using = False
      return COMM_RX_CORRUPT
    self.port.is_using = False
    for i in self.ids:
      self.data[i] = self._snap[i]
    self.last_result = True
    return COMM_SUCCESS

  def fastSyncRead(self):
    r = self.fastSyncReadTxPacket()
    if r != COMM_SUCCESS:
      return r
    return self.fastSyncReadRxPacket()

  def txRxPacket(self):
    r = self.txPacket()
    if r != COMM_SUCCESS:
      return r
    return self.rxPacket()

  def isAvailable(self, dxl_id, address, data_length):
    if not self.last_result or dxl_id not in self.data:
      return False
    return self.start_address <= address and address + data_length <= self.start_address + self.data_length

  def getData(self, dxl_id, address, data_length):
    if not self.isAvailable(dxl_id, address, data_length):
      return 0
    k = address - self.start_address
    return int.from_bytes(bytes(self.data[dxl_id][k:k + data_length]), "little")


class GroupSyncWrite:
  def __init__(self, port, ph, start_address, data_length):
    self.port, self.ph = port, ph
    self.start_address, self.data_length = start_address, data_length
    self.params: dict[int, list[int]] = {}

  def addParam(self, dxl_id, data):
    if dxl_id in self.params:
      return False
    self.params[dxl_id] = list(data)
    return True

  def clearParam(self):
    self.params.clear()

  def txPacket(self):
    if not self.params:
      return COMM_NOT_AVAILABLE
    if self.port.is_using:
      return COMM_PORT_BUSY                 # 실제 SDK와 같게: 아무것도 보내지 않는다
    self.port.is_using = True
    _wait(WORLD.byte_time(14 + (1 + self.data_length) * len(self.params)))
    WORLD.touch(self.params)
    WORLD.log.append((time.perf_counter(), "sync_write", self.start_address))
    for i, d in self.params.items():
      s = WORLD.servos.get(i)
      if s is None:
        continue
      if self.start_address == 64 and d[0] == 0 and WORLD.ignore_torque_off.get(i, 0) > 0:
        WORLD.ignore_torque_off[i] -= 1
        continue
      if self.start_address == 64 and d[0] == 1 and WORLD.ignore_torque_on.get(i, 0) > 0:
        WORLD.ignore_torque_on[i] -= 1
        continue
      s.write(self.start_address, d)              # 오류(범위 밖 Goal 등)는 상태 패킷이 없어 조용히 버려진다
    self.port.is_using = False
    return COMM_SUCCESS


def make_sdk_module() -> types.ModuleType:
  m = types.ModuleType("dynamixel_sdk")
  for k, v in dict(PortHandler=PortHandler, PacketHandler=PacketHandler, GroupSyncRead=GroupSyncRead,
                   GroupSyncWrite=GroupSyncWrite, COMM_SUCCESS=COMM_SUCCESS, COMM_PORT_BUSY=COMM_PORT_BUSY,
                   COMM_TX_FAIL=COMM_TX_FAIL, COMM_RX_TIMEOUT=COMM_RX_TIMEOUT, COMM_NOT_AVAILABLE=COMM_NOT_AVAILABLE,
                   BROADCAST_ID=BROADCAST_ID).items():
    setattr(m, k, v)
  return m


# ---- 가짜 pyserial (myAHRS+ 줄 출력)

def xor_cs(text: str) -> int:
  c = 0
  for ch in text.encode():
    c ^= ch
  return c


class FakeImuSource:
  """quat_fn(t) -> (w,x,y,z), acc_fn(t) -> [g] (센서 좌표), gyro deg/s 0. 100 Hz 줄."""

  def __init__(self, quat_fn, acc_fn, rate_hz: float = 100.0):
    self.quat_fn, self.acc_fn, self.rate = quat_fn, acc_fn, rate_hz
    self.corrupt_every = 0          # n > 0: n번째 줄마다 한 글자 바꿈 (체크섬으로 걸러져야 함)
    self.k = 0

  def line(self, t: float) -> bytes:
    w, x, y, z = self.quat_fn(t)
    ax, ay, az = self.acc_fn(t)
    self.k += 1
    body = f"$QUATIMU,{self.k},{x:.5f},{y:.5f},{z:.5f},{w:.5f},{ax:.4f},{ay:.4f},{az:.4f},0.00,0.00,0.00,0,0,0,30.0"
    cs = xor_cs(body)
    if self.corrupt_every and self.k % self.corrupt_every == 0:
      body = body.replace(",", ";", 1)
    return f"{body}*{cs:02X}\r\n".encode()


IMU_SOURCE: FakeImuSource | None = None


class Serial:
  def __init__(self, port, baudrate, timeout=0.1):
    self.t0 = time.monotonic()
    self.next = self.t0
    self.written: list[bytes] = []
    self.closed = False

  def write(self, b):
    self.written.append(bytes(b))
    return len(b)

  def reset_input_buffer(self):
    pass

  def readline(self):
    if self.closed:
      time.sleep(0.01)
      return b""
    now = time.monotonic()
    if now < self.next:
      time.sleep(self.next - now)
    self.next += 1.0 / IMU_SOURCE.rate
    return IMU_SOURCE.line(time.monotonic() - self.t0)

  def close(self):
    self.closed = True


def make_serial_module() -> types.ModuleType:
  m = types.ModuleType("serial")
  m.Serial = Serial
  return m
