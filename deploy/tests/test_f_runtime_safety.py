"""(f) 런타임 안전 경로 (하드웨어 없이): 가짜 dynamixel_sdk·pyserial(tests/fake_dxl.py) + HardwareBackend·ControlLoop 그대로,
그리고 CPU MuJoCo 백엔드로 조종기·IMU 검사.

    env -u PYTHONPATH ~/miniconda3/envs/mujoco/bin/python deploy/tests/test_f_runtime_safety.py [--json out.json]

검사 (검토 지적 사항별):
  1. 토크 끔: 끊긴 거래 흔적(port.is_using = True)이 남아도 토크 끔이 나가고 확인됨 (가짜 SDK는 실제처럼 COMM_PORT_BUSY를 냄),
     토크 끔을 무시한 서보는 하나씩 다시 끄고 확인, 끝까지 안 꺼지면 False + 루프 SAFE에서 매 루프 다시 보냄
  2. 신호: SIGINT·SIGTERM·SIGHUP -> e-stop -> 토크 끔 확인 후 종료. 같은 신호 3번(탈출구 KeyboardInterrupt)을 무작위 시각에
     여러 번 -> 매번 토크 끔 확인
  3. 상태 패킷 하나 빠짐: 읽기 비용 (런타임 시간 초과 vs SDK 기본 ≈ 37 ms), 루프가 1회 실패는 SAFE 없이, 2회 연속은 SAFE
  4. 느린 레지스터 읽기는 Goal 쓰기 뒤 (빠른 읽기 -> 쓰기 사이에 없음), 루프 주기 통계
  5. Bus Watchdog: 루프가 150 ms 멈추면 서보 워치독 오류(-1) -> SAFE, reset -> 토크 켜기 전 워치독 해제 -> 다시 HOLD, Goal 받아들임
  6. 표준입력 조종기: 오타·잘못된 값은 무시하고 루프 계속, EOF -> e-stop, 조종기 예외도 루프를 멈추지 않음
  7. IMU: 체크섬 틀린 줄 버림, g_b vs 가속도계 검사 (기울어진 켤레 쿼터니언 -> 고장, 수평·동적 -> 고장 아님),
     sim2sim에서 켤레 쿼터니언 설정 -> 일어서기 중 IMU 고장으로 SAFE
  8. 실기 정책 보류: imu.verified false -> 정책 시작 안 함, velocity_lag_ms 없음 -> biped 보류 (walk는 됨)
  9. 부드러운 시작 P 올리기: HoldTrajectory P 직선·목표 고정, 올리는 중 다시 HOLD해도 P 계단 없음
 10. 관절 속도 지연 추정(hw_check.py vel_lag 계산): 합성 자료에서 지연 0/8/15/25 ms를 1 ms 안으로
 11. 시작 레지스터: 토크 켠 상태에서 시작해도 토크 끔 확인 뒤 EEPROM을 씀 (가짜 서보는 토크 켠 EEPROM 쓰기 거부),
     목록 전부 다시 읽어 확인, 위치 한계 tick (부호 -1이면 두 끝 바뀜, 안쪽 올림/내림), 두 번째 부팅은 EEPROM 안 씀,
     RAM 초기화(전원) 뒤 다시 씀, 읽은 값이 다르면 IOError
 12. 빠른 읽기 124~135: 펌웨어 v46 -> Fast Sync Read, v45 서보 하나 -> 보통 Sync Read, 시간 초과 계산, 값 배치·부호
     (PWM·전류·속도·위치), 패킷 하나 빠짐 비용
 13. Goal tick을 서보 위치 한계로 자름 (가짜 서보는 범위 밖 Goal 거부 = 조용히 버려짐)
 14. PWM 부하 감시 (합성): 정적 0.3 N·m -> 10 s 창 RMS 경고, 0.45 N·m -> 2 s 뒤 경고, 역구동 제동 > 0.52 기록,
     무부하 이동 -> 경고 없음, 온도 60 경고 / 65 고장, Present Current만 크면 고장 아님
 15. PWM 부하 감시 (sim2sim 백엔드): 백엔드 Present PWM(정수)으로 추정한 토크 vs 시뮬레이션 모터 토크 (같은 V: 역산 일관성)
 16. hw_check 도구 (가짜 버스): regs·commtime·thermal·backlash·cmd_delay, thermal 시험 서보 응답 끊김 -> 토크 끄고 멈춤,
     pgain: 쉬는 관절이 위치 한계 밖 -> 토크 켜지 않음
 17. 서보 리셋(전원 순간 끊김 -> RAM 초기값) -> SAFE, 워치독 값 != 설정 -> 고장, 켜지지 않는 서보 -> torque_on 실패
 18. 실기 시작 거부: 서보 위치 한계 != json target_clip, json target_clip 없음, main --backend hw (한계·P 두 곳 불일치)
 19. 공장값 서보 (Return Delay 250): 설정 전 읽기, 설정 뒤 Fast Sync Read 시험, fast_sync_read true + v45 오류,
     hw_check zero가 역방향·Homing Offset 서보에서도 맞춘 뒤 읽음
 20. 안전 감시: 느린 묶음 나이, 전압 경고/지속 고장/즉시 고장, PWM 멈춤 고장, 위치 차분 과속, IMU 나이 경고
 21. --log 디스크 청크 (float32, 병합, 메모리)
"""
from __future__ import annotations

import argparse
import io
import math
import os
import signal
import sys
import threading
import time
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
  os.environ.setdefault(_k, "1")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np  # noqa: E402

import fake_dxl  # noqa: E402
from _common import DEPLOY, Result  # noqa: E402

sys.modules["dynamixel_sdk"] = fake_dxl.make_sdk_module()
sys.modules["serial"] = fake_dxl.make_serial_module()

from unistar_runtime import MODELS_DIR  # noqa: E402
from unistar_runtime.config import apply_overrides, load_config, load_policy_spec  # noqa: E402
from unistar_runtime.hardware import (TICK_PER_RAD, DynamixelBus, HardwareBackend, MyAhrsImu,  # noqa: E402
                                      SafetyMonitor, SensorState)
from unistar_runtime.loop import ControlLoop, PolicySlot, build_controller, gate_hardware  # noqa: E402
from unistar_runtime.observation import projected_gravity  # noqa: E402
from unistar_runtime.teleop import ScriptOperator, StdinOperator  # noqa: E402
from unistar_runtime.transitions import HoldTrajectory, ModeMachine, State  # noqa: E402

WALK_POSE = np.array([0.0, 0.3, 1.27] * 5)
SPEC = load_policy_spec("walk")
_SLOTS: dict = {}


def slots_cached():
  if not _SLOTS:
    _SLOTS.update({n: PolicySlot(n, MODELS_DIR) for n in ("walk", "roll", "biped", "posture")})
  return _SLOTS


def controller(rt, safety, seed=0, policies=("walk", "roll", "biped", "posture")):
  ctrl = build_controller(MODELS_DIR, rt, safety, seed, verbose=False, policies=policies)
  return ctrl


def new_world(imu_quat=(1.0, 0.0, 0.0, 0.0), imu_acc=(0.0, 0.0, 1.0), servo=None, firmware=46):
  servo = servo or load_config("servo")
  js = servo["joints"]
  ids = [int(js[n][0]) for n in SPEC["joint_names"]]
  ticks = [js[n][2] + js[n][1] * WALK_POSE[k] * TICK_PER_RAD for k, n in enumerate(SPEC["joint_names"])]
  fake_dxl.WORLD = fake_dxl.World(ids, ticks, baud=int(servo["baudrate"]), firmware=firmware)
  fake_dxl.IMU_SOURCE = fake_dxl.FakeImuSource(lambda t: imu_quat, lambda t: imu_acc)
  return servo, ids


def hw_backend(servo):
  rt = load_config("runtime")
  return HardwareBackend(servo, rt["imu"], SPEC["joint_names"], SPEC["joint_limits"]), rt


class Injector:
  """시각별 동작 (조종기 자리에서 매 루프 호출): actions = [(t, fn(ctrl, loop_t))], end_t 뒤 done."""

  def __init__(self, actions, end_t: float):
    self.actions = sorted(actions, key=lambda x: x[0])
    self.end_t = end_t
    self.done = False
    self.t0 = None
    self.rows: list = []

  def poll(self, t, ctrl):
    if self.t0 is None:
      self.t0 = t
    rel = t - self.t0
    while self.actions and rel >= self.actions[0][0]:
      _, fn = self.actions.pop(0)
      fn(ctrl, rel)
    self.rows.append((rel, ctrl.state))
    if rel >= self.end_t:
      self.done = True


def run_hw_loop(actions, end_t, rt_set=(), seed=0):
  servo, ids = new_world()
  b, rt = hw_backend(servo)
  apply_overrides(rt, list(rt_set))
  safety = SafetyMonitor(rt["safety"])
  ctrl = controller(rt, safety, seed)
  inj = Injector(actions, end_t)
  loop = ControlLoop(b, ctrl, safety, inj, rate_hz=50.0, start_pose="walk", soft_start=True, log=True)
  d = loop.run()
  return d, loop, ctrl, inj, b


# ---- 1. 토크 끔

def t_torque_off(res: Result) -> None:
  print("[1] 토크 끔 (is_using 흔적·무시하는 서보)", flush=True)
  servo, ids = new_world()
  cfg = dict(servo)
  cfg["joint_limits"] = SPEC["joint_limits"]
  bus = DynamixelBus(cfg, SPEC["joint_names"])
  bus.open(configure=True)
  W = fake_dxl.WORLD
  bus.set_torque(True)
  # 실제 SDK 규칙: Sync Read 송신 뒤 (첫 상태 패킷 전) 끊기면 is_using이 True로 남는다
  bus._fast.txPacket()
  assert bus.port.is_using
  raw = bus._dxl.GroupSyncWrite(bus.port, bus.packet, 64, 1)
  for i in ids:
    raw.addParam(i, [0])
  busy = raw.txPacket()
  res.check("가짜 SDK가 실제처럼: 끊긴 거래 뒤 Sync Write = COMM_PORT_BUSY (예전 코드는 여기서 토크 끔이 버려짐)",
            float(busy == fake_dxl.COMM_PORT_BUSY), 1, "==")
  res.check("  그때 서보 토크 켜진 개수", sum(W.torque().values()), 15, "==")
  ok = bus.set_torque(False)
  res.check("is_using 흔적이 있어도 set_torque(False) 확인됨", float(ok), 1, "==")
  res.check("  서보 토크 켜진 개수", sum(W.torque().values()), 0, "==")
  res.num("stale_busy_cleared", bus.stale_busy)
  # 토크 끔을 한 번 무시하는 서보 -> 확인 읽기 뒤 하나씩 다시
  bus.set_torque(True)
  W.ignore_torque_off[ids[4]] = 1
  ok = bus.set_torque(False)
  res.check("토크 끔을 1번 무시한 서보도 확인 후 다시 꺼짐", float(ok and sum(W.torque().values()) == 0), 1, "==")
  # 끝까지 안 꺼지는 서보 -> False
  bus.set_torque(True)
  W.ignore_torque_off[ids[7]] = 1000
  ok = bus.set_torque(False)
  res.check("끝까지 안 꺼지는 서보 -> set_torque(False) = False (크게 알림)", float(not ok), 1, "==")
  W.ignore_torque_off[ids[7]] = 0
  res.check("  회복 뒤 다시 보내면 확인됨", float(bus.set_torque(False)), 1, "==")
  bus.port.closePort()

  # 루프: SAFE에서 토크 끔이 확인될 때까지 매 루프 다시 보냄
  stuck = {}

  def go(ctrl, t):
    fake_dxl.WORLD.ignore_torque_off[ids[2]] = 8       # set_torque(False) 1회 = 최대 (Sync 1 + 개별 1) x 3번 시도
    ctrl.estop("시험 e-stop")

  def look(ctrl, t):
    stuck["torque_on_at_1.6"] = sum(fake_dxl.WORLD.torque().values())

  d, loop, ctrl, inj, b = run_hw_loop([(1.0, go), (1.6, look)], 2.0)
  res.num("loop_safe_off_retries", loop.safe_off_retries)
  print(f"   SAFE 뒤 토크 끔 다시 보낸 루프 {loop.safe_off_retries}, 0.6 s 뒤 켜진 서보 {stuck['torque_on_at_1.6']}", flush=True)
  res.check("SAFE에서 확인 안 된 토크 끔을 다음 루프에 다시 보냄 (횟수)", loop.safe_off_retries, 1, ">=")
  res.check("  0.6 s 뒤 켜진 서보", stuck["torque_on_at_1.6"], 0, "==")
  res.check("  끝낼 때 토크 끔 확인", float(loop.torque_off_confirmed), 1, "==")


# ---- 2. 신호

def t_signals(res: Result, n_random: int = 8) -> None:
  print("[2] 신호 (SIGINT·SIGTERM·SIGHUP, 3번 연속 탈출구)", flush=True)
  for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
    # 처리기가 설치된 뒤(루프 안)에 다른 스레드에서 보낸다 (설치 전이면 기본 처리기가 시험 프로세스를 끝낸다)
    send = lambda ctrl, t, sig=sig: threading.Timer(0.2, os.kill, (os.getpid(), sig)).start()  # noqa: E731
    d, loop, ctrl, inj, b = run_hw_loop([(1.0, send)], 4.0)
    notes = [m for _, m in ctrl.notes]
    name = signal.Signals(sig).name
    t_end = float(d["t"][-1]) - float(inj.t0)          # 루프 시작부터 (신호는 1.2 s에)
    ok = (loop.torque_off_confirmed and sum(fake_dxl.WORLD.torque().values()) == 0 and t_end < 1.5
          and any(name in m for m in notes))
    print(f"   {name}: 끝 시각 {t_end:.2f} s, 토크 끔 확인 {loop.torque_off_confirmed}, 켜진 서보 "
          f"{sum(fake_dxl.WORLD.torque().values())}, 기록 {[m for m in notes if name in m][:1]}", flush=True)
    res.check(f"{name} -> e-stop, 토크 끔 확인, 바로 종료", float(ok), 1, "==")
  rng = np.random.default_rng(0)
  oks = []
  for k in range(n_random):
    delay = float(rng.uniform(0.6, 1.4))

    def burst():
      for _ in range(3):
        os.kill(os.getpid(), signal.SIGINT)
    send = lambda ctrl, t, delay=delay: threading.Timer(delay, burst).start()  # noqa: E731
    d, loop, ctrl, inj, b = run_hw_loop([(0.3, send)], 4.0)
    oks.append(bool(loop.torque_off_confirmed and sum(fake_dxl.WORLD.torque().values()) == 0))
  res.num("sigint_burst_ok", oks)
  print(f"   SIGINT 3번 연속(KeyboardInterrupt 탈출구) {n_random}회: 토크 끔 확인 {sum(oks)}/{n_random}", flush=True)
  res.check("SIGINT x3 (거래 중간 KeyboardInterrupt 가능) 뒤에도 토크 끔 확인 비율", sum(oks) / n_random, 1.0, ">=")


# ---- 3·4. 통신 실패 비용, 루프 생존, 느린 읽기 위치

def t_comm(res: Result) -> None:
  print("[3] 상태 패킷 하나 빠짐", flush=True)
  servo, ids = new_world()
  cfg = dict(servo)
  cfg["joint_limits"] = SPEC["joint_limits"]
  bus = DynamixelBus(cfg, SPEC["joint_names"])
  bus.open(configure=True)
  W = fake_dxl.WORLD
  ok_t = []
  for _ in range(20):
    t0 = time.perf_counter()
    bus.read_fast()
    ok_t.append((time.perf_counter() - t0) * 1e3)
  miss_t = []
  for _ in range(5):
    W.drop[ids[7]] = 1
    t0 = time.perf_counter()
    r = bus.read_fast()
    miss_t.append(((time.perf_counter() - t0) * 1e3, r is None))
  dflt = []
  for _ in range(3):
    W.drop[ids[7]] = 1
    t0 = time.perf_counter()
    bus._fast.txRxPacket()                          # SDK 기본 시간 초과 (LATENCY_TIMER 16)
    dflt.append((time.perf_counter() - t0) * 1e3)
  bus.port.closePort()
  m = max(x for x, _ in miss_t)
  print(f"   정상 Sync Read 중앙 {np.median(ok_t):.2f} ms, 1개 빠짐: 최대 {m:.2f} ms (설정 {bus._fast.timeout:.2f} ms), "
        f"SDK 기본 시간 초과면 {np.median(dflt):.1f} ms", flush=True)
  res.num("read_ok_ms_median", float(np.median(ok_t)))
  res.num("read_missing_ms_max", m)
  res.num("read_missing_sdk_default_ms", float(np.median(dflt)))
  res.check("빠진 패킷 1개 -> 읽기 실패로 보고", float(all(f for _, f in miss_t)), 1, "==")
  m_med = float(np.median([x for x, _ in miss_t]))
  res.num("read_missing_ms_median", m_med)
  res.check("빠진 패킷 1개 비용 중앙 [ms] (40 ms 주기 고장 전에 끝나야)", m_med, 9.0, "<")
  res.check("빠진 패킷 1개 비용 최대 [ms] (CPU 부하 지터 포함, 정보)", m, 12.0, "<", gate=False)

  print("[3b] 루프: 1회 실패 통과, 2회 연속 SAFE / [4] 느린 읽기 위치", flush=True)
  marks = {}

  def drop1(ctrl, t):
    fake_dxl.WORLD.drop_fast[ids[7]] = 1

  def mark(ctrl, t):
    marks["state_after_single"] = ctrl.state

  def drop2(ctrl, t):
    fake_dxl.WORLD.drop_fast[ids[3]] = 2
  d, loop, ctrl, inj, b = run_hw_loop([(1.8, drop1), (2.6, mark), (3.0, drop2)], 3.6)
  per = d["timing_ms"][:, 3]
  per = per[per > 0]
  notes = [m for _, m in ctrl.notes]
  safes = [m for m in notes if m.startswith("-> safe")]
  print(f"   1회 실패 뒤 상태 {marks.get('state_after_single')}, SAFE 기록 {safes[:2]}, 주기 중앙 {np.median(per):.2f} / "
        f"최대 {per.max():.2f} ms, 읽기 최대 {d['timing_ms'][:, 0].max():.2f} ms", flush=True)
  res.num("loop_period_ms", dict(median=float(np.median(per)), max=float(per.max()),
                                  read_max=float(d["timing_ms"][:, 0].max()),
                                  house_max=float(d["timing_ms"][:, 4].max())))
  res.check("1회 Sync Read 실패 -> SAFE 아님 (HOLD 유지)", float(marks.get("state_after_single") == State.HOLD), 1, "==")
  res.check("2회 연속 실패 -> SAFE", float(any("연속 실패" in m for m in safes) and ctrl.state == State.SAFE), 1, "==")
  res.check("루프 주기 최대 [ms] (1회 실패 포함)", per.max(), 40.0, "<")
  # 4. 거래 순서: 빠른 읽기(126)와 다음 Goal 쓰기(116) 사이에 느린 읽기(144/70/98)가 없어야
  # 루프 하나 = 빠른 읽기(126)부터 다음 빠른 읽기 전까지. Goal 쓰기(116)가 있는 루프에서는 느린 읽기가 그 뒤여야 한다.
  log = fake_dxl.WORLD.log
  loops, cur = [], None
  for _, kind, addr in log:
    if kind in ("sync_read", "fast_sync_read") and addr == 124:
      cur = []
      loops.append(cur)
    elif cur is not None:
      cur.append((kind, addr))
  bad = n_slow = 0
  for ev in loops:
    if any(kind == "sync_write" and a == 64 for kind, a in ev):
      continue                                      # 토크 켬·끔 루프 (워치독 해제·Goal 확인·토크 확인은 일부러 Goal 앞뒤)
    i_goal = next((k for k, (kind, a) in enumerate(ev) if kind == "sync_write" and a == 116), None)
    for k, (kind, a) in enumerate(ev):
      if kind == "sync_read" and a in (144, 64, 70, 98):
        n_slow += 1
        bad += int(i_goal is not None and k < i_goal)
  print(f"   느린 읽기 {n_slow}회 중 빠른 읽기 -> Goal 쓰기 사이에 끼인 것 {bad}", flush=True)
  res.check("느린 레지스터 읽기가 관측 -> Goal 쓰기 사이에 끼인 횟수", bad, 0, "==")
  res.check("느린 레지스터 읽기 횟수 (정비가 돈다)", n_slow, 10, ">=")


# ---- 5. 워치독

def t_watchdog(res: Result) -> None:
  print("[5] Bus Watchdog (멈춤 -> 오류 -> SAFE -> reset -> 해제)", flush=True)
  seen = {}

  def stall(ctrl, t):
    time.sleep(0.15)                                  # Pi 멈춤 흉내 (워치독 100 ms)

  def look(ctrl, t):
    seen["wd_err_after_stall"] = sum(s.wd_error for s in fake_dxl.WORLD.servos.values())
    seen["state_after_stall"] = ctrl.state

  def collapse(ctrl, t):                              # 토크가 멈춘 뒤 무너짐: 실제 위치가 워치독 때 Goal에서 80 tick 벗어남
    for s in fake_dxl.WORLD.servos.values():
      s.pos += 80.0

  def reset(ctrl, t):
    ctrl.request("reset")

  def look2(ctrl, t):
    seen["wd_err_after_reset"] = sum(s.wd_error for s in fake_dxl.WORLD.servos.values())
    seen["state_after_reset"] = ctrl.state
    seen["wd_reg"] = sorted({s.reg[98] for s in fake_dxl.WORLD.servos.values()})

  servo, ids = new_world()
  b0, rt0 = hw_backend(servo)
  orig_set = b0.bus.set_torque

  def spy(on, *a, **k):                               # 토크 켜는 순간 Goal - 실제 위치 (예전 순서면 묵은 Goal = 80 tick 차)
    if on:
      seen.setdefault("goal_minus_pos_at_on", []).append(
        max(abs(s.from_view(s.reg[116]) - s.pos) for s in fake_dxl.WORLD.servos.values()))
    return orig_set(on, *a, **k)
  b0.bus.set_torque = spy
  safety0 = SafetyMonitor(rt0["safety"])
  ctrl0 = controller(rt0, safety0, 0)
  inj0 = Injector([(2.0, stall), (2.3, look), (2.4, collapse), (2.6, reset), (4.4, look2)], 4.6)
  loop = ControlLoop(b0, ctrl0, safety0, inj0, rate_hz=50.0, start_pose="walk", soft_start=True, log=True)
  d, ctrl = loop.run(), ctrl0
  notes = [m for _, m in ctrl.notes]
  safes = [m for m in notes if m.startswith("-> safe")]
  goal_ok = d["q"][-1]
  print(f"   멈춘 뒤 워치독 오류 서보 {seen.get('wd_err_after_stall')}, 상태 {seen.get('state_after_stall')}, SAFE 이유 "
        f"{safes[:1]} | reset 뒤 오류 {seen.get('wd_err_after_reset')}, 상태 {seen.get('state_after_reset')}, "
        f"98번 값 {seen.get('wd_reg')}", flush=True)
  res.check("150 ms 멈춤 -> 서보 워치독 오류 (가짜 서보)", seen.get("wd_err_after_stall", 0), 15, "==")
  res.check("  -> 런타임 SAFE", float(seen.get("state_after_stall") == State.SAFE), 1, "==")
  res.check("reset -> 토크 켜기 전 워치독 해제 (오류 서보 수)", seen.get("wd_err_after_reset", 99), 0, "==")
  res.check("  -> 다시 HOLD", float(seen.get("state_after_reset") == State.HOLD), 1, "==")
  res.check("  98번 = 설정값 5", float(seen.get("wd_reg") == [5]), 1, "==")
  g_on = seen.get("goal_minus_pos_at_on", [99.0])
  print(f"   토크 켜는 순간 |Goal - 위치| 최대 [tick]: {[round(x, 1) for x in g_on]} (시작, reset 뒤)", flush=True)
  res.check("reset 뒤 토크 켜는 순간 Goal = 지금 위치 (워치독 해제 -> Goal 쓰기 -> 확인 순서, 묵은 Goal 아님) [tick]",
            max(g_on[1:] or [99.0]), 2.0, "<=")
  # 워치독 오류 값만 읽힌 경우 (멈춤 없이): 안전 감시 고장
  sm = SafetyMonitor(load_config("runtime")["safety"])
  s = SensorState(t=0.0, joint_pos=WALK_POSE, joint_vel=np.zeros(15), gravity_b=np.array([0, 0, -1.0]),
                  gyro_b=np.zeros(3), watchdog=np.array([5] * 14 + [-1]))
  f = sm.check_sensors(s, True)
  res.check("워치독 -1 읽힘 -> 안전 감시 고장", float(f is not None and "Watchdog" in f), 1, "==")


# ---- 6. 조종기

def t_teleop(res: Result) -> None:
  print("[6] 표준입력 조종기·조종기 예외", flush=True)
  from sim2sim.backend import MujocoBackend
  rt = load_config("runtime")
  safety = SafetyMonitor(rt["safety"])
  ctrl = controller(rt, safety)
  lines = "wlak\nwalk vx=0.1x\nwalk vx\nset foo=1\nwalk gait=jump\n\nwalk gait=ripple vx=0.05\n"
  op = StdinOperator(stream=io.StringIO(lines))
  time.sleep(0.05)                       # 읽기 스레드가 EOF까지 읽게
  b = MujocoBackend(start="prone", seed=0)
  loop = ControlLoop(b, ctrl, safety, op, max_seconds=20.0, soft_start=True, log=True)
  d = loop.run()
  notes = [m for _, m in ctrl.notes]
  print(f"   버린 줄 {len(op.errors)}: {op.errors[:2]} ..., 명령 vx {ctrl.cmd.vx}, 목표 {ctrl.machine.goal}, "
        f"끝 {float(d['t'][-1]):.2f} s, 끝 기록 {notes[-2:]}", flush=True)
  res.check("잘못된 줄 5개를 버림 (루프 계속)", len(op.errors), 5, "==")
  res.check("  올바른 줄은 적용 (vx 0.05)", float(abs(ctrl.cmd.vx - 0.05) < 1e-9), 1, "==")
  res.check("EOF -> e-stop -> SAFE, 토크 끔 확인 후 종료", float(ctrl.state == State.SAFE and loop.torque_off_confirmed
                                                                and any("EOF" in m for m in notes)), 1, "==")

  class Raising:
    done = False

    def __init__(self):
      self.n = 0

    def poll(self, t, ctrl):
      self.n += 1
      if 20 <= self.n < 25:
        raise RuntimeError("조종기 장치 오류 흉내")
      if self.n == 10:
        ctrl.request("walk")
      if self.n > 150:
        self.done = True
  safety = SafetyMonitor(rt["safety"])
  ctrl = controller(rt, safety)
  loop = ControlLoop(MujocoBackend(start="prone", seed=1), ctrl, safety, Raising(), soft_start=True, log=False)
  loop.run()
  print(f"   조종기 예외 {loop.teleop_errors}번 -> 상태 {ctrl.state}", flush=True)
  res.check("조종기 예외 5번 -> 경고만, 루프 계속 (SAFE 아님)", float(loop.teleop_errors == 5 and ctrl.state != State.SAFE),
            1, "==")


# ---- 7. IMU

def t_imu(res: Result) -> None:
  print("[7] IMU 체크섬·가속도계 검사", flush=True)
  rt = load_config("runtime")
  imu = MyAhrsImu(rt["imu"])
  good = fake_dxl.FakeImuSource(lambda t: (0.9, 0.1, 0.2, 0.3), lambda t: (0.1, 0.2, 0.97)).line(0).decode().strip()
  bad = good.replace("0.9", "0.8", 1) if "0.9" in good else good[:-1] + "0"
  r_good, r_bad = imu.parse(good), imu.parse(bad)
  res.check("체크섬 맞는 줄 해석", float(r_good is not None), 1, "==")
  res.check("한 글자 바뀐 줄 버림 (체크섬)", float(r_bad is None and imu.n_crc == 1), 1, "==")
  res.check("'*' 없는 줄 버림", float(imu.parse(good.split("*")[0]) is None), 1, "==")
  res.check("명령에 SDK 형식 체크섬 ('@mode,AC*6D')", float(MyAhrsImu.with_checksum("@mode,AC") == "@mode,AC*6D\r\n"), 1, "==")

  def quat(yaw, tilt):           # Rz(yaw) Rx(tilt)
    qz = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    qx = np.array([math.cos(tilt / 2), math.sin(tilt / 2), 0, 0])
    w1, x1, y1, z1 = qz
    w2, x2, y2, z2 = qx
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])

  def run(q_meas, q_true, acc_scale=1.0, seconds=1.0):
    sm = SafetyMonitor(rt["safety"])
    g_true = projected_gravity(q_true)
    acc = -9.81 * acc_scale * g_true
    t_fault = None
    for k in range(int(seconds / 0.02)):
      s = SensorState(t=k * 0.02, joint_pos=WALK_POSE, joint_vel=np.zeros(15), gravity_b=projected_gravity(q_meas),
                      gyro_b=np.zeros(3), accel_b=acc)
      if sm.check_sensors(s, True) and t_fault is None:
        t_fault = k * 0.02
    return t_fault, sm.imu_angle_deg

  q = quat(1.0, 0.5)
  qc = q * np.array([1, -1, -1, -1])
  cases = {"맞음 (yaw 1.0, 기울기 0.5)": run(q, q), "켤레 (yaw 1.0, 기울기 0.5)": run(qc, q),
           "켤레, 수평 (보이지 않는 경우)": run(quat(1.0, 0.0) * np.array([1, -1, -1, -1]), quat(1.0, 0.0)),
           "켤레, 동적 (|a| = 1.3 g)": run(qc, q, acc_scale=1.3)}
  for k, (tf, ang) in cases.items():
    print(f"   {k}: 고장 시각 {tf}, 각 {ang:.1f}°", flush=True)
  res.num("imu_accel_cases", {k: dict(t_fault=v[0], angle=v[1]) for k, v in cases.items()})
  res.check("맞는 IMU -> 고장 없음", float(cases["맞음 (yaw 1.0, 기울기 0.5)"][0] is None), 1, "==")
  tf = cases["켤레 (yaw 1.0, 기울기 0.5)"][0]
  res.check("기울어진 켤레 쿼터니언 -> 고장 [s] (0.2 s 누적 뒤)", tf if tf is not None else 99.0, 0.3, "<=")
  res.check("수평 켤레는 못 봄 (그래서 imu.verified 문턱) -> 고장 없음", float(cases["켤레, 수평 (보이지 않는 경우)"][0] is None), 1, "==")
  res.check("동적 구간(|a| ≠ g)은 판정 안 함", float(cases["켤레, 동적 (|a| = 1.3 g)"][0] is None), 1, "==")

  # sim2sim: 켤레 쿼터니언 설정으로 일어서기
  from sim2sim.backend import MujocoBackend
  out = []
  for seed in range(3):
    safety = SafetyMonitor(rt["safety"])
    ctrl = controller(rt, safety, seed)
    b = MujocoBackend(start="prone", seed=seed, imu_error="conjugate")
    loop = ControlLoop(b, ctrl, safety, ScriptOperator([(0.5, dict(goal="biped")), (6.0, dict(end=True))]),
                       soft_start=True, log=False)
    loop.run()
    safes = [m for _, m in ctrl.notes if m.startswith("-> safe")]
    out.append(safes[0] if safes else "")
  print(f"   sim2sim 켤레 쿼터니언 + 일어서기 (3 seed): {out}", flush=True)
  res.num("sim_conjugate_standup", out)
  res.check("sim2sim 켤레 쿼터니언 -> SAFE (IMU 검사 또는 넘어짐) 비율", sum(bool(x) for x in out) / 3, 1.0, ">=")
  res.check("  그중 IMU 검사(가속도계·자이로 운동학)로 잡힌 비율", sum("IMU 중력" in x for x in out) / 3, 1.0, ">=")


# ---- 8. 실기 정책 보류

def _models_with_lag_file(limit: float | None, iteration=None) -> Path:
  """deploy/models를 기호 링크로 복사한 임시 폴더 + biped_vel_lag_limit.json (지금 biped 체크포인트, 또는 다른 iteration)."""
  import json
  import tempfile
  d = Path(tempfile.mkdtemp(prefix="unistar_models_"))
  for f in MODELS_DIR.iterdir():
    if f.is_file() and f.name != "biped_vel_lag_limit.json":
      (d / f.name).symlink_to(f)
  sp = load_policy_spec("biped")
  if limit == "none":
    return d
  (d / "biped_vel_lag_limit.json").write_text(json.dumps(dict(
    checkpoint=sp["checkpoint"], iteration=sp["iteration"] if iteration is None else iteration, lags_ms=[20, 25, 30, 35],
    standing_rate=[1.0, 0.95, 0.9, 0.86], threshold=0.85, max_vel_lag_ms=limit, mujoco="test")))
  return d


def t_gating(res: Result) -> None:
  print("[8] 실기 정책 보류 (imu.verified, velocity_lag_ms + 정책별 패딩, biped 지연 상한)", flush=True)
  from sim2sim.backend import MujocoBackend
  from unistar_runtime.loop import biped_vel_lag_limit, resolve_vel_pad
  outs = {}
  m35, m_other = _models_with_lag_file(35.0), _models_with_lag_file(35.0, iteration=-5)
  m0 = _models_with_lag_file("none")                 # 측정 파일 없음 (deploy/models에 --lag-sweep 결과가 있어도)
  for tag, imu_ok, lag, goal, sets, models in (
      ("IMU 미확인, walk", False, 5.0, "walk", [], m0),
      ("IMU 확인, 지연 미측정, biped", True, None, "biped", [], m0),
      ("IMU 확인, 지연 미측정, walk", True, None, "walk", [], m0),
      ("IMU 확인, 지연 40 ms, biped", True, 40.0, "biped", [], m0),
      ("IMU 확인, 지연 20 ms + biped 패딩 1, biped", True, 20.0, "biped", ["obs.joint_vel_pad_per_policy.biped=1"], m0),
      ("IMU 확인, 지연 20 ms, biped", True, 20.0, "biped", [], m0),
      ("IMU 확인, 지연 30 ms (측정 파일 없음), biped", True, 30.0, "biped", [], m0),
      ("IMU 확인, 지연 30 ms (같은 체크포인트 측정 35), biped", True, 30.0, "biped", [], m35),
      ("IMU 확인, 지연 30 ms (다른 체크포인트 측정), biped", True, 30.0, "biped", [], m_other),
      ("IMU 확인, 지연 6 ms + 전체 auto, biped", True, 6.0, "biped", ["obs.joint_vel_pad_steps=auto"], m0)):
    rt = load_config("runtime")
    rt["imu"]["verified"] = imu_ok
    apply_overrides(rt, sets)
    servo = {"velocity_lag_ms": lag}
    safety = SafetyMonitor(rt["safety"])
    ctrl = build_controller(models, rt, safety, 0, verbose=False, vel_lag_ms=lag)
    gate_hardware(rt, servo, ctrl)
    loop = ControlLoop(MujocoBackend(start="prone", seed=0), ctrl, safety,
                       ScriptOperator([(0.0, dict(goal=goal)), (3.5, dict(end=True))]), soft_start=True, log=True)
    d = loop.run()
    states = {int(x) for x in np.unique(d["state"])}
    outs[tag] = (sorted(states), [m for _, m in ctrl.notes if "보류" in m][:1], dict(ctrl.joint_vel_pad),
                 ctrl.machine.cfg.get("biped_vel_lag_limit_ms"))
    print(f"   {tag}: 상태 코드 {sorted(states)}, 패딩 {outs[tag][2]}, 상한 {outs[tag][3]} ms, {outs[tag][1]}", flush=True)
  res.num("gating", outs)
  hold_only = lambda k: outs[k][0] == [1]  # noqa: E731  (1 = HOLD)
  stands = lambda k: 3 in outs[k][0]  # noqa: E731     (3 = STAND_UP)
  res.check("IMU 미확인 -> 정책 시작 안 함 (HOLD만)", float(hold_only("IMU 미확인, walk")), 1, "==")
  res.check("지연 미측정·40 ms -> biped 보류, walk는 시작", float(hold_only("IMU 확인, 지연 미측정, biped")
                                                         and hold_only("IMU 확인, 지연 40 ms, biped")
                                                         and 2 in outs["IMU 확인, 지연 미측정, walk"][0]), 1, "==")
  res.check("지연 20 ms + biped 패딩 1 (= 40 ms) -> biped 보류", float(hold_only("IMU 확인, 지연 20 ms + biped 패딩 1, biped")), 1, "==")
  res.check("지연 20 ms (<= 기본 상한 20 = 학습) -> biped(일어서기) 시작", float(stands("IMU 확인, 지연 20 ms, biped")), 1, "==")
  res.check("지연 30 ms, sim2sim 측정 없음 (기본 상한 20) -> biped 보류",
            float(hold_only("IMU 확인, 지연 30 ms (측정 파일 없음), biped")), 1, "==")
  res.check("지연 30 ms, 같은 체크포인트 sim2sim 측정 35 ms -> biped 시작",
            float(stands("IMU 확인, 지연 30 ms (같은 체크포인트 측정 35), biped")), 1, "==")
  res.check("지연 30 ms, 다른 체크포인트의 측정 파일 -> 무시 (기본 20) -> 보류",
            float(hold_only("IMU 확인, 지연 30 ms (다른 체크포인트 측정), biped")), 1, "==")
  o = outs["IMU 확인, 지연 6 ms + 전체 auto, biped"]
  res.check("지연 6 ms + 전체 auto: walk·roll·posture 패딩 1, biped 0 (정책별 설정) -> biped 시작",
            float(o[2] == {"walk": 1, "roll": 1, "biped": 0, "posture": 1} and stands("IMU 확인, 지연 6 ms + 전체 auto, biped")),
            1, "==")
  rt = load_config("runtime")
  # auto = 정책 json의 학습 지연 범위에 가장 가깝게 (2026-11-28): 1 스텝 고정 학습(롤링 v2)은 10 ms 미만이면 1,
  # 1~2 스텝 학습(걷기 v4·2족 v3·자세 v2)은 20 ms 미만이면 1. biped는 runtime.yaml 정책별 값(0)이 우선.
  for v, lag, pol, want in ((0, 5.0, "walk", 0), (1, 40.0, "walk", 1), ("auto", 5.0, "walk", 1), ("auto", 9.9, "roll", 1),
                            ("auto", 10.0, "roll", 0), ("auto", 10.0, "walk", 1), ("auto", 19.0, "walk", 1),
                            ("auto", 20.0, "walk", 0), ("auto", 30.0, "posture", 0), ("auto", None, "walk", 0),
                            ("auto", 5.0, "biped", 0)):
    rt["obs"]["joint_vel_pad_steps"] = v
    res.check(f"obs.joint_vel_pad_steps {v!r}, 측정 {lag} ms, {pol} -> {want}", resolve_vel_pad(rt, lag, pol), want, "==")
  try:
    rt["obs"]["joint_vel_pad_steps"] = "atuo"
    resolve_vel_pad(rt, 5.0, "walk")
    bad = 0.0
  except ValueError:
    bad = 1.0
  res.check("obs.joint_vel_pad_steps 오타 ('atuo') -> 오류 (예전: 조용히 0)", bad, 1, "==")
  lim, why = biped_vel_lag_limit(load_config("runtime"), {"biped": load_policy_spec("biped")}, m35)
  res.check("biped 지연 상한 = min(35, 측정 35)", lim, 35.0, "==")
  import shutil
  for dd in (m35, m_other, m0):
    shutil.rmtree(dd, ignore_errors=True)


# ---- 9. P 올리기

def t_soft_start(res: Result) -> None:
  print("[9] 부드러운 시작 P 올리기", flush=True)
  rt = load_config("runtime")
  specs = {n: s.spec for n, s in slots_cached().items()}
  m = ModeMachine(rt["machine"], specs)
  q0 = np.array([0.0, 0.0, 0.3] * 5)
  m.start_hold(0.0, q0, "walk", soft=True)
  lo, hi = int(rt["gains"]["p_low"]), int(rt["gains"]["p_high"])
  ramp = float(rt["machine"]["p_ramp_s"])
  ps = [m.desired_p_gain(t, lo, hi) for t in np.arange(0, ramp + 0.2, 0.02)]
  tg = np.array([m.hold.target(t) for t in np.arange(0, ramp, 0.02)])
  res.check("P 올리는 동안 목표 = 토크 켤 때 잰 자세 (최대 차)", float(np.abs(tg - q0).max()), 0.0, "<=")
  res.check("P 한 루프 최대 증가 (계단 없음)", float(np.max(np.diff(ps))), (hi - lo) / (ramp / 0.02) + 1, "<=")
  res.check("P 올린 뒤 p_high", ps[-1], hi, "==")
  # 올리는 중 목표가 바뀌어 다시 HOLD (roll_prep)
  m2 = ModeMachine(rt["machine"], specs)
  m2.start_hold(0.0, q0, "walk", soft=True)
  p_before = m2.desired_p_gain(0.4, lo, hi)
  m2.start_hold(0.4, q0, "roll", soft=False, reason="목표 바뀜")
  p_after = m2.desired_p_gain(0.4, lo, hi)
  p_next = m2.desired_p_gain(0.42, lo, hi)
  res.check("올리는 중 다시 HOLD: P 연속 (차)", abs(p_after - p_before), 1, "<=")
  res.check("  이어서 올림 (다음 루프 증가 > 0)", p_next - p_after, 0, ">")


# ---- 10. 속도 지연 추정

def t_vel_lag(res: Result) -> None:
  print("[10] 관절 속도 지연 추정 (합성)", flush=True)
  sys.path.insert(0, str(DEPLOY / "tools"))
  from hw_check import estimate_velocity_lag
  rng = np.random.default_rng(0)
  worst = 0.0
  rows = []
  for lag_true in (0.0, 8.0, 15.0, 25.0):
    for f in (1.0, 2.0, 3.0):
      t = np.cumsum(rng.uniform(1.5e-3, 3.0e-3, 1500))
      w = 2 * np.pi * f
      pos = np.round((0.2 * np.sin(w * t) + 0.3) * TICK_PER_RAD) / TICK_PER_RAD
      vel = 0.2 * w * np.cos(w * (t - lag_true * 1e-3)) + rng.normal(0, 0.05, t.shape)
      vel = np.round(vel / 0.0239808) * 0.0239808
      est, gain = estimate_velocity_lag(t, pos, vel, f)
      worst = max(worst, abs(est - lag_true))
      rows.append((lag_true, f, round(est, 2), round(gain, 3)))
  print(f"   (참 지연 ms, Hz, 추정 ms, 진폭비): {rows}", flush=True)
  res.num("vel_lag_synthetic", rows)
  res.check("속도 지연 추정 최대 오차 [ms]", worst, 1.0, "<")


# ---- 11. 시작 레지스터

def _servo_cfg_signs():
  """부호 -1 관절이 섞인 servo.yaml (yaw_2, pitch_2, knee_4)."""
  import copy
  servo = copy.deepcopy(load_config("servo"))
  for n in ("yaw_2", "pitch_2", "knee_4"):
    servo["joints"][n] = [servo["joints"][n][0], -1, servo["joints"][n][2]]
  return servo


def t_registers(res: Result) -> None:
  print("[11] 시작 레지스터 (매 부팅 쓰기 + 다시 읽기, 위치 한계 tick)", flush=True)
  servo = _servo_cfg_signs()
  _, ids = new_world(servo=servo)
  W = fake_dxl.WORLD
  names = SPEC["joint_names"]
  bus = DynamixelBus(dict(servo), names)
  bus.open(configure=False)
  bus.set_torque(True)                                   # 토크 켠 채 시작 (EEPROM 쓰기는 거부되는 상태)
  raw_rej = W.servos[ids[0]].write(11, [3])
  res.check("가짜 서보: 토크 켠 동안 EEPROM 쓰기 거부 (Access Error)", raw_rej, fake_dxl.ERR_ACCESS, "==")
  rep = bus.configure()
  print(f"   1회차: EEPROM 쓰기 {rep['eeprom_written']}, 같음 {rep['eeprom_same']}, RAM {rep['ram_written']}, "
        f"불일치 {rep['mismatch']}", flush=True)
  res.check("configure 뒤 토크 꺼짐", sum(W.torque().values()), 0, "==")
  want = {11: 3, 9: 0, 10: 0, 20: 0, 36: 885, 62: 140, 60: 0, 63: 53, 31: 70, 100: 885, 84: 1000, 82: 0, 80: 0, 90: 0,
          88: 0, 112: 0, 108: 0, 98: 5}
  bad = [(i, a, W.servos[i].reg[a], v) for i in ids for a, v in want.items() if W.servos[i].reg[a] != v]
  res.check("서보 레지스터 = 목록 (모드 3, 지연 0, Drive 0, Homing 0, PWM 885, PWM Slope 140, Startup 0, Shutdown 53, 온도 70, "
            "Goal PWM 885, P/I/D 1000/0/0, FF 0, 프로파일 0, 워치독 5)", len(bad), 0, "==")
  res.num("register_bad", bad[:5])
  lim = servo["position_limits_rad"]
  worst_in, swap_ok = 0.0, True
  for k, n in enumerate(names):
    sv = W.servos[ids[k]]
    lo_t, hi_t = sv.reg[52], sv.reg[48]
    q_ends = sorted(bus.ticks_to_rad(np.where(np.arange(15) == k, t, bus.zero))[k] for t in (lo_t, hi_t))
    lo, hi = lim[n.split("_")[0]]
    worst_in = max(worst_in, q_ends[0] - lo, hi - q_ends[1])     # 안쪽 여유 (tick 1개 = 0.0015 rad 이하여야)
    if q_ends[0] < lo - 1e-9 or q_ends[1] > hi + 1e-9:
      swap_ok = False
  p2 = names.index("pitch_2")
  sv = W.servos[ids[p2]]
  print(f"   pitch_2 (부호 -1, 영점 {servo['joints']['pitch_2'][2]}): Min/Max Position Limit = {sv.reg[52]} / "
        f"{sv.reg[48]} tick -> {bus.ticks_to_rad(np.where(np.arange(15) == p2, sv.reg[52], bus.zero))[p2]:+.4f} / "
        f"{bus.ticks_to_rad(np.where(np.arange(15) == p2, sv.reg[48], bus.zero))[p2]:+.4f} rad "
        f"(학습 범위 {lim['pitch']})", flush=True)
  res.check("위치 한계 tick이 학습 범위 안 (부호 -1 포함)", float(swap_ok), 1, "==")
  res.check("  안쪽 여유 최대 [rad] (tick 반올림만큼)", worst_in, 1.0 / TICK_PER_RAD + 1e-9, "<=")
  res.check("  부호 -1 pitch_2: Min Limit tick = 상한 2.04 rad 쪽",
            float(abs(bus.ticks_to_rad(np.where(np.arange(15) == p2, sv.reg[52], bus.zero))[p2] - 2.04) < 2e-3), 1, "==")
  rep2 = bus.configure()
  res.check("2회차 부팅: EEPROM 다시 안 씀 (쓰기 수명)", rep2["eeprom_written"], 0, "==")
  for sv in W.servos.values():                            # 다른 도구가 Shutdown 0·Homing Offset 300·역방향으로 바꿔 둠
    sv.reg[63], sv.reg[20], sv.reg[10] = 0, 300, 1
  rep3 = bus.configure()
  res.check("Shutdown 0·Homing Offset 300·Drive Mode 1 -> 매 부팅 53·0·0으로 다시 씀 (쓰기 3 x 15)",
            float(rep3["eeprom_written"] == 45 and all(sv.reg[63] == 53 and sv.reg[20] == 0 and sv.reg[10] == 0
                                                      for sv in W.servos.values())), 1, "==")
  res.check("  RAM은 매번 씀 (Goal PWM·P/I/D·FF 2·프로파일 2)", rep2["ram_written"], 15 * 8, "==")
  for sv in W.servos.values():                            # 전원 껐다 켬: RAM 초기값
    sv.reg[84], sv.reg[98], sv.reg[112] = 400, 0, 100
  bus.configure()
  res.check("RAM 초기화 뒤 다시 P 1000·워치독 5·프로파일 0", float(all(sv.reg[84] == 1000 and sv.reg[98] == 5 and sv.reg[112] == 0
                                                             for sv in W.servos.values())), 1, "==")
  orig = fake_dxl.Servo.write
  victim = W.servos[ids[3]]
  victim.write = lambda addr, data, _o=orig, _s=victim: 0 if addr == 84 else _o(_s, addr, data)   # P 쓰기를 무시하는 서보
  victim.reg[84] = 400
  try:
    bus.configure()
    raised = ""
  except IOError as e:
    raised = str(e)
  print(f"   P 쓰기를 무시하는 서보 -> {raised[:90]}", flush=True)
  res.check("다시 읽은 값이 다르면 IOError (시작 안 함)", float("position_p_gain" in raised), 1, "==")
  bus.port.closePort()
  # 영점이 끝에 가까워 한계가 0~4095를 넘으면 configure 거부
  import copy
  bad_servo = copy.deepcopy(load_config("servo"))
  bad_servo["joints"]["yaw_1"] = [bad_servo["joints"]["yaw_1"][0], 1, 300]
  new_world(servo=bad_servo)
  b2 = DynamixelBus(dict(bad_servo), names)
  b2.open(configure=False)
  try:
    b2.configure()
    msg = ""
  except IOError as e:
    msg = str(e)
  res.check("영점 300 tick (yaw 범위가 0 아래로) -> configure 거부", float("yaw_1" in msg), 1, "==")
  b2.port.closePort()


# ---- 12. 빠른 읽기 124~135

def t_fast_read(res: Result) -> None:
  print("[12] 빠른 읽기 124~135 (Fast Sync Read / 보통 Sync Read)", flush=True)
  servo = _servo_cfg_signs()
  names = SPEC["joint_names"]
  out = {}
  for tag, fw in (("v46", 46), ("v45 하나", None)):
    _, ids = new_world(servo=servo, firmware=fw if fw else {**{i: 46 for i in range(1, 16)}, 9: 45})
    W = fake_dxl.WORLD
    W.tau = 1e9                                           # 위치를 고정 (값 배치 확인)
    bus = DynamixelBus(dict(servo), names)
    bus.open(configure=True)
    k = names.index("pitch_2")                            # 부호 -1
    sv = W.servos[ids[k]]
    sv.pos = servo["joints"]["pitch_2"][2] + 100.0
    sv.reg[116] = int(sv.pos + 50)                        # 오차 50 tick -> PWM = 1000/256 x 50 = 195
    sv.reg[64] = 1
    r = bus.read_fast()
    q, dq, cur, pwm = r
    out[tag] = dict(fast=bus.fast_mode, timeout=bus._fast.timeout, q=q[k], pwm=pwm[k], info=bus.fast_info)
    print(f"   {tag}: {bus.fast_info} | pitch_2 q {q[k]:+.4f} rad, PWM {pwm[k]:+.0f}, 전류 {cur[k]:+.3f} A", flush=True)
    t_ok = []
    for _ in range(10):
      t0 = time.perf_counter()
      bus.read_fast()
      t_ok.append((time.perf_counter() - t0) * 1e3)
    W.drop_fast[ids[6]] = 1
    t0 = time.perf_counter()
    miss = bus.read_fast()
    out[tag].update(ok_ms=float(np.median(t_ok)), miss_ms=(time.perf_counter() - t0) * 1e3, miss_none=miss is None)
    bus.port.closePort()
  res.num("fast_read", out)
  res.check("펌웨어 v46 -> Fast Sync Read", float(out["v46"]["fast"]), 1, "==")
  res.check("v45 서보 하나 -> 보통 Sync Read (auto)", float(not out["v45 하나"]["fast"]), 1, "==")
  res.check("Fast 시간 초과 = (8 + 15 x 16) byte x 0.01 ms + 4 ms", out["v46"]["timeout"], 6.48 + 1e-6, "<=")
  res.check("보통 시간 초과 = 15 x 23 byte x 0.01 ms + 4 ms", abs(out["v45 하나"]["timeout"] - 7.45), 1e-6, "<=")
  for tag in out:
    res.check(f"{tag}: 위치 (부호 -1) = -100 tick", abs(out[tag]["q"] + 100 / TICK_PER_RAD), 1e-9, "<=")
    res.check(f"{tag}: PWM (부호 -1) = -round(1000/256 x 50)", out[tag]["pwm"], -195, "==")
    res.check(f"{tag}: 패킷 빠짐 -> 실패 보고", float(out[tag]["miss_none"]), 1, "==")
    res.check(f"{tag}: 패킷 빠짐 비용 [ms]", out[tag]["miss_ms"], 9.0, "<")
  res.check("정상 읽기 Fast < 보통 (전송 바이트 248 vs 345)", out["v46"]["ok_ms"] - out["v45 하나"]["ok_ms"], 0.0, "<")


# ---- 13. Goal tick 자르기

def t_goal_clip(res: Result) -> None:
  print("[13] Goal tick을 서보 위치 한계로 자르기", flush=True)
  servo = load_config("servo")
  _, ids = new_world(servo=servo)
  W = fake_dxl.WORLD
  names = SPEC["joint_names"]
  bus = DynamixelBus(dict(servo), names)
  bus.open(configure=True)
  q = WALK_POSE.copy()
  q[0] = 1.30                                              # yaw_1: 학습 범위 1.24 밖, URDF 1.2915도 밖
  q[1] = -2.5
  bus.write_goal(q)
  g0, g1 = W.servos[ids[0]].reg[116], W.servos[ids[1]].reg[116]
  hi0 = W.servos[ids[0]].reg[48]
  lo1 = W.servos[ids[1]].reg[52]
  res.check("범위 밖 목표 -> Max Position Limit tick으로 잘려 받아들여짐 (yaw_1)", g0, hi0, "==")
  res.check("범위 밖 목표 -> Min Position Limit tick (pitch_1)", g1, lo1, "==")
  raw = bus._dxl.GroupSyncWrite(bus.port, bus.packet, 116, 4)
  raw.addParam(ids[0], list(int(hi0 + 40).to_bytes(4, "little")))
  before = W.servos[ids[0]].rejected
  raw.txPacket()
  res.check("가짜 서보: 자르지 않은 범위 밖 Goal은 조용히 버려짐 (런타임 자르기가 필요한 이유)",
            W.servos[ids[0]].rejected - before, 1, "==")
  bus.port.closePort()


# ---- 14. PWM 부하 감시 (합성)

def t_load_synthetic(res: Result) -> None:
  print("[14] PWM 부하 감시 (합성 자료)", flush=True)
  from unistar_runtime.servo_load import ServoLoadMonitor, phase_current
  rt = load_config("runtime")
  lc = rt["safety"]["load"]
  kt, ke, r = lc["kt"], lc["ke"], lc["resistance"]

  def pwm_for(tau, omega=0.0, vin=5.0):
    return (tau / kt * r + ke * omega) / vin * 885.0

  def run(tau, seconds, omega=0.0, joint=4):
    sm = SafetyMonitor(rt["safety"])
    firsts = {}
    q = WALK_POSE.copy()
    for k in range(int(seconds / 0.02)):
      t = k * 0.02
      q = q + np.where(np.arange(15) == joint, omega * 0.02, 0.0)
      pwm = np.zeros(15)
      pwm[joint] = round(pwm_for(tau, omega))
      s = SensorState(t=t, joint_pos=q.copy(), joint_vel=np.zeros(15), gravity_b=np.array([0, 0, -1.0]),
                      gyro_b=np.zeros(3), pwm=pwm, current=np.full(15, 3.0), voltage=np.full(15, 5.0))
      sm.check_sensors(s, True)
      for tw, msg in sm.pop_warnings():
        key = ("rms" if "RMS" in msg else "high" if "연속" in msg else
                                               "limit" if "역구동" in msg else "other")
        firsts.setdefault(key, tw)
    return sm, firsts

  sm, f = run(0.30, 12.0)
  print(f"   정적 0.30 N·m 12 s: 경고 처음 시각 {f}, RMS {sm.load.rms[4]:.3f}, 고장 {sm.fault}", flush=True)
  res.check("정적 0.30 N·m: 10 s 창이 찬 뒤 RMS 경고 [s]", f.get("rms", 99.0), 10.1, "<=")
  res.check("  10 s 전에는 RMS 경고 없음 [s]", f.get("rms", 0.0), 9.9, ">=")
  res.check("  |τ| 0.4 미만 -> 지속 고토크 경고 없음", float("high" not in f), 1, "==")
  res.check("  추정 RMS = 0.30 (PWM 정수 양자화 안)", abs(sm.load.rms[4] - 0.30), 2e-3, "<=")
  res.check("  Present Current 3 A만으로는 고장 아님", float(sm.fault is None), 1, "==")
  sm, f = run(0.45, 4.0)
  print(f"   정적 0.45 N·m 4 s: 경고 처음 시각 {f}", flush=True)
  res.check("0.45 N·m: 2 s 뒤 지속 고토크 경고 [s]", abs(f.get("high", 99.0) - 2.02), 0.03, "<=")
  i_brake = float(phase_current(885, 5.0, -5.0, ke, r))
  sm, f = run(kt * i_brake, 1.0, omega=-5.0)
  print(f"   역구동 제동 (PWM +885, ω -5 rad/s): τ {kt * i_brake:.3f} N·m, 경고 {f}, 초과 스텝 "
        f"{int(sm.load.over_limit_steps[4])}, 최고 {sm.load.tau_peak[4]:.3f}", flush=True)
  res.check("역구동 제동 -> 0.52 초과 기록·경고", float("limit" in f and sm.load.over_limit_steps[4] > 40), 1, "==")
  sm, f = run(0.0, 4.0, omega=3.0)
  res.check("무부하 이동 (V = Ke ω) -> 경고 없음", len(f), 0, "==")
  res.check("  추정 토크 ≈ 0 [N·m]", abs(float(sm.load.tau[4])), 3e-3, "<=")
  # 온도
  for temp, want in ((59.0, None), (61.0, "warn"), (65.0, "fault")):
    sm = SafetyMonitor(rt["safety"])
    s = SensorState(t=0.0, joint_pos=WALK_POSE, joint_vel=np.zeros(15), gravity_b=np.array([0, 0, -1.0]),
                    gyro_b=np.zeros(3), temperature=np.where(np.arange(15) == 3, temp, 35.0))
    fault = sm.check_sensors(s, True)
    w = sm.pop_warnings()
    got = "fault" if fault else ("warn" if w else None)
    res.check(f"온도 {temp:.0f} °C -> {want}", float(got == want), 1, "==")
  # 1차 열 모델 (기록용): 일정 손실 P에서 ΔT -> P·R_th·(1 - exp(-t/τ))
  m = ServoLoadMonitor(lc, dt=0.02)
  pwm = np.zeros(15)
  pwm[0] = pwm_for(0.30)
  for k in range(int(240 / 0.02)):
    m.update(k * 0.02, pwm, WALK_POSE)
  p_cu = float(m.p_cu[0])
  want = p_cu * lc["thermal_r_k_per_w"] * (1 - math.exp(-240 / lc["thermal_tau_s"]))
  res.check("1차 열 모델 ΔT (240 s) vs 해석해 [K]", abs(float(m.d_temp[0]) - want), 0.05, "<=")
  res.num("load_synthetic", dict(i_brake=i_brake, p_cu_0p3=p_cu, d_temp_240=float(m.d_temp[0])))


# ---- 15. PWM 부하 감시 (sim2sim 백엔드)

def t_load_sim(res: Result) -> None:
  print("[15] PWM 부하 감시 vs sim2sim 모터 토크", flush=True)
  from sim2sim.backend import MujocoBackend
  from unistar_runtime.servo_load import ServoLoadMonitor, phase_current
  rt = load_config("runtime")
  lc = rt["safety"]["load"]
  b = MujocoBackend(start="prone", seed=3, vel_delay_steps=4)
  b.open()
  b.set_p_gain(1000)
  b.set_torque(True)
  mon = ServoLoadMonitor(lc, dt=0.02)
  e_true_w, e_mon, tau_t, tau_e = [], [], [], []
  q0 = np.array([0.0, 0.3, 1.27] * 5)
  for k in range(250):
    t = k * 0.02
    s = b.read()
    est_w = lc["kt"] * phase_current(s.pwm, 5.0, b.data.qvel[b.vadr], lc["ke"], lc["resistance"])
    mon.update(s.t, s.pwm, s.joint_pos, s.joint_vel, s.voltage)
    if k > 5:
      e_true_w.append(np.abs(est_w - s.truth["torque_em"]).max())
      e_mon.append(np.abs(mon.tau - s.truth["torque_em"]))
      tau_t.append(s.truth["torque_em"])
      tau_e.append(mon.tau.copy())
    goal = q0 + 0.25 * np.sin(2 * np.pi * 1.5 * t + np.arange(15))
    b.write_goal(goal)
    b.advance()
  b.close()
  tau_t, tau_e = np.asarray(tau_t), np.asarray(tau_e)
  rms_t, rms_e = np.sqrt((tau_t ** 2).mean(0)), np.sqrt((tau_e ** 2).mean(0))
  e_mon = np.asarray(e_mon)
  print(f"   같은 ω(참값)로: 최대 오차 {max(e_true_w):.4f} N·m (PWM 정수 양자화) | 위치 차분 ω 감시: 오차 중앙 "
        f"{np.median(e_mon):.4f}, 95% {np.percentile(e_mon, 95):.4f} N·m | RMS 토크 참값 최대 {rms_t.max():.3f}, "
        f"추정 {rms_e.max():.3f}, 관절별 RMS 차 최대 {np.abs(rms_t - rms_e).max():.4f} N·m", flush=True)
  res.num("load_sim", dict(err_same_omega=float(max(e_true_w)), err_fd_median=float(np.median(e_mon)),
                           err_fd_p95=float(np.percentile(e_mon, 95)), rms_true_max=float(rms_t.max()),
                           rms_est_max=float(rms_e.max()), rms_diff_max=float(np.abs(rms_t - rms_e).max())))
  res.check("PWM 추정 토크 = 모터 토크 (같은 ω, PWM 정수 양자화 0.5/885 x 5 V / R x Kt 안)", max(e_true_w), 1e-3, "<=")
  res.check("관절별 RMS 토크 (위치 차분 ω) 차 [N·m]", float(np.abs(rms_t - rms_e).max()), 0.02, "<=")


# ---- 16. hw_check 시험대 도구 (가짜 버스)

def t_hw_tools(res: Result) -> None:
  print("[16] hw_check 도구 (regs·commtime·thermal·backlash, 가짜 버스)", flush=True)
  import contextlib
  sys.path.insert(0, str(DEPLOY / "tools"))
  import hw_check
  outs = {}
  for cmd, argv, setup in (
      ("regs", ["regs"], None),
      ("commtime", ["commtime", "--n", "20"], None),
      ("thermal", ["thermal", "pitch_1", "--offset", "0", "--seconds", "8", "--rate", "25", "--print-every", "2",
                   "--out", str(Path(os.environ.get("TMPDIR", "/tmp")) / "unistar_thermal_test.npz")],
       lambda W, ids: (setattr(W, "heat_speed", 40.0), setattr(W.servos[ids[1]], "sag", 200.0))),
      ("backlash", ["backlash", "knee_1", "--amp", "0.03", "--cycles", "2", "--dwell", "0.25"], None),
      ("cmd_delay", ["cmd_delay", "pitch_1", "--n", "6", "--dwell", "0.1"], None),
      ("thermal_fail", ["thermal", "pitch_1", "--offset", "0", "--seconds", "5", "--rate", "25", "--max-fail", "5"], None),
      ("pgain_outside", ["pgain", "yaw_1"],
       lambda W, ids: setattr(W.servos[ids[0]], "pos", 2048 + 1.27 * TICK_PER_RAD))):
    _, ids = new_world()
    if setup:
      setup(fake_dxl.WORLD, ids)
    buf = io.StringIO()
    orig_on = hw_check._one_servo_on
    if cmd == "thermal_fail":                      # 토크를 켠 뒤 시험 서보가 응답을 멈춤 (선 빠짐 흉내)
      def on_then_drop(bus, k, p, **kw):
        q = orig_on(bus, k, p, **kw)
        fake_dxl.WORLD.drop[bus.ids[k]] = 10 ** 6
        return q
      hw_check._one_servo_on = on_then_drop
    try:
      with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
        hw_check.main(argv)
      err = ""
    except Exception as e:  # noqa: BLE001
      err = f"{type(e).__name__}: {e}"
    except SystemExit as e:
      err = f"SystemExit: {e}"
    finally:
      hw_check._one_servo_on = orig_on
    txt = buf.getvalue()
    outs[cmd] = (err, txt.strip().splitlines()[-2:] if txt else [])
    print(f"   {cmd}: {'오류 ' + err if err else 'ok'} | {outs[cmd][1]}", flush=True)
    if cmd == "pgain_outside":
      res.check("hw_check pgain: 쉬는 관절이 서보 위치 한계 밖 -> 토크 켜지 않고 멈춤",
                float("한계" in err and sum(fake_dxl.WORLD.torque().values()) == 0), 1, "==")
      continue
    res.check(f"hw_check {cmd} 실행 (가짜 버스)", float(err == ""), 1, "==")
    if cmd == "thermal_fail" and not err:
      res.check("  thermal: 시험 서보 읽기 계속 실패 -> 토크 끄고 멈춤 (온도 감시 불가)",
                float("연속 실패" in txt and sum(fake_dxl.WORLD.torque().values()) == 0), 1, "==")
    if cmd == "cmd_delay" and not err:
      line = [ln for ln in txt.splitlines() if ln.startswith("전체 지연")]
      res.check("  cmd_delay: 전체 지연 (센서 표본 -> Goal 반영) 줄 출력", float(bool(line)), 1, "==")
    if cmd == "thermal" and not err:
      d = np.load(Path(os.environ.get("TMPDIR", "/tmp")) / "unistar_thermal_test.npz")
      tau = float(np.median(d["tau_est"][len(d["tau_est"]) // 2:]))
      want = 0.3706 * (round(1000 / 256 * 200) / 885 * 5.0) / 3.452
      res.check("  thermal: 정적 부하 PWM 추정 토크 = 가짜 서보 (P/256 x 200 tick)", abs(tau - want), 0.01, "<=")
      res.check("  thermal: 온도 상승 기록 [°C]", float(d["temp"][-1] - d["temp"][0]), 5.0, ">=")
      res.check("  thermal: 모든 토크 끔", sum(fake_dxl.WORLD.torque().values()), 0, "==")
    if cmd == "backlash" and not err:
      band = [ln for ln in txt.splitlines() if ln.startswith("데드 밴드")]
      res.check("  backlash: 데드 밴드 줄 출력 (가짜 서보는 백래시 없음)", float(bool(band)), 1, "==")
  res.num("hw_tools", outs)


# ---- 17. 서보 리셋(전원 순간 끊김)·토크 켬 확인

def t_servo_reset(res: Result) -> None:
  print("[17] 서보 리셋 감지 (전원 순간 끊김 -> RAM 초기값), 토크 켬 확인", flush=True)
  seen = {}

  def glitch(ctrl, t):
    seen["t_glitch"] = t
    fake_dxl.WORLD.power_glitch([fake_dxl.WORLD_IDS[4]])

  def look(ctrl, t):
    seen["state"] = ctrl.state
  servo, ids = new_world()
  fake_dxl.WORLD_IDS = ids
  d, loop, ctrl, inj, b = run_hw_loop([(2.0, glitch), (2.6, look)], 2.8)
  safes = [(tt, m) for tt, m in ctrl.notes if m.startswith("-> safe")]
  t_det = (safes[0][0] - float(inj.t0) - seen["t_glitch"]) if safes else float("nan")
  print(f"   서보 하나 리셋 (2.0 s) -> {safes[:1]}, 감지까지 {t_det:.2f} s", flush=True)
  res.check("서보 하나 리셋 -> SAFE (Torque Enable 0 / 워치독 0 != 5)", float(seen.get("state") == State.SAFE
                                                                        and bool(safes)), 1, "==")
  res.check("  감지 시간 [s] (느린 읽기 주기 0.2 s)", t_det, 0.5, "<=")
  # 워치독 값만 다름 (토크는 켜져 있음): 안전 감시
  sm = SafetyMonitor(load_config("runtime")["safety"])
  s = SensorState(t=0.0, joint_pos=WALK_POSE, joint_vel=np.zeros(15), gravity_b=np.array([0, 0, -1.0]),
                  gyro_b=np.zeros(3), watchdog=np.array([5] * 14 + [0]), watchdog_expected=5)
  res.check("워치독 0 (설정 5, 토크 켬) -> 고장", float(sm.check_sensors(s, True) is not None), 1, "==")
  sm = SafetyMonitor(load_config("runtime")["safety"])
  res.check("  토크 끔이면 고장 아님", float(sm.check_sensors(s, False) is None), 1, "==")
  # 켜지지 않는 서보 (Hardware Error 흉내): torque_on 실패 -> 루프가 쓰기 실패로 SAFE
  servo, ids = new_world()
  fake_dxl.WORLD.ignore_torque_on[ids[2]] = 10 ** 6
  b2, rt2 = hw_backend(servo)
  b2.open()
  ok = b2.torque_on(b2.read().joint_pos, 150)
  on = sum(fake_dxl.WORLD.torque().values())
  b2.close()
  res.check("켜지지 않는 서보 하나 -> torque_on False (예전: 송신 성공이면 True)", float(not ok), 1, "==")
  print(f"   켜지지 않는 서보: torque_on {ok}, 끝난 뒤 켜진 서보 {on}", flush=True)


# ---- 18. 서보 위치 한계 확인·P 두 곳 (실기 시작 거부)

def t_start_refusal(res: Result) -> None:
  print("[18] 실기 시작 거부: 서보 위치 한계 != json target_clip, P 두 곳 불일치", flush=True)
  import copy
  from unistar_runtime import loop as L
  servo = load_config("servo")
  specs = {n: load_policy_spec(n) for n in ("walk", "roll", "biped", "posture")}
  res.check("같은 한계 -> 문제 없음", len(L.check_servo_limits(servo, specs)), 0, "==")
  bad = copy.deepcopy(servo)
  bad["position_limits_rad"]["yaw"] = [-1.2915, 1.2915]          # URDF 한계 (예전 '바깥 +0.02' 같은 실수)
  out = L.check_servo_limits(bad, specs)
  res.check("yaw 한계를 URDF로 -> 4 정책 모두 불일치", len(out), 4, "==")
  sp2 = {"walk": dict(specs["walk"], action=dict(specs["walk"]["action"], target_clip=None))}
  res.check("json에 target_clip 없음 (예전 체크포인트) -> 거부", float(any("target_clip 없음" in m for m in
                                                                       L.check_servo_limits(servo, sp2))), 1, "==")
  orig = L.load_config
  msgs = {}
  for tag, mod in (("한계 불일치", lambda s, r: s["position_limits_rad"].update(yaw=[-1.2915, 1.2915])),
                   ("P 불일치", lambda s, r: s["registers"].update(position_p_gain=500))):
    def fake_load(name, tag=tag, mod=mod):
      c = copy.deepcopy(orig(name))
      if name == "servo":
        mod(c, None)
      return c
    L.load_config = fake_load
    new_world()
    try:
      L.main(["--backend", "hw", "--scenario", "standup", "--seconds", "1", "--quiet"])
      msgs[tag] = ""
    except SystemExit as e:
      msgs[tag] = str(e)
    finally:
      L.load_config = orig
  print(f"   main --backend hw: {msgs}", flush=True)
  res.check("main --backend hw: 서보 위치 한계 불일치 -> SystemExit", float("위치 한계" in msgs["한계 불일치"]), 1, "==")
  res.check("main --backend hw: servo.yaml P 500 != runtime p_high 1000 -> SystemExit", float("P 게인" in msgs["P 불일치"]),
            1, "==")


# ---- 19. 공장 초기값 서보 첫 부팅 (RDT 250), Fast Sync Read 펌웨어 확인

def t_factory_boot(res: Result) -> None:
  print("[19] 공장 초기값 서보 첫 부팅 (Return Delay Time 250 = 500 µs)", flush=True)
  servo, ids = new_world()
  fake_dxl.WORLD.factory_reset(ids)
  names = SPEC["joint_names"]
  bus = DynamixelBus(dict(servo), names)
  bus.open(configure=False)
  t0 = time.perf_counter()
  r = bus.read_fast()
  ms = (time.perf_counter() - t0) * 1e3
  print(f"   설정 전 (RDT 250): 빠른 읽기 {'성공' if r is not None else '실패'} {ms:.1f} ms, 시간 초과 {bus._fast.timeout:.2f} ms, "
        f"{bus.fast_info}", flush=True)
  res.check("설정 전 (hw_check scan처럼 configure 없이): RDT를 넣은 시간 초과로 읽기 성공", float(r is not None), 1, "==")
  bus.port.closePort()
  fake_dxl.WORLD.factory_reset(ids)
  bus = DynamixelBus(dict(servo), names)
  bus.open(configure=True)
  print(f"   설정 뒤: {bus.fast_info}", flush=True)
  res.check("configure 뒤 Fast Sync Read 시험 (RDT 0) -> Fast 사용 (예전: 시험이 먼저라 보통으로 떨어짐)", float(bus.fast_mode), 1, "==")
  res.check("  RDT 0으로 바뀜", bus.rdt_us, 0.0, "==")
  bus.port.closePort()
  servo2 = dict(servo, read=dict(servo["read"], fast_sync_read=True))
  new_world(servo=servo2, firmware={**{i: 46 for i in ids}, ids[5]: 45})
  b3 = DynamixelBus(servo2, names)
  try:
    b3.open(configure=True)
    msg = ""
  except IOError as e:
    msg = str(e)
  res.check("fast_sync_read: true + 펌웨어 v45 서보 -> 열 때 분명한 오류", float("v46 미만" in msg), 1, "==")
  # 영점 보정: 역방향·Homing Offset이 남은 서보에서도 맞춘 뒤 읽는다
  import contextlib
  sys.path.insert(0, str(DEPLOY / "tools"))
  import hw_check
  servo, ids = new_world()
  W = fake_dxl.WORLD
  W.servos[ids[1]].reg[10] = 1          # pitch_1 Drive Mode 역방향
  W.servos[ids[4]].reg[20] = 300        # pitch_2 Homing Offset 300
  buf = io.StringIO()
  with contextlib.redirect_stdout(buf):
    hw_check.main(["zero", "--pose", "walk"])
  zeros = {}
  for ln in buf.getvalue().splitlines():
    ln = ln.strip()
    if ln.split(":")[0] in names and "[" in ln:
      zeros[ln.split(":")[0]] = int(ln.split("[")[1].split("]")[0].split(",")[2])
  err = max(abs(z - servo["joints"][n][2]) for n, z in zeros.items()) if zeros else 99
  print(f"   zero (역방향 pitch_1, Homing 300 pitch_2): 영점 최대 오차 {err} tick, Drive/Homing 뒤 "
        f"{W.servos[ids[1]].reg[10]}/{W.servos[ids[4]].reg[20]}", flush=True)
  res.check("hw_check zero: 읽기 전에 Drive Mode 0·Homing Offset 0으로 맞춤 -> 영점 오차 [tick]", err, 1, "<=")


# ---- 20. 느린 읽기 나이, 전압 판정, 멈춤 고장, 위치 차분 과속, IMU 나이

def t_monitors(res: Result) -> None:
  print("[20] 안전 감시: 느린 읽기 나이·전압·멈춤·위치 차분 과속·IMU 나이", flush=True)
  rt = load_config("runtime")
  base = dict(joint_pos=WALK_POSE, joint_vel=np.zeros(15), gravity_b=np.array([0, 0, -1.0]), gyro_b=np.zeros(3))

  def run(states, torque_on=True):
    sm = SafetyMonitor(rt["safety"])
    first = {}
    for s in states:
      f = sm.check_sensors(s, torque_on)
      for _, msg in sm.pop_warnings():
        first.setdefault("warn", s.t)
      if f and "fault" not in first:
        first["fault"] = s.t
        first["msg"] = f
    return first
  # 느린 읽기
  f = run([SensorState(t=0.0, slow_age={"volt_temp": 1.2, "hw_error": 0.1, "watchdog": 0.1}, **base)])
  res.check("느린 묶음 1.2 s 못 읽음 (토크 켬) -> 고장", float("fault" in f), 1, "==")
  f = run([SensorState(t=0.0, slow_age={"volt_temp": 0.5}, **base)])
  res.check("  0.5 s -> 고장 아님", float("fault" not in f), 1, "==")
  def drop_slow(ctrl, t):
    fake_dxl.WORLD.drop_addr[144] = 10 ** 6         # 전압·온도 묶음(144~146) Sync Read가 계속 시간 초과
  d, loop, ctrl, inj, b = run_hw_loop([(0.5, drop_slow)], 2.5)
  safes = [m for _, m in ctrl.notes if m.startswith("-> safe")]
  res.check("실기 루프: 전압·온도 묶음이 계속 실패 -> SAFE ('volt_temp')", float(any("volt_temp" in m for m in safes)), 1, "==")
  print(f"   전압·온도 읽기 계속 실패: {safes[:1]}", flush=True)
  # 전압
  v = lambda t, x: SensorState(t=t, voltage=np.where(np.arange(15) == 3, x, 5.0), **base)  # noqa: E731
  f = run([v(0.0, 4.5), v(0.2, 5.0)])
  res.check("4.5 V 한 번 -> 경고만", float("warn" in f and "fault" not in f), 1, "==")
  f = run([v(0.2 * k, 4.5) for k in range(7)])
  res.check("4.5 V 1.2 s 이어짐 -> 고장 [s]", f.get("fault", 99.0), 1.0, "==")
  f = run([v(0.0, 4.2)])
  res.check("4.2 V (< 4.3) -> 바로 고장", f.get("fault", 99.0), 0.0, "==")
  f = run([v(0.0, 5.3), v(0.2, 5.0)])
  res.check("5.3 V 한 번 (제동 전압 튐) -> 경고만", float("warn" in f and "fault" not in f), 1, "==")
  f = run([v(0.2 * k, 5.3) for k in range(7)])
  res.check("5.3 V 이어짐 (학습 DR 4.6~5.1 V 밖 전원) -> 고장", float("fault" in f), 1, "==")
  # 멈춤 (검토 재현: PWM 885, 4.8 V, 40 °C)
  st = []
  for k in range(int(6.0 / 0.02)):
    pwm = np.zeros(15)
    pwm[4] = 885
    st.append(SensorState(t=k * 0.02, pwm=pwm, voltage=np.full(15, 4.8) if k % 10 == 0 else None,
                          temperature=np.full(15, 40.0) if k % 10 == 0 else None, **base))
  f = run(st)
  print(f"   PWM 885 멈춤 (4.8 V, 40 °C): 고장 {f.get('fault')} s, {f.get('msg')}", flush=True)
  res.check("PWM 100% 멈춤 (4.8 V, |τ| 0.515) -> 3 s 뒤 고장 [s] (예전: 120 s에도 고장 없음)", abs(f.get("fault", 99.0) - 3.0),
            0.05, "<=")
  # 위치 차분 과속
  fd = lambda t, x: SensorState(t=t, joint_vel_fd=np.where(np.arange(15) == 2, x, 0.0), **base)  # noqa: E731
  f = run([fd(0.02 * k, 11.0) for k in range(4)])
  res.check("위치 차분 11 rad/s 3 스텝 (Present Velocity 0) -> 고장", float("fault" in f), 1, "==")
  f = run([fd(0.0, 13.0), fd(0.02, -13.0), fd(0.04, 0.0)])
  res.check("위치 값 한 번 튐 (+13, -13) -> 경고만", float("warn" in f and "fault" not in f), 1, "==")
  # IMU 나이
  ia = lambda t, a: SensorState(t=t, imu_age=a, **base)  # noqa: E731
  f = run([ia(0.02 * k, 0.03) for k in range(5)])
  res.check("IMU 나이 30 ms x 5 스텝 -> 경고", float("warn" in f and "fault" not in f), 1, "==")
  f = run([ia(0.02 * k, 0.03) for k in range(4)])
  res.check("  x 4 스텝 -> 경고 없음", float("warn" not in f), 1, "==")
  f = run([ia(0.0, 0.11)])
  res.check("IMU 나이 110 ms -> 고장", float("fault" in f), 1, "==")


# ---- 21. 로그 (청크로 디스크에), 메모리

def t_log(res: Result) -> None:
  print("[21] --log: float32 청크를 디스크에 쓰고 끝에 하나로", flush=True)
  import tempfile
  import tracemalloc
  from sim2sim.backend import MujocoBackend
  tmp = Path(tempfile.mkdtemp(prefix="unistar_log_"))
  out = {}
  for mode in ("memory", "disk"):
    rt = load_config("runtime")
    sm = SafetyMonitor(rt["safety"])
    ctrl = build_controller(MODELS_DIR, rt, sm, 0, verbose=False)
    path = tmp / "run.npz" if mode == "disk" else None
    loop = ControlLoop(MujocoBackend(start="prone", seed=0), ctrl, sm,
                       ScriptOperator([(0.0, dict(goal="walk")), (12.0, dict(end=True))]), soft_start=True,
                       log=(mode == "memory"), log_path=path, log_chunk_steps=100)
    tracemalloc.start()
    d = loop.run()
    cur, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    out[mode] = dict(steps=loop.steplog.n, kept_bytes=cur, peak_bytes=peak)
    if mode == "disk":
      z = np.load(d["log_path"].item())
      n = loop.steplog.n
      ok = (len(z["t"]) == n and z["q"].shape == (n, 15) and z["q"].dtype == np.float32 and z["imu_age"].shape == (n,)
            and z["timing_row"].shape == (n, 7) and np.all(np.diff(z["t"]) > 0) and not (tmp / "run.npz.parts").exists())
      out[mode]["file_bytes"] = (tmp / "run.npz").stat().st_size
      res.check("로그 파일: 스텝 수·모양·float32·시간 순서, 청크 폴더 지움", float(ok), 1, "==")
  per = {k: v["kept_bytes"] / max(v["steps"], 1) for k, v in out.items()}
  print(f"   스텝 {out['disk']['steps']}: 메모리에 남은 기록 메모리 모드 {per['memory']:.0f} B/스텝, 디스크 모드 {per['disk']:.0f} B/스텝 "
        f"(청크 100), 파일 {out['disk']['file_bytes'] / out['disk']['steps']:.0f} B/스텝 (압축)", flush=True)
  res.num("log_memory", out)
  res.check("디스크 모드 메모리 / 메모리 모드 (끝에 남은 양)", out["disk"]["kept_bytes"] / max(out["memory"]["kept_bytes"], 1), 0.5, "<")
  import shutil
  shutil.rmtree(tmp, ignore_errors=True)


def main(argv=None) -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--json", default=None)
  ap.add_argument("--only", nargs="*", default=None)
  args = ap.parse_args(argv)
  res = Result("f_runtime_safety")
  tests = {"torque": t_torque_off, "signals": t_signals, "comm": t_comm, "watchdog": t_watchdog,
           "teleop": t_teleop, "imu": t_imu, "gating": t_gating, "soft": t_soft_start, "vel_lag": t_vel_lag,
           "registers": t_registers, "fast_read": t_fast_read, "goal_clip": t_goal_clip,
           "load_synthetic": t_load_synthetic, "load_sim": t_load_sim, "hw_tools": t_hw_tools,
           "servo_reset": t_servo_reset, "start_refusal": t_start_refusal, "factory_boot": t_factory_boot,
           "monitors": t_monitors, "log": t_log}
  for k, fn in tests.items():
    if args.only and k not in args.only:
      continue
    fn(res)
  return res.finish(args.json)


if __name__ == "__main__":
  sys.exit(main())
