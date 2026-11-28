"""하드웨어 점검 (Open Duck Mini scripts/check_motors.py 방식, Pi에서 실행). 로봇은 바닥에 엎드려 두거나 들고 한다.

  python3 deploy/tools/hw_check.py scan               # 15개 ID 응답, 지금 관절각, 온도·전압·오류 (토크 안 켬).
                                                      #  먼저 위치 관련 EEPROM(모드 3·Drive Mode 0·Homing Offset 0·RDT 0)을 맞춤
  python3 deploy/tools/hw_check.py zero [--pose walk]  # 토크 끔. 관절을 0 자세(또는 WALK_POSE 지그)로 맞춘 뒤 실행
                                                      #  -> servo.yaml joints 칸에 넣을 [ID, 부호, 영점 tick] 출력. 읽기 전에
                                                      #  런타임이 매 부팅 쓰는 Operating Mode·Drive Mode·Homing Offset으로 맞춘다
                                                      #  (예전 설정 아래 잰 영점은 부팅 뒤 조용히 틀린다)
  python3 deploy/tools/hw_check.py wiggle [yaw_1 ...]  # 하나씩: 낮은 P로 토크 켬 -> +0.1 rad -> 원위치 -> 토크 끔
                                                      #  (부호 확인: yaw는 위에서 반시계, pitch·knee는 다리가 아래로 가야 +)
  python3 deploy/tools/hw_check.py pgain yaw_1         # P 나눗셈 확인 (SPEC 10.2): P 1000으로 위치 유지, 손으로 밀면
                                                      #  Present PWM / 위치 오차[tick] 출력. ≈3.9 -> 256 (학습 모델), ≈7.8 -> 128
  python3 deploy/tools/hw_check.py imu                 # g_b(쿼터니언), -가속도 방향, 둘 사이 각, 자이로 (SPEC 9.1)
  python3 deploy/tools/hw_check.py imu --tilt          # 안내 시험: 수평 / +x_b 아래 / +y_b 아래 (두 방향) -> 부호·가속도계 일치
                                                      #  통과하면 runtime.yaml imu.verified: true (아니면 실기 정책 시작 보류)
  python3 deploy/tools/hw_check.py vel_lag pitch_1     # Present Velocity 지연: 사인 흔들기(1·2·3 Hz) 동안 위치·속도를 최대한 빨리
                                                      #  읽어 위치 미분과 위상 비교 -> servo.yaml velocity_lag_ms,
                                                      #  권장 runtime.yaml obs.joint_vel_pad_steps (정책별 학습 지연 범위에 맞춤:
                                                      #  1~2 스텝 학습은 < 20 ms면 1, 1 스텝 고정 학습은 < 10 ms면 1)
  python3 deploy/tools/hw_check.py commtime            # 빠른 읽기(124~135) 시간 (Fast / 보통 Sync Read), 응답 없는 ID 하나가
                                                      #  섞였을 때 시간 초과 비용 (< ~8 ms여야)
  python3 deploy/tools/hw_check.py regs                # 시작 레지스터 목록 쓰기 + 다시 읽어 표 출력 (모드·지연·P/I/D·FF·프로파일·위치 한계·워치독)
  python3 deploy/tools/hw_check.py thermal pitch_1 --offset 0.15 --seconds 600
                                                      # 정적 부하 발열 시험대: 목표 = 지금 + offset (멈춤 쇠·추에 밀어 붙임),
                                                      #  온도·PWM 추정 토크·Present Current를 시간에 따라 기록, 1차 열 모델 맞춤
                                                      #  (-> runtime.yaml safety.load.thermal_*), 65 °C에서 멈춤
  python3 deploy/tools/hw_check.py backlash knee_1 --amp 0.03
                                                      # 작은 왕복(+A, 0, -A, 0)으로 같은 목표에 양쪽에서 들어갔을 때 Present Position 차
                                                      #  = 데드 밴드 (마찰·백래시). sim 모델 (쿨롱 마찰 / 정적 강성) 값과 비교
  python3 deploy/tools/hw_check.py cmd_delay pitch_1 --step 0.05
                                                      # 명령 지연: 런타임 루프처럼 빠른 읽기 -> 추론 -> Goal Sync Write(계단) 뒤
                                                      #  그 서보 Present PWM·Position을 최대 속도로 읽어 반응 시작 시각을 잰다.
                                                      #  센서 표본 -> Goal 반영 전체 지연을 json servo.command_delay(학습 10~30 ms)와 비교
  python3 deploy/tools/hw_check.py bench               # 하드웨어 없이: 정책 4개 추론 시간 (Pi에서 20 ms 예산 확인)
모든 도구는 Bus Watchdog을 0(끔)으로 쓴다 (도구는 0.2~0.6 s씩 쉬므로 100 ms 워치독에 걸린다).
서보 하나를 켜는 도구(wiggle·pgain·vel_lag·thermal·backlash·cmd_delay)는 지금 위치가 서보 위치 한계(학습 관절 목표 범위) 안일
때만 켠다: Goal을 자르고 다시 읽어 확인한 뒤 토크를 켠다 (범위 밖 Goal은 서보가 받지 않아 예전 Goal로 튈 수 있다).
보레이트는 1 Mbps 고정 (OpenRB-150 DYNAMIXEL 포트 최대 1 Mbps).
"""
import argparse
import os
import sys
import time

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):   # run.py와 같게 BLAS 1스레드
  os.environ.setdefault(_k, "1")
from pathlib import Path

import numpy as np

DEPLOY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEPLOY))
from unistar_runtime.config import load_config, load_policy_spec  # noqa: E402
from unistar_runtime.hardware import (FAST_ADDR, FAST_LEN, TICK_PER_RAD, VEL_UNIT, DynamixelBus, MyAhrsImu,  # noqa: E402
                                      _signed)
from unistar_runtime.policy import load_policy  # noqa: E402
from unistar_runtime.servo_load import ServoLoadMonitor  # noqa: E402

WALK_POSE = np.array([0.0, 0.3, 1.27] * 5)


def make_bus(configure: bool = False) -> DynamixelBus:
  spec = load_policy_spec("walk")
  cfg = dict(load_config("servo"))
  cfg["joint_limits"] = spec["joint_limits"]
  cfg["registers"] = dict(cfg["registers"], bus_watchdog=0)    # 도구: 워치독 끔 (이전 오류 -1도 0 쓰기로 풀림)
  bus = DynamixelBus(cfg, spec["joint_names"])
  bus.open(configure=configure)
  return bus


def _normalize(bus: DynamixelBus) -> None:
  changed = bus.normalize_position_registers()
  if changed:
    print(f"위치 관련 레지스터를 런타임 값으로 맞춤 (관절, 레지스터, 전, 후): {changed}")


def cmd_scan(args) -> None:
  bus = make_bus()
  _normalize(bus)
  fast = bus.read_fast()
  slow = {}
  for g in bus.SLOW_GROUPS:
    slow.update(bus.read_group(g) or {})
  nan = np.full(15, np.nan)
  print(f"빠른 읽기: {bus.fast_info}")
  for k, n in enumerate(bus.joint_names):
    q = fast[0][k] if fast else float("nan")
    pwm = fast[3][k] if fast else float("nan")
    print(f"{n:8s} ID {bus.ids[k]:2d}  펌웨어 v{bus.firmware[k]}  q {q:+.3f} rad  PWM {pwm:+5.0f}  "
          f"{slow.get('temperature', nan)[k]:.0f} °C  {slow.get('voltage', nan)[k]:.2f} V  오류 {slow.get('hw_error', nan)[k]}  "
          f"워치독 {slow.get('watchdog', nan)[k]}")
  bus.port.closePort()


def cmd_regs(args) -> None:
  """시작 레지스터 목록을 쓰고 (런타임과 같은 configure: 토크 끔 확인 -> EEPROM 다를 때만 -> RAM) 다시 읽어 표로."""
  bus = make_bus()
  rep = bus.configure()
  print(f"EEPROM 쓰기 {rep['eeprom_written']} (같아서 건너뜀 {rep['eeprom_same']}), RAM 쓰기 {rep['ram_written']}, "
        f"불일치 {rep['mismatch']}")
  names = list(bus.wanted_registers(0).keys())
  print("관절     " + " ".join(f"{x[:12]:>12s}" for x in names))
  for k, n in enumerate(bus.joint_names):
    print(f"{n:8s} " + " ".join(f"{bus.read_reg(bus.ids[k], x):12d}" for x in names))
  lim = bus.limits_rad
  if lim is not None:
    print("위치 한계 [rad] (tick -> rad 되돌림, 학습 범위 안쪽이어야):")
    for k, n in enumerate(bus.joint_names):
      e = sorted(float(bus.sign[k] * (t - bus.zero[k]) / TICK_PER_RAD) for t in (bus.tick_lo[k], bus.tick_hi[k]))
      print(f"  {n:8s} tick {bus.tick_lo[k]:4d}~{bus.tick_hi[k]:4d} -> {e[0]:+.4f}~{e[1]:+.4f} (학습 {lim['lower'][k]:+.2f}~"
            f"{lim['upper'][k]:+.2f})")
  bus.port.closePort()


def cmd_zero(args) -> None:
  bus = make_bus()
  bus.set_torque(False)
  _normalize(bus)                 # Operating Mode 3 · Drive Mode 0 · Homing Offset 0 (매 부팅 configure와 같은 값) 아래에서 읽는다
  pose = WALK_POSE if args.pose == "walk" else np.zeros(15)
  print(f"# 관절 자세 = {args.pose} 에서 읽은 영점 (servo.yaml joints 칸)")
  for k, n in enumerate(bus.joint_names):
    tick = bus.read_reg(bus.ids[k], "present_position")
    zero = tick - bus.sign[k] * pose[k] * TICK_PER_RAD
    print(f"  {n}: [{bus.ids[k]}, {int(bus.sign[k])}, {int(round(zero))}]")
  bus.port.closePort()


def cmd_wiggle(args) -> None:
  bus = make_bus(configure=True)
  p_low = int(load_config("runtime")["gains"]["p_low"])
  names = args.joints or bus.joint_names
  try:
    for n in names:
      k = bus.joint_names.index(n)
      i = bus.ids[k]
      q0 = _one_servo_on(bus, k, p_low)
      for dq in (0.1, 0.0):
        q = q0.copy()
        q[k] += dq
        bus.write_goal(q)
        time.sleep(0.6)
        print(f"{n}: 목표 {q[k]:+.3f}  지금 {bus.read_fast()[0][k]:+.3f} rad")
      bus.write_reg(i, "torque_enable", 0)
  finally:
    bus.set_torque(False)
    bus.port.closePort()


def cmd_pgain(args) -> None:
  bus = make_bus(configure=True)
  k = bus.joint_names.index(args.joint)
  i = bus.ids[k]
  try:
    _one_servo_on(bus, k, 1000)                     # 위치 한계 안 확인 -> 자른 Goal 쓰기 -> 다시 읽어 확인 -> 토크 켬
    goal = bus.read_reg(i, "goal_position")
    print("관절을 손으로 조금씩 밀어 보세요 (10 s). PWM/오차 ≈ 3.9 -> 나눗셈 256 (학습 모델과 같음), ≈ 7.8 -> 128 "
          "(그러면 servo.yaml registers.position_p_gain과 runtime.yaml gains.p_high를 둘 다 500으로)")
    t_end = time.time() + 10
    while time.time() < t_end:
      pos = _signed(bus.packet.read4ByteTxRx(bus.port, i, 132)[0], 4)
      pwm = _signed(bus.packet.read2ByteTxRx(bus.port, i, 124)[0], 2)
      err = goal - pos
      ratio = pwm / err if abs(err) >= 5 else float("nan")
      print(f"오차 {err:+5d} tick  PWM {pwm:+5d}  PWM/오차 {ratio:5.2f}", flush=True)
      time.sleep(0.2)
  finally:
    bus.write_reg(i, "torque_enable", 0)
    bus.port.closePort()


def _imu_sample(imu: MyAhrsImu, seconds: float):
  """seconds 동안 평균 (g_b, -a/|a|, 둘 사이 각 [deg], |자이로| 최대)."""
  gs, gas, gy = [], [], []
  t_end = time.time() + seconds
  while time.time() < t_end:
    r = imu.latest()
    if r is not None:
      _, g, gyro, acc, _ = r
      gs.append(g)
      gas.append(-acc / max(np.linalg.norm(acc), 1e-6))
      gy.append(np.linalg.norm(gyro))
    time.sleep(0.01)
  g, ga = np.mean(gs, 0), np.mean(gas, 0)
  g, ga = g / np.linalg.norm(g), ga / np.linalg.norm(ga)
  ang = float(np.degrees(np.arccos(np.clip(g @ ga, -1, 1))))
  return g, ga, ang, float(np.max(gy))


def imu_tilt_test(imu: MyAhrsImu, ask=input, seconds: float = 1.0) -> bool:
  """안내 기울기 시험 (SPEC 9.1). 수평에서는 켤레 쿼터니언·틀린 down_world도 g_b = (0,0,-1)이라 기울여야 보인다."""
  steps = [
    ("5족으로 평지에 내려놓으세요", lambda g: g[2] < -0.98, "g_b,z < -0.98"),
    ("+x_b 쪽(다리 1과 5 사이)을 아래로 20~30° 기울여 잡으세요", lambda g: g[0] > 0.25 and abs(g[1]) < 0.5 * g[0],
     "g_b,x > 0.25, |g_b,y| < g_b,x/2"),
    ("+y_b 쪽(다리 1과 2 사이)을 아래로 20~30° 기울여 잡으세요", lambda g: g[1] > 0.25 and abs(g[0]) < 0.5 * g[1],
     "g_b,y > 0.25, |g_b,x| < g_b,y/2"),
    ("바닥에서 로봇을 약 90° 돌려 놓고, 다시 +x_b 쪽을 아래로 20~30° 기울여 잡으세요",
     lambda g: g[0] > 0.25 and abs(g[1]) < 0.5 * g[0], "g_b,x > 0.25 (다른 방위에서도)"),
  ]
  ok_all = True
  for msg, cond, rule in steps:
    ask(f"{msg} -> 가만히 잡고 Enter ")
    g, ga, ang, gyro = _imu_sample(imu, seconds)
    ok = bool(cond(g)) and ang < 5.0 and gyro < 0.3
    ok_all &= ok
    print(f"  g_b {np.round(g, 3)}  -a/|a| {np.round(ga, 3)}  각 {ang:.1f}° (< 5°)  |자이로| 최대 {gyro:.2f}  "
          f"기준 {rule}: {'통과' if ok else '실패'}", flush=True)
  if ok_all:
    print("통과: config/runtime.yaml imu.verified: true 로 바꾸세요.")
  else:
    print("실패: imu.fields 순서·down_world·mount_rpy_deg(·gyro/accel 단위)를 고치고 다시. verified는 false로 둘 것.")
  return ok_all


def cmd_imu(args) -> None:
  imu = MyAhrsImu(load_config("runtime")["imu"])
  imu.open()
  try:
    if args.tilt:
      imu_tilt_test(imu)
      return
    t_end = time.time() + args.seconds
    while time.time() < t_end:
      r = imu.latest()
      if r is not None:
        age, g, gyro, acc, _ = r
        ga = -acc / max(np.linalg.norm(acc), 1e-6)
        ang = float(np.degrees(np.arccos(np.clip(g @ ga, -1, 1))))
        print(f"g_b {np.round(g, 3)}  -a/|a| {np.round(ga, 3)}  각 {ang:4.1f}°  |a| {np.linalg.norm(acc):.2f} m/s²  "
              f"자이로 {np.round(gyro, 2)} rad/s  나이 {age * 1e3:.0f} ms  해석 실패 {imu.n_bad} (체크섬 {imu.n_crc})",
              flush=True)
      time.sleep(0.2)
  finally:
    imu.close()


def estimate_velocity_lag(t, pos, vel, freq: float) -> tuple[float, float]:
  """주파수 freq [Hz] 사인으로 흔든 기록 -> (Present Velocity가 위치 미분보다 늦은 시간 [ms], 진폭비).

  위치·속도 각각에 a·sin + b·cos + c (+ 선형 추세) 최소제곱 맞춤 (불규칙 표본·tick 양자화에 강함).
  위치 미분의 위상 = 위치 위상 + 90°. 지연 = (미분 위상 - 속도 위상) / (2π f)."""
  t = np.asarray(t, dtype=np.float64)
  w = 2 * np.pi * freq
  A = np.column_stack([np.sin(w * t), np.cos(w * t), np.ones_like(t), t - t.mean()])
  cp = np.linalg.lstsq(A, np.asarray(pos, dtype=np.float64), rcond=None)[0]
  cv = np.linalg.lstsq(A, np.asarray(vel, dtype=np.float64), rcond=None)[0]
  ph_p = np.arctan2(cp[1], cp[0])            # pos ≈ R sin(wt + ph_p)
  ph_v = np.arctan2(cv[1], cv[0])
  d = (ph_p + np.pi / 2 - ph_v + np.pi) % (2 * np.pi) - np.pi
  gain = float(np.hypot(cv[0], cv[1]) / max(w * np.hypot(cp[0], cp[1]), 1e-9))
  return float(d / w * 1e3), gain


def cmd_vel_lag(args) -> None:
  """한 관절을 P 1000으로 사인(1·2·3 Hz, 진폭 args.amp rad) 흔들며 Present Position·Velocity(128~135)를 한 패킷으로 읽는다.
  로봇은 들고 하거나 다리가 땅에 닿지 않게 (pitch·knee는 들어 올린 상태, 부하가 작게)."""
  bus = make_bus(configure=True)
  k = bus.joint_names.index(args.joint)
  i = bus.ids[k]
  lags = []
  try:
    q0 = _one_servo_on(bus, k, 1000)
    for f in args.freqs:
      rows = []
      t0 = time.perf_counter()
      while (tt := time.perf_counter() - t0) < args.seconds:
        a = args.amp * min(tt / 0.5, 1.0)                    # 0.5 s 동안 진폭 올리기
        q = q0.copy()
        q[k] += a * np.sin(2 * np.pi * f * tt)
        bus.write_goal(q)                                    # Sync Write (상태 패킷 없음: 다음 읽기 응답과 안 섞임)
        ta = time.perf_counter()
        data, res, _ = bus.packet.readTxRx(bus.port, i, 128, 8)
        tb = time.perf_counter()
        if res != bus._dxl.COMM_SUCCESS:
          continue
        v = _signed(int.from_bytes(bytes(data[0:4]), "little"), 4)
        p_ = _signed(int.from_bytes(bytes(data[4:8]), "little"), 4)
        rows.append(((ta + tb) / 2 - t0, bus.sign[k] * (p_ - bus.zero[k]) / TICK_PER_RAD, bus.sign[k] * v * 0.229 * 2 * np.pi / 60))
      r = np.asarray(rows)
      keep = r[:, 0] > 0.7                                   # 진폭 올리는 구간 빼고
      lag, gain = estimate_velocity_lag(r[keep, 0], r[keep, 1], r[keep, 2], f)
      dt = np.median(np.diff(r[:, 0])) * 1e3
      lags.append(lag)
      print(f"{args.joint} {f:.1f} Hz: 표본 {len(r)} (간격 중앙 {dt:.2f} ms), 속도 지연 {lag:+.1f} ms, 진폭비 {gain:.2f}", flush=True)
    med = float(np.median(lags))
    rt = load_config("runtime")
    below = float((rt.get("obs") or {}).get("joint_vel_pad_below_ms", 10.0))
    lim = float(rt["machine"].get("biped_max_vel_lag_ms", 35.0))
    from unistar_runtime.loop import biped_vel_lag_limit, resolve_vel_pad
    from unistar_runtime import POLICY_NAMES
    specs = {n: load_policy_spec(n) for n in POLICY_NAMES}
    pads = {n: resolve_vel_pad(rt, med, n) for n in POLICY_NAMES}
    lim, why = biped_vel_lag_limit(rt, specs)
    eff = med + 20.0 * pads["biped"]
    print(f"-> servo.yaml velocity_lag_ms: {med:.1f}")
    print(f"-> 지금 runtime.yaml 설정으로 정책별 관절 속도 패딩 {pads} (auto: 측정 < {below:.0f} ms면 1. 학습은 관절 속도를 "
          f"20 ms 늦게 봄). walk·roll·posture 권장: 측정 < {below:.0f} ms면 1, biped: 0")
    print("   " + (f"biped 허용 (biped가 보는 지연 {eff:.0f} <= {lim:.0f} ms: {why})" if eff <= lim else
                  f"biped 금지 (biped가 보는 지연 {eff:.0f} > {lim:.0f} ms: {why}) -> 그 지연으로 sim2sim 확인 "
                  "(tests/test_d_sim2sim.py --lag-sweep) 또는 재학습"))
  finally:
    bus.write_reg(i, "torque_enable", 0)
    bus.port.closePort()


def cmd_commtime(args) -> None:
  """빠른 읽기(124~135) 시간 (런타임 방식 + 가능하면 다른 방식도)과 '응답 없는 ID 1개'가 섞인 읽기의 시간 초과 비용 (토크 안 켬)."""
  bus = make_bus()
  print(f"런타임 빠른 읽기: {bus.fast_info}")
  modes = [bus.fast_mode] + ([not bus.fast_mode] if (bus.fast_mode or min(bus.firmware) >= bus.fast_min_fw) else [])
  for fast in modes:
    g = bus._group_read(FAST_ADDR, FAST_LEN, fast=fast)
    ts = []
    for _ in range(args.n):
      t0 = time.perf_counter()
      ok = bus._sync_read(g)
      ts.append(((time.perf_counter() - t0) * 1e3, ok))
    a = np.array([x for x, _ in ts])
    print(f"{'Fast Sync Read' if fast else 'Sync Read'} ({FAST_ADDR}~{FAST_ADDR + FAST_LEN - 1} x 15): 평균 {a.mean():.2f} / "
          f"99% {np.percentile(a, 99):.2f} / 최대 {a.max():.2f} ms, 실패 {sum(not o for _, o in ts)}/{args.n} "
          f"(시간 초과 설정 {g.timeout:.2f} ms)")
  ghost = next(x for x in range(100, 253) if x not in bus.ids)
  g = bus._dxl.GroupSyncRead(bus.port, bus.packet, FAST_ADDR, FAST_LEN)
  for i in bus.ids[:7] + [ghost] + bus.ids[7:]:
    g.addParam(i)
  g.fast = bus.fast_mode
  g.timeout = bus.timeout_ms(FAST_LEN, len(bus.ids) + 1, fast=bus.fast_mode)
  miss = []
  for _ in range(20):
    t0 = time.perf_counter()
    ok = bus._sync_read(g)
    miss.append(((time.perf_counter() - t0) * 1e3, ok))
  m = np.array([x for x, _ in miss])
  print(f"응답 없는 ID {ghost} 섞음: 평균 {m.mean():.2f} / 최대 {m.max():.2f} ms (성공 {sum(o for _, o in miss)}/20, "
        f"SDK 기본이면 약 37 ms). 정상 읽기 + 이 값 + 추론이 20 ms 안이면 1회 실패는 SAFE 없이 넘어간다.")
  ts = []
  q = bus.read_fast()[0]
  for _ in range(args.n):
    t0 = time.perf_counter()
    bus.write_goal(q)
    ts.append((time.perf_counter() - t0) * 1e3)
  print(f"Goal Sync Write (토크 꺼진 채): 평균 {np.mean(ts):.2f} / 최대 {np.max(ts):.2f} ms")
  bus.port.closePort()


def _one_servo_on(bus: DynamixelBus, k: int, p: int, tol_ticks: int = 3):
  """관절 k 하나만: 지금 자세 목표, P = p, 토크 켬. -> 지금 관절각 [15].
  지금 위치가 서보 위치 한계(학습 관절 목표 범위, URDF 0.05 rad 안쪽) 밖이면 켜지 않는다 (SystemExit): 범위 밖 Goal은 서보가
  받지 않아 예전 Goal(지난 실행의 목표)로 P 1000에서 튈 수 있다. Goal은 런타임처럼 자르고(write_goal) 다시 읽어 확인한다."""
  i = bus.ids[k]
  fast = bus.read_fast()
  if fast is None:
    raise SystemExit("빠른 읽기 실패 -> 토크 켜지 않음")
  q0 = fast[0]
  tick = int(bus.rad_to_ticks(q0)[k])
  if not (bus.tick_lo[k] - tol_ticks <= tick <= bus.tick_hi[k] + tol_ticks):
    raise SystemExit(f"{bus.joint_names[k]}: 지금 위치 {q0[k]:+.3f} rad (tick {tick})가 서보 위치 한계 tick "
                     f"{bus.tick_lo[k]}~{bus.tick_hi[k]} 밖 -> 토크 켜지 않음. 손으로 범위 안으로 옮긴 뒤 다시")
  bus.write_reg(i, "position_p_gain", int(p))
  if not bus.write_goal(q0):
    raise SystemExit("Goal Sync Write 실패 -> 토크 켜지 않음")
  want = int(np.clip(tick, bus.tick_lo[k], bus.tick_hi[k]))
  got = bus.read_reg(i, "goal_position")
  if abs(got - want) > tol_ticks:
    raise SystemExit(f"{bus.joint_names[k]}: Goal Position 다시 읽음 {got} != 쓴 값 {want} -> 토크 켜지 않음")
  bus.write_reg(i, "torque_enable", 1)
  return q0


def fit_thermal(t, temp, p_cu) -> tuple[float, float, float]:
  """T(t) = T0 + R_th · P̄ · (1 - exp(-t/τ)) (평균 손실 P̄ 일정 가정) -> (R_th [K/W], τ [s], RMS 잔차 [K])."""
  t, temp = np.asarray(t, float), np.asarray(temp, float)
  pbar = max(float(np.mean(p_cu)), 1e-6)
  best = (float("nan"), float("nan"), float("inf"))
  for tau in np.geomspace(1.0, 3000.0, 160):
    x = pbar * (1.0 - np.exp(-t / tau))
    A = np.column_stack([np.ones_like(x), x])
    c, *_ = np.linalg.lstsq(A, temp, rcond=None)
    r = float(np.sqrt(np.mean((A @ c - temp) ** 2)))
    if r < best[2]:
      best = (float(c[1]), float(tau), r)
  return best


def cmd_thermal(args) -> None:
  """정적 부하 발열 시험대 (관절 하나): 목표 = 지금 + offset (멈춤 쇠·추·손으로 막아 정적 토크를 만든다).
  rate Hz로 빠른 읽기(PWM·전류·속도·위치) + 전압·온도를 읽어 런타임과 같은 PWM 추정(servo_load.py)으로 상 전류·토크·구리 손실,
  창 RMS, 1차 열 모델 추정을 시간에 따라 기록한다. temp_stop(65 °C)이면 멈춤. 끝나면 1차 열 모델을 맞추고
  Present Current(입력 쪽)와 |I_ph|·duty를 비교한다 (Present Current의 뜻 확인)."""
  rt = load_config("runtime")
  lc = dict(rt["safety"]["load"])
  bus = make_bus(configure=True)
  k = bus.joint_names.index(args.joint)
  i = bus.ids[k]
  mon = ServoLoadMonitor(lc, dt=1.0 / args.rate)
  rows = []
  fails, sat_s, t_prev = 0, 0.0, None
  try:
    q0 = _one_servo_on(bus, k, args.p)
    goal = q0.copy()
    goal[k] += args.offset
    bus.write_goal(goal)
    t0 = time.perf_counter()
    last_print = -1.0
    while (t := time.perf_counter() - t0) < args.seconds:
      # 시험 서보 온도는 매번 따로 읽는다 (다른 서보 하나가 빠져 15축 읽기가 실패해도 65 °C 멈춤은 살아 있게)
      temp_k, res_t, _ = bus.packet.read1ByteTxRx(bus.port, i, 146)
      if res_t == bus._dxl.COMM_SUCCESS and temp_k >= args.temp_stop:
        print(f"온도 {temp_k:.0f} °C >= {args.temp_stop} -> 멈춤", flush=True)
        break
      fast = bus.read_fast()
      vt = bus.read_group("volt_temp")
      if fast is None or vt is None or res_t != bus._dxl.COMM_SUCCESS:
        fails += 1
        if fails >= args.max_fail:
          print(f"읽기 {fails}회 연속 실패 -> 토크 끄고 멈춤 (온도 감시 불가)", flush=True)
          break
        time.sleep(1.0 / args.rate)
        continue
      fails = 0
      q, dq, cur, pwm = fast
      dt = (t - t_prev) if t_prev is not None else 1.0 / args.rate
      t_prev = t
      sat_s = sat_s + dt if abs(pwm[k]) >= 0.99 * 885 else 0.0
      if args.stall_abort_s > 0 and sat_s > args.stall_abort_s:
        print(f"PWM 포화(|PWM| >= 99%)가 {sat_s:.1f} s 이어짐 -> 멈춤 (offset을 줄일 것: 멈춤 토크 = 과열)", flush=True)
        break
      mon.note_voltage(vt["voltage"])
      mon.update(t, pwm, q, dq)
      rows.append((t, q[k], dq[k], pwm[k], cur[k], vt["voltage"][k], vt["temperature"][k], mon.tau[k], mon.i_ph[k],
                   mon.p_cu[k], mon.rms[k], mon.d_temp[k]))
      if t - last_print >= args.print_every:
        last_print = t
        print(f"{t:6.1f} s  q {q[k]:+.3f} (목표 {goal[k]:+.3f})  PWM {pwm[k]:+5.0f}  τ {mon.tau[k]:+.3f} N·m  I_ph {mon.i_ph[k]:+.3f} A  "
              f"Present Current {cur[k]:+.3f} A  P_cu {mon.p_cu[k]:.2f} W  RMS {mon.rms[k]:.3f}  {vt['voltage'][k]:.2f} V  "
              f"{vt['temperature'][k]:.0f} °C (모델 +{mon.d_temp[k]:.1f} K)", flush=True)
      time.sleep(max(0.0, 1.0 / args.rate - (time.perf_counter() - t0 - t)))
  finally:
    try:
      bus.write_reg(i, "torque_enable", 0)
    except IOError as e:
      print(f"토크 끔 응답 없음 ({e}) -> 전체 토크 끔 Sync Write (확인 안 되면 전원을 끊을 것)", flush=True)
      bus.set_torque(False)
    bus.port.closePort()
  r = np.asarray(rows)
  if not len(r):
    print("기록 없음")
    return
  cols = "t q dq pwm present_current vin temp tau_est i_ph p_cu tau_rms d_temp_model".split()
  if args.out:
    np.savez(args.out, **{c: r[:, j] for j, c in enumerate(cols)}, joint=args.joint, offset=args.offset, p=args.p)
    print("저장:", args.out)
  r_th, tau_th, res = fit_thermal(r[:, 0], r[:, 6], r[:, 9])
  duty = np.abs(r[:, 3]) / 885.0
  a = np.column_stack([np.abs(r[:, 8]) * duty, np.abs(r[:, 8])])
  pc = np.abs(r[:, 4])
  ratio_in = float(np.median(pc / np.maximum(a[:, 0], 1e-3)))
  ratio_ph = float(np.median(pc / np.maximum(a[:, 1], 1e-3)))
  print(f"정리: {len(r)} 표본 {r[-1, 0]:.0f} s, 평균 τ {np.mean(r[:, 7]):+.3f} N·m, 평균 P_cu {np.mean(r[:, 9]):.2f} W, "
        f"온도 {r[0, 6]:.0f} -> {r[-1, 6]:.0f} °C")
  print(f"1차 열 모델 맞춤: R_th {r_th:.1f} K/W, τ_th {tau_th:.0f} s (잔차 {res:.2f} K) -> runtime.yaml safety.load."
        f"thermal_r_k_per_w / thermal_tau_s (시험 시간이 τ_th보다 짧으면 믿기 어렵다)")
  print(f"Present Current / (|I_ph| x duty) 중앙 {ratio_in:.2f}, / |I_ph| 중앙 {ratio_ph:.2f} "
        "(1에 가까운 쪽이 Present Current의 뜻: 입력 쪽 전류면 앞, 상 전류면 뒤)")


def cmd_backlash(args) -> None:
  """작은 왕복으로 데드 밴드 측정 (관절 하나, P = args.p): 목표 +A -> 0 -> -A -> 0 을 cycles번. 각 목표에서 dwell 동안 기다린 뒤
  마지막 0.1 s의 Present Position 평균. 같은 목표 0에 +쪽에서 들어간 위치 - -쪽에서 들어간 위치 = 데드 밴드
  (쿨롱 마찰 + 기어 백래시 + 위치 제어 데드 밴드). sim 모델 기대값 = 2 x 쿨롱 마찰 / 정적 강성
  (frictionloss 0.019 N·m, 강성 Kt/R x kp = 0.1074 x P/256 x 651.9 / 885 x 5 V)과 비교한다. 다리를 들고 (중력 부하 작게)."""
  bus = make_bus(configure=True)
  k = bus.joint_names.index(args.joint)
  i = bus.ids[k]
  out = {"from_plus": [], "from_minus": [], "err_plus": [], "err_minus": [], "pwm_plus": [], "pwm_minus": []}
  try:
    q0 = _one_servo_on(bus, k, args.p)
    time.sleep(0.3)

    def settle(target):
      q = q0.copy()
      q[k] = target
      bus.write_goal(q)
      t_end = time.perf_counter() + args.dwell
      buf = []
      while time.perf_counter() < t_end:
        f = bus.read_fast()
        if f is not None and t_end - time.perf_counter() < 0.1:
          buf.append((f[0][k], f[3][k]))
        time.sleep(0.005)
      b = np.asarray(buf) if buf else np.full((1, 2), np.nan)
      return float(np.mean(b[:, 0])), float(np.mean(b[:, 1]))

    for c in range(args.cycles):
      for d, key in ((+args.amp, "plus"), (-args.amp, "minus")):
        pos, pwm = settle(q0[k] + d)
        out[f"err_{key}"].append(q0[k] + d - pos)
        out[f"pwm_{key}"].append(pwm)
        pos0, _ = settle(q0[k])
        out[f"from_{key}"].append(pos0)
      print(f"주기 {c + 1}: 0에 +쪽에서 {out['from_plus'][-1]:+.4f}, -쪽에서 {out['from_minus'][-1]:+.4f} rad "
            f"(차 {(out['from_plus'][-1] - out['from_minus'][-1]) * 1e3:+.1f} mrad)", flush=True)
  finally:
    bus.write_reg(i, "torque_enable", 0)
    bus.port.closePort()
  band = np.asarray(out["from_plus"]) - np.asarray(out["from_minus"])
  kp_v = args.p / 256 * TICK_PER_RAD / 885 * 5.0
  stiff = 0.3706 / 3.452 * kp_v
  sim_band = 2 * 0.019 / stiff
  print(f"데드 밴드 (같은 목표에 양쪽에서): 평균 {band.mean() * 1e3:.1f} mrad = {band.mean() * TICK_PER_RAD:.1f} tick "
        f"(범위 {band.min() * 1e3:.1f}~{band.max() * 1e3:.1f}) | ±{args.amp} rad 정지 오차 {np.mean(out['err_plus']) * 1e3:+.1f} / "
        f"{np.mean(out['err_minus']) * 1e3:+.1f} mrad, PWM {np.mean(out['pwm_plus']):+.0f} / {np.mean(out['pwm_minus']):+.0f}")
  print(f"sim 모델 기대 (쿨롱 마찰 0.019 N·m / 정적 강성 {stiff:.2f} N·m/rad at P {args.p}): {sim_band * 1e3:.1f} mrad. "
        "실측이 훨씬 크면 기어 백래시 -> 학습에 백래시 DR 필요 (SPEC 11장)")


def cmd_delay(args) -> None:
  """명령 지연 (관절 하나, 다리를 들어 부하 작게, P 1000): 런타임 루프 한 번과 같은 순서로
    빠른 읽기(15축, 센서 표본 t_s) -> 추론(walk 정책 한 번) -> Goal Sync Write(계단 ±step, t_w)
  그 뒤 그 서보 Present PWM~Position(124~135)을 최대 속도로 읽어 PWM 변화가 문턱(예상 PWM 변화의 절반)을 넘는 첫 표본 시각 t_on,
  위치가 2 tick 넘게 움직인 첫 시각 t_mv. 서보 쪽 지연 = t_on - t_w, 전체 지연(센서 표본 -> Goal 반영) = t_on - t_s.
  학습 명령 지연 (json servo.command_delay): 물리 스텝 2~6 = 10~30 ms (sim은 관측 시각에 행동이 바로 걸리므로 전체 지연과 비교)."""
  bus = make_bus(configure=True)
  k = bus.joint_names.index(args.joint)
  i = bus.ids[k]
  spec = load_policy_spec("walk")
  cd = spec["servo"].get("command_delay") or {}
  lo_ms, hi_ms = cd.get("min_lag", 2) * spec["physics_dt"] * 1e3, cd.get("max_lag", 6) * spec["physics_dt"] * 1e3
  pol = load_policy("walk")
  x = pol.mean.copy()
  for _ in range(10):
    pol(x)
  rows = []

  def poll(t_w, base_pwm, base_pos, thr):
    t_on = t_mv = None
    while time.perf_counter() - t_w < args.timeout and (t_on is None or t_mv is None):
      ta = time.perf_counter()
      data, res, _ = bus.packet.readTxRx(bus.port, i, 124, 12)
      tb = time.perf_counter()
      if res != bus._dxl.COMM_SUCCESS:
        continue
      pwm = _signed(int.from_bytes(bytes(data[0:2]), "little"), 2)
      pos = _signed(int.from_bytes(bytes(data[8:12]), "little"), 4)
      if t_on is None and abs(pwm - base_pwm) > thr:
        t_on = (ta + tb) / 2
      if t_mv is None and abs(pos - base_pos) > 2:
        t_mv = (ta + tb) / 2
    return t_on, t_mv

  try:
    q0 = _one_servo_on(bus, k, 1000)
    time.sleep(0.3)
    thr = 0.5 * min(1000 / 256.0 * args.step * TICK_PER_RAD, 885)
    for n in range(args.n):
      target = q0.copy()
      target[k] += args.step if n % 2 == 0 else 0.0          # 계단 올림 / 내림을 번갈아
      before, res, _ = bus.packet.readTxRx(bus.port, i, 124, 12)
      base_pwm = _signed(int.from_bytes(bytes(before[0:2]), "little"), 2)
      base_pos = _signed(int.from_bytes(bytes(before[8:12]), "little"), 4)
      t_s0 = time.perf_counter()
      fast = bus.read_fast()                                  # 런타임 루프와 같은 15축 빠른 읽기 (센서 표본)
      t_s1 = time.perf_counter()
      pol(x)
      t_c = time.perf_counter()
      bus.write_goal(target)
      t_w = time.perf_counter()
      t_on, t_mv = poll(t_w, base_pwm, base_pos, thr)
      if fast is None or t_on is None:
        print(f"시도 {n + 1}: 반응 없음 (읽기 {'실패' if fast is None else '성공'})", flush=True)
      else:
        t_s = (t_s0 + t_s1) / 2
        rows.append(((t_s1 - t_s0) * 1e3, (t_c - t_s1) * 1e3, (t_w - t_c) * 1e3, (t_on - t_w) * 1e3, (t_on - t_s) * 1e3,
                     (t_mv - t_w) * 1e3 if t_mv is not None else float("nan")))
      time.sleep(args.dwell)
  finally:
    bus.write_reg(i, "torque_enable", 0)
    bus.port.closePort()
  if not rows:
    print("기록 없음")
    return
  r = np.asarray(rows)
  med = np.nanmedian(r, 0)
  p95 = np.nanpercentile(r, 95, axis=0)
  print(f"{args.joint} 계단 {args.step} rad x {len(r)}회 (중앙 / 95%): 읽기 {med[0]:.2f}/{p95[0]:.2f}, 추론 {med[1]:.2f}/{p95[1]:.2f}, "
        f"쓰기 {med[2]:.2f}/{p95[2]:.2f}, 서보 쪽 (쓰기 -> PWM 변화) {med[3]:.2f}/{p95[3]:.2f} ms, 위치가 움직이기까지 "
        f"{med[5]:.1f} ms")
  full = r[:, 4]
  ok = (np.percentile(full, 5) >= lo_ms - 2.0) and (np.percentile(full, 95) <= hi_ms)
  print(f"전체 지연 (센서 표본 -> Goal 반영) 중앙 {np.median(full):.1f} ms (5~95% {np.percentile(full, 5):.1f}~"
        f"{np.percentile(full, 95):.1f}) | 학습 명령 지연 {lo_ms:.0f}~{hi_ms:.0f} ms (json servo.command_delay): "
        f"{'안' if ok else '밖 -> 학습 명령 지연 DR(unistar_rl/robot.py delay_min_lag/max_lag) 확인'}")
  print("주의: 이 값에는 실기 루프의 50 Hz 박자 기다림과 IMU 나이가 없다 (루프 통계·로그 imu_age로 따로 본다). "
        "서보 쪽 지연은 Present PWM 표본 간격(약 0.3~1 ms)만큼 해상도가 있다.")


def cmd_bench(args) -> None:
  rng = np.random.default_rng(0)
  for name in ("walk", "roll", "biped", "posture"):
    pol = load_policy(name)
    x = (pol.mean + rng.standard_normal(pol.obs_dim).astype(np.float32) * pol.std)
    for _ in range(20):
      pol(x)
    ts = []
    for _ in range(args.n):
      t0 = time.perf_counter()
      pol(x)
      ts.append((time.perf_counter() - t0) * 1e3)
    ts = np.asarray(ts)
    print(f"{name:8s} 추론 평균 {ts.mean():.2f} / 99% {np.percentile(ts, 99):.2f} / 최대 {ts.max():.2f} ms")


def main(argv=None):
  ap = argparse.ArgumentParser()
  sub = ap.add_subparsers(dest="cmd", required=True)
  sub.add_parser("scan")
  z = sub.add_parser("zero")
  z.add_argument("--pose", choices=("zero", "walk"), default="zero")
  w = sub.add_parser("wiggle")
  w.add_argument("joints", nargs="*")
  pg = sub.add_parser("pgain")
  pg.add_argument("joint")
  im = sub.add_parser("imu")
  im.add_argument("--seconds", type=float, default=10.0)
  im.add_argument("--tilt", action="store_true", help="안내 기울기 시험 (imu.verified 확인)")
  vl = sub.add_parser("vel_lag")
  vl.add_argument("joint")
  vl.add_argument("--freqs", type=float, nargs="+", default=[1.0, 2.0, 3.0])
  vl.add_argument("--amp", type=float, default=0.2)
  vl.add_argument("--seconds", type=float, default=3.0)
  ct = sub.add_parser("commtime")
  ct.add_argument("--n", type=int, default=200)
  sub.add_parser("regs")
  th = sub.add_parser("thermal")
  th.add_argument("joint")
  th.add_argument("--offset", type=float, default=0.15, help="목표 = 지금 + offset [rad] (막힌 쪽으로 밀기)")
  th.add_argument("--p", type=int, default=1000)
  th.add_argument("--seconds", type=float, default=600.0)
  th.add_argument("--rate", type=float, default=10.0, help="기록 [Hz]")
  th.add_argument("--print-every", type=float, default=5.0)
  th.add_argument("--temp-stop", type=float, default=65.0)
  th.add_argument("--out", default=None, help="기록 .npz")
  th.add_argument("--max-fail", type=int, default=10, help="읽기 연속 실패 이 횟수면 토크 끄고 멈춤")
  th.add_argument("--stall-abort-s", type=float, default=10.0, help="|PWM| >= 99%%가 이 시간 이어지면 멈춤 (0 = 끔)")
  cd = sub.add_parser("cmd_delay")
  cd.add_argument("joint")
  cd.add_argument("--step", type=float, default=0.05, help="목표 계단 [rad]")
  cd.add_argument("--n", type=int, default=40)
  cd.add_argument("--dwell", type=float, default=0.3, help="계단 사이 기다림 [s]")
  cd.add_argument("--timeout", type=float, default=0.1, help="반응 기다리는 최대 시간 [s]")
  bl = sub.add_parser("backlash")
  bl.add_argument("joint")
  bl.add_argument("--amp", type=float, default=0.03, help="왕복 진폭 [rad]")
  bl.add_argument("--cycles", type=int, default=4)
  bl.add_argument("--dwell", type=float, default=0.5, help="목표마다 기다림 [s]")
  bl.add_argument("--p", type=int, default=1000)
  b = sub.add_parser("bench")
  b.add_argument("--n", type=int, default=300)
  args = ap.parse_args(argv)
  {"scan": cmd_scan, "zero": cmd_zero, "wiggle": cmd_wiggle, "pgain": cmd_pgain, "imu": cmd_imu,
   "vel_lag": cmd_vel_lag, "commtime": cmd_commtime, "regs": cmd_regs, "thermal": cmd_thermal,
   "backlash": cmd_backlash, "bench": cmd_bench, "cmd_delay": cmd_delay}[args.cmd](args)


if __name__ == "__main__":
  main()
