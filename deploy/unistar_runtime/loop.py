"""50 Hz 제어 루프 (하드웨어·sim2sim 공통).

한 루프 (SPEC 2장 실기 루프 순서):
  1. 센서 읽기 (서보 위치·속도·전류(+온도·전압·오류 느린 주기), IMU 중력·자이로)
  2. 안전 검사 -> 고장이면 SAFE (토크 끔)
  3. 조종기 -> 상태 기계 (넘어짐·stood_up·자세 도착 판정, 정책 전환)
  4. 정책 상태: 명령 갱신(위상 진행, 활성화 직후 제외) -> 프레임 -> 이력 -> 추론 -> 관절 목표 -> 한계 자르기
     HOLD: 관절 공간 보간 목표. SAFE: 쓰지 않음
  5. Goal Position 쓰기
  6. 정비(housekeeping): 느린 레지스터(온도·전압·오류·워치독) 읽기는 쓰기 뒤 남는 시간에 (관측 나이·명령 지연에 안 들어감)
  7. 50 Hz 주기 맞추기 (sim2sim은 backend.advance()가 물리 20 ms 진행)

종료·e-stop: SIGINT/SIGTERM/SIGHUP은 깃발만 세우고 (버스 거래 중간에 끊지 않음) 다음 루프 맨 앞에서 e-stop ->
토크 끔을 확인될 때까지 다시 보낸 뒤 끝낸다. SAFE 상태에서도 토크 끔이 확인될 때까지 매 루프 다시 보낸다.

실행: deploy/run.py (하드웨어: --backend hw, sim2sim: --backend sim)
"""
from __future__ import annotations

import argparse
import signal
import sys
import threading
import time
from dataclasses import fields as dc_fields
from pathlib import Path

import numpy as np

from . import MODELS_DIR, POLICY_NAMES
from .action import ActionMapper
from .commands import CommandLimiter, GaitClock, OperatorCommand
from .config import apply_overrides, load_config, load_policy_spec
from .hardware import RobotBackend, SafetyMonitor, SensorState
from .observation import ObsBuilder
from .policy import load_policy
from .teleop import SCENARIOS, ScriptOperator, StdinOperator
from .transitions import Perception, ModeMachine, State, Transition

STATE_CODES = {s: i for i, s in enumerate((State.SAFE, State.HOLD, State.WALK, State.STAND_UP,
                                           State.BIPED, State.LIE_DOWN, State.ROLL))}


class PolicySlot:
  """정책 하나: numpy 정책 + 관측 이력 + 행동 -> 관절 목표 + 명령 범위."""

  def __init__(self, name: str, models_dir: Path, limit_margin: float = 0.0, joint_vel_pad_steps: int = 0,
               servo_limits: dict | None = None):
    self.name = name
    self.spec = load_policy_spec(name, models_dir)
    self.policy = load_policy(name, models_dir)
    self.limiter = CommandLimiter(self.spec)
    self.obs = ObsBuilder(self.spec, joint_vel_pad_steps)
    self.mapper = ActionMapper(self.spec, limit_margin, servo_limits)
    assert self.policy.obs_dim == self.spec["obs"]["dim"], "정책 입력 차원이 사양과 다름"
    assert self.policy.est_dim == self.spec["network"]["estimator_dim"], "추정기 출력 차원이 사양과 다름"


class Controller:
  def __init__(self, slots: dict[str, PolicySlot], rt_cfg: dict, safety: SafetyMonitor,
               rng: np.random.Generator | None = None, verbose: bool = True):
    self.slots = slots
    self.specs = {k: v.spec for k, v in slots.items()}
    self.machine = ModeMachine(rt_cfg["machine"], self.specs)
    self.gains = rt_cfg["gains"]
    self.safety = safety
    self.rng = rng or np.random.default_rng()
    self.verbose = verbose
    self.cmd = OperatorCommand()
    any_spec = next(iter(self.specs.values()))
    self.step_dt = float(any_spec["step_dt"])
    self.clock = GaitClock(any_spec)
    self.slot: PolicySlot | None = None
    self._advance_clock = True
    self._reset_obs = False
    self.last_est: np.ndarray | None = None
    self.last_action: np.ndarray | None = None
    self.last_frame: np.ndarray | None = None
    self.last_goal: np.ndarray | None = None
    self.notes: list[tuple[float, str]] = []
    # 5족 보행 정지 명령이 길어지면 HOLD로 (SPEC 10.5: walk 정책은 정지 명령에서 yaw를 한계로 민 채 0.52 N·m 유지)
    self.walk_idle_rest_s = float(rt_cfg["machine"].get("walk_idle_rest_s", 0.0))
    self._idle_since: float | None = None
    self._auto_rest = False
    self._blocked_noted: str | None = None

  # -- 조종기 쪽
  @property
  def state(self) -> str:
    return self.machine.state

  def request(self, goal: str) -> None:
    if goal == "reset":
      self.safety.clear()
    self.machine.request(goal)

  def set_command(self, **kw) -> None:
    names = {f.name for f in dc_fields(OperatorCommand)}
    bad = set(kw) - names
    if bad:
      raise ValueError(f"알 수 없는 명령 칸 {bad}")
    self.cmd = self.cmd.updated(**kw)

  def estop(self, why: str) -> None:
    self.safety.trigger_estop(why)

  def note(self, t: float, msg: str) -> None:
    self.notes.append((t, msg))
    if self.verbose:
      print(f"{t:7.2f}s  {msg}", flush=True)

  def desired_p_gain(self, t: float) -> int:
    return self.machine.desired_p_gain(t, int(self.gains["p_low"]), int(self.gains["p_high"]))

  # -- 상태 전환
  def start(self, s: SensorState, hold_pose: str = "walk", soft: bool = True) -> None:
    self._apply(self.machine.start_hold(s.t, s.joint_pos, hold_pose, soft=soft), s)

  def force_safe(self, t: float, reason: str) -> None:
    tr = self.machine.force_safe(t, reason)
    if tr is not None:
      self._apply(tr, None, t)

  def _apply(self, tr: Transition, s: SensorState | None, t: float | None = None) -> None:
    t = s.t if s is not None else (t if t is not None else (self.notes[-1][0] if self.notes else 0.0))
    self.note(t, f"-> {tr.state} ({tr.kind}): {tr.reason}")
    if tr.kind in ("hold", "safe"):
      self.slot = None
      self.last_est = None
      return
    pol = self.machine.policy
    if tr.kind in ("activate", "handoff"):
      new = self.slots[pol]
      # SPEC 8.1: 행동 버퍼 0, δ = 지금 관절각 - 기준 자세, 이력 = 지금 프레임, 명령은 정지에서 시작
      new.mapper.handoff_reset(s.joint_pos)
      self._reset_obs = True
      if tr.kind == "handoff":                # SPEC 8.2: 넘겨받은 2족은 twist 0, 제자리 걸음 끔 (가만히 서기)에서 시작
        self.cmd = self.cmd.updated(vx=0.0, vy=0.0, wz=0.0, step_in_place=False)
      old_clock = self.clock
      self.clock = GaitClock(new.spec)
      if tr.kind == "activate":
        self.clock.reset(rng=self.rng)        # 학습 리셋: 위상 U(0,1), 지지 쌍 무효, 이번 스텝 위상 진행 없음
        self._advance_clock = False
      else:                                   # 넘겨주기: 위상·지지 쌍 이어받기 (eval_standup_handoff.py와 같음)
        self.clock.phase, self.clock.support_pair = old_clock.phase, old_clock.support_pair
        self.clock.pair_valid = old_clock.pair_valid
      self.slot = new
      self.last_est = None
    # kind == "mode": 같은 posture 정책 안에서 walk <-> biped 모드만 바뀜 (학습 때 에피소드 안 전환과 같음)

  def _walk_idle(self, t: float) -> None:
    """WALK에서 정지 명령이 walk_idle_rest_s 넘게 이어지면 HOLD(5족 자세 유지), 명령이 다시 오면 WALK."""
    if self.walk_idle_rest_s <= 0:
      return
    moving = float(np.linalg.norm([self.cmd.vx, self.cmd.vy, self.cmd.wz])) >= 0.02
    m = self.machine
    if m.state == State.WALK and m.goal == "walk" and not moving:
      self._idle_since = t if self._idle_since is None else self._idle_since
      if t - self._idle_since > self.walk_idle_rest_s:
        self._auto_rest = True
        m.request("rest")
        self.note(t, f"정지 명령 {self.walk_idle_rest_s:.0f} s -> 5족 자세 유지 (서보 부하)")
    else:
      self._idle_since = None
    if self._auto_rest and m.goal == "rest" and moving:
      self._auto_rest = False
      m.request("walk")
    elif self._auto_rest and m.goal != "rest":
      self._auto_rest = False                   # 조종기가 다른 목표를 줌

  # -- 매 루프
  def step(self, s: SensorState) -> np.ndarray | None:
    self._walk_idle(s.t)
    tr = self.machine.update(Perception(s.t, s.gravity_b, s.joint_pos, s.gyro_b, self.last_est))
    if tr is not None:
      self._apply(tr, s)
    if self.machine.blocked != self._blocked_noted:
      self._blocked_noted = self.machine.blocked
      if self.machine.blocked:
        self.note(s.t, f"목표 {self.machine.goal} 보류: {self.machine.blocked}")
    st = self.machine.state
    self.last_action = None
    if st == State.SAFE:
      self.last_goal = None
      return None
    if st == State.HOLD:
      self.last_goal = self._hold_mapper().clamp(self.machine.hold.target(s.t))
      return self.last_goal
    slot = self.slot
    mode = self.machine.posture_mode
    cmd = OperatorCommand() if mode is not None else self.cmd     # 자세 정책은 권장 고정값 (json defaults)
    pc = slot.limiter(cmd, mode)
    twist, beh, clk = self.clock.update(pc, s.gravity_b, advance=self._advance_clock)
    self._advance_clock = True
    m = slot.mapper
    frame = slot.obs.frame(s.gravity_b, s.joint_pos, s.joint_vel, m.last_action, m.prev_action, twist, beh, clk)
    if self._reset_obs:
      slot.obs.reset(frame)
      self._reset_obs = False
    else:
      slot.obs.push(frame)
    a, e = slot.policy(slot.obs.vector())
    target = m.process(a, pc.mode, self.clock.support_pair, self.clock.pair_valid)
    self.last_est, self.last_action, self.last_frame = e, a, frame
    self.last_goal = m.clamp(target)
    return self.last_goal

  def _hold_mapper(self) -> ActionMapper:
    """HOLD 목표 자르기 (URDF 한계 ∩ 학습 목표 범위 ∩ 서보 위치 한계): walk 정책 칸의 범위 (네 정책 모두 같음)."""
    return (self.slots.get("walk") or next(iter(self.slots.values()))).mapper


class LoopStats:
  """열: 읽기(빠른 읽기 124~135 + IMU), 계산, 쓰기, 주기, 정비(느린 읽기) [ms], 빠른 읽기 실패(0/1), IMU 나이 [ms].
  info: 빠른 읽기 방식 (Fast Sync Read / Sync Read, 시간 초과) - 하드웨어 백엔드가 알려 준다.
  메모리: 최근 max_rows 스텝만 (기본 30000 = 10 분). 전체 기록은 --log 파일 (timing_ms 열)."""

  COLS = ("읽기", "계산", "쓰기", "주기", "정비")

  def __init__(self, max_rows: int = 30000):
    from collections import deque
    self.rows = deque(maxlen=max_rows)
    self.info = ""
    self.n_total = 0

  def add(self, read_ms: float, compute_ms: float, write_ms: float, period_ms: float, house_ms: float = 0.0,
          read_fail: bool = False, imu_age_ms: float = 0.0) -> tuple:
    row = (read_ms, compute_ms, write_ms, period_ms, house_ms, float(read_fail), imu_age_ms)
    self.rows.append(row)
    self.n_total += 1
    return row

  def summary(self, last: int | None = None) -> str:
    if not self.rows:
      return "통계 없음"
    rows = list(self.rows)
    a = np.asarray(rows[-last:] if last else rows)
    out = []
    for i, name in enumerate(self.COLS):
      col = a[:, i]
      if name in ("주기", "정비") and not np.any(col > 0):
        continue
      out.append(f"{name} 평균 {col.mean():.2f} / 95% {np.percentile(col, 95):.2f} / 최대 {col.max():.2f} ms")
    fails = int(a[:, 5].sum())
    if fails:
      out.append(f"읽기 실패 {fails}/{len(a)}")
    if a.shape[1] > 6 and np.any(a[:, 6] > 0):
      ia = a[:, 6]
      out.append(f"IMU 나이 중앙 {np.median(ia):.1f} / 95% {np.percentile(ia, 95):.1f} / 최대 {ia.max():.1f} ms "
                 f"(> 25 ms {np.mean(ia > 25.0):.1%}, 학습 중력 지연 0~20 ms)")
    return " | ".join(out)


class StepLog:
  """스텝 기록 (sim 재생 비교·실기 분석용).
  path 없음: 메모리 리스트 (시험·sim2sim 요약용, float64 그대로).
  path 있음 (run.py --log): float32 청크(chunk_steps 스텝)를 <path>.parts/에 쓰고, 끝에 키별로 이어 붙여 path(.npz)
  하나로 만든 뒤 청크를 지운다. 메모리 = 청크 하나 (~1.2 kB/스텝 x 1500 = 약 2 MB) + 마지막 병합 때 가장 큰 키 하나
  (frame 85칸: 30 분이면 약 30 MB). 예전 방식(파이썬 리스트, float64 + 객체)은 약 4.2 kB/스텝 = 30 분 378 MB에
  끝에 사본 하나가 더 생겨 Pi Zero 2 W(512 MB)에서 OOM으로 죽을 수 있었다 (SIGKILL은 토크 끔을 건너뛴다).
  어떤 스텝에 없는 키는 NaN(정수는 0)."""

  def __init__(self, path: str | Path | None = None, chunk_steps: int = 1500):
    self.path = None if path is None else Path(path)
    if self.path is not None and self.path.suffix != ".npz":
      self.path = self.path.with_name(self.path.name + ".npz")
    self.chunk = max(int(chunk_steps), 1)
    self.mem: dict[str, list] = {}
    self.buf: dict[str, np.ndarray] = {}
    self.k = 0                    # 이번 청크 안 행
    self.n = 0                    # 전체 스텝
    self.parts: list[Path] = []
    self.part_dir = None if self.path is None else self.path.with_name(self.path.name + ".parts")

  def add(self, **kw) -> None:
    self.n += 1
    if self.path is None:
      for k, v in kw.items():
        self.mem.setdefault(k, []).append(v)
      return
    for k, v in kw.items():
      a = np.asarray(v)
      b = self.buf.get(k)
      if b is None or b.shape[1:] != a.shape:
        if b is not None:
          raise ValueError(f"로그 키 {k}: 모양이 {b.shape[1:]} -> {a.shape}로 바뀜")
        dt = np.float32 if a.dtype.kind in "fc" or a.dtype == object else (np.int64 if a.dtype.kind in "iub" else a.dtype)
        b = np.full((self.chunk,) + a.shape, np.nan if dt == np.float32 else 0, dtype=dt)
        self.buf[k] = b
      b[self.k] = a
    self.k += 1
    if self.k >= self.chunk:
      self._flush()

  def _flush(self) -> None:
    if self.path is None or self.k == 0:
      return
    self.part_dir.mkdir(parents=True, exist_ok=True)
    p = self.part_dir / f"part_{len(self.parts):05d}.npz"
    np.savez(p, **{k: v[:self.k] for k, v in self.buf.items()})
    self.parts.append(p)
    for v in self.buf.values():
      v.fill(np.nan if v.dtype == np.float32 else 0)
    self.k = 0

  def arrays(self) -> dict:
    """메모리 모드: {키: 배열} (np.asarray)."""
    return {k: np.asarray(v) for k, v in self.mem.items()}

  def finish(self, extras: dict) -> Path | None:
    """파일 모드: 남은 청크를 쓰고 키별로 이어 붙여 path에 저장 (+ extras), 청크 지움. -> 저장 경로."""
    import shutil
    import zipfile
    if self.path is None:
      return None
    self._flush()
    keys: dict[str, tuple] = {}
    for p in self.parts:
      with np.load(p) as z:
        for k in z.files:
          if k not in keys:
            a = z[k]
            keys[k] = (a.shape[1:], a.dtype)
    lens = []
    for p in self.parts:
      with np.load(p) as z:
        lens.append(int(z[z.files[0]].shape[0]) if z.files else 0)
    self.path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(self.path, "w", compression=zipfile.ZIP_DEFLATED, allowZip64=True) as zf:
      for k, (shape, dt) in keys.items():
        chunks = []
        for p, n in zip(self.parts, lens):
          with np.load(p) as z:
            chunks.append(z[k] if k in z.files else np.full((n,) + shape, np.nan if dt == np.float32 else 0, dtype=dt))
        arr = np.concatenate(chunks) if chunks else np.zeros((0,) + shape, dtype=dt)
        with zf.open(k + ".npy", "w", force_zip64=True) as fh:
          np.lib.format.write_array(fh, arr, allow_pickle=False)
        del arr, chunks
      for k, v in extras.items():
        if k in keys:
          continue
        with zf.open(k + ".npy", "w", force_zip64=True) as fh:
          np.lib.format.write_array(fh, np.asarray(v), allow_pickle=False)
    shutil.rmtree(self.part_dir, ignore_errors=True)
    return self.path


STOP_SIGNALS = tuple(getattr(signal, n) for n in ("SIGINT", "SIGTERM", "SIGHUP") if hasattr(signal, n))


class StopSignals:
  """SIGINT·SIGTERM·SIGHUP -> 깃발만 세운다. 처리기가 예외를 던지지 않으므로 dynamixel_sdk 거래(Sync Read 송신 ~ 첫 상태
  패킷 사이에 port.is_using = True)가 중간에 끊기지 않는다 (끊기면 다음 토크 끔이 COMM_PORT_BUSY로 조용히 버려졌다).
  루프는 매 반복 맨 앞에서 깃발을 보고 e-stop -> 토크 끔 확인 -> 종료. 신호가 3번 오면(루프가 멈춘 경우의 탈출구)
  KeyboardInterrupt를 던진다 (그래도 finally에서 토크 끔을 시도한다)."""

  def __init__(self):
    self.name: str | None = None
    self.count = 0
    self._old: dict = {}

  def _handler(self, signum, frame) -> None:
    self.count += 1
    if self.name is None:
      self.name = signal.Signals(signum).name
    if self.count >= 3:
      raise KeyboardInterrupt(f"{self.name} x{self.count}")

  def install(self) -> bool:
    """주 스레드에서만 가능 (다른 스레드에서 부르면 아무것도 안 하고 False)."""
    if threading.current_thread() is not threading.main_thread():
      return False
    for sg in STOP_SIGNALS:
      self._old[sg] = signal.signal(sg, self._handler)
    return True

  def restore(self) -> None:
    for sg, h in self._old.items():
      signal.signal(sg, h if h is not None else signal.SIG_DFL)
    self._old = {}


def _ok(res) -> bool:
  """백엔드 쓰기 결과: None(결과를 돌려주지 않는 백엔드)은 성공으로 본다."""
  return res is None or bool(res)


class ControlLoop:
  def __init__(self, backend: RobotBackend, ctrl: Controller, safety: SafetyMonitor, teleop,
               rate_hz: float = 50.0, max_seconds: float | None = None, start_pose: str = "walk",
               soft_start: bool = True, print_every_s: float = 5.0, realtime: bool | None = None,
               log: bool = True, handle_signals: bool = True, log_path: str | Path | None = None,
               log_chunk_steps: int = 1500):
    self.b, self.ctrl, self.safety, self.teleop = backend, ctrl, safety, teleop
    self.period = 1.0 / rate_hz
    self.max_seconds = max_seconds
    self.start_pose = start_pose
    self.soft_start = soft_start
    self.print_every_s = print_every_s
    self.realtime = backend.realtime if realtime is None else realtime
    self.stats = LoopStats()
    # 스텝마다 센서·프레임·행동 기록. log_path 없음: 메모리 (시험용), 있음: float32 청크로 디스크에 (StepLog)
    self.log_enabled = log or log_path is not None
    self.steplog = StepLog(log_path, log_chunk_steps)
    self.log = self.steplog.mem
    self.saved_log: Path | None = None
    self.handle_signals = handle_signals
    self.signals = StopSignals()
    self.teleop_errors = 0
    self.torque_off_confirmed: bool | None = None   # 끝낼 때 토크 끔이 확인됐는지 (시험·로그용)
    self.safe_off_retries = 0                        # SAFE에서 토크 끔을 다시 보낸 횟수

  def _log(self, **kw) -> None:
    if not self.log_enabled:
      return
    self.steplog.add(**kw)

  def _final_torque_off(self, tries: int = 5) -> bool:
    """끝낼 때: 토크 끔이 확인될 때까지 몇 번 다시 보낸다. 확인 못 하면 크게 알린다 (물리 차단 스위치)."""
    for k in range(tries):
      try:
        if _ok(self.b.set_torque(False)):
          return True
      except Exception as e:          # noqa: BLE001  (끝내는 길에서는 무엇이든 다음 시도로)
        print(f"토크 끔 {k + 1}회 실패: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
      time.sleep(0.01)
    print("!!! 서보 토크 끔을 확인하지 못함: 서보 5 V 전원을 직접 끊을 것 (물리 차단 스위치) !!!", file=sys.stderr, flush=True)
    return False

  def run(self) -> dict:
    b, ctrl, safety = self.b, self.ctrl, self.safety
    sig = self.signals
    if self.handle_signals:
      sig.install()
    torque_on, off_ok, p_now = False, False, None
    t_note = 0.0
    opened = False
    off_fail = 0
    try:
      b.open()
      opened = True
      bus = getattr(b, "bus", None)
      self.stats.info = getattr(bus, "fast_info", "") if bus is not None else ""
      if self.stats.info and ctrl.verbose:
        print("빠른 읽기:", self.stats.info, flush=True)
      s = b.read()
      t_note = s.t
      ctrl.start(s, self.start_pose, soft=self.soft_start)
      next_tick = time.perf_counter()
      last_tick, last_print, t0 = None, s.t, s.t
      while True:
        if sig.name is not None:             # 신호는 거래 사이(여기)에서만 처리한다
          ctrl.estop(f"신호 {sig.name}")
          ctrl.force_safe(s.t, f"신호 {sig.name}: e-stop")
          ctrl.note(s.t, f"{sig.name}: 토크 끔 확인 후 종료")
          break
        w0 = time.perf_counter()
        s = b.read()
        t_note = s.t
        w1 = time.perf_counter()
        fault = safety.check_sensors(s, torque_on)
        if fault and ctrl.state != State.SAFE:
          ctrl.force_safe(s.t, f"안전: {fault}")
        for tw, msg in safety.pop_warnings():
          ctrl.note(tw, f"경고: {msg}")
        try:                                 # 조종기 입력 오류(오타 등)로 루프가 멈추면 로봇이 떨어진다 -> 경고만
          self.teleop.poll(s.t, ctrl)
        except Exception as e:               # noqa: BLE001
          self.teleop_errors += 1
          ctrl.note(s.t, f"경고: 조종기 명령 무시 ({type(e).__name__}: {e})")
        if safety.fault and ctrl.state != State.SAFE:      # 조종기 e-stop은 같은 루프에서 바로 SAFE
          ctrl.force_safe(s.t, f"안전: {safety.fault}")
        goal = ctrl.step(s)
        if goal is not None and safety.check_command(ctrl.last_action, goal):
          ctrl.force_safe(s.t, f"안전: {safety.fault}")
          goal = None
        w2 = time.perf_counter()
        if ctrl.state == State.SAFE:
          if torque_on or not off_ok:        # 토크 끔이 확인될 때까지 매 루프 다시 보낸다
            if not off_ok and not torque_on:
              self.safe_off_retries += 1
            torque_on = False
            off_ok = _ok(b.set_torque(False))
            off_fail = 0 if off_ok else off_fail + 1
            if not off_ok and off_fail % 50 == 1:   # 처음과 그 뒤 1 s마다만 기록
              ctrl.note(s.t, f"경고: 토크 끔 미확인 ({off_fail}회) -> 다음 루프에 다시 보냄")
        elif goal is not None:
          p = ctrl.desired_p_gain(s.t)
          if not torque_on:                  # 시작·SAFE 해제: 지금 위치를 목표로 쓰고 토크 켬
            # 하드웨어: 워치독 해제 -> P -> Goal -> Goal 다시 읽어 확인 -> 토크 켬 -> 확인 (HardwareBackend.torque_on)
            ok = _ok(b.torque_on(s.joint_pos, p))
            safety.note_write(ok)
            if ok:
              torque_on, off_ok, p_now = True, False, p
          if torque_on:
            if p != p_now:
              ok_p = _ok(b.set_p_gain(p))
              safety.note_write(ok_p)
              if ok_p:                       # 실패하면 다음 루프에 다시 보낸다
                p_now = p
            safety.note_write(_ok(b.write_goal(goal)))
        w3 = time.perf_counter()
        house = getattr(b, "housekeeping", None)
        if house is not None:                # 느린 레지스터 읽기: 쓰기 뒤 남는 시간에 (결과는 다음 SensorState에)
          house()
        w4 = time.perf_counter()
        period = 0.0
        if self.realtime:
          if last_tick is not None:
            period = w0 - last_tick
            if safety.check_period(period) and ctrl.state != State.SAFE:
              ctrl.force_safe(s.t, f"안전: {safety.fault}")
          last_tick = w0
        row = self.stats.add((w1 - w0) * 1e3, (w2 - w1) * 1e3, (w3 - w2) * 1e3, period * 1e3, (w4 - w3) * 1e3,
                             read_fail=not s.comm_ok, imu_age_ms=float(s.imu_age) * 1e3)
        ld = safety.load
        nan15 = np.full(15, np.nan)
        self._log(t=s.t, state=STATE_CODES[ctrl.state], q=s.joint_pos, dq=s.joint_vel, g=s.gravity_b,
                  gyro=s.gyro_b,
                  goal=goal if goal is not None else np.full(15, np.nan),
                  action=ctrl.last_action if ctrl.last_action is not None else np.full(15, np.nan),
                  est=np.pad(ctrl.last_est, (0, 5 - len(ctrl.last_est))) if ctrl.last_est is not None
                  else np.full(5, np.nan),
                  frame=ctrl.last_frame if ctrl.last_action is not None else np.full(85, np.nan),
                  phase=ctrl.clock.phase, pair=ctrl.clock.support_pair,
                  current=s.current if s.current is not None else nan15,
                  pwm=s.pwm if s.pwm is not None else nan15,
                  tau_est=ld.tau.copy(), tau_rms=ld.rms.copy(), temp_rise_est=ld.d_temp.copy(),
                  temperature=s.temperature if s.temperature is not None else nan15,
                  voltage=s.voltage if s.voltage is not None else nan15,
                  p_gain=p_now if (torque_on and p_now is not None) else 0,
                  imu_age=float(s.imu_age),
                  dq_fd=s.joint_vel_fd if s.joint_vel_fd is not None else nan15,
                  **({"timing_row": np.asarray(row)} if self.steplog.path is not None else {}),
                  **{f"truth_{k}": v for k, v in s.truth.items()})
        if s.t - last_print >= self.print_every_s:
          last_print = s.t
          if ctrl.verbose:
            print(f"{s.t:7.2f}s  [{ctrl.state}] {self.stats.summary(last=int(self.print_every_s / self.period))}",
                  flush=True)
        b.advance()
        if getattr(self.teleop, "done", False):
          break
        if self.max_seconds is not None and s.t - t0 >= self.max_seconds:
          ctrl.note(s.t, f"시간 종료 ({self.max_seconds:.0f} s)")
          break
        if self.realtime:
          next_tick += self.period
          dt = next_tick - time.perf_counter()
          if dt > 0.001:
            time.sleep(dt - 0.0005)
          while time.perf_counter() < next_tick:
            pass
          if dt < -self.period:              # 크게 밀리면 박자를 다시 잡는다
            next_tick = time.perf_counter()
    except KeyboardInterrupt as e:
      ctrl.note(t_note, f"KeyboardInterrupt ({e}): e-stop (토크 끔)")
    finally:
      try:
        if opened:                           # 열지도 못했으면 끌 것도 없다 (close가 열린 부분만 정리)
          self.torque_off_confirmed = self._final_torque_off()
      finally:
        try:
          b.close()
        finally:
          sig.restore()
    sm = safety.summary()
    if ctrl.verbose:
      print("루프 통계:", self.stats.summary(), flush=True)
      vmin = sm["voltage_min_seen"]
      print(f"안전 정리: 최고 관절 속도 Present Velocity {sm['peak_vel']:.2f} / 위치 차분 {sm['peak_vel_fd']:.2f} rad/s, "
            f"IMU 나이 최대 {sm['imu_age_max_ms']:.0f} ms (> 25 ms {sm['imu_age_over_frac']:.1%}), 최저 서보 전압 "
            f"{'-' if vmin is None else f'{np.nanmin(vmin):.2f} V (관절 {int(np.nanargmin(vmin))})'}, 부하 RMS 최대 "
            f"{sm['load']['rms_max']:.3f} N·m, 멈춤 최장 {sm['load']['stall_s_peak']:.2f} s", flush=True)
    if self.steplog.path is not None:
      self.saved_log = self.steplog.finish(self._extras(sm))
      return {**self._extras(sm), "log_path": np.array(str(self.saved_log))}
    return self.arrays(sm)

  def _extras(self, sm: dict | None = None) -> dict:
    sm = sm if sm is not None else self.safety.summary()
    out = {"notes_t": np.array([t for t, _ in self.ctrl.notes]),
           "notes": np.array([m for _, m in self.ctrl.notes]),
           "timing_ms": np.asarray(self.stats.rows),
           "teleop_errors": np.array(self.teleop_errors),
           "torque_off_confirmed": np.array(bool(self.torque_off_confirmed)),
           "safe_off_retries": np.array(self.safe_off_retries),
           "peak_vel": np.array(sm["peak_vel"]), "peak_vel_fd": np.array(sm["peak_vel_fd"]),
           "imu_age_max_ms": np.array(sm["imu_age_max_ms"]),
           "voltage_min_seen": np.asarray(sm["voltage_min_seen"] if sm["voltage_min_seen"] is not None
                                          else np.full(15, np.nan), dtype=np.float64),
           "load_stall_s_peak": np.array(sm["load"]["stall_s_peak"])}
    return out

  def arrays(self, sm: dict | None = None) -> dict:
    out = self.steplog.arrays()
    out.update(self._extras(sm))
    return out


def resolve_vel_pad(rt: dict, lag_ms: float | None, policy: str | None = None, spec: dict | None = None) -> int:
  """runtime.yaml 관절 속도 패딩 -> 정수 (정책별). 값: obs.joint_vel_pad_per_policy.<정책>가 있으면 그것, 없으면
  obs.joint_vel_pad_steps. 0 / 1 / auto.
  auto: 측정 지연 lag_ms(hw_check vel_lag, sim은 백엔드 센서 지연) + 패딩 p x step_dt가 학습 지연 범위
  [min_lag, max_lag] x step_dt (정책 json obs.train_delays.joint_vel)에 가장 가깝게 되는 p (0~2, 같으면 작은 쪽).
  학습 20 ms 고정이면 10 ms 미만일 때만 1 (예전 규칙과 같음), 학습 20~40 ms면 20 ms 미만일 때 1 (2026-11-28).
  json이 없거나 학습 지연 정보가 없으면 obs.joint_vel_pad_below_ms(10) 미만일 때 1. 측정 없으면 0."""
  o = rt.get("obs") or {}
  per = o.get("joint_vel_pad_per_policy") or {}
  v = per.get(policy) if (policy is not None and per.get(policy) is not None) else o.get("joint_vel_pad_steps", 0)
  if isinstance(v, str):
    if v.strip().lower() != "auto":
      raise ValueError(f"obs.joint_vel_pad_steps {v!r}: 0 / 1 / auto 중 하나")
    if lag_ms is None:
      return 0
    if spec is None and policy is not None:
      try:
        spec = load_policy_spec(policy)
      except OSError:
        spec = None
    d = ((spec or {}).get("obs", {}).get("train_delays") or {}).get("joint_vel") if spec else None
    if d is not None and "step_dt" in spec:
      dt_ms = float(spec["step_dt"]) * 1e3
      lo, hi = float(d["min_lag"]) * dt_ms, float(d["max_lag"]) * dt_ms
      dist = [max(lo - (float(lag_ms) + k * dt_ms), (float(lag_ms) + k * dt_ms) - hi, 0.0) for k in range(3)]
      return int(min(range(3), key=lambda k: (round(dist[k], 6), k)))
    below = float(o.get("joint_vel_pad_below_ms", 10.0))
    return 1 if float(lag_ms) < below else 0
  return int(v or 0)


def build_controller(models_dir: Path, rt_cfg: dict, safety: SafetyMonitor, seed: int | None = None,
                     verbose: bool = True, policies=POLICY_NAMES, servo_limits: dict | None = None,
                     vel_lag_ms: float | None = None) -> Controller:
  """servo_limits: 서보 Min/Max Position Limit [rad] (실기). 관절 목표 자르기에 더한다 (보통 json target_clip과 같음).
  vel_lag_ms: 관절 속도 센서 지연 [ms] (실기: servo.yaml velocity_lag_ms, sim: 백엔드 지연). 'auto' 패딩을 정책별로
  이 값으로 고른다 (예전: auto가 조용히 0이 됐다)."""
  margin = float(rt_cfg["machine"].get("joint_limit_margin", 0.0))
  pads = {n: resolve_vel_pad(rt_cfg, vel_lag_ms, n, load_policy_spec(n, models_dir)) for n in policies}
  slots = {n: PolicySlot(n, Path(models_dir), margin, pads[n], servo_limits) for n in policies}
  ctrl = Controller(slots, rt_cfg, safety, np.random.default_rng(seed), verbose)
  ctrl.joint_vel_pad = pads                       # {정책: 패딩 스텝}
  ctrl.vel_lag_ms = vel_lag_ms
  ctrl.models_dir = Path(models_dir)
  return ctrl


def train_vel_delay_ms(spec: dict) -> float:
  """학습 때 관절 속도 관측 지연 [ms] (json obs.train_delays, 최댓값)."""
  d = (spec["obs"].get("train_delays") or {}).get("joint_vel")
  if d is None:
    d = {"max_lag": (spec["obs"].get("train_delay_policy_steps") or {}).get("joint_vel", [0, 0])[1]}
  return float(d["max_lag"]) * float(spec["step_dt"]) * 1e3


def check_servo_limits(servo: dict, specs: dict[str, dict]) -> list[str]:
  """servo.yaml position_limits_rad(서보 Min/Max Position Limit)가 정책 json action.target_clip(학습 범위)과 같은지."""
  from .hardware import joint_type_limits
  out = []
  table = servo.get("position_limits_rad")
  for name, spec in specs.items():
    tc = spec["action"].get("target_clip")
    if table is None:
      out.append("servo.yaml position_limits_rad 없음")
      break
    lim = joint_type_limits(table, spec["joint_names"])
    if tc is None:
      out.append(f"{name}: json action.target_clip 없음 (예전 체크포인트: 학습 때 목표를 자르지 않음)")
    elif not (np.allclose(lim["lower"], tc["lower"], atol=1e-6) and np.allclose(lim["upper"], tc["upper"], atol=1e-6)):
      out.append(f"{name}: 서보 위치 한계 {table} != 학습 관절 목표 범위 (json target_clip)")
  return out


LAG_LIMIT_FILE = "biped_vel_lag_limit.json"


def biped_vel_lag_limit(rt: dict, specs: dict[str, dict], models_dir: Path | str = MODELS_DIR) -> tuple[float, str]:
  """biped(일어서기 포함)를 허용하는 정책이 보는 관절 속도 지연 상한 [ms] -> (상한, 근거).

  상한 = min(machine.biped_max_vel_lag_ms (35, 학습 20 ms 가정의 바깥 한계), 측정 한계). 측정 한계는
  models/biped_vel_lag_limit.json (tests/test_d_sim2sim.py --lag-sweep: sim2sim 일어서기 -> 2족 5 s 서 있음 비율이
  기준(85%) 이상인 가장 큰 지연)이고 지금 biped.json과 같은 체크포인트일 때만 쓴다. 없거나 다르면
  machine.biped_vel_lag_default_ms (20 = 학습 값). sim2sim 5 s 서 있음 (기준 85%): biped model_27000 20 ms 63/64, 25 ms 58/64,
  30 ms 54/64 / model_28200 (32 seed) 20 ms 32/32, 25 ms 27/32, 30 ms 23/32."""
  import json
  m = rt["machine"]
  cap = float(m.get("biped_max_vel_lag_ms", 35.0))
  default = float(m.get("biped_vel_lag_default_ms", 20.0))
  spec = specs.get("biped")
  f = Path(models_dir) / LAG_LIMIT_FILE
  if spec is not None and f.exists():
    d = json.loads(f.read_text())
    if d.get("checkpoint") == spec.get("checkpoint") and d.get("iteration") == spec.get("iteration"):
      meas = d.get("max_vel_lag_ms")
      if meas is None:
        return -1.0, (f"sim2sim 측정 ({f.name}, it {d.get('iteration')}): 잰 지연 {d.get('lags_ms')} 모두 기준 "
                      f"{d.get('threshold')} 미달")
      return min(cap, float(meas)), (f"sim2sim 측정 {float(meas):.0f} ms ({f.name}, it {d.get('iteration')}, "
                                     f"MuJoCo {d.get('mujoco')}) 와 상한 {cap:.0f} ms 중 작은 값")
    return min(cap, default), (f"{f.name}가 다른 체크포인트 (it {d.get('iteration')} != {spec.get('iteration')}) -> "
                               f"기본 {default:.0f} ms")
  return min(cap, default), f"sim2sim 지연 한계 미측정 ({f.name} 없음) -> 기본 {default:.0f} ms"


def gate_hardware(rt: dict, servo: dict, ctrl: Controller, allow_unverified_imu: bool = False) -> None:
  """실기에서만: 확인되지 않은 센서 규약·지연이 있으면 해당 정책 시작을 막는다 (상태 기계가 HOLD에서 보류).

  - IMU: runtime.yaml imu.verified (hw_check.py imu --tilt 통과 후 true) 가 아니면 모든 정책 보류.
  - 관절 속도 지연: servo.yaml velocity_lag_ms (hw_check.py vel_lag 측정값) + biped 패딩(x 20 ms) = biped가 보는 지연.
    학습은 20 ms (1 정책 스텝). 측정이 없거나 biped_vel_lag_limit() 상한을 넘으면 biped(일어서기 포함) 보류.
    상한은 sim2sim 측정(체크포인트마다 test_d --lag-sweep)이 있으면 그 값, 없으면 20 ms (= 학습 값. 30·35 ms는 sim2sim에서
    72~84% / 62~78%만 서 있었다)."""
  m = ctrl.machine.cfg
  verified = bool(rt["imu"].get("verified", False))
  m["imu_verified"] = verified or allow_unverified_imu
  if not verified:
    ctrl.note(0.0, "IMU 미확인 (imu.verified: false)" + (" - --allow-unverified-imu로 무시" if allow_unverified_imu
                                                         else " -> 정책 시작 보류. hw_check.py imu --tilt"))
  lag = servo.get("velocity_lag_ms")
  pads = getattr(ctrl, "joint_vel_pad", {}) or {}
  pad = int(pads.get("biped", 0)) if isinstance(pads, dict) else int(pads)
  step_ms = float(ctrl.step_dt) * 1e3
  lim, why = biped_vel_lag_limit(rt, ctrl.specs, getattr(ctrl, "models_dir", MODELS_DIR))
  m["biped_vel_lag_limit_ms"] = lim
  spec = ctrl.specs.get("biped") or next(iter(ctrl.specs.values()))
  train = train_vel_delay_ms(spec)
  eff = None if lag is None else float(lag) + pad * step_ms
  if eff is None or eff > lim:
    m["allow_biped"] = False
    m["biped_block_reason"] = (f"관절 속도 지연 {'미측정' if lag is None else f'{float(lag):.1f} ms + 패딩 {pad * step_ms:.0f} ms'} "
                               f"(학습 {train:.0f} ms, 허용 상한 {lim:.0f} ms: {why}. hw_check.py vel_lag -> "
                               "servo.yaml velocity_lag_ms)")
    ctrl.note(0.0, f"2족 보류: {m['biped_block_reason']}")
  else:
    ctrl.note(0.0, f"관절 속도 지연: 측정 {float(lag):.1f} ms + biped 패딩 {pad} 스텝 = {eff:.0f} ms (학습 {train:.0f} ms, "
                   f"허용 상한 {lim:.0f} ms: {why})")
    if eff < 10.0:
      ctrl.note(0.0, "참고: biped가 보는 관절 속도가 학습(20 ms)보다 신선함. sim2sim에서 biped는 신선한 쪽(0~10 ms)이 "
                     "20 ms보다 나빠지지 않았다 (10 ms + 패딩 1 = 30 ms는 나빠짐) -> biped 패딩 0 권장")


def parse_delay(s: str) -> tuple[float, float]:
  lo, _, hi = s.partition("-")
  return float(lo), float(hi or lo)


def main(argv=None) -> dict:
  ap = argparse.ArgumentParser(description="unistar 50 Hz 제어 루프")
  ap.add_argument("--backend", choices=("sim", "hw"), default="sim")
  ap.add_argument("--scenario", default="standup", help=f"{', '.join(SCENARIOS)} 또는 stdin")
  ap.add_argument("--seconds", type=float, default=None, help="최대 실행 시간")
  ap.add_argument("--models", default=str(MODELS_DIR))
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--log", default=None, help="로그 저장 경로 (.npz): 관측 프레임·행동·목표·센서 (sim 재생 비교용)")
  ap.add_argument("--allow-roll", action="store_true", help="ROLL 진입 허용 (실기: 사람이 ROLL_POSE로 세워 잡은 상태)")
  ap.add_argument("--start", default=None, help="sim 시작 자세 prone/biped/roll (기본: 시나리오 값)")
  ap.add_argument("--realtime", action="store_true", help="sim을 벽시계 속도로 (뷰어와 함께)")
  ap.add_argument("--viewer", action="store_true", help="sim: MuJoCo 뷰어")
  ap.add_argument("--delay-ms", default="10-30", help="sim: 명령 지연 [ms], 예: 20 또는 10-30 (학습 DR 2~6 물리 스텝)")
  ap.add_argument("--delay-hold", type=float, default=0.9,
                  help="sim: 물리 스텝마다 지연을 그대로 둘 확률 (학습 delay_hold_prob 0.9)")
  ap.add_argument("--vel-lag-ms", type=float, default=20.0,
                  help="sim: 관절 속도 센서 지연 [ms] (5 ms 단위, 기본 20 = 학습 1 정책 스텝. 실기 XL330 약 30 ms)")
  ap.add_argument("--grav-lag-ms", type=float, default=0.0, help="sim: IMU 중력·자이로 지연 [ms] (학습 0~20 ms)")
  ap.add_argument("--delay-reset-zero", action="store_true",
                  help="sim: 명령 지연을 학습 리셋처럼 0에서 시작 (DelayBuffer.reset, SPEC 2장 리셋 직후 과도 구간)")
  ap.add_argument("--encoder-bias", type=float, default=0.0, help="sim: 엔코더 영점 오차 U(±b) [rad]")
  ap.add_argument("--log-chunk-steps", type=int, default=1500, help="--log 청크 크기 [스텝] (디스크에 나눠 씀)")
  ap.add_argument("--set", nargs="*", default=[], help="runtime.yaml 덮어쓰기, 예: machine.stood_up_hold_steps=8")
  ap.add_argument("--quiet", action="store_true")
  ap.add_argument("--allow-unverified-imu", action="store_true",
                  help="hw: imu.verified가 false여도 정책 시작 허용 (위험: 기울기 부호·규약 미확인)")
  args = ap.parse_args(argv)

  rt = load_config("runtime")
  if args.scenario == "stdin":
    keep = float((rt.get("teleop") or {}).get("stdin_keepalive_s") or 0.0)
    teleop, start, sc_set = StdinOperator(keepalive_s=keep), (args.start or "prone"), []
  else:
    sc = SCENARIOS[args.scenario]
    teleop, start, sc_set = ScriptOperator(sc["events"], args.scenario), (args.start or sc["start"]), sc.get("set", [])
  if args.backend == "sim" and start == "roll":
    rt["machine"]["allow_roll"] = True       # sim: ROLL_POSE로 세워서 시작 (실기에서 사람이 잡은 상태 대신)
  if args.allow_roll:
    rt["machine"]["allow_roll"] = True
  apply_overrides(rt, list(sc_set) + list(args.set))     # 시나리오 설정, 그다음 명령줄 설정
  hold_pose = "roll" if start == "roll" else "walk"
  safety = SafetyMonitor(rt["safety"])
  servo = load_config("servo") if args.backend == "hw" else None
  lag_ms = args.vel_lag_ms if args.backend == "sim" else servo.get("velocity_lag_ms")
  servo_limits = None
  if args.backend == "hw":
    from .hardware import joint_type_limits
    names = load_policy_spec("walk", Path(args.models))["joint_names"]
    servo_limits = joint_type_limits(servo["position_limits_rad"], names) if servo.get("position_limits_rad") else None
    bad_p = check_p_gain(rt, servo)
    if bad_p:
      raise SystemExit(bad_p)
  ctrl = build_controller(Path(args.models), rt, safety, args.seed, verbose=not args.quiet, servo_limits=servo_limits,
                          vel_lag_ms=lag_ms)
  spec = ctrl.slots["walk"].spec if "walk" in ctrl.slots else next(iter(ctrl.specs.values()))
  prov = [n for n, sp in ctrl.specs.items() if sp.get("provisional")]
  if prov:
    ctrl.note(0.0, f"경고: 학습 중 중간 체크포인트(provisional) {prov} - 품질 미확인")
  ctrl.note(0.0, f"관절 속도 관측 패딩 (정책별) {ctrl.joint_vel_pad} (센서 지연 "
                 f"{'미측정' if lag_ms is None else f'{float(lag_ms):.0f} ms'}, 학습 {train_vel_delay_ms(spec):.0f} ms)")

  if args.backend == "sim":
    import sys
    from . import DEPLOY_DIR
    sys.path.insert(0, str(DEPLOY_DIR))
    from sim2sim.backend import MujocoBackend
    backend = MujocoBackend(start=start, delay_ms=parse_delay(args.delay_ms), delay_hold=args.delay_hold,
                            encoder_bias=args.encoder_bias, seed=args.seed, viewer=args.viewer,
                            wall_clock=args.realtime, vel_delay_steps=int(round(args.vel_lag_ms / 5.0)),
                            grav_delay_steps=int(round(args.grav_lag_ms / 5.0)),
                            delay_reset_zero=args.delay_reset_zero)
    soft = start == "prone"
  else:
    from .hardware import HardwareBackend
    bad = check_servo_limits(servo, ctrl.specs)
    if bad:
      raise SystemExit("서보 위치 한계가 학습 관절 목표 범위와 다름 -> 시작 안 함:\n  " + "\n  ".join(bad))
    gate_hardware(rt, servo, ctrl, allow_unverified_imu=args.allow_unverified_imu)
    backend = HardwareBackend(servo, rt["imu"], spec["joint_names"], spec["joint_limits"])
    soft = True
  loop = ControlLoop(backend, ctrl, safety, teleop, rate_hz=float(rt["loop"]["rate_hz"]),
                     max_seconds=args.seconds, start_pose=hold_pose, soft_start=soft,
                     print_every_s=float(rt["loop"]["print_every_s"]), log=False, log_path=args.log,
                     log_chunk_steps=args.log_chunk_steps)
  out = loop.run()
  if args.log:
    print("로그 저장:", loop.saved_log)
  return out


def check_p_gain(rt: dict, servo: dict) -> str | None:
  """서보 P 값은 두 곳: servo.yaml registers.position_p_gain (부팅 때 쓰고 확인) / runtime.yaml gains.p_high
  (부드러운 시작 뒤 루프가 쓰는 값). 다르면 실기를 시작하지 않는다 (한쪽만 바꾸면 학습 강성의 2배 등으로 돈다)."""
  p_reg = (servo.get("registers") or {}).get("position_p_gain")
  p_high = int(rt["gains"]["p_high"])
  if p_reg is not None and int(p_reg) != p_high:
    return (f"P 게인 불일치: servo.yaml registers.position_p_gain {p_reg} != runtime.yaml gains.p_high {p_high} "
            "-> 시작 안 함 (hw_check.py pgain 결과로 두 값을 같이 바꿀 것)")
  return None
