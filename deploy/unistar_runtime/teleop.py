"""조종기 (teleop): 시나리오(시간·상태 조건으로 순서대로 명령) / 표준입력 한 줄 명령.

명령 = 목표(goal: rest / walk / biped / roll_prep / roll / reset) + OperatorCommand 칸
(vx, vy, wz, gait, frequency, duty, swing_height, body_height, pitch, roll, step_in_place).
조종기는 Controller.request(goal) / Controller.set_command(**칸)만 부른다.
"""
from __future__ import annotations

import math
import sys
import threading
from dataclasses import fields as dc_fields

from .commands import OperatorCommand
from .transitions import GOALS


class ScriptOperator:
  """사건 목록을 순서대로 실행. 사건 = (조건, 명령 dict).

  조건: 숫자 s    -> 직전 사건 뒤 s초
        ("state", 상태 이름, s) -> 그 상태가 된 뒤 s초 (직전 사건 이후 기준)
  명령 dict: goal, end(True면 루프 종료), 그 밖은 OperatorCommand 칸."""

  def __init__(self, events: list, name: str = "script"):
    self.events = list(events)
    self.name = name
    self.i = 0
    self.t_last = None
    self.t_state = None
    self.done = False

  def poll(self, t: float, ctrl) -> None:
    if self.t_last is None:
      self.t_last = t
    while self.i < len(self.events):
      cond, cmd = self.events[self.i]
      if isinstance(cond, (int, float)):
        ready = t - self.t_last >= cond
      else:
        _, state, delay = cond
        if ctrl.state == state and self.t_state is None:
          self.t_state = t
        ready = self.t_state is not None and t - self.t_state >= delay
      if not ready:
        return
      self._apply(cmd, ctrl, t)
      self.i += 1
      self.t_last = t
      self.t_state = None

  def _apply(self, cmd: dict, ctrl, t: float) -> None:
    cmd = dict(cmd)
    if cmd.pop("end", False):
      self.done = True
    goal = cmd.pop("goal", None)
    if cmd:
      ctrl.set_command(**cmd)
    if goal is not None:
      ctrl.request(goal)
    ctrl.note(t, f"[{self.name}] {goal or ''} {cmd}".strip())


class StdinOperator:
  """표준입력 한 줄 명령 (별도 스레드). 예:
     walk gait=ripple vx=0.1      biped step_in_place=1      rest      estop      reset      quit

  - 잘못된 줄(오타 목표, 숫자가 아닌 값, 모르는 칸, '='가 없는 칸)은 알리고 통째로 버린다 (지금 명령 유지).
    루프를 멈추면 로봇이 떨어지므로 예외를 밖으로 내지 않는다.
  - 표준입력이 끝나면(EOF: SSH 끊김, 파이프 끝) e-stop 후 종료.
  - keepalive_s > 0: 그 시간 동안 아무 줄도 없으면 e-stop (조종자 확인용, 빈 줄도 됨). SAFE에서는 보지 않는다."""

  HEADS = GOALS + ("set", "estop", "quit")

  def __init__(self, stream=None, keepalive_s: float = 0.0, start_thread: bool = True):
    self._stream = sys.stdin if stream is None else stream
    self._lines: list[str] = []
    self._lock = threading.Lock()
    self._eof = False
    self.done = False
    self.keepalive_s = float(keepalive_s)
    self._t_line: float | None = None
    self.errors: list[str] = []
    if start_thread:
      threading.Thread(target=self._read, daemon=True).start()
    print("명령: rest | walk | biped | roll_prep | roll | reset | estop | quit | set  [키=값 ...]"
          + (f"  (keepalive {self.keepalive_s:.0f} s)" if self.keepalive_s > 0 else ""), flush=True)

  def _read(self) -> None:
    try:
      for line in self._stream:
        with self._lock:
          self._lines.append(line.rstrip("\r\n"))
    finally:
      with self._lock:
        self._eof = True

  @staticmethod
  def parse(line: str) -> tuple[str, dict]:
    """한 줄 -> (머리, 명령 칸). 틀리면 ValueError (아무것도 적용하지 않음)."""
    words = line.split()
    head, kv = words[0], words[1:]
    if head not in StdinOperator.HEADS:
      raise ValueError(f"알 수 없는 명령 {head!r} (가능: {', '.join(StdinOperator.HEADS)})")
    names = {f.name for f in dc_fields(OperatorCommand)}
    cmd = {}
    for w in kv:
      k, eq, v = w.partition("=")
      if not eq or not v:
        raise ValueError(f"'키=값' 형식이 아님: {w!r}")
      if k not in names:
        raise ValueError(f"알 수 없는 칸 {k!r} (가능: {', '.join(sorted(names))})")
      if k == "gait":
        if v not in ("wave", "crawl", "ripple"):
          raise ValueError(f"gait는 wave/crawl/ripple: {v!r}")
        cmd[k] = v
      elif k == "step_in_place":
        if v not in ("0", "1", "true", "false", "True", "False"):
          raise ValueError(f"step_in_place는 0/1: {v!r}")
        cmd[k] = v in ("1", "true", "True")
      else:
        x = float(v)
        if not math.isfinite(x):
          raise ValueError(f"{k}={v}: 유한한 숫자가 아님")
        cmd[k] = x
    return head, cmd

  def poll(self, t: float, ctrl) -> None:
    with self._lock:
      lines, self._lines = self._lines, []
      eof = self._eof
    if self._t_line is None:
      self._t_line = t
    for line in lines:
      self._t_line = t
      if not line.strip():
        continue
      try:
        head, cmd = self.parse(line)
        if head == "quit":
          self.done = True
        elif head == "estop":
          ctrl.estop("조종기 e-stop")
        else:
          if cmd:
            ctrl.set_command(**cmd)
          if head != "set":
            ctrl.request(head)
        ctrl.note(t, f"[stdin] {line}")
      except (ValueError, KeyError, TypeError) as e:
        self.errors.append(f"{line!r}: {e}")
        ctrl.note(t, f"[stdin] 무시: {line!r} ({e})")
    if eof and not lines and not self.done:
      ctrl.estop("표준입력 끝 (EOF)")
      ctrl.note(t, "[stdin] EOF -> e-stop, 종료")
      self.done = True
    elif self.keepalive_s > 0 and t - self._t_line > self.keepalive_s and ctrl.state != "safe":
      ctrl.estop(f"조종기 {self.keepalive_s:.0f} s 동안 입력 없음 (keepalive)")
      ctrl.note(t, "[stdin] keepalive 시간 초과 -> e-stop")
      self._t_line = t


# sim2sim·실기 시험용 시나리오. start: sim2sim 시작 자세 (prone / biped / roll)
SCENARIOS = {
  # 5족: 엎드림 -> 보행(ripple 전진 -> 옆 -> 회전) -> 정지
  "walk": dict(start="prone", events=[
    (0.0, dict(goal="walk", gait="ripple", frequency=1.9, duty=0.62, swing_height=0.035, body_height=0.005)),
    (("state", "walk", 1.0), dict(vx=0.15)),
    (5.0, dict(vx=0.0, vy=0.12)),
    (4.0, dict(vy=0.0, wz=0.8)),
    (4.0, dict(wz=0.0, gait="wave", frequency=1.5, duty=0.8, vx=0.1)),
    (4.0, dict(vx=0.0, goal="rest")),
    (("state", "hold", 2.0), dict(end=True)),
  ]),
  # 일어서기 -> 2족 (서기 -> 제자리 걸음 -> 걷기) -> 눕기 -> 5족 정지
  "standup": dict(start="prone", events=[
    (0.5, dict(goal="biped")),
    (("state", "biped", 3.0), dict(step_in_place=True)),
    (3.0, dict(vx=0.08)),
    (4.0, dict(vx=0.0, step_in_place=False)),
    (2.0, dict(goal="rest")),
    (("state", "hold", 2.0), dict(end=True)),
  ]),
  # 롤링: ROLL_POSE로 세운 자세에서 시작 (실기에서는 사람이 세워 잡은 상태).
  # set: 학습처럼 떨어뜨리는 순간 바로 ROLL을 켠다 (HOLD 대기 0). 땅에 선 채 0.5 s 기다린 뒤 켜면
  # sim2sim에서 16번 중 12번 넘어졌다 (정책이 학습 때 공중 상태의 첫 행동을 그대로 내서). -> README '남은 일'
  "roll": dict(start="roll", set=["machine.hold_settle_s=0"], events=[
    (0.0, dict(goal="roll", gait="wave", frequency=1.5, duty=0.8, swing_height=0.025, body_height=0.0)),
    (("state", "roll", 1.0), dict(vx=0.6)),
    (5.0, dict(vx=0.6, wz=0.5)),
    (4.0, dict(vx=0.0, wz=0.0)),
    (3.0, dict(end=True)),
  ]),
  # 전체: 보행 -> 일어서기 -> 2족 -> 눕기 -> 보행
  "full": dict(start="prone", events=[
    (0.0, dict(goal="walk", gait="ripple", frequency=1.9, duty=0.62, swing_height=0.035, body_height=0.005)),
    (("state", "walk", 1.0), dict(vx=0.12)),
    (4.0, dict(vx=0.0, goal="biped")),
    (("state", "biped", 3.0), dict(step_in_place=True)),
    (3.0, dict(step_in_place=False, goal="walk", gait="ripple", frequency=1.9, duty=0.62)),
    (("state", "walk", 1.0), dict(vx=0.1)),
    (3.0, dict(vx=0.0, goal="rest")),
    (("state", "hold", 2.0), dict(end=True)),
  ]),
}
