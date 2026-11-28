"""deploy/tests 공통 도구: 경로, 결과 판정·출력, mjlab env 준비(학습 때 설정에 맞추기), 명령 주입.

테스트는 모두 저장소 루트에서 스크립트로 실행한다 (pytest 없음, 결과는 마지막 'RESULT' 줄 + --json 파일):
  env -u PYTHONPATH ~/miniconda3/envs/mjlab/bin/python deploy/tests/test_a_export_parity.py
mjlab을 쓰는 함수(make_env 등)는 안에서 import한다 (test_d는 torch·mjlab 없이 CPU MuJoCo env에서도 돈다).
"""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np

DEPLOY = Path(__file__).resolve().parents[1]
ROOT = DEPLOY.parent
for _p in (str(DEPLOY),):
  if _p not in sys.path:
    sys.path.insert(0, _p)

POLICIES = ("walk", "roll", "biped", "posture")


# ---- 결과

class Result:
  """판정 항목(check)과 숫자(num)를 모아 마지막에 PASS/FAIL을 낸다."""

  def __init__(self, name: str, gating: bool = True):
    self.name = name
    self.gating = gating            # False: 모든 check가 정보용 (민감도 실행)
    self.checks: list[dict] = []
    self.numbers: dict = {}
    self.notes: list[str] = []

  def check(self, label: str, value: float, limit: float, op: str = "<=", gate: bool = True) -> bool:
    """gate=False: 판정에 넣지 않는 '알려진 차이'(학습 쪽 문제로 배포에서 못 고치는 것) / 민감도 정보.
    결과에는 그대로 남고 RESULT 줄에 따로 표시된다."""
    value = float(value)
    ok = {"<=": value <= limit, "<": value < limit, ">=": value >= limit, ">": value > limit,
          "==": value == limit}[op] and math.isfinite(value)
    gate = gate and self.gating
    self.checks.append({"label": label, "value": value, "limit": limit, "op": op, "ok": bool(ok), "gate": gate})
    tag = ("ok" if ok else "FAIL") if gate else ("info-ok" if ok else "KNOWN-GAP")
    print(f"  [{tag}] {label}: {value:.4g} {op} {limit:.4g}", flush=True)
    return ok

  def num(self, key: str, value) -> None:
    self.numbers[key] = value

  def note(self, msg: str) -> None:
    self.notes.append(msg)
    print("  note:", msg, flush=True)

  @property
  def passed(self) -> bool:
    gated = [c for c in self.checks if c["gate"]]
    return (bool(gated) or not self.gating) and all(c["ok"] for c in gated)

  def finish(self, json_path: str | None = None) -> int:
    gaps = [c["label"] for c in self.checks if not c["gate"] and not c["ok"]]
    out = {"test": self.name, "passed": self.passed, "checks": self.checks, "numbers": self.numbers,
           "notes": self.notes, "known_gaps": gaps}
    if json_path:
      Path(json_path).parent.mkdir(parents=True, exist_ok=True)
      with open(json_path, "w") as f:
        json.dump(out, f, indent=1, ensure_ascii=False, default=_jsonable)
    fails = [c["label"] for c in self.checks if c["gate"] and not c["ok"]]
    status = ("PASS" if self.passed else "FAIL") if self.gating else "INFO"
    print(f"RESULT {self.name}: {status}" + (f" (실패: {fails})" if fails else "")
          + (f" (알려진 차이/정보: {gaps})" if gaps else ""), flush=True)
    return 0 if self.passed else 1


def _jsonable(x):
  if isinstance(x, (np.floating, np.integer)):
    return x.item()
  if isinstance(x, np.ndarray):
    return x.tolist()
  return str(x)


def term_bounds(spec: dict) -> dict[str, tuple[int, int]]:
  """정책 입력 [history x 85] (항목 우선) 안에서 항목별 구간."""
  h = int(spec["obs"]["history_length"])
  out, s = {}, 0
  for name, dim in spec["obs"]["terms"]:
    out[name] = (s * h, (s + dim) * h)
    s += dim
  return out


# ---- mjlab (GPU)

def mjlab_setup():
  """unistar_rl 과제 등록 (mjlab env 전용)."""
  if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
  import unistar_rl  # noqa: F401


def _resolve_clip(patterns, joint_names):
  import re
  if not patterns:
    return None
  lo, hi = [], []
  for n in joint_names:
    r = next((v for k, v in patterns.items() if re.fullmatch(k, n)), (-1e9, 1e9))
    lo.append(float(r[0]))
    hi.append(float(r[1]))
  return {"lower": lo, "upper": hi}


def match_training(cfg, spec: dict, obs_delays: str = "off") -> None:
  """기준 sim을 배포 비교용으로 맞춘다 (unistar_rl은 다른 작업이 계속 고치고 있다). 관측 잡음은 play 설정이 끈다.
  - 관절 목표 자르기: json action.target_clip(학습 값)과 env 설정이 같아야 한다 (다르면 오류).
    json에 없으면(예전 체크포인트) env 자르기도 끈다.
  - 관측 지연 obs_delays:
      'off'       모든 actor 관측 지연 끔. 런타임 ObsBuilder 기본(지연 흉내 없음)과 같은 정의로 계산 경로를 비교한다.
      'joint_vel' 관절 속도 지연만 학습 최소값(1 스텝) 고정으로. ObsBuilder joint_vel_pad_steps=1과 비교 (패딩 계산 경로 확인).
                  학습이 1~2 스텝 무작위여도 비교는 1 스텝 고정 (2026-11-28).
                  중력 지연은 무작위(0~1 스텝, 64스텝마다 다시 뽑음)라 끈다.
      'train'     json obs.train_delays(그 체크포인트의 학습 값)를 env에 그대로 넣는다. 성능 기준값용 (mjlab 기준 속도 등).
                  지금 코드의 기본값과 학습 값이 다를 수 있다 (롤링 v2는 관절 속도 1 스텝 고정으로 학습, 코드는 1~2)."""
  a = cfg.actions["joint_pos"]
  jn = list(spec["joint_names"])
  mode_act = hasattr(a, "target_clip")
  env_clip = _resolve_clip(a.target_clip if mode_act else a.clip, jn)
  tc = spec["action"].get("target_clip")
  if tc is None:
    a.clip = None
    if mode_act:
      a.target_clip = None
  elif env_clip != tc:
    raise AssertionError(f"env 관절 목표 자르기 {env_clip} != json target_clip {tc}")
  terms = cfg.observations["actor"].terms
  td = spec["obs"].get("train_delays") or {}
  for name, t in terms.items():
    want = td.get(name, {"min_lag": 0, "max_lag": 0})
    if obs_delays == "train":
      t.delay_min_lag, t.delay_max_lag = want["min_lag"], want["max_lag"]
      for k in ("update_period", "hold_prob", "per_env_phase"):
        if k in want:
          setattr(t, f"delay_{k}", want[k])
    elif obs_delays == "joint_vel" and name == "joint_vel":
      t.delay_min_lag = t.delay_max_lag = want["min_lag"]
      t.delay_update_period = 0
    else:
      t.delay_min_lag = t.delay_max_lag = 0
  assert cfg.observations["actor"].enable_corruption is False, "play 설정인데 관측 잡음이 켜져 있음"
  names = list(terms.keys())
  want = [n for n, _ in spec["obs"]["terms"]]
  assert names == want, f"관측 항목이 json과 다름: {names} != {want}"


def make_env(policy: str, n: int, device: str = "cuda:0", task: str | None = None, edit=None,
             obs_delays: str = "off"):
  """play 설정 env (+ 배포 비교 설정 match_training, edit(cfg)로 추가 수정) -> (spec, cfg, env, wrapper)."""
  mjlab_setup()
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.rl import RslRlVecEnvWrapper
  from mjlab.tasks.registry import load_env_cfg
  from unistar_runtime.config import load_policy_spec

  spec = load_policy_spec(policy)
  cfg = load_env_cfg(task or spec["load_task"], play=True)
  cfg.scene.num_envs = n
  match_training(cfg, spec, obs_delays)
  if edit is not None:
    edit(cfg)
  env = ManagerBasedRlEnv(cfg, device=device)
  return spec, cfg, env, RslRlVecEnvWrapper(env)


def torch_policy(policy: str, w, device: str = "cuda:0", task: str | None = None):
  """체크포인트 -> torch 추론 정책 (학습 runner 그대로)."""
  from dataclasses import asdict

  from mjlab.rl import MjlabOnPolicyRunner
  from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
  from unistar_runtime.config import load_policy_spec

  spec = load_policy_spec(policy)
  task = task or spec["load_task"]
  runner = (load_runner_cls(task) or MjlabOnPolicyRunner)(w, asdict(load_rl_cfg(task)), device=device)
  runner.load(str(ROOT / spec["checkpoint"]), load_cfg={"actor": True}, strict=True, map_location=device)
  return runner.get_inference_policy(device=device)


def t2n(t) -> np.ndarray:
  return t.detach().cpu().numpy().astype(np.float64)


class CommandDriver:
  """env의 명령 재샘플링을 가로채 학습 범위(json commands) 안의 '조종기 명령'을 넣는다.

  - 모든 재샘플링(리셋 포함)에서 twist·behavior를 같이 새로 뽑고(raw[i]), env 자체 재샘플링은 막는다
    (time_left = 1e9). 바꾸고 싶을 때 trigger(ids) -> 다음 env 스텝의 명령 계산에서 바뀐다
    (학습 때 재샘플링과 같은 위치: 그 스텝의 관측과 다음 행동 처리가 같은 명령을 본다).
  - raw[i] = (OperatorCommand, 모드 이름): 런타임 CommandLimiter -> GaitClock에 그대로 준다.
    twist는 자르기 전 값 (env는 BehaviorCommand가 보행 패턴 상한으로 제자리에서 자른다).
  fixed: 모든 env에 같은 명령 dict (None이면 무작위).
  """

  def __init__(self, env, spec: dict, rng: np.random.Generator, fixed: dict | None = None):
    from unistar_runtime.commands import MODES, OperatorCommand
    self.OperatorCommand, self.MODES = OperatorCommand, MODES
    self.env, self.spec, self.rng, self.fixed = env, spec, rng, fixed
    self.twist = env.command_manager.get_term("twist")
    self.beh = env.command_manager.get_term("behavior")
    self.gait_names = list(self.beh.gait_names)
    n = env.num_envs
    self.raw: list = [None] * n
    self.n_resample = np.zeros(n, dtype=np.int64)
    self.mode_changes = 0
    if getattr(self.beh.cfg, "speed_curriculum", False):
      # 보행 패턴 상한 = json (학습 끝 값), play 중 커리큘럼으로 바뀌지 않게
      g = spec["behavior"]["gaits"]
      import torch
      self.beh.cap_lin[:] = torch.tensor([g[k]["max_lin_vel"] for k in self.gait_names], device=self.beh.device)
      self.beh.cap_ang[:] = torch.tensor([g[k]["max_ang_vel"] for k in self.gait_names], device=self.beh.device)
      self.beh._update_speed_curriculum = lambda env_ids: None
    orig_t, orig_b = self.twist._resample_command, self.beh._resample_command

    def tw(env_ids):
      orig_t(env_ids)
      self._apply_twist(env_ids)

    def bh(env_ids):
      orig_b(env_ids)
      self._apply_behavior(env_ids)

    self.twist._resample_command = tw
    self.beh._resample_command = bh

  # -- 명령 뽑기 (json 학습 범위)
  def sample(self) -> tuple[dict, str]:
    if self.fixed is not None:
      d = dict(self.fixed)
      return d, d.pop("mode")
    r, c, p = self.rng, self.spec["commands"], self.spec["mode"]
    mode = c["modes"][int(r.integers(len(c["modes"])))]
    gait = c["gaits"][int(r.integers(len(c["gaits"])))]
    gs = self.spec["behavior"]["gaits"][gait]
    if mode == "biped":
      f_rng, d_rng = c.get("frequency", [1.5, 2.5]), c.get("duty", [0.55, 0.65])
    else:
      f_rng, d_rng = gs["frequency_range"], gs["duty_range"]
    d = dict(gait=gait, frequency=r.uniform(*f_rng), duty=r.uniform(*d_rng),
             swing_height=r.uniform(*c["swing_height"]), body_height=r.uniform(*c["body_height"]),
             pitch=r.uniform(*c["pitch"]) if mode == "walk" else 0.0,
             roll=r.uniform(*c["roll"]) if mode == "walk" else 0.0,
             step_in_place=bool(c["step_in_place_allowed"] and r.uniform() < 0.5),
             vx=0.0, vy=0.0, wz=0.0)
    t = c["twist"]
    reach = math.sqrt(sum(max(abs(a), abs(b)) ** 2 for a, b in (t.get("vx", [0, 0]), t.get("vy", [0, 0]),
                                                                  t.get("wz", [0, 0])))) if t["kind"] == "box" else 0.0
    if t["kind"] == "box" and reach > 0.08 and r.uniform() > 0.2:   # 커리큘럼 초기(범위 0)면 정지 명령만
      while True:      # 정지 판정 경계(0.02) 근처는 피한다 (float32/64 차이로 갈릴 수 있음)
        vx, vy, wz = r.uniform(*t["vx"]), r.uniform(*t["vy"]), r.uniform(*t["wz"])
        if math.sqrt(vx * vx + vy * vy + wz * wz) > 0.05:
          break
      d.update(vx=vx, vy=vy, wz=wz)
    elif t["kind"] == "roll" and r.uniform() > 0.25:
      d.update(vx=float(r.choice([-1, 1]) * r.uniform(*t["vx_abs"])), wz=r.uniform(*t["wz"]))
    del p
    return d, mode

  def _apply_twist(self, env_ids) -> None:
    tw = self.twist
    for i in env_ids.tolist():
      d, mode = self.sample()
      old = self.raw[i]
      if old is not None and old[1] != mode:
        self.mode_changes += 1
      self.raw[i] = (self.OperatorCommand(**d), mode)
      self.n_resample[i] += 1
      v = (d["vx"], d["vy"], d["wz"])
      tw.vel_command_b[i] = tw.vel_command_b.new_tensor(v)
      tw.vel_command_w[i] = tw.vel_command_b[i]
      zero = not any(v)
      tw.is_standing_env[i] = zero
      for flag in ("is_heading_env", "is_world_env", "is_forward_env"):
        getattr(tw, flag)[i] = False
    tw.time_left[env_ids] = 1e9

  def _apply_behavior(self, env_ids) -> None:
    b = self.beh
    for i in env_ids.tolist():
      op, mode = self.raw[i]
      b.mode[i] = self.MODES.index(mode)
      b.gait[i] = self.gait_names.index(op.gait)
      b.frequency[i], b.duty[i] = op.frequency, op.duty
      b.swing_height[i], b.body_height[i] = op.swing_height, op.body_height
      b.pitch[i], b.roll[i] = op.pitch, op.roll
      b.step_in_place[i] = bool(op.step_in_place)
    b.time_left[env_ids] = 1e9

  def trigger(self, ids) -> None:
    """다음 env 스텝에서 이 env들의 명령을 새로 뽑는다 (twist -> behavior 순서, 학습 재샘플링과 같은 위치)."""
    ids = list(ids)
    if ids:
      self.twist.time_left[ids] = 1e-6
      self.beh.time_left[ids] = 1e-6
