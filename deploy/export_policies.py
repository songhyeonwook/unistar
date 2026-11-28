"""체크포인트 4개 -> deploy/models/<mode>.npz (가중치) + <mode>.json (사양), 학습 모델 -> deploy/sim2sim/unistar_scene.xml.

    env -u PYTHONPATH ~/miniconda3/envs/mjlab/bin/python deploy/export_policies.py [--policies walk roll biped posture]
        [--num-envs 4] [--onnx] [--skip-scene]

- 정책은 학습 설정으로 env·runner를 만들고 체크포인트를 불러온다 (rl/eval_standup_handoff.py와 같은 방식).
  walk는 Unistar-Walk-Rough로 학습했지만 관측·행동이 같은 Unistar-Walk-Flat으로 불러온다 (지형 생성 생략).
- 내보낸 numpy 정책(deploy/unistar_runtime/policy.py)을 torch 추론 정책과 비교한다:
  무작위 입력 + env를 굴린 실제 관측 (최대 오차 출력, 1e-4 넘으면 실패).
- json 값의 출처: 관측·행동·명령 구조는 지금 코드의 env 설정, 학습 때 실제 값은 각 실행의 params/env.yaml로 교차 확인
  (다르면 env.yaml 값을 쓰고 경고), 커리큘럼 상태(명령 범위)는 텐서보드의 '체크포인트 iteration 이하 마지막 값'
  (SPEC 7장): walk = 보행 패턴 상한 gait_cap, biped = Curriculum/biped_progress/progress -> biped_progress_curriculum과
  같은 식으로 twist·duty·주파수·스윙 높이·제자리 걸음, roll = Curriculum/roll_progress/progress -> roll_progress_curriculum
  식으로 vx 상한·wz. 식의 매개변수는 그 실행의 params/env.yaml curriculum 칸. 로그된 값(command_scale, lin_vel_x_max 등)과
  다시 계산한 값이 다르면 경고, 진행도 < 1이면 경고 (json commands.curriculum에 기록).
- 장면: 학습 env의 MjSpec(로봇 + 평지 + 접촉·IMU 센서)에 학습 sim 옵션(dt 0.005, implicitfast, elliptic, impratio 10,
  반복 10/20)을 넣어 XML로 쓴다. dcmotor 액추에이터 값은 그대로. 메시는 unistar_description/meshes를 상대 경로로 참조.
- 관절 목표 자르기 (json action.target_clip): 학습 env 설정에서 그대로 가져온다. walk = JointPositionAction.clip
  (기준 자세 + 0.4a 뒤), 모드 정책 = ModeJointPositionAction.target_clip (δ 혼합 뒤). 학습 env.yaml 값이 기준이고
  지금 코드·robot.JOINT_TARGET_CLIP과 다르면 경고. 서보 Min/Max Position Limit(servo.yaml position_limits_rad)도 같은 값이어야 한다.
- 관측 지연 (json obs.train_delays): 학습 env.yaml의 항목별 지연(정책 스텝 단위)을 기록만 한다. 런타임은 지연을 흉내 내지 않는다
  (실기 센서 지연은 물리적으로 이미 있다). 관절 속도만 runtime.yaml obs.joint_vel_pad_steps로 0/1 스텝 패딩을 고른다 (SPEC 3.3).
- 체크포인트: walk·posture는 고정 경로, biped·roll은 가장 새 실행 폴더의 가장 새 model_*.pt (--checkpoint mode=경로로 바꿈).
  provisional(학습 중 중간 체크포인트)은 학습 상태로 정한다: 실행 폴더에 최근 live_s(600 s) 안에 쓰인 파일(events·model)이
  있고 마지막 모델(model_{시작 + max_iterations - 1}.pt, params/agent.yaml)이 아직 없으면 학습 중 -> provisional.
  --final이면 강제로 provisional 아님 (사람이 고른 체크포인트). 학습이 끝난 뒤 다시 내보내면 자동으로 provisional: false.
  예전 내보내기는 처음 한 번 models/old_<mode>.npz/json으로 남긴다.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import re
import shutil
import sys
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from tensordict import TensorDict

DEPLOY = Path(__file__).resolve().parent
ROOT = DEPLOY.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DEPLOY))
import unistar_rl  # noqa: E402,F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402
from unistar_rl.mdp import gait as G  # noqa: E402
from unistar_rl.mdp import stance as S  # noqa: E402
from unistar_rl import robot as R  # noqa: E402
from unistar_runtime.policy import NumpyPolicy  # noqa: E402

L = ROOT / "logs" / "rsl_rl"


def newest_checkpoint(exp_dir: Path, min_age_s: float = 30.0) -> Path:
  """학습 중인 실험: 가장 새 실행 폴더(이름 = 시작 시각)의 가장 새 model_*.pt (쓰는 중일 수 있는 min_age_s 안의 파일은 뺀다)."""
  now = time.time()
  runs = [d for d in exp_dir.iterdir() if d.is_dir() and re.fullmatch(r"\d{4}-\d{2}-\d{2}_\d{2}-\d{2}-\d{2}", d.name)]
  for run in sorted(runs, reverse=True):
    models = [m for m in run.glob("model_*.pt") if now - m.stat().st_mtime > min_age_s]
    if models:
      return max(models, key=lambda m: int(m.stem.split("_")[1]))
  raise FileNotFoundError(f"{exp_dir}에 체크포인트가 없음")


# mode: (학습 과제, 불러올 때 쓰는 과제, 체크포인트 (경로 또는 실험 폴더 = 가장 새 체크포인트), 학습 중일 수 있음)
#   2026-11-28 저녁 최종 (관절 목표 자르기 JOINT_TARGET_CLIP, 관측 지연 중력 0~1·관절 속도 1~2 스텝(롤링 v2·자세 v1 계열은 1),
#   명령 지연 10~30 ms, 전원 DR): 걷기 v4, 롤링 v2, 2족 v3, 자세 v2
#   이전 배포(models/old_*): walk 2026-11-27_19-18-29/model_11997, roll 2026-11-28_00-58-32/model_22595,
#   biped 2026-11-28_04-09-57/model_25996, posture 2026-11-28_04-12-56/model_9498
POLICIES = {
  "walk": ("Unistar-Walk-Rough", "Unistar-Walk-Flat", L / "unistar_walk_rough/2026-11-28_17-12-14/model_19993.pt", False),
  "roll": ("Unistar-Roll-Flat", "Unistar-Roll-Flat", L / "unistar_roll/2026-11-28_13-05-52/model_25594.pt", False),
  "biped": ("Unistar-Biped-Flat", "Unistar-Biped-Flat", L / "unistar_biped/2026-11-28_18-15-13/model_32993.pt", False),
  "posture": ("Unistar-Posture-Flat", "Unistar-Posture-Flat",
              L / "unistar_posture/2026-11-28_16-52-50/model_13496.pt", False),
}
PROVISIONAL_NOTE = ("학습이 아직 끝나지 않은 중간 체크포인트 (내보낼 때 학습 중). 계산 경로·인터페이스 시험용이며 "
                    "품질(넘어짐·속도) 판정에 쓰지 말 것. 학습이 끝나면 export_policies.py --policies <mode> --skip-scene으로 "
                    "다시 내보낸다 (끝났으면 자동으로 provisional: false).")
LIVE_S = 600.0


def training_state(run_dir: Path, ckpt: Path, live_s: float = LIVE_S) -> dict:
  """실행 폴더의 학습 상태: 마지막 모델 iteration (params/agent.yaml: resume이면 load_checkpoint iteration + max_iterations - 1),
  그 파일이 있는지, 최근 live_s 안에 쓰인 파일(events·model)이 있는지(= 학습 중)."""
  out = {"final_iteration": None, "final_present": False, "live": False, "newest_write_age_s": None}
  try:
    a = load_env_yaml(run_dir / "params" / "agent.yaml")
    start = 0
    if a.get("resume") and a.get("load_checkpoint"):
      m = re.search(r"model_(\d+)\.pt", str(a["load_checkpoint"]))
      start = int(m.group(1)) if m else 0
    fin = start + int(a.get("max_iterations", 0)) - 1
    out["final_iteration"] = fin
    out["final_present"] = (run_dir / f"model_{fin}.pt").exists()
  except Exception as e:  # noqa: BLE001
    out["agent_yaml_error"] = str(e)
  files = list(run_dir.glob("events.*")) + list(run_dir.glob("model_*.pt"))
  if files:
    age = time.time() - max(f.stat().st_mtime for f in files)
    out["newest_write_age_s"] = round(age, 1)
    out["live"] = age < live_s
  out["checkpoint_is_final"] = out["final_iteration"] is not None and ckpt.name == f"model_{out['final_iteration']}.pt"
  return out
ESTIMATOR_OUTPUTS = {
  "walk": ["imu_lin_vel_x", "imu_lin_vel_y", "imu_lin_vel_z", "foot_friction", "base_yaw_rate_body"],
  "roll": ["imu_lin_vel_x", "imu_lin_vel_y", "imu_lin_vel_z", "foot_friction", "base_yaw_rate_world"],
  "biped": ["imu_lin_vel_x", "imu_lin_vel_y", "imu_lin_vel_z", "foot_friction", "base_yaw_rate_world"],
  "posture": ["imu_lin_vel_x", "imu_lin_vel_y", "imu_lin_vel_z", "foot_friction"],
}
GAIT_DEFAULT = dict(gait="wave", frequency=1.5, duty=0.8, swing_height=0.025, body_height=0.0, pitch=0.0,
                    roll=0.0, step_in_place=False)
BIPED_DEFAULT = dict(GAIT_DEFAULT, frequency=2.0, duty=0.6)
# 체크포인트 시점 커리큘럼 최종 명령 범위 (텐서보드 마지막 값, SPEC 7장). twist kind:
#   box: 상자 범위 (walk는 학습 샘플 범위, 그 뒤 보행 패턴 상한으로 자름) / roll: 0 또는 |vx| ∈ vx_abs / zero: 항상 0
COMMANDS = {
  "walk": dict(
    modes=["walk"], gaits=["wave", "crawl", "ripple"], step_in_place_allowed=False,
    twist=dict(kind="box", vx=[-0.4, 0.4], vy=[-0.4, 0.4], wz=[-2.0, 2.0]),
    swing_height=[0.015, 0.07], body_height=[-0.01, 0.025], pitch=[-0.15, 0.15], roll=[-0.15, 0.15],
    defaults={"walk": dict(GAIT_DEFAULT, gait="ripple", frequency=1.9, duty=0.62, swing_height=0.035,
                           body_height=0.005)}),
  "roll": dict(
    modes=["roll"], gaits=["wave", "crawl", "ripple"], step_in_place_allowed=False,
    twist=dict(kind="roll", vx_abs=[0.4, 1.0], vx_zero_below=0.2, vy=[0.0, 0.0], wz=[-0.8, 0.8]),
    swing_height=[0.015, 0.035], body_height=[-0.01, 0.01], pitch=[0.0, 0.0], roll=[0.0, 0.0],
    defaults={"roll": dict(GAIT_DEFAULT)}),
  "biped": dict(
    modes=["biped"], gaits=["wave", "crawl", "ripple"], step_in_place_allowed=True,
    twist=dict(kind="box", vx=[-0.1, 0.1], vy=[-0.05, 0.05], wz=[-0.5, 0.5]),
    frequency=[1.5, 2.5], duty=[0.55, 0.65],
    swing_height=[0.015, 0.035], body_height=[-0.01, 0.01], pitch=[0.0, 0.0], roll=[0.0, 0.0],
    defaults={"biped": dict(BIPED_DEFAULT)}),
  "posture": dict(
    modes=["walk", "biped"], gaits=["wave", "crawl", "ripple"], step_in_place_allowed=False,
    twist=dict(kind="zero"), frequency=[1.5, 2.5], duty=[0.55, 0.65],
    swing_height=[0.015, 0.035], body_height=[-0.01, 0.01], pitch=[0.0, 0.0], roll=[0.0, 0.0],
    defaults={"walk": dict(GAIT_DEFAULT), "biped": dict(BIPED_DEFAULT)}),
}
TERMINATIONS = dict(upside_down_gz=0.7, walk_max_tilt_rad=math.radians(60.0), biped_max_ori_err=0.7,
                    roll_max_axis_z=0.85, joint_overspeed=R.XL330_MAX_SPEED)


# ---- params/env.yaml (python 태그는 무시하고 값만)

def load_env_yaml(path: Path) -> dict:
  import yaml

  class _Loader(yaml.SafeLoader):
    pass

  def _python(loader, suffix, node):
    if suffix == "tuple" and isinstance(node, yaml.SequenceNode):
      return loader.construct_sequence(node, deep=True)
    if isinstance(node, yaml.MappingNode):
      return loader.construct_mapping(node, deep=True)
    if isinstance(node, yaml.SequenceNode):
      return loader.construct_sequence(node, deep=True)
    return None

  _Loader.add_multi_constructor("tag:yaml.org,2002:python/", _python)
  _Loader.add_multi_constructor("!", lambda loader, suffix, node: None)
  with open(path) as f:
    return yaml.load(f, Loader=_Loader)


def tb_at(run_dir: Path, tags: list[str], step: int | None = None) -> dict:
  """텐서보드 스칼라: 태그마다 step 이하 마지막 값 (step None이면 마지막 값). -> {태그: (값, 그 step)}.
  체크포인트 iteration 이후 값(학습이 더 진행된 커리큘럼)을 쓰지 않으려고 step으로 자른다."""
  try:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
  except ImportError:
    return {}
  files = sorted(glob.glob(str(run_dir / "events.*")))
  out: dict = {}
  for f in files:
    ea = EventAccumulator(f, size_guidance={"scalars": 0})
    ea.Reload()
    have = set(ea.Tags()["scalars"])
    for tg in tags:
      if tg not in have:
        continue
      ev = [e for e in ea.Scalars(tg) if step is None or e.step <= step]
      if ev and (tg not in out or ev[-1].step >= out[tg][1]):
        out[tg] = (float(ev[-1].value), int(ev[-1].step))
  return out


def _clamp01(x: float) -> float:
  return min(max(x, 0.0), 1.0)


def curriculum_commands(mode: str, run_dir: Path, it: int, y: dict, warnings: list) -> tuple[dict, dict | None]:
  """biped·roll: 체크포인트 iteration 시점 커리큘럼 진행도 p로 명령 범위를 다시 만든다 (posture.py biped_progress_curriculum /
  roll_progress_curriculum과 같은 식, 매개변수는 학습 env.yaml). -> (commands dict, 기록용 curriculum dict).
  텐서보드가 없으면 COMMANDS 기본값(커리큘럼 끝 값) + 경고."""
  import copy
  cmd = copy.deepcopy(COMMANDS[mode])
  if mode not in ("biped", "roll"):
    return cmd, None
  term = {"biped": "biped_progress", "roll": "roll_progress"}[mode]
  cy = ((y.get("curriculum") or {}).get(term) or {}).get("params") or {}
  logged_keys = {"biped": ["progress", "command_scale", "step_in_place", "swing_height_max", "duty_min"],
                 "roll": ["progress", "lin_vel_x_max", "rolling_start_prob", "disturbance_scale"]}[mode]
  tb = tb_at(run_dir, [f"Curriculum/{term}/{k}" for k in logged_keys], it)
  logged = {k: tb[f"Curriculum/{term}/{k}"][0] for k in logged_keys if f"Curriculum/{term}/{k}" in tb}
  if "progress" not in logged:
    warnings.append(f"{term}: 텐서보드 진행도 없음 -> 명령 범위 = 커리큘럼 끝 값 (학습이 그 범위를 봤는지 모름)")
    return cmd, {"source": "default_end_of_curriculum", "term": term}
  p = logged["progress"]
  step = tb[f"Curriculum/{term}/progress"][1]
  rec = {"source": "tensorboard", "term": term, "step": step, "checkpoint_iteration": it, "progress": p,
         "complete": p >= 1.0 - 1e-9, "logged": logged, "params": cy}
  if mode == "biped":
    g = lambda k, d: cy.get(k, d)  # noqa: E731
    s_, c = _clamp01(3 * p), _clamp01(3 * p - 1)
    lerp = lambda a, b: [float(x + (yv - x) * s_) for x, yv in zip(a, b)]  # noqa: E731
    lx, ly, az = float(g("lin_x", 0.1)), float(g("lin_y", 0.05)), float(g("ang_z", 0.5))
    cmd["twist"].update(vx=[-lx * c, lx * c], vy=[-ly * c, ly * c], wz=[-az * c, az * c])
    step_prob = float(g("step_min", 0.0)) + (float(g("step_max", 0.7)) - float(g("step_min", 0.0))) * s_
    cmd["step_in_place_allowed"] = step_prob > 0.0
    cmd["swing_height"] = lerp(g("swing_easy", (0.005, 0.015)), g("swing_full", (0.015, 0.035)))
    cmd["duty"] = lerp(g("duty_easy", (0.65, 0.75)), g("duty_full", (0.55, 0.65)))
    fe, ff = g("freq_easy", None), g("freq_full", (1.5, 2.5))
    cmd["frequency"] = lerp(fe, ff) if fe is not None else [float(x) for x in ff]
    rec.update(command_scale=c, step_in_place_prob=step_prob, stand_scale=s_)
    for k, mine in (("command_scale", c), ("step_in_place", step_prob), ("swing_height_max", cmd["swing_height"][1]),
                    ("duty_min", cmd["duty"][0])):
      if k in logged and abs(logged[k] - mine) > 1e-3:
        warnings.append(f"{term}/{k}: 텐서보드 {logged[k]:.4f} != 다시 계산 {mine:.4f} (식·매개변수 확인)")
  else:
    g = lambda k, d: cy.get(k, d)  # noqa: E731
    c = _clamp01(3 * p - 1)
    vx = float(g("lin_x_start", 0.6)) + (float(g("lin_x_end", 1.0)) - float(g("lin_x_start", 0.6))) * c
    wz = float(g("ang_z_start", 0.5)) + (float(g("ang_z_end", 0.8)) - float(g("ang_z_start", 0.5))) * c
    vmin = float(((y.get("commands") or {}).get("twist") or {}).get("min_speed", cmd["twist"]["vx_abs"][0]))
    cmd["twist"].update(vx_abs=[vmin, max(vx, vmin)], wz=[-wz, wz])
    rec.update(speed_scale=c, lin_vel_x_max=vx, ang_vel_z_max=wz)
    if "lin_vel_x_max" in logged and abs(logged["lin_vel_x_max"] - vx) > 1e-3:
      warnings.append(f"{term}/lin_vel_x_max: 텐서보드 {logged['lin_vel_x_max']:.4f} != 다시 계산 {vx:.4f}")
  if not rec["complete"]:
    full = COMMANDS[mode]
    narrower = cmd["twist"] != full["twist"] or cmd.get("duty") != full.get("duty") or \
      cmd.get("swing_height") != full.get("swing_height")
    warnings.append(f"{term}: 체크포인트 it {it} 시점 커리큘럼 진행도 {p:.2f} < 1 (텐서보드 step {step}) -> 명령 범위 = 그 시점 값"
                    + (f", 끝 값보다 좁음: twist {cmd['twist']}" if narrower else " (명령 범위는 이미 끝 값, 외란 단계 진행 중)"))
  return cmd, rec


def resolve_clip(patterns: dict, joint_names: list[str]) -> dict:
  """{정규식: (하한, 상한)} -> 관절 순서 하한·상한 (맞는 패턴이 없으면 ±1e9 = 자르지 않음)."""
  lo, hi = [], []
  for n in joint_names:
    r = next((v for k, v in patterns.items() if re.fullmatch(k, n)), (-1e9, 1e9))
    lo.append(float(r[0]))
    hi.append(float(r[1]))
  return {"lower": lo, "upper": hi}


def term_delay(t) -> dict:
  """관측 항목 지연 설정 (env.yaml dict 또는 ObservationTermCfg) -> 기록용 dict. 단위: 정책 스텝 (20 ms)."""
  g = (lambda k, d=0: t.get(k, d)) if isinstance(t, dict) else (lambda k, d=0: getattr(t, k, d))
  return {"min_lag": int(g("delay_min_lag") or 0), "max_lag": int(g("delay_max_lag") or 0),
          "update_period": int(g("delay_update_period") or 0), "hold_prob": float(g("delay_hold_prob") or 0.0),
          "per_env_phase": bool(g("delay_per_env_phase", True))}


def cross_check(name: str, code_val, yaml_val, warnings: list) -> object:
  if yaml_val is None:
    return code_val
  same = np.allclose(np.asarray(code_val, dtype=float), np.asarray(yaml_val, dtype=float)) \
    if not isinstance(code_val, str) else code_val == yaml_val
  if not same:
    warnings.append(f"{name}: 지금 코드 {code_val} != 학습 env.yaml {yaml_val} -> env.yaml 값 사용")
    return yaml_val
  return code_val


# ---- 정책

def linear_layers(sd: dict, prefix: str) -> list[tuple[np.ndarray, np.ndarray]]:
  idx = sorted({int(k.split(".")[1]) for k in sd if k.startswith(prefix + ".") and k.endswith(".weight")})
  f = lambda t: t.detach().cpu().numpy().astype(np.float32)  # noqa: E731
  return [(f(sd[f"{prefix}.{i}.weight"]), f(sd[f"{prefix}.{i}.bias"])) for i in idx]


def export_policy(mode: str, num_envs: int, device: str, onnx: bool, ckpt_override: Path | None = None,
                  final: bool = False) -> None:
  trained_task, task, ckpt, _ = POLICIES[mode]
  if ckpt_override is not None:
    ckpt = ckpt_override
  elif ckpt.is_dir():
    ckpt = newest_checkpoint(ckpt)
  run_dir = ckpt.parent
  warnings: list[str] = []
  tstate = training_state(run_dir, ckpt)
  provisional = bool(tstate["live"] and not tstate["final_present"] and not final)
  if not final and not tstate["live"] and tstate["final_iteration"] is not None and not tstate["checkpoint_is_final"]:
    warnings.append(f"학습 중이 아니지만 마지막 모델(model_{tstate['final_iteration']}.pt)이 아님: {ckpt.name} "
                    f"({'중간에 멈춘 학습' if not tstate['final_present'] else '사람이 고른 체크포인트'})")
  out_dir = DEPLOY / "models"
  out_dir.mkdir(exist_ok=True)
  for ext in ("npz", "json"):                 # 예전 내보내기를 처음 한 번만 남긴다 (models/old_<mode>.*)
    src, dst = out_dir / f"{mode}.{ext}", out_dir / f"old_{mode}.{ext}"
    if src.exists() and not dst.exists():
      shutil.copy2(src, dst)
  cfg = load_env_cfg(task, play=True)
  cfg.scene.num_envs = num_envs
  env = ManagerBasedRlEnv(cfg, device=device)
  w = RslRlVecEnvWrapper(env)
  runner = (load_runner_cls(task) or MjlabOnPolicyRunner)(w, asdict(load_rl_cfg(task)), device=device)
  runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=device)
  pol = runner.get_inference_policy(device=device)
  sd = {k: v for k, v in pol.state_dict().items()}
  it = int(torch.load(ckpt, map_location="cpu", weights_only=False).get("iter", -1))

  # -- 가중치
  mean = sd["obs_normalizer._mean"].detach().cpu().numpy().reshape(-1).astype(np.float32)
  std = sd["obs_normalizer._std"].detach().cpu().numpy().reshape(-1).astype(np.float32)
  eps = float(pol.obs_normalizer.eps)
  est, mlp = linear_layers(sd, "estimator"), linear_layers(sd, "mlp")
  arrays = {"obs_mean": mean, "obs_std": std, "obs_eps": np.float32(eps), "activation": np.array("elu"),
            "est_layers": np.int64(len(est)), "mlp_layers": np.int64(len(mlp))}
  for i, (wt, b) in enumerate(est):
    arrays[f"est_w{i}"], arrays[f"est_b{i}"] = wt, b
  for i, (wt, b) in enumerate(mlp):
    arrays[f"mlp_w{i}"], arrays[f"mlp_b{i}"] = wt, b
  np.savez(out_dir / f"{mode}.npz", **arrays)

  # -- numpy vs torch 확인 (무작위 입력 + 실제 관측)
  npol = NumpyPolicy(out_dir / f"{mode}.npz")
  obs = w.get_observations()
  errs = []
  g = torch.Generator(device="cpu").manual_seed(0)
  x = (torch.randn(64, mean.shape[0], generator=g) * torch.from_numpy(std + 0.1) + torch.from_numpy(mean))
  td = TensorDict({k: obs[k][:1].expand(64, *obs[k].shape[1:]).clone() for k in obs.keys()}, batch_size=[64])
  td["actor"] = x.to(device)
  with torch.no_grad():
    a_t = pol(td).cpu().numpy()
  errs.append(float(np.abs(npol(x.numpy())[0] - a_t).max()))
  for _ in range(40):
    with torch.no_grad():
      a = pol(obs)
    errs.append(float(np.abs(npol(obs["actor"].cpu().numpy())[0] - a.cpu().numpy()).max()))
    obs, _, _, _ = w.step(a)
  err = max(errs)
  if err > 1e-4:
    raise RuntimeError(f"[{mode}] numpy 정책과 torch 정책 차이 {err:.2e} > 1e-4")

  # -- 관측 항목 (지금 코드 env의 순서·차원)
  om = env.observation_manager
  hist = int(cfg.observations["actor"].history_length)
  names = list(om.active_terms["actor"])
  dims = [int(np.prod(d)) // hist for d in om._group_obs_term_dim["actor"]]
  frame_dim = sum(dims)
  assert frame_dim * hist == mean.shape[0], f"관측 차원 {frame_dim}x{hist} != 정규화 {mean.shape[0]}"

  # -- 분산 0 칸 (최신 프레임 기준): 학습 때 값 그대로 넣어야 한다 (SPEC 5.1)
  zero_var, off = [], 0
  for n, d in zip(names, dims):
    base = off * hist + (hist - 1) * d
    for j in range(d):
      if std[base + j] < 1e-3:
        zero_var.append(dict(term=n, index=j, frame_index=sum(dims[:names.index(n)]) + j,
                             mean=float(mean[base + j]), std=float(std[base + j])))
    off += d

  robot = env.scene["robot"]
  jn = [n.split("/")[-1] for n in robot.joint_names]

  # -- 학습 때 설정 교차 확인 (params/env.yaml)
  y = load_env_yaml(run_dir / "params" / "env.yaml")
  act_cfg = cfg.actions["joint_pos"]
  ya = y["actions"]["joint_pos"]
  scale = cross_check("action.scale", act_cfg.scale, ya.get("scale"), warnings)
  blend = getattr(act_cfg, "blend_time", None)
  if blend is not None:
    blend = cross_check("action.blend_time", blend, ya.get("blend_time"), warnings)
  # 최종 관절 목표 자르기 (학습 env 설정에서): walk = JointPositionAction.clip (기준 자세 + scale·a 뒤, mjlab
  # BaseAction.process_actions), 모드 정책 = ModeJointPositionAction.target_clip (δ 혼합 뒤, posture.py process_actions).
  # 학습 때 값(env.yaml)이 기준. 지금 코드 값과 다르면 경고하고 env.yaml 값을 쓴다.
  if blend is not None:
    if act_cfg.clip or ya.get("clip"):
      raise RuntimeError(f"[{mode}] 모드 행동의 기준 자세 전 clip(JointPositionAction.clip)은 런타임이 지원하지 않음")
    clip_yaml, clip_now, clip_src = ya.get("target_clip"), getattr(act_cfg, "target_clip", None), \
      "ModeJointPositionActionCfg.target_clip (δ 혼합 뒤)"
  else:
    clip_yaml, clip_now, clip_src = ya.get("clip"), act_cfg.clip, "JointPositionActionCfg.clip (기준 자세 + scale·a 뒤)"
  tc_now = resolve_clip(clip_now, jn) if clip_now else None
  tc_yaml = resolve_clip(clip_yaml, jn) if clip_yaml else None
  if tc_now != tc_yaml:
    warnings.append(f"관절 목표 자르기: 지금 코드 {tc_now} != 학습 env.yaml {tc_yaml} -> 학습 값 사용")
  target_clip = tc_yaml
  if target_clip is not None and target_clip != resolve_clip(R.JOINT_TARGET_CLIP, jn):
    warnings.append("학습 관절 목표 자르기가 robot.JOINT_TARGET_CLIP과 다름 (servo.yaml position_limits_rad 확인)")
  if target_clip is None:
    warnings.append("학습 때 관절 목표 자르기 없음 (예전 체크포인트): 서보 위치 한계와 학습이 다르다")
  hist = cross_check("history_length", hist, y["observations"]["actor"]["history_length"], warnings)
  decim = cross_check("decimation", cfg.decimation, y["decimation"], warnings)
  dt = cross_check("timestep", cfg.sim.mujoco.timestep, y["sim"]["mujoco"]["timestep"], warnings)
  yaml_terms = list(y["observations"]["actor"]["terms"].keys())
  if yaml_terms != names:
    raise RuntimeError(f"[{mode}] 관측 항목 순서가 학습 때와 다름: {yaml_terms} != {names}")
  # 관측 지연 (학습 때 값). 단위는 env(정책) 스텝 = 20 ms (mjlab DelayBuffer는 관측 계산마다 한 칸, 물리 스텝 아님).
  # 처리 순서 계산 -> 잡음 -> 지연 -> 이력 (observation_manager.py). 리셋 때 지연 버퍼를 비우고 첫 값으로 채우므로
  # 리셋 직후 프레임은 지연 없는 값, 그다음부터 lag 스텝 전 값 (delay_buffer.py, circular_buffer.py).
  # 실기는 센서가 원래 늦으므로 런타임은 지연을 흉내 내지 않는다 (관절 속도만 obs.joint_vel_pad_steps로 선택, SPEC 3.3).
  obs_delay, train_delays = {}, {}
  for n_ in names:
    td_ = term_delay(y["observations"]["actor"]["terms"][n_])
    train_delays[n_] = td_
    obs_delay[n_] = [td_["min_lag"], td_["max_lag"]]
    now = term_delay(cfg.observations["actor"].terms[n_])
    if now != td_:
      warnings.append(f"관측 {n_} 지연: 지금 코드 {now} != 학습 {td_} -> 학습 값 기록")
  # 명령(액추에이터) 지연과 서보 게인·전원 DR (학습 env.yaml)
  ya_act = y["scene"]["entities"]["robot"]["articulation"]["actuators"][0]
  cmd_delay = {"min_lag": int(ya_act.get("delay_min_lag") or 0), "max_lag": int(ya_act.get("delay_max_lag") or 0),
               "hold_prob": float(ya_act.get("delay_hold_prob") or 0.0),
               "update_period": int(ya_act.get("delay_update_period") or 0), "unit": "physics_step (0.005 s)"}
  ca = R.XL330_ACTUATOR_CFG
  if (ca.delay_min_lag, ca.delay_max_lag, float(ca.delay_hold_prob)) != \
      (cmd_delay["min_lag"], cmd_delay["max_lag"], cmd_delay["hold_prob"]):
    warnings.append(f"명령 지연: 지금 코드 {(ca.delay_min_lag, ca.delay_max_lag, ca.delay_hold_prob)} != 학습 {cmd_delay}")
  ev = y.get("events") or {}
  servo_dr = (ev.get("servo_gain") or {}).get("params")
  if servo_dr is None and "pd_gains" in ev:
    servo_dr = {"pd_gains": (ev["pd_gains"] or {}).get("params")}
  kappa = y["commands"]["behavior"].get("kappa", 0.04)

  # -- 보행 패턴 (walk: 텐서보드의 체크포인트 iteration 이하 마지막 상한)
  caps = {}
  if mode == "walk":
    tags = [f"Curriculum/gait_cap_{k}/{gname}" for gname in G.GAITS for k in ("lin", "ang")]
    caps = {k: v for k, (v, _) in tb_at(run_dir, tags, it).items()}
  gaits = {}
  for gname, gs in G.GAITS.items():
    gaits[gname] = dict(offsets=list(gs.offsets), duty_range=list(gs.duty_range),
                        frequency_range=list(gs.frequency_range),
                        max_lin_vel=round(caps.get(f"Curriculum/gait_cap_lin/{gname}", gs.max_lin_vel), 6),
                        max_ang_vel=round(caps.get(f"Curriculum/gait_cap_ang/{gname}", gs.max_ang_vel), 6))
  commands, curriculum = curriculum_commands(mode, run_dir, it, y, warnings)
  if curriculum is not None:
    commands["curriculum"] = curriculum
  bg = G.BIPED_GAIT

  lim = robot.data.joint_pos_limits[0].cpu().numpy()
  soft = robot.data.soft_joint_pos_limits[0].cpu().numpy()
  walk_pose = list(S.WALK_POSE)
  default = robot.data.default_joint_pos[0].cpu().numpy()
  assert np.allclose(default, walk_pose), "default_joint_pos != WALK_POSE"

  spec = {
    "format": "unistar-policy-v1",
    "mode": mode,
    "trained_task": trained_task,
    "load_task": task,
    "checkpoint": str(ckpt.relative_to(ROOT)),
    "iteration": it,
    "provisional": provisional,
    "provisional_note": PROVISIONAL_NOTE if provisional else None,
    "training_state": tstate,
    "exported_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    "physics_dt": dt, "decimation": decim, "step_dt": dt * decim,
    "joint_names": jn,
    "joint_limits": {"lower": lim[:, 0].tolist(), "upper": lim[:, 1].tolist(),
                     "soft_lower": soft[:, 0].tolist(), "soft_upper": soft[:, 1].tolist()},
    "obs": {"terms": [[n, d] for n, d in zip(names, dims)], "history_length": hist, "frame_dim": frame_dim,
            "dim": frame_dim * hist, "layout": "term_major_oldest_first",
            "reset_fill": "first_frame_all_slots", "noise": "none (학습 때만)",
            "train_delay_policy_steps": obs_delay, "train_delays": train_delays,
            "runtime_delay": "none: 센서 물리 지연 그대로. 관절 속도만 runtime.yaml obs.joint_vel_pad_steps (0/1, SPEC 3.3)"},
    "network": {"activation": "elu", "mlp_hidden": [int(wt.shape[0]) for wt, _ in mlp[:-1]],
                "estimator_hidden": [int(wt.shape[0]) for wt, _ in est[:-1]], "estimator_dim": int(est[-1][1].shape[0]),
                "estimator_outputs": ESTIMATOR_OUTPUTS[mode], "normalizer_eps": eps,
                "numpy_vs_torch_max_err": err},
    "action": {"kind": "mode_joint_position" if blend is not None else "joint_position", "scale": scale,
               "offset": walk_pose, "blend_time": blend, "clip": None, "target_clip": target_clip,
               "target_clip_source": clip_src if target_clip is not None else None,
               "target_clip_order": "after_delta" if blend is not None else "after_offset"},
    "poses": {"walk": walk_pose, "roll": list(S.ROLL_POSE), "biped": [list(p) for p in S.BIPED_POSES]},
    "pairs": {"dirs": [list(d) for d in S.PAIR_DIRS], "legs": [list(p) for p in S.PAIR_LEGS],
              "gait_offsets": [list(o) for o in S.PAIR_GAIT_OFFSETS], "update_gravity_z": G.PAIR_UPDATE_GRAVITY_Z},
    "behavior": {"modes": list(G.MODES), "gaits": gaits,
                 "biped_gait": dict(duty_range=list(bg.duty_range), frequency_range=list(bg.frequency_range),
                                    max_lin_vel=bg.max_lin_vel, max_ang_vel=bg.max_ang_vel),
                 "standing_threshold": 0.02, "nominal_body_height": R.NOMINAL_BASE_HEIGHT, "kappa": kappa},
    "commands": commands,
    "zero_variance": zero_var,
    "terminations": TERMINATIONS,
    "servo": {"max_speed": R.XL330_MAX_SPEED, "torque_limit": R.XL330_TORQUE_LIMIT, "p_gain": R.FIRMWARE_P_GAIN,
              "kp_volt_per_rad": R.XL330_KP_VOLT, "supply_voltage": R.SUPPLY_VOLTAGE, "kt": R.XL330_KT,
              "resistance": R.XL330_R, "ke": R.XL330_KT, "pwm_full_scale": 885,
              "command_delay_physics_steps": [cmd_delay["min_lag"], cmd_delay["max_lag"]],
              "command_delay": cmd_delay, "gain_supply_dr": servo_dr},
    "warnings": warnings,
  }
  if mode == "posture":
    # 학습 때 넘긴 값 (env.yaml) + 넘기지 않은 칸은 함수 기본값 (예: low_height 0.12)
    import inspect
    from unistar_rl.mdp import posture as P
    sig = inspect.signature(P.stood_up).parameters
    p = {k: v.default for k, v in sig.items()
         if v.default is not inspect.Parameter.empty and k not in ("command_name", "sensor_name", "asset_cfg")}
    p.update(y["terminations"]["stood_up"]["params"])
    p.pop("command_name", None)
    spec["stood_up"] = p
  with open(out_dir / f"{mode}.json", "w") as f:
    json.dump(spec, f, indent=1, ensure_ascii=False)
  if onnx:
    try:
      runner.export_policy_to_onnx(str(out_dir), f"{mode}.onnx")
    except Exception as e:  # noqa: BLE001
      print(f"[{mode}] ONNX 내보내기 실패 (선택 사항): {e}")
  print(f"[{mode}] it {it}{' (provisional)' if spec['provisional'] else ''}: {ckpt.relative_to(ROOT)} -> "
        f"{out_dir / mode}.npz/.json  numpy vs torch 최대 오차 {err:.2e}, "
        f"분산 0 칸 {len(zero_var)}개, 추정기 {spec['network']['estimator_dim']}, 목표 자르기 "
        f"{'있음' if target_clip else '없음'}, 관측 지연 {obs_delay}")
  for wmsg in warnings:
    print("   경고:", wmsg)
  env.close()


# ---- 장면

def export_scene(path: Path) -> None:
  import mujoco
  from mjlab.scene import Scene

  cfg = load_env_cfg("Unistar-Posture-Flat", play=True)
  cfg.scene.num_envs = 1
  scene = Scene(cfg.scene, device="cpu")
  spec = scene.spec
  ref = spec.compile()
  mc = cfg.sim.mujoco
  o = spec.option
  o.timestep, o.impratio = mc.timestep, mc.impratio
  o.iterations, o.ls_iterations, o.tolerance, o.ls_tolerance = mc.iterations, mc.ls_iterations, mc.tolerance, \
    mc.ls_tolerance
  o.ccd_iterations = mc.ccd_iterations
  o.gravity = list(mc.gravity)
  o.cone = {"pyramidal": mujoco.mjtCone.mjCONE_PYRAMIDAL, "elliptic": mujoco.mjtCone.mjCONE_ELLIPTIC}[mc.cone]
  o.integrator = {"euler": mujoco.mjtIntegrator.mjINT_EULER,
                  "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST}[mc.integrator]
  o.solver = {"newton": mujoco.mjtSolver.mjSOL_NEWTON, "cg": mujoco.mjtSolver.mjSOL_CG,
              "pgs": mujoco.mjtSolver.mjSOL_PGS}[mc.solver]
  xml = spec.to_xml()
  meshdir = Path("../..") / "unistar_description" / "meshes"
  xml = xml.replace('<compiler angle="radian"/>', f'<compiler angle="radian" meshdir="{meshdir.as_posix()}"/>', 1)
  # to_xml이 이름 없는 빈 <default/>를 쓰면 다시 읽을 때 'empty class name' 오류 -> 지운다
  xml = "\n".join(line for line in xml.splitlines() if line.strip() != "<default/>") + "\n"
  head = ("<!-- unistar sim2sim 장면: deploy/export_policies.py가 학습 env(Unistar-Posture-Flat)의 MjSpec을 내보낸 것.\n"
          "     로봇(unistar_rl/robot.py) + 평지 + 접촉·IMU 센서, XL330 dcmotor 액추에이터, 학습 sim 옵션.\n"
          "     명령 지연(10~30 ms, 유지 확률 0.9)·엔코더 편향·센서 지연은 deploy/sim2sim/backend.py가 따로 넣는다. 직접 고치지 말 것. -->\n")
  path.write_text(head + xml)
  m = mujoco.MjModel.from_xml_path(str(path))
  assert (m.nq, m.nv, m.nu, m.ngeom, m.nsensor) == (ref.nq, ref.nv, ref.nu, ref.ngeom, ref.nsensor)
  assert np.allclose(m.body_mass, ref.body_mass, rtol=1e-5)
  assert np.allclose(m.actuator_gainprm, ref.actuator_gainprm, rtol=1e-5)
  assert abs(m.opt.timestep - mc.timestep) < 1e-12 and m.opt.cone == o.cone and m.opt.integrator == o.integrator
  print(f"[scene] {path}  (MuJoCo {mujoco.__version__}, nq {m.nq}, nu {m.nu}, 질량 {m.body_mass.sum():.3f} kg, "
        f"dt {m.opt.timestep})")


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--policies", nargs="+", default=list(POLICIES), choices=list(POLICIES))
  ap.add_argument("--num-envs", type=int, default=4)
  ap.add_argument("--device", default="cuda:0")
  ap.add_argument("--onnx", action="store_true", help="ONNX도 (선택, 실기에는 쓰지 않음)")
  ap.add_argument("--skip-scene", action="store_true")
  ap.add_argument("--checkpoint", nargs="*", default=[], help="mode=경로 (기본: 실행 폴더의 가장 새 체크포인트)")
  ap.add_argument("--final", action="store_true",
                  help="학습 중이어도 provisional 아님으로 (사람이 고른 체크포인트). 기본: 학습 상태로 자동 판정")
  args = ap.parse_args()
  over = {k: Path(v).resolve() for k, _, v in (c.partition("=") for c in args.checkpoint)}
  if not args.skip_scene:
    export_scene(DEPLOY / "sim2sim" / "unistar_scene.xml")
  for mode in args.policies:
    export_policy(mode, args.num_envs, args.device, args.onnx, over.get(mode), final=args.final)


if __name__ == "__main__":
  main()
