"""(d) 닫힌 루프 sim2sim: CPU MuJoCo 백엔드(deploy/sim2sim/backend.py) + 런타임 ControlLoop(loop.py 그대로).

    # MuJoCo 3.11 (학습과 같은 엔진, XML dcmotor)
    env -u PYTHONPATH ~/miniconda3/envs/mjlab/bin/python deploy/tests/test_d_sim2sim.py --seeds 8 --json out.json
    # MuJoCo 4.0.1 (파이썬 DC 모터 식)
    env -u PYTHONPATH ~/miniconda3/envs/mujoco/bin/python deploy/tests/test_d_sim2sim.py --seeds 8
    # mjlab 기준값 (같은 명령을 학습 env에서, GPU): walk 속도, roll 속도
    env -u PYTHONPATH ~/miniconda3/envs/mjlab/bin/python deploy/tests/test_d_sim2sim.py --mjlab-ref
    # 추론 시간 (numpy, BLAS 1스레드): 이 CPU 측정 + Pi Zero 2 W 추정
    env -u PYTHONPATH ~/miniconda3/envs/mujoco/bin/python deploy/tests/test_d_sim2sim.py --bench

경우 (seed마다 시작 yaw·지지 쌍·위상·명령 지연 다름). 기본 조건 = 실기 운영점 (판정용):
  명령 지연 10~30 ms (물리 스텝마다 확률 0.9로 유지, 학습 DR json servo.command_delay), 관절 속도 센서 지연 = servo.yaml
  velocity_lag_ms (hw_check vel_lag 측정값, 없으면 30 ms = BAM XL330 Present Velocity 예상), 정책별 패딩은 runtime.yaml 그대로
  (auto는 이 지연으로 고름, loop.resolve_vel_pad), 중력 지연 0. 학습 조건(관절 속도 20 ms)은 --vel-delay-ms 20 --info로 따로 (정보).
  부하 감시(PWM 추정 토크)는 두 가지로 비교한다: 백엔드 torque_em (같은 V에서 만든 값 = 역산 일관성 검사일 뿐) /
  MuJoCo actuator_force (3.11 dcmotor가 직접 계산, 0.5 N·m 미만 구간만. 4.x는 같은 파이썬 식이라 독립 아님).
  실기 Present PWM의 뜻은 하드웨어로만 확인된다 (hw_check pgain·thermal).
  walk        : 엎드림 -> WALK(ripple 1.9 Hz) 정지 명령 5 s -> vx 0.15 m/s 5 s. 기본 설정(walk_idle_rest_s 2 s:
                정지 명령 2 s 뒤 HOLD, 명령 오면 다시 WALK)
  walk_idle0  : 같은 명령, walk_idle_rest_s 0 (walk 정책이 정지 명령으로 5 s 동안 서 있음)
  standup     : 엎드림 -> 0.5 s 뒤 biped 목표 -> posture 정책 일어서기 -> stood_up(대리값) -> biped 정책 넘겨주기
                -> 5 s 서기 (참값: 높이 > 0.17 m, 2족 방향 오차 < 0.35). 판정은 정책별: 넘겨주기 전(posture: 넘겨주기 비율,
                SAFE, 과속)과 뒤(biped: 서 있음, SAFE, 과속)를 나눠 각 정책의 provisional만 따른다
  roll        : ROLL_POSE로 세워 0.23 m에서 떨어뜨리며 ROLL + vx 0.6 m/s 5 s -> vx 0 3 s (학습 시작 약 37.5%와 같은 공중 낙하)
  roll_settled: 같은 명령, 실기 진입 경로 그대로: ROLL_POSE로 땅에 선 채 정지(속도 0)에서 HOLD(roll) 기본 대기
                (hold_settle_s 0.5) 뒤 ROLL. 2026-11-28 재학습(roll 2026-11-28_13-05-52)부터 학습 시작의 약 37.5%가 땅에 선 정지
                (ROLL_POSE, 몸통 0.195 m), 25%가 일어선 직후 상태라 분포 안 -> 판정한다 (roll이 provisional이면 정보).
                실기 machine.allow_roll은 하드웨어 점검 전까지 false
  soft_limp_walk / soft_limp_spread : 전원 켠 직후처럼 토크 끈 채 1.5 s 주저앉힌 뒤 (WALK_POSE / 다리 편 (0,0,0.3)x5)
                부드러운 시작 -> HOLD 4 s. 판정: 토크 켠 HOLD 동안 관절 최고속도 < 2 rad/s, 전류 < 1.1 A, WALK_POSE 도착
판정: 모든 seed에서 SAFE 없음 (IMU 가속도계·자이로 검사, 위치 차분 과속 포함: sim 가속도계 센서 = 비력), walk 전진 속도
      중앙 >= 0.07 m/s 이고 <= 0.20 (명령 0.15 + 0.05; 이 walk는 mjlab에서도 같은 명령에 약 0.10, README 8장),
      standup 넘겨주기 100% + 5 s 서 있음 >= 85%, roll 0.6 ± 0.2 m/s·정지 뒤 |v| < 0.15,
      관절 속도 10.8 rad/s 초과 스텝 0.5% 이하·최고 < 12 rad/s.
--info: 모든 판정을 정보로 (센서 지연 민감도 실행 등, RESULT INFO).
--lag-sweep [ms ...]: standup만 여러 관절 속도 지연에서 돌려 '5 s 서 있음 >= 85%'인 가장 큰 지연(그 아래 지연도 모두 통과)을
      models/biped_vel_lag_limit.json에 쓴다 (지금 biped.json 체크포인트와 함께). 실기 biped 허용 상한 = min(35, 이 값)
      (loop.biped_vel_lag_limit). 체크포인트를 다시 내보내면 다시 잴 것. --no-write면 쓰지 않음.
--delay-reset-zero: 명령 지연을 학습 리셋처럼 0에서 시작 (SPEC 2장 리셋 직후 과도 구간 비교용).
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
  os.environ.setdefault(_k, "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

from _common import POLICIES, Result  # noqa: E402

WALK_CMD = dict(gait="ripple", frequency=1.9, duty=0.62, swing_height=0.035, body_height=0.005)
ROLL_CMD = dict(gait="wave", frequency=1.5, duty=0.8, swing_height=0.025, body_height=0.0)
CASES = {
  "walk": dict(start="prone", set=[], events=[
    (0.0, dict(goal="walk", **WALK_CMD)),
    (("state", "walk", 5.0), dict(vx=0.15)),
    (5.0, dict(end=True)),
  ]),
  "walk_idle0": dict(start="prone", set=["machine.walk_idle_rest_s=0"], events=[
    (0.0, dict(goal="walk", **WALK_CMD)),
    (("state", "walk", 5.0), dict(vx=0.15)),
    (5.0, dict(end=True)),
  ]),
  "standup": dict(start="prone", set=[], events=[
    (0.5, dict(goal="biped")),
    (("state", "biped", 5.0), dict(end=True)),
  ]),
  "roll": dict(start="roll", set=["machine.hold_settle_s=0"], events=[
    (0.0, dict(goal="roll", vx=0.6, **ROLL_CMD)),
    (("state", "roll", 5.0), dict(vx=0.0)),
    (3.0, dict(end=True)),
  ]),
  "roll_settled": dict(start="roll_ground", set=[], events=[
    (0.0, dict(goal="roll", vx=0.6, **ROLL_CMD)),
    (("state", "roll", 5.0), dict(vx=0.0)),
    (3.0, dict(end=True)),
  ]),
  "soft_limp_walk": dict(start="limp_walk", set=[], events=[(4.0, dict(end=True))]),
  "soft_limp_spread": dict(start="limp_spread", set=[], events=[(4.0, dict(end=True))]),
}
SOFT_STARTS = ("prone", "limp_walk", "limp_spread")
CASE_POLICIES = {"walk": ("walk",), "walk_idle0": ("walk",), "standup": ("posture", "biped"), "roll": ("roll",),
                 "roll_settled": ("roll",), "soft_limp_walk": (), "soft_limp_spread": ()}
CASE_PHASES = {k: (v or ("hold",)) for k, v in CASE_POLICIES.items()}      # 판정 구간 (정책 이름, 정책 없으면 hold)


def provisional_policies(case: str) -> list[str]:
  """이 경우에 쓰는 정책 중 학습 중 중간 체크포인트(json provisional)인 것 -> 품질 판정은 정보로만 (PROVISIONAL)."""
  from unistar_runtime.config import load_policy_spec
  return [p for p in CASE_POLICIES.get(case, ()) if load_policy_spec(p).get("provisional")]
STATE_NAMES = ("safe", "hold", "walk", "stand_up", "biped", "lie_down", "roll")


def operating_vel_lag_ms() -> tuple[float, str]:
  """판정 기본 관절 속도 센서 지연 = 실기 운영점: servo.yaml velocity_lag_ms (측정값), 없으면 30 ms (BAM XL330 예상)."""
  from unistar_runtime.config import load_config
  v = load_config("servo").get("velocity_lag_ms")
  return (float(v), "servo.yaml velocity_lag_ms 측정값") if v is not None else (30.0, "미측정 -> BAM 예상 30 ms")


def run_case(case: str, seed: int, delay: str, bias: float, extra: list[str], vel_lag_ms: float = 30.0,
             grav_lag_ms: float = 0.0, delay_hold: float = 0.9, delay_reset_zero: bool = False) -> dict:
  import mujoco
  from unistar_runtime import MODELS_DIR
  from unistar_runtime.config import apply_overrides, load_config
  from unistar_runtime.hardware import SafetyMonitor
  from unistar_runtime.loop import ControlLoop, build_controller, parse_delay
  from unistar_runtime.teleop import ScriptOperator
  from sim2sim.backend import MujocoBackend

  c = CASES[case]
  rt = load_config("runtime")
  roll_start = c["start"] in ("roll", "roll_ground")
  if roll_start:
    rt["machine"]["allow_roll"] = True
  apply_overrides(rt, list(c["set"]) + list(extra))
  safety = SafetyMonitor(rt["safety"])
  ctrl = build_controller(MODELS_DIR, rt, safety, seed, verbose=False, vel_lag_ms=vel_lag_ms)
  backend = MujocoBackend(start=c["start"], delay_ms=parse_delay(delay), delay_hold=delay_hold, encoder_bias=bias,
                          seed=seed, vel_delay_steps=int(round(vel_lag_ms / 5.0)),
                          grav_delay_steps=int(round(grav_lag_ms / 5.0)), delay_reset_zero=delay_reset_zero)
  loop = ControlLoop(backend, ctrl, safety, ScriptOperator(c["events"], case), max_seconds=40.0,
                     start_pose="roll" if roll_start else "walk", soft_start=c["start"] in SOFT_STARTS)
  t0 = time.perf_counter()
  d = loop.run()
  wall = time.perf_counter() - t0
  r = summarize(case, d)
  r.update(mujoco=mujoco.__version__, seed=seed, wall_s=wall, pads=dict(ctrl.joint_vel_pad))
  return r


def _note_time(d: dict, needle: str) -> float:
  for t, msg in zip(d["notes_t"], d["notes"]):
    if needle in str(msg):
      return float(t)
  return float("nan")


def summarize(case: str, d: dict) -> dict:
  t, st = d["t"], d["state"]
  notes = [str(x) for x in d["notes"]]
  safe = [x for x in notes if x.startswith("-> safe")]
  on = st != 0
  if (~on).any() and on.any():          # SAFE로 바뀐 첫 스텝(그 스텝 센서가 고장 원인)도 포함
    on[int(np.argmax(~on))] = True
  dq = np.abs(d["dq"])
  r = {"safe": safe[0] if safe else "", "end_state": STATE_NAMES[int(st[-1])], "t_end": float(t[-1]),
       "dq_max": float(dq[on].max()) if on.any() else 0.0,
       "over_steps": int(np.sum(dq[on].max(-1) > 10.8)) if on.any() else 0, "active_steps": int(on.sum()),
       "current_max": float(np.nanmax(np.abs(d["current"][on]))) if on.any() else 0.0,
       "current_warn": sum("고전류" in x for x in notes),
       "compute_ms_p50": float(np.percentile(d["timing_ms"][:, 1], 50)),
       "compute_ms_p95": float(np.percentile(d["timing_ms"][:, 1], 95)),
       "imu_faults": sum("IMU" in x for x in safe),
       "teleop_errors": int(d["teleop_errors"]), "torque_off_confirmed": bool(d["torque_off_confirmed"]),
       "states": sorted({STATE_NAMES[int(s)] for s in np.unique(st)})}
  # 정책별 구간 (standup: 넘겨주기 전 = posture, 뒤 = biped). SAFE는 직전 상태가 속한 구간의 것
  bp_idx = np.nonzero(st == STATE_NAMES.index("biped"))[0]
  i_ho = int(bp_idx[0]) if (case == "standup" and len(bp_idx)) else len(st)
  i_safe = int(np.argmax(st == 0)) if (st == 0).any() and safe else None
  phases = {}
  for name in CASE_PHASES[case]:
    m = np.zeros(len(st), dtype=bool)
    if name == "biped":
      m[i_ho:] = True
    elif case == "standup":
      m[:i_ho] = True
    else:
      m[:] = True
    m &= on
    prev = int(st[i_safe - 1]) if (i_safe is not None and i_safe > 0) else -1
    in_ph = (i_safe is not None) and ((name == "biped") == (prev == STATE_NAMES.index("biped")) if case == "standup" else True)
    phases[name] = {"safe": bool(in_ph), "over_steps": int(np.sum(dq[m].max(-1) > 10.8)) if m.any() else 0,
                    "active_steps": int(m.sum()), "dq_max": float(dq[m].max()) if m.any() else 0.0}
  r["phases"] = phases
  # 부하 감시 (PWM 추정) vs 백엔드 모터 토크, 토크 켠 스텝:
  #   torque_em = 같은 V에서 만든 자르기 전 전자기 토크 (역산 일관성), actuator_force = MuJoCo가 계산한 힘 (0.5 미만 구간)
  te, tt = d["tau_est"][on], d["truth_torque_em"][on]
  tf = d["truth_torque"][on]
  ok = np.isfinite(te).all(-1) & np.isfinite(tt).all(-1)
  if ok.any():
    r["load_rms_max"] = float(d["tau_rms"][on].max())
    r["tau_est_peak"] = float(np.abs(te[ok]).max())
    r["tau_true_peak"] = float(np.abs(tt[ok]).max())
    r["tau_over_052"] = float(np.mean(np.abs(tt[ok]) > 0.52))
    r["tau_est_err_p50"] = float(np.median(np.abs(te[ok] - tt[ok])))
    un = np.abs(tf[ok]) < 0.5
    r["tau_est_err_vs_force_p50"] = float(np.median(np.abs(te[ok][un] - tf[ok][un]))) if un.any() else float("nan")
    r["tau_est_err_vs_force_p95"] = float(np.percentile(np.abs(te[ok][un] - tf[ok][un]), 95)) if un.any() else float("nan")
    r["temp_rise_est_max"] = float(np.nanmax(d["temp_rise_est"][on]))
    r["stall_s_peak"] = float(d["load_stall_s_peak"])
  r["peak_vel_fd"] = float(d["peak_vel_fd"])
  r["load_warn"] = sum(("PWM 추정" in x) or ("역구동" in x) for x in notes)
  vb = d["truth_base_lin_vel_b"]
  if case.startswith("walk"):
    t_cmd = _note_time(d, "'vx': 0.15")
    walk = st == STATE_NAMES.index("walk")
    t_w0 = float(t[walk][0]) if walk.any() else float("nan")
    stand = (t >= t_w0) & (t < t_cmd)
    r["t_walk_start"], r["t_cmd"] = t_w0, t_cmd
    r["stand_states"] = sorted({STATE_NAMES[int(s)] for s in np.unique(st[stand])}) if stand.any() else []
    r["stand_speed"] = float(np.linalg.norm(vb[stand, :2], axis=-1).mean()) if stand.any() else float("nan")
    r["stand_walk_s"] = float(np.sum(stand & walk) * 0.02)
    win = (t >= t[-1] - 3.0) & walk
    r["fwd_walk_s"] = float(np.sum((t >= t_cmd) & walk) * 0.02)
    r["speed_x"] = float(vb[win, 0].mean()) if win.any() else float("nan")
    r["speed_y"] = float(vb[win, 1].mean()) if win.any() else float("nan")
    r["yaw_rate"] = float(d["truth_base_ang_vel_b"][win, 2].mean()) if win.any() else float("nan")
    r["survived"] = not safe and r["end_state"] == "walk"
  elif case == "standup":
    su, bp = st == STATE_NAMES.index("stand_up"), st == STATE_NAMES.index("biped")
    r["stood"] = bool(bp.any())
    r["t_stand"] = float(t[bp][0] - t[su][0]) if bp.any() and su.any() else float("nan")
    r["biped_s"] = float(bp.sum() * 0.02)
    g = d["g"][-1]
    dirs = np.array([[np.cos(np.radians(72 * (k + 1))), np.sin(np.radians(72 * (k + 1))), 0.0] for k in range(5)])
    ori = float(np.linalg.norm(g - dirs[np.argmax(dirs @ g)]))
    h = float(d["truth_base_pos"][-1, 2])
    r["end_height"], r["end_ori_err"] = h, ori
    r["standing_5s"] = bool(r["stood"] and not safe and r["end_state"] == "biped" and h > 0.17 and ori < 0.35
                            and r["biped_s"] >= 4.98)
  elif case.startswith("soft"):
    hold = (st == STATE_NAMES.index("hold")) & (d["truth_torque_on"] > 0)
    r["hold_dq_max"] = float(dq[hold].max()) if hold.any() else float("nan")
    r["hold_current_max"] = float(np.abs(d["current"][hold]).max()) if hold.any() else float("nan")
    r["start_height"] = float(d["truth_base_pos"][0, 2])
    r["end_height"] = float(d["truth_base_pos"][-1, 2])
    r["end_pose_err"] = float(np.abs(d["q"][-1] - np.array([0.0, 0.3, 1.27] * 5)).max())
    r["p_max_step"] = float(np.max(np.diff(d["p_gain"][d["p_gain"] > 0]))) if np.sum(d["p_gain"] > 0) > 1 else 0.0
  elif case.startswith("roll"):
    ro = st == STATE_NAMES.index("roll")
    a = d["truth_body_z_w"]
    f = np.stack([a[:, 1], -a[:, 0]], -1)
    f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-9
    v_f = np.sum(d["truth_base_lin_vel_w"][:, :2] * f, -1)
    t_stop = _note_time(d, "'vx': 0.0")
    t_r0 = float(t[ro][0]) if ro.any() else float("nan")
    run = ro & (t >= t_stop - 3.0) & (t < t_stop)
    after = ro & (t >= t[-1] - 1.0)
    r["rolled"] = bool(ro.any())
    r["t_roll_start"] = t_r0
    r["speed"] = float(v_f[run].mean()) if run.any() else float("nan")
    r["speed_after_stop"] = float(np.abs(v_f[after]).mean()) if after.any() else float("nan")
    r["survived"] = not safe and r["end_state"] == "roll"
  return r


def bench(res: Result) -> None:
  """numpy 정책 한 스텝 시간 (BLAS 1스레드): 캐시에 가중치가 있을 때 / 매번 캐시를 비울 때 (Pi처럼 메모리 대역 한계)."""
  from unistar_runtime.policy import load_policy
  flush = np.ones(64 * 1024 * 1024 // 8 * 4)          # 256 MB (이 CPU L2 40 MB + L3 36 MB보다 큼)
  rng = np.random.default_rng(0)
  rows = {}
  for pol in POLICIES:
    p = load_policy(pol)
    nbytes = sum(w.nbytes + b.nbytes for w, b in p.est + p.mlp) + p.mean.nbytes + p.std.nbytes
    x = (rng.normal(size=p.obs_dim) * p.std + p.mean).astype(np.float64)
    for _ in range(50):
      p(x)
    hot = []
    for _ in range(2000):
      t0 = time.perf_counter()
      p(x)
      hot.append(time.perf_counter() - t0)
    cold = []
    for _ in range(60):
      flush += 1.0
      t0 = time.perf_counter()
      p(x)
      cold.append(time.perf_counter() - t0)
    rows[pol] = dict(bytes=nbytes, hot_ms_p50=np.median(hot) * 1e3, hot_ms_p99=np.percentile(hot, 99) * 1e3,
                     cold_ms_p50=np.median(cold) * 1e3)
    print(f"  {pol:8s} 가중치 {nbytes / 1e6:.2f} MB: 캐시 있음 중앙 {rows[pol]['hot_ms_p50']:.3f} ms "
          f"(99% {rows[pol]['hot_ms_p99']:.3f}), 캐시 비움 중앙 {rows[pol]['cold_ms_p50']:.3f} ms "
          f"(유효 대역 {nbytes / (rows[pol]['cold_ms_p50'] * 1e-3) / 1e9:.1f} GB/s)", flush=True)
  nb = max(r["bytes"] for r in rows.values())
  # Pi Zero 2 W (BCM2710A1 4x Cortex-A53 1 GHz, LPDDR2 512 MB, L2 512 KB): 가중치가 L2에 안 들어가므로 매 스텝
  # 메모리에서 다시 읽는다. 한 코어 스트리밍 읽기 대역 1.2~2.5 GB/s로 가정 (Pi 3 계열 LPDDR2, 보수적으로),
  # + numpy 호출 오버헤드 (층 7개 x matmul·더하기·ELU 약 25회 x 10~20 µs).
  est_lo = nb / 2.5e9 * 1e3 + 25 * 0.010
  est_hi = nb / 1.2e9 * 1e3 + 25 * 0.020
  res.num("bench", rows)
  res.num("pi_zero2w_estimate_ms", [round(est_lo, 2), round(est_hi, 2)])
  print(f"  Pi Zero 2 W 추정: {est_lo:.1f} ~ {est_hi:.1f} ms / 스텝 (가중치 {nb / 1e6:.1f} MB를 1.2~2.5 GB/s로 읽는 시간 + "
        f"numpy 호출 오버헤드). 실측은 deploy/tools/hw_check.py bench", flush=True)
  res.check("이 CPU 추론 중앙 (캐시 있음, 1스레드)", max(r["hot_ms_p50"] for r in rows.values()), 2.0, "<")
  res.check("Pi Zero 2 W 추정 상한 (20 ms 예산 중 읽기 ~3.5 ms 빼고)", est_hi, 12.0, "<")


def mjlab_ref(res: Result, n: int = 16, device: str = "cuda:0") -> None:
  """같은 명령을 학습 env(mjlab play, 시작 DR 포함, torch 정책)에서: walk 정지 5 s -> vx 0.15 5 s / roll vx 0.6 5 s -> 0 3 s."""
  import torch
  from _common import CommandDriver, make_env, t2n, torch_policy

  for pol, cmd1, cmd2, (t1, t2) in (
      ("walk", dict(mode="walk", pitch=0.0, roll=0.0, step_in_place=False, vx=0.0, vy=0.0, wz=0.0, **WALK_CMD),
       dict(vx=0.15), (5.0, 5.0)),
      ("roll", dict(mode="roll", pitch=0.0, roll=0.0, step_in_place=False, vx=0.6, vy=0.0, wz=0.0, **ROLL_CMD),
       dict(vx=0.0), (5.0, 3.0))):
    for nominal in (False, True):
      def edit(cfg, nominal=nominal):
        cfg.curriculum = {}
        cfg.seed = 0
        if nominal:      # 시작 DR(마찰·질량·무게중심·엔코더 편향·전원·관절 마찰·회전자 관성) 끔 = sim2sim 장면과 같은 명목 모델
          for k in [k for k, e in cfg.events.items() if e.mode == "startup"]:
            cfg.events.pop(k)
      spec, cfg, env, w = make_env(pol, n, device, edit=edit, obs_delays="train")   # 기준값은 학습 관측 지연 그대로
      p = torch_policy(pol, w, device)
      drv = CommandDriver(env, spec, np.random.default_rng(0), fixed=dict(cmd1))
      robot = env.scene["robot"]
      obs, _ = w.reset()
      s1, s2 = int(t1 / env.step_dt), int(t2 / env.step_dt)
      fell = np.zeros(n, dtype=bool)
      why: dict[str, int] = {}
      tm = env.termination_manager
      v_log = []
      for k in range(s1 + s2):
        if k == s1:
          drv.fixed = {**cmd1, **cmd2}
          drv.trigger(range(n))
        with torch.no_grad():
          obs, _, dones, _ = w.step(p(obs))
        dn = t2n(dones).astype(bool)
        for name in tm.active_terms:
          hit = t2n(tm.get_term(name)).astype(bool) & dn & ~fell
          if hit.any():
            why[name] = why.get(name, 0) + int(hit.sum())
        fell |= dn
        if pol == "walk":
          v_log.append(t2n(robot.data.root_link_lin_vel_b)[:, 0])
        else:
          q = t2n(robot.data.root_link_quat_w)
          from unistar_runtime.observation import quat_to_rotmat
          a = np.stack([quat_to_rotmat(qq)[:, 2] for qq in q])
          f = np.stack([a[:, 1], -a[:, 0]], -1)
          f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-9
          v_log.append(np.sum(t2n(robot.data.root_link_lin_vel_w)[:, :2] * f, -1))
      v = np.asarray(v_log)
      ok = ~fell
      tag = f"{pol}_{'nominal' if nominal else 'play_dr'}"
      if pol == "walk":
        sp = float(v[s1 + s2 - 150:, ok].mean()) if ok.any() else float("nan")
        res.num(f"mjlab_ref/{tag}", dict(speed_x=sp, fell=int(fell.sum()), n=n, terminations=why))
        print(f"  [mjlab {tag}] vx 0.15 명령, 마지막 3 s 몸통 x 속도 평균 {sp:.3f} m/s, 종료 {fell.sum()}/{n} {why}",
              flush=True)
      else:
        sp = float(v[s1 - 150:s1, ok].mean()) if ok.any() else float("nan")
        stop = float(np.abs(v[-50:, ok]).mean()) if ok.any() else float("nan")
        res.num(f"mjlab_ref/{tag}", dict(speed=sp, speed_after_stop=stop, fell=int(fell.sum()), n=n, terminations=why))
        print(f"  [mjlab {tag}] vx 0.6 명령 마지막 3 s 진행 속도 {sp:.3f} m/s, 정지 명령 뒤 마지막 1 s |v| {stop:.3f}, "
              f"종료 {fell.sum()}/{n} {why}", flush=True)
      env.close()
  res.check("mjlab 기준값 계산됨", 1, 1, "==")


def run_cases(case: str, args, vel_lag_ms: float) -> list[dict]:
  with ProcessPoolExecutor(args.jobs) as ex:
    n = args.seeds
    return list(ex.map(run_case, [case] * n, range(n), [args.delay_ms] * n, [args.encoder_bias] * n, [args.set] * n,
                       [vel_lag_ms] * n, [args.grav_delay_ms] * n, [args.delay_hold] * n, [args.delay_reset_zero] * n))


def lag_sweep(res: Result, args) -> None:
  """standup을 관절 속도 지연별로 -> 5 s 서 있음 비율 -> biped 허용 상한 (models/biped_vel_lag_limit.json)."""
  import json
  import mujoco
  from unistar_runtime import MODELS_DIR
  from unistar_runtime.config import load_config, load_policy_spec
  from unistar_runtime.loop import LAG_LIMIT_FILE, resolve_vel_pad
  sp = load_policy_spec("biped")
  thr = 0.85
  rows = []
  for lag in args.lag_sweep:
    rs = run_cases("standup", args, lag)
    rate = sum(r["standing_5s"] for r in rs) / len(rs)
    pad = resolve_vel_pad(apply_set(load_config("runtime"), args.set), lag, "biped")
    eff = lag + 20.0 * pad
    rows.append((eff, rate, sum(r["stood"] for r in rs) / len(rs)))
    print(f"  관절 속도 지연 {lag:.0f} ms (+ biped 패딩 {pad} = {eff:.0f} ms): 넘겨주기 {rows[-1][2]:.0%}, "
          f"5 s 서 있음 {sum(r['standing_5s'] for r in rs)}/{len(rs)} ({rate:.0%})", flush=True)
  rows.sort()
  best = None
  for eff, rate, _ in rows:
    if rate >= thr:
      best = eff
    else:
      break
  out = dict(checkpoint=sp["checkpoint"], iteration=sp["iteration"], provisional=bool(sp.get("provisional")),
             lags_ms=[r[0] for r in rows], standing_rate=[r[1] for r in rows], handoff_rate=[r[2] for r in rows],
             threshold=thr, max_vel_lag_ms=best, seeds=args.seeds, mujoco=mujoco.__version__,
             delay_ms=args.delay_ms, measured_at=time.strftime("%Y-%m-%d %H:%M:%S"),
             note="tests/test_d_sim2sim.py --lag-sweep: 5 s 서 있음 비율 >= threshold 인 가장 큰 지연 (그 아래 지연 모두 통과)")
  res.num("lag_sweep", out)
  print(f"  -> biped 허용 지연 상한 (sim2sim, 기준 {thr:.0%}): {best} ms (biped it {sp['iteration']}"
        f"{', PROVISIONAL' if sp.get('provisional') else ''})", flush=True)
  if not args.no_write:
    f = MODELS_DIR / LAG_LIMIT_FILE
    f.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"  저장: {f}", flush=True)
  res.check("지연 sweep 계산됨", 1, 1, "==")


def apply_set(rt: dict, items: list[str]) -> dict:
  from unistar_runtime.config import apply_overrides
  return apply_overrides(rt, list(items))


def main(argv=None) -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--cases", nargs="+", default=list(CASES))
  ap.add_argument("--seeds", type=int, default=8)
  ap.add_argument("--jobs", type=int, default=12)
  ap.add_argument("--delay-ms", default="10-30", help="명령 지연 [ms] (학습 2~6 물리 스텝)")
  ap.add_argument("--delay-hold", type=float, default=0.9, help="물리 스텝마다 지연 유지 확률 (학습 0.9)")
  ap.add_argument("--delay-reset-zero", action="store_true", help="명령 지연 0에서 시작 (학습 리셋 과도 구간)")
  ap.add_argument("--encoder-bias", type=float, default=0.0)
  ap.add_argument("--set", nargs="*", default=[])
  ap.add_argument("--vel-delay-ms", type=float, default=None,
                  help="관절 속도 센서 지연 (5 ms 단위). 기본 = 실기 운영점 servo.yaml velocity_lag_ms, 없으면 30 (BAM). "
                       "학습 조건은 20")
  ap.add_argument("--grav-delay-ms", type=float, default=0.0, help="IMU 중력·자이로 지연 (5 ms 단위)")
  ap.add_argument("--bench", action="store_true", help="추론 시간만")
  ap.add_argument("--mjlab-ref", action="store_true", help="mjlab 기준값만 (GPU)")
  ap.add_argument("--info", action="store_true", help="판정 없이 숫자만 (민감도 실행)")
  ap.add_argument("--lag-sweep", type=float, nargs="*", default=None,
                  help="standup 관절 속도 지연 sweep [ms] (빈 값이면 20 25 30 35 40) -> models/biped_vel_lag_limit.json")
  ap.add_argument("--no-write", action="store_true", help="--lag-sweep 결과를 파일에 쓰지 않음")
  ap.add_argument("--json", default=None)
  args = ap.parse_args(argv)
  if args.bench:
    res = Result("d_timing")
    bench(res)
    return res.finish(args.json)
  if args.mjlab_ref:
    res = Result("d_mjlab_reference")
    mjlab_ref(res)
    return res.finish(args.json)
  import mujoco
  if args.lag_sweep is not None:
    args.lag_sweep = args.lag_sweep or [20.0, 25.0, 30.0, 35.0, 40.0]
    res = Result(f"d_lag_sweep_mujoco{mujoco.__version__}")
    print(f"MuJoCo {mujoco.__version__}, standup 관절 속도 지연 sweep {args.lag_sweep} ms, seed {args.seeds}개, "
          f"명령 지연 {args.delay_ms} ms, 설정 {args.set}", flush=True)
    lag_sweep(res, args)
    return res.finish(args.json)
  res = Result(f"d_sim2sim_mujoco{mujoco.__version__}", gating=not args.info)
  if args.vel_delay_ms is None:
    vel_lag, why = operating_vel_lag_ms()
  else:
    vel_lag, why = float(args.vel_delay_ms), "명령줄"
  vel_lag = 5.0 * round(vel_lag / 5.0)
  res.num("conditions", dict(vel_lag_ms=vel_lag, vel_lag_source=why, grav_lag_ms=args.grav_delay_ms,
                             delay_ms=args.delay_ms, delay_hold=args.delay_hold, delay_reset_zero=args.delay_reset_zero,
                             set=args.set))
  print(f"MuJoCo {mujoco.__version__}, 명령 지연 {args.delay_ms} ms (유지 {args.delay_hold}"
        f"{', 0에서 시작' if args.delay_reset_zero else ''}), 엔코더 편향 ±{args.encoder_bias} rad, "
        f"센서 지연 (관절 속도, IMU) {vel_lag:.0f} ({why}), {args.grav_delay_ms:.0f} ms, 설정 {args.set}, seed {args.seeds}개",
        flush=True)
  for case in args.cases:
    rs = run_cases(case, args, vel_lag)
    res.num(case, rs)
    n = len(rs)
    prov = provisional_policies(case)
    known = CASES[case].get("known_gap", False)
    gate_of = {ph: (not known and ph not in prov) for ph in CASE_PHASES[case]}   # 정책별 품질 판정
    gate_all = all(gate_of.values())
    if prov:
      res.note(f"{case}: PROVISIONAL 정책 {prov} (학습 중 중간 체크포인트) -> 그 정책 구간의 넘어짐·속도 판정은 정보로만"
               + (f", 나머지 {[p for p, g in gate_of.items() if g]}는 판정" if any(gate_of.values()) else ""))
    safe = [r["safe"] for r in rs if r["safe"]]
    print(f"[{case}] SAFE {len(safe)}/{n} {safe[:3]} | 관절 최고 중앙 {np.median([r['dq_max'] for r in rs]):.1f} "
          f"(최대 {max(r['dq_max'] for r in rs):.1f}, 위치 차분 최대 {max(r['peak_vel_fd'] for r in rs):.1f}) rad/s, "
          f"10.8 초과 스텝 {sum(r['over_steps'] for r in rs)}/{sum(r['active_steps'] for r in rs)}, "
          f"전류 최고 {max(r['current_max'] for r in rs):.2f} A, 고전류 경고 {sum(r['current_warn'] for r in rs)}, "
          f"계산 중앙 {np.median([r['compute_ms_p50'] for r in rs]):.2f} ms (95% {np.median([r['compute_ms_p95'] for r in rs]):.2f}), "
          f"패딩 {rs[0]['pads']}", flush=True)
    if all("load_rms_max" in r for r in rs):
      print(f"   부하 (PWM 추정): 10 s 창 RMS 최대 {max(r['load_rms_max'] for r in rs):.3f} N·m, |τ| 최고 추정 "
            f"{max(r['tau_est_peak'] for r in rs):.2f} / 모터 {max(r['tau_true_peak'] for r in rs):.2f}, 모터 |τ| > 0.52 스텝 "
            f"{np.mean([r['tau_over_052'] for r in rs]):.2%}, 추정 - torque_em(같은 V, 일관성) 중앙 "
            f"{np.median([r['tau_est_err_p50'] for r in rs]):.4f}, 추정 - actuator_force(|F| < 0.5) 중앙 "
            f"{np.nanmedian([r['tau_est_err_vs_force_p50'] for r in rs]):.4f} / 95% "
            f"{np.nanmax([r['tau_est_err_vs_force_p95'] for r in rs]):.4f} N·m, 열 모델 상승 최대 "
            f"{max(r['temp_rise_est_max'] for r in rs):.1f} K, 멈춤 최장 {max(r['stall_s_peak'] for r in rs):.2f} s, "
            f"부하 경고 {sum(r['load_warn'] for r in rs)}", flush=True)
    for ph, g in gate_of.items():
      tag = "" if len(gate_of) == 1 else f" [{ph} 구간]"
      sp = [r["phases"][ph] for r in rs]
      res.check(f"{case}: SAFE(넘어짐·안전 고장) 없는 seed 비율{tag}", 1 - sum(x["safe"] for x in sp) / n, 1.0, ">=", gate=g)
      # 관절 속도: 서보 무부하 최고속도 10.8 rad/s. 충격(구르기 착지 등)으로 순간 넘는 스텝이 있다. 안전층 규칙(10.8 초과
      # 3스텝 연속 또는 12 초과 1회 -> SAFE)과 같은 기준 + 초과 스텝 비율 0.5% 이하 (mjlab 학습 env도 0.06% 정도)
      over = sum(x["over_steps"] for x in sp) / max(sum(x["active_steps"] for x in sp), 1)
      res.check(f"{case}: 관절 10.8 rad/s 초과 스텝 비율{tag}", over, 0.005, "<=", gate=g)
      res.check(f"{case}: 관절 최고속도 < 12 rad/s (안전층 즉시 고장 기준){tag}", max(x["dq_max"] for x in sp), 12.0, "<",
                gate=g)
    res.check(f"{case}: IMU 검사 고장 (거짓 경보) seed 수", sum(r["imu_faults"] for r in rs), 0, "==")
    res.check(f"{case}: 끝낼 때 토크 끔 확인 비율", sum(r["torque_off_confirmed"] for r in rs) / n, 1.0, ">=")
    if case.startswith("soft"):
      print(f"   토크 켠 HOLD: 관절 최고속도 최대 {max(r['hold_dq_max'] for r in rs):.2f} rad/s, 전류 최대 "
            f"{max(r['hold_current_max'] for r in rs):.2f} A, 몸통 높이 {np.median([r['start_height'] for r in rs]):.3f} -> "
            f"{np.median([r['end_height'] for r in rs]):.3f} m, 끝 자세 오차 최대 {max(r['end_pose_err'] for r in rs):.3f} rad, "
            f"P 한 루프 최대 증가 {max(r['p_max_step'] for r in rs):.0f}", flush=True)
      res.check(f"{case}: HOLD 관절 최고속도 [rad/s]", max(r["hold_dq_max"] for r in rs), 2.0, "<")
      res.check(f"{case}: HOLD 전류 최대 [A]", max(r["hold_current_max"] for r in rs), 1.1, "<")
      res.check(f"{case}: 끝 자세 오차 (WALK_POSE) [rad]", max(r["end_pose_err"] for r in rs), 0.1, "<")
    if case.startswith("walk"):
      sp = np.array([r["speed_x"] for r in rs])
      print(f"   정지 구간 상태 {[r['stand_states'] for r in rs[:2]]}, WALK로 서 있던 시간 중앙 "
            f"{np.median([r['stand_walk_s'] for r in rs]):.1f} s, 정지 중 몸통 속도 중앙 "
            f"{np.median([r['stand_speed'] for r in rs]):.3f} m/s | vx 0.15 명령: WALK 시간 중앙 "
            f"{np.median([r['fwd_walk_s'] for r in rs]):.1f} s, 마지막 3 s 몸통 x 속도 중앙 {np.nanmedian(sp):.3f} "
            f"(범위 {np.nanmin(sp):.3f}~{np.nanmax(sp):.3f}) m/s, y {np.nanmedian([r['speed_y'] for r in rs]):+.3f}, "
            f"회전 {np.nanmedian([r['yaw_rate'] for r in rs]):+.3f} rad/s, 생존 {sum(r['survived'] for r in rs)}/{n}",
            flush=True)
      res.check(f"{case}: 생존 (끝까지 WALK, SAFE 없음)", sum(r["survived"] for r in rs) / n, 1.0, ">=", gate=gate_all)
      # 2026-11-28 walk(model_14996)는 같은 명령에 mjlab에서도 0.096~0.102 m/s (--mjlab-ref). 정책 속도이지 런타임 차이가 아니다
      # -> 전진이 분명한지(> 0.07)와 0.15 명령을 넘지 않는지만 본다. mjlab 기준값과의 비교는 README 8장 표.
      res.check(f"{case}: 전진 속도 중앙 [m/s] (mjlab 같은 명령 약 0.10)", np.nanmedian(sp), 0.07, ">=", gate=gate_all)
      res.check(f"{case}: 전진 속도 중앙 <= 명령 + 0.05", np.nanmedian(sp), 0.20, "<=", gate=gate_all)
    elif case == "standup":
      ts = [r["t_stand"] for r in rs if r["stood"]]
      print(f"   넘겨주기 {sum(r['stood'] for r in rs)}/{n} (일어서기 시간 중앙 {np.median(ts) if ts else float('nan'):.2f} s), "
            f"5 s 뒤 서 있음 {sum(r['standing_5s'] for r in rs)}/{n} (끝 높이 중앙 "
            f"{np.median([r['end_height'] for r in rs]):.3f} m, 방향 오차 중앙 {np.median([r['end_ori_err'] for r in rs]):.3f})",
            flush=True)
      res.check("standup: 넘겨주기(BIPED 도달) 비율 [posture]", sum(r["stood"] for r in rs) / n, 1.0, ">=",
                gate=gate_of["posture"])
      res.check("standup: 넘겨준 뒤 5 s 서 있음 비율 [biped]" + (" [PROVISIONAL biped]" if "biped" in prov else ""),
                sum(r["standing_5s"] for r in rs) / n, 0.85, ">=", gate=gate_of["biped"])
    elif case.startswith("roll"):
      sp = np.array([r["speed"] for r in rs])
      st = np.array([r["speed_after_stop"] for r in rs])
      print(f"   ROLL {sum(r['rolled'] for r in rs)}/{n}, vx 0.6 마지막 3 s 진행 속도 중앙 {np.nanmedian(sp):.3f} "
            f"(범위 {np.nanmin(sp):.3f}~{np.nanmax(sp):.3f}) m/s, 정지 명령 뒤 마지막 1 s |v| 중앙 {np.nanmedian(st):.3f} "
            f"(최대 {np.nanmax(st):.3f}), 생존 {sum(r['survived'] for r in rs)}/{n}", flush=True)
      res.check(f"{case}: 생존 (SAFE 없음)", sum(r["survived"] for r in rs) / n, 1.0, ">=", gate=gate_all)
      res.check(f"{case}: 진행 속도 중앙 - 0.6 (절대값)", abs(np.nanmedian(sp) - 0.6), 0.2, "<=", gate=gate_all)
      res.check(f"{case}: 정지 뒤 |v| 최대", np.nanmax(st), 0.15, "<=", gate=gate_all)
  return res.finish(args.json)


if __name__ == "__main__":
  sys.exit(main())
