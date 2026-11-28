"""sim2sim 평가: 실기 런타임(deploy/unistar_runtime)을 CPU MuJoCo 백엔드로 시나리오별 여러 seed 실행하고 요약.

    env -u PYTHONPATH ~/miniconda3/envs/mjlab/bin/python deploy/sim2sim/evaluate.py --scenario standup --seeds 16
    (--scenario all, --delay-ms 10-30, --delay-hold 0.9, --vel-lag-ms 30, --grav-lag-ms 0, --encoder-bias 0.02,
     --hold-steps 5, --jobs 8, --set obs.joint_vel_pad_steps=auto)
    관절 속도 센서 지연 기본 30 ms (실기 XL330 예상, BAM. 학습은 20 ms). obs.joint_vel_pad_steps auto는 --vel-lag-ms로 고른다.

시작 yaw·지지 쌍·위상·명령 지연은 seed마다 다르다. 지표 (참값은 시뮬레이션에서):
  standup : 일어서기 성공(BIPED 도달)·걸린 시간, 2족 중 넘어짐(SAFE), 눕기 후 HOLD 도달, 관절 최고속도, 10.8 초과 스텝
  walk    : 명령 구간별 몸통 속도 (몸통 좌표 x·y, z축 회전) / 명령
  roll    : 구르는 속도 (진행 방향 f = a x e_z), 넘어짐
  full    : 보행 -> 일어서기 -> 2족 -> 눕기 -> 보행이 SAFE 없이 끝까지
"""
from __future__ import annotations

import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):   # 병렬 프로세스마다 BLAS 1스레드
  os.environ.setdefault(_k, "1")
import numpy as np  # noqa: E402

DEPLOY = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(DEPLOY))

STATE_NAMES = ("safe", "hold", "walk", "stand_up", "biped", "lie_down", "roll")


def run_one(scenario: str, seed: int, delay: str, bias: float, hold_steps: int | None, models: str,
            overrides: list[str], delay_hold: float = 0.9, vel_lag_ms: float = 30.0, grav_lag_ms: float = 0.0,
            delay_reset_zero: bool = False) -> dict:
  import mujoco
  from unistar_runtime.config import apply_overrides, load_config
  from unistar_runtime.hardware import SafetyMonitor
  from unistar_runtime.loop import ControlLoop, build_controller, parse_delay
  from unistar_runtime.teleop import SCENARIOS, ScriptOperator
  from sim2sim.backend import MujocoBackend

  rt = load_config("runtime")
  apply_overrides(rt, SCENARIOS[scenario].get("set", []) + list(overrides))
  if hold_steps is not None:
    rt["machine"]["stood_up_hold_steps"] = hold_steps
  sc = SCENARIOS[scenario]
  start = sc["start"]
  if start == "roll":
    rt["machine"]["allow_roll"] = True
  safety = SafetyMonitor(rt["safety"])
  ctrl = build_controller(Path(models), rt, safety, seed, verbose=False, vel_lag_ms=vel_lag_ms)
  backend = MujocoBackend(start=start, delay_ms=parse_delay(delay), delay_hold=delay_hold, encoder_bias=bias, seed=seed,
                          vel_delay_steps=int(round(vel_lag_ms / 5.0)), grav_delay_steps=int(round(grav_lag_ms / 5.0)),
                          delay_reset_zero=delay_reset_zero)
  loop = ControlLoop(backend, ctrl, safety, ScriptOperator(sc["events"], scenario), max_seconds=60.0,
                     start_pose="roll" if start == "roll" else "walk", soft_start=start == "prone")
  d = loop.run()
  d["mujoco"] = mujoco.__version__
  return summarize(scenario, d)


def _world_wz(d: dict, idx: np.ndarray) -> np.ndarray:
  """월드 수직축 회전 속도 = 자이로(몸통 좌표) · 몸통 기준 위 방향 (-g_b)."""
  return np.sum(d["gyro"][idx] * -d["g"][idx], -1)


def _seg(d: dict, state: str) -> np.ndarray:
  return d["state"] == STATE_NAMES.index(state)


def summarize(scenario: str, d: dict) -> dict:
  t, st = d["t"], d["state"]
  notes = [str(x) for x in d["notes"]]
  safe_notes = [n for n in notes if n.startswith("-> safe")]
  r = {"safe": safe_notes[0] if safe_notes else "", "end_state": STATE_NAMES[int(st[-1])],
       "dq_max": float(np.nanmax(np.abs(d["dq"][st != 0]))) if np.any(st != 0) else 0.0,
       "over_steps": int(np.sum(np.abs(d["dq"][st != 0]).max(-1) > 10.8)) if np.any(st != 0) else 0,
       "tau_rms_max": float(np.sqrt(np.mean(d["truth_torque"][st >= 2] ** 2, 0)).max()) if np.any(st >= 2) else 0.0,
       "compute_ms_p95": float(np.percentile(d["timing_ms"][:, 1], 95)), "mujoco": d.get("mujoco", "")}
  pos = d["truth_base_pos"]
  if scenario in ("standup", "full"):
    su, bp = _seg(d, "stand_up"), _seg(d, "biped")
    r["stood"] = bool(bp.any())
    if bp.any() and su.any():
      r["t_stand"] = float(t[bp][0] - t[su][0])
    r["biped_fell"] = bool(r["safe"] and "biped" in r["safe"])
    r["lay_down"] = bool(bp.any() and np.any(_seg(d, "hold") & (t > t[bp][-1])))
    if bp.any():
      r["biped_h_min"] = float(pos[bp, 2].min())
  if scenario in ("walk", "full"):
    w = _seg(d, "walk")
    cmd = d["frame"][:, 63:66]                                 # 관측 프레임의 twist 칸 (자른 뒤 값)
    vb, wb = d["truth_base_lin_vel_b"], d["truth_base_ang_vel_b"]
    r["walk_track"] = []
    for c in np.unique(np.round(cmd[w], 6), axis=0) if w.any() else []:
      idx = np.nonzero(w & np.all(np.abs(cmd - c) < 1e-6, -1))[0]
      if len(idx) < 75 or not np.any(c):
        continue
      idx = idx[25:]                                           # 명령 바뀐 뒤 0.5 s 제외
      r["walk_track"].append((np.round(c, 3).tolist(), np.round(vb[idx, :2].mean(0), 3).tolist(),
                              round(float(wb[idx, 2].mean()), 3)))
  if scenario == "roll":
    ro = _seg(d, "roll")
    r["rolled"] = bool(ro.any())
    r["roll_fell"] = bool(r["safe"] and "roll" in r["safe"])
    cmd = d["frame"][:, 63:66]
    a = d["truth_body_z_w"]
    f = np.stack([a[:, 1], -a[:, 0]], -1)                      # 진행 방향 = 축 x e_z (posture.py _roll_frame)
    f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-9
    v_f = np.sum(d["truth_base_lin_vel_w"][:, :2] * f, -1)
    for name, (vx, wz) in (("v0.6", (0.6, 0.0)), ("v0.6_w0.5", (0.6, 0.5))):
      idx = np.nonzero(ro & np.all(np.abs(cmd - [vx, 0, wz]) < 1e-6, -1))[0][50:]
      if len(idx):
        r[f"speed_{name}"] = round(float(v_f[idx].mean()), 3)
        r[f"yaw_rate_{name}"] = round(float(np.mean(_world_wz(d, idx))), 3)
  return r


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--scenario", default="standup", choices=("standup", "walk", "roll", "full", "all"))
  ap.add_argument("--seeds", type=int, default=16)
  ap.add_argument("--jobs", type=int, default=8)
  ap.add_argument("--delay-ms", default="10-30", help="명령 지연 [ms] (학습 2~6 물리 스텝)")
  ap.add_argument("--delay-hold", type=float, default=0.9, help="물리 스텝마다 지연 유지 확률 (학습 0.9)")
  ap.add_argument("--delay-reset-zero", action="store_true", help="명령 지연 0에서 시작 (학습 리셋 과도 구간)")
  ap.add_argument("--vel-lag-ms", type=float, default=30.0, help="관절 속도 센서 지연 [ms] (5 ms 단위, 실기 XL330 약 30)")
  ap.add_argument("--grav-lag-ms", type=float, default=0.0, help="IMU 중력·자이로 지연 [ms] (5 ms 단위)")
  ap.add_argument("--encoder-bias", type=float, default=0.0)
  ap.add_argument("--hold-steps", type=int, default=None, help="stood_up 연속 스텝 (기본: runtime.yaml)")
  ap.add_argument("--models", default=str(DEPLOY / "models"))
  ap.add_argument("--set", nargs="*", default=[], help="runtime.yaml 덮어쓰기, 예: machine.hold_settle_s=0")
  args = ap.parse_args()
  scenarios = ("walk", "standup", "roll", "full") if args.scenario == "all" else (args.scenario,)
  for sc in scenarios:
    with ProcessPoolExecutor(args.jobs) as ex:
      res = list(ex.map(run_one, [sc] * args.seeds, range(args.seeds), [args.delay_ms] * args.seeds,
                        [args.encoder_bias] * args.seeds, [args.hold_steps] * args.seeds,
                        [args.models] * args.seeds, [args.set] * args.seeds, [args.delay_hold] * args.seeds,
                        [args.vel_lag_ms] * args.seeds, [args.grav_lag_ms] * args.seeds,
                        [args.delay_reset_zero] * args.seeds))
    n = len(res)
    print(f"== {sc}: {n} seeds, 명령 지연 {args.delay_ms} ms (유지 {args.delay_hold}{', 0에서 시작' if args.delay_reset_zero else ''}), "
          f"센서 지연 관절 속도 {args.vel_lag_ms:.0f} / IMU {args.grav_lag_ms:.0f} ms, 엔코더 편향 ±{args.encoder_bias} rad, "
          f"MuJoCo {res[0]['mujoco']}")
    safe = [r["safe"] for r in res if r["safe"]]
    print(f"   SAFE로 끝남 {len(safe)}/{n}" + (f": {safe[:4]}" if safe else ""))
    print(f"   관절 최고속도 중앙 {np.median([r['dq_max'] for r in res]):.1f} (최대 {max(r['dq_max'] for r in res):.1f}) rad/s, "
          f"10.8 초과 스텝 합 {sum(r['over_steps'] for r in res)}, 관절 토크 RMS 최대 중앙 "
          f"{np.median([r['tau_rms_max'] for r in res]):.2f} N·m, 추론 95% {np.median([r['compute_ms_p95'] for r in res]):.2f} ms")
    if sc in ("standup", "full"):
      ts = [r["t_stand"] for r in res if "t_stand" in r]
      print(f"   일어서기 {sum(r['stood'] for r in res)}/{n} (걸린 시간 중앙 {np.median(ts) if ts else float('nan'):.2f} s), "
            f"2족 중 넘어짐 {sum(r['biped_fell'] for r in res)}, 눕기 후 HOLD {sum(r['lay_down'] for r in res)}/{n}, "
            f"끝 상태 {[r['end_state'] for r in res]}")
    if sc in ("walk", "full"):
      for r in res[:3]:
        print("   보행 [(명령 vx vy wz), 몸통 속도 (vx, vy), 몸통 z 회전]:", r.get("walk_track"))
    if sc == "roll":
      print(f"   롤링 시작 {sum(r['rolled'] for r in res)}/{n}, 넘어짐 {sum(r['roll_fell'] for r in res)}, "
            f"속도(v 0.6) 중앙 {np.median([r.get('speed_v0.6', np.nan) for r in res]):.2f} m/s, "
            f"(v 0.6, wz 0.5) 속도 {np.nanmedian([r.get('speed_v0.6_w0.5', np.nan) for r in res]):.2f} m/s "
            f"회전 {np.nanmedian([r.get('yaw_rate_v0.6_w0.5', np.nan) for r in res]):.2f} rad/s")


if __name__ == "__main__":
  main()
