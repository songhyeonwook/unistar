"""(c) 행동 일치: 런타임 ActionMapper 관절 목표 == mjlab action term 목표 (ModeJointPositionAction δ 혼합 포함),
그리고 정책 넘겨주기(handoff_reset) 동등성.

    env -u PYTHONPATH ~/miniconda3/envs/mjlab/bin/python deploy/tests/test_c_action_parity.py [--json out.json]

1부 (정책 4개, _parity.py와 같은 rollout, 400스텝 x 16 env, 명령·모드 전환·리셋 섞음):
  - numpy 런타임 행동(런타임 관측) vs torch 정책 행동(env 관측)
  - 관절 목표: ActionMapper.process (exact: δ 시작 = 참 관절각) vs env action term _processed_actions
  - 서보에 가는 목표: env joint_pos_target (= 목표 - 엔코더 편향 b) vs 런타임 목표 - b (실기 서보는 엔코더 좌표로 맞춘다)
  - δ: ActionMapper.delta vs ModeJointPositionAction._delta (모드 정책)
  - real(δ 시작 = 엔코더 각)과 exact의 차이: 활성화 직후 ≤ |b| (실기에서는 참 관절각을 모르므로 생기는 차이, 정보)
2부 (넘겨주기, 자세 정책 env, 16 env, 엎드림 시작, 2족 명령):
  env마다 실제 런타임 Controller(transitions.ModeMachine + PolicySlot posture/biped)가 STAND_UP에서 시작해
  자기 stood_up 판정(FK·추정기·자이로 대리값)으로 BIPED로 넘어가면, 같은 스텝에 mjlab에서는 P.handoff_reset을 부른다.
  비교: 넘겨준 직후 관측(이력 30칸 = 지금 프레임, a_t = a_t-1 = 0) / 그 뒤 관측·관절 목표 (biped 정책).
  env 행동 = Controller 행동 (런타임이 sim을 조종). 엔코더 편향은 끈다 (δ 시작을 정확히 비교하려고).
  덤으로: 넘겨준 뒤 5 s 서 있는지 (참값: 높이 > 0.17 m, 2족 방향 오차 < 0.35).
3부 (넘겨주기, 관절 속도 지연): env 관절 속도 지연을 학습 값(1 스텝)으로 켜고 Controller 정책 칸을 패딩 1(ObsBuilder(spec, 1))로.
  활성화·넘겨주기(Controller._apply -> handoff_reset)·step 경로 전체에서 관측·목표 일치를 본다 (b는 ObsBuilder만 본다).
  넘겨준 뒤 서 있는 비율은 학습 관절 속도 지연(20 ms)에서의 품질 기준값이다 (Controller가 sim을 조종하므로 env 중력 지연을
  'train'으로 켜도 궤적은 같다: Controller는 env 관측을 쓰지 않는다).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

from _common import POLICIES, CommandDriver, Result, make_env, mjlab_setup, t2n  # noqa: E402

BIPED_CMD = dict(mode="biped", gait="wave", frequency=2.0, duty=0.6, swing_height=0.025, body_height=0.0,
                 pitch=0.0, roll=0.0, step_in_place=False, vx=0.0, vy=0.0, wz=0.0)


def handoff_closed_loop(n: int = 16, seconds: float = 9.0, seed: int = 1, device: str = "cuda:0",
                        bias: bool = False, hold_steps: int | None = None, decider: str = "runtime",
                        vel_pad: int = 0) -> dict:
  """decider: runtime = Controller 자신의 stood_up 판정(실기 대리값) / truth = sim 참값 P.stood_up이 참이 된 다음 스텝에
  같은 Controller 넘겨주기를 강제 (rl/eval_standup_handoff.py와 같은 시점, 같은 코드로 비교 기준을 만든다)."""
  import torch
  mjlab_setup()
  from unistar_rl.mdp import posture as P
  from unistar_runtime import MODELS_DIR
  from unistar_runtime.config import load_config
  from unistar_runtime.hardware import SafetyMonitor, SensorState
  from unistar_runtime.loop import Controller, PolicySlot
  from unistar_runtime.observation import projected_gravity
  from unistar_runtime.transitions import State

  holder = {}

  def edit(cfg):
    cfg.curriculum = {}
    cfg.seed = seed
    holder["su"] = {k: v for k, v in cfg.terminations["stood_up"].params.items() if k != "command_name"}
    cfg.terminations = {"time_out": cfg.terminations["time_out"]}
    cfg.events["reset_posture"].params.update(biped_prob=0.0, mid_prob=0.0)
    if not bias:
      cfg.events.pop("encoder_bias", None)

  spec, cfg, env, w = make_env("posture", n, device, edit=edit, obs_delays="joint_vel" if vel_pad else "off")
  su_params = holder["su"]
  CommandDriver(env, spec, np.random.default_rng(seed), fixed=BIPED_CMD)
  robot = env.scene["robot"]
  beh = env.command_manager.get_term("behavior")
  act = env.action_manager.get_term("joint_pos")
  rt = load_config("runtime")
  rt["machine"]["stand_timeout_s"] = 1e9          # 비교 중 모드가 바뀌지 않게 (시간 초과 눕기 끔)
  if hold_steps is not None:
    rt["machine"]["stood_up_hold_steps"] = hold_steps
  base = {nm: PolicySlot(nm, MODELS_DIR) for nm in ("posture", "biped")}

  def slots():
    out = {}
    for nm, b in base.items():          # 정책 가중치는 공유, 관측 이력·행동 버퍼는 env마다
      s = PolicySlot.__new__(PolicySlot)
      s.__dict__.update(b.__dict__)
      s.obs = type(b.obs)(b.spec, vel_pad)
      s.mapper = type(b.mapper)(b.spec)
      out[nm] = s
    return out

  safeties = [SafetyMonitor(rt["safety"]) for _ in range(n)]
  ctrls = [Controller(slots(), rt, safeties[i], np.random.default_rng(seed + i), verbose=False) for i in range(n)]
  obs, _ = w.reset()
  dt = env.step_dt

  def sensors():
    quat, q_b = t2n(robot.data.root_link_quat_w), t2n(robot.data.joint_pos_biased)
    dq, gyro = t2n(robot.data.joint_vel), t2n(robot.data.root_link_ang_vel_b)
    return [SensorState(t=0.0, joint_pos=q_b[i], joint_vel=dq[i], gravity_b=projected_gravity(quat[i]),
                        gyro_b=gyro[i], quat_wxyz=quat[i]) for i in range(n)]

  ss = sensors()
  for i, c in enumerate(ctrls):         # HOLD(walk 자세) 도착 -> STAND_UP 활성화와 같게 (= env 리셋 직후)
    m = c.machine
    m.goal = "biped"
    m.stood_up.reset(was_low=True)
    if decider == "truth":
      m.stood_up.hold_steps = 10 ** 9      # 대리값 판정 끔 (참값으로 넘긴다)
    c._apply(m._go(0.0, State.STAND_UP, "activate", "test: 엎드림에서 일어서기"), ss[i])
    c.clock.phase = float(beh.phase[i])
  lo = np.asarray(spec["joint_limits"]["lower"])
  hi = np.asarray(spec["joint_limits"]["upper"])
  T = int(round(seconds / dt))
  err = {"obs_standup": 0.0, "obs_handoff_step": 0.0, "obs_biped": 0.0, "target_standup": 0.0,
         "target_biped": 0.0, "delta_biped": 0.0}
  t_rt = np.full(n, np.nan)
  t_truth = np.full(n, np.nan)
  truth_ok_at_handoff = np.full(n, np.nan)
  stand_5s = np.full(n, np.nan)
  faults: list[str] = []
  truth_done = np.zeros(n, dtype=bool)
  for k in range(T):
    t = k * dt
    ss = sensors()
    handoff = []
    for i, c in enumerate(ctrls):
      s = ss[i]
      s.t = t
      if c.state == State.SAFE:
        continue
      f = safeties[i].check_sensors(s, True)
      if f:
        c.force_safe(t, f"안전: {f}")
        faults.append(f"env{i} t={t:.2f}: {f}")
        continue
      prev = c.state
      if decider == "truth" and c.state == State.STAND_UP and truth_done[i]:
        c._apply(c.machine._go(t, State.BIPED, "handoff", "참값 stood_up"), s)
        prev = State.STAND_UP
      c.step(s)
      if c.state == State.SAFE:
        faults.append(f"env{i} t={t:.2f}: {c.notes[-1][1]}")
      if prev == State.STAND_UP and c.state == State.BIPED:
        handoff.append(i)
        t_rt[i] = t
    if handoff:
      P.handoff_reset(env, torch.tensor(handoff, device=device))
      obs = w.get_observations()
      truth_ok = t2n(env.__dict__["_stood_up"]["count"])
      for i in handoff:
        truth_ok_at_handoff[i] = float(truth_ok[i] > 0)
    o_env = t2n(obs["actor"])
    actions = np.zeros((n, 15))
    for i, c in enumerate(ctrls):
      if c.state in (State.STAND_UP, State.BIPED) and c.last_action is not None:
        e = float(np.abs(c.slot.obs.vector() - o_env[i]).max())
        key = "obs_handoff_step" if i in handoff else ("obs_biped" if c.state == State.BIPED else "obs_standup")
        err[key] = max(err[key], e)
        actions[i] = c.last_action
    obs, _, _, _ = w.step(torch.as_tensor(actions, dtype=torch.float32, device=device))
    env_tgt = np.clip(t2n(act._processed_actions), lo, hi)
    d_env = t2n(act._delta)
    for i, c in enumerate(ctrls):
      if c.state in (State.STAND_UP, State.BIPED) and c.last_goal is not None:
        key = "target_biped" if c.state == State.BIPED else "target_standup"
        err[key] = max(err[key], float(np.abs(c.last_goal - env_tgt[i]).max()))
        if c.state == State.BIPED:
          err["delta_biped"] = max(err["delta_biped"], float(np.abs(c.slot.mapper.delta - d_env[i]).max()))
    done = t2n(P.stood_up(env, "behavior", **su_params)).astype(bool)
    truth_done |= done
    t_truth = np.where(np.isnan(t_truth) & done, (k + 1) * dt, t_truth)
    g = t2n(robot.data.projected_gravity_b)
    h = t2n(robot.data.root_link_pos_w)[:, 2] - t2n(env.scene.env_origins)[:, 2]
    dirs = np.asarray(spec["pairs"]["dirs"])
    ori = np.linalg.norm(g - dirs[np.argmax(g @ dirs.T, -1)], axis=-1)
    standing = (h > 0.17) & (ori < 0.35)
    for i, c in enumerate(ctrls):
      if not np.isnan(t_rt[i]) and np.isnan(stand_5s[i]) and (k + 1) * dt - t_rt[i] >= 5.0:
        stand_5s[i] = float(standing[i] and c.state == State.BIPED)
  env.close()
  handed = ~np.isnan(t_rt)
  full = handed & ~np.isnan(stand_5s)
  both = handed & ~np.isnan(t_truth)
  return {**err, "num_envs": n, "seconds": seconds, "encoder_bias": bias, "decider": decider, "vel_pad": vel_pad,
          "handoff_rate": float(handed.mean()), "truth_stood_rate": float((~np.isnan(t_truth)).mean()),
          "t_handoff_median": float(np.nanmedian(t_rt)) if handed.any() else float("nan"),
          "t_rt_minus_truth_median": float(np.median(t_rt[both] - t_truth[both])) if both.any() else float("nan"),
          "t_rt_minus_truth_min": float(np.min(t_rt[both] - t_truth[both])) if both.any() else float("nan"),
          "truth_ok_at_handoff_rate": float(np.nanmean(truth_ok_at_handoff)) if handed.any() else float("nan"),
          "evaluated_5s": int(full.sum()), "standing_5s_after_handoff": int(np.nansum(stand_5s[full])),
          "faults": faults[:8], "n_faults": len(faults), "imu_faults": sum("IMU" in f for f in faults)}


def main(argv=None) -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--policies", nargs="+", default=list(POLICIES))
  ap.add_argument("--steps", type=int, default=400)
  ap.add_argument("--num-envs", type=int, default=16)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--device", default="cuda:0")
  ap.add_argument("--skip-rollout", action="store_true")
  ap.add_argument("--handoff-envs", type=int, default=64)
  ap.add_argument("--json", default=None)
  args = ap.parse_args(argv)
  from _parity import rollout

  res = Result("c_action_parity")
  if not args.skip_rollout:
    for pol in args.policies:
      st = rollout(pol, args.steps, args.num_envs, args.seed, args.device)
      res.num(pol, st)
      print(f"[{pol}] {st['steps']} 스텝 x {st['num_envs']} env: 행동 numpy vs torch {st['act_np_vs_torch']:.2e}, "
            f"관절 목표 {st['target']:.2e}, 서보 목표(- b) {st['target_phys']:.2e}, δ {st['delta']:.2e}, "
            f"학습 목표 범위 끝에 걸린 env-스텝 {st['clip_active_steps']}/{st['steps'] * st['num_envs']}, URDF 밖 "
            f"{st['clamp_active_steps']}, 리셋 {st['resets_natural'] + st['resets_forced']}, "
            f"모드 전환 {st['mode_changes']} | real(δ 시작 = 엔코더 각) - exact: 활성화 직후 최대 "
            f"{st.get('real_vs_exact_at_activation', 0):.4f} rad (편향 최대 {st['bias_max']:.3f}), 25스텝 뒤 "
            f"{st.get('real_vs_exact_after_25', 0):.4f} rad | 관절별 범위 끝 비율 {st['clip_joint_frac']}", flush=True)
      res.check(f"{pol} 행동 numpy(런타임 관측) vs torch(env 관측)", st["act_np_vs_torch"], 1e-3, "<")
      res.check(f"{pol} 관절 목표 (ActionMapper vs action term)", st["target"], 1e-5, "<")
      res.check(f"{pol} 서보 목표 (목표 - b vs joint_pos_target)", st["target_phys"], 1e-5, "<")
      res.check(f"{pol} URDF 한계 밖 목표 env-스텝 (학습 자르기 JOINT_TARGET_CLIP 안쪽)", st["clamp_active_steps"], 0, "==")
      if pol != "walk":
        res.check(f"{pol} δ (ActionMapper.delta vs _delta)", st["delta"], 1e-5, "<")
        res.check(f"{pol} real δ 시작 차이 <= 엔코더 편향", st.get("real_minus_bias_at_activation", 0.0), 1e-6, "<=")
  rates = {}
  for bias in (False, True):
    for decider in ("runtime", "truth"):
      h = handoff_closed_loop(args.handoff_envs, 9.0, args.seed + 1, args.device, bias=bias, decider=decider)
      tag = f"{'편향 ±0.02' if bias else '편향 0'}, {decider}"
      res.num(f"handoff_{'bias' if bias else 'nobias'}_{decider}", h)
      rate = h["standing_5s_after_handoff"] / max(h["evaluated_5s"], 1)
      rates[(bias, decider)] = rate
      print(f"[handoff, {tag}] 넘겨주기 {h['handoff_rate']:.0%} (중앙 {h['t_handoff_median']:.2f} s, 참값 stood_up "
            f"{h['truth_stood_rate']:.0%}, 넘긴 시각 - 참값 중앙 {h['t_rt_minus_truth_median']:+.2f} s, 최소 "
            f"{h['t_rt_minus_truth_min']:+.2f} s, 넘길 때 참값 조건 만족 {h['truth_ok_at_handoff_rate']:.0%}) | 오차: "
            f"관측 일어서기 {h['obs_standup']:.1e}, 넘긴 스텝 {h['obs_handoff_step']:.1e}, 2족 {h['obs_biped']:.1e}, "
            f"목표 일어서기 {h['target_standup']:.1e}, 2족 {h['target_biped']:.1e}, δ {h['delta_biped']:.1e} | "
            f"넘긴 뒤 5 s 서 있음 {h['standing_5s_after_handoff']}/{h['evaluated_5s']} ({rate:.0%}), 넘어짐·안전 "
            f"{h['n_faults']} {h['faults'][:2]}", flush=True)
      if not bias:
        res.check(f"[{decider}] handoff 직후 관측 (Controller vs P.handoff_reset)", h["obs_handoff_step"], 1e-4, "<")
        res.check(f"[{decider}] handoff 뒤 2족 관측", h["obs_biped"], 1e-3, "<")
        res.check(f"[{decider}] handoff 뒤 2족 관절 목표", h["target_biped"], 1e-5, "<")
        res.check(f"[{decider}] handoff 뒤 δ", h["delta_biped"], 1e-5, "<")
        res.check(f"[{decider}] 일어서기 중 관측", h["obs_standup"], 1e-4, "<")
        res.check(f"[{decider}] 일어서기 중 관절 목표", h["target_standup"], 1e-5, "<")
      else:
        res.check(f"[{decider}] handoff 뒤 2족 관절 목표 (편향: δ 시작 차이 ≤ |b|)", h["target_biped"], 0.0201, "<")
      res.check(f"넘겨주기 비율 ({tag})", h["handoff_rate"], 0.9, ">=")
      res.check(f"IMU 검사(가속도계 없음, 자이로 운동학) 거짓 경보 ({tag})", h["imu_faults"], 0, "==")
    # 넘겨준 뒤 서 있는 비율은 정책 성능 (rl/eval_standup_handoff.py 기준값도 ~86%). 런타임 대리값 판정이
    # 참값 판정보다 크게 나쁘지 않은지만 본다 (같은 env 수·seed, 표본 64)
    res.check(f"넘겨준 뒤 5 s 서 있음: 런타임 판정 - 참값 판정 ({'편향' if bias else '편향 0'})",
              rates[(bias, "runtime")] - rates[(bias, "truth")], -0.1, ">=")
  # 3부: env 관절 속도 지연 1 스텝 (학습 값) + Controller 패딩 1 -> 활성화·넘겨주기·2족 전 경로 일치
  h = handoff_closed_loop(args.handoff_envs, 9.0, args.seed + 1, args.device, bias=False, decider="runtime", vel_pad=1)
  res.num("handoff_nobias_runtime_velpad1", h)
  rate = h["standing_5s_after_handoff"] / max(h["evaluated_5s"], 1)
  print(f"[handoff, 편향 0, runtime, 관절 속도 지연 1 스텝 + 패딩 1] 넘겨주기 {h['handoff_rate']:.0%} | 오차: 관측 일어서기 "
        f"{h['obs_standup']:.1e}, 넘긴 스텝 {h['obs_handoff_step']:.1e}, 2족 {h['obs_biped']:.1e}, 목표 일어서기 "
        f"{h['target_standup']:.1e}, 2족 {h['target_biped']:.1e}, δ {h['delta_biped']:.1e} | 넘긴 뒤 5 s 서 있음 "
        f"{h['standing_5s_after_handoff']}/{h['evaluated_5s']} ({rate:.0%}, 학습 관절 속도 지연에서의 기준값), 넘어짐·안전 "
        f"{h['n_faults']}", flush=True)
  res.check("[패딩 1] handoff 직후 관측 (Controller vs P.handoff_reset, 관절 속도 지연 1)", h["obs_handoff_step"], 1e-4, "<")
  res.check("[패딩 1] 일어서기 중 관측 (활성화 포함)", h["obs_standup"], 1e-4, "<")
  res.check("[패딩 1] handoff 뒤 2족 관측", h["obs_biped"], 1e-3, "<")
  res.check("[패딩 1] 일어서기 중 관절 목표", h["target_standup"], 1e-5, "<")
  res.check("[패딩 1] handoff 뒤 2족 관절 목표", h["target_biped"], 1e-5, "<")
  res.check("[패딩 1] 넘겨주기 비율", h["handoff_rate"], 0.9, ">=")
  return res.finish(args.json)


if __name__ == "__main__":
  sys.exit(main())
