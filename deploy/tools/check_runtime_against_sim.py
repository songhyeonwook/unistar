"""실기 런타임(deploy/unistar_runtime, numpy) == 학습 시뮬레이션(mjlab) 확인.

    env -u PYTHONPATH ~/miniconda3/envs/mjlab/bin/python deploy/tools/check_runtime_against_sim.py --policy walk
    (--policy all 이면 네 정책 모두)

mjlab play env를 굴리면서, 런타임 코드가 '실기에서 얻을 수 있는 값'만으로 만든 것과 비교한다:
  입력: 루트 쿼터니언(IMU 대신), 엔코더 각(편향 포함)·속도, 조종 명령(시뮬레이션 명령 상태를 OperatorCommand로)
  런타임: CommandLimiter -> GaitClock(위상·지지 쌍·clock) -> ObsBuilder(30프레임 이력) -> NumpyPolicy -> ActionMapper
  비교: 관측 [2550], 행동 (numpy 런타임 vs torch), 관절 목표 (ActionMapper vs mjlab action term)
또 FK(발바닥 site·패드·발바닥 법선)를 MuJoCo 값과, stood_up 대리값(FK 높이·FK 접지·추정기 속도)을 참값과 비교한다.
시작 위상만 리셋 때 시뮬레이션에서 한 번 읽는다 (학습 때 무작위로 뽑는 값).
"""
import argparse
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

DEPLOY = Path(__file__).resolve().parents[1]
ROOT = DEPLOY.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DEPLOY))
import unistar_rl  # noqa: E402,F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.managers.scene_entity_config import SceneEntityCfg  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402
from unistar_rl.mdp import posture as P  # noqa: E402
from unistar_runtime.action import ActionMapper  # noqa: E402
from unistar_runtime.commands import MODES, CommandLimiter, GaitClock, OperatorCommand  # noqa: E402
from unistar_runtime.config import load_policy_spec  # noqa: E402
from unistar_runtime.observation import ObsBuilder, projected_gravity  # noqa: E402
from unistar_runtime.policy import load_policy  # noqa: E402
from unistar_runtime import transitions as T  # noqa: E402


def match_action_clip(cfg, spec: dict) -> None:
  """기준 sim: 관절 목표 자르기 = 학습 값 (json target_clip과 env 설정이 같아야), 관측 지연 끔
  (런타임 ObsBuilder 기본 = 학습 관측 정의를 지연 흉내 없이. 관절 속도 패딩 검사는 tests/test_b_obs_parity.py)."""
  sys.path.insert(0, str(DEPLOY / "tests"))
  from _common import match_training
  match_training(cfg, spec, "off")


def check(policy: str, steps: int, n: int, dev: str) -> dict:
  spec = load_policy_spec(policy)
  task = spec["load_task"]
  ckpt = ROOT / spec["checkpoint"]
  cfg = load_env_cfg(task, play=True)
  cfg.scene.num_envs = n
  match_action_clip(cfg, spec)
  # 계산 경로 비교가 목적이라 시간 종료 말고는 끄고 끝까지 굴린다 (넘어짐·성공 종료로 비교가 짧아지지 않게)
  cfg.terminations = {k: v for k, v in cfg.terminations.items() if k == "time_out"}
  cfg.curriculum.pop("overspeed", None)          # 과속 종료 기준을 바꾸는 커리큘럼 (종료 항목을 뺐으므로)
  if policy == "biped":
    # 2족 play 설정은 커리큘럼이 진행도 0에서 다시 시작해 쉬운 명령(duty 0.65~0.75 등)을 뽑는다.
    # 체크포인트 시점 명령 분포로 고정한다: json commands (export_policies가 텐서보드 진행도로 다시 계산한 값, SPEC 7장)
    cfg.curriculum.pop("biped_progress", None)
    c = spec["commands"]
    cur = c.get("curriculum") or {}
    b = cfg.commands["behavior"]
    b.step_in_place_prob = float(cur.get("step_in_place_prob", 0.7 if c.get("step_in_place_allowed") else 0.0))
    b.swing_height_range, b.biped_duty_range = tuple(c["swing_height"]), tuple(c["duty"])
    b.biped_freq_range = tuple(c["frequency"])
    tw = cfg.commands["twist"]
    tw.ranges.lin_vel_x, tw.ranges.lin_vel_y = tuple(c["twist"]["vx"]), tuple(c["twist"]["vy"])
    tw.ranges.ang_vel_z = tuple(c["twist"]["wz"])
    smin = float((cur.get("params") or {}).get("standing_min", 0.2))
    tw.rel_standing_envs = 1.0 - (1.0 - smin) * float(cur.get("command_scale", 1.0))
    print(f"[biped] 명령 분포 = json (진행도 {cur.get('progress')}, it {spec['iteration']}): twist {c['twist']}, "
          f"제자리 걸음 {b.step_in_place_prob:.2f}, duty {c['duty']}, 주파수 {c['frequency']}", flush=True)
  env = ManagerBasedRlEnv(cfg, device=dev)
  w = RslRlVecEnvWrapper(env)
  runner = (load_runner_cls(task) or MjlabOnPolicyRunner)(w, asdict(load_rl_cfg(task)), device=dev)
  runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=dev)
  pol = runner.get_inference_policy(device=dev)
  npol = load_policy(policy)

  robot = env.scene["robot"]
  beh = env.command_manager.get_term("behavior")
  twist = env.command_manager.get_term("twist")
  act = env.action_manager.get_term("joint_pos")
  gait_names = beh.gait_names
  t2n = lambda t: t.detach().cpu().numpy().astype(np.float64)  # noqa: E731
  feet = SceneEntityCfg("robot", site_names=tuple(f"foot_{i}" for i in range(1, 6)),
                        geom_names=tuple(f"foot_{i}_{k}_collision" for i in range(1, 6) for k in range(5)))
  feet.resolve(env.scene)

  limiter = CommandLimiter(spec)
  clocks = [GaitClock(spec) for _ in range(n)]
  obs_b = [ObsBuilder(spec) for _ in range(n)]
  maps = [ActionMapper(spec) for _ in range(n)]
  err = {k: 0.0 for k in ("obs", "clock", "act_np_vs_torch", "target", "limiter", "fk_site", "fk_pad", "sole_cos")}
  hstats = []

  def sim_cmd(i):
    """시뮬레이션 명령 상태 -> 조종기 명령 (실기에서는 조종기가 준다)."""
    tw = t2n(twist.command[i])
    return OperatorCommand(vx=tw[0], vy=tw[1], wz=tw[2], gait=gait_names[int(beh.gait[i])],
                           frequency=float(beh.frequency[i]), duty=float(beh.duty[i]),
                           swing_height=float(beh.swing_height[i]), body_height=float(beh.body_height[i]),
                           pitch=float(beh.pitch[i]), roll=float(beh.roll[i]),
                           step_in_place=bool(beh.step_in_place[i])), MODES[int(beh.mode[i])]

  def frames(first: bool):
    quat = t2n(robot.data.root_link_quat_w)
    q = t2n(robot.data.joint_pos_biased)
    dq = t2n(robot.data.joint_vel)
    out, pcs = [], []
    for i in range(n):
      op, mode = sim_cmd(i)
      pc = limiter(op, mode)
      # 학습 범위 자르기가 시뮬레이션 명령을 바꾸지 않아야 한다 (twist는 아래 GaitClock이 패턴 상한으로 자름)
      ref = np.array([op.frequency, op.duty, op.swing_height, op.body_height, op.pitch, op.roll])
      got = np.array([pc.frequency, pc.duty, pc.swing_height, pc.body_height, pc.pitch, pc.roll])
      err["limiter"] = max(err["limiter"], float(np.abs(ref - got).max()), abs(op.vx - pc.vx), abs(op.wz - pc.wz))
      g = projected_gravity(quat[i])
      if first:
        clocks[i].reset(phase=float(beh.phase[i]))
      tw, b, clk = clocks[i].update(pc, g, advance=not first)
      m = maps[i]
      out.append(obs_b[i].frame(g, q[i], dq[i], m.last_action, m.prev_action, tw, b, clk))
      pcs.append(pc)
    return out, pcs

  obs, _ = w.reset()
  q_true = t2n(robot.data.joint_pos)
  for i in range(n):
    maps[i].handoff_reset(q_true[i])
  fr, pcs = frames(first=True)
  for i in range(n):
    obs_b[i].reset(fr[i])
  stop = steps
  for step in range(steps):
    o_rt = np.stack([ob.vector() for ob in obs_b])
    o_sim = t2n(obs["actor"])
    err["obs"] = max(err["obs"], float(np.abs(o_rt - o_sim).max()))
    err["clock"] = max(err["clock"], float(np.abs(o_rt[:, -10:] - o_sim[:, -10:]).max()))
    with torch.no_grad():
      a_torch = pol(obs)
    a_t = t2n(a_torch)
    a_np = np.stack([npol(o)[0] for o in o_rt.astype(np.float32)])
    err["act_np_vs_torch"] = max(err["act_np_vs_torch"], float(np.abs(a_np - a_t).max()))
    targets = np.stack([maps[i].process(a_t[i], pcs[i].mode, clocks[i].support_pair, clocks[i].pair_valid)
                        for i in range(n)])
    obs, _, dones, _ = w.step(a_torch)
    err["target"] = max(err["target"], float(np.abs(targets - t2n(act._processed_actions)).max()))
    # FK (물리 스텝 뒤 상태)
    qt = t2n(robot.data.joint_pos)
    pos, quat = t2n(robot.data.root_link_pos_w), t2n(robot.data.root_link_quat_w)
    site_w = t2n(robot.data.site_pos_w[:, feet.site_ids])
    pad_w = t2n(robot.data.geom_pos_w[:, feet.geom_ids]).reshape(n, 5, 5, 3)
    sole = t2n(P._sole_down_cos(env, feet))
    for i in range(n):
      from unistar_runtime.observation import quat_to_rotmat
      r = quat_to_rotmat(quat[i])
      err["fk_site"] = max(err["fk_site"], float(np.abs(pos[i] + T.foot_sites(qt[i]) @ r.T - site_w[i]).max()))
      err["fk_pad"] = max(err["fk_pad"], float(np.abs(pos[i] + T.foot_pads(qt[i]) @ r.T - pad_w[i]).max()))
      g = projected_gravity(quat[i])
      err["sole_cos"] = max(err["sole_cos"], float(np.abs(T.sole_down_cos(g, qt[i]) - sole[i]).max()))
      h_fk, _ = T.body_height(g, qt[i])
      hstats.append((h_fk, pos[i, 2] - t2n(env.scene.env_origins)[i, 2]))
    if t2n(dones).any():
      stop = step + 1
      print(f"  step {step}: 리셋 {np.nonzero(t2n(dones))[0].tolist()} -> 비교 종료")
      break
    fr, pcs = frames(first=False)
    for i in range(n):
      obs_b[i].push(fr[i])
  h = np.asarray(hstats)
  err["fk_height_mean_abs"] = float(np.abs(h[:, 0] - h[:, 1]).mean()) if len(h) else float("nan")
  err["steps"] = stop
  env.close()
  return err


def check_standup(n: int, seconds: float, dev: str, hold_steps: int = 5, contact_eps: float = 0.006) -> None:
  """자세 정책 일어서기 (5족 엎드림 시작, 2족 명령)에서 stood_up 판정 비교:
  시뮬레이션 참값(posture.py stood_up, 접촉 센서·루트 속도) vs 런타임 StoodUpDetector(FK 높이·FK 접지·추정기 속도·자이로)."""
  spec = load_policy_spec("posture")
  task = spec["load_task"]
  cfg = load_env_cfg(task, play=True)
  cfg.scene.num_envs = n
  match_action_clip(cfg, spec)
  cfg.curriculum = {}
  su_params = {k: v for k, v in cfg.terminations["stood_up"].params.items() if k != "command_name"}
  cfg.terminations = {"time_out": cfg.terminations["time_out"]}
  cfg.events["reset_posture"].params.update(biped_prob=0.0, mid_prob=0.0)
  env = ManagerBasedRlEnv(cfg, device=dev)
  w = RslRlVecEnvWrapper(env)
  runner = (load_runner_cls(task) or MjlabOnPolicyRunner)(w, asdict(load_rl_cfg(task)), device=dev)
  runner.load(str(ROOT / spec["checkpoint"]), load_cfg={"actor": True}, strict=True, map_location=dev)
  pol = runner.get_inference_policy(device=dev)
  npol = load_policy("posture")
  robot = env.scene["robot"]
  beh = env.command_manager.get_term("behavior")
  t2n = lambda t: t.detach().cpu().numpy().astype(np.float64)  # noqa: E731
  det = [T.StoodUpDetector(spec["stood_up"], spec, hold_steps=hold_steps, contact_eps=contact_eps) for _ in range(n)]
  for d in det:
    d.reset(was_low=True)
  obs, _ = w.reset()
  env.__dict__["_stood_up"]["was_low"][:] = True
  T_steps = int(seconds / env.step_dt)
  diff: dict[str, int] = {}
  feet = SceneEntityCfg("robot", site_names=tuple(f"foot_{i}" for i in range(1, 6)))
  feet.resolve(env.scene)
  p = su_params

  def sim_conditions(i):
    g = t2n(robot.data.projected_gravity_b)[i]
    k = int(np.argmax(np.asarray(spec["pairs"]["dirs"]) @ g))
    a_, b_ = spec["pairs"]["legs"][k]
    h = t2n(robot.data.root_link_pos_w)[i, 2] - t2n(env.scene.env_origins)[i, 2]
    contact = t2n(P._foot_contact(env, "feet_contact"))[i]
    sole = t2n(P._sole_down_cos(env, feet))[i]
    return {"height": h > p["min_height"], "contact": contact[a_] > 0 and contact[b_] > 0,
            "lin_vel": np.linalg.norm(t2n(robot.data.root_link_lin_vel_w)[i]) < p["max_lin_vel"],
            "ang_vel": np.linalg.norm(t2n(robot.data.root_link_ang_vel_w)[i]) < p["max_ang_vel"],
            "sole": min(sole[a_], sole[b_]) > np.cos(np.radians(p["sole_tol_deg"]))}

  t_sim = np.full(n, np.nan)
  t_rt = np.full(n, np.nan)
  agree, total = 0, 0
  for k in range(T_steps):
    beh.mode[:] = P.BIPED
    beh.time_left[:] = 1e9
    beh.frequency[:], beh.duty[:], beh.swing_height[:], beh.body_height[:] = 2.0, 0.6, 0.025, 0.0
    beh.pitch[:], beh.roll[:], beh.step_in_place[:] = 0.0, 0.0, False
    with torch.no_grad():
      a = pol(obs)
    est = npol(t2n(obs["actor"]).astype(np.float32))[1]       # 직전 관측의 추정기 출력 (런타임과 같은 1스텝 늦은 값)
    obs, _, _, _ = w.step(a)
    done_sim = t2n(P.stood_up(env, "behavior", **su_params)).astype(bool)
    quat, q = t2n(robot.data.root_link_quat_w), t2n(robot.data.joint_pos_biased)
    gyro = t2n(robot.data.root_link_ang_vel_b)
    for i in range(n):
      done_rt = det[i].update(True, projected_gravity(quat[i]), q[i], gyro[i], est[i, :3])
      if done_sim[i] and np.isnan(t_sim[i]):
        t_sim[i] = k * env.step_dt
      if done_rt and np.isnan(t_rt[i]):
        t_rt[i] = k * env.step_dt
      if np.isnan(t_sim[i]) and np.isnan(t_rt[i]):
        ok_sim = env.__dict__["_stood_up"]["count"][i].item() > 0
        agree += int(ok_sim == (det[i].count > 0))
        total += 1
        if ok_sim != (det[i].count > 0):     # 어느 조건이 다른지 (참값 조건과 런타임 대리 조건)
          truth = sim_conditions(i)
          for key, val in truth.items():
            if key in det[i].info and bool(det[i].info[key]) != bool(val):
              diff[key] = diff.get(key, 0) + 1
  both = ~np.isnan(t_sim) & ~np.isnan(t_rt)
  print(f"[stood_up] {n} env, {seconds:.0f} s, hold {hold_steps} 스텝, 접지 eps {contact_eps * 1e3:.0f} mm: 참값 성공 {np.mean(~np.isnan(t_sim)):.0%} "
        f"(중앙 {np.nanmedian(t_sim):.2f} s), 런타임 대리값 성공 {np.mean(~np.isnan(t_rt)):.0%} "
        f"(중앙 {np.nanmedian(t_rt):.2f} s), 둘 다 성공한 env의 판정 시각 차 (런타임 - 참값) "
        f"중앙 {np.median(t_rt[both] - t_sim[both]) if both.any() else float('nan'):+.2f} s, "
        f"최소 {np.min(t_rt[both] - t_sim[both]) if both.any() else float('nan'):+.2f} s, "
        f"성공 전 스텝별 '조건 만족' 일치율 {agree / max(total, 1):.1%}")
  print(f"   불일치 스텝에서 참값과 대리값이 다른 조건 (횟수): {diff}")
  print(f"   env별 판정 시각 차 [s]: {np.round(t_rt - t_sim, 2).tolist()}")
  env.close()


def main():
  ap = argparse.ArgumentParser()
  ap.add_argument("--policy", default="all", choices=("all", "walk", "roll", "biped", "posture", "stood_up"))
  ap.add_argument("--steps", type=int, default=150)
  ap.add_argument("--num-envs", type=int, default=8)
  ap.add_argument("--device", default="cuda:0")
  ap.add_argument("--hold-steps", type=int, default=5, help="stood_up: 런타임 연속 스텝 (학습 5)")
  ap.add_argument("--contact-eps", type=float, default=0.006, help="stood_up: FK 접지 대리 허용 [m]")
  args = ap.parse_args()
  if args.policy == "stood_up":
    check_standup(max(args.num_envs, 32), 4.0, args.device, args.hold_steps, args.contact_eps)
    return
  names = ("walk", "roll", "biped", "posture") if args.policy == "all" else (args.policy,)
  for name in names:
    e = check(name, args.steps, args.num_envs, args.device)
    print(f"[{name}] {e['steps']} 스텝, 최대 오차: 관측 {e['obs']:.2e} (clock {e['clock']:.2e}), "
          f"numpy 런타임 vs torch 행동 {e['act_np_vs_torch']:.2e}, 관절 목표 {e['target']:.2e}, "
          f"명령 자르기 변화 {e['limiter']:.2e} | FK site {e['fk_site']:.1e} m, 패드 {e['fk_pad']:.1e} m, "
          f"발바닥 cos {e['sole_cos']:.1e}, FK 높이 평균 오차 {e['fk_height_mean_abs'] * 1e3:.1f} mm")


if __name__ == "__main__":
  main()
