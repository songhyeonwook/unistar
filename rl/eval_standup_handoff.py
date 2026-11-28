"""자세 전환(일어서기) -> 2족 정책 넘겨주기 평가 (2026-11-27, 자세 v8~ 구조).

    python rl/eval_standup_handoff.py --posture <자세 ckpt> --biped <2족 ckpt> [--start prone|mid|biped] [--seconds 10]

자세 정책으로 2족 명령을 따라 일어나다가, 학습 때의 일어서기 성공 조건(posture_env_cfg의 stood_up 종료와 같은 값)을
만족하면 그 로봇만 2족 정책으로 넘긴다. 2족 정책은 추정기 출력 차원이 달라도(4/5) 따로 만들어 불러온다.
출력: 일어서기 성공 비율·걸린 시간, 넘겨준 뒤 끝까지 서 있는 비율(높이 > 0.17, 2족 방향 오차 < 0.35),
      관절 최고속도·10.8 rad/s 초과 스텝 비율, 최대 토크. --video 로 로봇 0번 녹화.
"""
import argparse
import sys
from dataclasses import asdict
from pathlib import Path

import torch
from tensordict import TensorDict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import unistar_rl  # noqa: E402,F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402
from unistar_rl.estimator import TARGET_GROUP, EstimatorMLPModel  # noqa: E402
from unistar_rl.mdp import posture as P  # noqa: E402
from unistar_rl.robot import XL330_MAX_SPEED  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--posture", required=True)
p.add_argument("--biped", required=True)
p.add_argument("--start", choices=("prone", "mid", "biped"), default="prone")
p.add_argument("--seconds", type=float, default=10.0)
p.add_argument("--num-envs", type=int, default=64)
p.add_argument("--video", default=None)
p.add_argument("--biped-only", action="store_true", help="처음부터 2족 정책만 (넘겨주기 없이 비교용)")
p.add_argument("--no-refill", action="store_true", help="넘겨줄 때 관측 이력을 현재 프레임으로 채우지 않음")
p.add_argument("--no-handoff", action="store_true", help="일어선 뒤에도 자세 정책 그대로 (비교용)")
p.add_argument("--handoff-delay", type=float, default=0.0, help="일어서기 성공 후 자세 정책으로 더 서 있다가 넘기는 시간 [s]")
args = p.parse_args()

TASK, dev, n = "Unistar-Posture-Flat", "cuda:0", args.num_envs
cfg = load_env_cfg(TASK, play=True)
cfg.scene.num_envs = n
cfg.curriculum = {}
su_params = dict(cfg.terminations["stood_up"].params)
cfg.terminations = {"time_out": cfg.terminations["time_out"]}
for k in ("fail_upside_down", "fail_overspeed", "stood_up_bonus"):
  cfg.rewards.pop(k, None)
rp = cfg.events["reset_posture"].params
rp.update({"prone": dict(biped_prob=0.0, mid_prob=0.0), "mid": dict(biped_prob=0.0, mid_prob=1.0, mid_range=(0.0, 1.0)),
           "biped": dict(biped_prob=1.0, mid_prob=0.0)}[args.start])
if args.video:
  cfg.viewer.width, cfg.viewer.height = 960, 544
env = ManagerBasedRlEnv(cfg, device=dev, render_mode="rgb_array" if args.video else None)
w = RslRlVecEnvWrapper(env)

agent = load_rl_cfg(TASK)
runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(w, asdict(agent), device=dev)
runner.load(args.posture, load_cfg={"actor": True}, strict=True, map_location=dev)
pol_p = runner.get_inference_policy(device=dev)

# 2족 정책: 추정기 출력 차원은 체크포인트에서 읽는다
ck = torch.load(args.biped, map_location=dev, weights_only=False)
est_dim = ck["actor_state_dict"][[k for k in ck["actor_state_dict"] if k.startswith("estimator.")][-1]].shape[0]
obs0 = w.get_observations()
fake = TensorDict({"actor": obs0["actor"], "critic": obs0["critic"],
                   TARGET_GROUP: torch.zeros(n, est_dim, device=dev)}, batch_size=[n])
acfg = asdict(load_rl_cfg("Unistar-Biped-Flat"))["actor"]
acfg.pop("class_name", None)
for k in [k for k in acfg if k not in ("hidden_dims", "activation", "obs_normalization", "distribution_cfg")]:
  acfg.pop(k)
biped_actor = EstimatorMLPModel(fake, {"actor": ["actor"], "critic": ["critic"]}, "actor", 15, **acfg).to(dev)
biped_actor.load_state_dict(ck["actor_state_dict"], strict=True)
biped_actor.eval()

robot = env.scene["robot"]
beh = env.command_manager.get_term("behavior")
obs, _ = w.reset()
env.__dict__["_stood_up"]["was_low"][:] = args.start != "biped"
T = int(args.seconds / env.step_dt)
switched = torch.full((n,), args.biped_only, dtype=torch.bool, device=dev)
t_up = torch.full((n,), float("nan"), device=dev)
over = torch.zeros(n, device=dev)
qd_max = torch.zeros(n, device=dev)
qd_after = torch.zeros(n, device=dev)
t_fall = torch.full((n,), float("nan"), device=dev)
free_dev = torch.full((n,), float("nan"), device=dev)
prev_b = torch.zeros(n, dtype=torch.bool, device=dev)
tq_max = torch.zeros(n, device=dev)
frames = []
for k in range(T):
  beh.mode[:] = P.BIPED
  beh.time_left[:] = 1e9
  # 조종기가 주는 2족 명령값 (리셋 때 5족 모드로 뽑히면 주파수·지지 비율이 5족 걷기 값으로 남는다)
  beh.frequency[:] = 2.0
  beh.duty[:] = 0.6
  beh.swing_height[:] = 0.025
  beh.body_height[:] = 0.0
  beh.pitch[:] = 0.0
  beh.roll[:] = 0.0
  beh.step_in_place[:] = False
  with torch.no_grad():
    use_b = switched & (not args.no_handoff) & (args.biped_only | ((k * env.step_dt - t_up) >= args.handoff_delay))
    newly_b = use_b & ~prev_b
    if newly_b.any() and not args.biped_only and not args.no_refill:
      # 넘겨주기 = 리셋 직후와 같은 상태로 (관절 목표 기준·직전 행동·관측 이력, P.handoff_reset)
      P.handoff_reset(env, newly_b.nonzero().flatten())
      obs = w.get_observations()
    prev_b = use_b
    a = torch.where(use_b.unsqueeze(-1), biped_actor(obs), pol_p(obs))
    obs, _, _, _ = w.step(a)
  done = P.stood_up(env, "behavior", **{k2: v for k2, v in su_params.items() if k2 != "command_name"})
  newly = done & ~switched
  if newly.any():
    kk = P._biped_target(robot.data.projected_gravity_b)[0]
    pose = torch.tensor(P.BIPED_POSES, device=dev)[kk]
    free = 1.0 - torch.tensor(P.PAIR_MASKS, device=dev)[kk].repeat_interleave(3, -1)
    dev_free = ((robot.data.joint_pos - pose).abs() * free).amax(-1)
    free_dev[newly] = dev_free[newly]
  t_up[newly] = k * env.step_dt
  switched |= done
  hh = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  gg = robot.data.projected_gravity_b
  st_now = (hh > 0.17) & (torch.norm(gg - P._biped_target(gg)[1], dim=-1) < 0.35)
  fell = switched & ~st_now & t_fall.isnan()
  t_fall[fell] = k * env.step_dt
  qd = robot.data.joint_vel.abs().amax(-1)
  qd_after = torch.where(switched, torch.maximum(qd_after, qd), qd_after)
  qd_max = torch.maximum(qd_max, qd)
  tq_max = torch.maximum(tq_max, robot.data.actuator_force.abs().amax(-1))
  over += (qd > XL330_MAX_SPEED).float()
  if args.video and k % 2 == 0:
    frames.append(env.render())
h = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
g = robot.data.projected_gravity_b
standing = (h > 0.17) & (torch.norm(g - P._biped_target(g)[1], dim=-1) < 0.35)
print(f"[시작 {args.start}, {args.seconds:.0f} s] 일어서기 성공 {switched.float().mean():.0%} "
      f"(걸린 시간 중앙 {t_up.nanmedian():.2f} s) | 끝에 서 있음 {standing.float().mean():.0%} "
      f"(넘겨준 것 중 {(standing & switched).float().sum() / switched.float().sum().clamp(min=1):.0%}) | "
      f"관절 최고 {qd_max.max():.1f} rad/s, 10.8 초과 스텝 {over.sum() / (n * T):.2%}, 토크 최고 {tq_max.max():.2f} N·m")
k_, tgt_ = P._biped_target(g)
legerr = P._support_leg_error(env, k_)
mask_ = torch.tensor(P.PAIR_MASKS, device=dev)[k_]
nsup = (mask_ * P._foot_contact(env, "feet_contact")).sum(-1)
dt_fall = t_fall - t_up
print(f"    넘겨줄 때 공중 다리 3개의 기본 자세 대비 관절 오차 최대: 중앙 {free_dev.nanmedian():.2f} rad, "
      f"90% {free_dev[~free_dev.isnan()].quantile(0.9) if (~free_dev.isnan()).any() else float('nan'):.2f} rad")
print(f"    넘겨준 뒤 넘어진 비율 {(~dt_fall.isnan() & switched).float().sum() / switched.float().sum().clamp(min=1):.0%}, "
      f"넘어지기까지 중앙 {dt_fall.nanmedian():.2f} s | 넘겨준 뒤 관절 최고속도 중앙 {qd_after[switched].median() if switched.any() else 0:.1f} rad/s")
sel = standing
if sel.any():
  q = lambda x: f"{x[sel].median():.2f}"  # noqa: E731
  print(f"    서 있는 로봇의 끝 상태 중앙값: 높이 {q(h)}, 방향오차 {q(torch.norm(g - tgt_, dim=-1))}, "
        f"지지다리 관절오차 최대 {q(legerr.amax(-1))} rad (yaw {q(legerr[:, [0, 3]].amax(-1))}, pitch {q(legerr[:, [1, 4]].amax(-1))}, "
        f"knee {q(legerr[:, [2, 5]].amax(-1))}), 지지발 접지 {q(nsup)}, 선속도 {q(torch.norm(robot.data.root_link_lin_vel_w, dim=-1))}, "
        f"각속도 {q(torch.norm(robot.data.root_link_ang_vel_w, dim=-1))}")
if args.video:
  import imageio
  imageio.mimsave(args.video, frames, fps=25)
  print("saved", args.video)
