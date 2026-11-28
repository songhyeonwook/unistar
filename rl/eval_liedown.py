"""자세 정책: 2족·롤링 자세에서 눕기(5족) 또는 2족 서기 평가 (2026-11-28, scratchpad liedown_check.py 확장).

    python rl/eval_liedown.py --checkpoint <자세 ckpt> [--start biped|roll] [--cmd walk|biped] [--seconds 5]

시작: biped = 2족 기본 자세 (0.23 m에서 떨어뜨림), roll = ROLL_POSE로 땅에 선 채 정지 (롤링을 멈춘 상태)
명령: walk = 눕기 (배가 아래 g_z < -0.9, 발 4개 이상 접지, 높이 < 0.1 m), biped = 2족으로 서기 (높이 > 0.17, 2족 방향 오차 < 0.35)
출력: 목표 자세 도달 비율·시간, 끝에 목표 자세 비율, 뒤집힘(g_z > 0.7) 비율, 관절 최고속도.
"""
import argparse
import sys
from dataclasses import asdict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import unistar_rl  # noqa: E402,F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402
from unistar_rl.mdp import posture as P  # noqa: E402
from unistar_rl.robot import XL330_MAX_SPEED  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", required=True)
p.add_argument("--start", choices=("biped", "roll"), default="roll")
p.add_argument("--cmd", choices=("walk", "biped"), default="walk")
p.add_argument("--seconds", type=float, default=5.0)
p.add_argument("--num-envs", type=int, default=128)
p.add_argument("--video", default=None, help="로봇 0번 녹화 mp4 경로")
args = p.parse_args()

TASK, dev, n = "Unistar-Posture-Flat", "cuda:0", args.num_envs
cfg = load_env_cfg(TASK, play=True)
cfg.scene.num_envs = n
cfg.curriculum = {}
cfg.terminations = {"time_out": cfg.terminations["time_out"]}
for k in ("fail_upside_down", "fail_overspeed", "stood_up_bonus"):
  cfg.rewards.pop(k, None)
cfg.events["reset_posture"].params.update(biped_prob=1.0, mid_prob=0.0, free_leg_noise=0.0,
                                          roll_pose_prob=1.0 if args.start == "roll" else 0.0)
if args.video:
  cfg.viewer.width, cfg.viewer.height = 960, 544
env = ManagerBasedRlEnv(cfg, device=dev, render_mode="rgb_array" if args.video else None)
w = RslRlVecEnvWrapper(env)
agent = load_rl_cfg(TASK)
r = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(w, asdict(agent), device=dev)
r.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location=dev)
pol = r.get_inference_policy(device=dev)
robot = env.scene["robot"]
beh = env.command_manager.get_term("behavior")
mode = P.WALK if args.cmd == "walk" else P.BIPED
obs, _ = w.reset()
t_ok = torch.full((n,), float("nan"), device=dev)
flip = torch.zeros(n, dtype=torch.bool, device=dev)
qd = torch.zeros(n, device=dev)
frames = []
for k in range(int(args.seconds / env.step_dt)):
  beh.mode[:] = mode
  beh.time_left[:] = 1e9
  beh.body_height[:] = 0.0
  beh.pitch[:] = 0.0
  beh.roll[:] = 0.0
  if args.cmd == "biped":
    beh.frequency[:] = 2.0
    beh.duty[:] = 0.6
    beh.swing_height[:] = 0.025
    beh.step_in_place[:] = False
  with torch.no_grad():
    obs, *_ = w.step(pol(obs))
  g = robot.data.projected_gravity_b
  h = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  if args.cmd == "walk":
    ok = (g[:, 2] < -0.9) & (P._foot_contact(env, "feet_contact").sum(-1) >= 4) & (h < 0.1)
  else:
    ok = (h > 0.17) & (torch.norm(g - P._biped_target(g)[1], dim=-1) < 0.35)
  t_ok = torch.where(ok & t_ok.isnan(), torch.full_like(t_ok, k * env.step_dt), t_ok)
  flip |= g[:, 2] > 0.7
  qd = torch.maximum(qd, robot.data.joint_vel.abs().amax(-1))
  if args.video and k % 2 == 0:
    frames.append(env.render())
goal = "5족 눕기" if args.cmd == "walk" else "2족 서기"
print(f"[{args.start} 자세 -> {goal}, {args.seconds:.0f} s] {args.checkpoint}")
print(f"  도달 {(~t_ok.isnan()).float().mean():.0%} (시간 중앙 {t_ok.nanmedian():.2f} s) | 끝에 목표 자세 {ok.float().mean():.0%} "
      f"| 뒤집힘 {flip.float().mean():.0%} | 관절 최고 {qd.max():.1f} rad/s (10.8 초과 로봇 {(qd > XL330_MAX_SPEED).float().mean():.0%})",
      flush=True)
if args.video:
  import imageio
  imageio.mimsave(args.video, frames, fps=25)
  print("saved", args.video)
