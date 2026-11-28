"""자세 정책이 일어서기에 성공한 순간(stood_up)의 상태를 모은다 -> 2족 학습의 리셋 상태로 쓴다 (2026-11-28).

    python rl/collect_handoff_states.py --posture <자세 ckpt> --out unistar_rl/data/handoff_states.pt [--rounds 4]

2족 정책은 정해진 2족 자세에서만 시작하도록 학습되어, 자세 정책이 일어선 직후 상태를 넘겨받으면 약 절반이
0.3 s 만에 넘어졌다. 넘겨받는 상태 분포에서 직접 시작하도록 학습시키기 위한 데이터 (skill chaining).
저장: root (env 원점 기준 위치 3, 쿼터니언 4, 선속도 3, 각속도 3, 월드), joint_pos 15, joint_vel 15.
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

p = argparse.ArgumentParser()
p.add_argument("--posture", required=True)
p.add_argument("--out", default=str(ROOT / "unistar_rl" / "data" / "handoff_states.pt"))
p.add_argument("--num-envs", type=int, default=512)
p.add_argument("--rounds", type=int, default=4)
p.add_argument("--seconds", type=float, default=4.0)
args = p.parse_args()

TASK, dev, n = "Unistar-Posture-Flat", "cuda:0", args.num_envs
cfg = load_env_cfg(TASK, play=True)
cfg.scene.num_envs = n
cfg.curriculum = {}
su_params = {k: v for k, v in cfg.terminations["stood_up"].params.items() if k != "command_name"}
cfg.terminations = {"time_out": cfg.terminations["time_out"]}
for k in ("fail_upside_down", "fail_overspeed", "stood_up_bonus"):
  cfg.rewards.pop(k, None)
# 엎드림 절반 + 중간 자세 절반 (실기에서는 대부분 엎드림에서 일어난다)
cfg.events["reset_posture"].params.update(biped_prob=0.0, mid_prob=0.5, mid_range=(0.0, 1.0))
env = ManagerBasedRlEnv(cfg, device=dev)
w = RslRlVecEnvWrapper(env)
agent = load_rl_cfg(TASK)
runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(w, asdict(agent), device=dev)
runner.load(args.posture, load_cfg={"actor": True}, strict=True, map_location=dev)
pol = runner.get_inference_policy(device=dev)
robot = env.scene["robot"]
beh = env.command_manager.get_term("behavior")

states = []
for rd in range(args.rounds):
  obs, _ = w.reset()
  got = torch.zeros(n, dtype=torch.bool, device=dev)
  for k in range(int(args.seconds / env.step_dt)):
    beh.mode[:] = P.BIPED
    beh.time_left[:] = 1e9
    beh.frequency[:] = 2.0
    beh.duty[:] = 0.6
    with torch.no_grad():
      obs, _, _, _ = w.step(pol(obs))
    done = P.stood_up(env, "behavior", **su_params) & ~got
    if done.any():
      ids = done.nonzero().flatten()
      pos = robot.data.root_link_pos_w[ids] - env.scene.env_origins[ids]
      states.append(torch.cat([pos, robot.data.root_link_quat_w[ids], robot.data.root_link_lin_vel_w[ids],
                               robot.data.root_link_ang_vel_w[ids], robot.data.joint_pos[ids],
                               robot.data.joint_vel[ids]], -1).cpu())
      got |= done
  print(f"round {rd}: 일어서기 성공 {got.float().mean():.0%}")
S = torch.cat(states, 0)
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
torch.save({"states": S, "layout": "pos3 quat4 linvel3 angvel3 qpos15 qvel15 (world, env-origin relative)",
            "posture_ckpt": args.posture, "stood_up_params": su_params}, args.out)
print(f"저장 {args.out}: {S.shape[0]}개 | 높이 {S[:, 2].mean():.3f}±{S[:, 2].std():.3f}, 선속도 {S[:, 7:10].norm(dim=-1).mean():.3f}, "
      f"각속도 {S[:, 10:13].norm(dim=-1).mean():.3f}")
