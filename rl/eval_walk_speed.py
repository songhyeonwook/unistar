"""5족 걷기: 보행 패턴별 속도 측정 (평지). 속도 커리큘럼 상한이 왜 안 오르는지 진단.

    python rl/eval_walk_speed.py --checkpoint logs/rsl_rl/unistar_walk_rough/<run>/model_XXXX.pt

패턴마다 전진 속도 여러 단계 + 제자리 회전 2단계를 로봇 n대씩 동시에 시험한다.
평가 중에는 상한(cap)을 최대치(speed_curriculum_bounds)로 열어 명령이 잘리지 않게 한다.
출력: 실제 속도(뒤쪽 절반 평균), 커리큘럼 점수(선속도 exp(-err^2/0.1^2), 접촉 스케줄 준수),
      넘어짐, 관절 최고속도, 10.8 rad/s 초과 비율.
커리큘럼 상한 올림 조건: 상한의 70% 이상 명령에서 추종 점수 > 0.6 그리고 접촉 준수 > 0.7.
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
from unistar_rl.mdp.gait import MODE_WALK  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", required=True)
p.add_argument("--task", default="Unistar-Walk-Flat")
p.add_argument("--reps", type=int, default=8, help="조건당 로봇 수")
p.add_argument("--seconds", type=float, default=6.0)
p.add_argument("--swing-height", type=float, default=0.025)
args = p.parse_args()

SPEEDS = {"wave": (0.06, 0.12, 0.16, 0.20), "crawl": (0.04, 0.08, 0.10, 0.12),
          "ripple": (0.10, 0.20, 0.30, 0.40)}
TURNS = {"wave": (0.4, 0.8), "crawl": (0.25, 0.5), "ripple": (0.75, 1.5)}

conds = []   # (gait, vx, wz)
for g in SPEEDS:
  conds += [(g, v, 0.0) for v in SPEEDS[g]] + [(g, 0.0, w) for w in TURNS[g]]
n, dev = len(conds) * args.reps, "cuda:0"

cfg = load_env_cfg(args.task, play=True)
cfg.scene.num_envs = n
cfg.terminations.pop("joint_overspeed", None)     # 과속은 끊지 않고 센다
env = ManagerBasedRlEnv(cfg, device=dev)
agent = load_rl_cfg(args.task)
w = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
runner = (load_runner_cls(args.task) or MjlabOnPolicyRunner)(w, asdict(agent), device=dev)
runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location=dev)
policy = runner.get_inference_policy(device=dev)

robot = env.scene["robot"]
twist = env.command_manager.get_term("twist")
beh = env.command_manager.get_term("behavior")
bcfg = cfg.commands["behavior"]
print("학습 체크포인트의 상한은 저장되지 않으므로, 평가에서는 최대치로 연다:",
      {g: bcfg.speed_curriculum_bounds[g] for g in beh.gait_names})
for i, g in enumerate(beh.gait_names):
  beh.cap_lin[i], beh.cap_ang[i] = bcfg.speed_curriculum_bounds[g]

gi = torch.tensor([beh.gait_names.index(c[0]) for c in conds for _ in range(args.reps)], device=dev)
vx = torch.tensor([c[1] for c in conds for _ in range(args.reps)], device=dev)
wz = torch.tensor([c[2] for c in conds for _ in range(args.reps)], device=dev)
duty = torch.tensor([sum(bcfg.gaits[beh.gait_names[i]].duty_range) / 2 for i in gi.tolist()], device=dev)
freq = torch.tensor([sum(bcfg.gaits[beh.gait_names[i]].frequency_range) / 2 for i in gi.tolist()], device=dev)


def set_cmd():
  for t in (twist, beh):
    t.time_left[:] = 1e9
  twist.is_heading_env[:] = False
  twist.is_standing_env[:] = False
  if hasattr(twist, "is_world_env"):
    twist.is_world_env[:] = False
  twist.vel_command_b[:, 0], twist.vel_command_b[:, 1], twist.vel_command_b[:, 2] = vx, 0.0, wz
  beh.mode[:] = MODE_WALK
  beh.gait[:] = gi
  beh.duty[:] = duty
  beh.frequency[:] = freq
  beh.swing_height[:] = args.swing_height
  beh.body_height[:] = 0.0
  beh.pitch[:] = 0.0
  beh.roll[:] = 0.0


obs, _ = w.reset()
set_cmd()
steps = int(args.seconds / env.step_dt)
half = steps // 2
v_sum = torch.zeros(n, 3, device=dev)
qd_max = torch.zeros(n, device=dev)
over = torch.zeros(n, device=dev)
fell = torch.zeros(n, device=dev)
for k in range(steps):
  set_cmd()
  if k == half:
    for buf in (beh._seg_steps, beh._seg_lin, beh._seg_ang, beh._seg_cmd_lin, beh._seg_cmd_ang, beh._seg_gait):
      buf.zero_()
  with torch.no_grad():
    obs, _, dones, _ = w.step(policy(obs))
  term = env.termination_manager.terminated
  fell += term.float()
  qd = robot.data.joint_vel.abs().amax(-1)
  qd_max = torch.maximum(qd_max, qd)
  over += (qd > 10.8).float()
  if k >= half:
    v_sum[:, :2] += robot.data.root_link_lin_vel_b[:, :2]
    v_sum[:, 2] += robot.data.root_link_ang_vel_b[:, 2]

v = v_sum / (steps - half)
st = beh._seg_steps.clamp(min=1)
lin_score, ang_score, gait_score = beh._seg_lin / st, beh._seg_ang / st, beh._seg_gait / st
print(f"{'패턴':7s} {'명령':>16s} | {'실제 vx':>8s} {'실제 wz':>8s} | {'추종(선)':>8s} {'추종(회전)':>9s} "
      f"{'접촉준수':>8s} | {'넘어짐':>6s} {'관절최고':>8s} {'>10.8':>6s}")
for c_i, (g, cx, cw) in enumerate(conds):
  s = slice(c_i * args.reps, (c_i + 1) * args.reps)
  cmd = f"vx {cx:.2f}" if cw == 0 else f"wz {cw:.2f}"
  print(f"{g:7s} {cmd:>16s} | {v[s, 0].mean():+8.3f} {v[s, 2].mean():+8.2f} | {lin_score[s].mean():8.2f} "
        f"{ang_score[s].mean():9.2f} {gait_score[s].mean():8.2f} | {(fell[s] > 0).float().mean():6.0%} "
        f"{qd_max[s].mean():8.1f} {over[s].sum() / (args.reps * steps):6.1%}")
