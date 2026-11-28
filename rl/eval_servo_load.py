"""모드별 서보 부하(발열·버팀) 평가 (2026-11-28, 실기 준비).

    python rl/eval_servo_load.py --mode walk  --checkpoint <ckpt>
    python rl/eval_servo_load.py --mode roll  --checkpoint <ckpt>
    python rl/eval_servo_load.py --mode biped --checkpoint <ckpt>

배경: 걷기 정책이 정지 명령에서 yaw 4개를 관절 한계까지 돌린 채 정지 토크(0.52 N·m)로 계속 버텼다.
XL330은 지속 과부하면 보호 기능으로 토크가 꺼지거나 과열된다. 이동 명령만 재던 기존 평가로는 놓쳤다.

구간별(명령 고정, 노이즈·외란 없음, 2 s 정착 후 10 s 측정)로 출력:
  생존 비율, 가장 힘든 관절의 RMS 토크(중앙·90%), 그 관절의 구리 손실 I^2 R (I = tau / Kt),
  |tau| > 0.4 N·m 가 연속으로 이어진 최장 시간(중앙·90%), 관절 한계 근처(소프트 한계 밖) 비율,
  자르기 전 모터 토크(mdp.motor_em_torque, 실기에서 제동 때 나오는 값)가 0.52 N·m를 넘는 관절-스텝 비율과
  최대값(중앙/최대), 상위 관절.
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
from unistar_rl import mdp  # noqa: E402
from unistar_rl.mdp import posture as P  # noqa: E402
from unistar_rl.robot import XL330_KT, XL330_R, XL330_TORQUE_LIMIT  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=("walk", "roll", "biped"), required=True)
p.add_argument("--checkpoint", required=True)
p.add_argument("--task", default=None, help="기본: walk=Unistar-Walk-Flat, roll=Unistar-Roll-Flat, biped=Unistar-Biped-Flat")
p.add_argument("--num-envs", type=int, default=64)
p.add_argument("--seconds", type=float, default=10.0)
p.add_argument("--hold-threshold", type=float, default=0.4, help="버팀으로 셀 토크 [N·m]")
p.add_argument("--vel-delay", type=int, nargs=2, default=None, metavar=("MIN", "MAX"),
               help="관절 속도 관측 지연 [정책 스텝] 덮어쓰기 (예: 1 1 = 20 ms 고정, 학습 조건 비교용)")
args = p.parse_args()

TASK = args.task or {"walk": "Unistar-Walk-Flat", "roll": "Unistar-Roll-Flat", "biped": "Unistar-Biped-Flat"}[args.mode]
SCENARIOS = {  # (이름, vx, vy, wz, 제자리 걸음)
  "walk": [("정지", 0, 0, 0, False), ("앞 0.15 m/s", 0.15, 0, 0, False), ("옆 0.1 m/s", 0, 0.1, 0, False),
           ("회전 0.5 rad/s", 0, 0, 0.5, False)],
  "roll": [("대기(정지)", 0, 0, 0, False), ("앞 0.6 m/s", 0.6, 0, 0, False), ("앞 1.0 m/s", 1.0, 0, 0, False),
           ("0.6 + 좌회전 0.5", 0.6, 0, 0.5, False)],
  "biped": [("서기", 0, 0, 0, False), ("제자리 걸음", 0, 0, 0, True), ("앞 0.1 m/s", 0.1, 0, 0, False),
            ("옆 0.05 m/s", 0, 0.05, 0, False)],
}[args.mode]

dev, n = "cuda:0", args.num_envs
cfg = load_env_cfg(TASK, play=True)
cfg.scene.num_envs = n
cfg.episode_length_s = 1e6
cfg.curriculum = {}
cfg.observations["actor"].enable_corruption = False
cfg.terminations.pop("joint_overspeed", None)
if args.vel_delay is not None:
  jv = cfg.observations["actor"].terms["joint_vel"]
  jv.delay_min_lag, jv.delay_max_lag = args.vel_delay
  if args.vel_delay[0] == args.vel_delay[1]:
    jv.delay_update_period = 0
if "reset_posture" in cfg.events:
  cfg.events["reset_posture"].params.update(handoff_prob=0.0, free_leg_noise=0.0)
for k in ("push", "impulse"):
  cfg.events.pop(k, None)
env = ManagerBasedRlEnv(cfg, device=dev)
agent = load_rl_cfg(TASK)
w = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(w, asdict(agent), device=dev)
runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location=dev)
policy = runner.get_inference_policy(device=dev)
robot = env.scene["robot"]
twist = env.command_manager.get_term("twist")
if hasattr(twist, "rolling_start_prob"):
  twist.rolling_start_prob = 0.0
beh = env.command_manager.get_term("behavior")
names = robot.joint_names
soft = robot.data.soft_joint_pos_limits


def set_command(vx, vy, wz, sip):
  for term in (twist, beh):
    term.time_left[:] = 1e9
  twist.is_heading_env[:] = False
  twist.is_standing_env[:] = (vx == 0 and vy == 0 and wz == 0)
  twist.vel_command_b[:] = torch.tensor([vx, vy, wz], device=dev, dtype=torch.float)
  if args.mode == "biped":
    beh.mode[:] = P.BIPED
    beh.frequency[:] = 2.0
    beh.duty[:] = 0.6
    beh.swing_height[:] = 0.025
    beh.step_in_place[:] = sip
  elif args.mode == "roll":
    beh.mode[:] = P.ROLL
  beh.body_height[:] = 0.0
  beh.pitch[:] = 0.0
  beh.roll[:] = 0.0


print(f"[{TASK}] {args.checkpoint}")
for label, vx, vy, wz, sip in SCENARIOS:
  obs, _ = w.reset()
  for _ in range(int(2.0 / env.step_dt)):
    set_command(vx, vy, wz, sip)
    with torch.no_grad():
      obs, _, _, _ = w.step(policy(obs))
  T = int(args.seconds / env.step_dt)
  sq = torch.zeros(n, 15, device=dev)
  run = torch.zeros(n, 15, device=dev)
  longest = torch.zeros(n, device=dev)
  at_limit = torch.zeros(n, device=dev)
  fell = torch.zeros(n, dtype=torch.bool, device=dev)
  em_over = torch.zeros(n, device=dev)
  em_max = torch.zeros(n, device=dev)
  for _ in range(T):
    set_command(vx, vy, wz, sip)
    with torch.no_grad():
      obs, _, _, _ = w.step(policy(obs))
    fell |= env.termination_manager.terminated
    tau = robot.data.actuator_force
    sq += tau ** 2
    em = mdp.motor_em_torque(env).abs()   # 자르기 전 모터 토크 (실기에서 제동 때 실제로 나오는 값)
    em_over += (em > XL330_TORQUE_LIMIT + 1e-3).float().mean(-1)
    em_max = torch.maximum(em_max, em.amax(-1))
    run = torch.where(tau.abs() > args.hold_threshold, run + env.step_dt, torch.zeros_like(run))
    longest = torch.maximum(longest, run.amax(-1))
    q = robot.data.joint_pos
    at_limit += ((q < soft[..., 0]) | (q > soft[..., 1])).any(-1).float()
  ok = ~fell
  rms = (sq / T).sqrt()
  worst = rms.amax(-1)[ok]
  loss = (worst / XL330_KT) ** 2 * XL330_R
  if not ok.any():
    print(f"  {label:14s} 생존 0% (모두 넘어짐)", flush=True)
    continue
  jm = rms[ok].median(0).values
  top = jm.argsort(descending=True)[:3].tolist()
  qt = lambda x, a: x.quantile(a).item() if x.numel() else float("nan")  # noqa: E731
  print(f"  {label:14s} 생존 {ok.float().mean():4.0%} | 최대 관절 RMS 토크 중앙 {qt(worst, .5):.3f} / 90% {qt(worst, .9):.3f} N·m"
        f" | 구리손실 중앙 {qt(loss, .5):.2f} W | >{args.hold_threshold} N·m 연속 최장 중앙 {qt(longest[ok], .5):.1f} s"
        f" / 90% {qt(longest[ok], .9):.1f} s | 소프트 한계 밖 {(at_limit[ok] / T).mean() if ok.any() else 0:.0%}"
        f" | 모터토크(자르기 전)>0.52 {(em_over[ok] / T).mean() if ok.any() else 0:.2%} 최대 {qt(em_max[ok], .5):.2f}/{qt(em_max[ok], 1.0):.2f}"
        f" | 상위 " + ", ".join(f"{names[j]} {jm[j]:.2f}" for j in top), flush=True)
