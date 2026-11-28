"""롤링 출발·주행·정지 평가, 시작 상태별 (2026-11-28, 실기 진입 경로 확인).

    python rl/eval_roll_startstop.py --checkpoint <롤링 ckpt> [--start drop|ground|handoff] [--speed 0.6]

시작 상태:
  drop    : 학습 기본 (ROLL_POSE, 몸통 0.23 m에서 떨어뜨림)
  ground  : ROLL_POSE로 땅에 선 채 정지 (몸통 0.195 m + 2~6 mm, 속도 0) = 실기에서 사람이 세워 놓은 상태
  handoff : 자세 정책이 일어선 직후 상태 (unistar_rl/data/handoff_states.pt, 2족 자세) = 일어서기 -> 롤링 진입
명령 순서 (노이즈·외란 없음): 대기 1 s (속도 0) -> 앞(또는 뒤) --speed m/s 6 s -> 정지 3 s.
출력: 생존, 주행 구간 평균 진행 속도(뒤 4 s), 정지 끝 몸통 속도, 관절 최고속도·10.8 rad/s 초과 비율, 자르기 전 모터 토크 최대.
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
from unistar_rl.mode_env_cfgs import ROLL_GROUND_HEIGHT  # noqa: E402
from unistar_rl.robot import XL330_MAX_SPEED  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", required=True)
p.add_argument("--start", choices=("drop", "ground", "handoff"), default="ground")
p.add_argument("--speed", type=float, default=0.6, help="진행 속도 명령 [m/s], 음수 = 뒤로")
p.add_argument("--num-envs", type=int, default=64)
args = p.parse_args()

TASK, dev, n = "Unistar-Roll-Flat", "cuda:0", args.num_envs
cfg = load_env_cfg(TASK, play=True)
cfg.scene.num_envs = n
cfg.episode_length_s = 1e6
cfg.curriculum = {}
cfg.observations["actor"].enable_corruption = False
cfg.terminations.pop("joint_overspeed", None)      # 과속은 끝내지 않고 센다
for k in ("push", "impulse"):
  cfg.events.pop(k, None)
rp = cfg.events["reset_posture"].params
rp.update(ground_prob=0.0, handoff_prob=0.0)
if args.start == "ground":
  rp.update(ground_prob=1.0, ground_height=ROLL_GROUND_HEIGHT)
elif args.start == "handoff":
  ho = ROOT / "unistar_rl" / "data" / "handoff_states.pt"
  rp.update(handoff_prob=1.0, handoff_file=str(ho))
env = ManagerBasedRlEnv(cfg, device=dev)
agent = load_rl_cfg(TASK)
w = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(w, asdict(agent), device=dev)
runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location=dev)
policy = runner.get_inference_policy(device=dev)
robot = env.scene["robot"]
twist = env.command_manager.get_term("twist")
twist.rolling_start_prob = 0.0
beh = env.command_manager.get_term("behavior")


def set_command(vx):
  for term in (twist, beh):
    term.time_left[:] = 1e9
  twist.is_heading_env[:] = False
  twist.is_standing_env[:] = vx == 0
  twist.vel_command_b[:] = torch.tensor([vx, 0.0, 0.0], device=dev)
  beh.mode[:] = P.ROLL
  beh.body_height[:] = 0.0
  beh.pitch[:] = 0.0
  beh.roll[:] = 0.0


def heading_speed():
  """구르는 진행 속도: 몸통 z축(원판 축) x 월드 z의 방향 성분 (P.track_lin_vel_roll과 같은 정의를 근사)."""
  up_b = robot.data.projected_gravity_b * -1.0
  f_b = torch.nn.functional.normalize(torch.stack([-up_b[:, 1], up_b[:, 0], torch.zeros_like(up_b[:, 0])], -1), dim=-1)
  return (robot.data.root_link_lin_vel_b * f_b).sum(-1)


obs, _ = w.reset()
dt = env.step_dt
plan = [(0.0, 1.0), (args.speed, 6.0), (0.0, 3.0)]
fell = torch.zeros(n, dtype=torch.bool, device=dev)
t_fall = torch.full((n,), float("nan"), device=dev)
qd_max = torch.zeros(n, device=dev)
over = torch.zeros(n, device=dev)
em_max = torch.zeros(n, device=dev)
v_roll = []
t = 0.0
total = 0
for vx, secs in plan:
  for k in range(int(secs / dt)):
    set_command(vx)
    with torch.no_grad():
      obs, _, _, _ = w.step(policy(obs))
    term = env.termination_manager.terminated & ~fell
    t_fall[term] = t
    fell |= env.termination_manager.terminated
    qd = robot.data.joint_vel.abs().amax(-1)
    qd_max = torch.where(fell, qd_max, torch.maximum(qd_max, qd))
    over += ((qd > XL330_MAX_SPEED) & ~fell).float()
    em_max = torch.where(fell, em_max, torch.maximum(em_max, mdp.motor_em_torque(env).abs().amax(-1)))
    if vx != 0 and k * dt >= 2.0:
      v_roll.append(heading_speed())
    t += dt
    total += 1
ok = ~fell
v = torch.stack(v_roll, 0).mean(0) if v_roll else torch.zeros(n, device=dev)
v_end = torch.norm(robot.data.root_link_lin_vel_w[:, :2], dim=-1)
med = lambda x: x[ok].median().item() if ok.any() else float("nan")  # noqa: E731
print(f"[{args.start}, 명령 {args.speed:+.2f} m/s] {args.checkpoint}")
print(f"  생존 {ok.float().mean():.0%} (넘어진 시각 중앙 {t_fall.nanmedian():.2f} s) | 주행 속도 중앙 {med(v.abs() * (v.sign() == (1 if args.speed > 0 else -1))):.3f} m/s "
      f"(명령 방향 비율 {((v * args.speed) > 0)[ok].float().mean() if ok.any() else 0:.0%}) | 정지 끝 수평 속도 중앙 {med(v_end):.3f} m/s "
      f"| 관절 최고 중앙 {med(qd_max):.1f} / 최대 {qd_max[ok].max() if ok.any() else 0:.1f} rad/s, 10.8 초과 {(over[ok].sum() / (ok.sum() * total)) if ok.any() else 0:.2%} "
      f"| 자르기 전 토크 최대 중앙 {med(em_max):.2f} N·m", flush=True)
