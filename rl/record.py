"""학습된 정책을 정해진 명령 시나리오로 걷게 하며 녹화 (헤드리스).

    python rl/record.py --checkpoint logs/rsl_rl/unistar_walk_rough/<run>/model_2999.pt \
        --terrain stairs_up --level 4 --gait ripple

시나리오: 전진 -> 옆걸음 -> 제자리 회전 -> 대각선 -> 정지. 학습 노이즈·외란은 끈다.
"""
import argparse
import sys
from dataclasses import asdict
from pathlib import Path

import imageio
import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import unistar_rl  # noqa: E402,F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--task", default="Unistar-Walk-Rough")
p.add_argument("--checkpoint", required=True)
p.add_argument("--terrain", default="stairs_up", help="flat, stairs_up, stairs_down, slope_up, ...")
p.add_argument("--level", type=int, default=4, help="난이도 행 0~9")
p.add_argument("--gait", default="ripple")
p.add_argument("--speed", type=float, default=0.15, help="[m/s]")
p.add_argument("--yaw-rate", type=float, default=0.6, help="[rad/s]")
p.add_argument("--frequency", type=float, default=2.0, help="보행 주파수 [Hz]")
p.add_argument("--swing-height", type=float, default=0.025, help="발 들기 높이 명령 [m]")
p.add_argument("--offset", type=float, nargs=2, default=(0.0, 0.0),
               help="타일 중심 대비 출발 위치 x y [m] (계단을 건너게 할 때)")
p.add_argument("--out", default=None)
args = p.parse_args()

cfg = load_env_cfg(args.task)  # 커리큘럼 지형 배치(열=지형 종류, 행=난이도)를 그대로 쓴다
cfg.scene.num_envs = 1
cfg.episode_length_s = 1e6
cfg.observations["actor"].enable_corruption = False
cfg.events.pop("push", None)
cfg.curriculum = {}
cfg.terminations.pop("out_of_bounds", None)
cfg.viewer.width, cfg.viewer.height = 960, 540
cfg.viewer.distance = 0.8
# 출발 위치·방향을 고정 (무작위 초기화를 끄는 설정은 환경 생성 전에 적용해야 한다)
cfg.events["reset_base"].params["pose_range"].update(x=(0.0, 0.0), y=(0.0, 0.0), yaw=(0.0, 0.0))
device = "cuda:0"

env = ManagerBasedRlEnv(cfg, device=device, render_mode="rgb_array")
agent_cfg = load_rl_cfg(args.task)
wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = (load_runner_cls(args.task) or MjlabOnPolicyRunner)(wrapped, asdict(agent_cfg), device=device)
runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location=device)
policy = runner.get_inference_policy(device=device)

# 원하는 지형 타일로 이동
terrain = env.scene.terrain
names = list(cfg.scene.terrain.terrain_generator.sub_terrains) if terrain.terrain_origins is not None else []
if names:
  col = names.index(args.terrain)
  terrain.terrain_levels[0] = args.level
  terrain.terrain_types[0] = col
  env.scene.env_origins[0] = terrain.terrain_origins[args.level, col]
env.scene.env_origins[0, :2] += torch.tensor(args.offset, device=device)
# 출발 지점 지면 높이에 맞춰 놓는다 (계단 위로 옮겼을 때 묻히거나 떠 있지 않게)
_m = env.sim._mj_model
_d = mujoco.MjData(_m)
mujoco.mj_forward(_m, _d)
_x, _y = env.scene.env_origins[0, :2].tolist()
_dist = mujoco.mj_ray(_m, _d, np.array([_x, _y, 2.0]), np.array([0.0, 0.0, -1.0]),
                      np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8), 1, -1, np.zeros(1, np.int32))
if _dist >= 0:
  env.scene.env_origins[0, 2] = 2.0 - _dist
obs, _ = wrapped.reset()

twist = env.command_manager.get_term("twist")
beh = env.command_manager.get_term("behavior")
gait_idx = beh.gait_names.index(args.gait)
lo, hi = cfg.commands["behavior"].gaits[args.gait].duty_range


def set_command(vx, vy, wz):
  for term in (twist, beh):
    term.time_left[:] = 1e9  # 자동 재샘플링 막기
  twist.is_heading_env[:] = False
  twist.is_standing_env[:] = False
  twist.is_world_env[:] = False
  twist.vel_command_b[:] = torch.tensor([vx, vy, wz], device=device)
  beh.gait[:] = gait_idx
  beh.duty[:] = (lo + hi) / 2
  beh.frequency[:] = args.frequency
  beh.swing_height[:] = args.swing_height
  beh.body_height[:] = 0.0
  beh.pitch[:] = 0.0
  beh.roll[:] = 0.0


v, w = args.speed, args.yaw_rate
script = [  # (초, vx, vy, wz, 자막)
  (4.0, v, 0.0, 0.0, "forward"),
  (4.0, 0.0, v, 0.0, "sideways"),
  (4.0, 0.0, 0.0, w, "turn in place"),
  (4.0, -0.7 * v, -0.7 * v, 0.0, "diagonal back"),
  (2.0, 0.0, 0.0, 0.0, "stand"),
]
frames, dt = [], env.step_dt
robot = env.scene["robot"]
for dur, vx, vy, wz, label in script:
  set_command(vx, vy, wz)
  start = robot.data.root_link_pos_w[0, :2].clone()
  err, wz_meas, v_meas = [], [], []
  for _ in range(int(dur / dt)):
    with torch.no_grad():
      obs, _, dones, _ = wrapped.step(policy(obs))
    vel = robot.data.root_link_lin_vel_b[0, :2]
    err.append(torch.norm(vel - twist.vel_command_b[0, :2]).item())
    wz_meas.append(robot.data.root_link_ang_vel_b[0, 2].item())
    v_meas.append(vel.tolist())
    frames.append(env.render())
  moved = torch.norm(robot.data.root_link_pos_w[0, :2] - start).item()
  h = len(v_meas) // 2  # 뒤쪽 절반(정상 상태)만 평균
  mvx = sum(a for a, _ in v_meas[h:]) / (len(v_meas) - h)
  mvy = sum(b for _, b in v_meas[h:]) / (len(v_meas) - h)
  mwz = sum(wz_meas[h:]) / (len(wz_meas) - h)
  c = twist.vel_command_b[0].tolist()
  print(f"{label:14s} cmd=({c[0]:+.2f},{c[1]:+.2f},{c[2]:+.2f})  actual=({mvx:+.3f},{mvy:+.3f},{mwz:+.2f})  "
        f"moved {moved:.2f} m")

out = Path(args.out) if args.out else (Path(args.checkpoint).parent / "videos" /
      f"record_{Path(args.checkpoint).stem}_{args.terrain}_L{args.level}_{args.gait}"
      f"_sw{args.swing_height * 100:.0f}cm.mp4")
out.parent.mkdir(parents=True, exist_ok=True)
imageio.mimsave(out, frames, fps=int(round(1 / dt)))
print(f"saved {out}")
