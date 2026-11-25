"""지형별 보행 성능 진단: 많은 로봇을 한 지형 타일에 무작위 위치·방향으로 놓고 같은 속도로 걷게 한다.

    python rl/eval_terrain.py --checkpoint <model.pt> --terrain stairs_down --levels 0 3 6 9

출력 (난이도별):
  ratio  : 명령 방향으로 실제 이동한 거리 / 명령 거리
  stuck  : ratio < 0.3 인 로봇 비율,  fell: 넘어진 비율
  방향별 : 타일 중심에서 바깥쪽(radial) 대비 이동 방향 -> 계단 오르기/내리기/계단과 나란히
  접촉   : 정강이·허벅지·힙이 지형에 닿은 스텝 비율 (발 이외 부위 걸림)
  swing  : 스윙 중 발이 지형에서 떨어진 최대 높이(다리별 평균) [cm]
"""
import argparse
import math
import sys
from dataclasses import asdict
from pathlib import Path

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
p.add_argument("--terrain", nargs="+", default=["stairs_down"])
p.add_argument("--levels", type=int, nargs="+", default=[0, 3, 6, 9])
p.add_argument("--gait", default="ripple")
p.add_argument("--speed", type=float, default=0.12)
p.add_argument("--swing-height", type=float, default=0.025)
p.add_argument("--body-height", type=float, default=0.0, help="기본 높이 대비 몸통 높이 명령 [m]")
p.add_argument("--frequency", type=float, default=2.0)
p.add_argument("--seconds", type=float, default=6.0)
p.add_argument("--num-envs", type=int, default=512)
p.add_argument("--max-radius", type=float, default=0.9, help="타일 중심에서 출발 위치 최대 반경 [m]")
p.add_argument("--step-width", type=float, default=None, help="계단 디딤판 폭 [m] (기본: 학습 설정 0.15)")
args = p.parse_args()

dev = "cuda:0"
cfg = load_env_cfg(args.task)
cfg.scene.num_envs = args.num_envs
cfg.episode_length_s = 1e6
cfg.observations["actor"].enable_corruption = False
cfg.events.pop("push", None)
cfg.curriculum = {}
cfg.terminations.pop("out_of_bounds", None)
cfg.events["reset_base"].params["pose_range"].update(x=(0.0, 0.0), y=(0.0, 0.0))
if args.step_width is not None:   # 평가용: 계단 디딤판 폭만 바꾼다
  for _name in ("stairs_up", "stairs_down"):
    cfg.scene.terrain.terrain_generator.sub_terrains[_name].step_width = args.step_width
env = ManagerBasedRlEnv(cfg, device=dev)
agent_cfg = load_rl_cfg(args.task)
wrapped = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
runner = (load_runner_cls(args.task) or MjlabOnPolicyRunner)(wrapped, asdict(agent_cfg), device=dev)
runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location=dev)
policy = runner.get_inference_policy(device=dev)

terrain = env.scene.terrain
names = list(cfg.scene.terrain.terrain_generator.sub_terrains)
robot = env.scene["robot"]
twist = env.command_manager.get_term("twist")
beh = env.command_manager.get_term("behavior")
gi = beh.gait_names.index(args.gait)
lo, hi = cfg.commands["behavior"].gaits[args.gait].duty_range
leg_sensor = env.scene["leg_ground"]
leg_names = leg_sensor.primary_names  # hip_i, thigh_i, shin_i 순서
foot_h = env.scene["foot_height"]
from unistar_rl.robot import FOOT_GEOMS, FOOT_PADS  # noqa: E402
_site_ids = robot.find_sites(tuple(f"foot_{k}" for k in range(1, 6)))[0]
_pad_ids = robot.find_geoms(FOOT_GEOMS, preserve_order=True)[0]
_pad_r = torch.tensor([pp[3] for pp in FOOT_PADS] * 5, device=dev)


def lowest_point_clearance() -> torch.Tensor:
  """발의 최저점(패드 5개 중) 지상고 [B, 5]. 발바닥 중심 지상고 - (중심 - 최저점)."""
  site_z = robot.data.site_pos_w[:, _site_ids, 2]
  low_z = (robot.data.geom_pos_w[:, _pad_ids, 2] - _pad_r).view(n, 5, -1).min(-1).values
  return foot_h.data.heights - (site_z - low_z)
n = args.num_envs
mjm = env.sim._mj_model
mjd = mujoco.MjData(mjm)
mujoco.mj_forward(mjm, mjd)
geomgroup = np.array([1, 0, 0, 0, 0, 0], dtype=np.uint8)  # 지형(group 0)만
gid = np.zeros(1, dtype=np.int32)


def ground_z(x: float, y: float) -> float:
  """출발 지점의 지면 높이 (위에서 아래로 레이캐스트)."""
  d = mujoco.mj_ray(mjm, mjd, np.array([x, y, 2.0]), np.array([0.0, 0.0, -1.0]),
                    geomgroup, 1, -1, gid)
  return 2.0 - d if d >= 0 else 0.0


print(f"terrain={args.terrain} gait={args.gait} f={args.frequency}Hz v={args.speed} "
      f"swing_cmd={args.swing_height*100:.1f}cm body={args.body_height*100:+.1f}cm")
print("level | ratio  stuck  fell | ratio: up/climb  down  along | leg-contact: hip thigh shin | swing apex cm: 중심 / 최저점")

for terrain_name in args.terrain:
  col = names.index(terrain_name)
  print(f"-- {terrain_name}")
  for level in args.levels:
    g = torch.Generator(device=dev).manual_seed(level)
    r = args.max_radius * torch.sqrt(torch.rand(n, device=dev, generator=g))
    th = 2 * math.pi * torch.rand(n, device=dev, generator=g)
    terrain.terrain_levels[:] = level
    terrain.terrain_types[:] = col
    center = terrain.terrain_origins[level, col]
    env.scene.env_origins[:] = center
    env.scene.env_origins[:, 0] += r * torch.cos(th)
    env.scene.env_origins[:, 1] += r * torch.sin(th)
    xy = env.scene.env_origins[:, :2].cpu().numpy()
    env.scene.env_origins[:, 2] = torch.tensor([ground_z(float(a), float(b)) for a, b in xy],
                                               device=dev)
    obs, _ = wrapped.reset()
    start = robot.data.root_link_pos_w[:, :2].clone()
    # 몸통 기준 무작위 방향으로 일정 속도 명령
    phi = 2 * math.pi * torch.rand(n, device=dev, generator=g)
    cmd_b = torch.stack([args.speed * torch.cos(phi), args.speed * torch.sin(phi),
                         torch.zeros(n, device=dev)], -1)
    heading0 = robot.data.heading_w.clone()
    dir_w = torch.stack([torch.cos(heading0 + phi), torch.sin(heading0 + phi)], -1)
    fell = torch.zeros(n, dtype=torch.bool, device=dev)
    contact_steps = torch.zeros(n, len(leg_names), device=dev)
    apex = torch.zeros(n, 5, device=dev)
    apex_low = torch.zeros(n, 5, device=dev)
    apex_low_sum = torch.zeros(n, 5, device=dev)
    apex_sum = torch.zeros(n, 5, device=dev)
    apex_cnt = torch.zeros(n, 5, device=dev)
    prev_swing = torch.zeros(n, 5, dtype=torch.bool, device=dev)
    steps = int(args.seconds / env.step_dt)
    for _ in range(steps):
      for term in (twist, beh):
        term.time_left[:] = 1e9
      twist.is_heading_env[:] = False
      twist.is_standing_env[:] = False
      twist.is_world_env[:] = False
      twist.vel_command_b[:] = cmd_b
      beh.gait[:] = gi
      beh.duty[:] = (lo + hi) / 2
      beh.frequency[:] = args.frequency
      beh.swing_height[:] = args.swing_height
      beh.body_height[:] = args.body_height
      beh.pitch[:] = 0.0
      beh.roll[:] = 0.0
      with torch.no_grad():
        obs, _, dones, _ = wrapped.step(policy(obs))
      fell |= env.termination_manager.terminated
      force = leg_sensor.data.force_history  # [B, N, H, 3]
      if force is not None:
        contact_steps += (torch.norm(force, dim=-1).amax(-1) > 0.5).float()
      # 스윙 구간별 최대 발 높이
      swing = beh.desired_contact < 0.5
      h = foot_h.data.heights
      apex = torch.where(swing, torch.maximum(apex, h), apex)
      apex_low = torch.where(swing, torch.maximum(apex_low, lowest_point_clearance()), apex_low)
      ended = prev_swing & ~swing
      apex_sum += torch.where(ended, apex, torch.zeros_like(apex))
      apex_low_sum += torch.where(ended, apex_low, torch.zeros_like(apex_low))
      apex_low = torch.where(ended, torch.zeros_like(apex_low), apex_low)
      apex_cnt += ended.float()
      apex = torch.where(ended, torch.zeros_like(apex), apex)
      prev_swing = swing

    disp = robot.data.root_link_pos_w[:, :2] - start
    ratio = (disp * dir_w).sum(-1) / (args.speed * args.seconds)
    ok = ~fell
    # 이동 방향 vs 바깥 방향(타일 중심 -> 출발점): cos > 0.5 바깥, < -0.5 안쪽, 그 외 나란히
    radial = start - center[:2]
    radial = radial / torch.norm(radial, dim=-1, keepdim=True).clamp(min=1e-6)
    c = (dir_w * radial).sum(-1)
    near = r > 0.25  # 중앙 평평한 단 한가운데는 방향 분류에서 제외
    outward, inward = near & (c > 0.5) & ok, near & (c < -0.5) & ok
    along = near & (c.abs() <= 0.5) & ok
    # stairs_down(역피라미드)은 바깥이 오르막, stairs_up(피라미드)은 바깥이 내리막
    up, down = (outward, inward) if terrain_name in ("stairs_down", "slope_down") else (inward, outward)

    def m(x, mask):
      return x[mask].mean().item() if mask.any() else float("nan")

    frac = contact_steps / steps
    part = {k: frac[:, [i for i, nm in enumerate(leg_names) if nm.startswith(k)]].sum(-1)
            for k in ("hip", "thigh", "shin")}
    ap = (apex_sum / apex_cnt.clamp(min=1)).mean(-1)
    ap_low = (apex_low_sum / apex_cnt.clamp(min=1)).mean(-1)
    print(f"  {level}   | {m(ratio, ok):5.2f}  {(ratio[ok] < 0.3).float().mean().item():5.2f}  "
          f"{fell.float().mean().item():4.2f} |       {m(ratio, up):5.2f}    {m(ratio, down):5.2f}  "
          f"{m(ratio, along):5.2f} |             {m(part['hip'], ok):4.2f}  {m(part['thigh'], ok):4.2f}  "
          f"{m(part['shin'], ok):4.2f} | {m(ap, ok) * 100:5.2f} / 최저점 {m(ap_low, ok) * 100:5.2f}")
