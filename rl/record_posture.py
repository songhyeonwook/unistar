"""자세 전환(5족 <-> 2족) 정책 평가·녹화. 평지.

    python rl/record_posture.py --checkpoint logs/rsl_rl/unistar_posture/<run>/model_XXXX.pt

시나리오 (모든 로봇이 5족 자세에서 시작):
  5족 3 s -> 2족 명령 6 s (일어나기) -> 5족 명령 6 s (눕기) -> 2족 명령 6 s (다시 일어나기)
구간마다: 목표 자세 도달 비율, 처음 도달까지 걸린 시간, 뒤집힘, 끝 상태(몸통 방향·접촉 수)를 출력.
로봇 0번을 녹화한다.
"""
import argparse
import sys
from dataclasses import asdict
from pathlib import Path

import imageio
import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import unistar_rl  # noqa: E402,F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402
from unistar_rl.mdp import posture as P  # noqa: E402
from unistar_rl.mdp.stance import PAIR_MASKS, nearest_pair  # noqa: E402
from mjlab.utils.lab_api.math import quat_apply  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--checkpoint", required=True)
p.add_argument("--num-envs", type=int, default=128)
p.add_argument("--out", default=str(ROOT / "outputs" / "media" / "posture_transitions.mp4"))
args = p.parse_args()

task, dev, n = "Unistar-Posture-Flat", "cuda:0", args.num_envs
cfg = load_env_cfg(task, play=True)
cfg.scene.num_envs = n
cfg.events["reset_posture"].params["biped_prob"] = 0.0
cfg.events["reset_posture"].params["mid_prob"] = 0.0
# 평가: 과속 종료 기준이 커리큘럼으로 바뀌지 않게 하고, 과속으로 끊지 않은 채 몇 번 넘는지 센다
cfg.curriculum = {}
cfg.terminations.pop("joint_overspeed", None)
cfg.terminations.pop("stood_up", None)   # 일어서기 성공 종료(학습용)는 녹화에서 끈다
for _k in ("stood_up_bonus", "fail_overspeed"): cfg.rewards.pop(_k, None)
cfg.viewer.width, cfg.viewer.height = 960, 540
env = ManagerBasedRlEnv(cfg, device=dev, render_mode="rgb_array")
agent = load_rl_cfg(task)
w = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
runner = (load_runner_cls(task) or MjlabOnPolicyRunner)(w, asdict(agent), device=dev)
runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location=dev)
policy = runner.get_inference_policy(device=dev)
obs, _ = w.reset()

robot = env.scene["robot"]
feet = robot.find_sites(tuple(f"foot_{i}" for i in range(1, 6)))[0]
beh = env.command_manager.get_term("behavior")
r = env._offline_renderer
r._env_ids = (0,)
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
cam.trackbodyid = robot.indexing.root_body_id
cam.distance, cam.elevation, cam.azimuth = 0.85, -12.0, 210.0
r._cam = cam
font = ImageFont.truetype("/usr/share/fonts/truetype/nanum/NanumSquareRoundB.ttf", 30)

script = [("5족 서기", P.WALK, 3.0), ("2족으로 일어나기", P.BIPED, 6.0),
          ("5족으로 눕기", P.WALK, 6.0), ("다시 2족으로 일어나기", P.BIPED, 6.0)]
frames = []
for label, mode, dur in script:
  steps = int(dur / env.step_dt)
  first_ok = torch.full((n,), float("nan"), device=dev)
  flips = 0
  qd_max = torch.zeros(n, device=dev); sat_sum = torch.zeros(n, device=dev); w_max = torch.zeros(n, device=dev)
  tau_max = torch.zeros(n, device=dev)
  over = torch.zeros(n, device=dev)        # 관절 속도 10.8 rad/s 초과 스텝 수
  for k in range(steps):
    beh.mode[:] = mode
    beh.time_left[:] = 1e9
    with torch.no_grad():
      obs, _, dones, _ = w.step(policy(obs))
    flips += int(env.termination_manager.terminated.sum())
    qd, tau = robot.data.joint_vel, robot.data.actuator_force
    avail = (5.0 * 0.3706 / 3.452 - 0.3706**2 / 3.452 * qd.abs()).clamp(min=0)   # XL330 가용 토크
    qd_max = torch.maximum(qd_max, qd.abs().amax(-1))
    over += (qd.abs().amax(-1) > 10.8).float()
    tau_max = torch.maximum(tau_max, tau.abs().amax(-1))
    sat_sum += ((tau * qd > 0) & (tau.abs() >= 0.9 * avail)).float().mean(-1)
    w_max = torch.maximum(w_max, torch.norm(robot.data.root_link_ang_vel_b, dim=-1))
    ok = P.posture_success(env, "behavior", "feet_contact").bool()
    first_ok = torch.where(torch.isnan(first_ok) & ok, torch.full_like(first_ok, (k + 1) * env.step_dt), first_ok)
    im = Image.fromarray(env.render())
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, 520, 52], fill=(0, 0, 0))
    d.text((14, 8), f"명령: {label}", fill=(255, 220, 80), font=font)
    frames.append(np.asarray(im))
  g = robot.data.projected_gravity_b
  contact = (env.scene["feet_contact"].data.found.view(n, 5, -1) > 0).any(-1)
  h = robot.data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  reached = ~torch.isnan(first_ok)
  print(f"[{label}] 끝에서 목표 자세 {ok.float().mean():.0%} | 한 번이라도 도달 {reached.float().mean():.0%} "
        f"(평균 {torch.nanmean(first_ok):.2f} s) | 뒤집힘 {flips} | 끝 상태: 높이 {h.mean():.3f} m, "
        f"중력z {g[:, 2].mean():+.2f}, 닿은 발 {contact.float().sum(-1).mean():.1f}개")
  if mode == P.BIPED:   # 두 발바닥 전체로 딛기 (사용자 정의) 확인
    mask = torch.tensor(PAIR_MASKS, device=dev)[nearest_pair(g)].bool()
    q = robot.data.site_quat_w[:, feet]
    ez = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(q.shape[:-1] + (3,))
    tilt = torch.rad2deg(torch.acos((-quat_apply(q, ez)[..., 2]).clamp(-1, 1)))     # [n, 5]
    sup_tilt = tilt[mask].view(n, 2)
    sup_c = contact[mask].view(n, 2).sum(-1)
    third = (contact & ~mask).sum(-1)
    print(f"    끝 상태 지지 발바닥 기울기 평균 {sup_tilt.mean():.1f}° (중앙값 {sup_tilt.median():.1f}°, "
          f"20° 이내 두 발 모두 {(sup_tilt.amax(-1) < 20).float().mean():.0%}) | "
          f"지지 두 발 접지 {(sup_c == 2).float().mean():.0%} | 세 번째 발 접지 {(third > 0).float().mean():.0%}")
  print(f"    관절 최고속도 {qd_max.mean():.1f} rad/s (XL330 무부하 10.8) | 최대 토크 {tau_max.mean():.2f} N·m "
        f"(상한 0.52) | 전압 포화 비율 {sat_sum.mean() / steps:.1%} | 몸통 최대 회전 {w_max.mean():.1f} rad/s")
  print(f"    10.8 rad/s 초과: 로봇 {(over > 0).float().mean():.0%}에서 발생, 전체 스텝의 {over.sum() / (n * steps):.2%}")

Path(args.out).parent.mkdir(parents=True, exist_ok=True)
imageio.mimsave(args.out, frames, fps=int(round(1 / env.step_dt)), quality=7)
print("saved", args.out)
