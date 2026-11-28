"""2족 보행 / 롤링 정책 평가·녹화. 평지, 2족으로 선 자세에서 시작.

    python rl/record_mode.py --mode biped --checkpoint logs/rsl_rl/unistar_biped/<run>/model_XXXX.pt
    python rl/record_mode.py --mode roll  --checkpoint logs/rsl_rl/unistar_roll/<run>/model_XXXX.pt

구간마다 명령(vx, vy, wz)과 외란 세기(학습 최대 대비 배율)를 바꾸며 로봇 n대를 동시에 돌리고,
로봇 0번을 녹화한다. 출력:
  공통: 넘어짐(종료) 비율, 명령 추종(뒤쪽 절반 평균), 관절 최고속도·최대 토크·10.8 rad/s 초과 비율
  2족 : 두 지지 발바닥 기울기(평균, 접지 중일 때), 두 발 동시 접지 비율, 세 번째 발 접지 비율
  롤링: 진행 속도·옆 미끄러짐, 원판 축 기울기(조향용 기울임 정도)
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
from unistar_rl.robot import XL330_MAX_SPEED, XL330_TORQUE_LIMIT  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=("biped", "roll"), required=True)
p.add_argument("--checkpoint", required=True)
p.add_argument("--num-envs", type=int, default=128)
p.add_argument("--out", default=None)
p.add_argument("--roll-start", choices=("drop", "ground"), default="ground",
               help="롤링 시작: ground = 땅에 선 채 정지 (실기에서 세워 놓은 상태), drop = 0.23 m에서 떨어뜨림")
args = p.parse_args()

TASK = {"biped": "Unistar-Biped-Flat", "roll": "Unistar-Roll-Flat"}[args.mode]
# 외란 최대치 (mode_env_cfgs._external_force_dr 와 같은 값)
FORCE, TORQUE, PUSH_V = 1.5, 0.03, 0.15
PUSH_LIMS = {"x": PUSH_V, "y": PUSH_V, "z": 0.05, "roll": 0.4, "pitch": 0.4, "yaw": 0.5}

if args.mode == "biped":
  SCRIPT = [  # (자막, 초, vx, vy, wz, 외란 배율)
    ("제자리 서기", 4.0, 0.0, 0.0, 0.0, 0.0),
    ("앞으로 0.1 m/s", 6.0, 0.1, 0.0, 0.0, 0.0),
    ("뒤로 0.1 m/s", 5.0, -0.1, 0.0, 0.0, 0.0),
    ("옆으로 0.05 m/s", 5.0, 0.0, 0.05, 0.0, 0.0),
    ("제자리 회전 0.5 rad/s", 5.0, 0.0, 0.0, 0.5, 0.0),
    ("서기 + 외란(학습 최대)", 8.0, 0.0, 0.0, 0.0, 1.0),
    ("앞으로 0.1 + 외란(학습 최대)", 8.0, 0.1, 0.0, 0.0, 1.0),
  ]
else:
  # 출발·정지 포함 (사용자 결정): 선 자세에서 출발 -> 구르기 -> 정지 -> 반대로 출발 -> ...
  SCRIPT = [
    ("서 있기 (정지 명령)", 3.0, 0.0, 0.0, 0.0, 0.0),
    ("출발 -> 앞으로 0.6 m/s", 6.0, 0.6, 0.0, 0.0, 0.0),
    ("정지", 4.0, 0.0, 0.0, 0.0, 0.0),
    ("출발 -> 뒤로 0.6 m/s", 6.0, -0.6, 0.0, 0.0, 0.0),
    ("정지", 4.0, 0.0, 0.0, 0.0, 0.0),
    ("출발 -> 앞으로 1.0 m/s", 6.0, 1.0, 0.0, 0.0, 0.0),
    ("1.0 -> 0.6 m/s + 좌회전 0.5 rad/s", 6.0, 0.6, 0.0, 0.5, 0.0),
    ("0.6 m/s + 우회전 0.5 rad/s", 6.0, 0.6, 0.0, -0.5, 0.0),
    ("정지", 4.0, 0.0, 0.0, 0.0, 0.0),
    ("출발 -> 앞으로 0.6 + 외란(학습 최대)", 8.0, 0.6, 0.0, 0.0, 1.0),
  ]

dev, n = "cuda:0", args.num_envs
cfg = load_env_cfg(TASK, play=False)          # play=False: 외란 이벤트를 남겨 두고 세기만 구간별로 조절
# 평가는 정해진 2족 자세에서 시작 (학습용 넘겨주기 상태·공중 다리 무작위 시작은 끈다, 2026-11-28)
cfg.events["reset_posture"].params.update(handoff_prob=0.0, free_leg_noise=0.0)
if args.mode == "roll":
  cfg.events["reset_posture"].params["ground_prob"] = 1.0 if args.roll_start == "ground" else 0.0
cfg.scene.num_envs = n
cfg.episode_length_s = 1e6
cfg.observations["actor"].enable_corruption = False
cfg.curriculum = {}                            # 명령·외란·과속 기준을 평가 스크립트가 직접 정한다
cfg.terminations.pop("joint_overspeed", None)  # 끊지 않고 몇 번 넘는지 센다
cfg.viewer.width, cfg.viewer.height = 960, 540
env = ManagerBasedRlEnv(cfg, device=dev, render_mode="rgb_array")
agent = load_rl_cfg(TASK)
w = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
runner = (load_runner_cls(TASK) or MjlabOnPolicyRunner)(w, asdict(agent), device=dev)
runner.load(args.checkpoint, load_cfg={"actor": True}, strict=True, map_location=dev)
policy = runner.get_inference_policy(device=dev)

robot = env.scene["robot"]
twist = env.command_manager.get_term("twist")
if hasattr(twist, "rolling_start_prob"):
  twist.rolling_start_prob = 0.0          # 평가는 항상 선 자세에서 출발
beh = env.command_manager.get_term("behavior")
feet = robot.find_sites(tuple(f"foot_{i}" for i in range(1, 6)))[0]
em = env.event_manager


def set_disturbance(d: float) -> None:
  prm = em.get_term_cfg("impulse").params
  prm["force_range"] = (-FORCE * d, FORCE * d)
  prm["torque_range"] = (-TORQUE * d, TORQUE * d)
  vr = em.get_term_cfg("push").params["velocity_range"]
  for k, lim in PUSH_LIMS.items():
    vr[k] = (-lim * d, lim * d)


def set_command(vx: float, vy: float, wz: float) -> None:
  for term in (twist, beh):
    term.time_left[:] = 1e9
  twist.is_heading_env[:] = False
  twist.is_standing_env[:] = False
  twist.vel_command_b[:] = torch.tensor([vx, vy, wz], device=dev)
  beh.mode[:] = P.BIPED if args.mode == "biped" else P.ROLL
  if args.mode == "biped":   # 2족 보행 패턴 범위의 가운데 값
    beh.frequency[:] = 2.0
    beh.duty[:] = 0.6
    beh.swing_height[:] = 0.025
  beh.body_height[:] = 0.0
  beh.pitch[:] = 0.0
  beh.roll[:] = 0.0


def sole_tilt_deg() -> torch.Tensor:
  """발바닥 법선과 수직 아래 사이 각 [B, 5] (deg)."""
  q = robot.data.site_quat_w[:, feet]
  ez = torch.tensor([0.0, 0.0, 1.0], device=dev).expand(q.shape[:-1] + (3,))
  from mjlab.utils.lab_api.math import quat_apply
  c = (-quat_apply(q, ez)[..., 2]).clamp(-1, 1)
  return torch.rad2deg(torch.acos(c))


def foot_contact() -> torch.Tensor:
  return (env.scene["feet_contact"].data.found.view(n, 5, -1) > 0).any(-1).float()


obs, _ = w.reset()
set_disturbance(0.0)
set_command(0.0, 0.0, 0.0)
# 2족 자세로 떨어져 자리 잡을 시간 (녹화·통계 제외)
for _ in range(int(1.0 / env.step_dt)):
  with torch.no_grad():
    obs, _, _, _ = w.step(policy(obs))

r = env._offline_renderer
r._env_ids = (0,)
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
cam.trackbodyid = robot.indexing.root_body_id
cam.distance, cam.elevation, cam.azimuth = (0.9, -12.0, 120.0) if args.mode == "biped" else (1.4, -15.0, 120.0)
r._cam = cam
font = ImageFont.truetype("/usr/share/fonts/truetype/nanum/NanumSquareRoundB.ttf", 28)
font_s = ImageFont.truetype("/usr/share/fonts/truetype/nanum/NanumSquareRoundB.ttf", 22)

frames = []
for label, dur, vx, vy, wz, dist in SCRIPT:
  set_command(vx, vy, wz)
  set_disturbance(dist)
  steps = int(dur / env.step_dt)
  half = steps // 2
  fell = torch.zeros(n, dtype=torch.bool, device=dev)
  qd_max = torch.zeros(n, device=dev)
  tau_max = torch.zeros(n, device=dev)
  over = torch.zeros(n, device=dev)
  t_reach = torch.full((n,), float("nan"), device=dev)   # 출발: 명령 80% 처음 도달 / 정지: |v|<0.05 처음 도달
  acc = {k: torch.zeros(n, device=dev) for k in ("v1", "v2", "wz", "tilt", "tilt_n", "both", "third", "axis", "leg")}
  for k in range(steps):
    set_command(vx, vy, wz)   # 넘어져 리셋된 로봇도 같은 명령을 받도록 매 스텝 다시 넣는다
    with torch.no_grad():
      obs, _, dones, _ = w.step(policy(obs))
    fell |= env.termination_manager.terminated
    qd, tau = robot.data.joint_vel.abs(), robot.data.actuator_force.abs()
    qd_max = torch.maximum(qd_max, qd.amax(-1))
    tau_max = torch.maximum(tau_max, tau.amax(-1))
    over += (qd.amax(-1) > XL330_MAX_SPEED).float()
    v = robot.data.root_link_lin_vel_w[:, :2]
    if args.mode == "biped":
      f, l = P._biped_heading(robot)
      v1, v2 = (v * f).sum(-1), (v * l).sum(-1)
    else:
      a, f = P._roll_frame(robot)
      side = torch.nn.functional.normalize(a[:, :2], dim=-1)
      v1, v2 = (v * f).sum(-1), (v * side).sum(-1)
    alive = (~fell).float()
    hit = (v1 * (1 if vx >= 0 else -1) >= 0.8 * abs(vx)) if abs(vx) > 0.05 else (v1.abs() < 0.05)
    t_reach = torch.where(torch.isnan(t_reach) & hit & ~fell, torch.full_like(t_reach, (k + 1) * env.step_dt), t_reach)
    if k >= half:   # 뒤쪽 절반(정상 상태)만, 넘어진 로봇은 제외
      acc["v1"] += v1 * alive
      acc["v2"] += v2 * alive
      acc["wz"] += robot.data.root_link_ang_vel_w[:, 2] * alive
    if args.mode == "biped":
      mask = torch.tensor(PAIR_MASKS, device=dev)[nearest_pair(robot.data.projected_gravity_b)]
      c = foot_contact()
      sup_c = mask * c
      acc["tilt"] += (sole_tilt_deg() * sup_c).sum(-1) * alive
      acc["tilt_n"] += sup_c.sum(-1) * alive
      acc["both"] += (sup_c.sum(-1) >= 2).float() * alive
      acc["third"] += (((1 - mask) * c).sum(-1) > 0).float() * alive
    else:
      a, _ = P._roll_frame(robot)
      acc["axis"] += torch.rad2deg(torch.asin(a[:, 2].abs().clamp(max=1))) * alive
      acc["leg"] += torch.rad2deg(robot.data.joint_pos.abs().mean(-1)) * alive   # 다리 편 자세(0)에서 벗어난 정도
    im = Image.fromarray(env.render())
    dr = ImageDraw.Draw(im)
    dr.rectangle([0, 0, 600, 84], fill=(0, 0, 0))
    dr.text((14, 6), f"명령: {label}", fill=(255, 220, 80), font=font)
    dr.text((14, 48), f"실제: 앞 {v1[0]:+.2f} m/s  옆 {v2[0]:+.2f} m/s  "
            f"회전 {robot.data.root_link_ang_vel_w[0, 2]:+.2f} rad/s", fill=(230, 230, 230), font=font_s)
    frames.append(np.asarray(im))

  ok = ~fell
  m = ok.float().sum().clamp(min=1)
  nh = steps - half

  def avg(key, denom=None):
    return (acc[key][ok].sum() / (denom if denom is not None else m * nh)).item()

  reached = ~torch.isnan(t_reach)
  what = "명령 속도 80% 도달" if abs(vx) > 0.05 else "멈춤(|v|<0.05 m/s)"
  print(f"[{label}] 넘어짐 {fell.float().mean():.0%} | {what} {reached.float().mean():.0%}"
        + (f" (평균 {torch.nanmean(t_reach):.2f} s)" if reached.any() else ""))
  print(f"    명령 ({vx:+.2f}, {vy:+.2f}, {wz:+.2f}) -> 실제 ({avg('v1'):+.3f}, {avg('v2'):+.3f}, {avg('wz'):+.2f})"
        + ("  [앞, 옆, 수직축 회전]" if args.mode == "biped" else "  [진행, 옆 미끄러짐, 수직축 회전]"))
  if args.mode == "biped":
    print(f"    지지 발바닥 기울기 {acc['tilt'][ok].sum() / acc['tilt_n'][ok].sum().clamp(min=1):.1f}° | "
          f"두 발 동시 접지 {avg('both', m * steps):.0%} | 세 번째 발 접지 {avg('third', m * steps):.0%}")
  else:
    print(f"    원판 축 기울기 평균 {avg('axis', m * steps):.1f}° (0° = 똑바로 선 바퀴) | "
          f"다리 편 자세에서 관절 평균 {avg('leg', m * steps):.1f}° 벗어남")
  print(f"    관절 최고속도 {qd_max.mean():.1f} (최댓값 {qd_max.max():.1f}) rad/s, 한계 {XL330_MAX_SPEED} | "
        f"최대 토크 {tau_max.max():.3f} N·m, 상한 {XL330_TORQUE_LIMIT} | "
        f"한계 초과 스텝 {over.sum() / (n * steps):.2%}")

out = Path(args.out) if args.out else ROOT / "outputs" / "media" / f"{args.mode}_eval.mp4"
out.parent.mkdir(parents=True, exist_ok=True)
imageio.mimsave(out, frames, fps=int(round(1 / env.step_dt)), quality=7)
print("saved", out)
