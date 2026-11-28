"""SPEC.md 검증: 시뮬레이션(mjlab)의 actor 관측·행동·관절 목표를, SPEC에 적은 식대로 numpy로 다시 만들어 비교한다.

    env -u PYTHONPATH ~/miniconda3/envs/mjlab/bin/python deploy/tools/check_spec_against_sim.py --policy walk

numpy 쪽은 시뮬레이션에서 '실제 센서로 얻을 수 있는 값'만 읽는다:
  몸통 기준 중력(projected_gravity_b), 관절 위치(엔코더 편향 포함)·속도, 명령 값(조종기 입력에 해당).
보행 시계(위상)·지지 쌍·관측 이력·정규화·추정기·MLP·관절 목표 계산(SPEC 6장: 기준 자세 + 0.4a (+ δ) 뒤 JOINT_TARGET_CLIP으로
자르기)은 모두 numpy로 따로 한다. 시작 위상만 리셋 때 시뮬레이션에서 한 번 읽는다 (학습 때 무작위로 뽑는 값이라서).
체크포인트는 deploy/models/<mode>.json의 checkpoint (export_policies.py가 내보낸 것, --checkpoint로 바꿀 수 있음).
관측 지연 (SPEC 3.3): 기본은 env의 actor 관측 지연을 모두 끄고 지연 없는 식과 비교한다. --model-vel-delay면 관절 속도 지연
(학습 값 1 스텝)만 env에 켜고 numpy 쪽도 같은 지연(첫 프레임 = 지금 값, 그 뒤 = 1 스텝 전 값)으로 계산한다.
중력 지연(0~1 스텝 무작위, 64 스텝마다)은 재현할 수 없으므로 항상 끈다.
"""
import argparse
import json
import math
import re
import sys
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import unistar_rl  # noqa: E402,F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402

MODELS = ROOT / "deploy" / "models"
POLICIES = {   # mode -> 불러올 과제 (체크포인트는 models/<mode>.json)
  "walk": "Unistar-Walk-Flat", "roll": "Unistar-Roll-Flat", "biped": "Unistar-Biped-Flat",
  "posture": "Unistar-Posture-Flat",
}

# ---- SPEC 상수 (SPEC.md 2~6장)
H, DT, SCALE, TAU = 30, 0.02, 0.4, 0.3
CLIP = {"yaw": (-1.24, 1.24), "pitch": (-1.87, 2.04), "knee": (-1.69, 1.69)}   # SPEC 6.3 관절 목표 범위
WALK_POSE = np.array([0.0, 0.3, 1.27] * 5)
GAIT_OFFSETS = {0: (0.0, 0.2, 0.4, 0.6, 0.8), 1: (0.0, 0.2, 0.4, 0.6, 0.8), 2: (0.0, 0.4, 0.8, 0.2, 0.6)}  # wave, crawl, ripple
PAIR_DIRS = np.array([[math.cos(math.radians(72 * (k + 1))), math.sin(math.radians(72 * (k + 1))), 0.0] for k in range(5)])
SUPPORT_YAW = math.radians(36.0)


def biped_pose(k):
  p = WALK_POSE.copy()
  a, b = k, (k + 1) % 5
  p[3 * a:3 * a + 3] = [SUPPORT_YAW, 0.0, 0.0]
  p[3 * b:3 * b + 3] = [-SUPPORT_YAW, 0.0, 0.0]
  return p


def pair_offsets(k):
  o = np.zeros(5)
  o[(k + 1) % 5] = 0.5
  return o


ROLL_POSE = np.zeros(15)


class NumpyPolicy:
  """정규화 -> 추정기 -> MLP (ELU), 체크포인트 state_dict에서 직접."""

  def __init__(self, sd):
    g = lambda k: sd[k].detach().cpu().numpy().astype(np.float32)  # noqa: E731
    self.mean, self.std = g("obs_normalizer._mean")[0], g("obs_normalizer._std")[0]
    self.est = [(g(f"estimator.{i}.weight"), g(f"estimator.{i}.bias")) for i in (0, 2, 4)]
    self.mlp = [(g(f"mlp.{i}.weight"), g(f"mlp.{i}.bias")) for i in (0, 2, 4, 6)]

  @staticmethod
  def _run(layers, x):
    for i, (w, b) in enumerate(layers):
      x = x @ w.T + b
      if i < len(layers) - 1:
        x = np.where(x > 0, x, np.expm1(np.minimum(x, 0)))   # ELU(alpha=1)
    return x

  def __call__(self, obs):
    x = (obs - self.mean) / (self.std + 1e-2)
    e = self._run(self.est, x)
    return self._run(self.mlp, np.concatenate([x, e], -1)), e


def main():
  p = argparse.ArgumentParser()
  p.add_argument("--policy", choices=tuple(POLICIES), default="walk")
  p.add_argument("--steps", type=int, default=150)
  p.add_argument("--num-envs", type=int, default=4)
  p.add_argument("--checkpoint", default=None, help="기본: deploy/models/<mode>.json의 checkpoint")
  p.add_argument("--model-vel-delay", action="store_true", help="관절 속도 1 스텝 지연을 env에 켜고 numpy도 같게")
  args = p.parse_args()
  task = POLICIES[args.policy]
  spec_json = json.load(open(MODELS / f"{args.policy}.json"))
  ckpt = Path(args.checkpoint) if args.checkpoint else ROOT / spec_json["checkpoint"]
  dev, n = "cuda:0", args.num_envs

  cfg = load_env_cfg(task, play=True)
  cfg.scene.num_envs = n
  for name, t in cfg.observations["actor"].terms.items():           # 관측 지연 (SPEC 3.3)
    if args.model_vel_delay and name == "joint_vel":
      assert (t.delay_min_lag, t.delay_max_lag) == (1, 1), f"학습 관절 속도 지연이 SPEC과 다름: {t.delay_min_lag}~{t.delay_max_lag}"
    else:
      t.delay_min_lag = t.delay_max_lag = 0
  act_cfg = cfg.actions["joint_pos"]
  env_clip = getattr(act_cfg, "target_clip", None) or act_cfg.clip
  env = ManagerBasedRlEnv(cfg, device=dev)
  w = RslRlVecEnvWrapper(env)
  runner = (load_runner_cls(task) or MjlabOnPolicyRunner)(w, asdict(load_rl_cfg(task)), device=dev)
  runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=dev)
  pol = runner.get_inference_policy(device=dev)
  sd = torch.load(ckpt, map_location="cpu", weights_only=False)["actor_state_dict"]
  npol = NumpyPolicy(sd)

  robot = env.scene["robot"]
  beh = env.command_manager.get_term("behavior")
  twist = env.command_manager.get_term("twist")
  act = env.action_manager.get_term("joint_pos")
  mode_action = hasattr(act, "_delta")
  t2n = lambda t: t.detach().cpu().numpy().astype(np.float64)  # noqa: E731
  jn = [x.split("/")[-1] for x in robot.joint_names]
  lo = np.array([CLIP[x.split("_")[0]][0] for x in jn])
  hi = np.array([CLIP[x.split("_")[0]][1] for x in jn])
  env_lo = np.array([next(v for k, v in env_clip.items() if re.fullmatch(k, x))[0] for x in jn])
  env_hi = np.array([next(v for k, v in env_clip.items() if re.fullmatch(k, x))[1] for x in jn])
  assert np.allclose(env_lo, lo) and np.allclose(env_hi, hi), f"env 관절 목표 자르기 {env_clip} != SPEC {CLIP}"
  dq_prev = None

  obs, _ = w.reset()
  # numpy 쪽 상태 (env마다)
  phase = t2n(beh.phase)                       # 시작 위상: 리셋 때 한 번만 읽음
  pair = np.zeros(n, dtype=int)
  pair_valid = np.zeros(n, dtype=bool)
  a_t = np.zeros((n, 15))
  a_tm1 = np.zeros((n, 15))
  delta = np.zeros((n, 15))
  hist = None
  err = {"obs": 0.0, "act_np_vs_torch": 0.0, "target": 0.0, "clock": 0.0}

  def frame(first: bool = False, advance_vel: bool = True):
    nonlocal pair, pair_valid, dq_prev
    g = t2n(robot.data.projected_gravity_b)
    tilted = g[:, 2] > -0.7
    pair = np.where(tilted, np.argmax(g @ PAIR_DIRS.T, -1), pair)
    pair_valid |= tilted
    q = t2n(robot.data.joint_pos_biased) - WALK_POSE
    dq_now = t2n(robot.data.joint_vel)
    if args.model_vel_delay:                   # 관절 속도 1 스텝 지연: 첫 프레임 = 지금 값, 그 뒤 = 지난 스텝 값
      dq = dq_now if (first or dq_prev is None) else dq_prev
      if advance_vel:
        dq_prev = dq_now
    else:
      dq = dq_now
    tw = t2n(twist.command)                    # 조종기 명령 (보행 패턴 상한으로 이미 잘린 값)
    mode = t2n(beh.mode).astype(int)
    b = np.concatenate([np.eye(3)[mode], t2n(beh.frequency)[:, None], t2n(beh.duty)[:, None],
                        t2n(beh.swing_height)[:, None], t2n(beh.body_height)[:, None],
                        t2n(beh.pitch)[:, None], t2n(beh.roll)[:, None]], -1)
    still = (np.linalg.norm(tw, axis=-1) < 0.02) & ~t2n(beh.step_in_place).astype(bool)
    gait = t2n(beh.gait).astype(int)
    offs = np.stack([np.array(GAIT_OFFSETS[int(x)]) for x in gait])
    use_pair = (mode == 1) & pair_valid
    offs = np.where(use_pair[:, None], np.stack([pair_offsets(k) for k in pair]), offs)
    leg_phase = np.mod(phase[:, None] + offs, 1.0)
    clk = np.concatenate([np.sin(2 * np.pi * leg_phase), np.cos(2 * np.pi * leg_phase)], -1) * (~still)[:, None]
    return [g, q, dq, a_t.copy(), a_tm1.copy(), tw, b, clk], still

  def flat(h):   # term-major, 오래된 것부터
    return np.concatenate([np.stack([h[t][k] for t in range(H)], 1).reshape(n, -1) for k in range(8)], -1)

  f, still = frame(first=True)
  hist = [f] * H
  for step in range(args.steps):
    o_np = flat(hist)
    o_sim = t2n(obs["actor"])
    err["obs"] = max(err["obs"], np.abs(o_np - o_sim).max())
    err["clock"] = max(err["clock"], np.abs(o_np[:, -10:] - o_sim[:, -10:]).max())
    with torch.no_grad():
      a_torch = pol(obs)
    a_np, _ = npol(o_np.astype(np.float32))
    err["act_np_vs_torch"] = max(err["act_np_vs_torch"], np.abs(a_np - t2n(a_torch)).max())
    # 관절 목표 (SPEC 5장)
    first = t2n(env.episode_length_buf) == 0
    q_true = t2n(robot.data.joint_pos)
    if mode_action:
      mode = t2n(beh.mode).astype(int)
      tgt = np.zeros((n, 15))
      for i in range(n):
        if mode[i] == 1 and pair_valid[i]:
          tgt[i] = biped_pose(pair[i]) - WALK_POSE
        elif mode[i] == 2:
          tgt[i] = ROLL_POSE - WALK_POSE
      base = np.where(first[:, None], q_true - WALK_POSE, delta)
      delta = base + (DT / TAU) * (tgt - base)
    a_used = t2n(a_torch)
    a_tm1, a_t = a_t, a_used
    target_np = np.clip(WALK_POSE + SCALE * a_used + (delta if mode_action else 0.0), lo, hi)   # SPEC 6.3: δ 뒤 자르기
    obs, _, dones, _ = w.step(a_torch)
    err["target"] = max(err["target"], np.abs(target_np - t2n(act._processed_actions)).max())
    # 위상 진행 (명령 갱신 뒤 = 이번 스텝의 still 기준)
    _, still_now = frame(advance_vel=False)
    phase = np.mod(phase + t2n(beh.frequency) * DT * (~still_now), 1.0)
    if t2n(dones).any():
      ids = np.nonzero(t2n(dones))[0]
      print(f"step {step}: 리셋 {ids.tolist()} -> 비교 종료")
      break
    f, _ = frame()
    hist = hist[1:] + [f]
  print(f"[{args.policy}] {ckpt.relative_to(ROOT)}{' (provisional)' if spec_json.get('provisional') else ''}, "
        f"관측 지연 {'관절 속도 1 스텝 (모델링)' if args.model_vel_delay else '끔'}, {step + 1} 스텝 | 최대 오차: 관측 "
        f"{err['obs']:.2e} (clock {err['clock']:.2e}), numpy 정책 vs torch {err['act_np_vs_torch']:.2e}, "
        f"관절 목표 {err['target']:.2e}")


if __name__ == "__main__":
  main()
