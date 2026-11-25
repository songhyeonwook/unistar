"""학습된 정책 재생/녹화.

예시:
    python play.py runs/<run_name>                 # 창으로 보기 (모니터 필요)
    python play.py runs/<run_name> --record        # mp4로 저장 (헤드리스 가능)
    python play.py runs/<run_name> --model runs/<run_name>/checkpoints/rl_model_500000_steps.zip
"""
import argparse
import json
import os

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("run_dir")
p.add_argument("--model", default=None, help="기본: <run_dir>/model.zip")
p.add_argument("--episodes", type=int, default=3)
p.add_argument("--record", action="store_true", help="창 대신 <run_dir>/videos/에 mp4 저장")
args = p.parse_args()

if args.record:
    os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym  # noqa: E402  (MUJOCO_GL 설정 후 import)
from stable_baselines3 import PPO, SAC  # noqa: E402
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize  # noqa: E402

import envs  # noqa: E402,F401  (Unistar-v0 등록)

with open(os.path.join(args.run_dir, "config.json")) as f:
    cfg = json.load(f)

render_mode = "rgb_array" if args.record else "human"
base_env = DummyVecEnv([lambda: gym.make(cfg["env"], render_mode=render_mode)])
env = base_env

vecnorm = os.path.join(args.run_dir, "vecnormalize.pkl")
if args.model and "checkpoints" in args.model:
    # 체크포인트에는 같은 step의 정규화 통계가 함께 저장돼 있다.
    step = args.model.rsplit("_steps", 1)[0].rsplit("_", 1)[-1]
    cand = os.path.join(os.path.dirname(args.model), f"rl_model_vecnormalize_{step}_steps.pkl")
    vecnorm = cand if os.path.exists(cand) else vecnorm
if os.path.exists(vecnorm):
    env = VecNormalize.load(vecnorm, base_env)
    env.training = False
    env.norm_reward = False

algo = {"ppo": PPO, "sac": SAC}[cfg["algo"]]
model = algo.load(args.model or os.path.join(args.run_dir, "model"), device="cpu")

frames, returns = [], []
for ep in range(args.episodes):
    obs, done, ep_ret = env.reset(), False, 0.0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, rew, dones, _ = env.step(action)
        ep_ret += float(env.get_original_reward()[0] if isinstance(env, VecNormalize) else rew[0])
        done = bool(dones[0])
        if args.record:
            frames.append(base_env.envs[0].render())
    returns.append(ep_ret)
    print(f"episode {ep + 1}: return = {ep_ret:.1f}")
print(f"mean return = {np.mean(returns):.1f} ± {np.std(returns):.1f}")

if args.record:
    import imageio
    out_dir = os.path.join(args.run_dir, "videos")
    os.makedirs(out_dir, exist_ok=True)
    name = os.path.splitext(os.path.basename(args.model))[0] if args.model else "model"
    path = os.path.join(out_dir, f"{name}.mp4")
    fps = int(round(1.0 / base_env.get_attr("dt")[0]))  # 시뮬레이션 실시간 속도
    imageio.mimsave(path, frames, fps=fps)
    print(f"saved video: {os.path.abspath(path)}")
env.close()
