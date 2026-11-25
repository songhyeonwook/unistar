"""Gymnasium MuJoCo 환경에서 SB3로 강화학습.

예시:
    python train.py --env HalfCheetah-v5 --algo ppo --timesteps 1000000
    python train.py --env Ant-v5 --algo sac --timesteps 1000000
    python train.py --env Unistar-v0 --algo ppo --timesteps 5000000
    tensorboard --logdir runs
"""
import argparse
import functools
import json
import os
import time

import torch
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize

import envs  # Unistar-v0 등록

ALGOS = {"ppo": PPO, "sac": SAC}


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--env", default="HalfCheetah-v5", help="Gymnasium 환경 ID (예: Unistar-v0, Ant-v5, HalfCheetah-v5)")
    p.add_argument("--algo", default="ppo", choices=ALGOS)
    p.add_argument("--timesteps", type=int, default=1_000_000)
    p.add_argument("--n-envs", type=int, default=None, help="병렬 환경 수 (기본: ppo=8, sac=1)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default=None, help="기본: ppo=cpu, sac=cuda")
    p.add_argument("--torch-threads", type=int, default=1,
                   help="CPU 학습 시 torch 스레드 수. 병렬 환경과 CPU를 다투므로 1이 가장 빠름 (24스레드 대비 ~80배)")
    p.add_argument("--save-freq", type=int, default=100_000, help="체크포인트 저장 간격(총 step 기준)")
    p.add_argument("--logdir", default="runs")
    return p.parse_args()


def main():
    args = parse_args()
    is_ppo = args.algo == "ppo"
    n_envs = args.n_envs or (8 if is_ppo else 1)
    # MLP 정책의 PPO는 CPU가 더 빠르고, off-policy(SAC)는 GPU 이점이 있다.
    device = args.device or ("cpu" if is_ppo else "cuda")
    torch.set_num_threads(args.torch_threads)

    run_name = f"{args.env}_{args.algo}_s{args.seed}_{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = os.path.join(args.logdir, run_name)
    os.makedirs(run_dir, exist_ok=True)
    with open(os.path.join(run_dir, "config.json"), "w") as f:
        json.dump({**vars(args), "n_envs": n_envs, "device": device}, f, indent=2)

    env = make_vec_env(
        functools.partial(envs.make, args.env), n_envs=n_envs, seed=args.seed,
        vec_env_cls=SubprocVecEnv if n_envs > 1 else None,
    )
    if is_ppo:
        # PPO는 관측/보상 정규화가 MuJoCo에서 성능에 큰 영향을 준다.
        env = VecNormalize(env, norm_obs=True, norm_reward=True)

    model = ALGOS[args.algo](
        "MlpPolicy", env, seed=args.seed, device=device, verbose=1,
        tensorboard_log=run_dir,
    )

    ckpt = CheckpointCallback(
        save_freq=max(args.save_freq // n_envs, 1),
        save_path=os.path.join(run_dir, "checkpoints"),
        save_vecnormalize=is_ppo,
    )
    print(f"[train] {run_name}  n_envs={n_envs}  device={device}")
    try:
        model.learn(total_timesteps=args.timesteps, callback=ckpt, tb_log_name="tb")
    finally:
        model.save(os.path.join(run_dir, "model"))
        if is_ppo:
            env.save(os.path.join(run_dir, "vecnormalize.pkl"))
        env.close()
        print(f"[train] 저장 완료: {run_dir}")


if __name__ == "__main__":
    main()
