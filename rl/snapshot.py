"""학습 환경 스냅샷: 지형 전경 1장 + 로봇 클로즈업 1장 (outputs/media/).

    python rl/snapshot.py [--task Unistar-Walk-Rough]
"""
import argparse
import sys
from pathlib import Path

import imageio
import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import unistar_rl  # noqa: E402,F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--task", default="Unistar-Walk-Rough")
p.add_argument("--num-envs", type=int, default=480)
args = p.parse_args()

cfg = load_env_cfg(args.task)
cfg.scene.num_envs = args.num_envs
cfg.viewer.width, cfg.viewer.height = 1280, 720
cfg.events.pop("push", None)
gen = cfg.scene.terrain.terrain_generator if cfg.scene.terrain else None
if gen is not None:
  cfg.scene.terrain.max_init_terrain_level = gen.num_rows - 1  # 모든 난이도에 배치
env = ManagerBasedRlEnv(cfg, device="cuda:0", render_mode="rgb_array")
env.reset()
act = torch.zeros(args.num_envs, env.action_manager.total_action_dim, device="cuda:0")
for _ in range(50):  # 자리 잡기
  env.step(act)

out = ROOT / "outputs" / "media"
out.mkdir(parents=True, exist_ok=True)
r = env._offline_renderer
origins = env.scene.env_origins.cpu().numpy()

# 1) 전경: 지형 격자 일부(약 4 x 3 타일)와 그 위의 로봇들
center = np.median(origins, axis=0)
d = np.abs(origins[:, :2] - center[:2])
ids = np.where((d[:, 0] < 6.5) & (d[:, 1] < 5.0))[0]
r._env_ids = tuple(int(i) for i in ids[:120])
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_FREE
cam.lookat[:] = center
cam.distance, cam.elevation, cam.azimuth = 9.0, -38.0, 120.0
r._cam = cam
imageio.imwrite(out / "env_overview.png", env.render())

# 2) 클로즈업: 계단(오르막) 중 난이도 높은 타일 위 로봇
levels = env.scene.terrain.terrain_levels.cpu().numpy() if gen is not None else np.zeros(len(origins))
names = list(gen.sub_terrains) if gen is not None else ["flat"]
types = env.scene.terrain.terrain_types.cpu().numpy() if gen is not None else np.zeros(len(origins), int)
kind = [names[int(t)] for t in types]  # 커리큘럼 배치: 열 = 지형 종류
cand = [i for i in range(len(origins)) if kind[i] == "stairs_up" and levels[i] >= 5] or [0]
k = int(cand[0])
r._env_ids = (k,)
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
cam.trackbodyid = env.scene["robot"].indexing.root_body_id
cam.distance, cam.elevation, cam.azimuth = 0.75, -22.0, 140.0
r._cam = cam
imageio.imwrite(out / "env_closeup.png", env.render())
print(f"saved {out}/env_overview.png ({len(ids)} envs), env_closeup.png (env {k}: {kind[k]}, level {int(levels[k])})")
