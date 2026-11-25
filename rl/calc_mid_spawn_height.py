"""5족(s=0) -> 2족(s=1) 보간 자세의 최저점(충돌 형상 기준) -> 바닥에 안 파묻히는 시작 높이 표.

    python rl/calc_mid_spawn_height.py   (결과를 unistar_rl/mdp/posture.py의 _MID_SPAWN_H에 넣는다)
"""
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import unistar_rl  # noqa: E402,F401
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.tasks.registry import load_env_cfg  # noqa: E402
from unistar_rl.mdp import posture as P  # noqa: E402
from unistar_rl.mdp.stance import BIPED_POSES, WALK_POSE  # noqa: E402


def slerp(q0, q1, s):
  q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
  d = np.dot(q0, q1)
  if d < 0:
    q1, d = -q1, -d
  th = np.arccos(np.clip(d, -1, 1))
  if th < 1e-6:
    return q0
  return (np.sin((1 - s) * th) * q0 + np.sin(s * th) * q1) / np.sin(th)


cfg = load_env_cfg("Unistar-Posture-Flat", play=True)
cfg.scene.num_envs = 1
env = ManagerBasedRlEnv(cfg, device="cuda:0")
robot = env.scene["robot"]
m = env.sim.mj_model
d = mujoco.MjData(m)
fq = robot.indexing.free_joint_q_adr.cpu().numpy()
jq = robot.indexing.joint_q_adr.cpu().numpy()
gids = robot.indexing.geom_ids.cpu().numpy()
print("free", fq, "joint", jq, "ngeom", len(gids))
col = [g for g in gids if m.geom_contype[g] or m.geom_conaffinity[g]]
print("collision geoms", len(col))


def lowest(pair, s):
  q_b = np.array(P._BIPED_QUATS[pair])
  quat = slerp([1, 0, 0, 0], q_b, s)
  joints = (1 - s) * np.array(WALK_POSE) + s * np.array(BIPED_POSES[pair])
  d.qpos[:] = m.qpos0
  d.qpos[fq[:3]] = [0, 0, 1.0]
  d.qpos[fq[3:7]] = quat
  d.qpos[jq] = joints
  mujoco.mj_kinematics(m, d)
  zmin = 1e9
  for g in col:
    xp, xm = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3)
    if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
      mid = m.geom_dataid[g]
      v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
      z = (v @ xm.T + xp)[:, 2].min()
    else:
      c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
      corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h + c
      z = (corners @ xm.T + xp)[:, 2].min()
    zmin = min(zmin, z)
  return 1.0 - zmin     # 최저점이 바닥(0)에 닿게 하는 몸통 높이


for pair in range(5):
  hs = [lowest(pair, s) for s in np.linspace(0, 1, 11)]
  print(f"pair {pair}:", " ".join(f"{h:.3f}" for h in hs))
