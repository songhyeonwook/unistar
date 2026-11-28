"""(a) 내보내기 일치: numpy 정책(deploy/models/<mode>.npz, unistar_runtime/policy.py) == torch actor (체크포인트).

    env -u PYTHONPATH ~/miniconda3/envs/mjlab/bin/python deploy/tests/test_a_export_parity.py [--json out.json]

env 없이 체크포인트의 actor_state_dict를 학습 때와 같은 모델 클래스(unistar_rl.estimator.EstimatorMLPModel,
rl_cfg의 actor 설정)에 strict로 불러와 CPU float32로 계산하고, 같은 관측을 numpy 정책에 넣어 비교한다.
비교: 정규화 입력 x, 추정기 출력 e, 행동(결정적 출력 = 평균). 판정: 행동 최대 오차 < 1e-4.
관측 묶음 (정책마다):
  - 무작위 2048개: N(mean, (std + 0.1)²)  (학습 분포 근처)
  - 극단값 256개: mean ± 6 std (ELU 음수 포화·큰 값 영역)
  - 런타임 ObsBuilder로 만든 그럴듯한 프레임 256개 (기본 자세 근처 + 잡음, 명령 범위 안, 이력 30칸)
그리고 학습 때와 같은 GPU 추론 경로(cuda가 있으면)로도 같은 비교를 한다.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

from _common import POLICIES, ROOT, Result, mjlab_setup  # noqa: E402


def torch_actor(policy: str, device: str):
  import torch
  from dataclasses import asdict
  from tensordict import TensorDict
  from mjlab.tasks.registry import load_rl_cfg
  from unistar_rl.estimator import TARGET_GROUP, EstimatorMLPModel
  from unistar_runtime.config import load_policy_spec

  spec = load_policy_spec(policy)
  ck = torch.load(ROOT / spec["checkpoint"], map_location="cpu", weights_only=False)
  sd = ck["actor_state_dict"]
  est_dim = sd[[k for k in sd if k.startswith("estimator.")][-1]].shape[0]
  obs_dim = int(spec["obs"]["dim"])
  fake = TensorDict({"actor": torch.zeros(1, obs_dim), "critic": torch.zeros(1, 8),
                     TARGET_GROUP: torch.zeros(1, est_dim)}, batch_size=[1])
  acfg = asdict(load_rl_cfg(spec["load_task"]))["actor"]
  acfg.pop("class_name", None)
  for k in [k for k in acfg if k not in ("hidden_dims", "activation", "obs_normalization", "distribution_cfg")]:
    acfg.pop(k)
  model = EstimatorMLPModel(fake, {"actor": ["actor"], "critic": ["critic"]}, "actor", 15, **acfg)
  model.load_state_dict(sd, strict=True)
  model.eval().to(device)
  it = int(ck.get("iter", -1))
  return model, it, spec


def plausible_obs(spec: dict, n: int, rng: np.random.Generator) -> np.ndarray:
  """런타임 ObsBuilder로 만든 관측: 기본 자세 근처 관절, 기울어진 중력, 범위 안 명령, 30프레임 이력."""
  from unistar_runtime.action import ActionMapper
  from unistar_runtime.commands import CommandLimiter, GaitClock, OperatorCommand
  from unistar_runtime.observation import ObsBuilder, projected_gravity

  out = []
  lim = CommandLimiter(spec)
  c = spec["commands"]
  for _ in range(n):
    ob, clk, m = ObsBuilder(spec), GaitClock(spec), ActionMapper(spec)
    mode = c["modes"][int(rng.integers(len(c["modes"])))]
    base = np.asarray(spec["poses"]["walk"]) if mode == "walk" else (
      np.asarray(spec["poses"]["roll"]) if mode == "roll" else np.asarray(spec["poses"]["biped"][int(rng.integers(5))]))
    op = OperatorCommand(vx=rng.uniform(-0.3, 0.3), vy=rng.uniform(-0.1, 0.1), wz=rng.uniform(-0.5, 0.5))
    pc = lim(op, mode)
    clk.reset(rng=rng)
    axis = rng.normal(size=3)
    ang = rng.uniform(0, np.pi)
    q = np.concatenate([[np.cos(ang / 2)], np.sin(ang / 2) * axis / np.linalg.norm(axis)])
    for k in range(spec["obs"]["history_length"]):
      g = projected_gravity(q)
      tw, beh, ck = clk.update(pc, g, advance=k > 0)
      a = rng.normal(scale=0.5, size=15)
      fr = ob.frame(g, base + rng.normal(scale=0.1, size=15), rng.normal(scale=1.0, size=15),
                    m.last_action, m.prev_action, tw, beh, ck)
      ob.push(fr)
      m.process(a, pc.mode, clk.support_pair, clk.pair_valid)
    out.append(ob.vector())
  return np.asarray(out)


def compare(model, npol, x_obs: np.ndarray, device: str) -> dict:
  import torch
  with torch.no_grad():
    xt = torch.from_numpy(x_obs.astype(np.float32)).to(device)
    xn_t = model.obs_normalizer(xt)
    e_t = model.estimator(xn_t)
    a_t = model.mlp(torch.cat([xn_t, e_t], dim=-1))
    # 학습 runner의 추론 경로 (deterministic_output)와도 같은지
    from tensordict import TensorDict
    a_fwd = model(TensorDict({"actor": xt}, batch_size=[xt.shape[0]]), stochastic_output=False)
  xn_n = npol.normalize(x_obs)
  a_n, e_n = npol(x_obs)
  f = lambda t: t.detach().cpu().numpy().astype(np.float64)  # noqa: E731
  return {"x": float(np.abs(xn_n - f(xn_t)).max()), "est": float(np.abs(e_n - f(e_t)).max()),
          "act": float(np.abs(a_n - f(a_t)).max()), "act_fwd": float(np.abs(a_n - f(a_fwd)).max()),
          "act_scale": float(np.abs(f(a_t)).max())}


def main(argv=None) -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--json", default=None)
  ap.add_argument("--seed", type=int, default=0)
  args = ap.parse_args(argv)
  mjlab_setup()
  import torch
  from unistar_runtime.policy import load_policy

  res = Result("a_export_parity")
  rng = np.random.default_rng(args.seed)
  devices = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
  for pol in POLICIES:
    npol = load_policy(pol)
    mean, std = npol.mean.astype(np.float64), npol.std.astype(np.float64)
    sets = {
      "random": rng.normal(size=(2048, mean.shape[0])) * (std + 0.1) + mean,
      "extreme": mean + rng.choice([-6.0, 6.0], size=(256, mean.shape[0])) * std,
    }
    for dev in devices:
      model, it, spec = torch_actor(pol, dev)
      if "plausible" not in sets:
        sets["plausible"] = plausible_obs(spec, 256, rng)
      worst = 0.0
      for name, x in sets.items():
        r = compare(model, npol, x, dev)
        worst = max(worst, r["act"], r["act_fwd"])
        res.num(f"{pol}/{dev}/{name}", r)
        print(f"  {pol:8s} {dev:6s} {name:9s}: 정규화 x {r['x']:.2e}, 추정기 {r['est']:.2e}, 행동 {r['act']:.2e} "
              f"(forward {r['act_fwd']:.2e}, |a|max {r['act_scale']:.1f})", flush=True)
      res.check(f"{pol} it{it} {dev}: 행동 최대 오차 (numpy vs torch, 같은 관측)", worst, 1e-4, "<")
      del model
  return res.finish(args.json)


if __name__ == "__main__":
  sys.exit(main())
