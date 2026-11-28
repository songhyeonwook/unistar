"""numpy 정책: 경험적 정규화 -> 추정기 -> MLP (unistar_rl/estimator.py EstimatorMLPModel과 같은 계산).

  x = (obs - mean) / (std + eps)                         eps = 0.01 (rsl_rl EmpiricalNormalization)
  e = estimator(x)        Linear-ELU-Linear-ELU-Linear   (출력층 활성화 없음)
  a = mlp([x, e])         Linear-ELU x3 - Linear          (결정적 출력 = 평균, 자르기 없음)

가중치는 deploy/models/<mode>.npz (export_policies.py). float32로 계산한다 (학습과 같은 정밀도).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import MODELS_DIR


def elu(x: np.ndarray) -> np.ndarray:
  return np.where(x > 0, x, np.expm1(np.minimum(x, 0)))


class NumpyPolicy:
  def __init__(self, npz_path: Path | str):
    d = np.load(npz_path)
    act = str(d["activation"])
    if act != "elu":
      raise ValueError(f"지원하지 않는 활성화 함수: {act}")
    f32 = lambda k: np.ascontiguousarray(d[k], dtype=np.float32)  # noqa: E731
    self.mean = f32("obs_mean")
    self.std = f32("obs_std")
    self.eps = np.float32(d["obs_eps"])
    self._denom = self.std + self.eps
    # 행렬은 x @ W.T 대신 x @ Wt (미리 전치해 연속 메모리로)
    self.est = [(np.ascontiguousarray(f32(f"est_w{i}").T), f32(f"est_b{i}")) for i in range(int(d["est_layers"]))]
    self.mlp = [(np.ascontiguousarray(f32(f"mlp_w{i}").T), f32(f"mlp_b{i}")) for i in range(int(d["mlp_layers"]))]
    self.obs_dim = self.mean.shape[0]
    self.est_dim = self.est[-1][1].shape[0]
    self.act_dim = self.mlp[-1][1].shape[0]

  @staticmethod
  def _run(layers, x: np.ndarray) -> np.ndarray:
    for i, (wt, b) in enumerate(layers):
      x = x @ wt + b
      if i < len(layers) - 1:
        x = elu(x)
    return x

  def normalize(self, obs: np.ndarray) -> np.ndarray:
    return (np.asarray(obs, dtype=np.float32) - self.mean) / self._denom

  def __call__(self, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """obs [2550] (또는 [B, 2550]) -> (행동 [15], 추정기 출력 [E])"""
    x = self.normalize(obs)
    e = self._run(self.est, x)
    a = self._run(self.mlp, np.concatenate([x, e], axis=-1))
    return a, e


def load_policy(mode: str, models_dir: Path | str = MODELS_DIR) -> NumpyPolicy:
  return NumpyPolicy(Path(models_dir) / f"{mode}.npz")
