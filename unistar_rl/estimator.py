"""WTW식 추정기(adaptation module).

관측 이력(정책 입력)만 보고, 실제 로봇이 직접 잴 수 없는 값을 추정해 정책 입력에 덧붙인다.
  추정 대상(관측 그룹 "estimator_target"): 몸통 선속도 3 (몸통 기준) + 발 마찰계수 1
  - WTW 논문은 몸통 속도 + 마찰을 추정한다고 적었다 (공개 코드는 마찰 + 반발계수).
  - unistar는 반발계수를 무작위화하지 않고, 정책 입력에 속도 계열(각속도)이 없어서 속도 추정이 유용하다.
학습: PPO 업데이트마다 추정기를 MSE로 지도학습(별도 Adam)한다. 정책 쪽에서 추정값을 끊지 않으므로
      PPO 그래디언트도 추정기로 흐른다 (WTW와 동일).
배포: as_onnx / as_jit 가 추정기까지 포함한 모델을 내보낸다 (입력 = 관측 이력, 출력 = 행동).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from tensordict import TensorDict

from rsl_rl.algorithms import PPO
from rsl_rl.models import MLPModel
from rsl_rl.models.mlp_model import _OnnxMLPModel, _TorchMLPModel
from rsl_rl.modules import MLP

TARGET_GROUP = "estimator_target"


class EstimatorMLPModel(MLPModel):
  """정책 = MLP([정규화된 관측 이력, 추정기(정규화된 관측 이력)])."""

  def __init__(self, obs: TensorDict, obs_groups: dict[str, list[str]], obs_set: str, output_dim: int,
               estimator_hidden_dims: tuple[int, ...] = (256, 128), **kwargs):
    self.est_dim = obs[TARGET_GROUP].shape[-1]
    super().__init__(obs, obs_groups, obs_set, output_dim, **kwargs)
    self.estimator = MLP(self.obs_dim, self.est_dim, list(estimator_hidden_dims),
                         kwargs.get("activation", "elu"))

  def _get_latent_dim(self) -> int:
    return super()._get_latent_dim() + self.est_dim

  def normalized_input(self, obs: TensorDict) -> torch.Tensor:
    return super().get_latent(obs)

  def get_latent(self, obs: TensorDict, masks=None, hidden_state=None) -> torch.Tensor:
    x = super().get_latent(obs, masks, hidden_state)
    return torch.cat([x, self.estimator(x)], dim=-1)

  def as_jit(self) -> nn.Module:
    return _TorchEstimatorModel(self)

  def as_onnx(self, verbose: bool) -> nn.Module:
    return _OnnxEstimatorModel(self, verbose)


class _TorchEstimatorModel(_TorchMLPModel):
  def __init__(self, model: EstimatorMLPModel) -> None:
    super().__init__(model)
    import copy
    self.estimator = copy.deepcopy(model.estimator)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    x = self.obs_normalizer(x)
    return self.deterministic_output(self.mlp(torch.cat([x, self.estimator(x)], dim=-1)))


class _OnnxEstimatorModel(_OnnxMLPModel):
  def __init__(self, model: EstimatorMLPModel, verbose: bool) -> None:
    super().__init__(model, verbose)
    import copy
    self.estimator = copy.deepcopy(model.estimator)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    x = self.obs_normalizer(x)
    return self.deterministic_output(self.mlp(torch.cat([x, self.estimator(x)], dim=-1)))


class PPOEstimator(PPO):
  """PPO + 추정기 지도학습 (WTW: 미니배치마다 MSE, 별도 Adam lr 1e-3)."""

  def __init__(self, actor, critic, storage, estimator_lr: float = 1e-3, **kwargs):
    super().__init__(actor, critic, storage, **kwargs)
    self.estimator_optimizer = torch.optim.Adam(self.actor.estimator.parameters(), lr=estimator_lr)

  def save(self) -> dict:
    # 추정기 Adam 상태도 저장 (없으면 이어 학습할 때마다 lr 1e-3에서 새로 시작해 첫 몇 스텝 동안
    # 모든 추정기 가중치가 ±1e-3씩 흔들린다. 코드 검토 2026-11-27)
    d = super().save()
    d["estimator_optimizer_state_dict"] = self.estimator_optimizer.state_dict()
    return d

  def load(self, loaded_dict: dict, load_cfg: dict | None, strict: bool) -> bool:
    it = super().load(loaded_dict, load_cfg, strict)
    st = loaded_dict.get("estimator_optimizer_state_dict")
    if st is not None and (load_cfg is None or load_cfg.get("optimizer")):
      try:
        self.estimator_optimizer.load_state_dict(st)
        cur = [p.shape for p in self.actor.estimator.parameters()]
        old = [v["exp_avg"].shape for v in st["state"].values()] if st["state"] else cur
        if [tuple(a) for a in cur] != [tuple(b) for b in old]:   # 추정기 출력 차원을 늘린 체크포인트
          self.estimator_optimizer = torch.optim.Adam(self.actor.estimator.parameters(),
                                                      lr=self.estimator_optimizer.param_groups[0]["lr"])
      except (ValueError, KeyError):
        pass
    return it

  def update(self) -> dict[str, float]:
    loss_sum, n = 0.0, 0
    for batch in self.storage.mini_batch_generator(self.num_mini_batches, 1):
      obs = batch.observations
      if self.symmetry is not None and self.symmetry.use_data_augmentation:
        # 거울 증강 (PPOEstimatorMirror): 추정기도 거울 표본으로 학습해 좌우 편향이 없게
        obs, _ = self.symmetry.data_augmentation_func(env=self.symmetry.env, obs=obs, actions=None)
      with torch.no_grad():
        x = self.actor.normalized_input(obs)
      loss = F.mse_loss(self.actor.estimator(x), obs[TARGET_GROUP])
      self.estimator_optimizer.zero_grad()
      loss.backward()
      self.estimator_optimizer.step()
      loss_sum += loss.item()
      n += 1
    stats = super().update()        # PPO (스토리지를 비우므로 추정기 학습을 먼저 한다)
    stats["estimator"] = loss_sum / max(n, 1)
    return stats


class PPOEstimatorMirror(PPOEstimator):
  """PPOEstimator + 좌우 거울 데이터 증강 + 거울 손실 (Mittal et al. 2024, unistar_rl/symmetry.py).

  mjlab의 PPO 설정 dataclass에 symmetry_cfg 칸이 없어서, 알고리즘을 만들 때 직접 넣는다.
  거울 손실이 필요한 이유 (코드 검토 2026-11-27): 이미 비대칭인 정책(대칭 손실 2.4)에서 시작하면 거울 표본의
  PPO 비율 pi_new(Ma|Ms)/pi_old(a|s)가 거의 0이라, 증강만으로는 정책 기울기가 생기지 않는다.
  계수는 1.0에서 시작해, 대칭 손실이 0.05 아래로 내려가면 0.2로 줄인다 (다시 0.1을 넘으면 1.0).
  """

  MIRROR_COEFF_HIGH, MIRROR_COEFF_LOW = 1.0, 0.2

  @staticmethod
  def construct_algorithm(obs, env, cfg, device):
    cfg["algorithm"]["symmetry_cfg"] = {
      "data_augmentation_func": "unistar_rl.symmetry:mirror_obs_actions",
      "use_data_augmentation": True, "use_mirror_loss": True,
      "mirror_loss_coeff": PPOEstimatorMirror.MIRROR_COEFF_HIGH}
    return PPO.construct_algorithm(obs, env, cfg, device)

  def update(self) -> dict[str, float]:
    stats = super().update()
    sym = stats.get("symmetry")
    if sym is not None and self.symmetry is not None:
      if sym < 0.05:
        self.symmetry.mirror_loss_coeff = self.MIRROR_COEFF_LOW
      elif sym > 0.1:
        self.symmetry.mirror_loss_coeff = self.MIRROR_COEFF_HIGH
      stats["mirror_coeff"] = self.symmetry.mirror_loss_coeff
    return stats
