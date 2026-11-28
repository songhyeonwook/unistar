"""다른 과제 체크포인트로 시작할 때 입력 정규화 통계 고치기 (2026-11-27, 자세 전환을 2족 정책으로 시작).

    python rl/repair_normalizer.py --src <2족 ckpt> --ref <같은 관측 구성의 대상 과제 ckpt> --dst <출력> [--count 1e6]

문제: 2족 과제에서는 모드 one-hot(항상 2족)과 pitch·roll 명령(항상 0)의 분산이 0이라, 그 칸의 정규화 값이
(x - mean)/(0 + 0.01)이 된다. 자세 과제의 5족 명령이 들어오면 ±100이 되어, 한 번도 학습되지 않은
첫 층 가중치를 거쳐 큰 값을 만든다 (2족 count 2.95e8이라 통계가 거의 안 움직임).
수정: 분산이 0인 칸만 대상 과제(ref)의 평균·표준편차로 바꾸고, 바뀐 정규화 값만큼 첫 층 바이어스를 보정해
      원래 과제(2족)에서의 출력은 그대로 둔다. count는 작게 줄여 대상 과제 통계에 빨리 맞춰지게 한다.
"""
import argparse
from pathlib import Path

import torch

p = argparse.ArgumentParser()
p.add_argument("--src", required=True)
p.add_argument("--ref", required=True)
p.add_argument("--dst", required=True)
p.add_argument("--count", type=float, default=1e6)
args = p.parse_args()

ck = torch.load(args.src, map_location="cpu", weights_only=False)
ref = torch.load(args.ref, map_location="cpu", weights_only=False)
EPS = 1e-2


def fix(sd: dict, ref_sd: dict, first_layers: list[str], name: str) -> None:
  mean, std = sd["obs_normalizer._mean"], sd["obs_normalizer._std"]
  rmean, rstd = ref_sd["obs_normalizer._mean"], ref_sd["obs_normalizer._std"]
  bad = (std < 1e-3) & (rstd >= 1e-3)                      # [1, D]
  idx = bad[0].nonzero().flatten()
  # 원래 과제에서 그 칸의 값은 상수 = mean. 새 정규화 값 z = (mean - rmean)/(rstd + eps), 옛 값은 0.
  z = torch.zeros_like(mean)
  z[bad] = (mean[bad] - rmean[bad]) / (rstd[bad] + EPS)
  n_in = mean.shape[1]
  for layer in first_layers:
    W = sd[f"{layer}.weight"]
    sd[f"{layer}.bias"] = sd[f"{layer}.bias"] - W[:, :n_in] @ z[0]
  mean[bad] = rmean[bad]
  std[bad] = rstd[bad]
  sd["obs_normalizer._var"][bad] = rstd[bad] ** 2
  sd["obs_normalizer.count"] = torch.tensor(int(args.count), dtype=torch.long)
  print(f"{name}: 분산 0 칸 {len(idx)}개 수정 (대상 과제 통계로), 첫 층 {first_layers} 바이어스 보정, count -> {int(args.count)}")


old_actor = {k: v.clone() for k, v in ck["actor_state_dict"].items()}
old_critic = {k: v.clone() for k, v in ck["critic_state_dict"].items()}
fix(ck["actor_state_dict"], ref["actor_state_dict"], ["mlp.0", "estimator.0"], "actor")
fix(ck["critic_state_dict"], ref["critic_state_dict"], ["mlp.0"], "critic")


# 확인: 원래 과제 입력(분산 0 칸 = 상수)에서 첫 층 출력이 같은지
def first(sd, x, layer):
  xn = (x - sd["obs_normalizer._mean"]) / (sd["obs_normalizer._std"] + EPS)
  W = sd[f"{layer}.weight"]
  return xn @ W[:, :x.shape[1]].T + sd[f"{layer}.bias"]


for sd_new, sd_old, layers, nm in ((ck["actor_state_dict"], old_actor, ["mlp.0", "estimator.0"], "actor"),
                                   (ck["critic_state_dict"], old_critic, ["mlp.0"], "critic")):
  m, s = sd_old["obs_normalizer._mean"], sd_old["obs_normalizer._std"]
  x = m + torch.randn(64, m.shape[1]) * s                # 원래 과제 분포 (분산 0 칸은 상수)
  for layer in layers:
    d = (first(sd_new, x, layer) - first(sd_old, x, layer)).abs().max().item()
    print(f"  {nm} {layer}: 원래 과제 입력에서 출력 차이 {d:.2e}")
    assert d < 1e-3

Path(args.dst).parent.mkdir(parents=True, exist_ok=True)
torch.save(ck, args.dst)
print("저장:", args.dst)
