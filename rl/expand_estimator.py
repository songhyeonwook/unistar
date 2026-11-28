"""추정기 출력 차원을 늘린 체크포인트 만들기 (정답값 항목을 추가한 뒤 이어서 학습하려고).

    python rl/expand_estimator.py --src logs/rsl_rl/<exp>/<run>/model_X.pt \
        --dst logs/rsl_rl/<exp>/<new_run>/model_X.pt --add 1

정책 = MLP([관측 이력, 추정기 출력]) 이므로
  - 추정기 마지막 층: 출력 행을 add개 추가 (작은 무작위 가중치, bias 0)
  - 정책 첫 층: 입력 열을 add개 추가 (0) -> 처음에는 기존 정책과 행동이 완전히 같다
  - PPO Adam 상태(exp_avg, exp_avg_sq)도 같은 자리에 0을 덧붙인다
새 항목은 정답값 그룹의 맨 뒤에 붙어 있어야 한다 (estimator_target 항목 순서).
"""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F

p = argparse.ArgumentParser()
p.add_argument("--src", required=True)
p.add_argument("--dst", required=True)
p.add_argument("--add", type=int, default=1)
args = p.parse_args()

ck = torch.load(args.src, map_location="cpu", weights_only=False)
actor, critic, opt = ck["actor_state_dict"], ck["critic_state_dict"], ck["optimizer_state_dict"]
old = {k: v.clone() for k, v in actor.items()}
est_keys = sorted({k.rsplit(".", 1)[0] for k in actor if k.startswith("estimator.")},
                  key=lambda s: int(s.split(".")[1]))
last = est_keys[-1]                                   # estimator.4
w_last, b_last = actor[f"{last}.weight"], actor[f"{last}.bias"]
est_dim, n_add = w_last.shape[0], args.add
obs_dim = actor["mlp.0.weight"].shape[1] - est_dim
print(f"관측 {obs_dim}, 추정기 출력 {est_dim} -> {est_dim + n_add}")

g = torch.Generator().manual_seed(0)
actor[f"{last}.weight"] = torch.cat([w_last, 0.01 * torch.randn(n_add, w_last.shape[1], generator=g)], 0)
actor[f"{last}.bias"] = torch.cat([b_last, torch.zeros(n_add)], 0)
w0 = actor["mlp.0.weight"]
actor["mlp.0.weight"] = torch.cat([w0, torch.zeros(w0.shape[0], n_add)], 1)

# 옵티마이저 상태: 파라미터 순서 = actor 파라미터(state_dict 순서, 정규화 버퍼 제외) + critic 파라미터
names = [f"actor.{k}" for k in old if not k.startswith("obs_normalizer")] + \
        [f"critic.{k}" for k in critic if not k.startswith("obs_normalizer")]
state = opt["state"]
assert len(names) == len(state), (len(names), len(state))
src_shapes = {f"actor.{k}": v.shape for k, v in old.items()} | {f"critic.{k}": v.shape for k, v in critic.items()}
for i, name in enumerate(names):
  assert tuple(state[i]["exp_avg"].shape) == tuple(src_shapes[name]), (i, name)
  for buf in ("exp_avg", "exp_avg_sq"):
    t = state[i][buf]
    if name == "actor.mlp.0.weight":
      state[i][buf] = torch.cat([t, torch.zeros(t.shape[0], n_add)], 1)
    elif name == f"actor.{last}.weight":
      state[i][buf] = torch.cat([t, torch.zeros(n_add, t.shape[1])], 0)
    elif name == f"actor.{last}.bias":
      state[i][buf] = torch.cat([t, torch.zeros(n_add)], 0)


# 확인: 같은 입력에서 새 정책의 행동 = 기존 정책의 행동
def forward(sd, x):
  e = x
  for k in est_keys:
    e = F.linear(e, sd[f"{k}.weight"], sd[f"{k}.bias"])
    if k != last:
      e = F.elu(e)
  h = torch.cat([x, e], -1)
  mlp_keys = sorted({k.rsplit(".", 1)[0] for k in sd if k.startswith("mlp.")}, key=lambda s: int(s.split(".")[1]))
  for k in mlp_keys:
    h = F.linear(h, sd[f"{k}.weight"], sd[f"{k}.bias"])
    if k != mlp_keys[-1]:
      h = F.elu(h)
  return h


x = torch.randn(64, obs_dim, generator=g)
diff = (forward(old, x) - forward(actor, x)).abs().max().item()
print(f"행동 차이 최대 {diff:.2e} (0이어야 함)")
assert diff < 1e-5

Path(args.dst).parent.mkdir(parents=True, exist_ok=True)
torch.save(ck, args.dst)
print("저장:", args.dst)
