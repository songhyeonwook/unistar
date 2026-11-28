"""(e) 실기 센서판 stood_up 판정(transitions.StoodUpDetector) vs sim 참값 P.stood_up, 일어서기 에피소드 여러 개.

    env -u PYTHONPATH ~/miniconda3/envs/mjlab/bin/python deploy/tests/test_e_stoodup_agreement.py [--episodes 160] [--json out.json]

자세 정책 env (play, 32 env, 엎드림 시작, 2족 명령 고정, 엔코더 편향 ±0.02 그대로), torch 자세 정책이 움직인다.
참값 (학습 종료 조건 그대로, posture.py stood_up): 루트 높이, 접촉 센서, 루트 선·각속도, 참 관절각, 발바닥 site 자세, hold 5스텝.
런타임 (실기에서 얻는 값만): FK 높이·FK 접지(최저점에서 contact_eps 안)·엔코더 각(편향 포함)·IMU 중력,
  선속도 = 자세 정책 추정기 출력(직전 스텝 관측, 런타임과 같은 1스텝 늦은 값), 각속도 = 자이로. hold 5 / 8(runtime.yaml).
에피소드: 리셋(엎드림) -> 둘 다 판정했거나 5 s -> 0.5 s 더 본 뒤 그 env만 다시 리셋.
지표:
  - 에피소드: 참값 성공률, 런타임 성공률, 판정 시각 차(런타임 - 참값), 런타임이 참값보다 먼저 판정(early),
    거짓 양성 = 런타임이 넘겨주는 순간 참값 조건(순간값)이 거짓, 놓침 = 참값은 성공했는데 런타임은 5 s 안에 못 함
  - 스텝: 순간 조건 일치율·혼동 행렬, 판정(count >= hold) 일치율, 조건별 참값/대리값 불일치 횟수
판정: hold 8에서 거짓 양성 <= 3% 이고 그때 지지 발이 5 mm 넘게 떠 있지 않음, 놓침 <= 5%, 순간 조건 일치율 >= 90%.
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

from _common import CommandDriver, Result, make_env, mjlab_setup, t2n, torch_policy  # noqa: E402

BIPED_CMD = dict(mode="biped", gait="wave", frequency=2.0, duty=0.6, swing_height=0.025, body_height=0.0,
                 pitch=0.0, roll=0.0, step_in_place=False, vx=0.0, vy=0.0, wz=0.0)


def run(n: int, episodes: int, holds: tuple[int, ...], contact_eps: float, seed: int, device: str,
        max_ep_s: float = 5.0, tail_s: float = 0.5, bias: bool = True) -> dict:
  import torch
  mjlab_setup()
  from mjlab.managers.scene_entity_config import SceneEntityCfg
  from unistar_rl.mdp import posture as P
  from unistar_runtime import transitions as T
  from unistar_runtime.observation import projected_gravity
  from unistar_runtime.policy import load_policy

  holder = {}

  def edit(cfg):
    cfg.curriculum = {}
    cfg.seed = seed
    holder["su"] = {k: v for k, v in cfg.terminations["stood_up"].params.items() if k != "command_name"}
    cfg.terminations = {"time_out": cfg.terminations["time_out"]}
    cfg.events["reset_posture"].params.update(biped_prob=0.0, mid_prob=0.0)
    if not bias:
      cfg.events.pop("encoder_bias", None)

  spec, cfg, env, w = make_env("posture", n, device, edit=edit)
  p = holder["su"]
  pol = torch_policy("posture", w, device)
  npol = load_policy("posture")
  CommandDriver(env, spec, np.random.default_rng(seed), fixed=BIPED_CMD)
  robot = env.scene["robot"]
  feet = SceneEntityCfg("robot", site_names=tuple(f"foot_{i}" for i in range(1, 6)),
                        geom_names=tuple(f"foot_{i}_{k}_collision" for i in range(1, 6) for k in range(5)))
  feet.resolve(env.scene)
  pad_r = np.tile(T.FOOT_PAD_R, (5, 1))                 # [다리, 패드] 반지름 (MJCF 발 패드 구)
  dirs = np.asarray(spec["pairs"]["dirs"])
  legs = spec["pairs"]["legs"]
  poses = np.asarray(spec["poses"]["biped"])
  dt = env.step_dt
  max_ep, tail = int(round(max_ep_s / dt)), int(round(tail_s / dt))
  hold_truth = max(1, round(p["hold_s"] / dt))
  det = {h: [T.StoodUpDetector(spec["stood_up"], spec, hold_steps=h, contact_eps=contact_eps) for _ in range(n)]
         for h in holds}
  # 에피소드 상태
  ep_k = np.zeros(n, dtype=np.int64)
  t_truth = np.full(n, -1)
  t_rt = {h: np.full(n, -1) for h in holds}
  fp_fire = {h: np.zeros(n, dtype=bool) for h in holds}
  fire_bad = {h: [] for h in holds}       # 거짓 양성 때 참값에서 거짓이던 조건
  end_k = np.full(n, -1)
  eps: list[dict] = []
  conf = np.zeros((2, 2), dtype=np.int64)  # [참값 ok, 런타임 ok] (판정 전 스텝, hold 무관 순간값)
  dec_agree = {h: [0, 0] for h in holds}   # 판정 일치 [일치, 전체]
  fp_steps = {h: 0 for h in holds}
  cond_diff: dict[str, int] = {}
  cond_total = 0

  def reset_envs(ids):
    for i in ids:
      for h in holds:
        det[h][i].reset(was_low=True)
        t_rt[h][i] = -1
        fp_fire[h][i] = False
      ep_k[i], t_truth[i], end_k[i] = 0, -1, -1

  obs, _ = w.reset()
  reset_envs(range(n))
  k_total = 0
  while len(eps) < episodes:
    with torch.no_grad():
      a = pol(obs)
    est = npol(t2n(obs["actor"]).astype(np.float32))[1]
    obs, _, _, _ = w.step(a)
    k_total += 1
    ep_k += 1
    done_t = t2n(P.stood_up(env, "behavior", **p)).astype(bool)
    su = env.__dict__["_stood_up"]
    ok_t = t2n(su["count"]) > 0
    quat, q_b = t2n(robot.data.root_link_quat_w), t2n(robot.data.joint_pos_biased)
    q_t, gyro = t2n(robot.data.joint_pos), t2n(robot.data.root_link_ang_vel_b)
    g_all = t2n(robot.data.projected_gravity_b)
    h_all = t2n(robot.data.root_link_pos_w)[:, 2] - t2n(env.scene.env_origins)[:, 2]
    contact = t2n(P._foot_contact(env, "feet_contact"))
    sole = t2n(P._sole_down_cos(env, feet))
    lin_w, ang_w = t2n(robot.data.root_link_lin_vel_w), t2n(robot.data.root_link_ang_vel_w)
    pad_z = (t2n(robot.data.geom_pos_w[:, feet.geom_ids])[..., 2].reshape(n, 5, 5)
             - t2n(env.scene.env_origins)[:, 2, None, None] - pad_r)        # 패드 바닥 높이 [m]
    finished = []
    for i in range(n):
      g = projected_gravity(quat[i])
      fired_now = {}
      for h in holds:
        d = det[h][i]
        fired_now[h] = d.update(True, g, q_b[i], gyro[i], est[i, :3])
      d8 = det[holds[-1]][i]
      rt_ok = d8.count > 0
      if t_truth[i] < 0 and t_rt[holds[-1]][i] < 0:
        conf[int(ok_t[i]), int(rt_ok)] += 1
        # 조건별 비교 (참값 조건을 같은 이름으로)
        k = int(np.argmax(dirs @ g_all[i]))
        a_, b_ = legs[k]
        sup = np.zeros(15, dtype=bool)
        sup[3 * a_:3 * a_ + 3] = sup[3 * b_:3 * b_ + 3] = True
        err = np.abs(q_t[i] - poses[k])
        truth = {"height": h_all[i] > p["min_height"], "contact": contact[i, a_] > 0 and contact[i, b_] > 0,
                 "lin_vel": np.linalg.norm(lin_w[i]) < p["max_lin_vel"],
                 "ang_vel": np.linalg.norm(ang_w[i]) < p["max_ang_vel"],
                 "sole": min(sole[i, a_], sole[i, b_]) > math.cos(math.radians(p["sole_tol_deg"])),
                 "ori": np.linalg.norm(g_all[i] - dirs[k]) < p["max_ori_err"],
                 "leg": err[sup].max() < p["max_leg_err"], "free": err[~sup].max() < p["max_free_err"]}
        cond_total += 1
        for key, val in truth.items():
          if key in d8.info and bool(d8.info[key]) != bool(val):
            cond_diff[key] = cond_diff.get(key, 0) + 1
      if done_t[i] and t_truth[i] < 0:
        t_truth[i] = ep_k[i]
      for h in holds:
        dec_agree[h][0] += int((det[h][i].count >= h) == (su["count"][i].item() >= hold_truth))
        dec_agree[h][1] += 1
        if det[h][i].count >= h and not ok_t[i]:
          fp_steps[h] += 1
        if fired_now[h] and t_rt[h][i] < 0:
          t_rt[h][i] = ep_k[i]
          if not ok_t[i]:
            fp_fire[h][i] = True
            k = int(np.argmax(dirs @ g_all[i]))
            a_, b_ = legs[k]
            bad = [nm for nm, v in (("height", h_all[i] > p["min_height"]),
                                    ("contact", contact[i, a_] > 0 and contact[i, b_] > 0),
                                    ("lin_vel", np.linalg.norm(lin_w[i]) < p["max_lin_vel"]),
                                    ("ang_vel", np.linalg.norm(ang_w[i]) < p["max_ang_vel"]),
                                    ("sole", min(sole[i, a_], sole[i, b_]) > math.cos(math.radians(p["sole_tol_deg"]))))
                   if not v]
            clear = float(pad_z[i, [a_, b_]].min(-1).max() * 1e3)    # 두 지지 발 중 더 높은 발의 바닥 높이 [mm]
            fire_bad[h].append((bad, round(clear, 1)))
      all_fired = t_truth[i] >= 0 and all(t_rt[h][i] >= 0 for h in holds)
      if end_k[i] < 0 and (all_fired or ep_k[i] >= max_ep):
        end_k[i] = ep_k[i] + tail
      if end_k[i] >= 0 and ep_k[i] >= end_k[i]:
        eps.append({"truth": int(t_truth[i]), **{f"rt{h}": int(t_rt[h][i]) for h in holds},
                    **{f"fp{h}": bool(fp_fire[h][i]) for h in holds}})
        finished.append(i)
    if finished:
      import torch as _t
      env.reset(env_ids=_t.tensor(finished, device=device))
      obs = w.get_observations()
      reset_envs(finished)
  env.close()
  out = {"episodes": len(eps), "steps": k_total, "num_envs": n, "hold_truth": hold_truth, "contact_eps": contact_eps,
         "encoder_bias": bias}
  tr = np.array([e["truth"] for e in eps])
  out["truth_success"] = float(np.mean(tr >= 0))
  tot = conf.sum()
  out["inst_agree"] = float((conf[0, 0] + conf[1, 1]) / max(tot, 1))
  out["inst_confusion"] = {"truth0_rt0": int(conf[0, 0]), "truth0_rt1": int(conf[0, 1]),
                           "truth1_rt0": int(conf[1, 0]), "truth1_rt1": int(conf[1, 1])}
  out["cond_disagree_rate"] = {k: round(v / max(cond_total, 1), 4) for k, v in sorted(cond_diff.items())}
  for h in holds:
    rt = np.array([e[f"rt{h}"] for e in eps])
    both = (tr >= 0) & (rt >= 0)
    dtt = (rt[both] - tr[both]) * dt
    out[f"hold{h}"] = {
      "rt_success": float(np.mean(rt >= 0)),
      "dt_median_s": float(np.median(dtt)) if both.any() else float("nan"),
      "dt_min_s": float(np.min(dtt)) if both.any() else float("nan"),
      "dt_max_s": float(np.max(dtt)) if both.any() else float("nan"),
      "dt_p10_p90_s": [float(np.percentile(dtt, 10)), float(np.percentile(dtt, 90))] if both.any() else [],
      "early": int(np.sum((rt >= 0) & ((tr < 0) | (rt < tr)))),
      "false_positive_fire": int(sum(e[f"fp{h}"] for e in eps)),
      "false_positive_fire_conditions": fire_bad[h][:10],
      "false_positive_max_clearance_mm": max([c for _, c in fire_bad[h]], default=0.0),
      "miss": int(np.sum((tr >= 0) & (rt < 0))),
      "decision_agree": dec_agree[h][0] / max(dec_agree[h][1], 1),
      "fp_steps": fp_steps[h], "steps": dec_agree[h][1],
    }
  return out


def main(argv=None) -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--num-envs", type=int, default=32)
  ap.add_argument("--episodes", type=int, default=160)
  ap.add_argument("--contact-eps", type=float, default=0.006)
  ap.add_argument("--seed", type=int, default=3)
  ap.add_argument("--device", default="cuda:0")
  ap.add_argument("--no-bias", action="store_true")
  ap.add_argument("--json", default=None)
  args = ap.parse_args(argv)
  res = Result("e_stoodup_agreement")
  r = run(args.num_envs, args.episodes, (5, 8), args.contact_eps, args.seed, args.device, bias=not args.no_bias)
  res.num("run", r)
  print(f"에피소드 {r['episodes']} ({r['num_envs']} env, {r['steps']} 스텝), 엔코더 편향 {'±0.02' if r['encoder_bias'] else '0'}, "
        f"접지 eps {r['contact_eps'] * 1e3:.0f} mm: 참값 성공 {r['truth_success']:.1%}", flush=True)
  print(f"  순간 조건 일치율 {r['inst_agree']:.1%} {r['inst_confusion']} (판정 전 스텝)", flush=True)
  print(f"  조건별 불일치 비율 (참값 vs 대리값): {r['cond_disagree_rate']}", flush=True)
  for h in (5, 8):
    x = r[f"hold{h}"]
    print(f"  [hold {h}] 런타임 성공 {x['rt_success']:.1%}, 판정 시각 차 (런타임 - 참값) 중앙 {x['dt_median_s']:+.3f} s "
          f"(10~90% {x['dt_p10_p90_s']}, 최소 {x['dt_min_s']:+.2f}, 최대 {x['dt_max_s']:+.2f}), 먼저 판정 {x['early']}, "
          f"거짓 양성(넘길 때 참값 조건 거짓) {x['false_positive_fire']} (조건, 들린 지지 발 높이 mm) "
          f"{x['false_positive_fire_conditions'][:4]}, "
          f"놓침 {x['miss']}, 판정 일치율 {x['decision_agree']:.1%}, 판정 중 참값 거짓 스텝 {x['fp_steps']}/{x['steps']}",
          flush=True)
  res.check("에피소드 수", r["episodes"], 100, ">=")
  res.check("순간 조건 일치율 (판정 전 스텝)", r["inst_agree"], 0.9, ">=")
  x = r["hold8"]
  # 거짓 양성은 지금까지 모두 '접촉 센서상 한 지지 발이 안 닿음'(FK 접지 대리값 한계: 몸통 기준 상대 높이라 두 발이
  # 같이 살짝 뜬 것과 구분 못 함)이었다. 발이 분명히 떠 있는(> 5 mm) 상태에서 넘기는 경우는 없어야 하고, 비율은 3% 이하.
  res.check("hold 8: 거짓 양성 비율 (넘길 때 참값 조건 거짓)", x["false_positive_fire"] / max(r["episodes"], 1), 0.03, "<=")
  res.check("hold 8: 거짓 양성 때 지지 발 최대 높이 [mm]", x["false_positive_max_clearance_mm"], 5.0, "<=")
  res.check("hold 8: 놓침 비율", x["miss"] / max(r["episodes"], 1), 0.05, "<=")
  res.check("hold 8: 런타임 성공률 - 참값 성공률", x["rt_success"] - r["truth_success"], -0.05, ">=")
  return res.finish(args.json)


if __name__ == "__main__":
  sys.exit(main())
