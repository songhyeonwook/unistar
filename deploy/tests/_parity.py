"""(b)(c) 공통: mjlab play env를 굴리면서 런타임(numpy)을 env 스텝마다 나란히 돌려 관측·행동·관절 목표를 비교한다.

env (GPU, num_envs <= 16, 관측 잡음 끔, 관절 목표 자르기 = 학습 값(json target_clip), 관측 지연 끔
     (vel_pad=1이면 관절 속도 지연만 학습 값 1 스텝, 런타임 ObsBuilder joint_vel_pad_steps=1과 비교)):
  - 명령: CommandDriver가 json 학습 범위 안에서 뽑아 env별로 40~90스텝마다 바꾼다 (모드 전환 포함: posture walk<->biped)
  - 리셋: 정책별 학습 종료 조건(넘어짐·성공) + env별 120~250스텝마다 강제 시간 종료 (학습과 같은 자동 리셋 경로)
  - env 행동 = 런타임 numpy 정책 출력 (런타임이 sim을 조종). torch 정책은 env 관측으로 따로 계산해 비교만.
런타임 (env마다, 실기에서 얻는 값만 입력):
  루트 쿼터니언 -> projected_gravity, 엔코더 각 = joint_pos_biased (env의 엔코더 편향 포함), 관절 속도,
  조종기 명령(CommandDriver.raw, twist는 자르기 전) -> CommandLimiter -> GaitClock -> ObsBuilder -> NumpyPolicy
  -> ActionMapper. 리셋된 env는 활성화(handoff_reset, 위상만 env에서 읽음: 학습 때 무작위로 뽑는 값).
  ActionMapper 두 벌: exact(δ 시작 = 참 관절각, mjlab ModeJointPositionAction과 같은 입력) /
                      real(δ 시작 = 엔코더 각, 실기에서 가능한 값 -> 활성화 직후 엔코더 편향 b만큼 차이).
"""
from __future__ import annotations

import time

import numpy as np

from _common import CommandDriver, make_env, t2n, term_bounds, torch_policy


def rollout(policy: str, steps: int = 400, n: int = 16, seed: int = 0, device: str = "cuda:0", vel_pad: int = 0) -> dict:
  import torch
  from unistar_runtime.action import ActionMapper
  from unistar_runtime.commands import CommandLimiter, GaitClock
  from unistar_runtime.observation import ObsBuilder, projected_gravity
  from unistar_runtime.policy import load_policy

  def edit(cfg):
    cfg.curriculum = {}          # 명령 범위는 CommandDriver가 정한다. 종료 기준을 바꾸는 커리큘럼도 끔
    cfg.seed = seed

  spec, cfg, env, w = make_env(policy, n, device, edit=edit, obs_delays="joint_vel" if vel_pad else "off")
  pol = torch_policy(policy, w, device)
  npol = load_policy(policy)
  rng = np.random.default_rng(seed)
  drv = CommandDriver(env, spec, rng)
  robot = env.scene["robot"]
  beh = env.command_manager.get_term("behavior")
  act = env.action_manager.get_term("joint_pos")
  uses_delta = spec["action"]["kind"] == "mode_joint_position"
  bounds = term_bounds(spec)
  limiter = CommandLimiter(spec)
  clocks = [GaitClock(spec) for _ in range(n)]
  obs_b = [ObsBuilder(spec, vel_pad) for _ in range(n)]
  obs_ctl = [ObsBuilder(spec, 0) for _ in range(n)] if vel_pad else None     # 대조군: 패딩 없이 (지연 있는 env와 달라야)
  m_exact = [ActionMapper(spec) for _ in range(n)]
  m_real = [ActionMapper(spec) for _ in range(n)]
  pcs = [None] * n

  st = {k: 0.0 for k in ("act_np_vs_torch", "target", "target_phys", "delta", "real_target", "limiter",
                          "joint_vel_nopad")}
  st.update({f"obs/{k}": 0.0 for k in bounds})
  st["obs_all"] = 0.0
  real_after = []         # (활성화 후 스텝, |real - exact| 최대, |b| 최대)
  since_reset = np.zeros(n, dtype=np.int64)
  clamp_active = 0
  n_reset_natural = n_reset_forced = 0
  t_rt = []

  def frame(i, first: bool, quat, q_b, dq):
    op, mode = drv.raw[i]
    pc = limiter(op, mode)
    ref = np.array([op.frequency, op.duty, op.swing_height, op.body_height, op.pitch, op.roll])
    got = np.array([pc.frequency, pc.duty, pc.swing_height, pc.body_height, pc.pitch, pc.roll])
    st["limiter"] = max(st["limiter"], float(np.abs(ref - got).max()))
    if spec["commands"]["twist"]["kind"] != "zero":
      st["limiter"] = max(st["limiter"], abs(op.vx - pc.vx), abs(op.vy - pc.vy), abs(op.wz - pc.wz))
    g = projected_gravity(quat[i])
    if first:
      clocks[i].reset(phase=float(beh.phase[i]))
    tw, b, ck = clocks[i].update(pc, g, advance=not first)
    m = m_exact[i]
    pcs[i] = pc
    if obs_ctl is not None:
      ctl_frames[i] = obs_ctl[i].frame(g, q_b[i], dq[i], m.last_action, m.prev_action, tw, b, ck)
    return obs_b[i].frame(g, q_b[i], dq[i], m.last_action, m.prev_action, tw, b, ck)

  ctl_frames = [None] * n

  def activate(i, quat, q_b, q_t, dq):
    m_exact[i].handoff_reset(q_t[i])
    m_real[i].handoff_reset(q_b[i])
    obs_b[i].reset(frame(i, True, quat, q_b, dq))
    if obs_ctl is not None:
      obs_ctl[i].reset(ctl_frames[i])
    since_reset[i] = 0

  obs, _ = w.reset()
  quat, q_b, q_t, dq = (t2n(robot.data.root_link_quat_w), t2n(robot.data.joint_pos_biased),
                        t2n(robot.data.joint_pos), t2n(robot.data.joint_vel))
  for i in range(n):
    activate(i, quat, q_b, q_t, dq)
  next_cmd = rng.integers(40, 90, n)
  next_reset = rng.integers(120, 250, n)
  bias = t2n(robot.data.encoder_bias)
  lo = np.asarray(spec["joint_limits"]["lower"])
  hi = np.asarray(spec["joint_limits"]["upper"])
  tc = spec["action"].get("target_clip")
  c_lo = np.asarray(tc["lower"]) if tc else lo
  c_hi = np.asarray(tc["upper"]) if tc else hi
  clip_active = 0
  clip_joint = np.zeros(15)
  for k in range(steps):
    t0 = time.perf_counter()
    o_rt = np.stack([ob.vector() for ob in obs_b])
    a_np = npol(o_rt)[0].astype(np.float64)
    t_rt.append((time.perf_counter() - t0) / n)
    o_env = t2n(obs["actor"])
    d = np.abs(o_rt - o_env)
    st["obs_all"] = max(st["obs_all"], float(d.max()))
    for name, (a, b_) in bounds.items():
      st[f"obs/{name}"] = max(st[f"obs/{name}"], float(d[:, a:b_].max()))
    if obs_ctl is not None:
      a, b_ = bounds["joint_vel"]
      o_ctl = np.stack([ob.vector() for ob in obs_ctl])
      st["joint_vel_nopad"] = max(st["joint_vel_nopad"], float(np.abs(o_ctl[:, a:b_] - o_env[:, a:b_]).max()))
    with torch.no_grad():
      a_t = t2n(pol(obs))
    st["act_np_vs_torch"] = max(st["act_np_vs_torch"], float(np.abs(a_np - a_t).max()))
    tgt = np.stack([m_exact[i].process(a_np[i], pcs[i].mode, clocks[i].support_pair, clocks[i].pair_valid)
                    for i in range(n)])
    tgt_real = np.stack([m_real[i].process(a_np[i], pcs[i].mode, clocks[i].support_pair, clocks[i].pair_valid)
                         for i in range(n)])
    clamp_active += int(np.sum(np.any((tgt < lo) | (tgt > hi), -1)))           # URDF 밖 (자르기가 있으면 0이어야)
    at_clip = (np.abs(tgt - c_lo) < 1e-9) | (np.abs(tgt - c_hi) < 1e-9)
    clip_active += int(np.sum(np.any(at_clip, -1)))       # 학습 범위 끝 (JOINT_TARGET_CLIP)에 걸린 env-스텝
    clip_joint += at_clip.sum(0)
    # 명령 바꾸기·강제 리셋 (다음 스텝의 명령 계산·종료 판정에서 반영)
    due = np.nonzero(k >= next_cmd)[0]
    drv.trigger(due)
    next_cmd[due] = k + rng.integers(40, 90, len(due))
    force = np.nonzero(k >= next_reset)[0]
    if len(force):
      env.episode_length_buf[force.tolist()] = env.max_episode_length
      next_reset[force] = k + rng.integers(120, 250, len(force))
    obs, _, dones, _ = w.step(torch.as_tensor(a_np, dtype=torch.float32, device=device))
    done = t2n(dones).astype(bool)
    n_reset_forced += int(np.sum(done[force])) if len(force) else 0
    n_reset_natural += int(done.sum()) - (int(np.sum(done[force])) if len(force) else 0)
    env_tgt = t2n(act._processed_actions)
    keep = ~done                       # 리셋된 env는 joint_pos_target이 리셋값으로 바뀜
    # 리셋 직후 다시 리셋된 env(강제 리셋과 자연 종료가 겹친 1스텝 에피소드)는 런타임 쪽이 아직 활성화 전이라 비교에서 뺀다
    # (2026-11-28: 2족 지지 쌍이 리셋 사이에 바뀌어 δ 1.6 rad 차이로 보였다. 서보 목표 비교와 같은 처리)
    if keep.any():
      st["target"] = max(st["target"], float(np.abs(tgt - env_tgt)[keep].max()))
    if keep.any():
      phys = t2n(robot.data.joint_pos_target)
      st["target_phys"] = max(st["target_phys"], float(np.abs((tgt - bias) - phys)[keep].max()))
    if uses_delta and keep.any():
      st["delta"] = max(st["delta"], float(np.abs(np.stack([m.delta for m in m_exact]) - t2n(act._delta))[keep].max()))
    dr = np.abs(tgt_real - tgt).max(-1)
    for i in range(n):
      if since_reset[i] < 50:
        real_after.append((int(since_reset[i]), float(dr[i]), float(np.abs(bias[i]).max())))
    st["real_target"] = max(st["real_target"], float(dr.max()))
    since_reset += 1
    quat, q_b, q_t, dq = (t2n(robot.data.root_link_quat_w), t2n(robot.data.joint_pos_biased),
                          t2n(robot.data.joint_pos), t2n(robot.data.joint_vel))
    bias = t2n(robot.data.encoder_bias)
    for i in range(n):
      if done[i]:
        activate(i, quat, q_b, q_t, dq)
      else:
        obs_b[i].push(frame(i, False, quat, q_b, dq))
        if obs_ctl is not None:
          obs_ctl[i].push(ctl_frames[i])
  env.close()
  ra = np.asarray(real_after) if real_after else np.zeros((0, 3))
  st.update(steps=steps, num_envs=n, resets_natural=n_reset_natural, resets_forced=n_reset_forced,
            command_changes=int(drv.n_resample.sum()), mode_changes=int(drv.mode_changes),
            clamp_active_steps=clamp_active, clip_active_steps=clip_active, vel_pad=vel_pad,
            clip_joint_frac=(clip_joint / (steps * n)).round(3).tolist(),
            bias_max=float(np.abs(bias).max()),
            numpy_ms_per_env=float(np.median(t_rt) * 1e3))
  if len(ra):
    st["real_vs_exact_at_activation"] = float(ra[ra[:, 0] == 0, 1].max()) if np.any(ra[:, 0] == 0) else 0.0
    st["real_vs_exact_after_25"] = float(ra[ra[:, 0] >= 25, 1].max()) if np.any(ra[:, 0] >= 25) else 0.0
    st["real_minus_bias_at_activation"] = float((ra[ra[:, 0] == 0, 1] - ra[ra[:, 0] == 0, 2]).max()) \
      if np.any(ra[:, 0] == 0) else 0.0
  return st
