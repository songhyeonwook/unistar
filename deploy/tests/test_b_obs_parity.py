"""(b) 관측 일치: 런타임 ObsBuilder가 실기 값(루트 쿼터니언, 엔코더 각(편향 포함)·속도, 직전 행동, 조종기 명령, 위상 시계)으로
만든 actor 관측 [30 x 85] == mjlab env의 actor 관측 (play 설정, 관측 잡음 끔, num_envs 16).

    env -u PYTHONPATH ~/miniconda3/envs/mjlab/bin/python deploy/tests/test_b_obs_parity.py [--steps 400] [--json out.json]

정책마다 400스텝 이상: 명령을 env별로 40~90스텝마다 학습 범위 안에서 바꾸고(posture는 walk<->biped 모드 전환 포함),
학습 종료 조건 리셋 + 강제 시간 종료 리셋을 섞는다 (자세한 설정은 _parity.py).
판정 (항목별 최대 절대 오차, 모든 스텝·env·이력 30칸): clock 외 항목 < 1e-4, clock < 1e-3 (위상을 env는 float32로 누적).
env 관측 지연은 끈다 (런타임 ObsBuilder 기본 = 학습 관측 정의를 지연 흉내 없이). 추가 검사 (--pad-policies, 기본 walk posture):
env 관절 속도 지연만 학습 값(1 스텝)으로 켜고 런타임 obs.joint_vel_pad_steps = 1이 그 지연을 정확히 재현하는지
(리셋 직후 프레임 = 지금 값, 그 뒤 = 1 스텝 전 값). 대조군: 패딩 0인 ObsBuilder는 달라야 한다.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from _common import POLICIES, Result  # noqa: E402


def main(argv=None) -> int:
  ap = argparse.ArgumentParser()
  ap.add_argument("--policies", nargs="+", default=list(POLICIES))
  ap.add_argument("--steps", type=int, default=400)
  ap.add_argument("--num-envs", type=int, default=16)
  ap.add_argument("--seed", type=int, default=0)
  ap.add_argument("--device", default="cuda:0")
  ap.add_argument("--json", default=None)
  ap.add_argument("--pad-policies", nargs="*", default=["walk", "posture"],
                  help="obs.joint_vel_pad_steps=1 vs env 관절 속도 1 스텝 지연 검사 정책")
  ap.add_argument("--pad-steps", type=int, default=250)
  args = ap.parse_args(argv)
  from _parity import rollout

  res = Result("b_obs_parity")
  for pol in args.policies:
    st = rollout(pol, args.steps, args.num_envs, args.seed, args.device)
    res.num(pol, st)
    terms = {k[4:]: v for k, v in st.items() if k.startswith("obs/")}
    print(f"[{pol}] {st['steps']} 스텝 x {st['num_envs']} env, 리셋 {st['resets_natural']}(종료 조건) + "
          f"{st['resets_forced']}(강제), 명령 변경 {st['command_changes']}, 모드 전환 {st['mode_changes']}, "
          f"엔코더 편향 최대 {st['bias_max']:.3f} rad", flush=True)
    print("   항목별 최대 오차: " + ", ".join(f"{k} {v:.1e}" for k, v in terms.items()), flush=True)
    for k, v in terms.items():
      res.check(f"{pol} obs/{k}", v, 1e-3 if k == "clock" else 1e-4, "<")
    res.check(f"{pol} 명령 자르기가 학습 범위 명령을 바꾼 양", st["limiter"], 1e-6, "<")
    res.check(f"{pol} 리셋 횟수 (리셋 경로 검사됨)", st["resets_natural"] + st["resets_forced"], 1, ">=")
    if pol == "posture":
      res.check("posture 모드 전환 횟수 (walk<->biped)", st["mode_changes"], 1, ">=")
  for pol in args.pad_policies:
    st = rollout(pol, args.pad_steps, args.num_envs, args.seed + 7, args.device, vel_pad=1)
    res.num(f"{pol}/vel_pad1", st)
    terms = {k[4:]: v for k, v in st.items() if k.startswith("obs/")}
    print(f"[{pol}, env 관절 속도 지연 1 스텝 vs 런타임 joint_vel_pad_steps=1] {st['steps']} 스텝 x {st['num_envs']} env, "
          f"리셋 {st['resets_natural'] + st['resets_forced']} | 항목별 최대 오차: "
          + ", ".join(f"{k} {v:.1e}" for k, v in terms.items())
          + f" | 대조군(패딩 0) joint_vel {st['joint_vel_nopad']:.2e}", flush=True)
    res.check(f"{pol} pad=1: obs/joint_vel == env 1스텝 지연", terms["joint_vel"], 1e-4, "<")
    res.check(f"{pol} pad=1: 관측 전체", st["obs_all"], 1e-3, "<")
    res.check(f"{pol} pad=1: 대조군(패딩 0)은 달라야 함 (검사가 지연을 본다)", st["joint_vel_nopad"], 1e-2, ">")
    res.check(f"{pol} pad=1: 리셋 경로 포함", st["resets_natural"] + st["resets_forced"], 1, ">=")
  return res.finish(args.json)


if __name__ == "__main__":
  sys.exit(main())
