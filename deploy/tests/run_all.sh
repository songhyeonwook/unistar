#!/usr/bin/env bash
# deploy/tests 전체 실행 (저장소 루트에서): bash deploy/tests/run_all.sh [결과 폴더] [gpu|cpu|all]
# a·b·c·e·d(mjlab 기준값)는 mjlab env (GPU, env 16~64개), d(sim2sim)는 두 MuJoCo 버전, f(런타임 안전 경로)·추론 시간은 CPU만.
# gpu / cpu로 나눠 두 창에서 같이 돌려도 된다 (d_timing은 다른 CPU 부하가 없을 때 재는 것이 맞다).
# d 판정 실행의 관절 속도 센서 지연 = 실기 운영점 (servo.yaml velocity_lag_ms, 없으면 30 ms). 학습 조건 20 ms는 정보 실행.
set -u
cd "$(dirname "$0")/../.."
OUT="${1:-/tmp/unistar_deploy_tests}"
GROUP="${2:-all}"
mkdir -p "$OUT"
MJLAB="env -u PYTHONPATH $HOME/miniconda3/envs/mjlab/bin/python"
MUJOCO="env -u PYTHONPATH $HOME/miniconda3/envs/mujoco/bin/python"
T=deploy/tests
run() {   # 이름, 명령...
  local name=$1; shift
  echo "== $name"
  "$@" --json "$OUT/$name.json" > "$OUT/$name.log" 2>&1
  grep -E "^RESULT" "$OUT/$name.log" || { echo "RESULT $name: 오류 (로그 $OUT/$name.log)"; tail -5 "$OUT/$name.log"; }
}
if [ "$GROUP" != "cpu" ]; then
  run a_export_parity     $MJLAB  $T/test_a_export_parity.py
  run b_obs_parity        $MJLAB  $T/test_b_obs_parity.py --pad-policies walk roll biped posture
  run c_action_parity     $MJLAB  $T/test_c_action_parity.py
  run d_mjlab_reference   $MJLAB  $T/test_d_sim2sim.py --mjlab-ref
  run e_stoodup_agreement $MJLAB  $T/test_e_stoodup_agreement.py
fi
if [ "$GROUP" != "gpu" ]; then
  run d_timing            $MUJOCO $T/test_d_sim2sim.py --bench
  run f_runtime_safety    $MUJOCO $T/test_f_runtime_safety.py
  # 판정: 실기 운영점 (관절 속도 30 ms 또는 측정값)
  run d_sim2sim_mj311     $MJLAB  $T/test_d_sim2sim.py --seeds 8
  run d_sim2sim_mj401     $MUJOCO $T/test_d_sim2sim.py --seeds 8
  # 정보: 학습 조건 (관절 속도 20 ms), 명령 지연 리셋 과도 구간
  run d_train20_mj311     $MJLAB  $T/test_d_sim2sim.py --seeds 8 --vel-delay-ms 20 --info
  run d_resetzero_mj311   $MJLAB  $T/test_d_sim2sim.py --seeds 8 --cases standup walk --delay-reset-zero --info
  # 민감도 (판정 없음): 관절 속도 센서 지연 0/40 ms, 0 ms + 패딩 1 (= 학습 20 ms, 정책별 설정 덮어씀)
  for ms in 0 40; do
    run d_sens_vel${ms}   $MJLAB  $T/test_d_sim2sim.py --cases standup walk --seeds 16 --vel-delay-ms $ms --info
  done
  run d_sens_vel0_pad1    $MJLAB  $T/test_d_sim2sim.py --cases standup walk --seeds 16 --vel-delay-ms 0 --info \
                                  --set obs.joint_vel_pad_steps=1 obs.joint_vel_pad_per_policy.biped=1
  # biped 허용 지연 상한 측정 -> deploy/models/biped_vel_lag_limit.json (체크포인트마다 다시)
  run d_lag_sweep_mj311   $MJLAB  $T/test_d_sim2sim.py --lag-sweep 20 25 30 35 40 --seeds 32
fi
echo "결과: $OUT/*.json, 로그: $OUT/*.log"
