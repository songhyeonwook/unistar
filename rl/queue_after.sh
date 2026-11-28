#!/bin/bash
# PID가 끝나면 학습을 띄운다 (GPU 메모리 대기열). usage: rl/queue_after.sh PID TASK LOAD_RUN CKPT ITERS NAME [ENVS]
cd "$(dirname "$0")/.."
while kill -0 "$1" 2>/dev/null; do sleep 30; done
sleep 20
rl/launch_bg.sh "$2" "$3" "$4" "$5" "$6" "${7:-2048}"
