#!/bin/bash
# 세션과 분리해 학습 실행 (setsid + nohup). usage: rl/launch_bg.sh TASK LOAD_RUN CKPT ITERS NAME [ENVS]
cd "$(dirname "$0")/.."
ENVS=${6:-2048}
setsid nohup env -u PYTHONPATH WANDB_MODE=disabled ~/miniconda3/envs/mjlab/bin/python rl/train.py "$1" \
  --env.scene.num-envs "$ENVS" --agent.logger tensorboard --agent.resume True \
  --agent.load-run "$2" --agent.load-checkpoint "$3" --agent.max-iterations "$4" \
  > "logs/train_$5.log" 2>&1 < /dev/null &
echo "launched $5 pid $!"
