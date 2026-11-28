"""unistar 제어 루프 실행.

  sim2sim (MuJoCo 3.11, 학습과 같은 엔진 - 권장):
    env -u PYTHONPATH ~/miniconda3/envs/mjlab/bin/python deploy/run.py --backend sim --scenario standup
  sim2sim (MuJoCo 4.0.1, 액추에이터 식은 파이썬):
    env -u PYTHONPATH ~/miniconda3/envs/mujoco/bin/python deploy/run.py --backend sim --scenario walk
  실기 (Raspberry Pi, numpy + dynamixel_sdk + pyserial):
    python3 deploy/run.py --backend hw --scenario stdin

옵션은 --help. 시나리오: unistar_runtime/teleop.py SCENARIOS.
"""
import os
import sys
from pathlib import Path

# numpy를 불러오기 전에: BLAS 1스레드. 여러 스레드는 50 Hz 루프에서 잠든 스레드를 깨우느라 추론이 ms 단위로 늦어진다
# (이 PC 측정: 기본 스레드 평균 9.5 ms / 1스레드 0.34 ms). Pi Zero 2 W에서도 나머지 코어는 IMU·시리얼에 남긴다.
for _k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
  os.environ.setdefault(_k, "1")
sys.path.insert(0, str(Path(__file__).resolve().parent))

from unistar_runtime.loop import main  # noqa: E402

if __name__ == "__main__":
  main()
