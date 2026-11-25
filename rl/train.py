"""mjlab 'train' CLI에 unistar 과제를 등록해 실행.

    conda activate mjlab && cd ~/unistar
    python rl/train.py Unistar-Walk-Rough [mjlab 옵션...]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unistar_rl  # noqa: E402,F401  (과제 등록)
from mjlab.scripts.train import main  # noqa: E402

if __name__ == "__main__":
  main()
