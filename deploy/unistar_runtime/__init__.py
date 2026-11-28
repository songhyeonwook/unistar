"""unistar 실기 런타임 (numpy만 사용, torch·mjlab 없음).

  policy.py      : 정규화 + 추정기 + MLP (EstimatorMLPModel과 같은 계산)
  commands.py    : 조종 명령 -> twist·behavior 벡터, 보행 위상 시계 (BehaviorCommand와 같은 계산)
  observation.py : actor 관측 프레임(85)과 30프레임 이력 (항목 우선 배치)
  action.py      : 행동 -> 관절 목표 (JointPositionAction / ModeJointPositionAction), handoff_reset
  transitions.py : 기구학(FK), stood_up 판정, 넘어짐 판정, 모드 상태 기계
  hardware.py    : DYNAMIXEL 버스, myAHRS+ IMU, 안전 감시 (하드웨어 경계)
  loop.py        : 50 Hz 제어 루프 (하드웨어·sim2sim 백엔드 공통)

사양: deploy/SPEC.md. 정책 파일: deploy/models/<mode>.npz + <mode>.json (deploy/export_policies.py로 만든다).
"""
from pathlib import Path

DEPLOY_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = DEPLOY_DIR / "models"
CONFIG_DIR = DEPLOY_DIR / "config"
POLICY_NAMES = ("walk", "roll", "biped", "posture")
