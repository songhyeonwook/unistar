"""unistar 강화학습 과제 (mjlab). import하면 과제가 등록된다."""
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from .rl_cfg import unistar_ppo_runner_cfg
from .mode_env_cfgs import unistar_biped_env_cfg, unistar_roll_env_cfg
from .posture_env_cfg import unistar_posture_env_cfg
from .walk_env_cfg import unistar_walk_env_cfg

register_mjlab_task(
  task_id="Unistar-Walk-Rough",
  env_cfg=unistar_walk_env_cfg(),
  play_env_cfg=unistar_walk_env_cfg(play=True),
  rl_cfg=unistar_ppo_runner_cfg("unistar_walk_rough"),
  runner_cls=VelocityOnPolicyRunner,
)
register_mjlab_task(
  task_id="Unistar-Walk-Flat",
  env_cfg=unistar_walk_env_cfg(rough=False),
  play_env_cfg=unistar_walk_env_cfg(play=True, rough=False),
  rl_cfg=unistar_ppo_runner_cfg("unistar_walk_flat"),
  runner_cls=VelocityOnPolicyRunner,
)
register_mjlab_task(
  task_id="Unistar-Posture-Flat",   # 5족 <-> 2족 자세 전환 (평지)
  env_cfg=unistar_posture_env_cfg(),
  play_env_cfg=unistar_posture_env_cfg(play=True),
  rl_cfg=unistar_ppo_runner_cfg("unistar_posture", entropy_coef=0.003),
  runner_cls=VelocityOnPolicyRunner,
)
register_mjlab_task(
  task_id="Unistar-Biped-Flat",     # 2족 보행 (평지, 외력 DR)
  env_cfg=unistar_biped_env_cfg(),
  play_env_cfg=unistar_biped_env_cfg(play=True),
  rl_cfg=unistar_ppo_runner_cfg("unistar_biped", entropy_coef=0.005),   # 발 들기 학습 중 std 0.59 -> 0.81 (v3)
  runner_cls=VelocityOnPolicyRunner,
)
register_mjlab_task(
  task_id="Unistar-Roll-Flat",      # 롤링 (평지, 외력 DR)
  env_cfg=unistar_roll_env_cfg(),
  play_env_cfg=unistar_roll_env_cfg(play=True),
  rl_cfg=unistar_ppo_runner_cfg("unistar_roll", entropy_coef=0.003, mirror=True),   # 좌우 거울 증강
  runner_cls=VelocityOnPolicyRunner,
)
