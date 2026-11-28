"""rsl_rl PPO 설정 (WTW / mjlab Go1 값 기반)."""
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


def unistar_ppo_runner_cfg(experiment_name: str, entropy_coef: float = 0.01,
                           mirror: bool = False) -> RslRlOnPolicyRunnerCfg:
  """entropy_coef: 탐색 보너스. 롤링·자세 전환은 0.003 (2026-11-26, 사용자 승인):
  0.01에서는 학습 중 행동 std가 0.9~1.07로 줄지 않거나 커져, 에피소드 대부분이 관절 과속 종료로 끝났다."""
  return RslRlOnPolicyRunnerCfg(
    # actor 입력 = 85 x 30프레임 = 2550 (WTW와 같은 이력 길이)
    # 정책 = MLP([관측 이력 30프레임, 추정기 출력(몸통 속도 3 + 마찰 1)]) (WTW adaptation module)
    actor=RslRlModelCfg(
      class_name="unistar_rl.estimator:EstimatorMLPModel",
      hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True,
      distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0,
                        "std_type": "scalar"}),
    critic=RslRlModelCfg(hidden_dims=(512, 256, 128), activation="elu", obs_normalization=True),
    algorithm=RslRlPpoAlgorithmCfg(
      # mirror: 좌우 거울 데이터 증강 (2026-11-27, 롤링 좌회전 불가 대응)
      class_name="unistar_rl.estimator:PPOEstimatorMirror" if mirror else "unistar_rl.estimator:PPOEstimator",
      value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2, entropy_coef=entropy_coef,
      num_learning_epochs=5, num_mini_batches=4, learning_rate=1.0e-3, schedule="adaptive",
      gamma=0.99, lam=0.95, desired_kl=0.01, max_grad_norm=1.0),
    obs_groups={"actor": ("actor",), "critic": ("critic",)},
    experiment_name=experiment_name,
    save_interval=200,
    num_steps_per_env=24,
    max_iterations=6000,
  )
