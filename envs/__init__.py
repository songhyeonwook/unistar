import gymnasium as gym

gym.register(
    id="Unistar-v0",
    entry_point="envs.unistar_env:UnistarEnv",
    max_episode_steps=1000,  # 50 Hz x 20 s
)


def make(env_id, **kwargs):
    """gym.make 대신 이 함수를 넘기면 서브프로세스에서도 이 모듈이 import돼 등록이 유지된다."""
    return gym.make(env_id, **kwargs)
