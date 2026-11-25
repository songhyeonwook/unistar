"""MuJoCo 학습 환경 점검 스크립트.

사용법:
    conda activate mujoco
    python scripts/check_env.py
"""
import os
import sys
import time

# 화면 없이 렌더링할 때는 EGL(GPU) 사용. 이미 지정돼 있으면 그대로 둔다.
os.environ.setdefault("MUJOCO_GL", "egl")

OUT_DIR = os.path.join(os.path.dirname(__file__), "..", "outputs", "check")
os.makedirs(OUT_DIR, exist_ok=True)

results = []


def check(name):
    def deco(fn):
        t0 = time.time()
        try:
            msg = fn() or ""
            results.append((name, True, f"{msg} ({time.time() - t0:.1f}s)"))
        except Exception as e:  # noqa: BLE001
            results.append((name, False, f"{type(e).__name__}: {e}"))
        return fn
    return deco


@check("PyTorch + CUDA")
def _():
    import torch
    assert torch.cuda.is_available(), "CUDA를 사용할 수 없음"
    x = torch.randn(2048, 2048, device="cuda")
    (x @ x).sum().item()  # sm_120 커널이 실제로 돌아가는지 확인
    cap = torch.cuda.get_device_capability()
    return f"torch {torch.__version__}, {torch.cuda.get_device_name()} (sm_{cap[0]}{cap[1]})"


@check("MuJoCo 물리 시뮬레이션")
def _():
    import mujoco
    xml = """
    <mujoco>
      <worldbody>
        <light pos="0 0 3"/>
        <geom type="plane" size="2 2 0.1" rgba=".8 .8 .8 1"/>
        <body pos="0 0 1"><freejoint/><geom type="box" size=".1 .1 .1" rgba="1 .3 .3 1"/></body>
      </worldbody>
    </mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    for _ in range(1000):
        mujoco.mj_step(m, d)
    z = d.qpos[2]
    assert 0.05 < z < 0.2, f"상자가 바닥에 착지하지 않음 (z={z:.3f})"
    return f"mujoco {mujoco.__version__}, 낙하 후 z={z:.3f}"


@check(f"오프스크린 렌더링 (MUJOCO_GL={os.environ['MUJOCO_GL']})")
def _():
    import mujoco
    import imageio
    xml = """
    <mujoco>
      <worldbody>
        <light pos="0 0 3"/>
        <geom type="plane" size="2 2 0.1" rgba=".8 .8 .8 1"/>
        <body pos="0 0 .3"><geom type="sphere" size=".2" rgba=".2 .5 1 1"/></body>
      </worldbody>
    </mujoco>"""
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    with mujoco.Renderer(m, 240, 320) as r:
        r.update_scene(d)
        img = r.render()
    assert img.std() > 1, "렌더 결과가 단색 이미지"
    path = os.path.abspath(os.path.join(OUT_DIR, "render.png"))
    imageio.imwrite(path, img)
    return f"{img.shape} -> {path}"


@check("Gymnasium MuJoCo 환경 (Ant-v5)")
def _():
    import gymnasium as gym
    env = gym.make("Ant-v5", render_mode="rgb_array")
    obs, _ = env.reset(seed=0)
    for _ in range(100):
        obs, rew, term, trunc, _ = env.step(env.action_space.sample())
        if term or trunc:
            env.reset()
    frame = env.render()
    env.close()
    return f"gymnasium {gym.__version__}, obs {obs.shape}, frame {frame.shape}"


@check("unistar 로봇 환경 (Unistar-v0)")
def _():
    import gymnasium as gym
    import numpy as np
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
    import envs  # noqa: F401
    env = gym.make("Unistar-v0")
    env.reset(seed=0)
    for _ in range(100):  # 행동 0 = 기본 자세 유지 -> 넘어지면 안 됨
        _, _, term, _, _ = env.step(np.zeros(env.action_space.shape))
        assert not term, "기본 자세에서 넘어짐"
    z = env.unwrapped.data.qpos[2]
    env.close()
    return f"2초간 서 있음, 몸통 높이 {z * 1000:.1f} mm"


@check("Stable-Baselines3 PPO 짧은 학습")
def _():
    import stable_baselines3 as sb3
    from stable_baselines3 import PPO
    from stable_baselines3.common.env_util import make_vec_env
    env = make_vec_env("HalfCheetah-v5", n_envs=4, seed=0)
    model = PPO("MlpPolicy", env, n_steps=256, batch_size=256, device="cuda", verbose=0)
    model.learn(total_timesteps=2048)
    env.close()
    return f"sb3 {sb3.__version__}, device={model.device}"


print()
w = max(len(n) for n, *_ in results)
for name, ok, msg in results:
    print(f"[{'OK' if ok else 'FAIL'}] {name:<{w}}  {msg}")
print()
sys.exit(0 if all(ok for _, ok, _ in results) else 1)
