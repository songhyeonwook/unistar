"""unistar(5다리, 15-DOF) Gymnasium 환경.

관측은 실제 로봇에서 측정 가능한 값만 쓴다 (sim2real):
  - myAHRS+ IMU: 몸통 좌표계의 중력 방향(3), 각속도(3)
  - XL330 엔코더: 관절 위치 - 기본자세(15), 관절 속도(15)
  - 직전 행동(15)
행동: 기본(stand) 자세 기준 관절 목표각 오프셋, [-1, 1] * action_scale [rad].
XL330의 Position Control 모드로 그대로 보낼 수 있는 형태다.

보상은 '+x 방향으로 걷기' 예시다. 원하는 과제에 맞게 _reward()를 바꾸면 된다.
"""
import os

import mujoco
import numpy as np
from gymnasium import spaces
from gymnasium.envs.mujoco import MujocoEnv

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "mjcf", "unistar.xml")


class UnistarEnv(MujocoEnv):
    metadata = {"render_modes": ["human", "rgb_array", "depth_array"]}

    def __init__(
        self,
        frame_skip: int = 10,              # 0.002 s x 10 = 50 Hz 제어
        action_scale: float = 0.5,
        forward_reward_weight: float = 5.0,
        healthy_reward: float = 0.05,
        action_rate_cost_weight: float = 0.01,
        torque_cost_weight: float = 0.1,
        min_up_z: float = 0.5,             # 몸통이 60° 넘게 기울면 종료
        reset_noise_scale: float = 0.05,
        **kwargs,
    ):
        self.action_scale = action_scale
        self.forward_reward_weight = forward_reward_weight
        self.healthy_reward = healthy_reward
        self.action_rate_cost_weight = action_rate_cost_weight
        self.torque_cost_weight = torque_cost_weight
        self.min_up_z = min_up_z
        self.reset_noise_scale = reset_noise_scale
        self.metadata = {**self.metadata, "render_fps": int(round(1.0 / (0.002 * frame_skip)))}

        obs_space = spaces.Box(-np.inf, np.inf, shape=(51,), dtype=np.float64)
        MujocoEnv.__init__(
            self, os.path.abspath(MODEL_PATH), frame_skip, observation_space=obs_space,
            default_camera_config={"type": mujoco.mjtCamera.mjCAMERA_TRACKING, "trackbodyid": 1,
                                   "distance": 0.6, "elevation": -25.0, "azimuth": 135.0},
            **kwargs,
        )
        # MujocoEnv는 ctrlrange로 action_space를 만든다 -> 정규화된 [-1, 1]로 교체
        self.action_space = spaces.Box(-1.0, 1.0, shape=(self.model.nu,), dtype=np.float32)

        key = self.model.key("stand")
        self.init_qpos = key.qpos.copy()
        self.default_joint_pos = key.ctrl.copy()
        self.ctrl_low, self.ctrl_high = self.model.actuator_ctrlrange.T
        self.max_torque = self.model.actuator_forcerange[:, 1]
        self.last_action = np.zeros(self.model.nu)

    # ---- helpers --------------------------------------------------------
    def _body_rot(self):
        return self.data.xmat[1].reshape(3, 3)  # body 1 = base_link (world->body 회전)

    def _get_obs(self):
        rot = self._body_rot()
        gravity_body = rot.T @ np.array([0.0, 0.0, -1.0])
        gyro = self.data.sensor("imu_gyro").data
        qpos = self.data.qpos[7:] - self.default_joint_pos
        qvel = self.data.qvel[6:]
        return np.concatenate([gravity_body, gyro, qpos, qvel, self.last_action])

    def _reward(self, action, x_vel):
        forward = self.forward_reward_weight * x_vel
        action_rate = self.action_rate_cost_weight * np.sum(np.square(action - self.last_action))
        torque = self.torque_cost_weight * np.sum(np.square(self.data.actuator_force / self.max_torque))
        info = {"reward_forward": forward, "cost_action_rate": action_rate, "cost_torque": torque}
        return forward + self.healthy_reward - action_rate - torque, info

    # ---- gym API --------------------------------------------------------
    def step(self, action):
        action = np.clip(action, -1.0, 1.0)
        target = np.clip(self.default_joint_pos + self.action_scale * action, self.ctrl_low, self.ctrl_high)

        x_before = self.data.qpos[0]
        self.do_simulation(target, self.frame_skip)
        x_vel = (self.data.qpos[0] - x_before) / self.dt

        reward, info = self._reward(action, x_vel)
        self.last_action = action.astype(np.float64)
        terminated = bool(self._body_rot()[2, 2] < self.min_up_z)
        info.update(x_position=self.data.qpos[0], x_velocity=x_vel)

        if self.render_mode == "human":
            self.render()
        return self._get_obs(), reward, terminated, False, info

    def reset_model(self):
        n = self.reset_noise_scale
        qpos = self.init_qpos.copy()
        qpos[7:] += self.np_random.uniform(-n, n, size=self.model.nu)
        qvel = self.np_random.uniform(-n, n, size=self.model.nv) * 0.1
        self.set_state(qpos, qvel)
        self.data.ctrl[:] = self.default_joint_pos
        self.last_action = np.zeros(self.model.nu)
        return self._get_obs()
