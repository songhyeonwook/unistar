"""sim2sim 백엔드: CPU MuJoCo로 하드웨어 백엔드(unistar_runtime.hardware.RobotBackend)와 같은 인터페이스.

모델: deploy/sim2sim/unistar_scene.xml = 학습 env의 MjSpec을 그대로 내보낸 것 (export_policies.py).
  XL330 = MuJoCo <dcmotor> 위치 모드 (kp 14.39 V/rad = P 1000, 전압 한계 5 V, 토크 상한 0.52 N·m),
  회전자 관성·쿨롱·점성 마찰, 물리 dt 0.005 s, implicitfast, elliptic cone (학습 sim 옵션).
학습과 같게 (2026-11-28 학습 설정, json servo.command_delay·obs.train_delays):
  - 관절 목표는 20 ms 동안 고정, 물리 4스텝
  - 명령 지연: 물리 스텝 단위 2~6 (10~30 ms). 물리 스텝마다 확률 delay_hold(0.9)로 지난 지연을 유지, 아니면 새로 뽑음
    (robot.py delay_min_lag/max_lag/delay_hold_prob). 기본은 시작부터 2~6에서 뽑는다 (실기의 물리 지연).
    delay_reset_zero=True: 학습 리셋처럼 지연 0에서 시작 (mjlab DelayBuffer.reset -> lag 0, 그 뒤 물리 스텝마다 확률 0.1로만
    2~6을 뽑음: 리셋 뒤 물리 스텝 0/4/8/12/20에서 lag < 2 비율 0.90/0.58/0.38/0.25/0.12). SPEC 2장 '리셋 직후 과도 구간'
  - 엔코더 영점 오차 b (선택): 읽기 q + b, 서보 목표 goal - b (mjlab JointPositionAction과 같은 구조)
  - IMU 중력 = 루트 바디 자세에서 계산 (학습 관측과 같음), 자이로 = imu site 자이로 센서
  - 센서 지연 = 실기 센서의 물리 지연 흉내 (런타임은 지연을 넣지 않으므로 여기서 넣는다):
    vel_delay_steps (기본 4 = 20 ms = 학습 관절 속도 지연 1 정책 스텝. 실기 XL330 Present Velocity는 약 30 ms, BAM) /
    grav_delay_steps (기본 0, 학습은 0~1 정책 스텝) 물리 스텝(5 ms)만큼 이전 값을 읽는다.
    물리 스텝 4 = 직전 정책 스텝의 값이라 학습의 1 스텝 지연과 같다 (리셋 직후 첫 프레임만 다름: 학습은 지금 값).
Present PWM = 모터 전압 V / 전원 전압 x 885, V = clip(kp·(지연된 목표 - q), ±5 V) (dcmotor와 같은 식, 읽는 순간 값).
  주의: 이 PWM과 truth torque_em은 같은 V에서 나오므로 PWM 부하 추정과 torque_em의 일치는 '역산 일관성' 검사일 뿐이다
  (실기 XL330 Present PWM의 뜻은 hw_check.py pgain·thermal로 확인). 더 독립적인 비교: truth torque = MuJoCo actuator_force
  (3.11 dcmotor가 직접 계산, 0.52에서 자름). 4.x는 actuator_force도 같은 파이썬 식이라 독립이 아니다.
joint_vel_fd = 위치 차분 속도 (지난 read와의 차 / 시간, 실기 HardwareBackend와 같음, 안전 감시 과속 보조 판정).
하드웨어 전용 값(온도·전압·오류)은 정상값을 돌려준다. 전류 = 액추에이터 토크 / Kt (상 전류. 실기 Present Current는 입력 쪽).

MuJoCo 버전: 학습은 MuJoCo 3.11 (mjlab env). 3.x는 XML의 <dcmotor>를 그대로 쓴다 (권장, 학습과 같은 엔진).
MuJoCo 4.x(mujoco env 4.0.1)는 dcmotor 의미가 바뀌어(위치 입력 시 힘 = kp·오차, 역기전력 없음) 그대로 쓰면 다른 서보가 된다.
그래서 4.x에서는 액추에이터를 <motor>로 바꾸고 같은 식을 파이썬에서 물리 스텝마다 계산한다:
  V = clip(kp·(목표 - q), ±5 V),  τ = clip(Kt/R·(V - Kt·ω), ±0.52 N·m)
역기전력이 명시적(3.11 dcmotor는 implicitfast가 암시적으로 처리)이라 0.4 rad 사인 개루프에서 0.02 rad 정도 차이가 난다.
"""
from __future__ import annotations

import math
import re
import time
from collections import deque
from pathlib import Path

import mujoco
import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from unistar_runtime.hardware import RobotBackend, SensorState  # noqa: E402
from unistar_runtime.observation import projected_gravity  # noqa: E402

SCENE_XML = Path(__file__).resolve().parent / "unistar_scene.xml"
JOINTS = tuple(f"{j}_{i}" for i in range(1, 6) for j in ("yaw", "pitch", "knee"))
WALK_POSE = np.array([0.0, 0.3, 1.27] * 5)
ROLL_POSE = np.zeros(15)
SUPPORT_YAW = math.radians(36.0)
XL330_KT, XL330_R, SUPPLY_V, TORQUE_LIMIT = 0.3706, 3.452, 5.0, 0.52     # unistar_rl/robot.py
PWM_FULL = 885                                                         # Present PWM 100%
KP_PER_P = 1.0 / 256 * (4096 / (2 * math.pi)) / 885 * SUPPLY_V      # robot.py XL330_KP_VOLT / P
NATIVE_DCMOTOR = int(mujoco.__version__.split(".")[0]) < 4


def load_model(xml: Path | str) -> mujoco.MjModel:
  """3.x: XML 그대로 / 4.x: dcmotor -> motor (토크는 파이썬 DC 모터 식으로).
  둘 다 imu site에 가속도계 센서를 하나 더한다 (동역학 영향 없음, 실기 myAHRS+ 가속도 = 비력, 안전층 IMU 검사용)."""
  xml = Path(xml)
  text = xml.read_text()
  text = re.sub(r'meshdir="([^"]+)"', lambda m: f'meshdir="{(xml.parent / m.group(1)).resolve()}"', text, count=1)
  text, n = re.subn(r"<sensor>", '<sensor>\n    <accelerometer site="robot/imu" name="robot/imu_acc"/>', text, count=1)
  if n != 1:
    raise RuntimeError("장면에 <sensor> 칸이 없음")
  if not NATIVE_DCMOTOR:
    text, n = re.subn(r'<general name="([^"]+)" joint="([^"]+)"[^>]*gaintype="dcmotor"[^>]*/>',
                      r'<motor name="\1" joint="\2"/>', text)
    if n != 15:
      raise RuntimeError(f"dcmotor 액추에이터 {n}개만 바꿈 (15개여야 함)")
  return mujoco.MjModel.from_xml_string(text)


def quat_conj(q: np.ndarray) -> np.ndarray:
  return np.array([q[0], -q[1], -q[2], -q[3]])


def biped_pose(k: int) -> np.ndarray:
  p = WALK_POSE.copy()
  a, b = k, (k + 1) % 5
  p[3 * a:3 * a + 3] = [SUPPORT_YAW, 0.0, 0.0]
  p[3 * b:3 * b + 3] = [-SUPPORT_YAW, 0.0, 0.0]
  return p


def biped_quat(k: int) -> np.ndarray:
  """쌍 k로 선 몸통 쿼터니언 (stance.py biped_quat과 같음): d_k -> 아래, 윗면(+z_b) -> +x."""
  d = np.array([math.cos(math.radians(72 * (k + 1))), math.sin(math.radians(72 * (k + 1))), 0.0])
  zb = np.array([0.0, 0.0, 1.0])
  body = np.column_stack([d, zb, np.cross(zb, d)])
  world = np.column_stack([[0, 0, -1.0], [1.0, 0, 0], [0, 1.0, 0]])
  q = np.zeros(4)
  mujoco.mju_mat2Quat(q, (world @ body.T).reshape(-1))
  return q


def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
  out = np.zeros(4)
  mujoco.mju_mulQuat(out, a, b)
  return out


class MujocoBackend(RobotBackend):
  realtime = False      # 루프는 벽시계로 박자를 맞추지 않는다 (advance()가 시뮬레이션 시간을 20 ms 진행)

  def __init__(self, xml: Path | str = SCENE_XML, start: str = "prone", pair: int | None = None,
               yaw: float | None = None, delay_ms: tuple[float, float] = (10.0, 30.0), delay_hold: float = 0.9,
               encoder_bias: float = 0.0, seed: int = 0, viewer: bool = False, wall_clock: bool = False,
               decimation: int = 4, vel_delay_steps: int = 4, grav_delay_steps: int = 0,
               imu_error: str | None = None, limp_s: float = 1.5, delay_reset_zero: bool = False):
    """vel_delay_steps / grav_delay_steps: 관절 속도 / IMU 중력·자이로를 이만큼 이전 물리 스텝(5 ms) 값으로 읽는다
    (센서 물리 지연 흉내. 관절 속도 기본 4 = 20 ms = 학습 관측 지연 1 정책 스텝, 중력 기본 0 = 학습 범위 0~20 ms 안).
    delay_ms / delay_hold: 명령 지연 범위 [ms]와 물리 스텝마다 지난 지연을 유지할 확률 (학습 10~30 ms, 0.9).
    delay_reset_zero: reset() 때 명령 지연 0에서 시작 (학습 DelayBuffer 리셋과 같음, 기본 끔 = 실기처럼 처음부터 2~6).
    imu_error: None / "conjugate" (IMU 쿼터니언 규약을 거꾸로 설정한 실수 흉내: 중력만 틀리고 가속도계는 참값)
    start: prone / biped / roll (학습 시작처럼 조금 위에서 떨어뜨림), roll_ground (ROLL_POSE로 땅에 선 채 정지,
           실기에서 사람이 세워 잡은 상태), limp_walk / limp_spread (토크 끈 채 limp_s 동안 주저앉힌 뒤 시작:
           전원 켠 직후, WALK_POSE / 다리 편 자세 (0, 0, 0.3) x 5에서)"""
    self.model = load_model(xml)
    self.data = mujoco.MjData(self.model)
    m = self.model
    self.rng = np.random.default_rng(seed)
    self.start, self.pair, self.yaw = start, pair, yaw
    self.decimation = decimation
    self.dt = m.opt.timestep
    self.wall_clock = wall_clock                    # 뷰어용: 시뮬레이션 시간을 벽시계에 맞춤
    jid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"robot/{n}") for n in JOINTS]
    self.qadr = np.array([m.jnt_qposadr[j] for j in jid])
    self.vadr = np.array([m.jnt_dofadr[j] for j in jid])
    self.act = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, f"robot/{n}") for n in JOINTS])
    root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, "robot/root")
    self.root_q, self.root_v = m.jnt_qposadr[root], m.jnt_dofadr[root]
    self.base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "robot/base_link")
    sid = lambda n: m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, n)]  # noqa: E731
    self.gyro_adr = sid("robot/imu_ang_vel")
    self.acc_adr = sid("robot/imu_acc")
    self.imu_error = imu_error
    self.limp_s = float(limp_s)
    self.linvel_adr = sid("robot/imu_lin_vel")
    self.contact_adr = np.array([[sid(f"feet_contact_foot_{i}_{k}_collision_found") for k in range(5)]
                                 for i in range(1, 6)])
    self.jnt_range = np.array([m.jnt_range[j] for j in jid])
    if NATIVE_DCMOTOR:
      # dcmotor kp 칸: 내보낸 kp(P 1000)와 같은 값을 가진 gainprm 칸
      g0 = m.actuator_gainprm[self.act[0]]
      self.kp_col = int(np.argmin(np.abs(g0 - 1000 * KP_PER_P)))
      if abs(g0[self.kp_col] - 1000 * KP_PER_P) > 1e-3:
        raise RuntimeError(f"dcmotor kp 칸을 찾지 못함: gainprm={g0}")
    self.kp = 0.0                                   # 지금 kp [V/rad] (토크 끔 = 0)
    lo, hi = delay_ms
    self.lag = (int(round(lo / (self.dt * 1e3))), int(round(hi / (self.dt * 1e3))))
    self.delay_hold = float(delay_hold)
    self.delay_reset_zero = bool(delay_reset_zero)
    self._lag_now = int(self.rng.integers(self.lag[0], self.lag[1] + 1))
    self._q_last: tuple[float, np.ndarray] | None = None      # (시각, 엔코더 각) 위치 차분 속도용
    self._tgt_applied = WALK_POSE.copy()            # 지금 서보에 걸린 (지연된) 목표, 실제 관절 좌표
    self.bias = self.rng.uniform(-encoder_bias, encoder_bias, 15) if encoder_bias > 0 else np.zeros(15)
    self._goal = WALK_POSE.copy()
    self._buf: deque = deque(maxlen=self.lag[1] + 1)
    self.vel_delay, self.grav_delay = int(vel_delay_steps), int(grav_delay_steps)
    self._sens: deque = deque(maxlen=max(self.vel_delay, self.grav_delay) + 1)   # (관절 속도, 루트 쿼터니언, 자이로)
    self._torque = False
    self._p = 1000
    self.viewer = None
    self._want_viewer = viewer
    self._t_wall = None

  # -- 시작 자세
  def reset(self, start: str | None = None) -> None:
    m, d = self.model, self.data
    start = start or self.start
    mujoco.mj_resetData(m, d)
    yaw = self.rng.uniform(-math.pi, math.pi) if self.yaw is None else self.yaw
    q_yaw = np.array([math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)])
    k = int(self.rng.integers(5)) if self.pair is None else self.pair
    if start == "prone":            # 5족 엎드림 (walk·posture 학습 시작과 같게 조금 위에서 떨어뜨림)
      pos, quat, qj = [0, 0, 0.10], q_yaw, WALK_POSE
    elif start == "biped":          # 2족 기본 자세, 0.23 m에서 떨어뜨림 (biped 학습 시작 절반)
      pos, quat, qj = [0, 0, 0.23], quat_mul(q_yaw, biped_quat(k)), biped_pose(k)
    elif start == "roll":           # 원판을 세운 ROLL_POSE, 0.23 m에서 (roll 학습 시작)
      pos, quat, qj = [0, 0, 0.23], quat_mul(q_yaw, biped_quat(k)), ROLL_POSE
    elif start == "roll_ground":    # ROLL_POSE로 땅에 선 채 (FK 높이 + 1.5 mm, 속도 0): 실기 HOLD(roll) 진입
      from unistar_runtime.transitions import body_height
      quat, qj = quat_mul(q_yaw, biped_quat(k)), ROLL_POSE
      pos = [0, 0, body_height(projected_gravity(quat), qj)[0] + 0.0015]
    elif start in ("limp_walk", "limp_spread"):     # 토크 끈 채 주저앉힘 (아래에서 limp_s 진행)
      qj = WALK_POSE if start == "limp_walk" else np.array([0.0, 0.0, 0.3] * 5)
      pos, quat = [0, 0, 0.06], q_yaw
    else:
      raise ValueError(f"알 수 없는 시작 자세 {start}")
    d.qpos[self.root_q:self.root_q + 3] = pos
    d.qpos[self.root_q + 3:self.root_q + 7] = quat
    d.qpos[self.qadr] = qj
    d.ctrl[self.act] = qj if NATIVE_DCMOTOR else 0.0
    mujoco.mj_forward(m, d)
    self._goal = np.asarray(qj, dtype=np.float64) + self.bias
    self._tgt_applied = np.asarray(qj, dtype=np.float64).copy()
    self._lag_now = 0 if self.delay_reset_zero else int(self.rng.integers(self.lag[0], self.lag[1] + 1))
    self._buf.clear()
    self._sens.clear()
    self._q_last = None
    self._record_sensors()
    self.set_torque(False)
    if start.startswith("limp"):    # 전원 켠 직후처럼: 토크 끈 채 주저앉는다 (시뮬레이션 시간 limp_s 진행)
      for _ in range(int(round(self.limp_s / (self.dt * self.decimation)))):
        self._goal = d.qpos[self.qadr] + self.bias
        self.advance()

  # -- RobotBackend
  def open(self) -> None:
    self.reset()
    if self._want_viewer and self.viewer is None:
      import mujoco.viewer
      self.viewer = mujoco.viewer.launch_passive(self.model, self.data)

  def _record_sensors(self) -> None:
    d = self.data
    self._sens.append((d.qvel[self.vadr].copy(), d.qpos[self.root_q + 3:self.root_q + 7].copy(),
                       d.sensordata[self.gyro_adr:self.gyro_adr + 3].copy()))

  def _delayed(self, lag: int):
    return self._sens[max(len(self._sens) - 1 - lag, 0)]

  def read(self) -> SensorState:
    d = self.data
    if not self._sens:
      self._record_sensors()
    quat_now = d.qpos[self.root_q + 3:self.root_q + 7].copy()
    _, quat, gyro = self._delayed(self.grav_delay)
    joint_vel = self._delayed(self.vel_delay)[0]
    g_b = projected_gravity(quat_conj(quat) if self.imu_error == "conjugate" else quat)
    acc = d.sensordata[self.acc_adr:self.acc_adr + 3].copy()      # 비력 (정지 시 +9.81 위쪽), imu site = 몸통 좌표
    tau = d.actuator_force[self.act].copy()
    contact = d.sensordata[self.contact_adr] > 0
    q_true, qd_true = d.qpos[self.qadr].copy(), d.qvel[self.vadr].copy()
    v_motor = np.clip(self.kp * (self._tgt_applied - q_true), -SUPPLY_V, SUPPLY_V)
    pwm = np.round(v_motor / SUPPLY_V * PWM_FULL)                 # Present PWM (정수, 입력 전압 = 전원 5 V)
    tau_em = XL330_KT / XL330_R * (v_motor - XL330_KT * qd_true)  # 자르기 전 전자기 토크 (gait.py motor_em_torque)
    q_enc = d.qpos[self.qadr] + self.bias
    t_now = float(d.time)
    dq_fd = None
    if self._q_last is not None and t_now > self._q_last[0]:
      dq_fd = (q_enc - self._q_last[1]) / (t_now - self._q_last[0])
    self._q_last = (t_now, q_enc.copy())
    return SensorState(
      t=t_now,
      joint_pos=q_enc,
      joint_vel=joint_vel.copy(),
      joint_vel_fd=dq_fd,
      gravity_b=g_b,
      gyro_b=gyro.copy(),
      quat_wxyz=quat_now if self.grav_delay == 0 else quat,
      accel_b=acc,
      current=tau / XL330_KT, pwm=pwm,
      temperature=np.full(15, 35.0), voltage=np.full(15, SUPPLY_V), hw_error=np.zeros(15, dtype=np.int64),
      truth={
        "base_pos": d.qpos[self.root_q:self.root_q + 3].copy(),
        "base_lin_vel_w": d.qvel[self.root_v:self.root_v + 3].copy(),
        "base_lin_vel_b": d.xmat[self.base].reshape(3, 3).T @ d.qvel[self.root_v:self.root_v + 3],
        "body_z_w": d.xmat[self.base].reshape(3, 3)[:, 2].copy(),
        "imu_lin_vel_b": d.sensordata[self.linvel_adr:self.linvel_adr + 3].copy(),
        "base_ang_vel_b": d.qvel[self.root_v + 3:self.root_v + 6].copy(),
        "foot_contact": contact.any(-1),
        "torque": tau,
        "torque_em": tau_em,
        "q_true": q_true,
        "torque_on": float(self._torque),
        "p_reg": float(self._p),
      })

  def write_goal(self, q: np.ndarray) -> bool:
    self._goal = np.asarray(q, dtype=np.float64).copy()
    return True

  def set_p_gain(self, p: int) -> bool:
    self._p = int(p)
    self._apply_kp()
    return True

  def set_torque(self, on: bool) -> bool:
    self._torque = bool(on)
    self._apply_kp()
    return True

  def _apply_kp(self) -> None:
    # 토크 끔 = 전압 0 (역기전력 제동은 남음). 켬 = P 레지스터 값에 해당하는 kp [V/rad]
    self.kp = (self._p * KP_PER_P) if self._torque else 0.0
    if NATIVE_DCMOTOR:
      self.model.actuator_gainprm[self.act, self.kp_col] = self.kp

  def advance(self) -> None:
    """정책 한 스텝(20 ms) = 물리 4스텝. 물리 스텝마다 확률 1 - delay_hold로 명령 지연을 새로 뽑는다 (학습 DelayBuffer)."""
    m, d = self.model, self.data
    target = self._goal - self.bias                 # 서보는 엔코더 좌표로 맞춘다 -> 실제 각 = goal - b
    for _ in range(self.decimation):
      if not self._buf:
        self._buf.extend([target] * self._buf.maxlen)
      self._buf.append(target)
      if self.rng.uniform() >= self.delay_hold:
        self._lag_now = int(self.rng.integers(self.lag[0], self.lag[1] + 1))
      tgt = self._buf[-1 - self._lag_now]
      self._tgt_applied = np.asarray(tgt, dtype=np.float64)
      if NATIVE_DCMOTOR:
        d.ctrl[self.act] = tgt
      else:                                         # MuJoCo 4.x: 같은 DC 모터 식을 파이썬에서
        v = np.clip(self.kp * (tgt - d.qpos[self.qadr]), -SUPPLY_V, SUPPLY_V)
        d.ctrl[self.act] = np.clip(XL330_KT / XL330_R * (v - XL330_KT * d.qvel[self.vadr]), -TORQUE_LIMIT, TORQUE_LIMIT)
      mujoco.mj_step(m, d)
      self._record_sensors()
    if self.viewer is not None:
      self.viewer.sync()
    if self.wall_clock:                             # 벽시계 속도로
      now = time.perf_counter()
      if self._t_wall is None:
        self._t_wall = now - d.time
      wait = self._t_wall + d.time - now
      if wait > 0:
        time.sleep(wait)

  def close(self) -> None:
    if self.viewer is not None:
      self.viewer.close()
      self.viewer = None
