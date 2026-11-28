# unistar 실기 배포 사양 (4개 정책)

작성 2026-11-28, 같은 날 재학습 체크포인트로 갱신 (관절 목표 자르기·관측 지연·명령 지연 10~30 ms·전원 DR·PWM 읽기·부하 감시·서보 위치 한계),
같은 날 검토 반영 (커리큘럼 시점 명령 범위·provisional 자동 판정·실기 운영점 sim2sim·biped 지연 상한 측정·리셋 직후 지연 과도 구간·
서보 리셋 감지·멈춤 고장·레지스터 고정 추가·전압 판정 완화·로그 디스크 청크).
학습 코드·체크포인트·mjlab/rsl_rl 내부 코드에서 직접 뽑은 값이다.
줄 번호는 이 문서를 쓴 시점의 파일 기준이다 (`unistar_rl/`은 다른 작업이 계속 고치고 있으므로 줄이 바뀔 수 있다).
mjlab·rsl_rl 경로는 `~/miniconda3/envs/mjlab/lib/python3.12/site-packages/` 아래 상대 경로로 적는다.

## 0. 범위·근거·검증

| 정책 | 과제 | 체크포인트 (deploy/models/<mode>.json `checkpoint`) | 상태 |
|---|---|---|---|
| walk | Unistar-Walk-Rough | `logs/rsl_rl/unistar_walk_rough/2026-11-28_11-10-58/model_14996.pt` | 학습 끝 |
| roll | Unistar-Roll-Flat | `logs/rsl_rl/unistar_roll/2026-11-28_13-05-52/model_24800.pt` | **PROVISIONAL** (학습 중, 마지막 model_25594, roll_progress 1.00) |
| biped | Unistar-Biped-Flat | `logs/rsl_rl/unistar_biped/2026-11-28_12-53-39/model_28200.pt` | **PROVISIONAL** (학습 중, 마지막 model_28995, biped_progress 0.88 = 걷기 명령 끝, 외란 단계) |
| posture | Unistar-Posture-Flat | `logs/rsl_rl/unistar_posture/2026-11-28_11-11-12/model_11497.pt` | 학습 끝 |

- 학습 시작 시 설정 덤프는 같은 폴더 `params/env.yaml`, `params/agent.yaml`. PROVISIONAL은 json `provisional: true`로 표시되며
  계산 경로·인터페이스 시험에만 쓴다 (넘어짐·속도 같은 품질 판정 금지). **provisional은 학습 상태로 정한다** (`export_policies.training_state`):
  실행 폴더에 최근 600 s 안에 쓰인 파일(events·model)이 있고 마지막 모델 `model_{시작 + max_iterations - 1}.pt`(agent.yaml)가 아직 없으면
  학습 중. json `training_state`에 근거를 남긴다. 학습이 끝나면 `export_policies.py --policies roll biped --skip-scene`으로 다시 내보내면
  자동으로 `provisional: false` (사람이 고른 중간 체크포인트를 최종으로 쓰려면 `--checkpoint mode=경로 --final`).
  sim2sim 판정(tests d)은 정책별로 provisional을 따른다: standup의 넘겨주기 전 구간(posture)은 biped가 provisional이어도 판정한다.
- 이전 배포 체크포인트(관절 목표 자르기·관측 지연 없이 학습: walk 2026-11-27_19-18-29/model_11997, roll 2026-11-28_00-58-32/model_22595,
  biped 2026-11-28_04-09-57/model_25996, posture 2026-11-28_04-12-56/model_9498)는 `models/old_<mode>.npz/json`으로 남겼다.
  새 설정(아래)에서는 예전 biped가 넘겨받은 뒤 100% 넘어진다 (학습 쪽 확인) — 런타임 문제가 아니다.
- **재학습에서 바뀐 것** (`unistar_rl/robot.py`, `walk_env_cfg.py`, `mdp/posture.py`; 네 정책 env.yaml에서 확인):
  관절 목표 자르기 `JOINT_TARGET_CLIP` (6.3), 관측 지연 (중력 0~1, 관절 속도 1 정책 스텝, 3.3), 명령 지연 2~6 물리 스텝·유지 확률 0.9 (2장),
  서보 게인·전원 DR `servo_supply_gain` (kp x U(0.8, 1.2), 전원 x U(0.92, 1.02), 7.1), 보상 `torque_excess`·`motor_over_limit`
  (자르기 전 모터 토크 `gait.py motor_em_torque`)·`stand_still_yaw`(walk). 관측·행동 공간과 명령 범위(walk·posture·roll env.yaml)는 그대로다.

- 네 정책은 따로 쓴다 (합치지 않는다). 관측·행동 공간은 넷 다 같다 (85차원 x 30프레임 -> 15).
- 근거 우선순위: (1) 각 실행의 `params/env.yaml` (학습에 실제로 쓴 설정, 커리큘럼 첫 적용 뒤 값),
  (2) 체크포인트 안의 정규화 통계(인코딩이 맞는지 교차 확인), (3) 텐서보드의 **체크포인트 iteration 이하 마지막 값**
  (커리큘럼 상태: 학습이 그 뒤에 더 진행된 값은 그 체크포인트가 본 분포가 아니다),
  (4) 현재 소스 코드. 네 실행의 관측·행동 설정은 env.yaml끼리 비교해 추정기 정답값·행동 클래스 말고는 같음을 확인했다.
- 주의: 학습 당시 코드 사본은 남아 있지 않다 (`logs/.../git/` 비어 있음). 정규화 통계와 아래 검증이 관측 인코딩을 뒷받침한다.
- **검증**: `deploy/tools/check_spec_against_sim.py`가 이 문서의 식(관측 프레임, 위상 시계, 지지 쌍, 30프레임 이력,
  정규화, 추정기, MLP, 관절 목표 혼합 + 자르기)을 numpy로 따로 구현해 mjlab 시뮬레이션과 비교한다 (play 설정, 잡음 없음).
  기본은 env 관측 지연을 끄고 지연 없는 식과 비교, `--model-vel-delay`면 관절 속도 1 스텝 지연을 env에 켜고 numpy도 같게 (3.3).
  결과 (4 env, 리셋 전까지 최대 150 스텝):

  | 정책 | 관측 지연 끔: 관측 / 행동 / 관절 목표 | 관절 속도 지연 모델링: 관측 / 행동 / 관절 목표 |
  |---|---|---|
  | walk | 6.8e-6 / 3.6e-6 / 1.4e-7 (150) | 1.2e-5 / 7.4e-6 / 9.1e-8 (150) |
  | roll (PROVISIONAL it 24800) | 1.1e-5 / 4.3e-6 / 8.8e-7 (150) | 1.0e-5 / 5.3e-6 / 8.9e-7 (150) |
  | biped (PROVISIONAL it 28200) | 7.5e-6 / 2.1e-5 / 2.8e-7 (91, 리셋으로 끝) | 4.1e-6 / 6.8e-6 / 2.5e-7 (54, 리셋으로 끝) |
  | posture | 1.4e-7 / 3.3e-6 / 2.2e-7 (51) | 1.0e-7 / 4.8e-6 / 2.5e-7 (50) |

  (오차는 float32 반올림 수준. 런타임 코드 자체의 비교는 `deploy/tests/` b·c, README 8장.)

---

## 1. 로봇·관절·좌표계 (공통)

### 1.1 관절 순서 (행동·관측 15차원 모두 같은 순서)

MuJoCo 모델 관절 순서 = `index = 3*(다리-1) + {0: yaw, 1: pitch, 2: knee}`:
`yaw_1, pitch_1, knee_1, yaw_2, pitch_2, knee_2, ..., yaw_5, pitch_5, knee_5`
(`JointPositionActionCfg(actuator_names=(".*",))`, `unistar_rl/walk_env_cfg.py:200-203`; 모델에서 확인).
`WALK_POSE` 등 모든 자세 상수도 이 순서다 (`unistar_rl/mdp/stance.py:24`).

### 1.2 몸통 좌표계 (base_link)

- +z_b = 윗면(덮개) 법선. 5족으로 서 있으면 몸통 기준 중력 g_b = (0, 0, -1).
- 다리 i(1~5)의 방향 각 ψ_i = 36° + 72°(i-1) = 36, 108, 180, 252, 324° (반시계, 위에서 볼 때).
  +x_b는 다리 1과 5 사이(0°), +y_b는 90° 방향.
- IMU 자리: base_link 원점 아래 10.5 mm, 회전 없음 (`unistar_rl/robot.py:167`). 학습 관측의 중력은 IMU site가 아니라
  루트 바디 자세에서 계산한다 (`mjlab/envs/mdp/observations.py:38-43`, `mjlab/entity/data.py:603-605`).
  실기에서는 myAHRS+의 장착 회전을 보정해 base_link 자세로 바꿔야 한다 (9.1).

### 1.3 기구학 (FK, numpy로 구현 가능. MuJoCo와 비교해 1e-7 이내 일치 확인)

```
R_hip_i  = Rz(ψ_i) · Rz(q_yaw)            p_hip_i  = 0.074 · (cos ψ_i, sin ψ_i, 0)
R_thigh  = R_hip · Ry(q_pitch)            p_thigh  = p_hip + R_hip · (0.037, 0, 0)
R_shin   = R_thigh · Ry(q_knee)           p_knee   = p_thigh + R_thigh · (0.044, 0, 0)
발바닥 중심 = p_knee + R_shin · (0.072, 0, 0)          (모두 몸통 좌표)
발 패드(정강이 좌표, 반지름): (0.068, 0, 0, r 0.004), (0.0679, ±0.0198, ±0.0198, r 0.003)  (robot.py:98-99)
발바닥 바깥 법선 = R_shin · e_x  (정강이 방향. foot site의 z축, robot.py:173-175)
```
- yaw 축 +z (위에서 반시계 +), pitch·knee 축 +y_hip(접선 방향). **pitch·knee 양수 = 다리를 아래로**.
- 관절 0 = 다리가 몸통 평면에서 방사 방향으로 곧게 뻗음.
- 확인값: WALK_POSE에서 발바닥 높이 -0.0850 m (몸통 높이 0.084~0.085), 2족 자세(BIPED_POSES)로 서면 몸통 높이 0.2129 m,
  ROLL_POSE(전부 0)로 두 다리에 서면 0.1950 m.

### 1.4 기본 자세 상수 (`unistar_rl/mdp/stance.py:24-41`, `unistar_rl/robot.py:79-86`)

- `WALK_POSE` (= 관측·행동의 기준 default_joint_pos) = (yaw 0, pitch 0.3, knee 1.27) x 5. 정강이가 수직.
- `BIPED_POSES[k]` (지지 쌍 k = 다리 k+1, k+2 (5 다음은 1)): WALK_POSE에서 앞 번호 다리 = (+0.6283, 0, 0),
  뒷 번호 다리 = (-0.6283, 0, 0) (yaw ±36°, 곧게 편 두 다리가 나란히 수직). `stance.py:32-41`
- `ROLL_POSE` = 전부 0 (바퀴살). `stance.py:29`
- 지지 쌍 방향 `PAIR_DIRS[k] = (cos 72°(k+1), sin 72°(k+1), 0)` = 그 쌍으로 섰을 때의 g_b. `stance.py:20-22`
  k=0: 다리 1·2 (72°), 1: 2·3 (144°), 2: 3·4 (216°), 3: 4·5 (288°), 4: 5·1 (0°).

### 1.5 관절 한계 (URDF, MuJoCo가 하드 제약으로 씀)와 관절 목표 범위

| 관절 | 하한 [rad] | 상한 [rad] | 소프트 한계 (x0.95, 보상·리셋용) | **관절 목표 범위 JOINT_TARGET_CLIP** (6.3, 서보 Min/Max Position Limit) |
|---|---|---|---|---|
| yaw | -1.29154 | +1.29154 | ±1.22696 | ±1.24 |
| pitch | -1.91986 | +2.09440 | [-1.81950, 1.99404] | [-1.87, 2.04] |
| knee | -1.74533 | +1.74533 | ±1.65806 | ±1.69 |

(`soft_joint_pos_limit_factor=0.95`, `robot.py`. 목표 범위는 URDF 한계에서 0.05 rad 안쪽, `robot.py JOINT_TARGET_CLIP`)

---

## 2. 타이밍·실행 순서 (공통)

- 물리 dt 0.005 s, decimation 4 -> **정책 50 Hz, step_dt 0.02 s** (`walk_env_cfg.py:414-417`; 네 env.yaml 모두 `decimation: 4`).
- 관절 목표는 한 정책 스텝(20 ms) 동안 고정(ZOH)하고 물리 4스텝에 같은 값을 쓴다 (`mjlab/envs/manager_based_rl_env.py:435-444`).
- **행동(명령) 지연 DR**: 물리 스텝 단위 2~6 (10~30 ms), 물리 스텝마다 확률 0.9로 지난 지연을 유지하고 아니면 다시 뽑음
  (`robot.py XL330_ACTUATOR_CFG delay_min_lag=2, delay_max_lag=6, delay_hold_prob=0.9`, `mjlab/utils/buffers/delay_buffer.py`).
  -> 실기에서 **센서 읽기 시각부터 Goal Position이 서보에 반영되기까지 약 10~30 ms 안**이어야 한다 (런타임은 명령 지연을 넣지 않는다:
  물리 지연). json `servo.command_delay`에 기록. 실측: `hw_check.py cmd_delay <관절>` (빠른 읽기 -> 추론 -> Goal 계단 Sync Write 뒤
  Present PWM 반응 시작까지, 센서 표본 기준 전체 지연을 이 범위와 비교).
- **리셋 직후 지연 과도 구간** (mjlab `DelayBuffer.reset`: `delay_buffer.py:208` `_current_lags[idx] = 0`, 그 뒤 `_sample_lags`는
  확률 1 - hold로만 [min, max]에서 다시 뽑는다, :327): 리셋 뒤 명령 지연은 0에서 시작해 물리 스텝마다 확률 0.1로만 2~6이 된다 →
  리셋 뒤 물리 스텝 0/4/8/12/20(정책 스텝 0~5)에서 지연 < 2인 비율 0.90/0.58/0.38/0.25/0.12 (검토 측정, 4096 env).
  즉 학습은 **에피소드 첫 약 3 정책 스텝 동안 명령 지연 0~10 ms**를 주로 봤다. 실기는 처음부터 물리 지연이 있으므로 활성화 직후가
  학습보다 어렵다 (sim2sim 백엔드도 기본은 처음부터 2~6. `--delay-reset-zero`가 학습 리셋을 흉내 낸다).
  posture 에피소드는 stood_up(약 54 스텝)으로 끝나므로 일어서기 대부분이 이 구간 근처에서 학습됐다.
- **관측 지연**: 중력 0~1 정책 스텝, 관절 속도 1 정책 스텝 (3.3, 네 정책 env.yaml 모두 같음: posture·biped·roll은 walk 관측 설정을
  이어받는다). 런타임은 흉내 내지 않는다 (관절 속도만 선택 패딩).
- 정책 출력(행동) 자르기 없음: `agent.yaml clip_actions: null` -> `RslRlVecEnvWrapper`가 자르지 않는다 (`mjlab/rl/vecenv_wrapper.py`).
  **관절 목표는 자른다** (6.3: walk `JointPositionAction.clip`, 모드 정책 `target_clip`).
- 시뮬레이션 한 스텝의 순서 (`manager_based_rl_env.py:434-491`):
  1. a_t = π(o_t) → 행동 버퍼 이동 (`action_manager.py:166-169`) → 관절 목표 계산(5장)
  2. 물리 4스텝
  3. 명령 갱신: twist 재샘플링/heading → behavior 재샘플링 → twist를 보행 패턴 상한으로 자름 → standing 판정 → **위상 진행** → 지지 쌍 갱신 (`gait.py:254-304`)
  4. 관측 o_{t+1} 계산 → 이력에 추가
- 실기 루프 (같은 순서가 되게):
  0. 신호(SIGINT·SIGTERM·SIGHUP) 깃발 확인 → 있으면 e-stop, 토크 끔 확인 후 종료 (신호 처리기는 깃발만 세운다, 10.4-10)
  1. 서보 빠른 읽기 124~135 (PWM·전류·속도·위치, Fast Sync Read 또는 Sync Read, 10.3) → **바로 뒤** IMU 최신 값(쿼터니언·자이로·가속도) = 같은 시점 표본
  2. 안전 검사 (10.4)
  3. 조종 명령 갱신·범위 제한(7장) → still 판정 → 위상 진행(활성화 직후 첫 스텝은 제외) → 지지 쌍 갱신
  4. 프레임 만들기 (a_t = 직전에 보낸 행동, a_{t-1} = 그 전 행동) → 이력에 넣기
  5. 추론 → (모드 정책이면 δ 갱신) → 관절 목표 → 학습 범위로 자르기 (6.3) → 안전층 자르기 → Sync Write (tick도 서보 위치 한계로)
  6. 행동 버퍼 이동: a_{t-1} ← a_t, a_t ← a
  7. 정비(housekeeping): 느린 레지스터 한 묶음 (전압·온도 / Torque Enable~Hardware Error / Bus Watchdog, 10루프마다 돌아가며) —
     쓰기 **뒤** 남는 시간에 읽어 다음 루프 안전 검사에 쓴다 (관측 나이·명령 지연에 들어가지 않게)
  8. 20 ms 주기 맞추기

---

## 3. Actor 관측 (네 정책 공통)

### 3.1 한 프레임 = 85차원 (항목 순서 고정, `walk_env_cfg.py:152-165`)

| # | 항목 | 차원 | 식 (실기 계산) | 학습 잡음 (균등, 학습 때만) |
|---|---|---|---|---|
| 1 | projected_gravity | 3 | g_b = R_wbᵀ (0, 0, -1), R_wb = base_link 자세 (`observations.py:38-43`, `data.py:603-605`). 학습은 0~1 스텝 지연 (3.3) | ±0.03 |
| 2 | joint_pos | 15 | q_enc - WALK_POSE (`joint_pos_rel(biased=True)`, `observations.py:51-61`, `data.py:388-390`) | ±0.01 |
| 3 | joint_vel | 15 | q̇ - 0 (`joint_vel_rel`, default_joint_vel = 0, `observations.py:64-72`) [rad/s]. 학습은 1 정책 스텝 늦은 값 (3.3) | ±0.3 |
| 4 | actions | 15 | a_t: 직전 스텝 정책 출력 **원값**(scale·offset·δ 적용 전, 자르기 전) (`observations.py:80-83`, `action_manager.py:113-117`) | 없음 |
| 5 | prev_actions | 15 | a_{t-1}: 그 전 스텝 원값 (`gait.py:635-637`, `action_manager.py:119-123`) | 없음 |
| 6 | twist | 3 | (vx, vy, wz) 명령, 보행 패턴 상한으로 자른 값 (4.1) | 없음 |
| 7 | behavior | 9 | [walk, biped, roll one-hot, f [Hz], duty, swing_h [m], body_h [m], pitch [rad], roll [rad]] (4.2) | 없음 |
| 8 | clock | 10 | [sin 2πφ_1..5, cos 2πφ_1..5] x (still이면 0) (4.3) | 없음 |

- 잡음은 `enable_corruption=True`일 때만 (학습). play·실기에서는 넣지 않는다 (`walk_env_cfg.py:183`, `observation_manager.py:459-460`).
- 처리 순서: 계산 → 잡음 → (clip·scale 없음) → 지연 (3.3) → 이력 (`observation_manager.py compute_group`).
  잡음은 프레임마다 그때 한 번 뽑혀 이력에 그대로 남는다.
- **엔코더 편향 DR의 뜻**: 시뮬레이션에서 관측은 q_true + b, 서보에 주는 목표는 처리값 - b
  (`mjlab/envs/mdp/actions/actions.py:221-224`), b ~ U(±0.02 rad) 관절마다 고정 (`walk_env_cfg.py:264-266`, `mjlab/envs/mdp/dr/joint.py:209-241`).
  즉 "서보 엔코더 좌표에서 읽고 같은 좌표로 목표를 쓴다" = 실기와 같은 구조이고, b는 혼 조립·영점 보정 오차다.
  **실기 영점 보정 오차는 관절마다 ±0.02 rad(±1.15°, ±13 tick) 안**이어야 학습 범위다.

### 3.2 이력 30프레임 (`walk_env_cfg.py:183` `history_length=30`)

- 그룹 단위 history_length가 모든 항목에 적용되고 평탄화된다 (`observation_manager.py:461-463`, `380-381`).
- 배치: **항목 우선(term-major), 각 항목 안에서 오래된 것 -> 최신 순** (`circular_buffer.py:161-175`, `observation_manager.py:400-403`):
  ```
  obs[2550] = [ g(t-29) … g(t) | q(t-29) … q(t) | dq(t-29) … dq(t) | a(t-29) … a(t) | a_prev(t-29) … a_prev(t)
                | twist(t-29) … twist(t) | beh(t-29) … beh(t) | clock(t-29) … clock(t) ]
  오프셋: g 0, q 90, dq 540, a 990, a_prev 1440, twist 1890, beh 1980, clock 2250 (각 항목 30 x 차원)
  ```
- **리셋 때 채우기**: 리셋된 env의 버퍼를 0으로 비우고(`circular_buffer.py:177-188`), 리셋 직후 첫 프레임을 30칸 모두에 복사한다
  (`circular_buffer.py:190-209`, `211-238`; `manager_based_rl_env.py:376-382`, 자동 리셋은 `484-491`).
  이 첫 프레임의 a_t, a_{t-1}은 0이다 (행동 관리자가 먼저 0으로 리셋, `manager_based_rl_env.py:593-597`, `action_manager.py:140-150`).

### 3.3 관측 지연 (학습)과 런타임 (2026-11-28 재학습, json `obs.train_delays`)

| 항목 | 학습 지연 [정책 스텝 = 20 ms] | 다시 뽑는 주기 | 런타임 |
|---|---|---|---|
| projected_gravity | 0~1 균등 | 64 스텝마다 (env마다 위상 다름) | 흉내 내지 않음 (IMU·AHRS 물리 지연) |
| joint_vel | 1 고정 | - | 기본 흉내 내지 않음. `runtime.yaml obs.joint_vel_pad_steps` 0 / 1 / auto |
| 나머지 | 0 | - | - |

- mjlab 규칙 (`delay_buffer.py`, `circular_buffer.py`, `observation_manager.py`): 리셋 때 지연 버퍼를 비우고 리셋 직후 프레임으로 채운다
  → **리셋(정책 활성화) 직후 프레임은 지연 없는 지금 값**, 그다음 스텝부터 lag 스텝 전 값 (쌓인 값이 모자라면 가장 오래된 값).
  지연 단위는 관측 계산마다 한 칸 = 정책 스텝 (물리 스텝 아님).
- **리셋 직후 중력 지연**: 리셋은 lag을 0으로 두고(`delay_buffer.py:208`) 다시 뽑기는 주기 경계(`(step + phase) % 64 == 0`, :281)에서만
  → 리셋 뒤 첫 주기 경계(0~63 스텝, 최대 1.28 s)까지 중력 지연 0. 평균 지연은 정책 스텝 0/10/25/50/63에서 0.006/0.08/0.20/0.40/0.50
  (검토 측정). posture 일어서기(약 54 스텝)는 거의 **신선한 중력**으로 학습됐고, biped도 첫 약 1 s는 같다. 실기 IMU(AHRS) 지연은
  처음부터 있으므로 IMU 지연 민감도는 일어서기에서 특히 본다 (sim2sim `--grav-delay-ms`). 관절 속도(1 고정)는 리셋 뒤 첫 계산에서
  바로 1이 된다 (hold 0, 주기 0).
- **런타임 원칙: 학습 지연을 실기 센서 위에 다시 더하지 않는다.** 실기 센서는 이미 늦다: XL330 Present Velocity는 펌웨어 필터로
  약 30 ms 늦고 (BAM), IMU는 AHRS 필터 지연이 있다. 명령 지연(10~30 ms)도 버스·서보의 물리 지연이다.
- 관절 속도 패딩 `obs.joint_vel_pad_steps`: 1이면 ObsBuilder가 1 정책 스텝 전 측정값을 넣는다 (mjlab과 같은 규칙: 활성화 프레임은 지금 값).
  `hw_check.py vel_lag` 측정값(servo.yaml `velocity_lag_ms`)이 **10 ms 미만일 때만 1** (학습 20 ms에 가깝게), 아니면 0. `auto`는 이 규칙을
  측정값으로 적용한다 (sim2sim은 `--vel-lag-ms`, `loop.build_controller(vel_lag_ms=)`가 정책별로 고름. 오타 문자열은 오류). 기본값은 0.
  **정책별** `obs.joint_vel_pad_per_policy` (기본 `biped: 0`): sim2sim에서 biped는 10 ms + 패딩 1(= 30 ms)이 패딩 없음(10 ms)보다
  나빴다 (64 seed, biped it 27000: 53/64 vs 63/64) — biped는 학습 20 ms보다 신선한 쪽이 낫고 늦은 쪽에 약하다.
- biped가 보는 관절 속도 지연 = 측정 지연 + biped 패딩 x 20 ms. **허용 상한 = min(35 ms, sim2sim 측정 한계)**
  (`loop.biped_vel_lag_limit`): 측정 한계는 `tests/test_d_sim2sim.py --lag-sweep`이 쓰는 `models/biped_vel_lag_limit.json`
  (standup '넘겨준 뒤 5 s 서 있음 >= 85%'인 가장 큰 지연, 그 아래 지연 모두 통과)이고 지금 biped.json과 같은 체크포인트일 때만 쓴다.
  없거나 다르면 `machine.biped_vel_lag_default_ms` 20 ms (= 학습 값). 측정이 없거나 상한을 넘으면 실기 biped(일어서기 포함) 보류 (`loop.gate_hardware`).
- sim2sim 민감도 (**PROVISIONAL biped it 28200**, 백엔드 센서 지연, `--lag-sweep` 32 seed): 넘겨준 뒤 5 s 서 있음
  3.11: 0/10/20/25/30/35/40 ms → 100/94/100/84/72/62/62%, 4.0.1: 100/100/97/81/75/53/47% → 측정 한계 **20 ms**
  (`models/biped_vel_lag_limit.json`). 넘겨주기(posture)는 모든 지연에서 100% (4.0.1 40 ms만 97%). walk·roll·roll_settled는
  0~40 ms 모두 SAFE 0 (16 seed). 10 ms + 모든 정책 패딩 1 = 30 ms → biped 10/16 (정책별 기본 biped 0이면 14/16).
  실기 XL330 예상(약 30 ms)에서 나빠지므로 학습이 끝난 biped로 다시 재고, 여전히 낮으면 관절 속도 지연 DR을 1~2 스텝으로 넓혀 재학습 (12장).
  sim2sim 판정(tests d)은 실기 운영점(측정값, 없으면 30 ms)에서 돈다: 이 biped는 3.11 5/8·4.0.1 7/8 (PROVISIONAL이라 정보).
- 검증 (`tests/test_b_obs_parity.py`): env 관측 지연을 모두 끈 env vs 런타임 기본 (항목별 ≤ 4.6e-7, clock ≤ 1e-5),
  env 관절 속도 지연만 켠 env vs `joint_vel_pad_steps=1` → **joint_vel 오차 0** (리셋 경로 포함, 대조군 패딩 0은 6.8~9.0 rad/s 차이).
  `tests/test_c_action_parity.py` 3부: 같은 지연 env + Controller 정책 칸 패딩 1로 활성화·넘겨주기(`Controller._apply`)·2족 전 경로
  관측 ≤ 3.8e-7, 관절 목표 ≤ 8.9e-7 (예전에는 패딩 경로를 ObsBuilder 단독으로만 봤다).

---

## 4. 명령 인코딩

### 4.1 twist (3) = (vx [m/s], vy [m/s], wz [rad/s])

- mjlab `UniformVelocityCommand.command = vel_command_b` (`mjlab/tasks/velocity/mdp/velocity_command.py:56-58`).
  재샘플링 4~8 s(자세: 고정 0), standing env는 0 (`velocity_command.py:74-98`, `137-139`).
- BehaviorCommand가 매 스텝 **제자리에서(in-place) 자른다** (`gait.py:254-269`):
  `|v_xy|`를 보행 패턴 상한으로 비례 축소(방향 유지), `wz`를 ±상한으로 자름. 2족은 (0.15 m/s, 0.8 rad/s), 롤링은 상한 없음.
  관측에 들어가는 값은 자른 뒤 값이다.
- 축 의미: walk = 몸통 x_b·y_b, wz = 몸통 z축. biped = 2족 기준 (앞 f = z_b의 수평 성분, 왼쪽 l = (-f_y, f_x)), wz = 월드 수직축
  (`posture.py:456-471`, `474-479`). roll = vx는 구르는 방향 f = normalize(a × e_z) (a = z_b, 월드)의 속도, vy 미사용(항상 0),
  wz = 월드 수직축 (`posture.py:495-511`). vx > 0 이면 몸통이 z_b축 둘레로 +vx/0.21 rad/s 돈다 (`posture.py:586-591`).
  (윗면이 보는 방향을 같이 바라보고 섰을 때, f는 관찰자의 오른쪽.)
- **standing** = ‖twist(3)‖₂ < 0.02 (자른 뒤, wz 포함) (`gait.py:269`, `324`).

### 4.2 behavior (9) (`gait.py:146-158`)

`[one_hot(mode) (walk, biped, roll 순, gait.py:32), frequency [Hz], duty [0~1], swing_height [m], body_height [m], pitch [rad], roll [rad]]`
- 정규화·단위 변환 없음 (정책의 경험적 정규화만 적용).
- body_height: 기본 몸통 높이 0.084 m 대비 오프셋 (`gait.py:437-445`). swing_height: 스윙 1회의 발 최저점 최고 높이 목표.
- pitch·roll: 원하는 g_b = (sin p, -cos p sin r, -cos p cos r) (`gait.py:160-165`). pitch > 0 = +x_b(다리 1·5 사이) 쪽이 아래로.
  walk 모드에서만 뽑고, 다른 모드는 항상 0 (`gait.py:242-244`).
- **보행 패턴(gait) 번호는 명령에 없다.** 정책은 clock의 다리별 위상 차로 패턴을 안다.
- 재샘플링 (`gait.py:220-244`): mode ~ mode_probs, gait ~ 균등(wave/crawl/ripple), duty·freq ~ 그 패턴 범위 균등
  (2족 모드는 biped 범위로 덮어씀), swing·body·pitch·roll ~ 설정 범위 균등, step_in_place ~ Bernoulli(step_in_place_prob).

### 4.3 위상 시계 clock (10) (`gait.py:167-177`, `254-304`, `355-357`)

```
still      = standing AND NOT step_in_place
매 스텝:     φ ← (φ + frequency · 0.02 · (NOT still)) mod 1        (명령 갱신·재샘플링 뒤 값으로, 관측 직전에)
리셋 때:     φ ~ U(0,1), 진행 없음 (dt = 0)                          (gait.py:246-252, command_manager.py:111-134)
다리 위상:   φ_i = (φ + o_i) mod 1
clock      = [sin 2πφ_1 … sin 2πφ_5, cos 2πφ_1 … cos 2πφ_5] · (NOT still)
```
- 다리 오프셋 o (다리 1~5, `gait.py:53-67`):
  | 패턴 | o | duty 범위 | f 범위 [Hz] | 학습 최종 속도 상한 (선, 회전) |
  |---|---|---|---|---|
  | wave | (0, 0.2, 0.4, 0.6, 0.8) | 0.75~0.85 | 1.0~2.0 | 0.12 m/s, 0.8 rad/s |
  | crawl | (0, 0.2, 0.4, 0.6, 0.8) | 0.80~0.85 | 0.5~1.0 | 0.08 m/s (0.08~0.12 오르내림), 0.5 rad/s |
  | ripple | (0, 0.4, 0.8, 0.2, 0.6) | 0.55~0.70 | 1.25~2.5 | 0.30 m/s, 1.5 rad/s |
  (wave와 crawl은 오프셋이 같고 f·duty 범위로만 구분된다.)
- **2족 모드 + 지지 쌍 유효**: o = `PAIR_GAIT_OFFSETS[k]` = 다리 k+1(0부터 k)에 0, 다리 k+2에 0.5, 나머지 0 (`stance.py:56-66`, `gait.py:296-299`).
  지지 쌍이 아직 유효하지 않으면 그 env의 무작위 gait 오프셋을 쓴다.
- duty·kappa는 clock에 들어가지 않는다 (원하는 접촉은 critic·보상 전용).
- **지지 쌍 갱신** (`gait.py:290-295`, `stance.py:69-72`): g_b,z > -0.7 (약 45° 이상 기울어짐)일 때만
  `k = argmax_k (g_b · PAIR_DIRS[k])`로 바꾸고 `pair_valid = True`. 그 외에는 이전 값 유지. 리셋 때 `pair_valid = False`
  (리셋 직후 명령 갱신에서 바로 다시 판정, `manager_based_rl_env.py:376`).

---

## 5. 정책 네트워크 (`unistar_rl/rl_cfg.py:11-17`, `unistar_rl/estimator.py:26-72`)

```
x  = (obs[2550] - mean) / (std + 0.01)              # EmpiricalNormalization, eps는 std에 더함 (rsl_rl/modules/normalization.py:18, 46-48)
e  = estimator(x):  Linear(2550→256) ELU Linear(256→128) ELU Linear(128→E)      # 출력층 활성화 없음
a  = mlp([x, e]):   Linear(2550+E→512) ELU Linear(512→256) ELU Linear(256→128) ELU Linear(128→15)
```
- 결정적 출력 = MLP 출력 그대로 (GaussianDistribution mean, `rsl_rl/modules/distribution.py:197-199`). std_param은 무시.
- ELU(α=1). state_dict 키: `obs_normalizer._mean/_std` [1,2550], `estimator.{0,2,4}.weight/bias`, `mlp.{0,2,4,6}.weight/bias`.
  (`_std` = sqrt(`_var`), 체크포인트의 `_std`를 그대로 쓴다.)
- 추정기 출력 E와 뜻 (env.yaml `estimator_target` 순서):
  | 정책 | E | 출력 |
  |---|---|---|
  | walk | 5 | IMU site 선속도 (x,y,z) [m/s, 몸통 좌표], 발 마찰계수 μ, 몸통 z축 회전 속도 [rad/s] |
  | roll | 5 | 선속도 3, μ, **월드 수직축** 회전 속도 |
  | biped | 5 | 선속도 3, μ, 월드 수직축 회전 속도 |
  | posture | 4 | 선속도 3, μ |
  추정기 출력은 정책 입력의 일부(그래디언트가 흐름)이고, 실기에서는 감시용 추정값으로도 쓸 수 있다 (8.3).
  학습 마지막 추정기 MSE: walk 0.018, roll 0.039, biped 0.036, posture 0.0077.
- 계산량: 정책당 약 2.16 M MAC, 가중치 약 2.16 M개 (float32 약 8.6 MB). 4개 모두 메모리에 올려도 약 35 MB.
- 배포 형식: Pi에는 torch·onnxruntime이 없으므로 개발 PC에서 .pt -> .npz (위 배열 + E + 체크포인트 경로) 로 바꿔 쓴다.
  numpy 구현 예: `deploy/tools/check_spec_against_sim.py`의 `NumpyPolicy`. (로그 폴더의 .onnx는 같은 구조를 담고 있지만 쓰지 않는다.)

### 5.1 정규화 통계의 분산 0 칸 (반드시 학습 때 값 그대로 넣을 것)

std < 1e-3인 칸은 (x - mean)/0.01로 100배 증폭된다 (`rl/repair_normalizer.py` 설명과 같은 문제). 최신 프레임 기준:

| 정책 | 분산 0 칸 | 넣어야 할 값 |
|---|---|---|
| walk | one-hot 3칸 | (1, 0, 0) |
| roll | one-hot 3칸, pitch, roll, twist vy | (0, 0, 1), 0, 0, vy = 0 |
| biped | one-hot 3칸, pitch, roll | (0, 1, 0), 0, 0 |
| posture | one-hot의 roll 칸, pitch, roll, **twist 3칸 전부, clock 10칸 전부** | roll 칸 0, 0, 0, twist = (0,0,0), clock = 0 |

이 값들은 30프레임 이력 전체에서 같아야 한다 (posture 정책에 clock을 돌리거나 twist를 넣으면 안 된다).
재학습 체크포인트도 같은 칸 수다 (json `zero_variance`: walk 3, roll 6, biped 5, posture 16).

### 5.2 정규화 통계로 확인한 명령 분포 (인코딩 교차 확인, 예전 체크포인트 값)

| 정책 | f 평균/표준편차 | duty | swing_h | body_h | pitch/roll std | 비고 |
|---|---|---|---|---|---|---|
| walk | 1.35 / 0.54 | 0.756 / 0.092 | 0.042 / 0.016 | 0.007 / 0.010 | 0.0866 (= U(±0.15)) | clock std 0.669 |
| roll | 1.37 / 0.54 | 0.751 / 0.094 | 0.025 / 0.0058 | 0 / 0.0058 | 0 | twist vx std 0.495, wz 0.308 |
| biped | 1.92 / 0.35 | 0.62 / 0.047 | 0.022 / 0.0077 | 0 / 0.0058 | 0 | twist std (0.034, 0.017, 0.17) |
| posture | 1.61 / 0.56 | 0.694 / 0.106 | 0.025 / 0.0058 | 0 / 0.0058 | 0 | one-hot walk 0.625 / biped 0.375 |

---

## 6. 행동 -> 관절 목표

### 6.1 walk: `JointPositionAction` (`walk_env_cfg.py` actions, `mjlab/envs/mdp/actions/actions.py` BaseAction.process_actions)

```
q* = clip(WALK_POSE + 0.4 · a, lo, hi)   (a = 정책 원출력, 자르지 않음. offset = default_joint_pos = WALK_POSE,
                                          clip = JOINT_TARGET_CLIP: 기준 자세를 더한 '목표'를 자른다)
```
리셋 때 혼합 없음: 첫 스텝부터 바로 이 식.

### 6.2 roll·biped·posture: `ModeJointPositionAction` (`posture.py:218-261`, 세 env.yaml `blend_time: 0.3`)

```
q* = clip(WALK_POSE + 0.4 · a + δ, lo, hi)                                  (target_clip = JOINT_TARGET_CLIP, δ 혼합 뒤)
δ_target = BIPED_POSES[k] - WALK_POSE   if mode == biped and pair_valid     (k = 4.3의 지지 쌍, 명령 쪽 상태)
         = ROLL_POSE  - WALK_POSE       if mode == roll
         = 0                             otherwise (walk 모드 = 눕기/5족)
base     = q_meas - WALK_POSE            정책 활성화(리셋·넘겨주기) 뒤 첫 스텝
         = δ_prev                        그 외
δ        = base + α · (δ_target - base),   α = min(1, 0.02 / 0.3) = 1/15 ≈ 0.0667  (시정수 0.3 s, 95% ≈ 0.9 s)
```
- 시뮬레이션의 첫 스텝 판정은 `episode_length_buf == 0`이고 실제 관절각(편향 없는 값)을 쓴다 (`posture.py:246-251`). 실기는 측정값으로 충분하다.
- 지지 쌍 k가 바뀌면 δ_target이 바뀌고 δ가 그쪽으로 다시 혼합된다.
- 기본 자세(2족 `BIPED_POSES`의 yaw ±0.6283, `ROLL_POSE` 0)는 모두 목표 범위 안이다.

### 6.3 관절 목표 범위 (2026-11-28 재학습, json `action.target_clip`)

- 범위 = `robot.JOINT_TARGET_CLIP`: yaw ±1.24, pitch -1.87~2.04, knee ±1.69 [rad] (URDF 한계 0.05 rad 안쪽, 1.5).
  자르기 전에는 walk 정지 명령에서 yaw 4개가 ±1.29 한계에 박혀 0.52 N·m를 계속 냈다 (예전 체크포인트).
- 순서: walk는 `WALK_POSE + 0.4a` 뒤 (`JointPositionActionCfg.clip`, mjlab은 offset을 더한 뒤 자른다), 모드 정책은 δ 혼합 뒤
  (`ModeJointPositionActionCfg.target_clip`, `posture.py process_actions`; mjlab clip을 쓰면 기준 자세 전이라 2족 무릎 목표가
  -2.96까지 나간다). 관측의 a_t는 자르기 전 원값. 엔코더 편향 DR: 자른 목표(엔코더 좌표) - b가 실제 서보 목표 → 실기 서보 tick 범위와 같은 좌표.
- `export_policies.py`가 각 실행의 env.yaml에서 가져와 json `action.target_clip`(관절 순서 lower/upper)·`target_clip_order`에 쓰고,
  지금 코드·`JOINT_TARGET_CLIP`과 다르면 경고한다. 런타임 `ActionMapper.process`가 같은 순서로 자른다.
- 서보 `Min/Max Position Limit`(48/52)도 같은 범위 (10.2, servo.yaml `position_limits_rad`). 다르면 실기 런타임이 시작하지 않는다.
- 학습 정책이 범위 끝을 쓰는 정도 (tests c, 16 env x 400 스텝, 관절 하나라도 범위 끝에 있는 env-스텝): walk 99%, posture 96%.
  URDF 한계 밖 목표는 0 (예전 체크포인트 walk 19%, posture 36%).

---

## 7. 정책별 사양

모든 정책: 관측 85 x 30 = 2550, 행동 15, scale 0.4, 50 Hz, ELU MLP (512, 256, 128), 추정기 (256, 128).
아래 "학습 범위"는 **체크포인트 iteration 시점의 커리큘럼 상태**다: walk 보행 패턴 상한은 텐서보드 `Curriculum/gait_cap_*`의
그 iteration 이하 마지막 값, biped·roll은 텐서보드 진행도(`Curriculum/biped_progress/progress`, `Curriculum/roll_progress/progress`)를
그 iteration에서 읽어 `posture.py biped_progress_curriculum` / `roll_progress_curriculum`과 같은 식(매개변수는 그 실행의 env.yaml
curriculum 칸)으로 명령 범위를 다시 만든다 (`export_policies.curriculum_commands`, json `commands.curriculum`에 진행도·로그 값·식 매개변수).
다시 계산한 값과 로그된 값(command_scale, lin_vel_x_max, duty_min, swing_height_max, step_in_place)이 다르면 내보내기 경고.
런타임 `CommandLimiter`는 json 범위로 자르므로 체크포인트가 보지 않은 명령은 들어가지 않는다. 이 범위 밖 명령은 분포 밖이다.
진행도는 이어 학습에서 내려갈 수도 있다 (roll: 22595에서 0.9 → 23400에서 0.52 → 24800에서 1.0) → 다시 내보낼 때마다 다시 읽는다.
지금 체크포인트: biped it 28200 진행도 0.88 (command_scale 1 = 걷기 명령 끝 값, 외란 0.64배 단계), roll it 24800 진행도 1.0 (vx 상한 1.0).
각 절의 "sim 측정"은 따로 적지 않으면 예전 체크포인트 값이다 (학습이 끝나면 다시 잴 것).

### 7.1 walk (5족 전방향 보행, 험지)

- 행동: 6.1. 추정기 E=5 (몸통 z축 회전).
- **twist 학습 범위** (`walk_env_cfg.py:209-216`, `gait.py:254-268`): 원래 샘플 vx, vy ~ U(±0.4), wz ~ U(±2.0), 20%는 heading 제어로 wz 생성,
  10%는 정지(0). 그다음 패턴별 상한으로 자름 -> 실제 분포는 아래 상한에 몰려 있다 (wave는 약 93%가 상한에 붙음):
  wave ‖v‖ ≤ 0.12, |wz| ≤ 0.8 / crawl ‖v‖ ≤ 0.08(~0.12), |wz| ≤ 0.5 / ripple ‖v‖ ≤ 0.30, |wz| ≤ 1.5.
  상한은 프로세스 안의 상태라 체크포인트에 저장되지 않으며, 이 실행에서는 시작값(GaitSpec max)에서 거의 오르지 않았다.
  **런타임은 패턴별로 같은 상한으로 자른 뒤 관측에 넣는다.** ‖twist‖ < 0.02면 still (clock 0, 위상 정지, step_in_place 없음).
- **behavior 학습 범위** (`walk_env_cfg.py:218-226`, env.yaml): one-hot (1,0,0), 패턴은 4.3 표, swing_h U(0.015, 0.07),
  body_h U(-0.01, 0.025), pitch·roll U(±0.15), kappa 0.04 (관측 무관), 4~8 s마다 재샘플링.
  권장 조종값: 평지 이동 ripple (f 1.9, duty 0.62, swing 0.03~0.04), 느린 이동 wave (f 1.5, duty 0.8),
  험지 crawl (f 0.75, duty 0.825, swing 0.05~0.07). body_h 0~0.01, pitch·roll 0.
- **시작 상태** (`walk_env_cfg.py:234-242`, `mjlab/envs/mdp/events.py:111-`, `279-313`): 5족으로 선 자세,
  관절 = WALK_POSE + U(±0.1) (소프트 한계로 자름), 속도 0, 몸통 높이 0.094 + U(0.005, 0.02) m에서 떨어뜨림
  (수평, yaw 무작위), 행동 버퍼 0, 이력은 첫 프레임으로 채움. 지형: 평지~계단 4 cm, 경사 0.35, 거친 지면 3 cm, 파도 4 cm
  (`walk_env_cfg.py:68-100`, 커리큘럼 평균 레벨 4.5/9).
- DR: 발 마찰 μ U(0.4, 1.2), 비틀림 μ x U(0.006, 0.010) m, 몸통 질량 +U(-0.05, 0.15) kg, 몸통 무게중심 ±1 cm(xy)/±0.5 cm(z),
  엔코더 편향 ±0.02 rad, **서보 게인·전원** (`gait.py servo_supply_gain`, 시작 때 한 번: kp x U(0.8, 1.2) 관절마다, 전원 배율
  s ~ U(0.92, 1.02) env마다 → kp x s, 전압 한계 5 V x s = 4.6~5.1 V), 관절 마찰 x U(0.6, 1.6), 회전자 관성 x U(0.8, 1.2), 밀기 3~6 s마다
  (선 ±0.15 m/s, 각 ±0.3~0.5 rad/s) (`walk_env_cfg.py` events). 명령 지연 10~30 ms (2장). 네 정책 모두 같은 DR (posture·biped·roll은 walk 설정을 이어받음).
- 학습 종료 조건(실기 감시 기준으로 씀): 기울기 > 60° (`bad_orientation`, `walk_env_cfg.py:366-367`), 배 접촉 > 1 N,
  관절 속도 > 10.8 rad/s (`posture.py:631-635`; 커리큘럼으로 14 -> 10.8, 이 체크포인트는 10.8).
- **서보 부하**: 예전 체크포인트는 정지 명령에서 yaw 3개를 한계까지 돌린 채 0.52 N·m를 유지했다 (구리손실 약 6.8 W).
  재학습 walk(`stand_still_yaw`, `torque_excess`, `motor_over_limit`, 목표 자르기)는 sim2sim `walk_idle0`(정지 명령 5 s 뒤 vx 0.15 5 s,
  8 seed, MuJoCo 3.11)에서 PWM 추정 토크 10 s 창 RMS 최대 0.16 N·m, |τ| 최고 0.51 N·m, 모터 토크 0.52 초과 스텝 0%.
  vx 0.15 명령 속도는 0.10 m/s (mjlab 같은 명령 0.096~0.102: 정책 자체 속도).

### 7.2 roll (원판을 세워 바퀴처럼 구르기)

- 행동: 6.2, mode = roll -> δ가 ROLL_POSE로. 추정기 E=5 (월드 수직축 회전).
- **twist 학습 범위** (`mode_env_cfgs.py` roll, `posture.py RollVelocityCommand`·`roll_progress_curriculum`: c = clamp(3p - 1, 0, 1),
  vx 상한 = 0.6 + 0.4c, wz 상한 = 0.5 + 0.3c; it 24800 진행도 1.0 → json):
  25%는 전부 0 (정지 대기), 나머지는 **vx = ±U(0.4, 1.0)** (부호 반반), **vy = 0 (항상, 분산 0 칸)**, **wz = U(-0.8, 0.8)**.
  -> 0 < |vx| < 0.4, vx = 0이면서 wz ≠ 0 (제자리 회전)은 학습되지 않았다. 런타임 허용 명령: (0,0,0) 또는 |vx| ∈ [0.4, 1.0], |wz| ≤ 0.8.
- **behavior**: one-hot (0,0,1), gait는 무작위 3종 중 하나라 f·duty·clock 오프셋도 그 패턴 범위, swing U(0.015, 0.035),
  body U(-0.01, 0.01), pitch = roll = 0 (분산 0). clock은 구르는 명령(standing 아님)일 때 돌고 정지 명령이면 0.
  롤링 보상은 f·duty·clock을 쓰지 않으므로(관측 입력일 뿐) 학습 범위 안의 고정값을 쓰면 된다. 권장: wave 오프셋,
  f 1.5, duty 0.8, swing 0.025, body 0. (sim에서 런타임 루프로 한 번 확인할 것.)
- **시작 상태** (2026-11-28 재학습 `2026-11-28_13-05-52` env.yaml `reset_posture`: `ground_prob 0.5, ground_height 0.195,
  handoff_prob 0.25`, `posture.py reset_posture`; 땅·넘겨받기는 따로 뽑고 넘겨받기가 덮어씀):
  **일어선 직후 상태 25%** (`unistar_rl/data/handoff_states.pt`: 자세 정책이 일어선 순간의 실제 상태, 2족 자세·속도 포함, yaw 무작위),
  **땅에 선 정지 약 37.5%** (ROLL_POSE + U(±0.05), 몸통 0.195 m + 2~6 mm, 속도 0 = 실기에서 사람이 세워 놓은 상태),
  **0.23 m 낙하 약 37.5%** (ROLL_POSE로 두 다리에 서면 0.195 m → 약 3.5 cm 낙하). 쌍 k·yaw 무작위.
  굴러가는 상태로 시작(rolling_start_prob)은 커리큘럼으로 0이 되었다. δ는 현재 관절각에서 출발.
  → 실기 진입 경로(땅에 선 정지 + HOLD 0.5 s, sim2sim `roll_settled`)가 분포 안이 됐다 (예전: 공중 낙하만, 5/8 넘어짐).
- 외력 DR: 지속 힘 ±1.5 N·±0.03 N·m (0.05~0.4 s, 1~4 s 간격), 밀기 (±0.15 m/s 등), 최종 세기 0.76배 (`mode_env_cfgs.py:39-48`).
- 종료 조건: 원판 축 수직 성분 |a_z| > 0.85 (`posture.py:613-617`), 배가 위 g_b,z > 0.7, 배 접촉, 관절 과속.
- 이번 sim 측정 (`transition_test`, 64 env, 6 s, 외란 없음): ROLL_POSE 시작 + 정지 명령 → 넘어짐 2%, 끝 높이 중앙 0.108 m
  (곧게 선 채 대기하지 않고 낮게 기댄 자세로 감), vx 0.6 → 넘어짐 8%, 진행 속도 중앙 0.68 m/s, 관절 10.8 rad/s 초과 env 2%.
  서보 부하: 정지 대기에서 yaw_3이 0.52 N·m를 6 s 내내 유지 (구리손실 6.8 W), 구르는 중 최대 관절 RMS 0.32~0.34 N·m.

### 7.3 biped (2족 서기·보행)

- 행동: 6.2, mode = biped -> δ가 BIPED_POSES[k]로. 추정기 E=5 (월드 수직축 회전).
- **twist 학습 범위** (`mode_env_cfgs.py` biped, `posture.py biped_progress_curriculum`: c = clamp(3p - 1, 0, 1), s = clamp(3p, 0, 1);
  vx U(±0.1c), vy U(±0.05c), wz U(±0.5c), 정지 비율 1 - 0.8c; duty·f·swing은 쉬운 값 → 끝 값으로 s만큼 보간;
  제자리 걸음 확률 0.5 + 0.2s. it 28200 진행도 0.88 → c = s = 1 → json):
  vx U(±0.1), vy U(±0.05), wz U(±0.5), 20% 정지(0). 앞 = 윗면이 보는 수평 방향 (4.1).
  (예: 검토 때 내보낸 it 27000은 진행도 0.43 → c 0.29, |vx| ≤ 0.029 m/s였는데 json은 커리큘럼 끝 값 0.1이었다 → 고침)
- **behavior**: one-hot (0,1,0), duty U(0.55, 0.65), f U(1.5, 2.5), swing U(0.015, 0.035), body U(-0.01, 0.01), pitch = roll = 0.
  **step_in_place 확률 0.7**: twist가 0이어도 70%는 시계를 돌려 제자리 걸음, 30%는 still(두 발로 서기, clock 0).
  권장 조종값: f 2.0, duty 0.6, swing 0.025, body 0 (`rl/eval_standup_handoff.py:95-101`의 값).
  "서기" = twist 0 + step_in_place 끔, "제자리 걸음" = twist 0 + step_in_place 켬, "걷기" = twist 비영.
- clock: 지지 쌍 오프셋 (4.3): 지지 다리 앞 번호 0, 뒷 번호 0.5, 공중 다리 3개는 0.
- **시작 상태** (`mode_env_cfgs.py:90-97`, env.yaml `reset_posture`): 50%는 BIPED_POSES[k] + U(±0.05), 공중 다리 3개에 U(±1.2) 추가
  (관절 한계로 자름), 0.23 m에서 떨어뜨림 / 50%는 자세 정책이 일어선 순간의 실제 상태 2016개(`unistar_rl/data/handoff_states.pt`,
  posture model_7999로 수집, 높이 0.205~0.214, 선속도 평균 0.08 m/s, 각속도 평균 0.44 rad/s, 관절 속도 포함)에서 yaw만 무작위.
  둘 다 δ는 현재 관절각에서 출발, 행동 버퍼 0, 이력 = 첫 프레임.
- 외력 DR 최종 세기 0.58배. 종료: 가장 가까운 2족 방향에서 |g_b - d_k| > 0.7 (`posture.py:482-487`), 뒤집힘, 배 접촉, 과속.
- 서보 부하 (이번 측정): 서기는 최대 관절 RMS 중앙 0.10 N·m(90% 0.38), 제자리 걸음·걷기는 0.48~0.50 N·m (구리손실 약 6.3 W,
  0.4 N·m 초과 연속 90% 값 3.8~6 s, 소프트 한계 밖 74~84%). -> 2족 보행은 연속 사용 시간을 짧게 잡고 온도를 감시해야 한다.

### 7.4 posture (일어서기 5족 → 다리 편 2족, 눕기 2족 → 5족)

- 행동: 6.2, mode는 조종(walk = 5족으로 눕기/유지, biped = 일어서기). 추정기 E=4.
- **twist = (0,0,0) 고정, clock = 0 고정** (분산 0 칸, 5.1). step_in_place 0이라 항상 still.
- **behavior 학습 범위**: mode는 5~10 s마다 walk/biped 반반 재샘플링(에피소드 안에서도 바뀜 → 일어서기·눕기 모두 학습).
  biped 모드: duty U(0.55, 0.65), f U(1.5, 2.5). walk 모드: 무작위 패턴의 duty·f. swing U(0.015, 0.035), body U(-0.01, 0.01), pitch = roll = 0.
  권장 조종값: 일어서기 (0,1,0), f 2.0, duty 0.6, swing 0.025, body 0 / 눕기 (1,0,0), f 1.5, duty 0.8, swing 0.025, body 0.
- **시작 상태** (env.yaml `reset_posture`: biped_prob 0.3, mid_prob 0.5, 커리큘럼 최종 mid_range (0, 1)):
  70%는 5족 (그중 절반은 평평한 5족 서기 자세 WALK_POSE ± 0.05에서 0.094 m 낙하, 절반은 5족→2족 보간 자세 s ~ U(0,1)
  (몸통 방향은 slerp, 관절은 선형 보간, `posture.py:139-157`)), 30%는 2족 자세(BIPED_POSES ± 0.05, 0.23 m 낙하). yaw 무작위, 속도 0.
  "엎드림/prone" = 배가 아래인 정상 5족 서기 자세 (높이 0.084 m)이다.
- 종료: 뒤집힘(g_b,z > 0.7), 과속, **stood_up 성공 종료** (8.2) — 일어선 뒤 서 있기·걷기는 biped 정책 몫이다.
- 이번 sim 측정 (`rl/eval_standup_handoff.py`, 64 env, 5족 시작, 10 s): 일어서기 성공 100% (중앙 1.00 s), 넘겨준 뒤 끝까지 서 있음 86%
  (14%는 넘겨준 뒤 중앙 0.58 s에 넘어짐), 넘겨줄 때 공중 다리 최대 오차 중앙 0.41 rad, 관절 최고 11.2 rad/s (10.8 초과 스텝 0.00%).
  눕기(2족 자세 시작, walk 모드): 5족 복귀 100%, 뒤집힘 0%.

---

## 8. 정책 전환

### 8.1 공통 "리셋과 같은 활성화" 절차 (`posture.py:1068-1083` `handoff_reset`과 리셋 동작을 합친 것)

새 정책을 켤 때 그 정책이 학습 때 본 리셋 직후 상태를 만든다:
1. 행동 버퍼 a_t = a_{t-1} = 0.
2. (모드 정책) δ = q_meas - WALK_POSE (다음 갱신부터 기준 자세로 0.3 s 시정수 혼합).
3. 명령 상태: one-hot·f·duty·swing·body·pitch·roll을 그 정책 범위의 값으로, twist·step_in_place 설정, still 판정,
   지지 쌍은 지금 g_b로 판정(4.3 규칙). 위상 φ는 유지해도 되고 새로 정해도 된다 (학습은 U(0,1)).
4. 현재 센서로 프레임 하나를 만들어 (a = 0) 이력 30칸 모두에 채운다.
5. 다음 루프부터 정상 동작.

### 8.2 자세 → 2족 넘겨주기: stood_up 조건 (`posture_env_cfg.py:134-140`, `posture.py:395-442`)

학습 때 값 (posture env.yaml과 일치): `hold_s 0.1, min_height 0.17, max_ori_err 0.35, max_leg_err 0.3, sole_tol_deg 28,
max_lin_vel 0.3, max_ang_vel 1.5, max_free_err 0.9, low_height 0.12`. 매 정책 스텝:

```
k        = argmax_k (g_b · PAIR_DIRS[k])           (여기서는 기울기 조건 없이 바로, posture.py:79-83)
was_low |= (h < 0.12) AND (g_b,z < -0.8)          (5족·중간 자세에서 시작했으면 처음부터 True)
ok = mode == biped AND was_low
     AND h > 0.17
     AND ‖g_b - PAIR_DIRS[k]‖ < 0.35
     AND max_{지지 관절 6개} |q - BIPED_POSES[k]| < 0.3
     AND 지지 쌍 두 발 모두 접지
     AND ‖v_base,world‖ < 0.3 m/s          (3차원 선속도)
     AND ‖ω_base‖ < 1.5 rad/s             (3차원 각속도)
     AND 지지 두 발 모두 cos(발바닥 법선, 아래) > cos 28° = 0.883
     AND max_{공중 관절 9개} |q - BIPED_POSES[k]| < 0.9
count = ok ? count + 1 : 0
넘겨주기: count ≥ round(0.1 / 0.02) = 5 스텝 연속
```
그 순간 8.1 절차로 biped 정책을 켠다 (mode biped, twist 0, step_in_place 끔 → still, f 2.0, duty 0.6, swing 0.025, body 0).
지지 쌍·pair_valid·위상은 그대로 이어받는다 (`rl/eval_standup_handoff.py:91-111`와 같음).

### 8.3 stood_up 각 항목을 실기 센서로 계산하는 방법

| 항목 | 시뮬레이션 값 | 실기 계산 | 비고 |
|---|---|---|---|
| g_b, k | 루트 자세 | IMU 쿼터니언 → g_b (9.1) | 정책 관측과 같은 값 |
| h | 루트 높이 - 지면 | FK: h = 지지 두 발 각각의 패드 최저점 z (월드 정렬, 몸통 원점 기준)의 음수 중 큰 값. z = (R_wb · (p_knee + R_shin c))_z - r (1.3) | 평지 가정. R_wb는 roll·pitch만 필요 (yaw 무관) |
| 지지 관절 오차 | 관절각 | 엔코더 그대로 | |
| 지지 두 발 접지 | 접촉 센서 | **접촉 센서 없음** → FK 대리: 두 지지 발 최저점이 모든 발 최저점에서 ε(약 5~8 mm) 안, 공중 발 3개는 그보다 2 cm 이상 위 | 실기 첫 시험 때 로그로 ε 조정 |
| ‖v‖ < 0.3 | 루트 선속도 | **직접 측정 불가** → posture 정책 추정기 출력 0~2 (IMU site 선속도)의 노름. 보조로 지지 발 고정 가정 FK 미분 v ≈ -d/dt(R_wb p_foot) | 추정기 MSE 0.0077 |
| ‖ω‖ < 1.5 | 루트 각속도 | 자이로 노름 (정책 밖에서 쓰므로 규칙 위반 아님) | 좌표계 무관 |
| 발바닥 28° | foot site 자세 | cos = -(R_wb · R_shin · e_x)_z, 지지 두 발 | FK + IMU |
| 공중 관절 오차 | 관절각 | 엔코더 그대로 | |
| hold 5 스텝 | | 같은 방식 | |

실기에서는 대리값의 오차를 생각해 첫 시험 때 h·접지·속도 기준을 조금 엄격하게 (예: hold 5→8 스텝) 잡고, 로그로 조정한다.

### 8.4 상태 기계 (권장)

```
OFF ──(토크 켬, 낮은 P로 WALK_POSE까지 천천히, 10.3)──▶ WALK(5족)
WALK ──(정지 명령 후 자세 안정: |q-WALK_POSE| < 0.1, g_z < -0.95, 자이로 작음)──▶ POSTURE(mode=biped, 8.1)
POSTURE(biped) ──(stood_up, 8.2)──▶ BIPED (8.1, 이어받기)
BIPED ──(눕기 명령)──▶ POSTURE(mode=walk, 8.1)        # 2족 자세에서 눕기: sim 100% 성공
POSTURE(walk) ──(5족 도착: g_z < -0.95, h ≈ 0.084, |q-WALK_POSE| < 0.1 (넘으면 보간으로 맞춤), 자이로 작음)──▶ WALK (8.1)
BIPED ──▶ ROLL : 학습 안 됨 (11장). 시험용으로만: 사람이 ROLL_POSE로 세워 잡은 상태에서 ROLL 시작
어느 상태든 ──(넘어짐·안전 위반·e-stop)──▶ SAFE(토크 끔 또는 낮은 P로 정지)
```
- WALK 진입은 반드시 WALK_POSE ± 0.1 rad 근처에서 (walk 정책은 δ 혼합이 없어 첫 스텝부터 WALK_POSE + 0.4a를 쓴다).
- posture는 리셋 때 pair_valid = False에서 시작 (5족에서 일어서기는 그렇게 학습). 같은 POSTURE 활성 구간 안에서 눕고 다시 일어나면
  시뮬레이션처럼 이전 지지 쌍이 남아 있는 상태도 학습되어 있다.

---

## 9. 실기 센서 → 관측

### 9.1 IMU (myAHRS+) → projected gravity

- 쿼터니언 출력을 쓴다 (2족·롤링에서는 몸통이 90° 세워지므로 오일러각은 짐벌락 위험).
- g_b = R_bi · g_i, g_i = R_wiᵀ · ĝ_world (ĝ_world는 IMU 세계 좌표의 '아래' 단위벡터: ENU면 (0,0,-1), NED면 (0,0,+1)).
  R_bi(IMU→base_link 장착 회전)는 고정 상수로 보정한다:
  1. 5족으로 평지에 서 있으면 g_b ≈ (0, 0, -1) (학습 평균 -0.997).
  2. +x_b(다리 1·5 사이)를 아래로 기울이면 g_b,x > 0, +y_b(다리 1·2 사이 쪽)를 아래로 기울이면 g_b,y > 0.
  3. 정지 상태에서 가속도계 a(비력)로 g_b ≈ -a/|a| 와 일치하는지 확인.
- 이 확인은 `hw_check.py imu --tilt`(수평 / +x_b 아래 / +y_b 아래 / 90° 돌려 +x_b 아래, 부호 + 가속도계 일치 < 5°)로 하고,
  통과하면 `runtime.yaml imu.verified: true`. false면 실기 런타임은 정책을 시작하지 않는다. 런타임 감시는 10.4-12.
- 학습 잡음 ±0.03(성분당)보다 정적 오차가 작아야 한다. 동적 오차(착지 충격, 롤링 중 z_b 둘레 최대 약 4.8 rad/s 회전)는 sim에 없다 → 11장.
- yaw(자력계)는 정책에 필요 없다. 자력계가 서보 전류에 흔들려 roll·pitch까지 나빠지면 자력계를 끈 모드(가능하면)를 쓴다.
- 자이로는 정책 입력에 넣지 않는다. stood_up(8.3)·넘어짐 감시·안전층에만 쓴다.

### 9.2 서보 (XL330-M288-T) → q, q̇

- 위치: `q_i = s_i · (tick_i - zero_i) · 2π/4096` (1 tick = 0.0015340 rad), Goal: `tick = zero_i + s_i · q*_i · 4096/(2π)` (651.90 tick/rad).
  s_i(±1)는 URDF 축 방향에 맞춘 부호 (servo.yaml joints 칸에서만. 서보 Drive Mode bit0(역방향)·Homing Offset은 쓰지 않고 0으로 고정:
  런타임이 매 부팅 0으로 쓰고, `hw_check.py zero`도 영점을 읽기 전에 0으로 맞춘다), zero_i는 관절 0 자세의 tick.
- 속도: Present Velocity(128, 4 byte, 부호 있음) x 0.229 rpm = **0.0239808 rad/s per LSB**, `q̇_i = s_i · v_i · 0.0239808`.
  양자화 0.024 rad/s는 학습 잡음(±0.3)보다 훨씬 작지만, 펌웨어 필터 값이라 약 30 ms 늦다 (BAM). 지연은 `hw_check.py vel_lag`로 잰다 (3.3).
- PWM: Present PWM(124, 2 byte, 부호 있음, ±885 = ±100%) x s_i. 정책 입력이 아니라 부하·발열 감시용 (10.6).
- 전류: Present Current(126, 2 byte, 1 mA)는 e-manual상 XL330에서 **입력(전원) 쪽 전류**라 상 전류·토크가 아니다 (실기 확인 전 가정:
  뜻은 `hw_check.py thermal`로 확인). 기록만.
- 한 루프에 124~135 (PWM 2 + 전류 2 + 속도 4 + 위치 4 = 12 byte)를 한 번에 읽는다 (10.3).
- 영점 보정 오차 ±0.02 rad(±13 tick) 안 (3.1).

---

## 10. 서보 설정·통신·안전층 (Open Duck Mini 사례 참고)

### 10.1 Open Duck Mini v2 런타임에서 가져올 것 (github.com/apirrone/Open_Duck_Mini_Runtime, v2 브랜치)

조사한 파일: `scripts/v2_rl_walk_mujoco.py`, `mini_bdx_runtime/rustypot_position_hwi.py`, `raw_imu.py`, `rl_utils.py`, `scripts/check_motors.py`.
- 같은 구성: Raspberry Pi Zero 2 W, 50 Hz 파이썬 루프, 위치 제어 서보(Feetech STS3215, 1 Mbps, Rust 라이브러리 rustypot).
- 서보 게인: 위치 P만 쓰고 D=0 (kp 32, 머리 8)이며 실행 인자로 고정해 쓴다. unistar는 XL330을 Rhoban BAM 식별값 + P=1000으로
  모델링했으므로 (`robot.py:1-14`, `40-73`) 실기 P 레지스터를 학습 값과 똑같이 맞추는 것이 핵심이다.
  (BAM 문서의 식별 장치 설명(진자 시험대)은 XL330을 예로 든다 → 실기 서보를 다시 식별해 10.2의 P 환산까지 확인할 수 있다.
  Open Duck이 STS3215를 BAM으로 식별했는지는 이번 조사에서 확인하지 못했다.)
- 부드러운 시작 `turn_on()`: 낮은 kp(2) → 초기 자세 목표 → 1 s 대기 → 높은 kp → 2 s 대기 후 정책 시작.
  **unistar는 순서를 바꿨다** (검토 지적, sim2sim으로 확인): XL330 P 150으로 자세 보간을 하면 몸 무게 때문에 관절이
  0.3~0.8 rad 처진 채 따라가다가 P 1000 계단에서 한꺼번에 따라붙어 최대 7.98 rad/s·1.40 A(정지 토크)로 튀었다
  (다리 편 채 주저앉은 시작). 그래서 ① 토크 켤 때 목표 = 잰 관절각, ② 목표를 고정한 채 P를 p_low → p_high로
  1 s 동안 직선으로 올림(오차 0이라 움직이지 않음), ③ P 1000에서 1 rad/s로 자세 보간, ④ 0.5 s 대기 (`transitions.HoldTrajectory`).
  같은 시작에서 최대 1.67 rad/s·0.68 A (WALK_POSE로 주저앉은 시작은 1.30 rad/s·0.25 A) — `tests/test_d_sim2sim.py soft_limp_*`.
- 관절 영점은 설정 파일(json)의 soft offset으로 관리 (`find_soft_offsets.py`), 목표 = 각 + offset.
- 매 루프: present position·velocity 읽기 → 관측 → 추론 → goal position 쓰기, 남는 시간 sleep, 20 ms 초과 시 경고 출력.
- IMU는 별도 스레드에서 최신 값을 큐(크기 1)로 넘기고 메인 루프는 기다리지 않고 가져감.
- 관측·행동 저장(`--save_obs`)과 저장된 관측 재생(`--replay_obs`)으로 sim/실기 비교 → unistar도 같은 로그를 남겨 sim에서 재생 비교할 것.
- 행동 저역 통과 필터·목표 속도 제한은 코드에 있지만 기본 꺼짐(학습에 없던 필터라서). unistar도 학습에 없는 필터는 넣지 않는다.
- 모터 점검 스크립트(하나씩 낮은 토크로 응답 확인 → 0.1 rad 움직여 확인 → 토크 끔)를 따라 만든다.
- Open Duck에 없는 것(우리가 추가): 온도·전압·하드웨어 오류·과속 감시, e-stop(신호 포함), 관절 한계 자르기, 버스 워치독,
  토크 끔 확인(다시 읽기), 상태 패킷 시간 초과 직접 설정, IMU 규약 감시(가속도계·자이로), 조종기 입력 검사.

### 10.2 XL330 레지스터 (ROBOTIS e-manual, XL330-M288-T 제어표)

| 레지스터 (주소) | 설정 | 이유 |
|---|---|---|
| (주소·크기 확인: e-manual XL330-M288 제어표, 2026-11-28 대조) | | |
| Firmware Version (6) | 읽기만. **v46 이상**이면 Fast Sync Read (10.3) | X330 Fast Sync Read 조건 (Protocol 2.0 e-manual) |
| Baud Rate (8) | **3 (1 Mbps) 고정**, 확인만 (쓰지 않음) | OpenRB-150 DYNAMIXEL TTL 포트 최대 1 Mbps (usb_to_dynamixel 예제도 1 Mbps까지). 올리지 않는다 |
| Return Delay Time (9) | 0 | 기본 250(500 µs)은 15축이면 7.5 ms 낭비. 런타임은 열 때 RDT를 읽어 시간 초과에 넣고(공장값 서보도 읽힘), 설정 뒤 다시 계산 |
| Drive Mode (10) | 0 (방향은 servo.yaml 부호로, bit0 역방향 쓰지 않음, bit3 'Goal로 토크 켜기' 끔) | 위치 읽기에 영향 → 영점 보정 전에도 맞춤 (`normalize_position_registers`) |
| Homing Offset (20) | 0 | 위치 읽기에 영향 (영점은 joints 칸 tick). 다른 도구가 바꿨으면 영점이 조용히 틀린다 → 매 부팅·영점 보정 전에 0 |
| Operating Mode (11) | 3 (위치 제어) | sim 모델 = 위치 오차 x P → 전압 (`robot.py`). Current Limit(38)은 이 모드에서 적용되지 않음 |
| PWM Limit (36) | 885 (100%) | sim은 전원 전압 5 V까지 씀 |
| PWM Slope (62) | 140 (공장값) | 0 → 5 V 약 18 ms 경사 (e-manual, PWM 모드 예). BAM XL330 식별(record.py)이 이 값을 바꾸지 않았으므로 학습 모델과 같게 공장값 고정 (microduck 255). 위치 모드 적용 여부 미확인 → `hw_check.py cmd_delay`로 반응 시작 확인 |
| Startup Configuration (60) | 0 (펌웨어 v46+) | 켤 때 토크 끔, RAM 복원 안 함 (RAM은 런타임이 매 부팅 씀). v45 이하 서보는 건너뜀 |
| Goal PWM (100, RAM) | 885 | 위치 모드에서 PID 출력(PWM)을 자르는 값 (e-manual). 다른 도구가 낮췄으면 강성·최고 토크가 학습과 달라진다 → 매 부팅 씀 |
| Min/Max Position Limit (52/48) | **학습 관절 목표 범위 JOINT_TARGET_CLIP** (6.3, URDF 한계 0.05 rad 안쪽), tick = 영점 + 부호 x rad x 651.9, 안쪽으로 올림/내림, 부호 -1이면 두 끝이 바뀜 | 서보 펌웨어도 학습과 같은 범위로 목표를 막는다. e-manual: Goal Position 범위 = Min~Max Position Limit (범위 밖 쓰기의 응답은 문서에 없음, Data Range Error로 버려질 수 있음) → 런타임이 tick도 같은 범위로 자름 |
| Temperature Limit (31) | 70 (기본) | 런타임은 더 낮게 감시 |
| Min/Max Voltage Limit (34/32) | 기본 유지 (런타임에서 4.6~5.2 V 감시, 10.4-6) | |
| Position P/I/D Gain (84/82/80) | **P = 1000**, I = 0, D = 0 | 학습 모델 (`robot.py FIRMWARE_P_GAIN`) |
| Feedforward 1st/2nd (90/88) | 0 | |
| Profile Velocity/Acceleration (112/108) | 0 | 프로파일 없이 목표로 바로 (sim과 같음) |
| Bus Watchdog (98) | **5 (100 ms)** | Pi 멈춤·USB 빠짐이면 서보가 멈춤. 오류 = 값 -1, 그동안 Goal 거부, **0을 써야 풀림** → 런타임: 시작 설정과 토크 켜기 전마다 0 → 5 쓰고 다시 읽어 확인, 정비 주기마다 읽어 -1이면 SAFE. hw_check 도구는 0 |
| Shutdown (63) | **53 (공장값)을 쓰고 확인** (bit 0 입력 전압·2 과열·4 전기 충격·5 과부하) | 오류 시 펌웨어가 토크 끔. 예전에는 null(건드리지 않음)이라 다른 도구가 0으로 바꿨으면 멈춤이 65 °C까지 이어졌다 |

- **매 부팅 시작 설정** (`DynamixelBus.configure`): 토크 끔 확인 → EEPROM(모드·지연·Drive Mode·Homing Offset·PWM Limit·PWM Slope·
  Startup Configuration·온도 한계·Shutdown·위치 한계)은 읽어서 다를 때만 씀 (쓰기 수명, 토크 켠 동안은 써지지 않음) →
  RAM(Goal PWM·P/I/D·FF·프로파일·워치독 0 → 5)은 매번 씀 (전원을 끄면 P 400 등 초기값. Operating Mode를 바꾸면 프로파일이 0으로 바뀌므로
  EEPROM 다음에 RAM) → **목록 전부 다시 읽어 확인**, 다르면 시작 안 함 (IOError) → Return Delay Time을 다시 읽어 읽기 시간 초과 다시 계산
  → 그 뒤에 Fast Sync Read 시험 (10.3). 부호 있는 레지스터(Homing Offset·워치독·Goal PWM·Present 값)만 2의 보수로 읽는다.
  `hw_check.py regs`로 같은 설정을 쓰고 표로 본다. 가짜 SDK 시험 (tests f 11): 토크 켠 채 시작해도 끄고 씀, 부호 -1 pitch_2는
  Min = 719 tick(+2.0387 rad) / Max = 3267 tick(-1.8699 rad), 두 번째 부팅 EEPROM 쓰기 0, RAM 초기화 뒤 다시 씀, P를 안 받는 서보 → IOError.
- **P 값은 두 곳**: servo.yaml `registers.position_p_gain`(부팅 때 쓰고 확인)과 runtime.yaml `gains.p_high`(부드러운 시작 뒤 루프가 쓰는 값).
  다르면 실기 런타임이 시작하지 않는다 (`loop.check_p_gain`). 나눗셈이 128로 확인되면 둘 다 500으로.
- **P gain 환산 확인 (필수)**: sim은 `kp = P/256 · 4096/(2π) / 885 · 5 V = 14.39 V/rad` (BAM 실측 나눗셈 256, e-manual은 128,
  `robot.py`). DR은 x0.8~1.2 (x 전원 0.92~1.02)뿐이라 128이 맞으면(2배) 분포 밖이다. 관절을 손으로 밀어 정지 오차 e[tick]을 만든 뒤
  Present PWM(124)을 읽으면 PWM ≈ (1000/256)·e = 3.9·e (256이 맞음) 또는 7.8·e (128) 로 바로 구분된다.
- 토크: 정지 토크 0.52 N·m @5 V (1.47 A). 정적 강성 ≈ Kt/R · kp = 1.54 N·m/rad, 오차 0.35 rad에서 PWM 100% 포화.
  위치 제어 모드에서는 Current Limit(38)이 적용되지 않는다 (e-manual).

### 10.3 통신·시작 절차

- 매 루프 읽기 한 번: **Present PWM(124,2)·Current(126,2)·Velocity(128,4)·Position(132,4) = 124~135 연속 12 byte** (microduck과 같은 묶음).
  - Fast Sync Read (0x8A, dynamixel_sdk 4.x `GroupSyncRead.fastSyncReadTxPacket/RxPacket`): 상태 패킷 하나에 15개
    (7 + 1 + 15 x (오류 1 + ID 1 + 12 + CRC 2) = 248 byte ≈ 2.5 ms @1 Mbps, 바이트 스터핑 없음). 모든 서보 **펌웨어 v46 이상**일 때만.
    한 서보라도 응답하지 않으면 패킷 전체가 실패한다 (보통 Sync Read와 같게 1회 실패로 센다).
  - 보통 Sync Read (0x82): 서보마다 상태 패킷 (11 + 12) x 15 = 345 byte ≈ 3.5 ms.
  - servo.yaml `read.fast_sync_read: auto`: 펌웨어(6번)·SDK를 보고 Fast를 한 번 시험해 되면 Fast, 아니면 보통 (OpenRB-150 브리지에서
    Fast가 되는지는 실기 확인: `hw_check.py commtime`이 두 방식을 모두 잰다). 시작 때 방식을 출력하고 루프 통계에 남긴다.
    **시험은 레지스터 설정(RDT 0) 뒤**에 한다 (공장값 RDT 250이면 시험이 시간 초과로 실패해 세션 내내 보통 Sync Read로 떨어졌다).
    `true`인데 펌웨어 v46 미만 서보가 있으면 열 때 분명한 IOError.
  전압·온도(144~146)·Torque Enable(64)~Hardware Error Status(70)(7 byte 한 묶음)·Bus Watchdog(98)은 정비 단계(2장 7)에서 10루프마다
  한 묶음씩 따로 (묶음마다 약 0.2 s 주기). 묶음별 마지막 성공 시각을 기록한다 (10.4-8).
- Sync Write: Goal Position(116, 4 byte) 15축. 쓰기 함수는 결과를 돌려주고, 연속 2회 실패면 SAFE. P gain 쓰기가 실패하면 다음 루프에 다시.
- **상태 패킷 시간 초과**: dynamixel_sdk 기본은 `LATENCY_TIMER = 16`(FTDI U2D2 값)이라 Sync Read 하나의 시간 초과가
  (11 + 10) x 15 x 0.01 + 2 x 16 + 2 = **37.2 ms** → 패킷 하나만 빠져도 루프 주기 40 ms 고장. 런타임은 txPacket 뒤
  `setPacketTimeoutMillis(전송 시간 + 4 ms)`로 직접 정한다 (`servo.yaml read.timeout_margin_ms`, `DynamixelBus.timeout_ms`):
  Fast 248 byte → **6.48 ms**, 보통 345 byte → **7.45 ms**.
  가짜 SDK 시험: 빠진 패킷 1개 비용 Fast 6.6 ms / 보통 7.6 ms, 1회 실패는 SAFE 없이 넘어감, 2회 연속은 SAFE (`tests/test_f_runtime_safety.py`).
  빠른 읽기가 실패한 루프는 느린 읽기를 건너뛴다. 실기에서는 `hw_check.py commtime`으로 확인.
- **port.is_using**: SDK는 Sync Read 송신 ~ 첫 상태 패킷 사이 True이고, 그 사이에 예외(KeyboardInterrupt 등)로 끊기면 True로 남아
  그 뒤 모든 거래(토크 끔 포함)가 `COMM_PORT_BUSY`로 아무것도 보내지 않는다. 런타임은 ① 신호 처리기가 예외를 던지지 않게(깃발),
  ② 버스는 주 스레드만 쓰므로 거래 시작 때 True면 흔적으로 보고 푼다, ③ 토크 끔은 다시 읽어 확인(10.4-10).
- 대역 추정 (1 Mbps 고정): 빠른 읽기 지시 약 30 byte + 상태 248 byte(Fast) / 345 byte(보통) ≈ 2.8 / 3.8 ms, 쓰기 약 0.9 ms.
  OpenRB-150(USB CDC 브리지)의 USB 프레임 지연(약 1 ms)을 더해도 20 ms 안. 2~4 Mbps는 OpenRB-150 포트 규격(최대 1 Mbps) 밖이라 쓰지 않는다.
  읽기→추론(2.2 M MAC, numpy)→쓰기 지연은 실측해 2장의 10~30 ms 범위에 들게 한다.
- **토크 켜기 순서** (`DynamixelBus.torque_on_at`, 시작·SAFE 해제): Bus Watchdog 0 → 5 (오류 해제, 다시 읽어 확인) → P → Goal = 잰 관절각
  (위치 한계 tick으로 자름) → **Goal Position(116) 다시 읽어 ±2 tick 확인** → Torque Enable 1 → **Torque Enable 다시 읽어 15개 모두 1 확인**
  (안 켜진 서보는 하나씩 다시, 그래도 안 되면 실패 → 루프가 쓰기 실패로 세고 2회면 SAFE). 예전 순서는 Goal을 먼저 쓰고 토크 켤 때
  워치독을 풀어서, 워치독 오류(-1) 동안 Goal 쓰기가 버려지고 무너지기 전 자세(묵은 Goal)로 토크가 켜졌다 (tests f 5).
- 시작 (10.1의 바뀐 순서): 토크 켬 (위 순서, 목표 = 잰 관절각) → 목표 고정, P 150 → 1000 (1 s) →
  WALK_POSE까지 P 1000·관절 속도 ≤ 1 rad/s 직선 보간 → 0.5 s 대기 → 8.1 절차로 WALK(또는 POSTURE) 시작. 로봇은 바닥에 5족으로 놓인 상태에서.
  P 올리는 중 목표 자세가 바뀌어 다시 HOLD해도 지금 P에서 이어서 올린다 (계단 없음).

### 10.4 안전층 (정책 밖, 매 루프)

1. **관절 목표 자르기**: 정책 계산의 일부로 학습 범위(6.3, json target_clip)로 자르고, 안전층이 한 번 더 URDF 한계 ∩ 학습 범위 ∩
   서보 위치 한계로 자른다 (HOLD 목표 포함). 서보 쓰기 tick도 Min/Max Position Limit tick으로 자른다 (e-manual Goal 범위 = 위치 한계.
   범위 밖 쓰기가 거부되면 Sync Write라 조용히 버려진다 - 실기 응답 미확인, 가짜 SDK는 거부로 흉내). 관측의 a_t는 자르기 전 원값 (학습과 같음). 재학습으로 자르기가 학습에 들어갔다 (예전 11-10 해결).
2. **속도 감시**: |q̇| > 10.8 rad/s. sim에서도 순간 초과가 있었다 (넘겨주기 평가 최고 11.2 rad/s). 3 스텝 연속 또는 12 rad/s 초과 → SAFE.
   Present Velocity는 펌웨어 필터로 약 30 ms 늦고 짧은 튐이 깎이므로 **위치 차분 속도**(지난 읽기와의 차 / 시간)도 본다:
   10.8 rad/s 3 스텝 연속 → SAFE, 12 rad/s 1회는 경고만 (위치 값 한 번 튐은 +/- 두 스텝만 크다). 실행 끝에 두 최고값을 출력·기록.
3. **온도**: Present Temperature ≥ 60 °C 경고(조종 제한·눕기 권고), ≥ 65 °C → 눕기/SAFE (펌웨어 한계 70 °C).
4. **부하·발열 (PWM 기반, 10.6)**: Present PWM으로 상 전류·토크를 추정해 10 s 창 RMS > 0.25 N·m, |τ| > 0.4 N·m 2 s 연속 → 경고,
   |τ| > 0.52 (역구동 제동) 기록·경고. **멈춤 고장**: |τ| > 0.45 N·m 또는 |PWM| ≥ 95%가 3 s 넘게 → SAFE (sim2sim 모든 경우 최장 연속
   0.82 s). Present Current(입력 쪽)는 기록만, 판정에 쓰지 않는다. 그다음 보호는 펌웨어 Shutdown(63 = 53, 과부하 bit5)과 온도(3).
5. **하드웨어 오류**: Hardware Error Status ≠ 0 → 전체 토크 끔 (SAFE), 원인 기록, 재부팅(Reboot instruction) 뒤에만 재시작.
6. **전압**: Present Input Voltage(0.1 V 분해능, 약 0.2 s마다)가 4.6~5.2 V 밖이면 경고, **1 s 넘게 이어지면** SAFE, 4.3 V 미만 또는
   5.8 V 초과면 바로 SAFE. 학습 전원 DR은 4.6~5.1 V (5 V x 0.92~1.02): Vin > 4.84 V면 PWM 100% 멈춤 토크가 0.52 N·m를 넘으므로
   상한 5.2 V (예전 5.4). 서기·2족 중 짧은 강하 한 번으로 토크를 끄면 0.21 m에서 떨어진다 (예전: 한 번 읽힌 4.5 V → 바로 SAFE).
   관절별 최저 전압을 기록한다 (배선 전압 강하 크기). (4S LiPo 자체 전압은 서보로 보이지 않으므로 별도 측정 필요, 11장)
7. **자세**: 정책별 학습 종료 조건 = 넘어짐 판정 → SAFE. walk 기울기 > 60° (g_b,z > -0.5), biped ‖g_b - d_k‖ > 0.7,
   roll |a_z| > 0.85, 전 모드 g_b,z > 0.7 (뒤집힘).
8. **통신**: Sync Read 실패·시간 초과 1회는 이전 값으로 넘기고, 2회 연속 → SAFE. 루프 시간 > 25 ms가 반복되면 경고, > 40 ms → SAFE.
   **느린 묶음 나이**: 전압·온도 / 토크 켬·Hardware Error / 워치독 묶음 하나라도 1 s 넘게 못 읽으면(토크 켠 동안) SAFE
   (예전: 느린 읽기 실패는 세기만 해서 온도·전압·오류 감시가 조용히 멈출 수 있었다).
   **IMU 나이**: 25 ms 넘는 나이가 5 스텝 연속이면 경고 (학습 중력 지연 0~20 ms), 100 ms 넘으면 SAFE. 나이는 매 스텝 로그 `imu_age`,
   루프 통계에 분포 (중앙·95%·최대·25 ms 초과 비율).
9. **수치**: 정책 출력에 NaN/Inf → SAFE.
10. **e-stop**: 조종기 `estop`·SIGINT(Ctrl-C)·SIGTERM·SIGHUP(SSH 끊김)·표준입력 EOF → 모든 서보 Torque Enable(64) = 0.
    신호 처리기는 깃발만 세우고 루프 맨 앞에서 처리 (버스 거래 중간에 끊지 않음). 같은 신호 3번이면 KeyboardInterrupt 탈출구.
    토크 끔은 Sync Write 후 Torque Enable을 Sync Read로 다시 읽어 15개 모두 0이어야 확인 (안 꺼진 서보는 하나씩 응답 있는 쓰기, 최대 3번).
    SAFE에서는 확인될 때까지 매 루프 다시 보내고, 끝낼 때도 5번까지 다시 보낸 뒤 실패하면 크게 알린다.
    SAFE = 토크 끔 (0.9 kg 로봇이라 주저앉아도 됨). **서보 5 V 전원에 물리 차단 스위치**를 단다 (모든 e-stop 경로가 파이썬 프로세스 하나에 달려 있으므로).
11. **Bus Watchdog·서보 리셋**: 5 (100 ms). 프로세스가 죽거나 멈추면 서보가 스스로 멈춘다. 정비 주기에 98번을 읽어 -1이면 SAFE
    (Goal이 거부되는 중). **토크 켠 동안 워치독 값이 설정값(5)이 아니거나 Torque Enable(64)이 0인 서보가 있으면 SAFE**: 공용 5 V가
    순간 끊겨 서보가 다시 시작하면 RAM이 초기값(토크 끔·워치독 0·P 400)으로 돌아가 한 다리가 힘이 빠진 채 정책이 계속 돌았다.
    가짜 SDK 시험: 서보 하나 리셋 → 0.04 s 뒤 SAFE (tests f 17).
12. **IMU 규약 감시** (수평에서는 켤레 쿼터니언·틀린 기준도 g_b = (0,0,-1)이라 안 보인다):
    ① 시작 문턱: `runtime.yaml imu.verified: true`(hw_check.py imu --tilt 통과)가 아니면 실기에서 정책을 시작하지 않는다 (HOLD 보류).
    ② 가속도계: 조용할 때(||a| - g| < 0.5 m/s², |ω| < 0.3 rad/s) g_b와 -a/|a| 차 > 10°가 0.2 s 넘게 쌓이면 고장.
    ③ 자이로 운동학: 0.2 s 창에서 g_b를 자이로로 적분(ġ = -ω × g)한 예측과 측정 g_b 차 > max(15°, 회전량/2)가 5창 연속이면 고장
       (회전 ≥ 20° 창만). 켤레 쿼터니언으로 일어서기를 시작하면 sim2sim 3/3에서 몸부림 중 잡았다 (가속도계 검사는 몸부림 중 못 잡음).
       sim2sim 모든 정상 경우에서 거짓 경보 0.
    ④ 줄 체크섬: myAHRS+ '*XX' = '*' 앞 모든 글자('$' 포함) XOR (Withrobot SDK). 틀린 줄은 버린다.
13. **조종기 입력**: 오타 목표·숫자가 아닌 값·모르는 칸은 그 줄만 버리고 알린다. 조종기 쪽 예외도 경고만 (루프를 멈추면 로봇이 떨어짐).
    선택: `teleop.stdin_keepalive_s` 동안 입력이 없으면 e-stop.
14. **실기 2족 문턱**: biped가 보는 관절 속도 지연 = `servo.yaml velocity_lag_ms`(hw_check.py vel_lag) + biped 패딩 x 20 ms가 없거나
    허용 상한(min(35 ms, sim2sim 측정 한계), 측정 없으면 20 ms)을 넘으면 biped(일어서기 포함) 보류 (3.3).
15. **서보 위치 한계 = 학습 범위**: servo.yaml `position_limits_rad`가 네 정책 json `target_clip`과 다르면 실기 런타임 시작 안 함
    (`loop.check_servo_limits`). 매 부팅 레지스터를 다시 읽어 확인 (10.2).
16. **P 두 곳 일치**: servo.yaml `registers.position_p_gain` != runtime.yaml `gains.p_high`면 실기 런타임 시작 안 함 (10.2).

### 10.5 학습 정책의 서보 부하에 대한 운용 규칙 (sim 측정 근거, 7장)

- walk: 재학습 walk는 정지 명령에서도 RMS 0.16 N·m 이하 (7.1). `walk_idle_rest_s`(정지 2 s 뒤 HOLD)는 그대로 둔다 (안전 여유).
- roll·biped: PROVISIONAL (it 24800 / 28200). sim2sim(3.11, 운영점 30 ms) PWM 추정 10 s 창 RMS 최대 roll 0.18 / roll_settled 0.21 /
  standup 0.16 N·m, 멈춤 최장 연속 0.34 / 0.76 / 0.46 s. 예전 체크포인트는 roll 대기에서 한 관절 0.52 N·m 유지, biped 제자리 걸음·걷기
  RMS 약 0.5 N·m였다 → 학습이 끝나면 sim2sim `tests d`의 부하 숫자로 다시 확인 (tests d는 서기·짧은 시나리오라 제자리 걸음 부하는 안 본다).
- 실기에서는 10.6 감시 경고와 온도 기록으로 연속 사용 시간을 정한다.

### 10.6 부하·발열 감시 (PWM 기반, `unistar_runtime/servo_load.py`, `runtime.yaml safety.load`)

- 근거: XL330 위치 모드는 전류를 제한하지 않는다 (Current Limit 미적용). Present Current는 입력 쪽 전류라 토크가 아니다
  (e-manual 기준, **실기 확인 전 가정**: `hw_check.py thermal`이 Present Current와 |I_ph|·duty / |I_ph|를 비교한다).
  PWM으로 상 전류를 추정하는 식 자체도 실기 Present PWM의 뜻(나눗셈 256, 위치 모드 PWM Slope)이 맞다는 가정 위에 있다.
  ROBOTIS 연속 부하 지침은 정지 토크의 약 1/5 (≈ 0.1 N·m). 학습 sim은 전자기 토크를 0.52로 자르지만(제동 포함) 실기는 역구동 때
  (V + Ke|ω|)/R까지 흐른다 → 런타임은 막을 수 없고 감시·기록만 한다.
- 식 (학습 dcmotor와 같은 BAM 모델, `gait.py motor_em_torque`와 같은 꼴):
  `V = PWM/885 · Vin`, `I_ph = (V - Ke·ω)/R`, `τ = Kt·I_ph`, `P_cu = I_ph²·R` (Kt = Ke = 0.3706, R = 3.452 Ω, Vin = Present Input Voltage(144),
  아직 못 읽었으면 5 V). ω는 위치 차분 (Present Velocity는 약 30 ms 늦어 역기전력 항이 틀어진다). PWM·ω 모두 관절 부호를 적용.
- 관절마다: 10 s 창 RMS 토크 > 0.25 N·m → 경고, |τ| > 0.4 N·m 2 s 넘게 → 경고 (`tau_high_fault_s` > 0이면 고장, 기본 끔),
  **멈춤**: |τ| > 0.45 N·m 또는 |PWM| ≥ 0.95 x 885가 3 s 넘게 → 고장(SAFE) (`stall_*`; 검토 재현: PWM 885·Vin 4.8 V·40 °C는 예전에
  120 s 동안 고장이 없었다(|τ| 0.515 < 0.52라 한계 경고도 없음) → 이제 3.0 s에 고장),
  |τ| > 0.52 → 초과 스텝·최고값 기록·경고, 1차 열 모델 ΔT (R_th 8 K/W, τ_th 120 s: **추정값**, `hw_check.py thermal`로 맞출 것) 기록.
  온도: Present Temperature ≥ 60 °C 경고, ≥ 65 °C 고장(SAFE) (10.4-3). 토크 끈 동안은 0으로 창·열 모델을 진행.
- 로그 (`run.py --log`): `pwm`, `tau_est`, `tau_rms`, `temp_rise_est`, `temperature`, `voltage`, `current`, `imu_age`, `dq_fd`,
  `timing_row` (스텝마다, 없으면 NaN). float32로 1500 스텝(30 s)마다 디스크에 청크로 쓰고 끝에 키별로 이어 붙인다 (`loop.StepLog`):
  메모리 = 청크 하나(약 2 MB) + 병합 때 가장 큰 키 하나 (30 분이면 frame 85칸 약 30 MB). 예전(리스트, float64)은 약 4.2 kB/스텝 =
  30 분 378 MB + 끝에 사본 하나로 Pi Zero 2 W(512 MB)에서 OOM 위험이었다 (SIGKILL은 토크 끔을 건너뛴다). 파일 약 0.8 kB/스텝(압축).
- **검증의 한계**: sim2sim 백엔드는 Present PWM과 참값 `torque_em`을 같은 모터 전압 V에서 만든다 → 그 둘의 일치는 **역산 일관성 검사**
  (식 뒤집기·ω 추정)일 뿐 실기 PWM의 뜻을 확인하지 않는다. 조금 더 독립적인 비교로 MuJoCo `actuator_force`(3.11 dcmotor가 직접 계산,
  |F| < 0.5 구간)와도 비교한다 (4.0.1은 같은 파이썬 식이라 독립 아님). 실기 확인은 `hw_check.py pgain`(나눗셈)·`thermal`(전류의 뜻).
- 검증: 합성 자료 (tests f 14: 정적 0.30 N·m → 9.98 s에 RMS 경고, 0.45 N·m → 2.0 s에 경고, PWM 885·ω -5 rad/s 제동 → 0.736 N·m 기록,
  무부하 이동 → 경고 없음, 온도 59/61/65 → 없음/경고/고장, Present Current 3 A만으로는 고장 아님), sim2sim 백엔드 (tests f 15: 같은 ω면
  모터 토크와 3e-4 N·m 차 = PWM 정수 양자화, 위치 차분 ω로 관절별 RMS 차 0.006 N·m; tests d: 추정 - torque_em 중앙 0.0002~0.004 N·m
  (일관성), 추정 - MuJoCo actuator_force (|F| < 0.5) 중앙 0.0002~0.007 / 95% 0.03~0.05 N·m), 멈춤 PWM 885·4.8 V → 3.0 s에 고장 (tests f 20).
  sim2sim에서 모터 토크(자르기 전) 0.52 초과 스텝 (운영점 30 ms): standup 0.67%(3.11)·0.36%(4.0.1), roll_settled 0.28%, |τ| 최고 0.76~0.80 N·m.

---

## 11. 실기에서 재현할 수 없는 것 / 학습과 다른 점 / 확인 필요

1. **발 접촉 센서 없음**: 정책 입력에는 없어 문제없음. stood_up의 "두 지지 발 접지"는 FK 대리값 (8.3).
2. **몸통 높이·선속도 실측 없음**: h는 FK(평지 가정), 선속도는 추정기 출력 또는 FK 미분. 정책 입력에는 없음.
3. **ROLL 진입·이탈이 학습되지 않음** (이번 sim 측정, 64 env, 6 s, 외란 없음):
   2족 자세(BIPED_POSES)에서 롤링 정책 시작 → 넘어짐 34~39%, 10.8 rad/s 초과 env 19~22% (ROLL_POSE 시작은 2~8%).
   ROLL_POSE에서 자세 정책으로 눕기 → 5족 복귀 38%, 뒤집힘 62% (2족 자세에서 눕기는 100%).
   → 실기에서는 사람이 ROLL_POSE로 세워 잡은 상태에서만 ROLL을 시험하고, 끝나면 사람이 회수한다.
4. **0.52 N·m 상한**: sim은 전자기 토크를 제동(역구동) 때도 0.52로 자른다 (`robot.py effort_limit`). 재학습은 자르기 전 토크에 벌점
   (`motor_over_limit`)을 주었지만 sim2sim에서도 0.3~0.6% 스텝은 넘는다 (10.6). 실기 위치 모드는 역구동될 때 (|V| + Ke|ω|)/R 전류가 흐르고
   Current Limit이 적용되지 않는다. 런타임은 막을 수 없고 PWM으로 감시·기록만 한다 (10.6).
   (Current-based Position 모드(5)로 바꾸면 막을 수 있지만 sim 모델과 제어 구조가 달라진다.)
5. **10.8 rad/s**: 5 V 무부하 최고 속도라 서보 스스로는 거의 못 넘지만 넘어짐·충격으로 역구동되면 넘는다. 감시만 가능.
6. **P gain 나눗셈 256 vs 128 미확인** (10.2). 공급 전압 DR은 4.6~5.1 V (전원 배율 0.92~1.02). 그 밖이면 분포 밖 → 전압 감시 4.6~5.2 V (10.4-6).
7. **IMU 동특성**: 학습은 중력 관측에 0~1 스텝 지연을 넣었을 뿐 AHRS 필터의 충격·회전 중 기울기 오차, 장착 오차 DR은 없다.
   롤링(최대 약 4.8 rad/s 회전, 다리 넘을 때 충격)에서 특히 확인 필요.
8. **관절 속도 측정**: 재학습은 관절 속도를 1 정책 스텝(20 ms) 늦게 봤다 (3.3). XL330 Present Velocity의 실제 지연(BAM 약 30 ms)·잡음은
   실기 미확인. `hw_check.py vel_lag <관절>`(사인 1·2·3 Hz 위상 비교, 합성 자료 오차 < 0.4 ms) → `servo.yaml velocity_lag_ms`,
   10 ms 미만이면 walk·roll·posture `obs.joint_vel_pad_steps: 1` (biped는 0). biped가 보는 지연이 허용 상한(3.3)을 넘으면 biped 보류.
   런타임 로그에 위치 차분 속도 `dq_fd`를 남긴다. sim2sim 판정은 실기 운영점(servo.yaml 측정값, 없으면 30 ms)으로, 학습 조건 20 ms는
   정보 실행으로 돈다 (README 3장 민감도 표).
8b. **리셋 직후 지연 과도 구간** (2장, 3.3): 학습은 리셋 직후 명령 지연 0~10 ms·중력 지연 0을 주로 봤다. 실기 활성화는 처음부터 물리 지연이
   있다 → 활성화·넘겨주기 직후가 학습보다 어렵다. sim2sim `--delay-reset-zero`로 차이를 본다 (README 3장).
9. **엔코더 영점** ±0.02 rad 안, **몸통 질량** URDF 0.901 kg 기준 몸통 +(-0.05~+0.15) kg, 무게중심 ±1 cm 안이어야 학습 범위 (배터리·배선 포함 실측할 것).
10. **관절 한계의 실체**: URDF 한계가 실제 기구 멈춤(충돌)과 같은지 확인. 재학습 정책은 목표 범위 끝(6.3)을 자주 쓴다
    (관절 하나라도 범위 끝인 env-스텝 walk 99%, posture 96%). 범위 끝 = 서보 위치 한계라 실기에서는 펌웨어가 같은 곳에서 멈춘다.
    기구 멈춤이 범위보다 안쪽이면 정책이 멈춤 쇠를 미는 정지 토크가 생긴다 → 실기 첫 시험에서 `hw_check.py wiggle`·`regs`로 확인.
    (예전 체크포인트는 목표 자르기 없이 학습해 URDF 밖 목표가 walk 19%, roll 84%, biped 58%, posture 36%였다 → 재학습으로 해결.)
10b. **기어 백래시·데드 밴드**: 학습 모델에는 쿨롱 마찰(0.019 N·m)뿐 백래시가 없다. `hw_check.py backlash`로 같은 목표에 양쪽에서
    들어갔을 때의 위치 차를 재서 sim 기대값(2 x 0.019 / 1.54 N·m/rad = 24.6 mrad at P 1000)과 비교한다.
11. **배터리(4S) 전압 감시 경로 없음**: 서보는 5 V 레귤레이터 뒤 전압만 보인다. 저전압 차단을 따로 둘 것.
12. **heading 제어**: walk 학습 명령의 20%는 heading 오차로 wz를 만들었지만, 실기는 wz를 직접 준다 (분포 안).
13. **보행 패턴 상한은 체크포인트에 없다** (프로세스 상태). 이 문서의 상한은 텐서보드 값이다.
14. **코드 사본 없음**: 학습 당시 소스가 기록되지 않았다 (0장).

## 12. unistar_rl에 필요하다고 보는 변경 (이 작업에서는 고치지 않음, 보고만)

1. 롤링 진입·이탈 학습: 롤링 리셋에 2족 자세·2족 정책 상태(handoff 방식 skill chaining) 추가, 자세 정책(눕기)에 ROLL_POSE 시작 추가.
2. 서보 부하: 관절별 고토크 벌점(`gait.py:515`의 `torque_excess`가 추가되는 중)으로 walk 정지·roll 대기·biped 보행 재학습.
3. 관측 지연 DR은 들어갔다 (3.3). 남은 것: IMU 장착 기울기 DR(± 1~2°), 중력 관측을 IMU site 기준(`projected_gravity_from_sensor`)으로.
4. 역구동 토크 모델(제동 때 0.52 상한을 두지 않는 모델) 또는 실기 Current-based Position 모드와 맞춘 모델 중 하나로 통일.
5. stood_up을 실기에서 계산 가능한 값(FK 높이·FK 접지 대리·추정기 속도·자이로)으로 정의해 학습·실기 기준을 같게.
6. 롤링·자세 과제의 무의미한 무작위 입력(롤링의 f·duty·clock, 자세의 f·duty)을 고정값으로 → 분산 0 칸 / 분포 밖 위험 감소.
7. handoff_states.pt를 배포 자세 체크포인트(model_9498)로 다시 수집 (지금은 model_7999, max_leg_err 0.35·발바닥 검사 없음 조건).
8. 학습 실행마다 `unistar_rl/` 소스 사본(또는 git diff)을 로그 폴더에 저장, 보행 패턴 상한·커리큘럼 진행도도 체크포인트에 저장.
9. ~~네 정책 모두 `JOINT_TARGET_CLIP`을 켜고 재학습~~ → 2026-11-28 재학습에 들어갔다 (walk·posture 끝, roll·biped 학습 중). 6.3.
10. ~~관절 속도 관측 지연~~ → 재학습은 1 정책 스텝 고정 (3.3). sim2sim에서 PROVISIONAL biped는 25~30 ms부터 '5 s 서 있음'이 기준 85% 아래로
    내려간다 (실기 XL330 예상 약 30 ms) → biped 관절 속도 지연을 1~2 스텝 무작위(또는 실측값)로 넓혀 재학습 권장. 그 전에는 런타임이
    biped를 sim2sim 측정 한계(3.3)까지만 허용한다. `export_policies.py`가 `obs.train_delays`에 기록한다.
11. ~~롤링을 땅에 선 정지 상태에서 시작하는 리셋 추가~~ → 2026-11-28 재학습(roll `2026-11-28_13-05-52`)에 들어갔다: 땅에 선 정지 약 37.5%,
    일어선 직후 25%, 낙하 약 37.5% (7.2). sim2sim `roll_settled`가 이제 판정 경우다 (roll이 provisional인 동안은 정보).
    `machine.allow_roll`은 최종 체크포인트로 roll_settled 통과 + 실기 점검 뒤에 true.
12. 리셋 직후 명령·중력 지연 과도 구간(2장, 3.3): 리셋 때 지연을 0이 아니라 [min, max]에서 바로 뽑게 하면 실기 활성화(처음부터 물리 지연)와
    같아진다 (mjlab `DelayBuffer.reset` 동작이라 unistar_rl 쪽에서 리셋 이벤트로 `set_lags`를 부르는 식).
13. 커리큘럼 진행도를 체크포인트에 저장 (지금은 텐서보드에서 다시 읽는다, 7장). 이어 학습 때 진행도가 내려가는 문제(roll 0.9 → 0.14)도 같이.

## 13. 참고: 이 문서의 수치를 다시 재는 명령

```
env -u PYTHONPATH ~/miniconda3/envs/mjlab/bin/python deploy/tools/check_spec_against_sim.py --policy {walk,roll,biped,posture} [--model-vel-delay]
env -u PYTHONPATH ~/miniconda3/envs/mjlab/bin/python rl/eval_standup_handoff.py --posture <posture ckpt> --biped <biped ckpt> --start prone --num-envs 64
env -u PYTHONPATH ~/miniconda3/envs/mjlab/bin/python rl/eval_servo_load.py --mode {walk,roll,biped} --checkpoint <ckpt> --num-envs 32 --seconds 6
env -u PYTHONPATH ~/miniconda3/envs/mjlab/bin/python deploy/tests/test_d_sim2sim.py --lag-sweep 0 10 20 25 30 35 40 --seeds 32   # biped 지연 상한
python3 deploy/tools/hw_check.py cmd_delay pitch_1     # 실기: 센서 표본 -> Goal 반영 지연 (2장)
```
