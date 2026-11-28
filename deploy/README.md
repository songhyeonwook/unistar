# unistar 실기 배포 패키지

학습한 정책 4개(walk·roll·biped·posture)를 Raspberry Pi Zero 2 W에서 **numpy만으로** 50 Hz로 돌리는 런타임과,
같은 런타임을 그대로 MuJoCo에 붙여 보는 sim2sim 환경이다. 사양과 근거는 [SPEC.md](SPEC.md)에 있다.
정책은 합치지 않고 따로 쓴다. 정책 입력은 IMU 자세(중력 방향), 서보 관절각·속도, 직전 행동, 명령, 위상 시계뿐이다.
자이로는 정책 입력에 넣지 않고 전환 판정과 안전 감시에만 쓴다.

```
deploy/
  SPEC.md                     배포 사양 (관측·행동·명령·전환·서보·안전, 파일:줄 근거)
  export_policies.py          체크포인트 -> models/*.npz·json, 학습 모델 -> sim2sim/unistar_scene.xml   [mjlab env]
  run.py                      제어 루프 실행 (--backend sim | hw)
  models/<mode>.npz           가중치: 정규화 mean/std/eps, 추정기·MLP 층, 활성화
  models/<mode>.json          사양: 관측 항목·이력·학습 관측 지연, 행동 scale·기준 자세·δ 시정수·관절 목표 범위(target_clip),
                              관절 이름·한계, 명령 범위, 보행 패턴(위상 오프셋·상한), 지지 쌍, 분산 0 칸, 종료 조건, stood_up 값,
                              서보 모델·명령 지연·게인/전원 DR, provisional(학습 중 체크포인트)
  models/old_<mode>.*         예전 배포 (관절 목표 자르기·관측 지연 없이 학습한 체크포인트, 참고용)
  models/biped_vel_lag_limit.json  sim2sim으로 잰 biped 허용 관절 속도 지연 (tests d --lag-sweep, 체크포인트마다)
  config/runtime.yaml         루프·관측(관절 속도 패딩)·게인 전환·상태 기계·안전 감시(PWM 부하 포함)·IMU 설정
  config/servo.yaml           DYNAMIXEL 버스(1 Mbps)·ID·부호·영점·위치 한계(= 학습 목표 범위)·시작 레지스터·빠른 읽기 방식
  unistar_runtime/            실기 런타임 (numpy만, + dynamixel_sdk·pyserial은 하드웨어 백엔드에서만)
    policy.py                 정규화 -> 추정기 -> MLP (ELU)            = unistar_rl EstimatorMLPModel
    commands.py               조종 명령 자르기, twist·behavior·위상 시계  = BehaviorCommand
    observation.py            쿼터니언 -> 중력, 프레임 85, 30프레임 이력(항목 우선)
    action.py                 행동 -> 관절 목표, δ 혼합, handoff_reset, 한계 자르기
    transitions.py            FK, stood_up(센서 대리값), 넘어짐 판정, 상태 기계
    hardware.py               백엔드 인터페이스, DynamixelBus (빠른 읽기 124~135, 시작 레지스터·다시 읽기, 토크 켜기 확인), MyAhrsImu, SafetyMonitor
    servo_load.py             PWM 기반 상 전류·토크·발열 감시 (창 RMS, 지속 고토크, 멈춤 고장, 0.52 초과, 1차 열 모델)
    loop.py                   Controller(정책 전환) + ControlLoop(50 Hz, 시간 통계, 로그: 디스크 청크) + 실기 시작 문턱
    teleop.py                 시나리오 조종기, 표준입력 조종기
    config.py                 json·yaml 읽기 (PyYAML 없으면 단순 파서)
  sim2sim/backend.py          CPU MuJoCo 백엔드 (hardware.py와 같은 인터페이스)
  sim2sim/unistar_scene.xml   학습 env의 MjSpec을 내보낸 장면 (로봇 + 평지 + 센서, XL330 dcmotor)
  sim2sim/evaluate.py         시나리오 x seed 반복 실행 요약
  tools/check_runtime_against_sim.py   런타임 == 학습 sim 확인 (관측·행동·관절 목표·FK·stood_up)
  tools/check_spec_against_sim.py      SPEC 식 확인 (이전 작업)
  tools/hw_check.py           하드웨어 점검: scan / zero / wiggle / pgain / imu / vel_lag / commtime / regs / thermal / backlash /
                              cmd_delay / bench
  tests/                      검사 a~f (8장): 내보내기·관측·행동·넘겨주기 일치, 닫힌 루프 sim2sim, stood_up 대리값, 런타임 안전 경로
```

환경 (이 PC): 학습·내보내기 `env -u PYTHONPATH ~/miniconda3/envs/mjlab/bin/python` (MuJoCo 3.11, torch),
CPU MuJoCo `env -u PYTHONPATH ~/miniconda3/envs/mujoco/bin/python` (MuJoCo 4.0.1, torch 없음). ROS 때문에 PYTHONPATH는 항상 지운다.
아래 명령은 저장소 루트에서 실행한다.

---

## 1. 내보내기

```bash
env -u PYTHONPATH ~/miniconda3/envs/mjlab/bin/python deploy/export_policies.py          # 장면 + 정책 4개
env -u PYTHONPATH ~/miniconda3/envs/mjlab/bin/python deploy/export_policies.py --policies biped --skip-scene
```

- 학습 설정으로 env·runner를 만들고 체크포인트를 불러온다 (`rl/eval_standup_handoff.py`와 같은 방식, 4 env, GPU).
  walk는 Walk-Rough로 학습했지만 관측·행동이 같은 Walk-Flat으로 불러온다.
- 체크포인트 (2026-11-28 재학습): walk `unistar_walk_rough/2026-11-28_11-10-58/model_14996`, posture
  `unistar_posture/2026-11-28_11-11-12/model_11497` (둘 다 마지막 모델). biped·roll은 가장 새 실행 폴더의 가장 새 `model_*.pt`
  (지금 biped `2026-11-28_12-53-39/model_28200`, roll `2026-11-28_13-05-52/model_24800`, 둘 다 **학습 중**).
- **provisional은 학습 상태로 자동 판정** (json `training_state`): 실행 폴더에 최근 600 s 안에 쓰인 파일이 있고 마지막 모델
  (`model_{시작 + max_iterations - 1}.pt`, params/agent.yaml: biped 28995, roll 25594)이 아직 없으면 `provisional: true`
  (계산 경로·인터페이스 시험용, 품질 판정 금지). 학습이 끝난 뒤 `--policies roll biped --skip-scene`으로 다시 내보내면 자동으로
  `provisional: false`. 중간 체크포인트를 최종으로 쓰려면 `--checkpoint biped=경로 --final`. 예전 배포는 처음 내보낼 때 `models/old_<mode>.*`로 한 번 남긴다.
- 내보낸 numpy 정책을 torch 추론 정책과 바로 비교한다 (무작위 입력 + env 관측 40스텝, 1e-4 넘으면 실패).
  결과: walk 2.4e-6, roll 4.8e-6, biped 3.6e-6, posture 2.9e-6.
- json 값: 관측·행동 구조는 지금 코드 env 설정, 학습 때 실제 값은 각 실행의 `params/env.yaml`로 교차 확인
  (다르면 env.yaml 값을 쓰고 `warnings`에 남김).
- **명령 범위 = 체크포인트 iteration 시점의 커리큘럼 상태** (SPEC 7장): walk 보행 패턴 상한은 텐서보드의 그 iteration 이하 마지막 값,
  biped·roll은 텐서보드 진행도를 그 iteration에서 읽어 학습 커리큘럼과 같은 식으로 twist·duty·주파수·스윙·제자리 걸음 범위를 다시 만든다
  (json `commands.curriculum`: 진행도·로그 값·식 매개변수). 런타임 `CommandLimiter`가 이 범위로 자르므로 체크포인트가 보지 않은
  명령이 들어가지 않는다. 지금: biped it 28200 진행도 0.88 (걷기 명령은 끝 값, 외란 단계) → twist ±0.1/±0.05/±0.5,
  roll it 24800 진행도 1.0 → |vx| 0.4~1.0, |wz| ≤ 0.8. (예전 json은 끝 값을 박아 두어, 검토 때의 biped it 27000(진행도 0.43,
  |vx| ≤ 0.029)·roll it 23400(진행도 0.52, vx 상한 0.824)에 학습 밖 명령을 허용했다.) 진행도 < 1이면 내보내기 경고.
- **관절 목표 범위** `action.target_clip` = 학습 env의 `JOINT_TARGET_CLIP` (walk `JointPositionAction.clip`: 기준 자세 + 0.4a 뒤,
  모드 정책 `target_clip`: δ 혼합 뒤, `target_clip_order`에 순서 기록). 런타임 `ActionMapper.process`가 같은 순서로 자르고,
  서보 Min/Max Position Limit(servo.yaml `position_limits_rad`)도 같은 값이어야 한다 (SPEC 6.3, 10.2).
- **관측 지연** `obs.train_delays` (항목별 min/max lag·다시 뽑는 주기, 단위 정책 스텝 20 ms): 중력 0~1 (64 스텝마다),
  관절 속도 1 고정. 기록만 한다: 런타임은 실기 센서 지연 위에 다시 더하지 않는다 (관절 속도만 `obs.joint_vel_pad_steps`, SPEC 3.3).
  명령 지연 `servo.command_delay` (2~6 물리 스텝, 유지 0.9), 게인·전원 DR `servo.gain_supply_dr`도 env.yaml에서 기록.
- 장면: 학습 env의 MjSpec + 학습 sim 옵션(dt 0.005, implicitfast, elliptic, impratio 10, 반복 10/20, ccd 100).
  내보낸 XML을 다시 읽은 모델이 학습 env의 `mj_model`과 모든 수치 배열·옵션에서 같음을 확인했다 (시각용 site 크기만 다름).
- `--onnx`: ONNX도 쓴다 (선택, 실기에서는 쓰지 않음).

## 2. 런타임이 학습과 같은지 확인

```bash
env -u PYTHONPATH ~/miniconda3/envs/mjlab/bin/python deploy/tools/check_runtime_against_sim.py --policy all
env -u PYTHONPATH ~/miniconda3/envs/mjlab/bin/python deploy/tools/check_runtime_against_sim.py --policy stood_up --hold-steps 8
```

mjlab play env를 굴리면서 런타임 코드(CommandLimiter -> GaitClock -> ObsBuilder -> NumpyPolicy -> ActionMapper)를
실기에서 얻을 수 있는 값(루트 쿼터니언, 편향 포함 엔코더 각·속도, 명령)만으로 돌려 비교한다 (8 env, 150스텝).
기준 sim: 관절 목표 자르기 = 학습 값 (json target_clip과 env 설정이 같은지 확인), **관측 지연 끔** (런타임 기본 = 학습 관측 정의를
지연 흉내 없이), 계산 경로 비교라 시간 종료 말고 종료 조건 끔. 관절 속도 패딩(`joint_vel_pad_steps=1`) 경로는 tests b가 확인한다.

| 정책 | 관측 최대 오차 | 행동 (numpy 런타임 vs torch) | 관절 목표 | 명령 자르기가 바꾼 양 |
|---|---|---|---|---|
| walk | 8.4e-6 | 4.8e-6 | 1.9e-7 | 0 |
| roll (PROVISIONAL it 24800) | 1.3e-5 | 4.8e-6 | 7.6e-7 | 0 |
| biped (PROVISIONAL it 28200) | 1.4e-5 | 2.8e-5 | 6.8e-7 | 0 |
| posture | 3.5e-7 | 3.3e-6 | 2.7e-7 | 0 |

FK (발바닥 site·패드 중심·발바닥 법선) vs MuJoCo: 8.3e-7 m 이내. FK 평지 몸통 높이 vs 참값: 평균 1.0~1.3 mm.
biped는 play 설정의 커리큘럼이 진행도 0부터 다시 시작해 쉬운 명령을 뽑으므로, 확인 도구가 **json 명령 범위**(체크포인트 시점 진행도로
다시 만든 값, 1장)로 고정한다 (예전: 끝 값을 박아 둠).

stood_up (재학습 posture, 5족 엎드림에서 일어서기, tests e 160회, 엔코더 편향 ±0.02): 참값(접촉 센서·루트 속도) 성공 100%.
런타임 대리값(FK 높이·FK 접지·추정기 속도·자이로)도 100%, 순간 조건 일치 99.6%. hold 5스텝이면 참값과 중앙 0.00 s(먼저 판정 16회),
hold 8스텝이면 중앙 0.06 s 늦고 거짓 양성 0·놓침 0. 불일치는 거의 다 FK 접지 대리값(27.9%)·추정기 속도(4.6%)에서 생긴다.
그래서 `runtime.yaml`의 `stood_up_hold_steps`를 8로 둔다 (학습 값은 5).

## 3. sim2sim

```bash
# 권장: MuJoCo 3.11 (학습과 같은 엔진, 액추에이터 = XML의 dcmotor 그대로)
env -u PYTHONPATH ~/miniconda3/envs/mjlab/bin/python deploy/run.py --backend sim --scenario standup
env -u PYTHONPATH ~/miniconda3/envs/mjlab/bin/python deploy/run.py --backend sim --scenario walk --viewer --realtime
env -u PYTHONPATH ~/miniconda3/envs/mjlab/bin/python deploy/run.py --backend sim --scenario full --log /tmp/full.npz
# MuJoCo 4.0.1 (mujoco env): 액추에이터 식을 파이썬에서 계산 (아래 설명)
env -u PYTHONPATH ~/miniconda3/envs/mujoco/bin/python deploy/run.py --backend sim --scenario roll
# 여러 seed 요약
env -u PYTHONPATH ~/miniconda3/envs/mjlab/bin/python deploy/sim2sim/evaluate.py --scenario all --seeds 16 --jobs 12
```

- 시나리오 (`unistar_runtime/teleop.py SCENARIOS`): `walk` (엎드림 -> ripple 전진·옆·회전 -> wave -> 정지),
  `standup` (일어서기 -> 2족 서기 -> 제자리 걸음 -> 걷기 -> 눕기), `roll` (ROLL_POSE로 세워 시작 -> 구르기·회전 -> 정지),
  `full` (보행 -> 일어서기 -> 2족 -> 눕기 -> 보행), `stdin` (직접 입력).
- 옵션 (`run.py`와 `sim2sim/evaluate.py` 같음): `--delay-ms 10-30` + `--delay-hold 0.9` (명령 지연 = 학습 DR: 물리 스텝마다 확률 0.9로
  유지, `20`이면 고정), `--delay-reset-zero` (명령 지연을 학습 리셋처럼 0에서 시작, SPEC 2장), `--vel-lag-ms` (관절 속도 센서 지연:
  run.py 기본 20 = 학습 1 정책 스텝, evaluate.py 기본 30 = 실기 XL330 예상), `--grav-lag-ms 0` (IMU 지연),
  `--encoder-bias 0.02` (관절마다 영점 오차 U(±b)), `--seed`, `--start prone|biped|roll`,
  `--set machine.stood_up_hold_steps=5 obs.joint_vel_pad_steps=auto` (runtime.yaml 덮어쓰기; `auto` 패딩은 `--vel-lag-ms`로 정책별로
  고른다), `--log 파일.npz`.
- 백엔드는 하드웨어와 같은 메서드(`read / write_goal / set_p_gain / set_torque / advance`)만 제공하므로 `loop.py`는 그대로 돈다.
  학습과 같게: 관절 목표 20 ms 고정 + 물리 4스텝, 명령 지연 2~6 물리 스텝(유지 0.9), 엔코더 좌표로 읽고 쓰기(목표 - b), 중력은 루트 자세,
  자이로는 IMU site 센서. **센서 지연은 백엔드가 물리 지연으로 넣는다** (런타임은 지연을 흉내 내지 않는다). 위치 차분 속도
  `joint_vel_fd`도 실기처럼 만든다 (안전 감시 과속 보조 판정).
  Present PWM = 모터 전압(dcmotor와 같은 식, 지연된 목표 기준) / 5 V x 885 (정수) → 런타임 부하 감시가 실기와 같은 경로로 돈다.
  서보 전류 = 토크 / Kt (상 전류), 온도·전압은 정상값. 참값 `truth_torque_em` = 자르기 전 모터 토크, `truth_torque` = MuJoCo actuator_force.
  **주의**: PWM과 `truth_torque_em`은 같은 V에서 만들어서 그 둘의 일치는 역산 **일관성 검사**일 뿐이다 (실기 PWM의 뜻은 `hw_check.py
  pgain`·`thermal`로만 확인된다). MuJoCo 3.11에서는 actuator_force(dcmotor가 직접 계산)와의 비교가 조금 더 독립적이다.
- **MuJoCo 4.0.1의 dcmotor는 의미가 바뀌었다**: 3.11 XML을 그대로 쓰면 '위치 입력' 표시가 `gainprm[8]`에서
  `input="pos"` 속성으로 옮겨졌고, 그렇게 고쳐도 힘 = kp·오차(역기전력 없음)라 다른 서보가 된다.
  그래서 4.x에서는 액추에이터를 `<motor>`로 바꾸고 3.11 dcmotor와 같은 식
  `V = clip(kp·e, ±5 V), τ = clip(Kt/R·(V - Kt·ω), ±0.52)`를 물리 스텝마다 파이썬에서 계산한다.
  첫 스텝은 3.11과 정확히 같고, 역기전력이 명시적이라 0.4 rad 사인 개루프에서 0.02 rad 정도 차이가 난다.
  같은 파이썬 모터로 3.11과 4.0.1을 비교하면 접촉까지 같았다.

### 최종 시험 (2026-11-28 저녁: 걷기 v4 model_19993, 롤링 v2 model_25594, 2족 v3 model_32993, 자세 v2 model_13496)

`bash deploy/tests/run_all.sh` 전체 통과 (a·b·c·d 기준값·e·f·d_timing·d_sim2sim 3.11/4.0.1·d_lag_sweep). 실기 운영점(관절 속도 30 ms, 명령 지연 10~30 ms):

| 경우 (8 seed) | MuJoCo 3.11 | MuJoCo 4.0.1 |
|---|---|---|
| 엎드림 → 걷기, 정지 5 s → vx 0.15 | 8/8, 0.126 m/s, 정지 중 몸통 0.001 m/s | 8/8, 0.124 m/s |
| 엎드림 → 일어서기 → 2족 5 s | 8/8 | 8/8 |
| 롤링 vx 0.6 → 정지 (떨어뜨림 / 땅에 선 정지 출발) | 8/8 0.683 m/s / 8/8 0.682 m/s, 정지 뒤 0.000 m/s | 통과 |
| 토크 켤 때 부드러운 시작 (HOLD) | 관절 최고 1.4 / 1.8 rad/s | 통과 |

- 2족 관절 속도 지연 sweep (32 seed): 20·25·30·35·40 ms 모두 넘겨받은 뒤 5 s 서 있음 100% -> `models/biped_vel_lag_limit.json` 40 ms
  (실기 상한 = min(machine.biped_max_vel_lag_ms 35, 40) = 35 ms). XL330 예상 30 ms는 학습(20~40 ms 무작위)·검증 범위 안.
- `machine.walk_idle_rest_s` 기본 0 (끔): 걷기 v4는 정지 명령에서 다섯 발로 서고(최대 관절 RMS 0.18 N·m) 옛 yaw 한계 버팀이 없다.
- 시험 쪽 수정: 리셋이 연달아 난 env는 δ·목표 비교에서 제외, `obs_delays="train"`은 json 학습 지연을 env에 넣음
  (롤링 v2는 관절 속도 1 스텝 고정으로 학습), 패딩 1 비교는 1 스텝 고정 지연과, `auto` 패딩은 정책 json 학습 지연 범위 기준.

### sim2sim 결과 (2026-11-28 재학습 체크포인트: walk 14996, posture 11497, roll 24800·biped 28200은 PROVISIONAL)

`tests/test_d_sim2sim.py` 8 seed (시작 yaw·지지 쌍·위상 seed마다 다름). 판정 조건 = **실기 운영점**: 명령 지연 10~30 ms(유지 0.9),
관절 속도 센서 지연 **30 ms** (servo.yaml `velocity_lag_ms` 미측정 → BAM XL330 예상값), 정책별 패딩 runtime.yaml 그대로 (모두 0),
stood_up hold 8. 학습 조건(관절 속도 20 ms)은 정보 실행. biped·roll은 **PROVISIONAL** (학습 중 체크포인트, 그 구간 품질은 정보).

| 경우 | 3.11, 운영점 30 ms (판정) | 4.0.1, 운영점 30 ms (판정) | 3.11, 학습 조건 20 ms (정보) |
|---|---|---|---|
| walk (정지 2 s -> HOLD, vx 0.15) | SAFE 0/8, vx 0.104 m/s, 부하 RMS 최대 0.16 N·m | SAFE 0/8, 0.103 m/s | SAFE 0/8, 0.103 m/s |
| walk_idle0 (정지 명령 5 s를 walk 정책으로) | SAFE 0/8, 정지 중 0.003 m/s, 모터 0.52 초과 0% | SAFE 0/8 | SAFE 0/8 |
| standup [posture 구간] | 넘겨주기 8/8 (중앙 1.11 s), SAFE 0, 과속 0 | 8/8 (1.12 s) | 8/8 (1.08 s) |
| standup [biped 구간, PROVISIONAL] | 5 s 서 있음 **5/8** | 7/8 | 8/8 |
| roll (PROVISIONAL, 0.23 m 낙하 시작) | 생존 8/8, vx 0.6 -> 0.70 m/s, 정지 뒤 0.001 m/s | 8/8, 0.71 m/s | 8/8, 0.71 m/s |
| roll_settled (땅에 선 시작 = 실기 진입 경로, PROVISIONAL) | 생존 8/8, 0.70 m/s | 8/8, 0.71 m/s | 8/8, 0.71 m/s |
| soft_limp_walk / spread | HOLD 최고 1.38 / 1.77 rad/s, 0.31 / 0.70 A | 1.35 / 1.87 rad/s, 0.30 / 0.69 A | 1.41 / 1.78 rad/s |

결과 줄: 3.11 `PASS`, 4.0.1 `PASS` (정보: standup biped 구간). 관절 최고속도 중앙 9.2~10.4 rad/s, 위치 차분 속도 최대 11.0, 10.8 초과 스텝
0~0.1%, 추론 중앙 0.5 ms (이 PC, 루프 계산 전체). roll_settled는 roll 재학습(땅에 선 시작 37.5%)으로 이제 판정 경우다 (예전 5/8 넘어짐).

**관절 속도 센서 지연 민감도** (정보, 16 seed, 정책별 패딩 기본값):

| 관절 속도 지연 | 0 ms | 10 ms | 20 ms (학습) | 30 ms (실기 예상) | 40 ms | 10 ms + 패딩 1 모두 (= 30 ms) |
|---|---|---|---|---|---|---|
| standup 5 s 서 있음, 3.11 | 16/16 | 14/16 | 16/16 | 10/16 | 9/16 | 10/16 |
| standup 5 s 서 있음, 4.0.1 | - | - | 15/16 | 14/16 | 8/16 | - |
| walk vx (3.11) | 0.129 | 0.108 | 0.102 | 0.104 | 0.106 | 0.104 |
| roll / roll_settled 생존 (3.11, 4.0.1) | 16/16 | 16/16 | 16/16 | 16/16 | 16/16 | 16/16 |

- biped 지연 상한 sweep (`--lag-sweep`, 32 seed, standup '5 s 서 있음 >= 85%'): 3.11 0/10/20/25/30/35/40 ms → 100/94/100/**84**/72/62/62%,
  4.0.1 → 100/100/97/**81**/75/53/47% → 상한 **20 ms** (biped it 28200, PROVISIONAL) → `models/biped_vel_lag_limit.json`.
  실기 런타임은 이 체크포인트로는 biped가 보는 지연 20 ms까지만 biped(일어서기 포함)를 허용한다 (실기 XL330 예상 30 ms면 보류).
- posture(일어서기·넘겨주기)는 0~40 ms에서 넘겨주기 100% (4.0.1 40 ms만 15/16). walk·roll은 지연에 둔감.
- 패딩: 10 ms + 모든 정책 패딩 1(= 30 ms)은 biped 10/16, 정책별 기본(biped 0)은 14/16 → runtime.yaml `joint_vel_pad_per_policy.biped: 0`.
- 명령 지연 리셋 과도 구간 (`--delay-reset-zero`, 학습 리셋처럼 0에서 시작): 관절 속도 20 ms에서 standup 32/32 (기본 32/32와 같음).
- 부하 (PWM 추정, 3.11 운영점): 10 s 창 RMS 최대 walk 0.16 / standup 0.16 / roll 0.18 / roll_settled 0.21 N·m, 모터 토크(자르기 전)
  0.52 초과 스텝 walk 0% / standup 0.67% / roll 0.02% / roll_settled 0.28%, 멈춤(|τ| > 0.45 또는 PWM 포화) 최장 연속 0.12 / 0.46 / 0.34 /
  0.76 s (멈춤 고장 3 s). 추정 - torque_em 중앙 0.0002~0.004 N·m (**같은 V에서 만든 값이라 일관성 검사**), 추정 - MuJoCo actuator_force
  (|F| < 0.5) 중앙 0.0002~0.006 / 95% 0.03~0.05 N·m.

예전 체크포인트 결과(이전 README)는 git 이력과 `models/old_*` 참고.

## 4. 런타임 구조

### 한 루프 (50 Hz, SPEC 2장)
0. 신호 깃발(SIGINT·SIGTERM·SIGHUP) 확인 -> 있으면 e-stop, 토크 끔 확인 후 종료.
1. 센서 읽기: 서보 PWM·전류·속도·위치 (124~135 12 byte 한 번: 펌웨어 v46 이상이면 Fast Sync Read, 아니면 Sync Read,
   시간 초과 6.48 / 7.45 ms로 직접 설정) -> 바로 뒤 IMU 최신 값 (별도 스레드).
2. 안전 검사 (`SafetyMonitor`, PWM 부하 감시 포함) -> 고장이면 SAFE.
3. 조종기 -> 상태 기계 (넘어짐·stood_up·자세 도착 판정, 정책 전환). 조종기 오류는 경고만.
4. 정책 상태: 명령 자르기 -> 위상 시계 갱신(활성화 직후 스텝은 진행 없음) -> 프레임 -> 이력 -> 추론 -> 관절 목표 -> 한계 자르기.
5. Goal Position Sync Write (결과 확인, 연속 2회 실패면 SAFE).
6. 정비: 10루프마다 느린 묶음(전압·온도 / Torque Enable~Hardware Error / Bus Watchdog)을 한 루프에 하나씩 — Goal 쓰기 뒤라 관측 나이·명령
   지연에 안 들어간다. 묶음별 마지막 성공 시각을 기록한다.
7. 20 ms 박자 맞추기 (읽기·계산·쓰기·주기·정비·IMU 나이 통계를 5 s마다 출력, 끝에 최고 속도·IMU 나이·최저 전압·부하 정리).

토크 켜기(시작·SAFE 해제, `HardwareBackend.torque_on`): Bus Watchdog 0 → 5 (오류 해제) → P → Goal = 잰 자세 → Goal 다시 읽어 확인 →
토크 켬 → Torque Enable 다시 읽어 15개 확인. 워치독 오류 동안 Goal 쓰기는 버려지므로 해제가 먼저다.

추론은 BLAS 1스레드로 돌린다 (`run.py`가 설정). 여러 스레드면 50 Hz 루프에서 잠든 스레드를 깨우느라 이 PC에서도 평균 9.5 ms가 걸렸다 (1스레드 0.34 ms).

### 상태 기계 (`transitions.ModeMachine`, 학습된 전환만 자동)

```
시작/SAFE 해제 -> HOLD(walk 자세: 목표 = 잰 자세 고정, P 150 -> 1000 (1 s) -> P 1000으로 1 rad/s 보간 -> 0.5 s 대기)
HOLD(walk) --walk--> WALK                 HOLD(walk) --biped--> STAND_UP (posture 정책, 2족 모드)
STAND_UP --stood_up 8스텝--> BIPED        (넘겨주기: δ = 지금 관절각, 행동 0, 이력 = 지금 프레임, 위상·지지 쌍 이어받기, twist 0)
BIPED --rest/walk--> LIE_DOWN (posture, 5족 모드) --엎드림 도착--> HOLD(walk) --walk--> WALK
WALK --rest/biped--> HOLD(walk)           WALK에서 정지 명령 2 s -> HOLD (yaw 한계 버팀 방지), 명령 오면 WALK
STAND_UP 6 s 초과 -> LIE_DOWN             STAND_UP <-> LIE_DOWN 은 같은 posture 정책 안 모드 전환
HOLD(roll 자세, 원판이 서 있음) --roll--> ROLL (allow_roll일 때만)   ROLL --그 외--> HOLD(roll) (사람이 회수)
넘어짐(정책별 학습 종료 조건)·안전 고장·e-stop -> SAFE (토크 끔) --reset--> HOLD
```
- 정책 활성화는 리셋과 같게 한다 (SPEC 8.1): 행동 버퍼 0, δ = 측정 관절각 - WALK_POSE, 이력 30칸 = 지금 프레임, 위상 U(0,1)·지지 쌍 무효.
- posture 정책에는 조종 명령을 넘기지 않는다 (twist·clock 0 고정, 권장 f·duty).
- HOLD는 정책이 아니라 관절 공간 직선 보간 + 자세 유지다 (Open Duck `turn_on`처럼 시작·대기용, 발 궤적 지정 아님).
- 넘어짐 판정: walk 기울기 > 60°, biped |g - d_k| > 0.7, roll |g_z| > 0.85, 공통 뒤집힘 g_z > 0.7.

### 안전층 (`SafetyMonitor`, `config/runtime.yaml safety`, SPEC 10.4·10.6)
- 관절 목표를 학습 범위(json target_clip = 서보 Min/Max Position Limit) ∩ URDF 한계로 자르기 (서보 쓰기 tick도 같은 범위로).
- 관절 속도: Present Velocity > 10.8 rad/s 3스텝 연속 또는 > 12 rad/s 1회 → SAFE. **위치 차분 속도**도 10.8 rad/s 3스텝 연속 → SAFE
  (12 rad/s 1회는 경고: 위치 값 한 번 튐). Present Velocity는 펌웨어 필터로 약 30 ms 늦고 짧은 튐이 깎인다.
- 온도 60 °C 경고 / 65 °C 고장. 전압: 4.6~5.2 V 밖이면 경고, **1 s 넘게 이어지면** 고장, 4.3 V 미만·5.8 V 초과는 바로 고장
  (학습 전원 DR 4.6~5.1 V; 한 번 읽힌 강하로 2족 중 토크를 끄지 않게). 관절별 최저 전압 기록.
- **PWM 부하 감시** (`servo_load.py`: I_ph = (PWM/885 x Vin - Ke ω)/R, τ = Kt I_ph): 10 s 창 RMS > 0.25 N·m 경고, |τ| > 0.4 N·m 2 s 경고,
  |τ| > 0.52 역구동 기록, **멈춤 고장: |τ| > 0.45 N·m 또는 PWM ≥ 95%가 3 s** (sim2sim 최장 0.82 s), 1차 열 모델 기록.
  Present Current는 입력 쪽 전류(실기 확인 전 가정)라 기록만. 펌웨어 보호 Shutdown = 53 (과부하·과열·전압·전기 충격)을 매 부팅 쓰고 확인.
- Hardware Error ≠ 0, Bus Watchdog 오류(-1), **토크 켠 동안 워치독 ≠ 5 또는 Torque Enable 0인 서보 (서보 리셋·전원 순간 끊김)**,
  Sync Read·Sync Write 2회 연속 실패, **느린 묶음 하나라도 1 s 넘게 못 읽음**, IMU 0.1 s 넘게 갱신 없음 (25 ms 넘게 5스텝이면 경고,
  나이는 매 스텝 로그), 루프 주기 25 ms 경고 / 40 ms 고장, 행동·목표 NaN, IMU 규약 감시(조용할 때 g_b vs 가속도계 > 10° 0.2 s /
  움직일 때 g_b 변화 vs 자이로 적분), e-stop(조종기 `estop`, Ctrl-C·SIGTERM·SIGHUP, 표준입력 EOF).
- 고장이면 모든 서보 토크를 끈다 (0.9 kg 로봇이라 주저앉아도 된다). 토크 끔은 Torque Enable을 다시 읽어 15개 모두 0일 때까지
  매 루프 다시 보낸다. 원인 확인 후 조종기 `reset`.
- 실기 시작 거부: servo.yaml 위치 한계 ≠ json target_clip, servo.yaml `position_p_gain` ≠ runtime.yaml `p_high`.
  정책 보류: `imu.verified: false`(모든 정책), biped가 보는 관절 속도 지연이 미측정·허용 상한 초과 (biped·일어서기).
- **서보 5 V 전원에 물리 차단 스위치를 단다** — 위 경로는 모두 파이썬 프로세스 하나에 달려 있다 (프로세스가 죽으면 Bus Watchdog 100 ms 뒤
  서보가 멈출 뿐 토크는 켜져 있다). 표준입력 조종기는 잘못된 줄(오타 목표·숫자 아닌 값·모르는 칸)을 버리고 알린다. 선택: `teleop.stdin_keepalive_s`.

## 5. 실기 (Raspberry Pi Zero 2 W)

설치와 실행:
```bash
# Pi: deploy/ 폴더 전체(models 포함, 약 35 MB)를 복사
sudo apt install python3-numpy python3-serial python3-yaml     # (yaml은 없어도 됨)
pip3 install dynamixel-sdk
python3 deploy/tools/hw_check.py bench           # 정책 추론 시간 (20 ms 예산 확인)
python3 deploy/run.py --backend hw --scenario stdin --log run1.npz
#   입력 예: walk gait=ripple vx=0.1 | biped | biped step_in_place=1 | rest | estop | reset | quit
```
`--log`는 float32 청크(1500 스텝 = 30 s, `--log-chunk-steps`)를 `run1.npz.parts/`에 쓰고 끝에 `run1.npz` 하나로 합친다
(메모리: 청크 약 2 MB + 병합 때 가장 큰 키, 30 분 약 30 MB. 파일 약 0.8 kB/스텝 압축 = 약 2.4 MB/분). 예전처럼 메모리에 쌓지 않으므로
Pi Zero 2 W(512 MB)에서 긴 실행도 OOM 위험이 작다 (OOM SIGKILL은 토크 끔을 건너뛴다). 끝나기 전에 죽으면 `.parts/`의 청크가 남는다.

### 하드웨어에 남은 일 (순서대로)
0. **전원 배선 (필수)**:
   - 서보 5 V는 Cincon 5 V/30 A에서 **따로 분배**한다 (분배 단자/버스바에서 다리마다 한 가지). OpenRB-150 DYNAMIXEL 포트 전원은
     정격 3 A인데 XL330 15개는 보통 약 6 A, 멈춤(stall) 때 최대 약 22 A (15 x 1.47 A)를 먹는다.
   - **OpenRB-150 → 서보 버스 선은 DATA와 GND만** (3핀 TTL: 1 GND, 2 VDD, 3 DATA — 2번 VDD 선을 빼거나 끊은 선을 만든다).
     일반 3핀 선을 쓰면 Cincon 5 V가 OpenRB-150 DXL 포트 VDD로 이어져 보드 전원(Pi의 USB 5 V)으로 역류할 수 있다.
     처음 전원 넣기 전 멀티미터로 **OpenRB-150 DXL 포트 VDD ↔ 서보 버스 VDD 사이가 끊겨(open) 있는지** 확인한다.
   - OpenRB-150 자체는 Pi의 USB로만 전원 (VIN·단자대에 외부 전원 넣지 않음, 전원 선택 점퍼는 USB/VIN 쪽 = 단자대(VIN(DXL)) 쪽 아님:
     ROBOTIS e-manual "power source jumper"). DXL 포트 전원 FET는 켜지 않아도 된다 (VDD 선이 없으므로).
   - Pi Zero 2 W·OpenRB-150은 서보와 다른 5 V 가지로 (같은 Cincon이면 출력 단자에서 바로 따로 뽑은 선, 서보 배선과 한 선을 같이 쓰지 않음):
     멈춤 22 A·제동 때 역기전력 전류가 흐르는 선의 전압 강하·튐이 Pi 쪽에 들어가지 않게.
   - 접지는 분배 단자 한 점에서 별 모양 (Cincon GND → 분배 단자 → 다리별 GND, Pi·OpenRB GND도 그 점으로). 서보 귀환 전류가 USB·TTL
     접지로 흐르면 데이터가 깨진다.
   - 다리 가지마다 퓨즈 (예: 5 A 지연형). XL330 데이지 체인은 앞 서보 커넥터(JST EH, 약 3 A)로 뒤 서보 전류가 지나간다:
     다리 3개 멈춤이면 약 4.4 A → 다리마다 첫 서보까지 굵은 선(예: 20~22 AWG)으로 직접 넣거나 서보마다 따로 넣는다.
   - 분배 단자에 큰 커패시터 (예: 1000~2200 µF / 10 V 이상 전해 + 세라믹): 제동(역구동) 때 되돌아오는 전류로 버스 전압이 튀는 것을 줄인다
     (런타임 전압 상한 5.2 V 경고, 5.8 V 즉시 고장).
   - 서보 5 V 분배선에 물리 차단 스위치 (4장). 4S LiPo 저전압 차단은 따로 (8). 첫 보행 때 로그의 관절별 최저 전압(`voltage_min_seen`)으로
     배선 전압 강하를 확인한다 (4.6 V 아래로 내려가면 학습 전원 DR 밖).
1. **servo.yaml 채우기** (`TODO` 칸): 포트, 관절별 ID·방향 부호·영점. **보레이트는 1 Mbps 고정** (OpenRB-150 DYNAMIXEL 포트 최대 1 Mbps,
   `usb_to_dynamixel` 예제도 1 Mbps까지 → 2~4 Mbps로 올리지 않는다. 서보 Baud Rate(8) = 3, 런타임이 확인).
   - `hw_check.py scan` -> 15개 응답 확인 (공장값 Return Delay 250이어도 읽힌다. 먼저 위치 관련 EEPROM을 런타임 값으로 맞춘다).
   - `hw_check.py regs` -> 시작 레지스터(모드 3, Return Delay 0, Drive Mode 0, Homing Offset 0, PWM Limit 885, PWM Slope 140, Startup 0,
     온도 70, Shutdown 53, Goal PWM 885, P/I/D 1000/0/0, FF 0, 프로파일 0, Min/Max Position Limit = 학습 관절 목표 범위, 워치독)를 쓰고
     다시 읽은 표. 런타임도 매 부팅 같은 설정을 쓰고 다시 읽어 확인한다. (영점을 아직 안 넣었으면 위치 한계 tick은 임시 영점 기준이다:
     영점을 넣은 뒤 다시 `regs`.)
   - `hw_check.py zero` (관절 0 자세 = 다리를 몸통 평면에서 방사 방향으로 곧게, 또는 `--pose walk`로 WALK_POSE 지그) -> 출력된 `[ID, 부호, 영점]`을
     servo.yaml에. 읽기 전에 Operating Mode 3·Drive Mode 0·Homing Offset 0으로 맞춘다 (다른 도구로 역방향·Homing Offset을 바꿔 둔 서보에서
     예전 값으로 잰 영점은 부팅 뒤 조용히 틀린다). 영점 오차 ±0.02 rad(±13 tick) 안이어야 학습 범위. 그다음 `regs`를 다시.
   - `hw_check.py wiggle` -> 관절마다 +0.1 rad가 URDF 방향(yaw 위에서 반시계, pitch·knee 다리가 아래로)인지 확인, 아니면 servo.yaml 부호 -1
     (서보 Drive Mode 역방향은 쓰지 않는다).
   - 위치 모드(0~4095)에서 관절 범위가 끝을 넘지 않게 영점이 2048 근처인지 확인 (넘으면 런타임이 레지스터 설정을 거부한다).
   - 서보 위치 한계(servo.yaml `position_limits_rad`)가 json `target_clip`과 다르면 런타임이 시작하지 않는다.
   - 서보 하나를 켜는 도구(wiggle·pgain·vel_lag·thermal·backlash·cmd_delay)는 지금 위치가 서보 위치 한계 안일 때만 켠다 (밖이면 손으로 안쪽으로).
2. **P gain 나눗셈 확인 (필수)**: `hw_check.py pgain yaw_1` -> PWM/오차 ≈ 3.9면 학습 모델과 같음(256), ≈ 7.8이면 128이라
   **servo.yaml `registers.position_p_gain`과 runtime.yaml `gains.p_high`를 둘 다 500으로** (한쪽만 바꾸면 런타임이 시작을 거부한다:
   P 값이 두 곳이라 한쪽만 바꾸면 학습 강성의 2배로 돈다).
3. **IMU (myAHRS+)**: 줄 형식(`$QUATIMU,seq,qx,qy,qz,qw,ax,ay,az,gx,gy,gz,...`, 쿼터니언 x·y·z·w 순서)과 체크섬
   ('*' 앞 모든 글자 XOR)은 Withrobot SDK 소스(`myahrs_plus.hpp`)로 맞췄다. 포트·보레이트·초기화 명령·단위(g, deg/s)·월드 '아래' 방향은
   **장치로 확인하지 못한 추정값**이다. `hw_check.py imu --tilt`(수평 / +x_b 아래 / +y_b 아래 / 90° 돌려 +x_b 아래:
   부호 + 가속도계와 5° 안)를 통과하면 `runtime.yaml imu.verified: true`로 바꾼다. **false면 실기 런타임은 정책을 시작하지 않는다**
   (수평에서는 켤레 쿼터니언도 g_b = (0,0,-1)이라 기울여야 보인다). 안 맞으면 `fields`·`mount_rpy_deg`·`down_world`를 고친다.
   정적 오차가 학습 잡음 ±0.03(성분당)보다 작아야 한다. IMU 나이(`hw_check.py imu`의 '나이', 실기 로그 `imu_age`)가 학습 중력 지연
   0~20 ms 안인지 본다 (런타임은 25 ms 넘게 5스텝이면 경고).
4. **Bus Watchdog**: 기본 5 (100 ms). 런타임이 토크 켜기 전마다 0 -> 5로 다시 쓰고 확인, 정비 주기마다 읽어 -1이면 SAFE, 토크 켠 동안
   5가 아니면(서보 리셋) SAFE. hw_check 도구는 0으로 쓴다. **`hw_check.py commtime`**: 빠른 읽기(124~135) 시간을 Fast Sync Read / 보통 Sync Read 둘 다 재고
   (펌웨어 v46 이상이면), 응답 없는 ID 하나가 섞였을 때 비용(< 약 8 ms여야 1회 실패가 SAFE 없이 넘어감). `scan`은 서보별 펌웨어 버전을 보여 준다.
4b. **관절 속도 지연 (biped 전 필수)**: `hw_check.py vel_lag pitch_1` (다리를 들고, 1·2·3 Hz 사인) -> `servo.yaml velocity_lag_ms`.
   정책별 패딩: walk·roll·posture는 측정 < 10 ms면 1 (`auto`가 같은 규칙), biped는 0 (`obs.joint_vel_pad_per_policy.biped: 0`).
   biped가 보는 지연(측정 + biped 패딩 x 20 ms)이 없거나 허용 상한(min(35 ms, sim2sim 측정 `models/biped_vel_lag_limit.json`), 측정 없으면
   20 ms)을 넘으면 런타임이 biped(일어서기 포함)를 보류한다. 지금 biped(it 28200, PROVISIONAL)의 sim2sim 상한은 20 ms라 실기 예상 30 ms면
   보류된다 → 학습이 끝난 biped로 `tests/test_d_sim2sim.py --lag-sweep` 다시, 그래도 낮으면 관절 속도 지연 DR로 재학습 (7장).
4c. **발열·부하 시험대**: `hw_check.py thermal pitch_1 --offset 0.15 --seconds 600 --out th.npz` (멈춤 쇠·추·손으로 막아 정적 토크):
   온도·PWM 추정 토크·Present Current를 시간에 따라 기록, 65 °C에서 멈춤 (시험 서보 온도는 매번 따로 읽음, 읽기 10회 연속 실패나 PWM 포화
   10 s면 토크 끄고 멈춤), 1차 열 모델(R_th, τ_th)을 맞춰 `runtime.yaml safety.load.thermal_*`에 넣는다. Present Current가 입력 쪽
   (|I_ph| x duty)인지 상 전류인지도 비교해 출력 (PWM 추정의 뜻 확인).
4d. **백래시·데드 밴드**: `hw_check.py backlash knee_1 --amp 0.03` (다리를 들고): 같은 목표에 양쪽에서 들어간 위치 차.
   sim 모델 기대 24.6 mrad (쿨롱 마찰 / 정적 강성, P 1000). 훨씬 크면 백래시를 학습 DR에 넣어야 한다.
4e. **명령 지연**: `hw_check.py cmd_delay pitch_1 --step 0.05` (다리를 들고): 런타임 루프처럼 빠른 읽기 -> 추론 -> Goal 계단 Sync Write 뒤
   Present PWM 반응 시작까지 잰다. **센서 표본 -> Goal 반영 전체 지연**이 학습 명령 지연 10~30 ms(json `servo.command_delay`) 안인지 출력
   (밖이면 학습 DR 확인). PWM Slope(140)가 위치 모드에서 반응을 늦추는지도 여기서 보인다.
5. **추론 시간**: `hw_check.py bench`. 이 PC는 0.19 ms였고 Pi Zero 2 W는 메모리 대역 때문에 수 ms(정책당 가중치 8.6 MB)로 예상한다.
   읽기(1 Mbps에서 Fast 약 2.8 ms / 보통 약 3.8 ms) + 추론 + 쓰기가 20 ms 안이어야 한다.
6. **첫 시험 순서**: 로봇을 받침대에 올려 HOLD만 (토크·P 전환·한계 확인) -> 바닥 5족 HOLD -> WALK 저속 (wave 0.05 m/s) ->
   STAND_UP (넘어질 때 잡을 사람) -> BIPED 서기 -> 제자리 걸음 (짧게, 온도 감시) -> 눕기.
   매번 `--log`로 기록해 두고 sim2sim과 비교한다 (센서·관측 프레임·행동·목표·전류·PWM 추정·IMU 나이·위치 차분 속도가 들어 있다).
7. **ROLL**: 기본 금지 (`allow_roll: false`, 실기 점검 전). 2026-11-28 roll 재학습(`2026-11-28_13-05-52`)부터 학습 시작은
   땅에 선 정지 약 37.5% + 일어선 직후 25% + 0.23 m 낙하 약 37.5%라 땅에 선 채 시작하는 실기 경로가 분포 안이다
   (sim2sim `roll_settled` 3.11·4.0.1 8/8 생존, PROVISIONAL it 24800). 최종 체크포인트로 roll_settled가 판정 통과하고
   받침대·사람이 잡은 상태에서 점검한 뒤 `allow_roll: true` (또는 `run.py --allow-roll`).
8. **배터리 전압**: 서보는 5 V 레귤레이터 뒤 전압만 보인다. 4S LiPo 저전압 차단은 따로 둔다.

### Open Duck Mini에서 가져온 것 (SPEC 10.1)
위치 P만 쓰기 (D=0, 학습 값 P 1000 고정), 낮은 P에서 시작해 높은 P로 (`gains.p_low/p_high`),
관절 영점을 설정 파일로 관리, IMU를 별도 스레드에서 읽고 최신 값만 가져가기, 매 루프 읽기 -> 추론 -> 쓰기 후 남는 시간 대기와
주기 초과 경고, 관측·행동 기록(sim 재생 비교용), 학습에 없던 필터(행동 저역 통과·목표 속도 제한)는 넣지 않음, 모터 점검 스크립트.
**바꾼 것**: Open Duck `turn_on`(kp 2로 초기 자세 목표 -> 1 s -> kp 32 한 번에)은 XL330·unistar 무게에서 P 150 보간 중 0.3~0.8 rad 처졌다가
P 1000 계단에서 8 rad/s·1.4 A로 튀었다 (sim2sim). 그래서 목표를 잰 자세에 고정한 채 P를 1 s 동안 직선으로 올린 뒤 P 1000으로 보간한다.
Open Duck에 없는 것(추가): 온도·전압·하드웨어 오류·과속 감시, PWM 기반 부하·발열 감시, e-stop(신호·EOF 포함), 토크 끔 확인,
상태 패킷 시간 초과 직접 설정, 학습과 같은 관절 목표 범위 + 서보 위치 한계, 매 부팅 레지스터 쓰기·다시 읽기, Bus Watchdog(오류 해제 포함),
IMU 규약 감시·체크섬, 조종기 입력 검사. microduck(XL330 x14)에서: 124~135 한 번에 읽기(Fast Sync Read), Return Delay 0.

## 6. 알려진 한계 (SPEC 11장 + 이번 sim2sim)
- **biped·roll은 PROVISIONAL** (학습 중 중간 체크포인트): biped it 28200 (진행도 0.88), roll it 24800 (진행도 1.0). 품질 숫자는 학습이
  끝난 체크포인트로 다시 내보낸 뒤 잰다 (그때 provisional은 자동으로 false). 실기에는 쓰지 않는다.
- **biped는 관절 속도 지연에 약하다**: sim2sim 5 s 서 있음 20 ms 100% → 25 ms 81~84% → 30 ms 72~75% (32 seed). 실기 XL330 예상 약 30 ms.
  런타임은 체크포인트마다 잰 상한(지금 20 ms)까지만 biped를 허용한다. 학습이 끝난 biped로 다시 재고, 여전히 낮으면 재학습 (7장).
- 재학습 walk는 정지 명령에서도 부하가 작다 (sim2sim PWM 추정 RMS 최대 0.16 N·m). vx 0.15 명령에서 0.10 m/s (mjlab도 같음).
- stood_up은 대리값(FK 접지·높이, 추정기 속도)으로 판정한다. 평지 가정. 실기 로그로 `contact_eps`·hold 스텝을 맞출 것.
- 관절 목표 범위는 이제 학습에 들어 있다 (SPEC 6.3). 재학습 정책은 범위 끝을 자주 쓴다:
  실기 기구 멈춤이 범위보다 안쪽이면 멈춤 쇠를 미는 정지 토크가 생긴다 -> 첫 시험에서 확인 (멈춤 3 s면 SAFE).
- 학습은 리셋 직후 명령 지연 0~10 ms·중력 지연 0을 주로 봤다 (SPEC 2장·3.3, mjlab `DelayBuffer.reset`). 실기 활성화는 처음부터
  물리 지연이 있다. sim2sim(관절 속도 20 ms)에서는 일어서기 차이 없음 (32/32 vs 32/32).
- IMU 필터 동특성·장착 오차는 학습에 없다 (중력 관측 지연 0~20 ms만). 롤링(최대 약 4.8 rad/s 회전)에서 특히 확인 필요.
- 역구동 제동 토크(> 0.52 N·m)는 막을 수 없다 (위치 모드). PWM 감시가 기록한다. sim2sim standup에서 모터 토크 0.52 초과 0.4~0.7% 스텝.
- PWM 부하 추정은 실기 Present PWM·Present Current의 뜻이 e-manual·BAM과 같다는 가정 위에 있다 (sim2sim은 일관성 검사만).
- Fast Sync Read가 OpenRB-150 브리지·서보 펌웨어에서 되는지 실기 미확인 (`auto`가 실패하면 보통 Sync Read로 바꾼다).
- roll은 (예전 체크포인트) 엔코더 영점 오차 ±0.02 rad에서 sim2sim 5/16 넘어짐: 영점 보정이 특히 중요하다 (재학습 roll로 다시 잴 것).

## 7. unistar_rl에 필요하다고 보는 변경 (이 작업에서는 고치지 않음)
SPEC 12장에 더해, 이번 sim2sim에서 나온 것:
0. ~~네 정책 모두 `JOINT_TARGET_CLIP`을 켜고 재학습, 관절 속도 관측 지연~~, ~~roll 리셋에 땅에 선 정지 시작~~ -> 2026-11-28 재학습에
   들어갔다 (SPEC 12-9·10·11). biped·roll 학습이 끝나면 `export_policies.py --policies roll biped --skip-scene`
   (자동으로 provisional false) 후 `bash deploy/tests/run_all.sh` (d `--lag-sweep`이 biped 지연 상한을 다시 쓴다).
1. ~~biped 관절 속도 지연 DR 넓히기~~ -> 2026-11-28 저녁 1~2 스텝(64스텝마다 다시 뽑기)으로 걷기·2족·자세 재학습 (롤링 v2는 1 스텝).
2. 리셋 직후 지연 과도 구간: 리셋 때 명령·중력 지연을 0이 아니라 [min, max]에서 바로 뽑기 (SPEC 12-12).
3. 커리큘럼 진행도를 체크포인트에 저장 (지금은 텐서보드에서 다시 읽는다). 이어 학습 때 진행도 문제는 p_resume(이어 학습 감지) +
   한 에피소드 길이 동안 갱신 금지로 처리 (2026-11-28, 2족·롤링).
4. roll의 엔코더 편향 강건성 확인 (예전 ±0.02 rad에서 5/16), 사람이 세워 잡았다 놓는 상황(약간 기운 자세, 손 힘) 외란.
5. stood_up을 실기 대리값(FK 높이·FK 접지·추정기 속도·자이로)으로 정의해 학습 (SPEC 12-5): 지금은 sim 참값으로 학습하고 실기는 대리값.
6. 남은 것: IMU 장착 오차·AHRS 동특성 DR, 백래시 DR (`hw_check.py backlash` 결과에 따라), PWM Slope가 위치 모드에 걸리면 그 경사를 모델에.

## 8. 검사 (`deploy/tests/`, 2026-11-28 재학습 체크포인트: walk 14996, posture 11497, roll 24800·biped 28200 PROVISIONAL)

```bash
bash deploy/tests/run_all.sh /tmp/unistar_deploy_tests      # 전부 (GPU env 16~64개). 두 번째 인자 gpu|cpu로 나눠 두 창에서
env -u PYTHONPATH ~/miniconda3/envs/mjlab/bin/python deploy/tests/test_b_obs_parity.py --policies biped   # 하나만
```
각 스크립트는 마지막 줄에 `RESULT 이름: PASS/FAIL`, `--json`으로 숫자를 남긴다. mjlab 비교 env는 관절 목표 자르기 = 학습 값
(json target_clip과 같은지 확인), **관측 지연 끔** (`_common.match_training`: 런타임 기본 = 지연 흉내 없음. b의 패딩 검사와 c 3부만 관절 속도
지연을 켠다, d의 mjlab 기준값은 학습 지연 그대로). biped·roll은 PROVISIONAL: 계산 경로 검사는 판정, 넘어짐·속도는 그 정책 구간만 정보.
d 판정은 실기 운영점(관절 속도 30 ms 또는 servo.yaml 측정값)에서, 학습 조건 20 ms·민감도·지연 sweep은 정보 실행이다.

| 검사 | 내용 | 결과 |
|---|---|---|
| a `test_a_export_parity.py` | numpy 정책 vs 체크포인트 torch actor (CPU·GPU, 무작위·극단값·ObsBuilder 관측 2560개) | PASS, 행동 최대 8.6e-6 (정책 4개, < 1e-4) |
| b `test_b_obs_parity.py` | ObsBuilder vs env actor 관측(지연 끔), 400스텝 x 16 env, 명령 변경·모드 전환·리셋 + **env 관절 속도 1 스텝 지연 vs `joint_vel_pad_steps=1`** (250스텝, 리셋 포함) | PASS, 항목별 ≤ 4.6e-7, clock ≤ 1.0e-5. 패딩 1: joint_vel 오차 **0** (네 정책), 대조군(패딩 0) 6.8~9.0 rad/s 차이 |
| c `test_c_action_parity.py` | ActionMapper vs action term (목표 자르기·δ·서보 목표 - b), 실제 Controller 넘겨주기 vs `P.handoff_reset` (64 env), **3부: env 관절 속도 지연 1 스텝 + Controller 패딩 1로 활성화·넘겨주기·2족 전 경로**, IMU 거짓 경보 | PASS, 목표 ≤ 1.0e-6, δ ≤ 8.5e-7, URDF 밖 목표 0 (네 정책), 넘긴 직후 관측 2.0e-7 (패딩 1: 2.8e-7), IMU 거짓 경보 0 |
| d `test_d_sim2sim.py` | ControlLoop + CPU MuJoCo, 명령 지연 10~30 ms(유지 0.9), 관절 속도 센서 지연 30 ms(운영점), 8 seed, IMU 검사·위치 차분 과속 켬, 부드러운 시작, roll_settled(판정), PWM 부하 감시 vs torque_em·actuator_force | 3.11 PASS, 4.0.1 PASS (정보: standup biped 구간 3.11 5/8·4.0.1 7/8 서 있음, PROVISIONAL) |
| d `--lag-sweep` | standup 관절 속도 지연 0~40 ms x 32 seed → biped 허용 상한 | 3.11·4.0.1 모두 20 ms (25 ms 84%/81%) → `models/biped_vel_lag_limit.json` |
| e `test_e_stoodup_agreement.py` | stood_up 대리값 vs 참값, 일어서기 160회 (엔코더 편향 ±0.02) | PASS, 순간 일치 99.6%, hold 8 판정 중앙 +0.06 s, 거짓 양성 0, 놓침 0 |
| f `test_f_runtime_safety.py` | 가짜 dynamixel_sdk·pyserial(SDK 4.1.0 규칙: is_using·시간 초과·Fast Sync Read·Return Delay Time·서보 리셋) + HardwareBackend·ControlLoop | PASS, 21개 묶음 153 검사 (아래) |

- c 넘겨주기 (posture -> PROVISIONAL biped, 64 env): 넘겨주기 97~100%, 넘긴 뒤 5 s 서 있음 런타임 판정 80% / 참값 판정 86% (편향 0),
  92% / 92% (편향 ±0.02), 관절 속도 지연 1 스텝 + 패딩 1에서 84% (정보, 학습 조건 기준값).
- c 학습 목표 범위 끝에 걸린 env-스텝 (관절 하나라도): walk 99%, posture 96%, roll 90%, biped 89% — 정책이 범위 끝(= 서보 위치 한계)을 쓴다.
- d mjlab 기준값 (`--mjlab-ref`, 학습 관측 지연 그대로): walk vx 0.15 명령 -> 0.097 (play DR) / 0.102 (명목) m/s, sim2sim 0.104 (3.11) / 0.103 (4.0.1).
  roll(PROVISIONAL) vx 0.6 -> 0.66 / 0.71 m/s, 종료 2/16 / 1/16; sim2sim 0.70~0.71 m/s, 8/8 생존.
- d 민감도·sweep 숫자는 3장 표.
- f (하드웨어 없이):
  - 1~4 토크 끔 확인·신호·패킷 누락·정비 순서, 6 조종기, 7 IMU, 9 부드러운 시작, 10 속도 지연 추정: 이전과 같은 검사 모두 통과
    (패킷 하나 빠짐: Fast 6.6 ms, 루프 1회 실패는 SAFE 없이, 2회 연속 SAFE; 느린 읽기는 Goal 쓰기 뒤).
  - 5 워치독: 150 ms 멈춤 → 오류 → SAFE → reset → 해제, **토크 켜는 순간 Goal = 무너진 뒤 지금 위치 (0.0 tick, 예전 순서면 묵은 Goal 80 tick)**.
  - 8 실기 문턱: 관절 속도 지연 미측정·40 ms·20 ms + biped 패딩 1·30 ms(측정 없음 → 기본 20)·다른 체크포인트의 측정 파일 → biped 보류,
    20 ms·30 ms + 같은 체크포인트 측정 35 ms → 일어서기 시작, 6 ms + 전체 auto → walk·roll·posture 패딩 1·biped 0, 오타 'atuo' → 오류.
  - 11 시작 레지스터: 토크 켠 채 시작 → 끄고 EEPROM 씀, 목록(Drive Mode·Homing Offset·PWM Slope 140·Startup 0·Shutdown 53·Goal PWM 885 포함)
    전부 다시 읽어 일치, 부호 -1 pitch_2 위치 한계 719/3267 tick, 두 번째 부팅 EEPROM 쓰기 0 (RAM 15 x 8), 다른 도구가 바꾼 Shutdown 0·
    Homing 300·역방향 → 다시 53·0·0, P를 안 받는 서보 → IOError, 영점 300 tick → 거부.
  - 12 빠른 읽기: 펌웨어 v46 → Fast Sync Read (6.48 ms), v45 하나 → 보통 Sync Read (7.45 ms), 값·부호 일치. 13 Goal tick 자르기.
  - 14 PWM 부하 감시 (합성): 정적 0.30 N·m → 9.98 s RMS 경고, 0.45 N·m → 2.0 s, 제동 0.736 N·m 기록, 온도 59/61/65 → 없음/경고/고장.
    15 sim2sim 백엔드 PWM: 같은 ω면 모터 토크와 3e-4 N·m (역산 일관성).
  - 16 hw_check 도구: regs·commtime·thermal·backlash·**cmd_delay** (가짜 버스 전체 지연 2.7 ms), **thermal 시험 서보 응답 끊김 → 토크 끄고 멈춤**,
    **pgain: 쉬는 관절이 위치 한계 밖 → 토크 켜지 않음**.
  - 17 서보 리셋 (전원 순간 끊김 흉내: RAM 초기값) → 0.04 s 뒤 SAFE ('토크가 꺼진 서보'), 워치독 0 ≠ 5 → 고장, 켜지지 않는 서보 → torque_on 실패.
  - 18 실기 시작 거부: 서보 위치 한계 = URDF(바깥) → 4 정책 불일치, json target_clip 없음 → 거부, `main --backend hw`가 한계 불일치·P 500 ≠ 1000에서 SystemExit.
  - 19 공장값 서보(RDT 250): 설정 전 읽기 성공 (시간 초과에 RDT 넣음), 설정 뒤 Fast Sync Read 시험 → Fast, `fast_sync_read: true` + v45 → 열 때 오류,
    `hw_check zero`가 역방향·Homing 300 서보도 영점 오차 0 tick.
  - 20 안전 감시: 느린 묶음 1.2 s 못 읽음 → 고장 (실기 루프에서 전압·온도 읽기 계속 실패 → SAFE), 4.5 V 한 번 → 경고만, 1.0 s 이어짐 → 고장,
    4.2 V → 바로 고장, 5.3 V 한 번 → 경고, 이어짐 → 고장, **PWM 885·4.8 V 멈춤 → 3.0 s 고장 (예전 120 s에도 없음)**, 위치 차분 11 rad/s 3 스텝 →
    고장, 위치 값 튐(+13/-13) → 경고만, IMU 나이 30 ms x 5 → 경고, 110 ms → 고장.
  - 21 `--log`: 디스크 모드 키·모양·float32·시간 순서·청크 폴더 지움, 남은 메모리 591 B/스텝 vs 메모리 모드 9.1 kB/스텝 (sim 참값 포함), 파일 761 B/스텝.
