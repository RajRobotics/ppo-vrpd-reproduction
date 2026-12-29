# F450 Dynamic-Control RL Policy (Option B)

This branch adds a 4-output dynamic-control reinforcement learning policy for a custom DJI F450 quadrotor flying through rectangular openings using stereo vision. It replaces our earlier 3-output kinematic velocity policy (`[vx, vy, vz]`) with a policy that commands body angular rates and collective thrust directly (`[p, q, r, T]`), backed by a MATLAB-verified 18-state flight dynamics model calibrated to the physical drone.

## Why We Changed from Kinematic to Dynamic Control

In the earlier setup (`F450_RL_Training`), the PPO policy output linear velocity setpoints `[vx, vy, vz]` capped at `0.8 m/s`. Those went to ArduPilot over MAVLink `SET_POSITION_TARGET_LOCAL_NED`, and ArduPilot handled velocity tracking, attitude tilting, and rate damping internally. That was safe and simple to train, but it ran against a simplified point-mass simulator, kept attitude tied strictly to requested acceleration, and added outer-loop latency.

In this branch (referred to as Option B in the architecture notes), the policy outputs four continuous commands directly:

- Roll rate `p_cmd` (rad/s)
- Pitch rate `q_cmd` (rad/s)
- Yaw rate `r_cmd` (rad/s)
- Normalized collective thrust `T_cmd` (unitless, `[0.15, 0.95]`)

On the real vehicle, these map to MAVLink `SET_ATTITUDE_TARGET` (message `#82`) with `type_mask = 64` (`0b01000000`), which tells ArduPilot to ignore the attitude quaternion and track only body rates and thrust through its inner rate loop.

## What We Built

### 1. Real Drone Parameter Identification (`f450_rate_thrust_plan/`)

Before training, we collected actual parameters from the physical F450 instead of reusing generic simulator defaults:

- **Flight controller dump**: Pulled all 916 parameters from the Pixhawk (`fmuv2`, ArduCopter 4.7 naming) over USB MAVLink into `f450_rate_thrust_plan/fc_params.json`.
  - Learned hover thrust: `MOT_THST_HOVER = 0.6801` (not `0.50`)
  - Thrust linearization expo: `MOT_THST_EXPO = 0.65`
  - Inner rate loop frequency: `SCHED_LOOP_RATE = 400 Hz`
  - Rate PIDs: Roll/Pitch `P=0.085, I=0.085, D=0.0036`; Yaw `P=0.180, I=0.018, D=0.0`
  - Attitude P gains: `4.5` on all three axes
  - Acro rate limits: `360 deg/s` roll/pitch, `202.5 deg/s` yaw
  - Battery monitoring: `BATT_MONITOR = 0`, `MOT_BAT_VOLT_MAX/MIN = 0` (the `POWER MODULE RRC V1.2` powers the Pixhawk but is not configured in software)
  - Indoor EKF3: `EK3_SRC1_POSZ = 2` (rangefinder), `EK3_SRC1_VELXY = 5` (optical flow), `EK3_FLOW_MAX = 2.5 rad/s`
- **Hardware and mass measurement**: Verified from inspection photos and scale readings.
  - Drone without battery: `1,058 g` (with Raspberry Pi, stereo camera housing, Bitcraze Flow deck v2, Pixhawk, landing legs, and 4x 1045 props mounted)
  - Battery: `355 g` (`Pro-Range 5200 mAh, 3S 11.1 V, 40C LiPo`)
  - Total flying mass: `1.413 kg`
  - Motors: four identical `A2212/13T 1000KV` outrunners (`kT = ke = 0.0095493 Nm/A`, datasheet internal resistance `Rmot = 0.090 Ohm`, no-load current `0.50 A` giving `MF = 0.004775 Nm`)
  - ESCs: four `SimonK 30A`
  - Propellers: `1045` (10-inch diameter, 4.5-inch pitch; `cT = 1.5e-5`, `cQ = 2.5e-7`)
- **Inertia estimates**: Computed from component weights and photo geometry using the parallel-axis theorem around the center of gravity, matching `1.413 kg` total mass:
  - Body inertia: `Jb = diag([0.018, 0.019, 0.031]) kg m^2` (off-diagonal terms under `0.2%` of the diagonal)
  - Rotor and prop inertia: `JR = 4.0e-5 kg m^2`

All consolidated values and randomization ranges are recorded in `f450_rate_thrust_plan/REAL_DRONE_PARAMETERS.md` and `f450_rate_thrust_plan/f450_real_params.json`.

Note on hover thrust: with ideal ESCs and zero wiring losses, `quadParams.m` predicts `delta_hover = 0.4257` at full 3S voltage (`12.165 V`), whereas ArduPilot learned `MOT_THST_HOVER = 0.6801` (roughly `1781 us` PWM after `MOT_THST_EXPO = 0.65`). That gap comes from unmodeled ESC, wiring, and battery-sag losses plus generic prop flex. To account for this in training, the effective resistance `Rmot`, battery resistance `Rbat`, thrust coefficient `cT`, and `hover_thr` are all randomized in Phase 4.

### 2. MATLAB-to-Python Simulator Port (`f450_sim_py/`)

We ported the 18-state nonlinear quadcopter simulator from `F450-Simulation` (`quadParams.m`, `quadDynamics.m`, `quadControlCascade.m`, `quatUtils.m`, `quadTrajectory.m`) to Python/NumPy:

- 18 states: 4 rotor speeds, 4 quaternion elements (scalar-first, body to NED), 3 body angular rates, 3 NED velocities, 3 NED positions, and battery charge `Qbat`.
- Includes BLDC motor dynamics, LiPo open-circuit curve with `I*R` terminal voltage sag, Coulomb counting, gyroscopic coupling, and fixed-step RK4 integration.
- Differentially tested against MATLAB R2026a on the same machine (`f450_sim_py/verify_against_matlab.py`):
  - Single-step derivatives, quaternion utilities, and voltage/current helpers: max absolute error `0.0` to `1.1e-16`
  - Full 58-second closed-loop square mission (`58,001` steps): max absolute error `5.116e-13` across the trajectory (`5.684e-14` at the final state)
- Supports both the original MATLAB baseline (`baseline_params()`) and the measured drone config (`real_drone_params()`).

### 3. Option B RL Environment and Training (`f450_rl_optionb/`)

For faster PPO rollouts, `fast_plant.py` implements the same 18-state ODE in-place at `800 Hz` RK4 with the `400 Hz` inner rate loop (`SCHED_LOOP_RATE = 400 Hz`), giving `16` physics substeps and `8` rate ticks per `20 ms` (`50 Hz`) RL control step.

All world and body coordinates are unified in NED (`+X` forward, `+Y` right, `+Z` down), matching ArduPilot's `LOCAL_POSITION_NED` and `SET_ATTITUDE_TARGET`. The forward stereo camera uses OpenCV's RDF optical frame (`+X` right, `+Y` down, `+Z` forward).

**Observation space (37-dim, `float32`)**

| Indices | Size | Field | Source / Frame |
| :--- | :---: | :--- | :--- |
| `[0:3]` | 3 | Linear velocity `[vx, vy, vz]` | World NED (m/s) |
| `[3:12]` | 9 | Flattened `R_body` (3x3, body to world) | NED |
| `[12:15]` | 3 | Body angular rates `[p, q, r]` | Body NED (rad/s) |
| `[15:19]` | 4 | Previous normalized action `a_{t-1}` | `[-1, 1]^4` |
| `[19]` | 1 | Gate visibility flag | `1.0` visible, `0.0` lost |
| `[20:23]` | 3 | Gate center `[x, y, z]` | Camera RDF (m) |
| `[23:35]` | 12 | Four gate corners (TL, TR, BR, BL) | Camera RDF (m) |
| `[35:37]` | 2 | Gate `[width, height]` | Metres |

When the gate is not visible (outside the `50 deg` FOV cone, beyond `6 m`, behind the camera, or dropped by simulated stereo failure), indices `[19:37]` are set to exact zeros while `[0:19]` stay live. Inside the ONNX policy, `VecNormalize` shifts and scales every feature by the running mean and variance (`clip((o - mean) / sqrt(var + 1e-8), -10, 10)`), so the MLP sees a constant non-zero pattern across `[19:37]` when blind.

**Action space (4-dim, `[-1, 1]^4`)**

- `a[0]` -> `p_cmd = a[0] * 180 deg/s` (`+-3.1416 rad/s`)
- `a[1]` -> `q_cmd = a[1] * 180 deg/s` (`+-3.1416 rad/s`)
- `a[2]` -> `r_cmd = a[2] * 90 deg/s` (`+-1.5708 rad/s`)
- `a[3]` -> `T_cmd = clip(0.6801 + a[3] * 0.30, 0.15, 0.95)`

Centering `a[3] = 0` on the Pixhawk's learned hover thrust (`0.6801`) keeps early exploration near hover rather than falling or shooting straight up.

**Reward function**

- Progress toward gate center: `+2.0 * (dist_prev - dist_curr)`
- Velocity alignment with gate normal (within `3 m`): `+0.3 * cos(angle) * (1 - dist / 3)`
- Alive bonus: `+0.01` per step
- Body rate penalty: `-0.005 * ||omega||^2`
- Action smoothness penalty: `-0.02 * ||a_t - a_{t-1}||^2`
- Upright tilt penalty: `-0.1 * (1 - R_body[2, 2])`
- Gate crossing bonus: `+15.0 + 10.0 * centrality`
- Collision penalty (floor, ceiling, or `0.15 m` gate frame margin): `-10.0`

**Training curriculum (PPO, 15M steps)**

Trained with Stable-Baselines3 (`MlpPolicy`, `[128, 128]` actor and critic, `20` parallel `SubprocVecEnv` workers, `lr = 3e-4`, `n_steps = 2048`, `batch_size = 512`, `gamma = 0.99`) on a 24-core i7-13700K / RTX 3060 lab server at roughly `2,350–2,560 FPS`:

| Phase | Steps | Perception Noise / Dropout | Obs / Act Delay | Dynamics Randomization |
| :---: | :---: | :--- | :--- | :--- |
| 1 | `0 -> 3M` | Off | `0 / 0` steps | Nominal real-drone params |
| 2 | `3M -> 6M` | On (`2–5 cm`, `5–15%` drop) | `0 / 0` steps | Nominal real-drone params |
| 3 | `6M -> 10M` | On | `20–60 ms` / `0–40 ms` | Nominal real-drone params |
| 4 | `10M -> 15M` | On | `20–60 ms` / `0–40 ms` | Full DR (`m`, `Jb`, `JR`, `Rmot`, `Rbat`, `cT`, `cQ`, `drag`, `hover_thr`, `SoC`) |

After Phase 4 finished, `export_onnx_optionb.py` exported the actor together with `VecNormalize` stats and action scaling into `f450_optionb_policy.onnx` (`91.8 KB`, max PyTorch vs. ONNX Runtime output diff `2.38e-7`).

## Evaluation Results

Evaluating `ppo_optionb_phase4_final.zip` across 100 unseen episodes per phase:

| Phase | Regime | Option B Pass | Option B Coll. | Option B Trunc. | Mean Time | Mean Offset | Earlier Kinematic Pass (20 ep) | Earlier Time |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Clean | `98.0%` | `1.0%` | `1.0%` | `1.38 s` | `10.4 cm` | `90.0%` | `7.98 s` |
| 2 | + Noise / Dropout | `94.0%` | `1.0%` | `5.0%` | `1.37 s` | `11.2 cm` | `100.0%` | `8.18 s` |
| 3 | + 20–60 ms Delay | `98.0%` | `1.0%` | `1.0%` | `1.33 s` | `14.6 cm` | `100.0%` | `5.44 s` |
| 4 | Full DR | `92.0%` | `5.0%` | `3.0%` | `1.41 s` | `16.6 cm` | `85.0%` | `7.40 s` |

In Phase 4, Option B raised gate-pass rate from `85.0%` to `92.0%`, cut collisions from `10.0%` to `5.0%` (`3` gate frame, `2` floor), and crossed roughly five times faster than the earlier `0.8 m/s` kinematic policy.

## Known Issues Before Real Flight

Rollout inspection and cross-checks against `fc_params.json` identified four gaps that should be addressed in a v2 retraining run before untethered indoor flight:

1. **Speed exceeds the optical flow sensor limit**: With no velocity cap in the plant or reward, rollouts hit `3.41 m/s` at `1.34 m` separation and `5.17 m/s` at `3.0 m` separation. The Pixhawk has `EK3_FLOW_MAX = 2.5 rad/s`, which limits horizontal flow speed to `2.5 m/s` at `1.0 m` altitude (`3.0 m/s` at `1.2 m`).
2. **Rigid-camera FOV loss during acceleration**: Because the `50 deg` FOV (`+-25 deg` half-angle) stereo camera is bolted to the airframe, aggressive pitch-down (up to `-43 deg` observed) swings the gate out of view. In one traced off-axis run, the gate stayed invisible for 52 of the last ~55 steps (over `1 s`). Because the policy is a stateless MLP, it coasts on velocity, attitude, and body rates alone with no memory of where the gate was last seen.
3. **No post-gate recovery**: Episodes terminate the instant the drone crosses the gate plane, so the policy is never asked to level off or decelerate after passing through.
4. **Rangefinder coupling and clean EKF inputs**: On the Pixhawk, `EK3_SRC1_POSZ = 2` with `EK3_RNG_I_GATE = 500`, so flying over the bottom bar of a gate frame can introduce a sudden drop in measured height that perturbs both EKF3 `vz` and optical flow scaling. Training v1 injected noise only into the camera channel, not into `vel`, `R_body`, or `rates`.

Planned fixes for Option B v2:

- Penalize speeds above `1.0–1.5 m/s` and tilt angles above `20–25 deg` so the drone stays inside `EK3_FLOW_MAX` and keeps the gate inside the camera FOV.
- Require flying `0.5–1.0 m` past the gate plane with a stabilization reward before terminating.
- Add EKF/IMU velocity and rate noise plus transient `vz` spikes near the gate plane.
- Add short observation history (frame stacking) or switch to a recurrent policy so brief dropouts do not wipe out target state.

## Trained Weights Location

The code, docs, and verified parameters are tracked on this branch. The trained artifacts (`f450_optionb_policy.onnx`, `f450_optionb_norm_stats.json`, `checkpoints/`, `tb_logs/`, `training.log`) and rendered rollout videos (`f450_optionb_flight.mp4`, `f450_optionb_flight_3m.mp4`) are stored on the lab training server at:

```text
anand@100.84.68.121:~/workplace/drone_training/F450_RL_OptionB/
```

They are not committed here because that server is currently unreachable.

## Repository Layout

```text
F450_OPTIONB_STATUS.md          Concise branch status and v2 checklist
f450_rate_thrust_plan/
  f450_control_architecture_plan.pdf / .tex   Option A vs Option B design report
  REAL_DRONE_PARAMETERS.md                    Hardware, mass, inertia, and FC specs
  f450_real_params.json                       Machine-readable real-drone config
  fc_params.json                              Raw 916-param USB dump from Pixhawk
f450_sim_py/
  quat_utils.py, quad_params.py, quad_dynamics.py,
  quad_control_cascade.py, quad_trajectory.py
  run_mission.py                              Run baseline or real-drone missions
  verify_against_matlab.py                    MATLAB R2026a differential test suite
f450_rl_optionb/
  fast_plant.py                               800 Hz RK4 plant + 400 Hz rate loop
  camera_model.py                             NED -> RDF stereo camera model
  domain_randomization.py                     Real-drone DR samplers
  gate_env_optionb.py                         37-dim obs / 4-dim action Gym env
  train_optionb.py                            PPO trainer + periodic eval callback
  run_curriculum.py                           Runs Phases 1 -> 4 and ONNX export
  export_onnx_optionb.py                      Exports standalone ONNX model
  HANDOFF_README.md                           Monitoring and resume guide
```

## Running the Code

```bash
# Run the MATLAB-verified simulator with real F450 parameters
python3 f450_sim_py/run_mission.py --mode mission --params real

# Run the full 4-phase Option B curriculum (requires SB3, gymnasium, torch, onnxruntime)
cd f450_rl_optionb
python3 -u run_curriculum.py

# Export a checkpoint to ONNX
python3 export_onnx_optionb.py \
  --model checkpoints/best/ppo_optionb_best.zip \
  --vecnorm checkpoints/best/vecnorm_ppo_optionb_best.pkl \
  --output f450_optionb_policy.onnx
```
