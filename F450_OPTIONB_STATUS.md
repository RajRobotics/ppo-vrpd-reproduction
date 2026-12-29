# F450 Option B (Direct `[p, q, r, T]` Dynamic Control) — Branch Status

This branch contains the latest F450 dynamic-control RL code, MATLAB-verified Python simulator, and verified physical drone parameters:

* **`f450_rate_thrust_plan/`** — Architecture comparison report (Option A vs Option B, LaTeX + PDF), raw ArduPilot FC parameter dump (`fc_params.json`, 916 params), verified real-drone parameters (`f450_real_params.json`, `REAL_DRONE_PARAMETERS.md`).
* **`f450_sim_py/`** — 1-to-1 Python/NumPy port of `F450-Simulation` (`quadDynamics.m`, `quadControlCascade.m`, `quatUtils.m`, `quadTrajectory.m`), differentially verified against MATLAB R2026a (`max_abs_err = 5.1e-13` over 58,001 steps).
* **`f450_rl_optionb/`** — Option B PPO environment (`37`-dim obs, `4`-dim `[p, q, r, T]` action), 18-state `800 Hz` RK4 plant with `400 Hz` ArduPilot-matched inner rate loop, domain randomization, 4-phase curriculum runner, ONNX exporter, and `HANDOFF_README.md`.

## Missing Artifacts (Remote Server Currently Unreachable)
Trained weights (`f450_optionb_policy.onnx`, `f450_optionb_norm_stats.json`, `checkpoints/`, `tb_logs/`, `training.log`) and rendered rollout videos live on `anand@100.84.68.121:~/workplace/drone_training/F450_RL_OptionB/` and are not yet committed here.

## Option B v1 Evaluation Summary (15M Steps, 100 Unseen Episodes/Phase)
| Phase | Regime | Pass | Collision | Trunc | Mean Time | Center Offset |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 1 | Clean | 98.0% | 1.0% | 1.0% | 1.38 s | 10.4 cm |
| 2 | + Noise & Dropout | 94.0% | 1.0% | 5.0% | 1.37 s | 11.2 cm |
| 3 | + 20–60 ms Delay | 98.0% | 1.0% | 1.0% | 1.33 s | 14.6 cm |
| 4 | Full Domain Randomization | 92.0% | 5.0% | 3.0% | 1.41 s | 16.6 cm |

## Known Issues to Fix in Option B v2 Before Real Flight
1. **No speed cap**: Emergent speeds reach `3.4–5.2 m/s`, exceeding the Pixhawk's `EK3_FLOW_MAX = 2.5 rad/s` (`2.5 m/s` at `1.0 m` altitude).
2. **Rigid-camera FOV loss**: Aggressive pitch-down (`-43°`) pushes the gate outside the `50°` FOV cone, causing blind open-loop coasting (vision block `[19:37]` zeros out; stateless MLP has no memory).
3. **No post-gate recovery**: Episodes terminate immediately on crossing (`gate_passed`).
4. **Rangefinder/EKF3 coupling**: `EK3_SRC1_POSZ = 2.0` (`EK3_RNG_I_GATE = 500`), so crossing over the gate bottom bar can perturb `z`/`vz` and optical flow scaling. No IMU/EKF noise was injected during v1 training.
