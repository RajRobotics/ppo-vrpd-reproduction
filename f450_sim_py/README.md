# `f450_sim_py` — Python Port of the F450 18-State Nonlinear Simulator

Exact 1-to-1 Python/NumPy port of [`model/F450-Simulation-main/src/`](../model/F450-Simulation-main/src/), differentially verified against **MATLAB R2026a** to machine precision (`max_abs_err = 5.1e-13` over a full 58,001-step closed-loop mission).

## Modules
* [`quat_utils.py`](quat_utils.py) — port of `quatUtils.m` (scalar-first `[q0, q1, q2, q3]`, body → NED world).
* [`quad_params.py`](quad_params.py) — `QuadParams` / `BatteryParams` dataclasses:
  * `baseline_params()` — exact replica of `quadParams.m` (8S, 330 KV, 1.5 kg).
  * `real_drone_params()` — loads verified physical F450 parameters from [`../f450_rate_thrust_plan/f450_real_params.json`](../f450_rate_thrust_plan/f450_real_params.json) (`1.413 kg`, `A2212/13T 1000KV`, `3S 5200mAh 40C`, estimated `Jb`, fetched ArduPilot PIDs & `400 Hz` rate loop).
* [`quad_dynamics.py`](quad_dynamics.py) — 18-state ODE (`quad_deriv`), fixed-step `rk4_step`, `ocv_from_charge`, `battery_voltage`, `pack_current`.
* [`quad_control_cascade.py`](quad_control_cascade.py) — `build_mixer`, `rotor_command`, `cascade_init`, `attitude_control`, `cascade_step`, plus `rate_thrust_step` (for Option B direct `[p, q, r, T]` control).
* [`quad_trajectory.py`](quad_trajectory.py) — `build_mission_traj` (3-seg trapezoidal & 7-seg double S-curve) and `build_lemniscate`.
* [`run_mission.py`](run_mission.py) — standalone CLI runner (`--mode mission|lemniscate --params baseline|real`).
* [`verify_against_matlab.py`](verify_against_matlab.py) — differential test suite against MATLAB R2026a + real-drone sanity checks.

## Usage
```bash
# Baseline MATLAB model (square mission)
python3 f450_sim_py/run_mission.py --mode mission --params baseline

# Your real F450 parameters
python3 f450_sim_py/run_mission.py --mode mission --params real

# Verification suite
python3 f450_sim_py/verify_against_matlab.py
```

## Notes
* Notice `real_drone_params()` sets `f_rate = 400 Hz` (matching `SCHED_LOOP_RATE`) and uses ArduPilot's `ATC_RAT_*` / `ATC_ANG_*` gains as a starting point; `quadControlCascade.m` uses PX4-style normalized torque scaling, so **Option B RL training** should randomize gains/inertia/resistance or calibrate torque scaling against real flight logs.
* In open-loop `rate_thrust_step`, `rotor_command` uses open-circuit voltage `Ehat(Q)` while `quad_deriv` applies load-sagged terminal voltage `Ebat = Ehat - Rbat*I_Sigma`. On a 3S pack this naturally exposes battery-sag thrust droop (~3.4% at hover), matching real behavior when `BATT_MONITOR = 0`.
