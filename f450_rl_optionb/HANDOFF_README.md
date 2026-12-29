# F450 Option B RL Training (Direct `[p, q, r, T]` Dynamic Control)

**Status**: Active 4-phase PPO curriculum training launched on `2026-12-20` in `tmux` session **`f450_optionb`**.

This folder trains an **end-to-end dynamic RL policy** for the custom **DJI F450** quadrotor using the 18-state nonlinear flight dynamics model (ported from `model/F450-Simulation-main/src/quadDynamics.m` and calibrated to the real drone's measured mass, motors, battery, and ArduPilot FC parameters).

---

## 1. Quick Resume / Monitoring Commands (For Any Agent or Operator)

```bash
# Attach to live training terminal
tmux attach -t f450_optionb

# Check live training log without attaching
tail -n 50 ~/workplace/drone_training/F450_RL_OptionB/training.log

# Check GPU / CPU usage
nvidia-smi
htop

# Monitor TensorBoard (forward port 6006 if needed)
/home/anand/miniconda/envs/f450_rl/bin/tensorboard --logdir tb_logs --port 6006

# Manually export any checkpoint to ONNX
/home/anand/miniconda/envs/f450_rl/bin/python export_onnx_optionb.py \
  --model checkpoints/best/ppo_optionb_best.zip \
  --vecnorm checkpoints/best/vecnorm_ppo_optionb_best.pkl \
  --output f450_optionb_policy.onnx
```

If training was interrupted and you want to resume from a specific phase/checkpoint:
```bash
cd ~/workplace/drone_training/F450_RL_OptionB
/home/anand/miniconda/envs/f450_rl/bin/python -u train_optionb.py \
  --phase 4 --timesteps 5000000 --num-envs 20 --resume \
  --model checkpoints/ppo_optionb_phase3_final.zip \
  --vecnorm checkpoints/vecnorm_ppo_optionb_phase3_final.pkl
```

---

## 2. Coordinate Frame & Observation / Action Specification

Everything in Option B is unified in **NED (`+X` forward, `+Y` right, `+Z` down)**, matching ArduPilot EKF (`LOCAL_POSITION_NED`) and MAVLink `SET_ATTITUDE_TARGET` directly.

### Observation Space (**37-dim**, `float32`)
| Indices | Dim | Quantity | Frame / Units | Real Drone Source |
| :--- | :---: | :--- | :--- | :--- |
| `[0:3]` | 3 | Linear velocity `[vx, vy, vz]` | World NED (m/s) | ArduPilot `LOCAL_POSITION_NED` |
| `[3:12]` | 9 | Flattened `R_body` (3×3, body→world) | NED | ArduPilot `ATTITUDE_QUATERNION` |
| `[12:15]` | 3 | Body angular rates `[p, q, r]` | Body NED (rad/s) | ArduPilot `ATTITUDE` (`rollspeed, pitchspeed, yawspeed`) |
| `[15:19]` | 4 | Previous normalized action `a_{t-1}` | `[-1, 1]^4` | Policy memory buffer |
| `[19]` | 1 | Gate visible flag | `1.0` or `0.0` | `opening_realtime_v2.py` |
| `[20:23]` | 3 | Gate center `[x, y, z]` | Camera RDF (m) | `opening_realtime_v2.py` (`/ 1000.0`) |
| `[23:35]` | 12 | 4 gate corners (TL, TR, BR, BL) | Camera RDF (m) | `opening_realtime_v2.py` (`/ 1000.0`) |
| `[35:37]` | 2 | Gate `[width, height]` | Metres | `opening_realtime_v2.py` (`/ 1000.0`) |

### Action Space (**4-dim**, continuous `[-1, 1]^4`)
At `50 Hz` (`dt = 0.02 s`):
* `a[0]` → Roll rate `p_cmd = a[0] * 180 deg/s` (`±3.1416 rad/s`)
* `a[1]` → Pitch rate `q_cmd = a[1] * 180 deg/s` (`±3.1416 rad/s`)
* `a[2]` → Yaw rate `r_cmd = a[2] * 90 deg/s` (`±1.5708 rad/s`)
* `a[3]` → Collective thrust `T_cmd = clip(0.6801 + a[3] * 0.30, 0.15, 0.95)`

On the real Pixhawk, dispatch directly via MAVLink **`SET_ATTITUDE_TARGET` (`#82`)** with **`type_mask = 64`** (`0b01000000`, ignore attitude quaternion; track rates + thrust).

---

## 3. Calibrated Drone Parameters Used in `fast_plant.py` & `domain_randomization.py`

* **Mass (`m`)**: `1.413 kg` (`1,058 g` frame/electronics + `355 g` battery), randomized `[1.35, 1.50] kg`
* **Inertia (`Jb`)**: `diag([0.018, 0.019, 0.031]) kg·m²`, randomized `±20%`
* **Rotor + Prop Inertia (`JR`)**: `4.0e-5 kg·m²`, randomized `[3.5e-5, 6.0e-5]`
* **Motors**: 4× `A2212/13T 1000KV` (`kT = ke = 0.0095493 Nm/A`, `Rmot = 0.090 Ω`, `MF = 0.004775 Nm`), effective `Rmot` randomized `[0.09, 0.22] Ω`
* **Propellers**: `1045` (`cT = 1.5e-5`, `cQ = 2.5e-7`), randomized `[1.0e-5, 1.55e-5]` / `[1.8e-7, 2.8e-7]`
* **Battery**: `Pro-Range 5200mAh 3S 40C` (`NS=3`, `Q0=5.2 Ah`, `E0=11.4 V`, `Rbat=0.018 Ω`), `Rbat` randomized `[0.012, 0.035] Ω`
* **ArduPilot Inner Rate Loop**: `400 Hz` (`SCHED_LOOP_RATE=400`), `Kp=[0.085, 0.085, 0.180]`, `Ki=[0.085, 0.085, 0.018]`, `Kd=[0.0036, 0.0036, 0.0]`, `hover_thr=0.6801` (randomized `[0.63, 0.73]`)
* **Physics**: `800 Hz` fixed-step RK4 (`16` substeps per `20 ms` RL step, `8` inner `400 Hz` rate ticks).

---

## 4. Curriculum Schedule (15M Total Steps)

| Phase | Steps | Perception Noise & Dropout | Delay (`obs` / `act`) | Dynamics Randomization |
| :---: | :---: | :---: | :---: | :---: |
| **1** | `0 → 3M` | Off | `0 / 0` steps | Nominal real-drone params |
| **2** | `3M → 6M` | On (`2–5 cm`, `5–15%` drop) | `0 / 0` steps | Nominal real-drone params |
| **3** | `6M → 10M` | On | `20–60 ms` / `0–40 ms` | Nominal real-drone params |
| **4** | `10M → 15M` | On | `20–60 ms` / `0–40 ms` | Full Domain Randomization |

---

## 5. File Inventory

* [`fast_plant.py`](fast_plant.py) — 18-state nonlinear F450 dynamics + 400 Hz rate loop + 800 Hz RK4
* [`camera_model.py`](camera_model.py) — NED→RDF stereo camera model with FOV, distance noise & dropouts
* [`domain_randomization.py`](domain_randomization.py) — Real-drone domain randomization samplers
* [`gate_env_optionb.py`](gate_env_optionb.py) — `F450OptionBGateEnv` (37-dim obs, 4-dim `[p, q, r, T]` action)
* [`train_optionb.py`](train_optionb.py) — PPO training + `GateEvalCallback` (saves best & 1M checkpoints)
* [`run_curriculum.py`](run_curriculum.py) — Orchestrates Phases 1→4 + ONNX export
* [`export_onnx_optionb.py`](export_onnx_optionb.py) — Exports standalone `f450_optionb_policy.onnx`
* `checkpoints/` — Saved `.zip` models, `vecnorm_*.pkl`, and `checkpoints/best/`
* `tb_logs/` — TensorBoard logs
* `training.log` — Live stdout/stderr log from `tmux`
