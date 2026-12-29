"""
domain_randomization.py — Domain randomization ranges for Option B F450 RL training,
centered on the verified physical drone (1.413 kg, A2212 1000KV, 3S 5200mAh, 1045).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from fast_plant import OptionBPlantParams


@dataclass
class OptionBRandomizationConfig:
    # Real-drone physical randomization (around f450_real_params.json)
    mass_range: tuple = (1.35, 1.50)               # kg (nominal 1.413)
    jb_scale_range: tuple = (0.80, 1.20)           # multiplier on diag([0.018, 0.019, 0.031])
    jr_range: tuple = (3.5e-5, 6.0e-5)             # kg*m^2 (nominal 4.0e-5)
    rmot_range: tuple = (0.09, 0.22)               # Ohm (effective motor + ESC + wire)
    rbat_range: tuple = (0.012, 0.035)             # Ohm
    ct_range: tuple = (1.0e-5, 1.55e-5)            # N/(rad/s)^2
    cq_range: tuple = (1.8e-7, 2.8e-7)             # Nm/(rad/s)^2
    drag_range: tuple = (0.05, 0.35)               # linear airframe drag N/(m/s)
    hover_thr_range: tuple = (0.63, 0.73)          # FC hover thrust calibration spread
    soc_init_range: tuple = (0.75, 1.00)           # fraction of 5.2 Ah

    # Gate placement (NED: +X forward, +Y right, +Z down)
    hover_height: float = 1.0                      # m (Z = -1.0)
    gate_dist_range: tuple = (1.2, 4.0)            # m forward
    gate_lateral_range: tuple = (-0.8, 0.8)        # m right/left
    gate_height_offset_range: tuple = (-0.3, 0.3)  # m
    gate_yaw_range: tuple = (-25.0, 25.0)          # deg
    gate_roll_range: tuple = (-5.0, 5.0)           # deg
    gate_width_range: tuple = (0.85, 1.5)          # m
    gate_height_range: tuple = (0.85, 1.5)         # m

    # Perception noise (stereo pipeline)
    centre_noise_range: tuple = (0.02, 0.05)       # m
    corner_noise_range: tuple = (0.01, 0.03)       # m
    detection_dropout_range: tuple = (0.05, 0.15)  # prob

    # Delay (at 50 Hz = 20 ms/step)
    obs_delay_range: tuple = (1, 3)                # 20-60 ms
    act_delay_range: tuple = (0, 2)                # 0-40 ms

    # Start state noise
    start_pos_noise: float = 0.25                  # m
    start_vel_noise: float = 0.15                  # m/s


def sample_plant_params(
    cfg: OptionBRandomizationConfig,
    randomize_dynamics: bool = True,
    rng: np.random.Generator | None = None,
) -> OptionBPlantParams:
    if not randomize_dynamics:
        return OptionBPlantParams()

    r = rng if rng is not None else np.random
    jb_scale = float(r.uniform(*cfg.jb_scale_range))
    q_frac = float(r.uniform(*cfg.soc_init_range))
    return OptionBPlantParams(
        m=float(r.uniform(*cfg.mass_range)),
        Jb_diag=np.array([0.018, 0.019, 0.031], dtype=np.float64) * jb_scale,
        JR=float(r.uniform(*cfg.jr_range)),
        Rmot=float(r.uniform(*cfg.rmot_range)),
        Rbat=float(r.uniform(*cfg.rbat_range)),
        cT=float(r.uniform(*cfg.ct_range)),
        cQ=float(r.uniform(*cfg.cq_range)),
        drag_coeff=float(r.uniform(*cfg.drag_range)),
        hover_thr=float(r.uniform(*cfg.hover_thr_range)),
        Q_init=5.2 * q_frac,
    )


def sample_gate_params(
    cfg: OptionBRandomizationConfig,
    rng: np.random.Generator | None = None,
) -> dict:
    r = rng if rng is not None else np.random
    center = [
        float(r.uniform(*cfg.gate_dist_range)),
        float(r.uniform(*cfg.gate_lateral_range)),
        -cfg.hover_height + float(r.uniform(*cfg.gate_height_offset_range)),
    ]
    return {
        "center": center,
        "yaw_deg": float(r.uniform(*cfg.gate_yaw_range)),
        "roll_deg": float(r.uniform(*cfg.gate_roll_range)),
        "width": float(r.uniform(*cfg.gate_width_range)),
        "height": float(r.uniform(*cfg.gate_height_range)),
    }


def sample_start_state(
    cfg: OptionBRandomizationConfig,
    rng: np.random.Generator | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    r = rng if rng is not None else np.random
    pos_noise = r.uniform(-cfg.start_pos_noise, cfg.start_pos_noise, 3)
    pos_noise[2] = float(np.clip(pos_noise[2], -0.25, 0.25))
    vel_noise = r.uniform(-cfg.start_vel_noise, cfg.start_vel_noise, 3)
    pos = np.array([0.0, 0.0, -cfg.hover_height], dtype=np.float64) + pos_noise
    return pos, vel_noise


def sample_delay_steps(
    cfg: OptionBRandomizationConfig,
    rng: np.random.Generator | None = None,
) -> tuple[int, int]:
    r = rng if rng is not None else np.random
    if hasattr(r, "integers"):
        obs_d = int(r.integers(cfg.obs_delay_range[0], cfg.obs_delay_range[1] + 1))
        act_d = int(r.integers(cfg.act_delay_range[0], cfg.act_delay_range[1] + 1))
    else:
        obs_d = int(r.randint(cfg.obs_delay_range[0], cfg.obs_delay_range[1] + 1))
        act_d = int(r.randint(cfg.act_delay_range[0], cfg.act_delay_range[1] + 1))
    return obs_d, act_d
