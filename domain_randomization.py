import numpy as np

from dataclasses import dataclass
@dataclass
class RandomizationConfig:
    mass_range: tuple = (0.8, 1.2)
    drag_range: tuple = (0.01, 0.15)
    thrust_noise_range: tuple = (0.07, 0.3)

def sample_dynamics_params(cfg: RandomizationConfig):
    mass = np.random.uniform(*cfg.mass_range)
    drag = np.random.uniform(*cfg.drag_range)
    thrust_noise = np.random.uniform(*cfg.thrust_noise_range)
    return {"mass": mass, "drag_coeff": drag, "thrust_noise_std": thrust_noise}