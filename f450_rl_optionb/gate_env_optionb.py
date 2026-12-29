"""
gate_env_optionb.py — Gymnasium environment for Option B (Direct [p, q, r, T] RL)
using the 18-state nonlinear F450 dynamics (FastF450RatePlant) in NED coordinates.

Observation (37-dim):
    [0:3]   world linear velocity [vx, vy, vz] (m/s, NED)
    [3:12]  flattened 3x3 body-to-world rotation matrix R_body (NED)
    [12:15] body angular rates [p, q, r] (rad/s)
    [15:19] previous action a_{t-1} in [-1, 1]^4
    [19]    gate visible flag (1.0 if detected, else 0.0)
    [20:23] gate centre in camera RDF frame (m, zeros if lost)
    [23:35] 4 gate corners (TL, TR, BR, BL) x 3 in camera RDF frame (m)
    [35:37] gate [width, height] (m)

Action (4-dim continuous in [-1, 1]^4):
    a[0] -> roll rate  p_cmd = a[0] * max_rp_rate  (deg2rad(180) rad/s)
    a[1] -> pitch rate q_cmd = a[1] * max_rp_rate  (deg2rad(180) rad/s)
    a[2] -> yaw rate   r_cmd = a[2] * max_y_rate   (deg2rad(90) rad/s)
    a[3] -> thrust     T_cmd = clip(hover_thr + a[3] * thrust_range, 0.15, 0.95)
"""

from __future__ import annotations

from collections import deque

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from camera_model import CameraModelNED
from domain_randomization import (
    OptionBRandomizationConfig,
    sample_delay_steps,
    sample_gate_params,
    sample_plant_params,
    sample_start_state,
)
from fast_plant import FastF450RatePlant


class GateNED:
    """Rectangular opening in NED (+X forward, +Y right, +Z down)."""

    def __init__(
        self,
        center: list[float] | np.ndarray,
        yaw_deg: float,
        roll_deg: float = 0.0,
        width: float = 1.0,
        height: float = 1.0,
    ):
        self.center = np.asarray(center, dtype=np.float64)
        self.yaw = np.radians(yaw_deg)
        self.roll = np.radians(roll_deg)
        self.width = float(width)
        self.height = float(height)
        self._R = self._compute_rotation_matrix()

    def _compute_rotation_matrix(self) -> np.ndarray:
        cy, sy = np.cos(self.yaw), np.sin(self.yaw)
        Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        cr, sr = np.cos(self.roll), np.sin(self.roll)
        Rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
        return Rz @ Rx

    def get_rotation_matrix(self) -> np.ndarray:
        return self._R

    def get_corners(self) -> np.ndarray:
        """4 corners in NED world frame: TL, TR, BR, BL (as viewed along +X)."""
        w, h = self.width * 0.5, self.height * 0.5
        # In NED (+Y right, +Z down): left = -w, right = +w, top = -h, bottom = +h
        local = np.array(
            [
                [0.0, -w, -h],  # TL
                [0.0,  w, -h],  # TR
                [0.0,  w,  h],  # BR
                [0.0, -w,  h],  # BL
            ],
            dtype=np.float64,
        )
        return local @ self._R.T + self.center

    def to_local(self, point_world: np.ndarray) -> np.ndarray:
        return self._R.T @ (point_world - self.center)

    def check_pass(
        self, pos_prev: np.ndarray, pos_curr: np.ndarray
    ) -> tuple[bool, np.ndarray | None]:
        lp = self.to_local(pos_prev)
        lc = self.to_local(pos_curr)
        if lp[0] * lc[0] > 0.0:
            return False, None
        alpha = -lp[0] / (lc[0] - lp[0] + 1e-10)
        y_cross = lp[1] + alpha * (lc[1] - lp[1])
        z_cross = lp[2] + alpha * (lc[2] - lp[2])
        if abs(y_cross) <= self.width * 0.5 and abs(z_cross) <= self.height * 0.5:
            return True, np.array([y_cross, z_cross], dtype=np.float64)
        return False, None

    def check_frame_collision(
        self, pos_prev: np.ndarray, pos_curr: np.ndarray, frame_margin: float = 0.15
    ) -> bool:
        lp = self.to_local(pos_prev)
        lc = self.to_local(pos_curr)
        if lp[0] * lc[0] > 0.0:
            return False
        alpha = -lp[0] / (lc[0] - lp[0] + 1e-10)
        y_cross = lp[1] + alpha * (lc[1] - lp[1])
        z_cross = lp[2] + alpha * (lc[2] - lp[2])
        outside = abs(y_cross) > self.width * 0.5 or abs(z_cross) > self.height * 0.5
        near = (
            abs(y_cross) <= self.width * 0.5 + frame_margin
            and abs(z_cross) <= self.height * 0.5 + frame_margin
        )
        return bool(outside and near)


class F450OptionBGateEnv(gym.Env):
    """Single-gate traversal with direct [p, q, r, T] dynamic control."""

    metadata = {"render_modes": []}

    X_BOUNDS = (-3.0, 8.0)
    Y_BOUNDS = (-5.0, 5.0)
    Z_BOUNDS = (-3.0, 0.0)  # -3 m ceiling, 0 m floor

    def __init__(
        self,
        obs_delay_steps: int = 0,
        act_delay_steps: int = 0,
        randomize_delay: bool = False,
        randomize_dynamics: bool = True,
        use_perception_noise: bool = True,
        max_rp_rate_deg: float = 180.0,
        max_y_rate_deg: float = 90.0,
        nominal_hover_thr: float = 0.6801,
        thrust_range: float = 0.30,
    ):
        super().__init__()
        self.dt = 0.02
        self.max_steps = 1000  # 20 s max episode
        self.current_step = 0

        self.max_rp_rate = float(np.radians(max_rp_rate_deg))
        self.max_y_rate = float(np.radians(max_y_rate_deg))
        self.nominal_hover_thr = float(nominal_hover_thr)
        self.thrust_range = float(thrust_range)

        self.randomize_delay = randomize_delay
        self.randomize_dynamics = randomize_dynamics
        self.use_perception_noise = use_perception_noise
        self._default_obs_delay = obs_delay_steps
        self._default_act_delay = act_delay_steps
        self.obs_delay_steps = obs_delay_steps
        self.act_delay_steps = act_delay_steps
        self._cfg = OptionBRandomizationConfig()

        self.plant = FastF450RatePlant()
        self.gate = GateNED([2.5, 0.0, -1.0], yaw_deg=0.0)
        self.camera = CameraModelNED()
        self.prev_position = np.zeros(3, dtype=np.float64)
        self.prev_action = np.zeros(4, dtype=np.float32)
        self.gate_passed = False

        self._obs_buffer: deque = deque()
        self._act_queue: deque = deque()

        # 37-dim observation, 4-dim action
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(37,), dtype=np.float32
        )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(4,), dtype=np.float32
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0
        self.gate_passed = False
        self.prev_action = np.zeros(4, dtype=np.float32)

        if self.randomize_delay:
            self.obs_delay_steps, self.act_delay_steps = sample_delay_steps(
                self._cfg, self.np_random
            )
        else:
            self.obs_delay_steps = self._default_obs_delay
            self.act_delay_steps = self._default_act_delay

        plant_params = sample_plant_params(
            self._cfg, randomize_dynamics=self.randomize_dynamics, rng=self.np_random
        )
        self.plant = FastF450RatePlant(plant_params)
        pos, vel = sample_start_state(self._cfg, self.np_random)
        self.plant.reset(position=pos, velocity=vel)
        self.prev_position = pos.copy()

        gp = sample_gate_params(self._cfg, self.np_random)
        self.gate = GateNED(**gp)

        if self.use_perception_noise:
            self.camera = CameraModelNED(
                centre_noise_std=float(self.np_random.uniform(*self._cfg.centre_noise_range)),
                corner_noise_std=float(self.np_random.uniform(*self._cfg.corner_noise_range)),
                dropout_prob=float(self.np_random.uniform(*self._cfg.detection_dropout_range)),
            )
        else:
            self.camera = CameraModelNED(
                centre_noise_std=0.0, corner_noise_std=0.0, dropout_prob=0.0
            )

        init_obs = self._get_obs()
        self._obs_buffer = deque(
            [init_obs.copy() for _ in range(self.obs_delay_steps + 1)],
            maxlen=self.obs_delay_steps + 1,
        )
        noop = np.zeros(4, dtype=np.float32)
        self._act_queue = deque(
            [noop.copy() for _ in range(self.act_delay_steps)],
            maxlen=max(self.act_delay_steps, 1),
        )
        return self._obs_buffer[0], {}

    def _get_obs(self) -> np.ndarray:
        vel = self.plant.velocity.copy()
        R_body = self.plant.rotmat()
        rates = self.plant.body_rates.copy()

        visible, centre_cam, corners_cam, size_m = self.camera.observe_gate(
            self.gate.center,
            self.gate.get_corners(),
            np.array([self.gate.width, self.gate.height], dtype=np.float64),
            self.plant.position,
            R_body,
            rng=self.np_random,
        )
        obs = np.concatenate(
            [
                vel,
                R_body.flatten(),
                rates,
                self.prev_action.astype(np.float64),
                [1.0 if visible else 0.0],
                centre_cam.flatten(),
                corners_cam.flatten(),
                size_m.flatten(),
            ]
        )
        return obs.astype(np.float32)

    def _scale_action(self, action: np.ndarray) -> tuple[np.ndarray, float]:
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        rate_sp = np.array(
            [a[0] * self.max_rp_rate, a[1] * self.max_rp_rate, a[2] * self.max_y_rate],
            dtype=np.float64,
        )
        thrust_cmd = float(
            np.clip(self.nominal_hover_thr + a[3] * self.thrust_range, 0.15, 0.95)
        )
        return rate_sp, thrust_cmd

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        if self.act_delay_steps > 0:
            self._act_queue.append(action.copy())
            eff_action = self._act_queue.popleft()
        else:
            eff_action = action

        self.prev_position = self.plant.position.copy()
        rate_sp, thrust_cmd = self._scale_action(eff_action)
        pos, vel, quat, rates = self.plant.step_rl(rate_sp, thrust_cmd)
        self.current_step += 1

        info = {
            "gate_passed": False,
            "collision": False,
            "collision_type": None,
            "cross_offset": None,
        }

        if pos[2] >= 0.0:
            info["collision"] = True
            info["collision_type"] = "floor"
        elif pos[2] <= self.Z_BOUNDS[0]:
            info["collision"] = True
            info["collision_type"] = "ceiling"
        elif self.gate.check_frame_collision(self.prev_position, pos):
            info["collision"] = True
            info["collision_type"] = "gate_frame"
        elif not self.gate_passed:
            passed, cross_offset = self.gate.check_pass(self.prev_position, pos)
            if passed:
                info["gate_passed"] = True
                info["cross_offset"] = cross_offset
                self.gate_passed = True

        reward = self._compute_reward(info, action, pos, vel, rates)
        self.prev_action = action.copy()

        current_obs = self._get_obs()
        self._obs_buffer.append(current_obs)
        delayed_obs = self._obs_buffer[0]

        terminated = bool(info["collision"] or info["gate_passed"])
        oob = (
            pos[0] < self.X_BOUNDS[0]
            or pos[0] > self.X_BOUNDS[1]
            or pos[1] < self.Y_BOUNDS[0]
            or pos[1] > self.Y_BOUNDS[1]
        )
        dist_to_gate = float(np.linalg.norm(self.gate.center - pos))
        truncated = bool(
            self.current_step >= self.max_steps or oob or dist_to_gate > 8.0
        )

        return delayed_obs, float(reward), terminated, truncated, info

    def _compute_reward(
        self,
        info: dict,
        action: np.ndarray,
        pos: np.ndarray,
        vel: np.ndarray,
        rates: np.ndarray,
    ) -> float:
        if info["collision"]:
            return -10.0

        dist_prev = float(np.linalg.norm(self.gate.center - self.prev_position))
        dist_curr = float(np.linalg.norm(self.gate.center - pos))
        progress = 2.0 * (dist_prev - dist_curr)

        alignment = 0.0
        if dist_curr < 3.0:
            speed = float(np.linalg.norm(vel))
            if speed > 0.05:
                gate_normal = self.gate.get_rotation_matrix()[:, 0]
                cos_align = float(np.dot(vel / speed, gate_normal))
                alignment = 0.3 * cos_align * (1.0 - dist_curr / 3.0)

        # Regularization for smooth, upright flight
        rate_pen = 0.005 * float(np.dot(rates, rates))
        smooth_pen = 0.02 * float(np.sum((action - self.prev_action) ** 2))
        R_body = self.plant.rotmat()
        tilt_pen = 0.1 * (1.0 - float(R_body[2, 2]))
        alive = 0.01

        reward = progress + alignment + alive - rate_pen - smooth_pen - tilt_pen

        if info["gate_passed"]:
            cross_offset = info["cross_offset"]
            max_offset = np.hypot(self.gate.width * 0.5, self.gate.height * 0.5)
            centrality = max(0.0, 1.0 - float(np.linalg.norm(cross_offset)) / max_offset)
            reward += 15.0 + 10.0 * centrality

        return reward
