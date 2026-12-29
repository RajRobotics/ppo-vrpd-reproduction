"""
camera_model.py — Stereo camera model in NED (+X fwd, +Y right, +Z down)
and OpenCV optical RDF (+X right, +Y down, +Z fwd).
"""

from __future__ import annotations

import numpy as np

# Body NED (+X fwd, +Y right, +Z down) -> Camera RDF (+X right, +Y down, +Z fwd)
R_CAM_BODY_NED = np.array(
    [
        [0.0, 1.0, 0.0],   # cam X (right)   <- body Y (right)
        [0.0, 0.0, 1.0],   # cam Y (down)    <- body Z (down)
        [1.0, 0.0, 0.0],   # cam Z (forward) <- body X (forward)
    ],
    dtype=np.float64,
)


class CameraModelNED:
    def __init__(
        self,
        fov_deg: float = 50.0,
        max_range_m: float = 6.0,
        centre_noise_std: float = 0.03,
        corner_noise_std: float = 0.02,
        dropout_prob: float = 0.10,
    ):
        self.fov_half_rad = np.radians(fov_deg / 2.0)
        self.max_range = max_range_m
        self.centre_noise_std = centre_noise_std
        self.corner_noise_std = corner_noise_std
        self.dropout_prob = dropout_prob

    def world_to_camera(
        self, p_world: np.ndarray, drone_pos: np.ndarray, R_body: np.ndarray
    ) -> np.ndarray:
        R_total = R_CAM_BODY_NED @ R_body.T
        if p_world.ndim == 1:
            return R_total @ (p_world - drone_pos)
        return (R_total @ (p_world - drone_pos).T).T

    def is_visible(self, p_cam: np.ndarray) -> bool:
        if p_cam[2] <= 0.0:
            return False
        if float(np.linalg.norm(p_cam)) > self.max_range:
            return False
        angle = np.arctan2(np.hypot(p_cam[0], p_cam[1]), p_cam[2])
        return bool(angle < self.fov_half_rad)

    def observe_gate(
        self,
        gate_centre_world: np.ndarray,
        gate_corners_world: np.ndarray,
        gate_size: np.ndarray,
        drone_pos: np.ndarray,
        R_body: np.ndarray,
        rng: np.random.Generator | None = None,
    ) -> tuple[bool, np.ndarray, np.ndarray, np.ndarray]:
        centre_cam = self.world_to_camera(gate_centre_world, drone_pos, R_body)
        corners_cam = self.world_to_camera(gate_corners_world, drone_pos, R_body)

        if not self.is_visible(centre_cam):
            return False, np.zeros(3), np.zeros((4, 3)), np.zeros(2)

        r = rng if rng is not None else np.random
        if r.random() < self.dropout_prob:
            return False, np.zeros(3), np.zeros((4, 3)), np.zeros(2)

        if self.centre_noise_std > 0.0 or self.corner_noise_std > 0.0:
            dist = float(np.linalg.norm(centre_cam))
            dist_scale = max(1.0, dist / 2.0)
            centre_cam = centre_cam + r.normal(0.0, self.centre_noise_std * dist_scale, 3)
            corners_cam = corners_cam + r.normal(0.0, self.corner_noise_std * dist_scale, corners_cam.shape)
            size_m = np.maximum(
                gate_size + r.normal(0.0, self.corner_noise_std * dist_scale, 2),
                0.05,
            )
        else:
            size_m = gate_size.copy()

        return True, centre_cam, corners_cam, size_m
