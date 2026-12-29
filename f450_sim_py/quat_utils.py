"""
quat_utils.py — Exact Python port of src/quatUtils.m.

Convention:
    q = [q0, q1, q2, q3] (scalar-first, body -> geodetic/world NED frame).
"""

from __future__ import annotations

import numpy as np


def qmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Hamilton quaternion product a * b (scalar-first)."""
    a0, a1, a2, a3 = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    b0, b1, b2, b3 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    return np.array(
        [
            a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
            a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
            a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
            a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
        ],
        dtype=np.float64,
    )


def qinv(q: np.ndarray) -> np.ndarray:
    """Conjugate / inverse of a unit quaternion."""
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def canon(q: np.ndarray) -> np.ndarray:
    """Force scalar part q[0] >= 0 (canonical hemisphere)."""
    q = np.asarray(q, dtype=np.float64)
    return -q if q[0] < 0.0 else q.copy()


def quat_to_R(q: np.ndarray) -> np.ndarray:
    """Unit quaternion -> 3x3 rotation matrix (body -> world)."""
    q0 = float(q[0])
    q1, q2, q3 = float(q[1]), float(q[2]), float(q[3])
    qx = np.array(
        [
            [0.0, -q3, q2],
            [q3, 0.0, -q1],
            [-q2, q1, 0.0],
        ],
        dtype=np.float64,
    )
    return np.eye(3, dtype=np.float64) + 2.0 * q0 * qx + 2.0 * (qx @ qx)


def quat_omega(q: np.ndarray) -> np.ndarray:
    """4x3 matrix Omega(q) for kinematics qdot = 0.5 * Omega(q) * omega_body."""
    q0, q1, q2, q3 = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            [-q1, -q2, -q3],
            [q0, -q3, q2],
            [q3, q0, -q1],
            [-q2, q1, q0],
        ],
        dtype=np.float64,
    )


def dcm_z(q: np.ndarray) -> np.ndarray:
    """Body z-axis expressed in world frame (3rd column of R)."""
    q0, q1, q2, q3 = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return np.array(
        [
            2.0 * (q1 * q3 + q0 * q2),
            2.0 * (q2 * q3 - q0 * q1),
            1.0 - 2.0 * (q1 * q1 + q2 * q2),
        ],
        dtype=np.float64,
    )


def q_between(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """Shortest-arc unit quaternion rotating vector v1 -> v2."""
    v1 = np.asarray(v1, dtype=np.float64)
    v2 = np.asarray(v2, dtype=np.float64)
    v1 = v1 / np.linalg.norm(v1)
    v2 = v2 / np.linalg.norm(v2)
    d = float(np.dot(v1, v2))
    ax = np.cross(v1, v2)
    if d < -0.99999:
        return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
    s = float(np.sqrt((1.0 + d) * 2.0))
    q = np.array([s * 0.5, ax[0] / s, ax[1] / s, ax[2] / s], dtype=np.float64)
    return q / np.linalg.norm(q)


def yaw_quat(psi: float) -> np.ndarray:
    """Yaw angle [rad] -> unit quaternion about world z-axis."""
    half = 0.5 * float(psi)
    return np.array([np.cos(half), 0.0, 0.0, np.sin(half)], dtype=np.float64)


def quat_to_eul_zyx(q: np.ndarray) -> np.ndarray:
    """Quaternion -> [roll, pitch, yaw] Euler angles (ZYX convention, rad)."""
    q = np.asarray(q, dtype=np.float64)
    q = q / np.linalg.norm(q)
    q0, q1, q2, q3 = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    roll = np.arctan2(2.0 * (q0 * q1 + q2 * q3), 1.0 - 2.0 * (q1 * q1 + q2 * q2))
    pitch = np.arcsin(np.clip(2.0 * (q0 * q2 - q3 * q1), -1.0, 1.0))
    yaw = np.arctan2(2.0 * (q0 * q3 + q1 * q2), 1.0 - 2.0 * (q2 * q2 + q3 * q3))
    return np.array([roll, pitch, yaw], dtype=np.float64)
