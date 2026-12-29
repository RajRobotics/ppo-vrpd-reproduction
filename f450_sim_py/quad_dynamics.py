"""
quad_dynamics.py — Exact Python port of src/quadDynamics.m.

18-element state vector (0-indexed):
    x[0:4]   Omega      — rotor speeds [rad/s]
    x[4:8]   q          — attitude quaternion (body -> geodetic NED), scalar-first
    x[8:11]  omega_body — body angular rate (p, q, r) [rad/s]
    x[11:14] v_g        — velocity in geodetic NED [m/s]
    x[14:17] r_g        — position in geodetic NED [m]
    x[17]    Qbat       — battery state of charge [Ah]

Control input:
    delta[0:4] in [0, 1] — per-rotor PWM command (duty cycle).
"""

from __future__ import annotations

import numpy as np

from .quad_params import QuadParams
from .quat_utils import quat_omega, quat_to_R


def ocv_from_charge(Qbat: float, P: QuadParams) -> float:
    """LiPo open-circuit voltage Ehat(Q) (Stephan Eq. 3.53)."""
    b = P.bat
    Qsafe = max(float(Qbat), 1e-3)
    return float(
        b.E0 - b.Epol * (b.Q0 / Qsafe) + b.Eexp * np.exp(-(b.Q0 - Qsafe) / b.Qexp)
    )


def battery_voltage(x: np.ndarray, P: QuadParams) -> float:
    """Open-circuit battery voltage Ehat(Q) at current state x."""
    return ocv_from_charge(float(x[17]), P)


def pack_current(x: np.ndarray, delta: np.ndarray, P: QuadParams) -> float:
    """Quasi-static pack current I_Sigma [A] (Stephan Eqs. 3.33 / 3.42b)."""
    Om = np.asarray(x[0:4], dtype=np.float64)
    delta = np.clip(np.asarray(delta, dtype=np.float64).reshape(4), 0.0, 1.0)
    Ehat = ocv_from_charge(float(x[17]), P)
    Imot = np.maximum((Ehat * delta - P.ke * Om) / P.Rmot, 0.0)
    return float(min(np.sum(delta * Imot), P.bat.Imax))


def quad_deriv(x: np.ndarray, delta: np.ndarray, P: QuadParams) -> np.ndarray:
    """State derivative dx/dt (Stephan Eq. 3.101 + BLDC motor + LiPo battery)."""
    x = np.asarray(x, dtype=np.float64)
    Om = x[0:4]
    q = x[4:8]
    q = q / np.linalg.norm(q)
    w = x[8:11]
    v = x[11:14]
    Qbat = float(x[17])
    delta = np.clip(np.asarray(delta, dtype=np.float64).reshape(4), 0.0, 1.0)

    # --- Battery: OCV -> quasi-static motor currents -> sagged terminal voltage
    Ehat = ocv_from_charge(Qbat, P)
    Imot = np.maximum((Ehat * delta - P.ke * Om) / P.Rmot, 0.0)
    Isig = min(float(np.sum(delta * Imot)), P.bat.Imax)
    Ebat = Ehat - P.bat.Rbat * Isig

    # --- Motor dynamics (Eq. 3.36) driven by live terminal voltage
    Qd = P.cQ * (Om**2)
    MR = (P.kT / P.Rmot) * (Ebat * delta - P.ke * Om)
    Omdot = (MR - P.MF - Qd) / P.JR

    # --- Per-rotor thrust, body force/torque, rotor angular momentum
    T = P.cT * (Om**2)
    Fsum = np.zeros(3, dtype=np.float64)
    tau = np.zeros(3, dtype=np.float64)
    rotor_ang = np.zeros(3, dtype=np.float64)
    z_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    for i in range(4):
        Fi = P.n * T[i]
        Fsum += Fi
        tau += np.cross(P.pos[i, :], Fi) - P.dir[i] * P.n * Qd[i]
        rotor_ang += P.dir[i] * P.JR * Om[i] * z_hat

    # --- Rotational dynamics with gyroscopic coupling (tau_spin omitted as in MATLAB)
    wdot = np.linalg.solve(P.Jb, tau - np.cross(w, P.Jb @ w + rotor_ang))

    # --- Kinematics, translation (NED, gravity +z), position
    qdot = 0.5 * (quat_omega(q) @ w)
    vdot = (quat_to_R(q) @ Fsum) / P.m + np.array([0.0, 0.0, P.g], dtype=np.float64)
    if P.drag_coeff != 0.0:
        vdot = vdot - (P.drag_coeff / P.m) * v
    rdot = v

    # --- Battery Coulomb counting: Ah/s
    Qdot = -Isig / 3600.0

    xdot = np.empty(18, dtype=np.float64)
    xdot[0:4] = Omdot
    xdot[4:8] = qdot
    xdot[8:11] = wdot
    xdot[11:14] = vdot
    xdot[14:17] = rdot
    xdot[17] = Qdot
    return xdot


def rk4_step(x: np.ndarray, delta: np.ndarray, P: QuadParams, dt: float) -> np.ndarray:
    """Single fixed-step RK4 integration step with quaternion renorm & Qbat >= 0."""
    x = np.asarray(x, dtype=np.float64)
    k1 = quad_deriv(x, delta, P)
    k2 = quad_deriv(x + 0.5 * dt * k1, delta, P)
    k3 = quad_deriv(x + 0.5 * dt * k2, delta, P)
    k4 = quad_deriv(x + dt * k3, delta, P)
    xn = x + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    xn[4:8] = xn[4:8] / np.linalg.norm(xn[4:8])
    xn[17] = max(float(xn[17]), 0.0)
    return xn
