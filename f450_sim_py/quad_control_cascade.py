"""
quad_control_cascade.py — Exact Python port of src/quadControlCascade.m.

Also includes `rate_thrust_step` for Option B (direct [p, q, r, T] control
feeding directly into the inner rate PID + mixer, bypassing pos/vel/att loops).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .quad_dynamics import ocv_from_charge
from .quad_params import QuadParams
from .quat_utils import canon, dcm_z, q_between, qinv, qmul, yaw_quat


@dataclass
class CascadeState:
    rate_int: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    vel_int: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    w_prev: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    v_prev: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    # Held zero-order outputs
    coll: float = -0.5
    qd: np.ndarray = field(default_factory=lambda: np.array([1.0, 0.0, 0.0, 0.0]))
    rate_sp: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    delta: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float64))
    vel_sp: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    T_mot: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float64))
    torque: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    Fz_cmd: float = 0.0
    # Per-loop periods
    dt_pos: float = 0.02
    dt_att: float = 0.004
    dt_rate: float = 0.001


def build_mixer(P: QuadParams) -> np.ndarray:
    """Build 4x4 control allocation pseudoinverse Binv ([Fz; tau] -> motor thrusts)."""
    kq = P.cQ / P.cT
    B = np.zeros((4, 4), dtype=np.float64)
    for i in range(4):
        tau = np.cross(P.pos[i, :], P.n)
        B[0, i] = P.n[2]
        B[1, i] = tau[0]
        B[2, i] = tau[1]
        B[3, i] = -P.dir[i] * P.n[2] * kq
    return np.linalg.pinv(B)


def rotor_command(
    coll: float,
    torque: np.ndarray,
    P: QuadParams,
    Binv: np.ndarray,
    vbat: float,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Map [collective; torque] -> per-rotor PWM [0, 1] using stationary inversion
    of motor model (Stephan Eq. 3.36) with proactive live voltage compensation.
    """
    Fz_cmd = coll / P.hover_thr * P.m * P.g
    u = np.empty(4, dtype=np.float64)
    u[0] = Fz_cmd
    u[1:4] = torque
    T_mot = np.maximum(Binv @ u, 0.01)
    Om_cmd = np.sqrt(T_mot / P.cT)
    delta = (
        P.kT * Om_cmd + P.Rmot * (P.cQ * (Om_cmd**2) + P.MF) / P.kT
    ) / vbat
    delta = np.clip(delta, 0.0, 1.0)
    return delta, T_mot


def cascade_init(P: QuadParams) -> CascadeState:
    """Initialize cascade controller state (matches cascadeInit in MATLAB)."""
    return CascadeState(
        rate_int=np.zeros(3, dtype=np.float64),
        vel_int=np.zeros(3, dtype=np.float64),
        w_prev=np.zeros(3, dtype=np.float64),
        v_prev=np.zeros(3, dtype=np.float64),
        coll=-P.hover_thr,
        qd=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64),
        rate_sp=np.zeros(3, dtype=np.float64),
        delta=np.full(4, P.delta_hover, dtype=np.float64),
        vel_sp=np.zeros(3, dtype=np.float64),
        T_mot=np.full(4, P.m * P.g / 4.0, dtype=np.float64),
        torque=np.zeros(3, dtype=np.float64),
        Fz_cmd=-P.m * P.g,
        dt_pos=1.0 / P.f_pos,
        dt_att=1.0 / P.f_att,
        dt_rate=1.0 / P.f_rate,
    )


def attitude_control(q: np.ndarray, qd: np.ndarray, P: QuadParams) -> np.ndarray:
    """Yaw-weighted reduced-attitude quaternion P controller -> body rate setpoint."""
    q = q / np.linalg.norm(q)
    qd = qd / np.linalg.norm(qd)
    e_z = dcm_z(q)
    e_z_d = dcm_z(qd)
    qd_red = q_between(e_z, e_z_d)
    if abs(qd_red[1]) > 1.0 - 1e-5 or abs(qd_red[2]) > 1.0 - 1e-5:
        qd_full = qd
    else:
        qd_full = qmul(qd_red, q)

    q_mix = canon(qmul(qinv(qd_full), qd))
    q_mix_0 = float(np.clip(q_mix[0], -1.0, 1.0))
    q_mix_3 = float(np.clip(q_mix[3], -1.0, 1.0))
    qd_m = qmul(
        qd_full,
        np.array(
            [np.cos(P.yaw_w * np.arccos(q_mix_0)), 0.0, 0.0, np.sin(P.yaw_w * np.arcsin(q_mix_3))],
            dtype=np.float64,
        ),
    )
    qe = canon(qmul(qinv(q), qd_m))
    rate_sp = 2.0 * qe[1:4] * P.Kp_att
    return np.clip(rate_sp, -P.rate_max, P.rate_max)


def cascade_step(
    x: np.ndarray,
    ref: dict,
    st: CascadeState,
    P: QuadParams,
    Binv: np.ndarray,
    run_pos: bool = True,
    run_att: bool = True,
    run_rate: bool = True,
) -> tuple[np.ndarray, CascadeState]:
    """
    One multi-rate cascade controller step (matches cascadeStep in MATLAB).

    ref keys:
        pos_sp (3,), vel_ff (3,), yaw_sp (float), optional yaw_rate_ff (float).
    """
    q = x[4:8]
    w = x[8:11]
    vel = x[11:14]
    pos = x[14:17]
    vbat = ocv_from_charge(float(x[17]), P)

    # --- Position (P) -> velocity sp; Velocity (PID) -> accel sp; bridge ---
    if run_pos:
        dt = st.dt_pos
        vel_sp = (np.asarray(ref["pos_sp"], dtype=np.float64) - pos) * P.Kp_pos + np.asarray(
            ref["vel_ff"], dtype=np.float64
        )
        vel_sp[0:2] = np.clip(vel_sp[0:2], -P.vmax_xy, P.vmax_xy)
        vel_sp[2] = float(np.clip(vel_sp[2], -P.vmax_up, P.vmax_dn))
        st.vel_sp = vel_sp

        vel_err = vel_sp - vel
        vel_dot = (vel - st.v_prev) / dt
        st.v_prev = vel.copy()
        acc_sp = vel_err * P.Kp_vel + st.vel_int - vel_dot * P.Kd_vel
        st.vel_int = st.vel_int + vel_err * P.Ki_vel * dt
        st.vel_int[2] = float(np.clip(st.vel_int[2], -P.g, P.g))

        z_sf = -P.g + acc_sp[2]
        body_z = np.array([-acc_sp[0], -acc_sp[1], -z_sf], dtype=np.float64)
        body_z = body_z / np.linalg.norm(body_z)
        thr_z = acc_sp[2] * (P.hover_thr / P.g) - P.hover_thr
        st.coll = float(min(thr_z / body_z[2], -0.12))
        qz = q_between(np.array([0.0, 0.0, -1.0]), -body_z / np.linalg.norm(body_z))
        qd = qmul(qz, yaw_quat(float(ref["yaw_sp"])))
        st.qd = qd / np.linalg.norm(qd)

    # --- Attitude (quaternion P) -> rate sp; + optional yaw-rate feedforward ---
    if run_att:
        st.rate_sp = attitude_control(q, st.qd, P)
        if "yaw_rate_ff" in ref and ref["yaw_rate_ff"] is not None:
            st.rate_sp[2] += float(ref["yaw_rate_ff"])

    # --- Rate (PID + FF) -> torque; mixer allocation ---
    if run_rate:
        dt = st.dt_rate
        rate_err = st.rate_sp - w
        ang_accel = (w - st.w_prev) / dt
        st.w_prev = w.copy()
        torque = (
            P.Kp_rate * rate_err
            + st.rate_int
            - P.Kd_rate * ang_accel
            + P.Kff_rate * st.rate_sp
        )
        i_factor = np.maximum(0.0, 1.0 - (rate_err / np.deg2rad(400.0)) ** 2)
        st.rate_int = st.rate_int + i_factor * P.Ki_rate * rate_err * dt
        st.rate_int = np.clip(st.rate_int, -P.int_lim, P.int_lim)
        st.torque = torque
        st.Fz_cmd = float(st.coll / P.hover_thr * P.m * P.g)
        st.delta, st.T_mot = rotor_command(st.coll, torque, P, Binv, vbat)

    return st.delta.copy(), st


def rate_thrust_step(
    x: np.ndarray,
    rate_sp: np.ndarray,
    thrust_norm: float,
    st: CascadeState,
    P: QuadParams,
    Binv: np.ndarray,
) -> tuple[np.ndarray, CascadeState]:
    """
    Direct body-rate + collective thrust control step (for Option B RL training).

    Inputs:
        rate_sp:     desired body angular rates [p, q, r] in rad/s
        thrust_norm: normalized collective thrust in [0, 1] (~P.hover_thr = hover)
    """
    w = x[8:11]
    vbat = ocv_from_charge(float(x[17]), P)
    st.rate_sp = np.clip(np.asarray(rate_sp, dtype=np.float64), -P.rate_max, P.rate_max)
    st.coll = -float(np.clip(thrust_norm, 0.0, 1.0))

    dt = st.dt_rate
    rate_err = st.rate_sp - w
    ang_accel = (w - st.w_prev) / dt
    st.w_prev = w.copy()
    torque = (
        P.Kp_rate * rate_err
        + st.rate_int
        - P.Kd_rate * ang_accel
        + P.Kff_rate * st.rate_sp
    )
    i_factor = np.maximum(0.0, 1.0 - (rate_err / np.deg2rad(400.0)) ** 2)
    st.rate_int = st.rate_int + i_factor * P.Ki_rate * rate_err * dt
    st.rate_int = np.clip(st.rate_int, -P.int_lim, P.int_lim)
    st.torque = torque
    st.Fz_cmd = float(st.coll / P.hover_thr * P.m * P.g)
    st.delta, st.T_mot = rotor_command(st.coll, torque, P, Binv, vbat)
    return st.delta.copy(), st
