"""
fast_plant.py — High-speed 18-state F450 dynamics + inner 400 Hz rate-loop + RK4
for Option B RL training.

All coordinates are NED (+X forward, +Y right, +Z down).
Matches f450_sim_py/quad_dynamics.py & quad_control_cascade.py equations,
optimized in-place for fast multi-worker PPO rollouts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class OptionBPlantParams:
    m: float = 1.413
    g: float = 9.81
    Jb_diag: np.ndarray = None  # (3,)
    JR: float = 4.0e-5
    kT: float = 0.0095493
    ke: float = 0.0095493
    Rmot: float = 0.090
    MF: float = 0.004775
    cT: float = 1.5e-5
    cQ: float = 2.5e-7
    drag_coeff: float = 0.15

    # Battery (3S 5200mAh)
    Q0: float = 5.2
    Imax: float = 208.0
    E0: float = 11.4
    Epol: float = 0.135
    Eexp: float = 0.90
    Qexp: float = 0.35
    Rbat: float = 0.018
    Q_init: float = 5.2

    # Geometry (F450 X-config, arm=0.225m)
    arm: float = 0.225

    # ArduPilot-matched inner rate loop (400 Hz)
    hover_thr: float = 0.6801
    Kp_rate: np.ndarray = None
    Ki_rate: np.ndarray = None
    Kd_rate: np.ndarray = None
    int_lim: float = 0.50

    def __post_init__(self) -> None:
        if self.Jb_diag is None:
            self.Jb_diag = np.array([0.018, 0.019, 0.031], dtype=np.float64)
        else:
            self.Jb_diag = np.asarray(self.Jb_diag, dtype=np.float64)
        if self.Kp_rate is None:
            self.Kp_rate = np.array([0.085, 0.085, 0.180], dtype=np.float64)
        else:
            self.Kp_rate = np.asarray(self.Kp_rate, dtype=np.float64)
        if self.Ki_rate is None:
            self.Ki_rate = np.array([0.085, 0.085, 0.018], dtype=np.float64)
        else:
            self.Ki_rate = np.asarray(self.Ki_rate, dtype=np.float64)
        if self.Kd_rate is None:
            self.Kd_rate = np.array([0.0036, 0.0036, 0.0], dtype=np.float64)
        else:
            self.Kd_rate = np.asarray(self.Kd_rate, dtype=np.float64)


class FastF450RatePlant:
    """18-state F450 plant driven by [p_cmd, q_cmd, r_cmd, thrust_norm]."""

    def __init__(self, params: OptionBPlantParams | None = None):
        self.P = params or OptionBPlantParams()
        self.dt_phys = 1.0 / 800.0   # 800 Hz RK4 (2 substeps per 400 Hz rate tick)
        self.dt_rate = 1.0 / 400.0   # 400 Hz ArduPilot SCHED_LOOP_RATE
        self.substeps_per_rl = 16    # 16 * 1.25 ms = 20 ms (50 Hz RL)

        self._build_geometry_and_mixer()
        self.x = np.zeros(18, dtype=np.float64)
        self.rate_int = np.zeros(3, dtype=np.float64)
        self.w_prev = np.zeros(3, dtype=np.float64)
        self.delta = np.zeros(4, dtype=np.float64)
        self.reset()

    def _build_geometry_and_mixer(self) -> None:
        P = self.P
        az = np.deg2rad([45.0, 225.0, 315.0, 135.0])
        self.pos = np.column_stack([P.arm * np.cos(az), P.arm * np.sin(az), np.zeros(4)])
        self.dir = np.array([1.0, 1.0, -1.0, -1.0], dtype=np.float64)
        kq = P.cQ / P.cT
        # n = [0, 0, -1]
        B = np.zeros((4, 4), dtype=np.float64)
        for i in range(4):
            # cross(pos[i], [0,0,-1]) = [-pos[i,1], pos[i,0], 0]
            B[0, i] = -1.0
            B[1, i] = -self.pos[i, 1]
            B[2, i] = self.pos[i, 0]
            B[3, i] = self.dir[i] * kq
        self.Binv = np.linalg.pinv(B)
        self.Om_hover = math.sqrt(P.m * P.g / (4.0 * P.cT))

    def reset(
        self,
        position: np.ndarray | None = None,
        velocity: np.ndarray | None = None,
        quat: np.ndarray | None = None,
        Q_init: float | None = None,
    ) -> None:
        P = self.P
        self.x.fill(0.0)
        self.x[0:4] = self.Om_hover
        self.x[4:8] = quat if quat is not None else np.array([1.0, 0.0, 0.0, 0.0])
        self.x[4:8] /= np.linalg.norm(self.x[4:8])
        if velocity is not None:
            self.x[11:14] = velocity
        self.x[14:17] = position if position is not None else np.array([0.0, 0.0, -1.0])
        self.x[17] = Q_init if Q_init is not None else P.Q_init

        self.rate_int.fill(0.0)
        self.w_prev.fill(0.0)
        ehat = self._ocv(self.x[17])
        delta_h = (P.kT * self.Om_hover + P.Rmot * (P.cQ * self.Om_hover**2 + P.MF) / P.kT) / ehat
        self.delta.fill(min(max(delta_h, 0.0), 1.0))

    def _ocv(self, Qbat: float) -> float:
        P = self.P
        Qs = max(float(Qbat), 1e-3)
        return P.E0 - P.Epol * (P.Q0 / Qs) + P.Eexp * math.exp(-(P.Q0 - Qs) / P.Qexp)

    def _rate_control(self, rate_sp: np.ndarray, thrust_norm: float) -> None:
        P = self.P
        w = self.x[8:11]
        vbat = self._ocv(self.x[17])

        rate_err = rate_sp - w
        ang_accel = (w - self.w_prev) / self.dt_rate
        self.w_prev[0], self.w_prev[1], self.w_prev[2] = w[0], w[1], w[2]

        torque = P.Kp_rate * rate_err + self.rate_int - P.Kd_rate * ang_accel
        i_factor = np.maximum(0.0, 1.0 - (rate_err / 6.981317) ** 2)  # deg2rad(400)
        self.rate_int += i_factor * P.Ki_rate * rate_err * self.dt_rate
        np.clip(self.rate_int, -P.int_lim, P.int_lim, out=self.rate_int)

        coll = -min(max(float(thrust_norm), 0.0), 1.0)
        Fz_cmd = (coll / P.hover_thr) * P.m * P.g
        u = np.array([Fz_cmd, torque[0], torque[1], torque[2]], dtype=np.float64)
        T_mot = np.maximum(self.Binv @ u, 0.01)
        Om_cmd = np.sqrt(T_mot / P.cT)
        delta = (P.kT * Om_cmd + P.Rmot * (P.cQ * Om_cmd * Om_cmd + P.MF) / P.kT) / vbat
        np.clip(delta, 0.0, 1.0, out=self.delta)

    def _deriv(self, x: np.ndarray, delta: np.ndarray) -> np.ndarray:
        P = self.P
        Om = x[0:4]
        q0, q1, q2, q3 = x[4], x[5], x[6], x[7]
        qn = math.sqrt(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3)
        q0 /= qn; q1 /= qn; q2 /= qn; q3 /= qn
        wx, wy, wz = x[8], x[9], x[10]
        vx, vy, vz = x[11], x[12], x[13]

        Ehat = self._ocv(x[17])
        Imot = np.maximum((Ehat * delta - P.ke * Om) / P.Rmot, 0.0)
        Isig = min(float(np.dot(delta, Imot)), P.Imax)
        Ebat = Ehat - P.Rbat * Isig

        Qd = P.cQ * Om * Om
        MR = (P.kT / P.Rmot) * (Ebat * delta - P.ke * Om)
        Omdot = (MR - P.MF - Qd) / P.JR

        T = P.cT * Om * Om
        Fsum_z = -(T[0] + T[1] + T[2] + T[3])
        # n = [0, 0, -1]: tau_x = -sum(pos_y * T), tau_y = sum(pos_x * T), tau_z = sum(dir * Qd)
        tau_x = -float(np.dot(self.pos[:, 1], T))
        tau_y = float(np.dot(self.pos[:, 0], T))
        tau_z = float(np.dot(self.dir, Qd))
        hR_z = P.JR * float(np.dot(self.dir, Om))

        Jx, Jy, Jz = P.Jb_diag[0], P.Jb_diag[1], P.Jb_diag[2]
        Hx = Jx * wx
        Hy = Jy * wy
        Hz = Jz * wz + hR_z
        # tau - w x H
        wdot_x = (tau_x - (wy * Hz - wz * Hy)) / Jx
        wdot_y = (tau_y - (wz * Hx - wx * Hz)) / Jy
        wdot_z = (tau_z - (wx * Hy - wy * Hx)) / Jz

        # qdot = 0.5 * Omega(q) * w
        qdot0 = 0.5 * (-q1 * wx - q2 * wy - q3 * wz)
        qdot1 = 0.5 * (q0 * wx - q3 * wy + q2 * wz)
        qdot2 = 0.5 * (q3 * wx + q0 * wy - q1 * wz)
        qdot3 = 0.5 * (-q2 * wx + q1 * wy + q0 * wz)

        # vdot = R(q)*[0,0,Fsum_z]/m + [0,0,g] - (drag/m)*v
        r02 = 2.0 * (q1 * q3 + q0 * q2)
        r12 = 2.0 * (q2 * q3 - q0 * q1)
        r22 = 1.0 - 2.0 * (q1 * q1 + q2 * q2)
        inv_m = 1.0 / P.m
        drag_m = P.drag_coeff * inv_m
        vdot_x = r02 * Fsum_z * inv_m - drag_m * vx
        vdot_y = r12 * Fsum_z * inv_m - drag_m * vy
        vdot_z = r22 * Fsum_z * inv_m + P.g - drag_m * vz

        xdot = np.empty(18, dtype=np.float64)
        xdot[0:4] = Omdot
        xdot[4] = qdot0; xdot[5] = qdot1; xdot[6] = qdot2; xdot[7] = qdot3
        xdot[8] = wdot_x; xdot[9] = wdot_y; xdot[10] = wdot_z
        xdot[11] = vdot_x; xdot[12] = vdot_y; xdot[13] = vdot_z
        xdot[14] = vx; xdot[15] = vy; xdot[16] = vz
        xdot[17] = -Isig / 3600.0
        return xdot

    def step_rl(self, rate_sp: np.ndarray, thrust_norm: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Advance 20 ms (50 Hz RL step = 16x 800 Hz RK4 steps + 8x 400 Hz rate ticks)."""
        dt = self.dt_phys
        half_dt = 0.5 * dt
        sixth_dt = dt / 6.0
        for k in range(self.substeps_per_rl):
            if (k & 1) == 0:
                self._rate_control(rate_sp, thrust_norm)
            x = self.x
            d = self.delta
            k1 = self._deriv(x, d)
            k2 = self._deriv(x + half_dt * k1, d)
            k3 = self._deriv(x + half_dt * k2, d)
            k4 = self._deriv(x + dt * k3, d)
            xn = x + sixth_dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            qn = math.sqrt(xn[4]**2 + xn[5]**2 + xn[6]**2 + xn[7]**2)
            xn[4:8] /= qn
            if xn[17] < 0.0:
                xn[17] = 0.0
            self.x = xn
        return self.position, self.velocity, self.quat, self.body_rates

    @property
    def position(self) -> np.ndarray:
        return self.x[14:17]

    @property
    def velocity(self) -> np.ndarray:
        return self.x[11:14]

    @property
    def quat(self) -> np.ndarray:
        return self.x[4:8]

    @property
    def body_rates(self) -> np.ndarray:
        return self.x[8:11]

    def rotmat(self) -> np.ndarray:
        q0, q1, q2, q3 = self.x[4], self.x[5], self.x[6], self.x[7]
        return np.array(
            [
                [1.0 - 2.0 * (q2 * q2 + q3 * q3), 2.0 * (q1 * q2 - q0 * q3), 2.0 * (q1 * q3 + q0 * q2)],
                [2.0 * (q1 * q2 + q0 * q3), 1.0 - 2.0 * (q1 * q1 + q3 * q3), 2.0 * (q2 * q3 - q0 * q1)],
                [2.0 * (q1 * q3 - q0 * q2), 2.0 * (q2 * q3 + q0 * q1), 1.0 - 2.0 * (q1 * q1 + q2 * q2)],
            ],
            dtype=np.float64,
        )
