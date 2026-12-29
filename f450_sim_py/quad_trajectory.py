"""
quad_trajectory.py — Exact Python port of src/quadTrajectory.m.

Provides:
    - build_mission_traj(WP, segT, yawT, dt, use_double=False)
    - build_lemniscate(dt, A=4.0, B=4.0, z0=-2.0, z1=-4.0, Tloop=30.0, laps=1)
"""

from __future__ import annotations

import numpy as np


def _scurve(qi: float, qf: float, tf: float, V: float, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """3-segment trapezoidal-velocity profile."""
    t = np.arange(0.0, tf + 0.5 * dt, dt, dtype=np.float64)
    # Match MATLAB (0:TS:tf) length closely when tf is an integer multiple of dt
    if t[-1] > tf + 1e-12:
        t = t[:-1]
    V = abs(V) * np.sign(qf - qi)
    tb = (qi - qf + V * tf) / V
    a = V / tb
    p = np.zeros_like(t)
    pd = np.zeros_like(t)
    m1 = t <= tb
    m2 = (t > tb) & (t <= tf - tb)
    m3 = t > tf - tb
    p[m1] = qi + 0.5 * a * t[m1] ** 2
    pd[m1] = a * t[m1]
    p[m2] = 0.5 * (qf + qi - V * tf) + V * t[m2]
    pd[m2] = V
    p[m3] = qf - 0.5 * a * tf**2 + a * tf * t[m3] - 0.5 * a * t[m3] ** 2
    pd[m3] = a * tf - a * t[m3]
    return p, pd


def _double_scurve(
    qi: float, qf: float, tf: float, V: float, Tj: float, dt: float
) -> tuple[np.ndarray, np.ndarray]:
    """7-segment constant-jerk S-curve profile."""
    h = abs(qf - qi)
    sgn = np.sign(qf - qi)
    t = np.arange(0.0, tf + 0.5 * dt, dt, dtype=np.float64)
    if t[-1] > tf + 1e-12:
        t = t[:-1]
    n = t.size
    if h == 0.0:
        return np.full(n, qi, dtype=np.float64), np.zeros(n, dtype=np.float64)

    Ta = tf - h / V
    amax = V / (Ta - Tj)
    J = amax / Tj
    Tv = max(tf - 2.0 * Ta, 0.0)

    t1, t2, t3 = Tj, Ta - Tj, Ta
    t4, t5, t6 = Ta + Tv, Ta + Tv + Tj, tf - Tj
    v1 = 0.5 * J * Tj**2
    p1 = J * Tj**3 / 6.0
    d2 = t2 - t1
    v2 = v1 + amax * d2
    p2 = p1 + v1 * d2 + 0.5 * amax * d2**2
    p3 = p2 + v2 * Tj + 0.5 * amax * Tj**2 - J * Tj**3 / 6.0
    p4 = p3 + V * Tv
    v5 = V - 0.5 * J * Tj**2
    p5 = p4 + V * Tj - J * Tj**3 / 6.0
    d6 = Ta - 2.0 * Tj
    v6 = v5 - amax * d6
    p6 = p5 + v5 * d6 - 0.5 * amax * d6**2

    p = np.zeros(n, dtype=np.float64)
    pd = np.zeros(n, dtype=np.float64)
    m1 = t <= t1
    m2 = (t > t1) & (t <= t2)
    m3 = (t > t2) & (t <= t3)
    m4 = (t > t3) & (t <= t4)
    m5 = (t > t4) & (t <= t5)
    m6 = (t > t5) & (t <= t6)
    m7 = t > t6

    a = t[m1]
    pd[m1] = 0.5 * J * a**2
    p[m1] = J * a**3 / 6.0
    a = t[m2] - t1
    pd[m2] = v1 + amax * a
    p[m2] = p1 + v1 * a + 0.5 * amax * a**2
    a = t[m3] - t2
    pd[m3] = v2 + amax * a - 0.5 * J * a**2
    p[m3] = p2 + v2 * a + 0.5 * amax * a**2 - J * a**3 / 6.0
    a = t[m4] - t3
    pd[m4] = V
    p[m4] = p3 + V * a
    a = t[m5] - t4
    pd[m5] = V - 0.5 * J * a**2
    p[m5] = p4 + V * a - J * a**3 / 6.0
    a = t[m6] - t5
    pd[m6] = v5 - amax * a
    p[m6] = p5 + v5 * a - 0.5 * amax * a**2
    a = t[m7] - t6
    pd[m7] = v6 - amax * a + 0.5 * J * a**2
    p[m7] = p6 + v6 * a - 0.5 * amax * a**2 + J * a**3 / 6.0

    return qi + sgn * p, sgn * pd


def build_mission_traj(
    WP: np.ndarray,
    segT: list[float] | np.ndarray,
    yawT: float,
    dt: float,
    use_double: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Waypoint mission trajectory returning (t, REF [N,4], REFd [N,4])."""
    WP = np.asarray(WP, dtype=np.float64)
    T_parts: list[np.ndarray] = []
    P_parts: list[np.ndarray] = []
    Pd_parts: list[np.ndarray] = []
    toff = 0.0

    for i in range(WP.shape[0] - 1):
        qi, qf = WP[i], WP[i + 1]
        tf = float(segT[i])
        t = np.arange(0.0, tf + 0.5 * dt, dt, dtype=np.float64)
        if t[-1] > tf + 1e-12:
            t = t[:-1]
        n = t.size
        p = np.zeros((n, 4), dtype=np.float64)
        pd = np.zeros((n, 4), dtype=np.float64)

        for k in range(3):
            if abs(qf[k] - qi[k]) < 1e-9:
                p[:, k] = qi[k]
                continue
            V = 1.5 * abs(qf[k] - qi[k]) / tf
            if use_double:
                pp, pv = _double_scurve(qi[k], qf[k], tf, V, tf / 8.0, dt)
            else:
                pp, pv = _scurve(qi[k], qf[k], tf, V, dt)
            p[:n, k] = pp[:n]
            pd[:n, k] = pv[:n]
        p[:, 3] = qi[3]
        if i > 0:
            t, p, pd = t[1:], p[1:], pd[1:]
        T_parts.append(t + toff)
        P_parts.append(p)
        Pd_parts.append(pd)
        toff += tf

        dpsi = ((qf[3] - qi[3] + np.pi) % (2.0 * np.pi)) - np.pi
        if abs(dpsi) > 1e-6:
            tw = np.arange(dt, yawT + 0.5 * dt, dt, dtype=np.float64)
            if tw[-1] > yawT + 1e-12:
                tw = tw[:-1]
            nw = tw.size
            pw = np.zeros((nw, 4), dtype=np.float64)
            vw = np.zeros((nw, 4), dtype=np.float64)
            pw[:, 0:3] = qf[0:3]
            f = tw / yawT
            pw[:, 3] = qi[3] + dpsi * (0.5 - 0.5 * np.cos(np.pi * f))
            T_parts.append(tw + toff)
            P_parts.append(pw)
            Pd_parts.append(vw)
            toff += yawT

    return np.concatenate(T_parts), np.vstack(P_parts), np.vstack(Pd_parts)


def build_lemniscate(
    dt: float,
    A: float = 4.0,
    B: float = 4.0,
    z0: float = -2.0,
    z1: float = -4.0,
    Tloop: float = 30.0,
    laps: int = 1,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Gerono lemniscate trajectory returning (t, REF, REFd, YAWRATE)."""
    Ttot = Tloop * laps
    w = 2.0 * np.pi / Tloop
    T = np.arange(0.0, Ttot + 0.5 * dt, dt, dtype=np.float64)
    if T[-1] > Ttot + 1e-12:
        T = T[:-1]
    x = A * np.sin(w * T)
    xd = A * w * np.cos(w * T)
    y = 0.5 * B * np.sin(2.0 * w * T)
    yd = B * w * np.cos(2.0 * w * T)
    z = z0 + (z1 - z0) * (T / Ttot)
    zd = np.full_like(T, (z1 - z0) / Ttot)
    yaw = np.arctan2(yd, xd)

    REF = np.column_stack([x, y, z, yaw])
    REFd = np.column_stack([xd, yd, zd, np.zeros_like(T)])
    YAWRATE = np.gradient(np.unwrap(yaw), dt)
    return T, REF, REFd, YAWRATE
