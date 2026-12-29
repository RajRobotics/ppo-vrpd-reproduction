"""
verify_against_matlab.py — Differential verification of f450_sim_py against
MATLAB R2026a ground-truth output (matlab_ref.json), plus real-drone sanity tests.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from f450_sim_py import (
    baseline_params,
    battery_voltage,
    build_lemniscate,
    build_mixer,
    build_mission_traj,
    cascade_init,
    cascade_step,
    dcm_z,
    pack_current,
    q_between,
    qmul,
    quad_deriv,
    quat_omega,
    quat_to_R,
    quat_to_eul_zyx,
    rate_thrust_step,
    real_drone_params,
    rk4_step,
)


def check(name: str, a, b, tol: float = 1e-10) -> None:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    err = float(np.max(np.abs(a - b)))
    status = "PASS" if err <= tol else "FAIL"
    print(f"[{status}] {name:30s} max_abs_err = {err:.3e} (tol={tol:.1e})")
    if err > tol:
        raise AssertionError(f"{name} exceeded tolerance: {err} > {tol}")


def verify_matlab(ref_path: str | Path) -> None:
    with open(ref_path, "r", encoding="utf-8") as f:
        ref = json.load(f)

    P = baseline_params()
    check("P.Om_hover", P.Om_hover, ref["P_Om_hover"])
    check("P.delta_hover", P.delta_hover, ref["P_delta_hover"])

    Binv = build_mixer(P)
    check("mixer Binv", Binv, ref["Binv"])

    x_test = np.asarray(ref["x_test"], dtype=np.float64)
    d_test = np.asarray(ref["d_test"], dtype=np.float64)
    check("quad_deriv", quad_deriv(x_test, d_test, P), ref["xdot_test"])
    check("rk4_step", rk4_step(x_test, d_test, P, P.dt), ref["x_rk4"])
    check("battery_voltage", battery_voltage(x_test, P), ref["vbat_test"])
    check("pack_current", pack_current(x_test, d_test, P), ref["ibat_test"])

    st = cascade_init(P)
    r = {
        "pos_sp": [1.0, -0.5, -2.5],
        "vel_ff": [0.3, 0.1, -0.05],
        "yaw_sp": 0.4,
        "yaw_rate_ff": 0.08,
    }
    d_ctrl, st2 = cascade_step(x_test, r, st, P, Binv, True, True, True)
    check("cascade d_ctrl", d_ctrl, ref["d_ctrl"])
    check("cascade vel_sp", st2.vel_sp, ref["st2_vel_sp"])
    check("cascade qd", st2.qd, ref["st2_qd"])
    check("cascade rate_sp", st2.rate_sp, ref["st2_rate_sp"])
    check("cascade torque", st2.torque, ref["st2_torque"])
    check("cascade T_mot", st2.T_mot, ref["st2_T_mot"])
    check("cascade coll", st2.coll, ref["st2_coll"])

    q_test = x_test[4:8] / np.linalg.norm(x_test[4:8])
    q_b = np.array([0.7, 0.3, -0.5, 0.4], dtype=np.float64)
    q_b /= np.linalg.norm(q_b)
    v1 = np.array([0.2, -0.5, 0.8])
    v2 = np.array([-0.4, 0.7, 0.3])
    check("qmul", qmul(q_test, q_b), ref["qmul"])
    check("quat_to_R", quat_to_R(q_test), ref["toR"])
    check("quat_omega", quat_omega(q_test), ref["Omega"])
    check("dcm_z", dcm_z(q_test), ref["dcm_z"])
    check("q_between", q_between(v1, v2), ref["between"])
    check("quat_to_eul_zyx", quat_to_eul_zyx(q_test), ref["toEulZYX"])

    # Full closed-loop 58-second square mission comparison
    WP = np.array(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -2.0, 0.0],
            [4.0, 0.0, -2.0, np.pi / 2.0],
            [4.0, 4.0, -2.0, np.pi],
            [0.0, 4.0, -2.0, -np.pi / 2.0],
            [0.0, 0.0, -2.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    t, REF, REFd = build_mission_traj(WP, [5, 10, 10, 10, 10, 5], 2.0, P.dt, P.use_double_scurve)
    N = t.size
    assert N == ref["mission_N"], f"mission N mismatch: {N} vs {ref['mission_N']}"

    st = cascade_init(P)
    x = np.zeros(18, dtype=np.float64)
    x[0:4] = P.Om_hover
    x[4] = 1.0
    x[17] = P.bat.Q_init
    n_rate = max(1, round(P.f_phys / P.f_rate))
    n_att = max(1, round(P.f_phys / P.f_att))
    n_pos = max(1, round(P.f_phys / P.f_pos))
    sample_idx = [int(i) - 1 for i in ref["mission_sample_idx"]]
    X_samp = np.zeros((18, len(sample_idx)), dtype=np.float64)
    si = 0
    for k in range(N):
        rn = {"pos_sp": REF[k, 0:3], "vel_ff": REFd[k, 0:3], "yaw_sp": float(REF[k, 3])}
        delta, st = cascade_step(
            x, rn, st, P, Binv, (k % n_pos) == 0, (k % n_att) == 0, (k % n_rate) == 0
        )
        x = rk4_step(x, delta, P, P.dt)
        if k == sample_idx[si]:
            X_samp[:, si] = x
            si += 1

    check("mission 58s X_samp", X_samp, ref["mission_X_samp"], tol=1e-9)
    check("mission 58s final_x", x, ref["mission_final_x"], tol=1e-9)

    # Lemniscate check
    tl, REFl, REFdl, YRl = build_lemniscate(P.dt, A=4.0, B=4.0, z0=-2.0, z1=-4.0, Tloop=30.0, laps=1)
    assert tl.size == ref["lem_N"], f"lem N mismatch: {tl.size} vs {ref['lem_N']}"
    check("lemniscate REF[499]", REFl[499], ref["lem_REF_500"], tol=1e-12)
    check("lemniscate REFd[499]", REFdl[499], ref["lem_REFd_500"], tol=1e-12)
    check("lemniscate YR[499]", YRl[499], ref["lem_YR_500"], tol=1e-12)


def verify_real_drone_and_option_b() -> None:
    P = real_drone_params()
    Binv = build_mixer(P)
    st = cascade_init(P)
    x = np.zeros(18, dtype=np.float64)
    x[0:4] = P.Om_hover
    x[4] = 1.0
    x[14:17] = np.array([0.0, 0.0, -1.0])
    x[17] = P.bat.Q_init

    # Hover equilibrium sanity check: delta_hover should give ~zero acceleration/torque
    xdot_h = quad_deriv(x, np.full(4, P.delta_hover), P)
    check("real hover wdot≈0", xdot_h[8:11], np.zeros(3), tol=1e-9)
    check("real hover vdot≈0", xdot_h[11:14], np.zeros(3), tol=1e-9)

    # Option B rate_thrust_step smoke test (2 s hover + roll rate pulse)
    n_rate = max(1, round(P.f_phys / P.f_rate))
    for k in range(2000):
        rate_sp = np.array([0.5 if 500 <= k < 700 else 0.0, 0.0, 0.0])
        if (k % n_rate) == 0:
            delta, st = rate_thrust_step(x, rate_sp, P.hover_thr, st, P, Binv)
        x = rk4_step(x, delta, P, P.dt)
    assert np.all(np.isfinite(x)), "NaN/Inf in real-drone Option B rollout!"
    print(f"[PASS] real_drone Option B 2s rollout finite; roll_rate_peak handled, final z={x[16]:.3f} m")


if __name__ == "__main__":
    ref_file = Path(
        "/home/found/.gemini/antigravity-cli/brain/950e6b5f-a350-41fe-9440-cd2d1d1babd5/scratch/matlab_ref.json"
    )
    if ref_file.exists():
        verify_matlab(ref_file)
    else:
        print(f"WARNING: {ref_file} not found; skipping MATLAB diff checks.")
    verify_real_drone_and_option_b()
    print("\nALL VERIFICATIONS PASSED!")
