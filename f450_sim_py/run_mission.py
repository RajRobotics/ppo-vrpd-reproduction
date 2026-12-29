"""
run_mission.py — Standalone Python runner matching runMission.m.

Supports:
    - Baseline MATLAB F450 model (`--params baseline`)
    - Verified real F450 drone (`--params real`)
    - Modes: `mission` (square loop) or `lemniscate` (figure-8)
"""

from __future__ import annotations

import argparse
import sys
import time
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
    pack_current,
    real_drone_params,
    rk4_step,
)


def simulate_mission(mode: str = "mission", use_real: bool = False) -> dict:
    P = real_drone_params() if use_real else baseline_params()

    if mode == "mission":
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
        segT = [5.0, 10.0, 10.0, 10.0, 10.0, 5.0]
        yawT = 2.0
        t, REF, REFd = build_mission_traj(WP, segT, yawT, P.dt, P.use_double_scurve)
        yaw_rate_ff = None
    elif mode == "lemniscate":
        t, REF, REFd, yaw_rate_ff = build_lemniscate(
            P.dt, A=4.0, B=4.0, z0=-2.0, z1=-4.0, Tloop=30.0, laps=2
        )
    else:
        raise ValueError(f"Unknown mode: {mode}")

    N = t.size
    Binv = build_mixer(P)
    st = cascade_init(P)
    x = np.zeros(18, dtype=np.float64)
    x[0:4] = P.Om_hover
    if mode == "lemniscate":
        psi0 = REF[0, 3]
        x[4:8] = np.array([np.cos(psi0 / 2.0), 0.0, 0.0, np.sin(psi0 / 2.0)])
        x[14:17] = REF[0, 0:3]
    else:
        x[4] = 1.0
    x[17] = P.bat.Q_init

    X = np.zeros((18, N), dtype=np.float64)
    Vbat = np.zeros(N, dtype=np.float64)
    Ibat = np.zeros(N, dtype=np.float64)

    n_rate = max(1, round(P.f_phys / P.f_rate))
    n_att = max(1, round(P.f_phys / P.f_att))
    n_pos = max(1, round(P.f_phys / P.f_pos))

    t0 = time.perf_counter()
    for k in range(N):
        ref = {
            "pos_sp": REF[k, 0:3],
            "vel_ff": REFd[k, 0:3],
            "yaw_sp": float(REF[k, 3]),
        }
        if yaw_rate_ff is not None:
            ref["yaw_rate_ff"] = float(yaw_rate_ff[k])

        delta, st = cascade_step(
            x,
            ref,
            st,
            P,
            Binv,
            run_pos=(k % n_pos) == 0,
            run_att=(k % n_att) == 0,
            run_rate=(k % n_rate) == 0,
        )
        x = rk4_step(x, delta, P, P.dt)
        X[:, k] = x
        Vbat[k] = battery_voltage(x, P)
        Ibat[k] = pack_current(x, st.delta, P)

    elapsed = time.perf_counter() - t0
    pos_err = np.linalg.norm(X[14:17, :].T - REF[:, 0:3], axis=1)
    return {
        "P": P,
        "t": t,
        "REF": REF,
        "X": X,
        "Vbat": Vbat,
        "Ibat": Ibat,
        "pos_err": pos_err,
        "elapsed_s": elapsed,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run F450 Python simulator")
    parser.add_argument("--mode", choices=["mission", "lemniscate"], default="mission")
    parser.add_argument("--params", choices=["baseline", "real"], default="baseline")
    args = parser.parse_args()

    res = simulate_mission(mode=args.mode, use_real=(args.params == "real"))
    P = res["P"]
    print(f"Mode={args.mode}, Params={args.params}, Steps={res['t'].size}, SimTime={res['t'][-1]:.1f}s")
    print(f"Wall time: {res['elapsed_s']:.2f}s ({res['t'].size / res['elapsed_s']:.0f} steps/s)")
    print(f"Position tracking error: max={res['pos_err'].max():.4f} m, rms={np.sqrt(np.mean(res['pos_err']**2)):.4f} m")
    print(f"Battery: start={res['Vbat'][0]:.3f} V, end={res['Vbat'][-1]:.3f} V, SoC={100*res['X'][17,-1]/P.bat.Q0:.2f}%, peak I={res['Ibat'].max():.2f} A")
    print(f"Final pos: {np.round(res['X'][14:17, -1], 4)} m")


if __name__ == "__main__":
    main()
