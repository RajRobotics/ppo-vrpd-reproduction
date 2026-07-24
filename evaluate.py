"""
evaluate.py -- runs many trials of the MPC controller and reports lap time
+ success rate, in the same format as the paper's table (Trajectory
Tracking / Contouring Control / Reinforcement Learning columns).

CONFIRMED AGAINST environment.py:
    - The 7 gates and the drone's initial state are FIXED every trial
      (unless you pass init_state explicitly, which sets a fixed state --
      not a random one). Environment(randomize=True) does NOT randomize
      the scenario.
    - What it DOES randomize is the drone's physical dynamics parameters
      (mass, drag, likely motor characteristics) via
      sample_dynamics_params(cfg) -> QuadrotorDynamics(**params). This is
      a planner-model vs. real-plant mismatch: the MPC's internal
      build_dynamics() model is built once from NOMINAL params (a
      randomize=False probe env), while each trial's actual env.drone can
      have different randomized params. That mismatch is analogous to
      what separates "Nominal" from "Realistic"/"Real World" in the
      paper's table.
    - env.current_gate_idx is monotonic (never wraps -- it's
      incremented by +=1 on every gate pass, see Environment.step). So a
      trial is a SUCCESS if current_gate_idx >= len(env.gates) (one full
      lap through all 7 gates) is reached with no collision, within
      max_steps.
    - info["collision"] is only set for a floor hit (position[2] <= 0) or
      a gate-frame hit (crossing the gate plane outside its opening but
      within frame_margin of it) -- confirmed directly from
      Environment.step / Gate.check_frame_collision.
    - lap_time is (steps to finish the lap) * dt, recorded only for
      successful trials, matching how the paper reports lap time.

Since the scenario itself never varies, statistical spread across trials
comes entirely from the randomized dynamics parameters (drawn fresh each
Environment(randomize=True) call) -- which is exactly the axis the
paper's Nominal/Realistic/Real-World rows are testing.
"""

import numpy as np
from environment import Environment
from mpc_controller import MPCController
from reference_trajectory import ReferenceTrajectory


def quat_to_euler(q):
    w, x, y, z = q
    phi = np.arctan2(2*(w*x + y*z), 1 - 2*(x**2 + y**2))
    theta = np.arcsin(np.clip(2*(w*y - z*x), -1.0, 1.0))
    psi = np.arctan2(2*(w*z + x*y), 1 - 2*(y**2 + z**2))
    return np.array([phi, theta, psi])


def run_trial(mpc, dt=0.05, max_steps=500, randomize=True, cruise_speed=2.0):
    """Run a single episode. Returns (success, lap_time_or_None, fail_reason,
    solve_failures, fail_status_counts) -- fail_status_counts is a dict of
    IPOPT's actual return_status strings (e.g. 'Infeasible_Problem_Detected'
    vs 'Maximum_Iterations_Exceeded'), which pinpoints WHY the solver failed
    rather than just THAT it failed."""
    env = Environment(randomize=randomize)
    mpc._last_X, mpc._last_U = None, None  # don't warm-start across trials
    mpc.solve_failures = 0
    mpc.fail_status_counts = {}

    gate_centers = [g.center for g in env.gates]
    ref_traj = ReferenceTrajectory(gate_centers, cruise_speed=cruise_speed, loop=True)
    num_gates = len(env.gates)

    t = 0.0
    for step_i in range(max_steps):
        angles = quat_to_euler(env.drone.quat)
        x0 = np.concatenate([env.drone.position, env.drone.velocity, angles])

        pos_ref, vel_ref = ref_traj.sample_horizon(t, dt, mpc.N)
        action = mpc.solve(x0, pos_ref, vel_ref)
        position, velocity, quat, info, reward = env.step(action, dt=dt)
        t += dt

        if info["collision"]:
            return False, None, info["collision_type"], mpc.solve_failures, dict(mpc.fail_status_counts)

        if env.current_gate_idx >= num_gates:
            lap_time = (step_i + 1) * dt
            return True, lap_time, None, mpc.solve_failures, dict(mpc.fail_status_counts)

    return False, None, "timeout", mpc.solve_failures, dict(mpc.fail_status_counts)


def evaluate(num_trials=50, dt=0.05, max_steps=None, cruise_speed=2.0,
             horizon=15, randomize=True, seed=0, verbose=True,
             time_margin=1.5):
    """
    max_steps : if None (default), it's computed automatically from the
        reference trajectory's own total_time (lap length / cruise_speed),
        multiplied by time_margin to allow room for imperfect tracking.
        Passing a fixed max_steps that's shorter than the reference's
        total_time guarantees a 'timeout' failure on every trial, even
        with perfect tracking -- this is what was happening before with
        max_steps=500 (25s budget) against a ~63m lap at cruise_speed=2.0
        (needing ~31.6s just to traverse once, before any tracking error).
    """
    np.random.seed(seed)

    # mass/drag pulled from one throwaway env; assumed constant across trials
    probe_env = Environment(randomize=False)
    mpc = MPCController(mass=probe_env.drone.mass,
                         drag_coeff=probe_env.drone.drag_coeff,
                         horizon=horizon, dt=dt)

    if max_steps is None:
        gate_centers = [g.center for g in probe_env.gates]
        probe_ref = ReferenceTrajectory(gate_centers, cruise_speed=cruise_speed, loop=True)
        max_steps = int(np.ceil(probe_ref.total_time * time_margin / dt))
        if verbose:
            print(f"[evaluate] reference lap time ~= {probe_ref.total_time:.1f}s "
                  f"-> max_steps={max_steps} ({max_steps * dt:.1f}s budget, "
                  f"{time_margin}x margin)")

    successes = 0
    lap_times = []
    fail_reasons = {"floor": 0, "gate_frame": 0, "timeout": 0}
    total_solve_failures = 0
    agg_status_counts = {}

    for trial_i in range(num_trials):
        success, lap_time, fail_reason, solve_failures, status_counts = run_trial(
            mpc, dt=dt, max_steps=max_steps, randomize=randomize, cruise_speed=cruise_speed)
        total_solve_failures += solve_failures
        for status, count in status_counts.items():
            agg_status_counts[status] = agg_status_counts.get(status, 0) + count
        if success:
            successes += 1
            lap_times.append(lap_time)
        else:
            fail_reasons[fail_reason] = fail_reasons.get(fail_reason, 0) + 1

        if verbose:
            status = f"lap_time={lap_time:.2f}s" if success else f"FAILED ({fail_reason})"
            flag = f"  [solver failed {solve_failures}x: {status_counts}]" if solve_failures else ""
            print(f"trial {trial_i + 1}/{num_trials}: {status}{flag}")

    success_rate = 100.0 * successes / num_trials
    if lap_times:
        mean_lap = float(np.mean(lap_times))
        std_lap = float(np.std(lap_times))
    else:
        mean_lap, std_lap = None, None

    print("\n=== Evaluation summary ===")
    print(f"Trials           : {num_trials}")
    print(f"Success rate [%] : {success_rate:.1f}")
    if mean_lap is not None:
        print(f"Lap time [s]     : {mean_lap:.2f} +/- {std_lap:.2f}")
    else:
        print("Lap time [s]     : -- (no successful trials)")
    print(f"Failure breakdown: {fail_reasons}")
    print(f"Total solver failures (fell back to hover): {total_solve_failures}")
    print(f"Solver failure reasons (IPOPT return_status): {agg_status_counts}")

    return {
        "success_rate": success_rate,
        "lap_time_mean": mean_lap,
        "lap_time_std": std_lap,
        "num_trials": num_trials,
        "fail_reasons": fail_reasons,
        "total_solve_failures": total_solve_failures,
        "solver_fail_status_counts": agg_status_counts,
    }


if __name__ == "__main__":
    evaluate(num_trials=50, dt=0.05, max_steps=None, cruise_speed=2.0,
              horizon=15, randomize=True, seed=0)
