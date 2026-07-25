"""
Offline time-optimal trajectory planner (Eq. 1 -> Eq. 2 in Song et al., 2023).

Formulates the minimum-time waypoint-passing problem as a multiple-shooting
NLP and solves it with CasADi/IPOPT. The continuous-time dynamics mirror
QuadrotorDynamics.compute_derivatives exactly (same nominal model used by the
tracking MPC and the simulated Environment), but integrated with RK4 instead
of Euler for better accuracy over the larger internal shooting steps used
during planning. The resulting non-uniform-time solution is resampled onto a
fixed-dt grid for use as a tracking reference.
"""

import numpy as np
import casadi as ca

from environment import Environment
from dynamics import GRAVITY

STATE_DIM = 10    # px, py, pz, vx, vy, vz, qw, qx, qy, qz
CONTROL_DIM = 4    # c (mass-normalized thrust), wx, wy, wz


def quat_to_rotmat_ca(q):
    w, x, y, z = q[0], q[1], q[2], q[3]
    R = ca.vertcat(
        ca.horzcat(1 - 2 * (y**2 + z**2), 2 * (x*y - w*z),       2 * (x*z + w*y)),
        ca.horzcat(2 * (x*y + w*z),       1 - 2 * (x**2 + z**2), 2 * (y*z - w*x)),
        ca.horzcat(2 * (x*z - w*y),       2 * (y*z + w*x),       1 - 2 * (x**2 + y**2)),
    )
    return R


def quat_multiply_ca(q1, q2):
    w1, x1, y1, z1 = q1[0], q1[1], q1[2], q1[3]
    w2, x2, y2, z2 = q2[0], q2[1], q2[2], q2[3]
    w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    return ca.vertcat(w, x, y, z)


def continuous_dynamics(x, u, mass=1.0, drag_coeff=0.0):
    """Symbolic version of QuadrotorDynamics.compute_derivatives (nominal, noise-free)."""
    pos = x[0:3]
    vel = x[3:6]
    quat = x[6:10]
    c, wx, wy, wz = u[0], u[1], u[2], u[3]

    dpos = vel

    R = quat_to_rotmat_ca(quat)
    thrust_world = ca.mtimes(R, ca.vertcat(0, 0, c)) / mass
    drag_force = -drag_coeff * vel
    gravity_vec = ca.vertcat(0, 0, -GRAVITY)
    dvel = thrust_world + gravity_vec + drag_force

    omega_quat = ca.vertcat(0, wx, wy, wz)
    dquat = 0.5 * quat_multiply_ca(quat, omega_quat)

    return ca.vertcat(dpos, dvel, dquat)


def rk4_step(x, u, dt, mass=1.0, drag_coeff=0.0):
    k1 = continuous_dynamics(x, u, mass, drag_coeff)
    k2 = continuous_dynamics(x + dt / 2 * k1, u, mass, drag_coeff)
    k3 = continuous_dynamics(x + dt / 2 * k2, u, mass, drag_coeff)
    k4 = continuous_dynamics(x + dt * k3, u, mass, drag_coeff)
    return x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def solve_time_optimal_trajectory(
    gates,
    init_position,
    init_velocity=None,
    init_quat=None,
    nodes_per_segment=15,
    thrust_max=20.0,
    thrust_min=0.0,
    rate_max=6.0,
    mass=1.0,
    drag_coeff=0.0,
    min_segment_time=0.2,
    max_segment_time=5.0,
    min_altitude=0.1,
    max_iter=3000,
    print_level=0,
):
    """Solve Eq. 1: min total time through all gates in order, subject to
    nominal dynamics, control bounds, and gate-center pass constraints."""
    if init_velocity is None:
        init_velocity = np.zeros(3)
    if init_quat is None:
        init_quat = np.array([1.0, 0.0, 0.0, 0.0])

    num_segments = len(gates)
    M = nodes_per_segment
    N = num_segments * M

    opti = ca.Opti()

    X = opti.variable(STATE_DIM, N + 1)
    U = opti.variable(CONTROL_DIM, N)
    T = opti.variable(num_segments)   # free per-segment time (decision variable)

    opti.subject_to(opti.bounded(min_segment_time, T, max_segment_time))

    x0 = ca.vertcat(init_position, init_velocity, init_quat)
    opti.subject_to(X[:, 0] == x0)

    total_time = 0
    for seg in range(num_segments):
        dt_seg = T[seg] / M
        for m in range(M):
            k = seg * M + m
            x_next = rk4_step(X[:, k], U[:, k], dt_seg, mass, drag_coeff)
            opti.subject_to(X[:, k + 1] == x_next)

        gate_center = np.asarray(gates[seg].center, dtype=float)
        opti.subject_to(X[0:3, (seg + 1) * M] == gate_center)

        total_time += T[seg]

    opti.subject_to(opti.bounded(thrust_min, U[0, :], thrust_max))
    opti.subject_to(opti.bounded(-rate_max, U[1, :], rate_max))
    opti.subject_to(opti.bounded(-rate_max, U[2, :], rate_max))
    opti.subject_to(opti.bounded(-rate_max, U[3, :], rate_max))

    for k in range(N + 1):
        opti.subject_to(ca.sumsqr(X[6:10, k]) == 1.0)
        opti.subject_to(X[2, k] >= min_altitude)   # ground clearance (matches Environment's floor collision at z<=0)

    opti.minimize(total_time)

    # --- initial guess: straight lines between waypoints, hover thrust ---
    opti.set_initial(T, 1.5)
    hover_thrust = mass * GRAVITY
    opti.set_initial(U[0, :], hover_thrust)
    opti.set_initial(U[1:4, :], 0.0)

    waypoints = [np.asarray(init_position, dtype=float)] + [np.asarray(g.center, dtype=float) for g in gates]
    for seg in range(num_segments):
        p_start, p_end = waypoints[seg], waypoints[seg + 1]
        for m in range(M + 1):
            k = seg * M + m
            alpha = m / M
            opti.set_initial(X[0:3, k], (1 - alpha) * p_start + alpha * p_end)
    opti.set_initial(X[3:6, :], 0.0)
    opti.set_initial(X[6, :], 1.0)
    opti.set_initial(X[7:10, :], 0.0)

    p_opts = {"expand": True, "print_time": False}
    s_opts = {
        "max_iter": max_iter,
        "print_level": print_level,
        # Full first-order optimality on this NLP is very slow to reach (as the
        # paper notes: "the time-optimal planning requires hours of computation").
        # Accept a feasible, good-quality near-optimum instead of grinding to
        # tight tolerance -- standard practice for offline trajectory planning.
        "tol": 1e-3,
        "acceptable_tol": 1e-2,
        "acceptable_obj_change_tol": 1e-4,
        "acceptable_iter": 15,
    }
    opti.solver("ipopt", p_opts, s_opts)

    sol = opti.solve()

    return {
        "X": sol.value(X),          # (10, N+1)
        "U": sol.value(U),          # (4, N)
        "T_seg": np.atleast_1d(sol.value(T)),  # (num_segments,)
        "M": M,
        "num_segments": num_segments,
    }


def _node_times(T_seg, M):
    times = [0.0]
    for seg_T in T_seg:
        dt_seg = seg_T / M
        for _ in range(M):
            times.append(times[-1] + dt_seg)
    return np.array(times)


def _slerp(q0, q1, alpha):
    q0 = q0 / np.linalg.norm(q0)
    q1 = q1 / np.linalg.norm(q1)
    dot = np.dot(q0, q1)
    if dot < 0.0:
        q1, dot = -q1, -dot
    dot = np.clip(dot, -1.0, 1.0)
    if dot > 0.9995:
        result = q0 + alpha * (q1 - q0)
        return result / np.linalg.norm(result)
    theta = np.arccos(dot) * alpha
    q2 = q1 - q0 * dot
    q2 = q2 / np.linalg.norm(q2)
    return q0 * np.cos(theta) + q2 * np.sin(theta)


def resample_trajectory(sol, dt):
    """Resample the free-time multiple-shooting solution onto a fixed-dt grid."""
    X_sol, U_sol, T_seg, M = sol["X"], sol["U"], sol["T_seg"], sol["M"]
    node_times = _node_times(T_seg, M)
    total_time = node_times[-1]

    t_grid = np.arange(0.0, total_time, dt)
    if len(t_grid) == 0 or t_grid[-1] < total_time:
        t_grid = np.append(t_grid, total_time)

    x_ref = np.zeros((len(t_grid), STATE_DIM))
    for i, t in enumerate(t_grid):
        idx = np.clip(np.searchsorted(node_times, t) - 1, 0, len(node_times) - 2)
        t0, t1 = node_times[idx], node_times[idx + 1]
        alpha = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)

        x_ref[i, 0:3] = (1 - alpha) * X_sol[0:3, idx] + alpha * X_sol[0:3, idx + 1]
        x_ref[i, 3:6] = (1 - alpha) * X_sol[3:6, idx] + alpha * X_sol[3:6, idx + 1]
        x_ref[i, 6:10] = _slerp(X_sol[6:10, idx], X_sol[6:10, idx + 1], alpha)

    u_ref = np.zeros((max(len(t_grid) - 1, 0), CONTROL_DIM))
    for i in range(len(u_ref)):
        idx = np.clip(np.searchsorted(node_times, t_grid[i], side="right") - 1, 0, U_sol.shape[1] - 1)
        u_ref[i, :] = U_sol[:, idx]

    return t_grid, x_ref, u_ref


def generate_reference_trajectory(dt=0.02, save_path="reference_trajectory.npz", **solver_kwargs):
    env = Environment(randomize=False)
    init_position = env.drone.position.copy()
    init_velocity = env.drone.velocity.copy()
    init_quat = env.drone.quat.copy()

    print("Solving time-optimal trajectory with CasADi/IPOPT ...")
    sol = solve_time_optimal_trajectory(
        gates=env.gates,
        init_position=init_position,
        init_velocity=init_velocity,
        init_quat=init_quat,
        **solver_kwargs,
    )

    total_time = float(np.sum(sol["T_seg"]))
    print(f"Optimal total time: {total_time:.3f} s")
    print(f"Segment times: {np.round(sol['T_seg'], 3)}")

    t_grid, x_ref, u_ref = resample_trajectory(sol, dt)

    np.savez(save_path, t=t_grid, x_ref=x_ref, u_ref=u_ref, dt=dt, total_time=total_time)
    print(f"Saved reference trajectory to {save_path} ({len(t_grid)} points)")

    return t_grid, x_ref, u_ref


if __name__ == "__main__":
    generate_reference_trajectory(dt=0.02)
