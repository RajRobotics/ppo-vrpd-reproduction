"""
Online nonlinear MPC trajectory tracking (Eq. 3 + Eq. 7 in Song et al., 2023).

Loads the fixed-dt reference trajectory produced by planner.py and, at every
control step, solves a receding-horizon NLP that minimizes the quadratic
tracking cost J(x) = sum ||x_k - x_ref_k||_Q + ||u_k - u_ref_k||_R subject to
the same nominal dynamics model used by the planner. Only the first control
command is applied to the (optionally domain-randomized) Environment, then
the horizon is re-solved from the new state -- the standard MPC receding
horizon loop.
"""

import numpy as np
import casadi as ca

from environment import Environment
from simulator import Simulator
from dynamics import GRAVITY
from planner import rk4_step, STATE_DIM, CONTROL_DIM


class NMPCTracker:
    def __init__(self, N=25, dt=0.02, mass=1.0, drag_coeff=0.0,
                 thrust_max=20.0, thrust_min=0.0, rate_max=6.0,
                 Q=None, R=None):
        self.N = N
        self.dt = dt
        self.mass = mass
        self.drag_coeff = drag_coeff

        if Q is None:
            Q = np.diag([10, 10, 10, 1, 1, 1, 5, 5, 5, 5])   # pos, vel, quat
        if R is None:
            R = np.diag([0.01, 0.1, 0.1, 0.1])               # thrust, wx, wy, wz
        self.Q, self.R = Q, R

        opti = ca.Opti()
        X = opti.variable(STATE_DIM, N + 1)
        U = opti.variable(CONTROL_DIM, N)

        x0_param = opti.parameter(STATE_DIM)
        xref_param = opti.parameter(STATE_DIM, N + 1)
        uref_param = opti.parameter(CONTROL_DIM, N)

        opti.subject_to(X[:, 0] == x0_param)

        Q_ca, R_ca = ca.DM(Q), ca.DM(R)
        cost = 0
        for k in range(N):
            x_next = rk4_step(X[:, k], U[:, k], dt, mass, drag_coeff)
            opti.subject_to(X[:, k + 1] == x_next)

            e_x = X[:, k] - xref_param[:, k]
            e_u = U[:, k] - uref_param[:, k]
            cost += ca.mtimes([e_x.T, Q_ca, e_x]) + ca.mtimes([e_u.T, R_ca, e_u])

        e_xN = X[:, N] - xref_param[:, N]
        cost += ca.mtimes([e_xN.T, Q_ca, e_xN])
        opti.minimize(cost)

        opti.subject_to(opti.bounded(thrust_min, U[0, :], thrust_max))
        opti.subject_to(opti.bounded(-rate_max, U[1, :], rate_max))
        opti.subject_to(opti.bounded(-rate_max, U[2, :], rate_max))
        opti.subject_to(opti.bounded(-rate_max, U[3, :], rate_max))

        for k in range(N + 1):
            opti.subject_to(ca.sumsqr(X[6:10, k]) == 1.0)

        # NOTE: we only warm-start the primal guess (X, U) between solves, not the
        # dual variables, so we deliberately do NOT set warm_start_init_point=yes --
        # that flag tells IPOPT to trust externally-supplied duals/bound multipliers,
        # which we never provide, and previously caused spurious convergence failures.
        p_opts = {"expand": True, "print_time": False}
        s_opts = {"max_iter": 500, "print_level": 0}
        opti.solver("ipopt", p_opts, s_opts)

        self.opti, self.X, self.U = opti, X, U
        self.x0_param, self.xref_param, self.uref_param = x0_param, xref_param, uref_param
        self._warm_X, self._warm_U = None, None

    def solve(self, x0, x_ref_window, u_ref_window):
        """x0: (10,); x_ref_window: (N+1, 10); u_ref_window: (N, 4) -> returns u0* (4,)"""
        self.opti.set_value(self.x0_param, x0)
        self.opti.set_value(self.xref_param, x_ref_window.T)
        self.opti.set_value(self.uref_param, u_ref_window.T)

        if self._warm_X is not None:
            self.opti.set_initial(self.X, self._warm_X)
            self.opti.set_initial(self.U, self._warm_U)
        else:
            self.opti.set_initial(self.X, np.tile(x0.reshape(-1, 1), (1, self.N + 1)))
            hover = np.array([self.mass * GRAVITY, 0.0, 0.0, 0.0])
            self.opti.set_initial(self.U, np.tile(hover.reshape(-1, 1), (1, self.N)))

        try:
            sol = self.opti.solve()
            X_sol, U_sol = sol.value(self.X), sol.value(self.U)
        except RuntimeError:
            # IPOPT hit max_iter or another non-fatal failure: fall back to the
            # best iterate found (opti.debug) rather than crashing the control
            # loop, and reset the warm start so the next solve starts fresh.
            print("  [NMPC warning] solve did not converge, using best iterate")
            X_sol = self.opti.debug.value(self.X)
            U_sol = self.opti.debug.value(self.U)
            self._warm_X, self._warm_U = None, None
            return U_sol[:, 0]

        # warm-start next call by shifting the solution one step forward
        self._warm_X = np.hstack([X_sol[:, 1:], X_sol[:, -1:]])
        self._warm_U = np.hstack([U_sol[:, 1:], U_sol[:, -1:]])

        return U_sol[:, 0]


def get_reference_window(x_ref, u_ref, k, N):
    """Return the next N+1 reference states / N reference controls starting
    at index k, padding with the final value once the trajectory is exhausted."""
    x_idxs = np.clip(np.arange(k, k + N + 1), 0, x_ref.shape[0] - 1)
    u_idxs = np.clip(np.arange(k, k + N), 0, u_ref.shape[0] - 1)
    return x_ref[x_idxs], u_ref[u_idxs]


def state_from_drone(drone):
    return np.concatenate([drone.position, drone.velocity, drone.quat])


if __name__ == "__main__":
    data = np.load("reference_trajectory.npz")
    t_ref, x_ref, u_ref, dt = data["t"], data["x_ref"], data["u_ref"], float(data["dt"])

    N = 25
    tracker = NMPCTracker(N=N, dt=dt)

    env = Environment(randomize=True)   # domain-randomized, as in the paper's robustness tests
    sim = Simulator(env.gates)

    max_steps = len(t_ref) + 200
    for step_i in range(max_steps):
        x_current = state_from_drone(env.drone)
        x_window, u_window = get_reference_window(x_ref, u_ref, step_i, N)

        u0 = tracker.solve(x_current, x_window, u_window)
        _, _, _, info, reward = env.step(u0, dt=dt)

        if info["gate_passed"]:
            print(f"GATE PASSED at t={step_i * dt:.2f}s (step {step_i})")

        if info["collision"]:
            print(f"COLLISION ({info['collision_type']}) at t={step_i * dt:.2f}s")
            break

        sim.step(position=env.position)

        if step_i >= len(t_ref) - 1:
            print(f"Reached end of reference trajectory at t={step_i * dt:.2f}s")
            break

    sim.show()
