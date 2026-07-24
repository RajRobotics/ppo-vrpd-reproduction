import casadi as ca
import numpy as np
from mpc_dynamics import build_dynamics


class MPCController:
    def __init__(self, mass=1.0, drag_coeff=0.0, horizon=15, dt=0.05):
        self.N = horizon
        self.dt = dt
        self.f = build_dynamics(mass, drag_coeff)
        self.nx = 9
        self.nu = 4
        self.thrust_min, self.thrust_max = 0.0, 20.0
        self.rate_max = 6.0

        # --- cost weights -----------------------------------------------
        # Stage cost: track the reference trajectory, penalize control effort.
        self.Q_pos = 10.0       # stage position tracking
        self.Q_vel = 1.0        # stage velocity tracking
        self.R_rate = 0.01      # stage body-rate effort
        self.R_thrust = 0.001   # stage thrust deviation from hover

        # Terminal cost -- distinct (larger) weight, no control term
        self.Qf_pos = 20.0
        self.Qf_vel = 2.0

        # --- floor handling: SOFT penalty, not a hard constraint ----------
        # The real environment injects thrust noise (see
        # domain_randomization.thrust_noise_std) that this MPC's internal
        # dynamics model doesn't know about. That means the measured x0 can
        # occasionally already be in a state (low altitude, falling) from
        # which NO control sequence within [thrust_min, thrust_max] /
        # [-rate_max, rate_max] can keep the PREDICTED trajectory above a
        # hard floor bound for the whole horizon -- that's a genuinely
        # infeasible optimization, and IPOPT correctly reports
        # Infeasible_Problem_Detected. A hard constraint here means the
        # solver gives up entirely and falls back to a blind hover command
        # exactly when a recovery maneuver is most needed. A soft penalty
        # instead always returns SOME solution -- the best effort available
        # -- even if it can't fully avoid a low altitude this time.
        self.floor_margin = 0.3
        self.floor_penalty_weight = 500.0

        # warm-start cache: reuse the previous solution, shifted by one
        # step, as the initial guess for the next solve. Much faster and
        # more reliable convergence for a receding-horizon controller than
        # re-guessing a hover trajectory from scratch every step.
        self._last_X = None
        self._last_U = None
        self.solve_failures = 0       # count of times solve() fell back to hover
        self.fail_status_counts = {}  # e.g. {'Infeasible_Problem_Detected': 3, ...}

    def solve(self, x0, pos_ref, vel_ref=None):
        """
        x0      : (9,) current state [px,py,pz, vx,vy,vz, phi,theta,psi].
        pos_ref : (N+1, 3) position reference sampled over the horizon
                  (e.g. from ReferenceTrajectory.sample_horizon).
        vel_ref : (N+1, 3) velocity reference sampled over the horizon.
                  Optional -- if None, only position tracking is used.
        """
        opti = ca.Opti()

        X = opti.variable(self.nx, self.N + 1)
        U = opti.variable(self.nu, self.N)

        pos_ref = np.asarray(pos_ref)
        vel_ref = np.asarray(vel_ref) if vel_ref is not None else None

        cost = 0
        for k in range(self.N):
            pos_k = X[0:3, k]
            cost += self.Q_pos * ca.sumsqr(pos_k - pos_ref[k])
            if vel_ref is not None:
                vel_k = X[3:6, k]
                cost += self.Q_vel * ca.sumsqr(vel_k - vel_ref[k])

            cost += self.R_rate * ca.sumsqr(U[1:4, k])
            cost += self.R_thrust * (U[0, k] - 9.81) ** 2
            cost += self.floor_penalty_weight * ca.sumsqr(ca.fmax(0, self.floor_margin - X[2, k]))

            x_next = X[:, k] + self.dt * self.f(X[:, k], U[:, k])
            opti.subject_to(X[:, k + 1] == x_next)

        # terminal cost -- distinct (larger) weight, no control term
        cost += self.Qf_pos * ca.sumsqr(X[0:3, self.N] - pos_ref[self.N])
        if vel_ref is not None:
            cost += self.Qf_vel * ca.sumsqr(X[3:6, self.N] - vel_ref[self.N])
        cost += self.floor_penalty_weight * ca.sumsqr(ca.fmax(0, self.floor_margin - X[2, self.N]))

        opti.subject_to(X[:, 0] == x0)
        opti.subject_to(opti.bounded(self.thrust_min, U[0, :], self.thrust_max))
        opti.subject_to(opti.bounded(-self.rate_max, U[1, :], self.rate_max))
        opti.subject_to(opti.bounded(-self.rate_max, U[2, :], self.rate_max))
        opti.subject_to(opti.bounded(-self.rate_max, U[3, :], self.rate_max))

        opti.minimize(cost)

        if self._last_X is not None:
            # warm start: shift the previous solution forward by one step
            X_init = np.hstack([self._last_X[:, 1:], self._last_X[:, -1:]])
            U_init = np.hstack([self._last_U[:, 1:], self._last_U[:, -1:]])
        else:
            X_init = np.tile(np.asarray(x0).reshape(-1, 1), (1, self.N + 1))
            U_init = np.zeros((self.nu, self.N))
            U_init[0, :] = 9.81

        opti.set_initial(X, X_init)
        opti.set_initial(U, U_init)

        opts = {"ipopt.print_level": 0, "print_time": 0, "ipopt.max_iter": 500}
        opti.solver('ipopt', opts)

        try:
            sol = opti.solve()
            X_sol = sol.value(X)
            U_sol = sol.value(U)
            self._last_X, self._last_U = X_sol, U_sol
            return np.array(U_sol[:, 0])
        except RuntimeError:
            # figure out WHY it failed -- 'Infeasible_Problem_Detected' means
            # the problem is genuinely unsolvable as posed (e.g. thrust
            # bounds can't physically counteract gravity for this mass);
            # 'Maximum_Iterations_Exceeded' means it's just slow/hard to
            # converge, not impossible. These need very different fixes.
            try:
                status = opti.debug.stats()['return_status']
            except Exception:
                status = "unknown"
            self.fail_status_counts[status] = self.fail_status_counts.get(status, 0) + 1

            self._last_X, self._last_U = None, None
            self.solve_failures += 1
            return np.array([9.81, 0.0, 0.0, 0.0])