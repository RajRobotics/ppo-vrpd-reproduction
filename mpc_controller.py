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

    def solve(self, x0, target_pos):
        opti = ca.Opti()

        X = opti.variable(self.nx, self.N + 1)
        U = opti.variable(self.nu, self.N)

        Q_pos = 10.0
        R_rate = 0.01
        R_thrust = 0.001

        cost = 0
        for k in range(self.N):
            pos_k = X[0:3, k]
            cost += Q_pos * ca.sumsqr(pos_k - target_pos)
            cost += R_rate * ca.sumsqr(U[1:4, k])
            cost += R_thrust * (U[0, k] - 9.81)**2

            x_next = X[:, k] + self.dt * self.f(X[:, k], U[:, k])
            opti.subject_to(X[:, k+1] == x_next)
            cost += 50.0 * ca.sumsqr(ca.fmax(0, 0.5 - X[2, k]))

        cost += Q_pos * 2.0 * ca.sumsqr(X[0:3, self.N] - target_pos)

        opti.subject_to(X[:, 0] == x0)
        opti.subject_to(opti.bounded(self.thrust_min, U[0, :], self.thrust_max))
        opti.subject_to(opti.bounded(-self.rate_max, U[1, :], self.rate_max))
        opti.subject_to(opti.bounded(-self.rate_max, U[2, :], self.rate_max))
        opti.subject_to(opti.bounded(-self.rate_max, U[3, :], self.rate_max))
        for k in range(self.N + 1):
            opti.subject_to(X[2, k] >= 0.3)   # stay at least 0.1m above the floor, across the whole horizon
        opti.minimize(cost)
        opti.set_initial(X, ca.repmat(x0, 1, self.N + 1))
        opti.set_initial(U[0, :], 9.81)

        opts = {"ipopt.print_level": 0, "print_time": 0, "ipopt.max_iter": 200}
        opti.solver('ipopt', opts)

        try:
            sol = opti.solve()
            return np.array(sol.value(U[:, 0]))
        except RuntimeError:
            return np.array([9.81, 0.0, 0.0, 0.0])