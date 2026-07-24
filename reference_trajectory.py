"""
reference_trajectory.py -- builds a smooth reference trajectory through the
race gates, and lets the MPC controller sample a rolling window of it as
x_ref,k for k = 0 ... N at every control step.

Approach (waypoint interpolation, see discussion):
    1. Waypoints = gate centers, in flight order.
    2. Fit a natural cubic spline through the waypoints in (x, y, z). This
       is C^2 continuous (continuous through acceleration), which is
       sufficient for a near-hover / moderate-speed MPC reference. Swap in
       a proper minimum-snap QP later if more aggressive racing maneuvers
       are needed (C^4 continuity, jerk-limited).
    3. Time-parameterize by allocating each inter-waypoint segment a
       duration proportional to its Euclidean length / a target cruise
       speed, then reparametrize the spline as a function of TIME so it
       can be sampled directly at the controller's dt.
    4. Velocity reference is the spline's time-derivative -- exposed so
       the controller can penalize velocity-tracking error too, not just
       position error.
"""

import numpy as np
from scipy.interpolate import CubicSpline


class ReferenceTrajectory:
    def __init__(self, waypoints, cruise_speed=2.0, loop=True):
        """
        waypoints    : (M, 3) array-like of gate centers, in flight order.
        cruise_speed : target average speed (m/s), used only to allocate
                        time across segments -- not a hard constraint.
        loop         : if True, the trajectory returns to the first
                        waypoint (closed-loop race track).
        """
        waypoints = np.asarray(waypoints, dtype=float)
        if loop:
            waypoints = np.vstack([waypoints, waypoints[0]])

        seg_lengths = np.linalg.norm(np.diff(waypoints, axis=0), axis=1)
        seg_times = np.maximum(seg_lengths / cruise_speed, 1e-2)  # avoid zero-length segments
        self.t_waypoints = np.concatenate([[0.0], np.cumsum(seg_times)])
        self.total_time = self.t_waypoints[-1]
        self.loop = loop

        self.spline = CubicSpline(self.t_waypoints, waypoints, axis=0, bc_type='natural')
        self.vel_spline = self.spline.derivative(1)

    def _wrap(self, t):
        if self.loop:
            return np.mod(t, self.total_time)
        return np.clip(t, 0.0, self.total_time)

    def position(self, t):
        return self.spline(self._wrap(t))

    def velocity(self, t):
        return self.vel_spline(self._wrap(t))

    def sample_horizon(self, t0, dt, N):
        """Return (N+1, 3) positions and (N+1, 3) velocities sampled at
        t0, t0+dt, ..., t0+N*dt -- exactly the x_ref,k the MPC horizon
        needs at this control step."""
        ts = t0 + dt * np.arange(N + 1)
        pos = np.array([self.position(t) for t in ts])
        vel = np.array([self.velocity(t) for t in ts])
        return pos, vel
