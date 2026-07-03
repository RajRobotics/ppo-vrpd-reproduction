import numpy as np


GRAVITY = 9.81


class QuadrotorDynamics:
    def __init__(self, mass=1.0, drag_coeff=0.0, thrust_noise_std=0.0):
        self.position = np.array([-6.25, 3.75, 1.0])
        self.velocity = np.array([0.0, 0.0, 0.0])
        self.quat = np.array([1.0, 0.0, 0.0, 0.0])

        self.mass = mass
        self.drag_coeff = drag_coeff
        self.thrust_noise_std = thrust_noise_std

    def quat_to_rotmat(self, q):
        w, x, y, z = q
        R = np.array([
            [1 - 2*(y**2 + z**2), 2*(x*y - w*z),       2*(x*z + w*y)],
            [2*(x*y + w*z),       1 - 2*(x**2 + z**2), 2*(y*z - w*x)],
            [2*(x*z - w*y),       2*(y*z + w*x),       1 - 2*(x**2 + y**2)],
        ])
        return R

    def quaternion_multiply(self, q1, q2):
        w1, x1, y1, z1 = q1
        w2, x2, y2, z2 = q2
        w = w1*w2 - x1*x2 - y1*y2 - z1*z2
        x = w1*x2 + x1*w2 + y1*z2 - z1*y2
        y = w1*y2 - x1*z2 + y1*w2 + z1*x2
        z = w1*z2 + x1*y2 - y1*x2 + z1*w2
        return np.array([w, x, y, z])

    def compute_derivatives(self, velocity, quat, action):
        c, wx, wy, wz = action

        # randomize the effective thrust slightly, simulating unmodeled battery/motor noise
        noisy_c = c + np.random.normal(0, self.thrust_noise_std)

        dposition = velocity

        R = self.quat_to_rotmat(quat)
        thrust_world = R @ np.array([0, 0, noisy_c]) / self.mass

        drag_force = -self.drag_coeff * velocity   # opposes current velocity direction
        gravity_vec = np.array([0, 0, -GRAVITY])

        dvelocity = thrust_world + gravity_vec + drag_force

        omega_quat = np.array([0, wx, wy, wz])
        dquat = 0.5 * self.quaternion_multiply(quat, omega_quat)

        return dposition, dvelocity, dquat

    def step(self, action, dt):
        dposition, dvelocity, dquat = self.compute_derivatives(self.velocity, self.quat, action)

        self.position = self.position + dposition * dt
        self.velocity = self.velocity + dvelocity * dt
        self.quat = self.quat + dquat * dt
        self.quat = self.quat / np.linalg.norm(self.quat)

        return self.position, self.velocity, self.quat

    def get_observation_components(self):
        R = self.quat_to_rotmat(self.quat)
        return R, self.velocity