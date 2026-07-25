import numpy as np
from dynamics import QuadrotorDynamics
from domain_randomization import RandomizationConfig, sample_dynamics_params

class Gate:
    def __init__(self, center, yaw_deg,roll_deg , width=1.0, height=1.0):
        self.center = np.array(center, dtype=float)
        self.yaw = np.radians(yaw_deg)
        self.roll = np.radians(roll_deg)
        self.width = width
        self.height = height

    def get_rotation_matrix(self):
        cy, sy = np.cos(self.yaw), np.sin(self.yaw)
        Rz = np.array([
            [cy, -sy, 0],
            [sy,  cy, 0],
            [0,    0, 1],
        ])
        cr, sr = np.cos(self.roll), np.sin(self.roll)
        Rx = np.array([
            [1,   0,    0],
            [0,  cr,  -sr],
            [0,  sr,   cr],
        ])
        return Rz @ Rx
    def get_corners(self):
        w, h = self.width / 2, self.height / 2
        local_corners = np.array([
            [0, -w, -h],
            [0,  w, -h],
            [0,  w,  h],
            [0, -w,  h],
            [0, -w, -h],
        ])
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        R = self.get_rotation_matrix()
        return local_corners @ R.T + self.center

    def to_local(self, point_world):
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        R = self.get_rotation_matrix()
        relative = point_world - self.center
        return R.T @ relative

    def check_frame_collision(self, pos_prev, pos_curr, frame_margin=0.1):
        local_prev = self.to_local(pos_prev)
        local_curr = self.to_local(pos_curr)

        crossed_plane = (local_prev[0] * local_curr[0]) <= 0
        if not crossed_plane:
            return False

        alpha = -local_prev[0] / (local_curr[0] - local_prev[0])
        y_cross = local_prev[1] + alpha * (local_curr[1] - local_prev[1])
        z_cross = local_prev[2] + alpha * (local_curr[2] - local_prev[2])

        outside_opening = (abs(y_cross) > self.width/2) or (abs(z_cross) > self.height/2)
        near_frame = (abs(y_cross) <= self.width/2 + frame_margin) and (abs(z_cross) <= self.height/2 + frame_margin)

        return outside_opening and near_frame

    def check_pass(self, pos_prev, pos_curr):
        local_prev = self.to_local(pos_prev)
        local_curr = self.to_local(pos_curr)

        crossed_plane = (local_prev[0] * local_curr[0]) <= 0
        if not crossed_plane:
            return False

        alpha = -local_prev[0] / (local_curr[0] - local_prev[0])
        y_cross = local_prev[1] + alpha * (local_curr[1] - local_prev[1])
        z_cross = local_prev[2] + alpha * (local_curr[2] - local_prev[2])

        within_width = abs(y_cross) <= self.width / 2
        within_height = abs(z_cross) <= self.height / 2
        return within_width and within_height


class Environment:
    def __init__(self, randomize=True, randomization_cfg=None, init_state=None):
        self.gates = [
            Gate(center=[-0.8, -0.8, 0.5], yaw_deg=135, roll_deg=15.0),
            Gate(center=[9, 6, 0.5], yaw_deg=0, roll_deg=25.0),
            Gate(center=[8, -4, 0.5], yaw_deg=45, roll_deg=35.0),
            Gate(center=[-4.8, -6, 1.5], yaw_deg=0, roll_deg=45.0),
            Gate(center=[-4.8, -6, 0.5], yaw_deg=0, roll_deg=35.0),
            Gate(center=[3.5, -1, 0.5], yaw_deg=100, roll_deg=25.0),
            Gate(center=[-2, 7, 0.5], yaw_deg=45, roll_deg=15.0),
        ]

        if randomize:
            cfg = randomization_cfg or RandomizationConfig()
            params = sample_dynamics_params(cfg)
            self.drone = QuadrotorDynamics(**params)
        else:
            self.drone = QuadrotorDynamics()

        if init_state is not None:
            self.drone.position = init_state["position"].copy()
            self.drone.velocity = init_state["velocity"].copy()
            self.drone.quat = init_state["quat"].copy()
            self.current_gate_idx = init_state["gate_idx"]
        else:
            self.current_gate_idx = 0

        self.position = self.drone.position.copy()
        self.prev_position = self.drone.position.copy()

        # cooldown mechanism: prevents repeated/looping crossings of the same
        # or nearby gates from being credited multiple times in quick succession
        self.min_steps_between_passes = 10
        self.steps_since_last_pass = self.min_steps_between_passes  # allow a pass immediately at episode start

    def get_state_snapshot(self):
        return {
            "position": self.drone.position.copy(),
            "velocity": self.drone.velocity.copy(),
            "quat": self.drone.quat.copy(),
            "gate_idx": self.current_gate_idx,
        }

    def get_next_gates_relative(self, num_gates=2):
        relative_positions = []
        for i in range(num_gates):
            idx = (self.current_gate_idx + i) % len(self.gates)
            corners = self.gates[idx].get_corners()
            corners = corners[:4]
            for corner in corners:
                relative_positions.append(corner - self.position)
        return np.concatenate(relative_positions)

    def compute_reward(self, info, body_rate, b=0.01):
        if info["collision"]:
            return -10.0

        target_gate = self.gates[self.current_gate_idx % len(self.gates)]
        gate_center = target_gate.center

        dist_prev = np.linalg.norm(gate_center - self.prev_position)
        dist_curr = np.linalg.norm(gate_center - self.position)
        progress = dist_prev - dist_curr

        rate_penalty = b * np.linalg.norm(body_rate)

        reward = progress - rate_penalty

        if info["gate_passed"]:
            reward += 10.0

        return reward

    def step(self, action, dt):
        self.prev_position = self.position.copy()
        position, velocity, quat = self.drone.step(action, dt)
        self.position = position
        self.steps_since_last_pass += 1

        info = {
            "gate_passed": False,
            "collision": False,
            "collision_type": None,
        }

        if self.check_floor_collision(position):
            info["collision"] = True
            info["collision_type"] = "floor"
            reward = self.compute_reward(info, body_rate=action[1:])
            return position, velocity, quat, info, reward

        for g in self.gates:
            if g.check_frame_collision(self.prev_position, position):
                info["collision"] = True
                info["collision_type"] = "gate_frame"
                reward = self.compute_reward(info, body_rate=action[1:])
                return position, velocity, quat, info, reward

        
        target_gate = self.gates[self.current_gate_idx % len(self.gates)]

        if self.steps_since_last_pass >= self.min_steps_between_passes:
                if target_gate.check_pass(self.prev_position, position):
                    print(f"GATE PASS: gate_idx={self.current_gate_idx}")
                    info["gate_passed"] = True
                    self.current_gate_idx += 1
                    self.steps_since_last_pass = 0

        reward = self.compute_reward(info, body_rate=action[1:])
        return position, velocity, quat, info, reward

    def check_floor_collision(self, position):
        return position[2] <= 0.0


if __name__ == "__main__":
    env1 = Environment(randomize=True)
    action = [10.0, 0.0, 0.0, 0.0]
    for _ in range(50):
        env1.step(action, dt=0.02)

    snapshot = env1.get_state_snapshot()
    print("snapshot:", snapshot)

    env2 = Environment(randomize=True, init_state=snapshot)
    print("env2 position matches snapshot:", np.allclose(env2.position, snapshot["position"]))