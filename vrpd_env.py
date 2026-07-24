import gymnasium as gym
from gymnasium import spaces
import numpy as np
from environment import Environment
from initial_state_buffer import InitialStateBuffer

class VRPDEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self):
        super().__init__()
        self.dt = 0.02
        self.max_steps = 1000
        self.current_step = 0
        self.state_buffer = InitialStateBuffer(capacity=2000)
        self.use_buffer_prob = 0.3

        self.env = Environment(randomize=True)

        obs_dim = 3 + 9 + 24   # velocity + rotation matrix + 2 gates' corners
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(obs_dim,), dtype=np.float32)

        # action: [thrust, wx, wy, wz]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(4,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step = 0

        if len(self.state_buffer) > 0 and np.random.rand() < self.use_buffer_prob:
            init_state = self.state_buffer.sample()
            self.env = Environment(randomize=True, init_state=init_state)
        else:
            self.env = Environment(randomize=True)

        observation = self._get_obs()
        info = {}
        return observation, info

    def _get_obs(self):
        velocity = self.env.drone.velocity
        rotmat, _ = self.env.drone.get_observation_components()
        rotmat_flat = rotmat.flatten()
        gates_relative = self.env.get_next_gates_relative(num_gates=2)

        obs = np.concatenate([velocity, rotmat_flat, gates_relative])
        return obs.astype(np.float32)

    def _scale_action(self, action):
        thrust_min, thrust_max = 0.0, 20.0
        rate_max = 6.0   # rad/s

        thrust = (action[0] + 1.0) / 2.0 * (thrust_max - thrust_min) + thrust_min
        wx = action[1] * rate_max
        wy = action[2] * rate_max
        wz = action[3] * rate_max

        return np.array([thrust, wx, wy, wz])

    def step(self, action):
        scaled_action = self._scale_action(action)
        position, velocity, quat, info, reward = self.env.step(scaled_action, dt=self.dt)
        self.current_step += 1

        if info["gate_passed"]:
            snapshot = self.env.get_state_snapshot()
            self.state_buffer.add(snapshot)

        observation = self._get_obs()

        terminated = info["collision"]
        truncated = self.current_step >= self.max_steps

        return observation, reward, terminated, truncated, info


if __name__ == "__main__":
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from simulator import Simulator

    raw_env = VRPDEnv()
    vec_env = DummyVecEnv([lambda: raw_env])
    vec_env = VecNormalize.load("vecnormalize_stats.pkl", vec_env)
    vec_env.training = False
    vec_env.norm_reward = False

    model = PPO.load("ppo_vrpd_normalized_4")

    obs = vec_env.reset()
    sim = Simulator(raw_env.env.gates)

    for step_i in range(100000):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, done, info = vec_env.step(action)

        if info[0].get("gate_passed"):
            race_time = step_i * raw_env.dt
            print(f"GATE PASSED at t={race_time:.2f}s (step {step_i})")

        if done[0]:
            print("EPISODE ENDED AT STEP", step_i, "info:", info)
            break
        sim.step(position=raw_env.env.position)
    sim.show()