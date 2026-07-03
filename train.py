from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize
from stable_baselines3.common.monitor import Monitor
from vrpd_env import VRPDEnv

def make_env():
    def _init():
        env = VRPDEnv()
        env = Monitor(env)
        return env
    return _init

if __name__ == "__main__":
    num_envs = 22
    vec_env = SubprocVecEnv([make_env() for _ in range(num_envs)])
    vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=False)

    model = PPO("MlpPolicy", vec_env, verbose=1)
    model.learn(total_timesteps=15000000)

    model.save("ppo_vrpd_normalized_4")
    vec_env.save("vecnormalize_stats.pkl")