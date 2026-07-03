from stable_baselines3.common.vec_env import SubprocVecEnv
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

    obs = vec_env.reset()
    print(obs.shape)