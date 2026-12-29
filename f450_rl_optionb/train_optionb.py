"""
train_optionb.py — PPO training script for Option B (Direct [p, q, r, T] control).

Phases:
    Phase 1: Clean perception, no delay, nominal real-drone dynamics
    Phase 2: + Stereo perception noise & 5-15% dropouts
    Phase 3: + Observation delay (20-60 ms) & action delay (0-40 ms)
    Phase 4: + Full domain randomization (mass, Jb, JR, Rmot, Rbat, cT, cQ, drag, hover_thr, SoC)
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

from gate_env_optionb import F450OptionBGateEnv


def make_env(phase: int, rank: int = 0, seed: int = 42):
    def _init():
        if phase == 1:
            env = F450OptionBGateEnv(
                use_perception_noise=False,
                randomize_delay=False,
                randomize_dynamics=False,
            )
        elif phase == 2:
            env = F450OptionBGateEnv(
                use_perception_noise=True,
                randomize_delay=False,
                randomize_dynamics=False,
            )
        elif phase == 3:
            env = F450OptionBGateEnv(
                use_perception_noise=True,
                randomize_delay=True,
                randomize_dynamics=False,
            )
        else:
            env = F450OptionBGateEnv(
                use_perception_noise=True,
                randomize_delay=True,
                randomize_dynamics=True,
            )
        env.reset(seed=seed + rank)
        return Monitor(env)

    return _init


class GateEvalCallback(BaseCallback):
    """Periodically evaluates gate-pass success rate and saves best checkpoint."""

    def __init__(
        self,
        phase: int,
        eval_freq_steps: int,
        n_eval_episodes: int,
        save_dir: Path,
        save_prefix: str,
        verbose: int = 1,
    ):
        super().__init__(verbose)
        self.phase = phase
        self.eval_freq_steps = eval_freq_steps
        self.n_eval_episodes = n_eval_episodes
        self.save_dir = Path(save_dir)
        self.save_prefix = save_prefix
        self.last_eval_step = 0
        self.best_success = -1.0

    def _on_step(self) -> bool:
        if (self.num_timesteps - self.last_eval_step) < self.eval_freq_steps:
            return True
        self.last_eval_step = self.num_timesteps

        eval_env = DummyVecEnv([make_env(self.phase, rank=1000, seed=999)])
        eval_env = VecNormalize(eval_env, training=False, norm_obs=True, norm_reward=False)
        eval_env.obs_rms = self.training_env.obs_rms

        passes = 0
        rewards = []
        lengths = []
        for _ in range(self.n_eval_episodes):
            obs = eval_env.reset()
            done = False
            ep_rew = 0.0
            ep_len = 0
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                obs, rew, dones, infos = eval_env.step(action)
                ep_rew += float(rew[0])
                ep_len += 1
                done = bool(dones[0])
                if done and infos[0].get("gate_passed", False):
                    passes += 1
            rewards.append(ep_rew)
            lengths.append(ep_len)
        eval_env.close()

        sr = passes / max(self.n_eval_episodes, 1)
        mean_r = float(np.mean(rewards))
        mean_l = float(np.mean(lengths))
        self.logger.record("eval/success_rate", sr)
        self.logger.record("eval/mean_reward", mean_r)
        self.logger.record("eval/mean_ep_len", mean_l)

        print(
            f"[EVAL step={self.num_timesteps:,}] success={sr*100:.1f}% "
            f"({passes}/{self.n_eval_episodes}) | mean_rew={mean_r:.2f} | mean_len={mean_l:.1f}"
        )

        if sr >= self.best_success:
            self.best_success = sr
            best_dir = self.save_dir / "best"
            best_dir.mkdir(parents=True, exist_ok=True)
            self.model.save(str(best_dir / f"{self.save_prefix}_best"))
            self.training_env.save(str(best_dir / f"vecnorm_{self.save_prefix}_best.pkl"))
        return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Option B PPO policy")
    parser.add_argument("--phase", type=int, default=1, choices=[1, 2, 3, 4])
    parser.add_argument("--timesteps", type=int, default=3_000_000)
    parser.add_argument("--num-envs", type=int, default=20)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--model", type=str, default="checkpoints/ppo_optionb")
    parser.add_argument("--vecnorm", type=str, default="checkpoints/vecnorm_optionb.pkl")
    parser.add_argument("--save-prefix", type=str, default="ppo_optionb")
    parser.add_argument("--ckpt-interval", type=int, default=1_000_000)
    parser.add_argument("--eval-freq", type=int, default=500_000)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ckpt_dir = Path("checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tb_dir = Path("tb_logs")
    tb_dir.mkdir(parents=True, exist_ok=True)

    device = args.device
    if device == "auto":
        # MlpPolicy with small MLP often trains faster on CPU or CUDA depending on batch;
        # use CUDA if available and batch_size is large.
        device = "cuda" if torch.cuda.is_available() else "cpu"

    print(
        f"[INFO] Option B Phase {args.phase} | timesteps={args.timesteps:,} | "
        f"num_envs={args.num_envs} | device={device} | save_prefix={args.save_prefix}",
        flush=True,
    )

    vec_env = SubprocVecEnv(
        [make_env(args.phase, rank=i, seed=args.seed) for i in range(args.num_envs)]
    )

    if args.resume:
        model_path = args.model if args.model.endswith(".zip") else args.model + ".zip"
        if not os.path.exists(model_path) or not os.path.exists(args.vecnorm):
            raise FileNotFoundError(
                f"Cannot resume: missing '{model_path}' or '{args.vecnorm}'"
            )
        print(f"[INFO] Resuming from {model_path} + {args.vecnorm}", flush=True)
        vec_env = VecNormalize.load(args.vecnorm, vec_env)
        vec_env.training = True
        vec_env.norm_reward = False
        model = PPO.load(
            model_path,
            env=vec_env,
            device=device,
            tensorboard_log=str(tb_dir),
        )
    else:
        print("[INFO] Starting fresh PPO policy...", flush=True)
        vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=False, clip_obs=10.0)
        model = PPO(
            "MlpPolicy",
            vec_env,
            learning_rate=3e-4,
            n_steps=2048,
            batch_size=512,
            n_epochs=10,
            gamma=0.99,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.005,
            policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128])),
            tensorboard_log=str(tb_dir),
            device=device,
            verbose=1,
            seed=args.seed,
        )

    eval_cb = GateEvalCallback(
        phase=args.phase,
        eval_freq_steps=args.eval_freq,
        n_eval_episodes=30,
        save_dir=ckpt_dir,
        save_prefix=args.save_prefix,
    )
    callbacks = CallbackList([eval_cb])

    trained = 0
    t_start = time.time()
    try:
        while trained < args.timesteps:
            seg = min(args.ckpt_interval, args.timesteps - trained)
            model.learn(
                total_timesteps=seg,
                reset_num_timesteps=(trained == 0 and not args.resume),
                callback=callbacks,
                tb_log_name=f"phase{args.phase}",
            )
            trained += seg
            tag = f"{args.save_prefix}_phase{args.phase}_{trained // 1_000_000}M"
            model.save(str(ckpt_dir / tag))
            vec_env.save(str(ckpt_dir / f"vecnorm_{tag}.pkl"))
            print(
                f"[CKPT] Saved {tag}.zip ({trained:,}/{args.timesteps:,}, "
                f"elapsed={(time.time()-t_start)/60:.1f} min)",
                flush=True,
            )
    except KeyboardInterrupt:
        print("[WARN] Interrupted; saving latest checkpoint...", flush=True)

    final_model = ckpt_dir / f"{args.save_prefix}_phase{args.phase}_final"
    final_vec = ckpt_dir / f"vecnorm_{args.save_prefix}_phase{args.phase}_final.pkl"
    model.save(str(final_model))
    vec_env.save(str(final_vec))
    vec_env.close()
    print(f"[DONE] Saved final -> {final_model}.zip + {final_vec}", flush=True)


if __name__ == "__main__":
    main()
