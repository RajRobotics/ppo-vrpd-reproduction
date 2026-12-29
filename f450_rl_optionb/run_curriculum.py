"""
run_curriculum.py — Runs the full 4-phase Option B PPO curriculum (15M steps total)
sequentially, then exports the final ONNX deployment model.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

PHASES = [
    # (phase, timesteps, eval_freq, ckpt_interval)
    (1, 3_000_000, 500_000, 1_000_000),
    (2, 3_000_000, 500_000, 1_000_000),
    (3, 4_000_000, 500_000, 1_000_000),
    (4, 5_000_000, 500_000, 1_000_000),
]


def main() -> None:
    py = sys.executable
    num_envs = 20

    prev_model = None
    prev_vec = None

    for phase, steps, eval_freq, ckpt_int in PHASES:
        cmd = [
            py,
            "-u",
            "train_optionb.py",
            "--phase", str(phase),
            "--timesteps", str(steps),
            "--num-envs", str(num_envs),
            "--eval-freq", str(eval_freq),
            "--ckpt-interval", str(ckpt_int),
            "--save-prefix", "ppo_optionb",
        ]
        if prev_model is not None:
            cmd += ["--resume", "--model", prev_model, "--vecnorm", prev_vec]

        print(f"\n========== STARTING PHASE {phase} ({steps:,} steps) ==========", flush=True)
        subprocess.run(cmd, check=True)

        prev_model = f"checkpoints/ppo_optionb_phase{phase}_final.zip"
        prev_vec = f"checkpoints/vecnorm_ppo_optionb_phase{phase}_final.pkl"

    print("\n========== EXPORTING ONNX ==========", flush=True)
    subprocess.run(
        [
            py,
            "-u",
            "export_onnx_optionb.py",
            "--model", prev_model,
            "--vecnorm", prev_vec,
            "--output", "f450_optionb_policy.onnx",
        ],
        check=True,
    )
    print("\n[ALL DONE] 4-Phase Option B curriculum complete + ONNX exported!", flush=True)


if __name__ == "__main__":
    main()
