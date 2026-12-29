"""
export_onnx_optionb.py — Export trained Option B PPO policy to ONNX.

Packages:
    1. VecNormalize observation normalization (37-dim)
    2. PPO actor MLP (37 -> 4)
    3. Physical action scaling:
         rate_sp     = a[0:3] * [max_rp_rate, max_rp_rate, max_y_rate] (rad/s)
         thrust_cmd  = clip(hover_thr + a[3] * thrust_range, 0.15, 0.95)
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from stable_baselines3 import PPO


class OptionBDeploymentPolicy(nn.Module):
    def __init__(
        self,
        policy,
        obs_mean: np.ndarray,
        obs_var: np.ndarray,
        max_rp_rate_rad: float = float(np.radians(180.0)),
        max_y_rate_rad: float = float(np.radians(90.0)),
        hover_thr: float = 0.6801,
        thrust_range: float = 0.30,
        clip_obs: float = 10.0,
        eps: float = 1e-8,
    ):
        super().__init__()
        self.policy = policy
        self.clip_obs = float(clip_obs)
        self.eps = float(eps)
        self.hover_thr = float(hover_thr)
        self.thrust_range = float(thrust_range)

        self.register_buffer("obs_mean", torch.tensor(obs_mean, dtype=torch.float32))
        self.register_buffer("obs_var", torch.tensor(obs_var, dtype=torch.float32))
        self.register_buffer(
            "rate_scales",
            torch.tensor([max_rp_rate_rad, max_rp_rate_rad, max_y_rate_rad], dtype=torch.float32),
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        norm_obs = (obs - self.obs_mean) / torch.sqrt(self.obs_var + self.eps)
        clipped_obs = torch.clamp(norm_obs, -self.clip_obs, self.clip_obs)

        features = self.policy.extract_features(clipped_obs)
        latent_pi, _ = self.policy.mlp_extractor(features)
        raw_action = self.policy.action_net(latent_pi)
        a = torch.clamp(raw_action, -1.0, 1.0)

        rates = a[:, 0:3] * self.rate_scales
        thrust = torch.clamp(self.hover_thr + a[:, 3:4] * self.thrust_range, 0.15, 0.95)
        return torch.cat([rates, thrust], dim=1)


def export_onnx(
    model_path: str,
    vecnorm_path: str,
    output_onnx: str = "f450_optionb_policy.onnx",
    stats_json: str = "f450_optionb_norm_stats.json",
) -> None:
    model = PPO.load(model_path, device="cpu")
    with open(vecnorm_path, "rb") as f:
        vec_norm = pickle.load(f)

    obs_mean = vec_norm.obs_rms.mean
    obs_var = vec_norm.obs_rms.var

    stats = {
        "obs_mean": obs_mean.tolist(),
        "obs_var": obs_var.tolist(),
        "obs_dim": 37,
        "act_dim": 4,
        "max_rp_rate_deg_s": 180.0,
        "max_y_rate_deg_s": 90.0,
        "nominal_hover_thr": 0.6801,
        "thrust_range": 0.30,
    }
    Path(stats_json).write_text(json.dumps(stats, indent=2), encoding="utf-8")

    deploy_net = OptionBDeploymentPolicy(model.policy, obs_mean, obs_var)
    deploy_net.eval()

    dummy = torch.zeros(1, 37, dtype=torch.float32)
    with torch.no_grad():
        pt_out = deploy_net(dummy).numpy()

    torch.onnx.export(
        deploy_net,
        dummy,
        output_onnx,
        opset_version=14,
        input_names=["observation"],
        output_names=["rate_thrust_cmd"],
        dynamic_axes={
            "observation": {0: "batch_size"},
            "rate_thrust_cmd": {0: "batch_size"},
        },
    )

    sess = ort.InferenceSession(output_onnx, providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"observation": dummy.numpy()})[0]
    diff = float(np.max(np.abs(pt_out - ort_out)))
    print(f"[EXPORT] Saved {output_onnx} (max PyTorch vs ORT diff = {diff:.2e})")
    assert diff < 1e-5, f"ONNX mismatch: {diff}"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--vecnorm", required=True)
    p.add_argument("--output", default="f450_optionb_policy.onnx")
    args = p.parse_args()
    export_onnx(args.model, args.vecnorm, args.output)
