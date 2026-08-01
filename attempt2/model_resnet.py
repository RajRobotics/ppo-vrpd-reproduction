"""
ResNet-18 + Transformer model for 4-view RGBD gate corner regression (Attempt 2).

Key improvements over attempt1:
  - Pretrained ResNet-18 backbone (ImageNet weights) instead of shallow CNN
  - 4-channel input (RGB + Depth) instead of depth-only
  - Label normalization to [-1, 1] range
  - Heavier dropout for regularization
  - LR scheduler + early stopping
"""

import os
import csv

import torch
import torch.nn as nn
import torchvision.models as models
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np


VIEW_NAMES = ["left", "front", "right", "back"]

# Label normalization constant: max expected coordinate magnitude.
# Plate spawns at x∈[-4,4], y∈[-2.5,2.5], gate corners offset by ±0.5.
# So worst case is about 4.5. We use 5.0 for a small safety margin.
LABEL_SCALE = 5.0


# ---------------------------------------------------------------------------
# Dataset (RGBD version)
# ---------------------------------------------------------------------------
class GateRGBDDataset(Dataset):
    """
    Reads train/val/test CSVs with columns:
      image_left_rgb, image_left_depth, image_front_rgb, image_front_depth, ...
      c1_x, c1_y, c1_z, c2_x, c2_y, c2_z, c3_x, c3_y, c3_z, c4_x, c4_y, c4_z
    
    Returns:
      images: (4, 4, H, W) — 4 views × 4 channels (RGB + Depth)
      label:  (12,)         — normalized to [-1, 1]
    """

    def __init__(self, csv_path, images_dir):
        self.images_dir = images_dir
        self.rows = []
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            for r in reader:
                self.rows.append(r)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        row = self.rows[idx]

        views = []
        for name in VIEW_NAMES:
            # Load RGB (3 channels)
            rgb_path = os.path.join(self.images_dir, row[f"image_{name}_rgb"])
            rgb = Image.open(rgb_path).convert("RGB")
            rgb_arr = np.array(rgb, dtype=np.float32) / 255.0  # (H, W, 3), range [0, 1]

            # Load Depth (1 channel)
            depth_path = os.path.join(self.images_dir, row[f"image_{name}_depth"])
            depth = Image.open(depth_path).convert("L")
            depth_arr = np.array(depth, dtype=np.float32) / 255.0  # (H, W), range [0, 1]

            # Stack into 4-channel RGBD: (4, H, W)
            rgbd = np.concatenate([
                rgb_arr.transpose(2, 0, 1),          # (3, H, W)
                depth_arr[np.newaxis, :, :]           # (1, H, W)
            ], axis=0)

            views.append(torch.from_numpy(rgbd))

        images = torch.stack(views, dim=0)  # (4, 4, H, W)

        label_keys = [f"c{c}_{ax}" for c in (1, 2, 3, 4) for ax in ("x", "y", "z")]
        label = torch.tensor([float(row[k]) for k in label_keys], dtype=torch.float32)
        label = label / LABEL_SCALE  # normalize to roughly [-1, 1]

        return images, label


# ---------------------------------------------------------------------------
# ResNet-18 backbone modified for 4-channel RGBD input
# ---------------------------------------------------------------------------
class ResNetRGBDEncoder(nn.Module):
    """
    Pretrained ResNet-18 modified to accept 4-channel (RGBD) input.
    Freezes early layers; only layer3 + layer4 are fine-tuned.
    """

    def __init__(self, feature_dim=256):
        super().__init__()
        resnet = models.resnet18(pretrained=True)

        # Replace conv1: 3ch -> 4ch. Copy RGB weights, init depth channel from mean.
        old_conv = resnet.conv1
        new_conv = nn.Conv2d(4, 64, kernel_size=7, stride=2, padding=3, bias=False)
        with torch.no_grad():
            new_conv.weight[:, :3] = old_conv.weight          # keep pretrained RGB weights
            new_conv.weight[:, 3:] = old_conv.weight.mean(1, keepdim=True)  # init depth channel
        resnet.conv1 = new_conv

        # Remove the classification head and the old avgpool, then add AdaptiveAvgPool2d
        layers = list(resnet.children())[:-2]
        layers.append(nn.AdaptiveAvgPool2d((1, 1)))
        self.backbone = nn.Sequential(*layers)  # output: (B, 512, 1, 1)

        # Freeze early layers — only fine-tune layer3 and layer4
        for name, param in self.backbone.named_parameters():
            if not ("5" in name or "6" in name or "7" in name):
                # children indices: 5=layer2, 6=layer3, 7=layer4
                # We freeze everything before layer2 (conv1, bn1, layer1)
                param.requires_grad = False

        self.dropout = nn.Dropout(0.3)
        self.proj = nn.Linear(512, feature_dim)

    def forward(self, x):
        # x: (B, 4, H, W) — RGBD input
        x = self.backbone(x).flatten(1)  # (B, 512)
        x = self.dropout(x)
        return self.proj(x)              # (B, feature_dim)


# ---------------------------------------------------------------------------
# Full model: ResNet-18 encoder -> view embeddings -> Transformer -> MLP head
# ---------------------------------------------------------------------------
class GateResNetTransformer(nn.Module):
    def __init__(self, feature_dim=256, n_heads=4, n_layers=2, ff_dim=512, dropout=0.25):
        super().__init__()
        self.n_views = len(VIEW_NAMES)
        self.feature_dim = feature_dim

        self.encoder = ResNetRGBDEncoder(feature_dim=feature_dim)

        # Learned per-view embedding (like positional encoding)
        self.view_embedding = nn.Parameter(torch.randn(self.n_views, feature_dim) * 0.02)

        # CLS token for pooling
        self.cls_token = nn.Parameter(torch.randn(1, 1, feature_dim) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=feature_dim,
            nhead=n_heads,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)

        self.head = nn.Sequential(
            nn.LayerNorm(feature_dim),
            nn.Linear(feature_dim, feature_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(feature_dim, 12),  # 4 corners × (x, y, z)
        )

    def forward(self, images):
        # images: (B, 4, 4, H, W) — 4 views × 4 channels (RGBD)
        B, V, C, H, W = images.shape
        assert V == self.n_views

        # Run shared ResNet encoder on all 4 views
        flat = images.view(B * V, C, H, W)
        feats = self.encoder(flat)                     # (B*V, feature_dim)
        feats = feats.view(B, V, self.feature_dim)     # (B, 4, feature_dim)

        # Add view identity embeddings
        feats = feats + self.view_embedding.unsqueeze(0)

        # Prepend CLS token
        cls = self.cls_token.expand(B, -1, -1)
        seq = torch.cat([cls, feats], dim=1)            # (B, 5, feature_dim)

        # Transformer self-attention
        out = self.transformer(seq)                     # (B, 5, feature_dim)

        pooled = out[:, 0, :]             # CLS token output
        corners = self.head(pooled)       # (B, 12) — still in normalized space
        return corners
