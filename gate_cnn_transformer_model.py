"""
4-view depth image -> gate corner regression model.

Pipeline:
    4 depth images (left, front, right, back)
        -> 4 CNN branches (SAME weights, shared encoder)
        -> 4 feature vectors, each tagged with a learned "which view is this" embedding
        -> self-attention transformer encoder over the 4 tokens
        -> pooled representation
        -> MLP head -> 12 values (4 corners x [x, y, z], in the plate's local frame)

Why shared CNN weights across the 4 views:
    All 4 cameras are physically identical sensors (same intrinsics), just pointed
    in different directions. Sharing weights means the CNN only has to learn
    "how to turn a depth image into useful features" once, and it gets 4x the
    effective training signal per step instead of splitting it across 4 separate
    networks. The network still knows *which* view each feature vector came from
    because of the added positional/view embedding below -- that's what lets the
    transformer attend differently to "front" vs "back" features.

Why a transformer over the 4 view-tokens instead of just concatenating them:
    Concatenation forces a fixed, arbitrary ordering baked into the MLP weights,
    and gives the network no way to explicitly reason about how views relate to
    each other. Self-attention lets each view's features be refined using
    information from the *other* views before being pooled -- e.g. if the gate is
    partly occluded/out-of-frame in "front", the model can lean on "left"/"right"
    (which see the same gate from adjacent angles) to help localize it, and the
    attention weights aren't fixed by view order.
"""

import os
import csv
import math

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np


VIEW_NAMES = ["left", "front", "right", "back"]  # must match datagen script's order


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
class GateFourViewDataset(Dataset):
    """
    Reads dataset/labels.csv (columns: image_left, image_front, image_right,
    image_back, c1_x..c4_z) and dataset/images/*.png produced by
    gate_pybullet_datagen.py.
    """

    def __init__(self, csv_path, images_dir, transform=None):
        self.images_dir = images_dir
        self.transform = transform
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
            path = os.path.join(self.images_dir, row[f"image_{name}"])
            img = Image.open(path).convert("L")           # (H, W), grayscale depth
            arr = np.array(img, dtype=np.float32) / 255.0  # normalize to [0, 1]
            tensor = torch.from_numpy(arr).unsqueeze(0)    # (1, H, W)
            if self.transform is not None:
                tensor = self.transform(tensor)
            views.append(tensor)

        images = torch.stack(views, dim=0)  # (4, 1, H, W) -- ordered per VIEW_NAMES

        label_keys = [f"c{c}_{ax}" for c in (1, 2, 3, 4) for ax in ("x", "y", "z")]
        label = torch.tensor([float(row[k]) for k in label_keys], dtype=torch.float32)  # (12,)

        return images, label


# ---------------------------------------------------------------------------
# Shared CNN encoder (one instance, called once per view)
# ---------------------------------------------------------------------------
class CNNEncoder(nn.Module):
    def __init__(self, in_channels=1, feature_dim=256):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=5, stride=2, padding=2),  # /2
            nn.BatchNorm2d(32), nn.ReLU(inplace=True),

            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),          # /4
            nn.BatchNorm2d(64), nn.ReLU(inplace=True),

            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),         # /8
            nn.BatchNorm2d(128), nn.ReLU(inplace=True),

            nn.Conv2d(128, 256, kernel_size=3, stride=2, padding=1),        # /16
            nn.BatchNorm2d(256), nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)   # -> works for any input resolution
        self.proj = nn.Linear(256, feature_dim)

    def forward(self, x):
        # x: (B, 1, H, W)
        x = self.features(x)
        x = self.pool(x).flatten(1)   # (B, 256)
        x = self.proj(x)              # (B, feature_dim)
        return x


# ---------------------------------------------------------------------------
# Full model: shared CNN -> view embedding -> transformer -> regression head
# ---------------------------------------------------------------------------
class GateCornerTransformer(nn.Module):
    def __init__(self, feature_dim=256, n_heads=4, n_layers=2, ff_dim=512, dropout=0.1):
        super().__init__()
        self.n_views = len(VIEW_NAMES)
        self.feature_dim = feature_dim

        self.cnn = CNNEncoder(in_channels=1, feature_dim=feature_dim)

        # Learned embedding per view (index 0=left,1=front,2=right,3=back),
        # analogous to positional embeddings in a ViT -- tells the transformer
        # which physical direction each token's features came from.
        self.view_embedding = nn.Parameter(torch.randn(self.n_views, feature_dim) * 0.02)

        # A learned CLS-style token that aggregates info from all 4 views via
        # attention; its output embedding is what we regress the 12 values from.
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
            nn.Linear(feature_dim, 12),  # 4 corners x (x, y, z)
        )

    def forward(self, images):
        # images: (B, 4, 1, H, W), view order = VIEW_NAMES
        B, V, C, H, W = images.shape
        assert V == self.n_views

        # Run the SAME CNN on all 4 views by folding the view dim into the batch dim
        flat = images.view(B * V, C, H, W)
        feats = self.cnn(flat)                       # (B*V, feature_dim)
        feats = feats.view(B, V, self.feature_dim)    # (B, 4, feature_dim)

        # Tag each view's features with its identity
        feats = feats + self.view_embedding.unsqueeze(0)  # broadcast over batch

        # Prepend CLS token -> sequence length 5
        cls = self.cls_token.expand(B, -1, -1)             # (B, 1, feature_dim)
        seq = torch.cat([cls, feats], dim=1)                # (B, 5, feature_dim)

        # Self-attention over [CLS, left, front, right, back]
        out = self.transformer(seq)                         # (B, 5, feature_dim)

        pooled = out[:, 0, :]   # take the CLS token's output as the pooled summary
        corners = self.head(pooled)   # (B, 12)
        return corners


# ---------------------------------------------------------------------------
# Training loop (with validation) and separate test-set evaluation
# ---------------------------------------------------------------------------
def run_epoch(model, loader, device, optimizer=None):
    """One pass over `loader`. Trains if optimizer is given, else evaluates."""
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    criterion = nn.MSELoss()

    total_loss = 0.0
    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            preds = model(images)
            loss = criterion(preds, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)

    return total_loss / len(loader.dataset)


def train(
    train_csv="dataset/train_labels.csv",
    val_csv="dataset/val_labels.csv",
    images_dir="dataset/images",
    epochs=20,
    batch_size=8,
    lr=1e-4,
    device=None,
    checkpoint_path="best_model.pt",
):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(device)

    train_ds = GateFourViewDataset(train_csv, images_dir)
    val_ds = GateFourViewDataset(val_csv, images_dir)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    model = GateCornerTransformer().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_val_loss = float("inf")
    for epoch in range(epochs):
        train_loss = run_epoch(model, train_loader, device, optimizer=optimizer)
        val_loss = run_epoch(model, val_loader, device, optimizer=None)

        marker = ""
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), checkpoint_path)
            marker = "  <- best so far, checkpoint saved"

        print(f"epoch {epoch+1}/{epochs}  train_mse={train_loss:.5f}  val_mse={val_loss:.5f}{marker}")

    return model


def evaluate_on_test(
    model,
    test_csv="dataset/test_labels.csv",
    images_dir="dataset/images",
    batch_size=8,
    device=None,
):
    """
    Call this ONCE, after training/model-selection is fully finished, on the
    held-out test set. Using it more than once (e.g. to pick hyperparameters)
    defeats the point of holding it out in the first place.
    """
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    test_ds = GateFourViewDataset(test_csv, images_dir)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2)

    test_loss = run_epoch(model.to(device), test_loader, device, optimizer=None)
    print(f"test_mse={test_loss:.5f}  (n={len(test_ds)})")
    return test_loss


if __name__ == "__main__":
    model = train()
    model.load_state_dict(torch.load("best_model.pt"))  # reload best-val checkpoint before testing
    evaluate_on_test(model)
