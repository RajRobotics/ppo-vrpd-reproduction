"""
Visualization for the ResNet-18 + Transformer gate model (Attempt 2).

Shows 4 RGBD camera views (RGB images with depth overlay) and a 3D plot
comparing predicted vs actual gate corners.
"""

import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import random
import csv
import os
from PIL import Image

from model_resnet import GateResNetTransformer, VIEW_NAMES, LABEL_SCALE


def draw_gate_3d(ax, corners, color, label):
    """Connects the 4 corners to draw a 3D rectangle."""
    order = [0, 1, 3, 2, 0]
    xs = [corners[i][0] for i in order]
    ys = [corners[i][1] for i in order]
    zs = [corners[i][2] for i in order]
    ax.plot(xs, ys, zs, color=color, label=label, marker='o', markersize=5)


def main():
    test_csv = "dataset/test_labels.csv"
    images_dir = "dataset/images"
    weights_path = "best_model_v2.pt"

    if not os.path.exists(test_csv):
        print(f"Error: Could not find {test_csv}.")
        return
    if not os.path.exists(weights_path):
        print(f"Error: Could not find {weights_path}.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = GateResNetTransformer().to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    print(f"Model loaded from {weights_path}")

    # Read test labels
    rows = []
    with open(test_csv, newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)

    # Pick 5 random samples
    samples = random.sample(rows, min(5, len(rows)))

    for row in samples:
        # Load RGBD for each view
        rgb_arrays = []
        views_tensor = []
        for name in VIEW_NAMES:
            rgb_path = os.path.join(images_dir, row[f"image_{name}_rgb"])
            depth_path = os.path.join(images_dir, row[f"image_{name}_depth"])

            rgb = np.array(Image.open(rgb_path).convert("RGB"), dtype=np.float32) / 255.0
            depth = np.array(Image.open(depth_path).convert("L"), dtype=np.float32) / 255.0

            rgb_arrays.append(rgb)  # for display

            # Build 4-channel tensor (C, H, W)
            rgbd = np.concatenate([
                rgb.transpose(2, 0, 1),
                depth[np.newaxis, :, :]
            ], axis=0)
            views_tensor.append(torch.from_numpy(rgbd))

        images = torch.stack(views_tensor, dim=0).unsqueeze(0).to(device)  # (1, 4, 4, H, W)

        # Get actual corners (denormalized)
        label_keys = [f"c{c}_{ax}" for c in (1, 2, 3, 4) for ax in ("x", "y", "z")]
        actual_corners = np.array([float(row[k]) for k in label_keys], dtype=np.float32).reshape(4, 3)

        # Predict (model outputs normalized, denormalize back to meters)
        with torch.no_grad():
            pred_norm = model(images).cpu().numpy()[0]
            pred_corners = (pred_norm * LABEL_SCALE).reshape(4, 3)

        error = np.linalg.norm(
            np.mean(pred_corners, axis=0) - np.mean(actual_corners, axis=0)
        )

        print(f"\nSample: {row['image_front_rgb']} | Center Error: {error:.3f} m")

        # --- Plot ---
        fig = plt.figure(figsize=(14, 8))
        fig.suptitle(f"{row['image_front_rgb']}  —  Center Error: {error:.3f}m", fontsize=13)

        # Top row: 4 RGB views
        for i, name in enumerate(VIEW_NAMES):
            ax = fig.add_subplot(2, 4, i + 1)
            ax.imshow(rgb_arrays[i])
            ax.set_title(name.capitalize())
            ax.axis("off")

        # Bottom: 3D gate comparison
        ax3d = fig.add_subplot(2, 1, 2, projection='3d')
        draw_gate_3d(ax3d, actual_corners, 'blue', 'Actual Gate')
        draw_gate_3d(ax3d, pred_corners, 'red', 'Predicted Gate')

        ax3d.set_xlabel('X (m)')
        ax3d.set_ylabel('Y (m)')
        ax3d.set_zlabel('Z (m)')
        ax3d.set_title("Blue: Actual | Red: Predicted")
        ax3d.legend()

        all_pts = np.vstack([actual_corners, pred_corners])
        max_range = max(np.ptp(all_pts, axis=0).max() / 2.0, 0.5)
        mid = np.mean(all_pts, axis=0)
        ax3d.set_xlim(mid[0] - max_range, mid[0] + max_range)
        ax3d.set_ylim(mid[1] - max_range, mid[1] + max_range)
        ax3d.set_zlim(mid[2] - max_range, mid[2] + max_range)

        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
