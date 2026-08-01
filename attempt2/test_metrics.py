"""
Test metrics for the ResNet-18 + Transformer gate detection model (Attempt 2).

Reports physically meaningful errors in meters:
  1. Gate Center Mismatch — how far off is the predicted center?
  2. Corner Mismatch — how distorted is the predicted gate shape?
"""

import torch
import numpy as np
import os
from torch.utils.data import DataLoader

from model_resnet import GateResNetTransformer, GateRGBDDataset, LABEL_SCALE


def compute_metrics(actual_corners, pred_corners):
    """
    actual_corners, pred_corners: (B, 4, 3) in meters.
    Returns corner distances (B, 4) and center distances (B,).
    """
    corner_distances = np.linalg.norm(pred_corners - actual_corners, axis=2)

    actual_centers = np.mean(actual_corners, axis=1)
    pred_centers = np.mean(pred_corners, axis=1)
    center_distances = np.linalg.norm(pred_centers - actual_centers, axis=1)

    return corner_distances, center_distances


def main():
    test_csv = "dataset/test_labels.csv"
    images_dir = "dataset/images"
    weights_path = "best_model_v2.pt"

    if not os.path.exists(test_csv):
        print(f"Error: Could not find {test_csv}. Run from the attempt2 directory.")
        return
    if not os.path.exists(weights_path):
        print(f"Error: Could not find {weights_path}. Train the model first.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = GateResNetTransformer().to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    print(f"Model loaded from {weights_path}")

    test_ds = GateRGBDDataset(test_csv, images_dir)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)

    all_corner_dists = []
    all_center_dists = []

    print(f"Evaluating {len(test_ds)} test samples...")

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            preds = model(images).cpu().numpy()
            actuals = labels.numpy()

            # Denormalize back to meters
            preds_meters = preds * LABEL_SCALE
            actuals_meters = actuals * LABEL_SCALE

            preds_reshaped = preds_meters.reshape(-1, 4, 3)
            actuals_reshaped = actuals_meters.reshape(-1, 4, 3)

            corner_dists, center_dists = compute_metrics(actuals_reshaped, preds_reshaped)

            all_corner_dists.append(corner_dists)
            all_center_dists.append(center_dists)

    all_corner_dists = np.concatenate(all_corner_dists, axis=0)
    all_center_dists = np.concatenate(all_center_dists, axis=0)

    mean_corner = np.mean(all_corner_dists)
    median_corner = np.median(all_corner_dists)
    p90_corner = np.percentile(all_corner_dists, 90)

    mean_center = np.mean(all_center_dists)
    median_center = np.median(all_center_dists)
    p90_center = np.percentile(all_center_dists, 90)

    print("\n" + "="*55)
    print(" 🎯 ATTEMPT 2: TEST METRICS (Physical Mismatch)")
    print("="*55)
    print(f"Total Samples Tested: {len(test_ds)}")

    print("\n1. GATE CENTER MISMATCH")
    print(f"   Mean:   {mean_center:.3f} m")
    print(f"   Median: {median_center:.3f} m")
    print(f"   P90:    {p90_center:.3f} m")

    print("\n2. CORNER MISMATCH")
    print(f"   Mean:   {mean_corner:.3f} m")
    print(f"   Median: {median_corner:.3f} m")
    print(f"   P90:    {p90_corner:.3f} m")

    # Comparison guidance
    print("\n" + "-"*55)
    print(" 📊 Comparison with Attempt 1 (depth-only, shallow CNN):")
    print("   Attempt 1 Center Error: 0.797 m (mean), 1.633 m (P90)")
    print("   Gate size: 1.0 m × 1.0 m")
    print("   Target for safe passage: < 0.2 m center error")
    print("="*55)


if __name__ == "__main__":
    main()
