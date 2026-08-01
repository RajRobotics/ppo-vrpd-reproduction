import torch
import numpy as np
import csv
import os
from torch.utils.data import DataLoader

from gate_cnn_transformer_model import GateCornerTransformer, GateFourViewDataset

def compute_metrics(actual_corners, pred_corners):
    """
    Compute physically meaningful error metrics for the gate prediction.
    actual_corners, pred_corners shape: (B, 4, 3)
    """
    # 1. Corner Distance Error: Euclidean distance between each predicted and actual corner
    # Shape: (B, 4)
    corner_distances = np.linalg.norm(pred_corners - actual_corners, axis=2)
    
    # 2. Gate Center Error: Distance between predicted center and actual center
    # Shape: (B, 3)
    actual_centers = np.mean(actual_corners, axis=1)
    pred_centers = np.mean(pred_corners, axis=1)
    center_distances = np.linalg.norm(pred_centers - actual_centers, axis=1) # Shape: (B,)
    
    return corner_distances, center_distances

def main():
    test_csv = "dataset/test_labels.csv"
    images_dir = "dataset/images"
    weights_path = "best_model.pt"

    if not os.path.exists(test_csv):
        print(f"Error: Could not find {test_csv}. Please run from the tejas_cnn directory.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = GateCornerTransformer().to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    print(f"Model loaded successfully from {weights_path}!")

    test_ds = GateFourViewDataset(test_csv, images_dir)
    test_loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=0)
    
    all_corner_dists = []
    all_center_dists = []

    print(f"Evaluating {len(test_ds)} test samples...")

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            preds = model(images).cpu().numpy()
            actuals = labels.numpy()

            # Reshape from (B, 12) to (B, 4, 3)
            preds_reshaped = preds.reshape(-1, 4, 3)
            actuals_reshaped = actuals.reshape(-1, 4, 3)

            corner_dists, center_dists = compute_metrics(actuals_reshaped, preds_reshaped)
            
            all_corner_dists.append(corner_dists)
            all_center_dists.append(center_dists)

    # Concatenate all batches
    all_corner_dists = np.concatenate(all_corner_dists, axis=0) # (Total_Samples, 4)
    all_center_dists = np.concatenate(all_center_dists, axis=0) # (Total_Samples,)

    # --- Compute Final Aggregate Metrics ---
    
    # Average corner displacement across all 4 corners and all samples
    mean_corner_error = np.mean(all_corner_dists)
    median_corner_error = np.median(all_corner_dists)
    p90_corner_error = np.percentile(all_corner_dists, 90)
    
    # Average center displacement across all samples
    mean_center_error = np.mean(all_center_dists)
    median_center_error = np.median(all_center_dists)
    p90_center_error = np.percentile(all_center_dists, 90)

    print("\n" + "="*50)
    print(" 🎯 FINAL TEST METRICS (Physical Mismatch)")
    print("="*50)
    print(f"Total Samples Tested: {len(test_ds)}")
    
    print("\n1. GATE CENTER MISMATCH (How far off is the drone's aim?)")
    print(f"   Mean Center Error:   {mean_center_error:.3f} meters")
    print(f"   Median Center Error: {median_center_error:.3f} meters")
    print(f"   90th Percentile:     {p90_center_error:.3f} meters (90% of predictions are better than this)")
    
    print("\n2. CORNER MISMATCH (How warped/rotated is the predicted gate?)")
    print(f"   Mean Corner Error:   {mean_corner_error:.3f} meters")
    print(f"   Median Corner Error: {median_corner_error:.3f} meters")
    print(f"   90th Percentile:     {p90_corner_error:.3f} meters")
    print("="*50)

if __name__ == "__main__":
    main()
