import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import glob
import random
import csv
import os
from PIL import Image

# Import the model from the local module
from gate_cnn_transformer_model import GateCornerTransformer, VIEW_NAMES

def draw_gate_3d(ax, corners, color, label):
    """Connects the 4 corners to draw a 3D rectangle"""
    # corners shape: (4, 3)
    # Order of corners: [top_right, bottom_right, top_left, bottom_left]
    # We connect them in a loop: 0->1->3->2->0
    order = [0, 1, 3, 2, 0]
    xs = [corners[i][0] for i in order]
    ys = [corners[i][1] for i in order]
    zs = [corners[i][2] for i in order]
    ax.plot(xs, ys, zs, color=color, label=label, marker='o', markersize=5)

def main():
    # Set paths relative to the current directory (tejas_cnn)
    labels_csv = "dataset/train_labels.csv"
    images_dir = "dataset/images"

    if not os.path.exists(labels_csv):
        print(f"Error: Could not find {labels_csv}. Please run from the correct directory.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    model = GateCornerTransformer().to(device)
    
    # Check for weights file in current dir or tejas_cnn dir
    weights_path = "best_model.pt"
    if not os.path.exists(weights_path) and os.path.exists("tejas_cnn/best_model.pt"):
        weights_path = "tejas_cnn/best_model.pt"
        
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    print(f"Model loaded successfully from {weights_path}!")

    # Read dataset
    rows = []
    with open(labels_csv, newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(r)

    # Pick 5 random samples
    samples_to_view = random.sample(rows, 5)

    for row in samples_to_view:
        views = []
        img_arrays = []
        for name in VIEW_NAMES:
            path = os.path.join(images_dir, row[f"image_{name}"])
            img = Image.open(path).convert("L")           # (H, W), grayscale depth
            arr = np.array(img, dtype=np.float32) / 255.0  # normalize to [0, 1]
            img_arrays.append(arr)
            tensor = torch.from_numpy(arr).unsqueeze(0)    # (1, H, W)
            views.append(tensor)

        images = torch.stack(views, dim=0)  # (4, 1, H, W)
        
        label_keys = [f"c{c}_{ax}" for c in (1, 2, 3, 4) for ax in ("x", "y", "z")]
        actual_corners = np.array([float(row[k]) for k in label_keys], dtype=np.float32).reshape(4, 3)

        # Predict
        image_tensor = images.unsqueeze(0).to(device) # Add batch dim: (1, 4, 1, H, W)
        
        with torch.no_grad():
            pred_np = model(image_tensor).cpu().numpy()[0]
            pred_corners = pred_np.reshape(4, 3)

        error = np.abs(pred_np - actual_corners.flatten())
        mean_error = np.mean(error)
        
        print(f"\nSample: {row['image_front']}")
        print(f"  Mean Absolute Error: {mean_error:.4f} meters")

        # Create a figure with 2D images on top, 3D plot on bottom
        fig = plt.figure(figsize=(10, 8))
        fig.suptitle(f"File: {row['image_front']} (Error: {mean_error:.4f}m)", fontsize=14)
        
        # Top row: 4 camera views
        for i, name in enumerate(VIEW_NAMES):
            ax_img = fig.add_subplot(2, 4, i + 1)
            ax_img.imshow(img_arrays[i], cmap="gray")
            ax_img.set_title(name.capitalize())
            ax_img.axis("off")

        # Bottom row: 3D plot
        ax3d = fig.add_subplot(2, 1, 2, projection='3d')
        
        # Draw actual and predicted gates
        draw_gate_3d(ax3d, actual_corners, 'blue', 'Actual Gate')
        draw_gate_3d(ax3d, pred_corners, 'red', 'Predicted Gate')
        
        # Formatting the 3D plot
        ax3d.set_xlabel('X (m)')
        ax3d.set_ylabel('Y (m)')
        ax3d.set_zlabel('Z (m)')
        ax3d.set_title("Drone View (Origin) - Blue: Real, Red: Predicted")
        ax3d.legend()
        
        # Keep axes equal so the gate doesn't look stretched
        all_pts = np.vstack([actual_corners, pred_corners])
        max_range = np.ptp(all_pts, axis=0).max() / 2.0
        mid_x = (all_pts[:,0].max() + all_pts[:,0].min()) * 0.5
        mid_y = (all_pts[:,1].max() + all_pts[:,1].min()) * 0.5
        mid_z = 0 # Z is mostly 0
        ax3d.set_xlim(mid_x - max_range, mid_x + max_range)
        ax3d.set_ylim(mid_y - max_range, mid_y + max_range)
        ax3d.set_zlim(mid_z - max_range, mid_z + max_range)

        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    main()
