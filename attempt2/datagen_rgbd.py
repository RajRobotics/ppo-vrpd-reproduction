"""
RGBD Data Generation for Gate Detection (Attempt 2)
====================================================
Captures 4-view RGB + Depth images from PyBullet simulator.
Each sample saves 4 RGB images + 4 depth images as separate PNGs.

Changes from attempt1:
  - Captures RGBD (4 channels) instead of depth-only (1 channel)
  - Saves RGB as _rgb.png and depth as _depth.png separately
  - 5000 total samples (vs 3000)
  - Headless by default (USE_GUI = False) for speed
  - Reduced spawn range for better gate visibility
"""

import pybullet as p
import numpy as np
import math, os, csv, random
from PIL import Image

NUM_SAMPLES = 5000
USE_GUI = False  # Headless for speed — set True only to debug visuals

p.connect(p.GUI if USE_GUI else p.DIRECT)
p.setGravity(0, 0, 0)

# --- Plate (the drone) ---
plate_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.3, 0.3, 0.05])
plate_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.3, 0.3, 0.05], rgbaColor=[0.3,0.3,0.3,1])
plate_id = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=plate_col,
                              baseVisualShapeIndex=plate_vis, basePosition=[0,0,0])

# --- Gate (fixed at origin, facing world +Y) ---
gate_obj_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gate.obj")
gate_fix_orn = p.getQuaternionFromEuler([0, 0, 0])
gate_col = p.createCollisionShape(p.GEOM_MESH, fileName=gate_obj_path)
gate_vis = p.createVisualShape(p.GEOM_MESH, fileName=gate_obj_path)
gate_id = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=gate_col,
                             baseVisualShapeIndex=gate_vis, basePosition=[0,0,0],
                             baseOrientation=gate_fix_orn)

# --- Output folders ---
os.makedirs("dataset/images", exist_ok=True)

camera_directions = {
    "left":  [0, 1, 0],
    "front": [1, 0, 0],
    "right": [0, -1, 0],
    "back":  [-1, 0, 0],
}
VIEW_NAMES = list(camera_directions.keys())

CSV_HEADER = [
    "image_left_rgb", "image_left_depth",
    "image_front_rgb", "image_front_depth",
    "image_right_rgb", "image_right_depth",
    "image_back_rgb", "image_back_depth",
    "c1_x","c1_y","c1_z","c2_x","c2_y","c2_z",
    "c3_x","c3_y","c3_z","c4_x","c4_y","c4_z",
]
all_rows = []

# --- Gate corners in the gate's own local frame ---
half_width = 0.5
half_height = 0.5
local_corners = [
    [ half_width, 0,  half_height],   # top-left
    [ half_width, 0, -half_height],   # bottom-left
    [-half_width, 0,  half_height],   # top-right
    [-half_width, 0, -half_height],   # bottom-right
]

def local_to_world_vec(rot, local_vec):
    x_axis = [rot[0], rot[3], rot[6]]
    y_axis = [rot[1], rot[4], rot[7]]
    z_axis = [rot[2], rot[5], rot[8]]
    vx, vy, vz = local_vec
    return [
        vx*x_axis[0] + vy*y_axis[0] + vz*z_axis[0],
        vx*x_axis[1] + vy*y_axis[1] + vz*z_axis[1],
        vx*x_axis[2] + vy*y_axis[2] + vz*z_axis[2],
    ]

def capture_rgbd(eye_pos, target_pos, up_vec, width, height, near=0.1, far=100.0):
    """Capture both RGB and depth from a single camera viewpoint."""
    view_matrix = p.computeViewMatrix(eye_pos, target_pos, up_vec)
    proj_matrix = p.computeProjectionMatrixFOV(fov=90, aspect=width/height, nearVal=near, farVal=far)

    img = p.getCameraImage(width, height, view_matrix, proj_matrix)

    # RGB: img[2] is the RGBA pixel array
    rgba = np.reshape(img[2], (height, width, 4))
    rgb = rgba[:, :, :3].astype(np.uint8)  # drop alpha, keep RGB

    # Depth: img[3] is the depth buffer
    depth_buffer = np.reshape(img[3], (height, width))
    real_depth = far * near / (far - (far - near) * depth_buffer)
    depth_normalized = np.clip(real_depth / far, 0, 1)

    return rgb, depth_normalized

def get_four_rgbd_images(plate_id, width=256, height=256):
    """Returns dicts {view_name: rgb_array} and {view_name: depth_array}."""
    plate_pos, plate_orn = p.getBasePositionAndOrientation(plate_id)
    rot = p.getMatrixFromQuaternion(plate_orn)
    up_vec = local_to_world_vec(rot, [0, 0, 1])

    rgb_images = {}
    depth_images = {}
    for name, local_dir in camera_directions.items():
        world_dir = local_to_world_vec(rot, local_dir)
        eye_pos = plate_pos
        target_pos = [eye_pos[i] + world_dir[i] for i in range(3)]

        rgb, depth = capture_rgbd(eye_pos, target_pos, up_vec, width, height)
        rgb_images[name] = rgb
        depth_images[name] = depth

    return rgb_images, depth_images


for i in range(NUM_SAMPLES):
    # Random plate position: reduced range for better gate visibility
    rand_x = random.uniform(-4, 4)
    rand_y = random.uniform(-2.5, 2.5)
    rand_pos = [rand_x, rand_y, 0]

    # Random plate yaw
    rand_yaw = random.uniform(-0.3, 0.3)
    rand_orn = p.getQuaternionFromEuler([0, 0, rand_yaw])

    # Teleport plate
    p.resetBasePositionAndOrientation(plate_id, rand_pos, rand_orn)
    p.stepSimulation()

    rgb_images, depth_images = get_four_rgbd_images(plate_id, width=256, height=256)

    # Save each view's RGB and depth as separate PNGs
    image_names = {}
    for name in VIEW_NAMES:
        rgb_fname = f"img_{i:05d}_{name}_rgb.png"
        depth_fname = f"img_{i:05d}_{name}_depth.png"
        image_names[f"{name}_rgb"] = rgb_fname
        image_names[f"{name}_depth"] = depth_fname

        Image.fromarray(rgb_images[name]).save(f"dataset/images/{rgb_fname}")

        depth_uint8 = (depth_images[name] * 255).astype(np.uint8)
        Image.fromarray(depth_uint8, mode="L").save(f"dataset/images/{depth_fname}")

    # Compute gate corners relative to plate
    gate_pos, gate_orn = p.getBasePositionAndOrientation(gate_id)
    inv_pos, inv_orn = p.invertTransform(rand_pos, rand_orn)

    row = []
    for name in VIEW_NAMES:
        row.append(image_names[f"{name}_rgb"])
        row.append(image_names[f"{name}_depth"])

    for corner in local_corners:
        world_corner, _ = p.multiplyTransforms(gate_pos, gate_orn, corner, [0,0,0,1])
        local_to_plate, _ = p.multiplyTransforms(inv_pos, inv_orn, world_corner, [0,0,0,1])
        row.extend(local_to_plate)

    all_rows.append(row)

    if (i + 1) % 100 == 0 or i == NUM_SAMPLES - 1:
        print(f"[{i+1}/{NUM_SAMPLES}] saved img_{i:05d}_*  | "
              f"plate pos={[round(v,2) for v in rand_pos]} yaw={rand_yaw:.2f}")

# --- Split into train/val/test (80/10/10) ---
random.shuffle(all_rows)

n = len(all_rows)
n_train = int(0.8 * n)
n_val = int(0.1 * n)
splits = {
    "train": all_rows[:n_train],
    "val":   all_rows[n_train:n_train + n_val],
    "test":  all_rows[n_train + n_val:],
}

for split_name, rows in splits.items():
    with open(f"dataset/{split_name}_labels.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(CSV_HEADER)
        writer.writerows(rows)
    print(f"{split_name}: {len(rows)} samples -> dataset/{split_name}_labels.csv")

print(f"\nDone. {n} samples ({n*8} images) saved in ./dataset/")
print(f"  Train: {n_train} | Val: {n_val} | Test: {n - n_train - n_val}")
