import pybullet as p
import numpy as np
import math, os, csv, random
from PIL import Image

# --- How many plate poses to simulate ---
# 100 samples (400 images) is far too small to train a ~1.5M-parameter
# CNN+transformer from scratch -- it will just memorize. A few thousand poses
# is a more reasonable starting point; see the accompanying message for the
# train/val/test breakdown and reasoning.
NUM_SAMPLES = 3000

# GUI rendering is slow for bulk generation (it draws every frame to screen).
# Flip this to False once you've confirmed corner alignment with
# gate_corner_check.py, to render headlessly via p.DIRECT and go much faster.
USE_GUI = True

p.connect(p.GUI if USE_GUI else p.DIRECT)
p.setGravity(0, 0, 0)

# --- Plate ---
plate_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.3, 0.3, 0.05])
plate_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.3, 0.3, 0.05], rgbaColor=[0.3,0.3,0.3,1])
plate_id = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=plate_col,
                              baseVisualShapeIndex=plate_vis, basePosition=[0,0,0])

# --- Gate (fixed, facing world +Y) ---
# The mesh's native facing/normal axis is local Y (confirmed via
# gate_corner_check.py), so no extra Z-rotation is needed to face it along
# world Y. If you want it to face a different world direction instead, rotate
# about Z here and re-verify with gate_corner_check.py first.
gate_fix_orn = p.getQuaternionFromEuler([0, 0, 0])
gate_col = p.createCollisionShape(p.GEOM_MESH, fileName="gate.obj")
gate_vis = p.createVisualShape(p.GEOM_MESH, fileName="gate.obj")
gate_id = p.createMultiBody(baseMass=0, baseCollisionShapeIndex=gate_col,
                             baseVisualShapeIndex=gate_vis, basePosition=[0,0,0],
                             baseOrientation=gate_fix_orn)

# --- Output folders ---
os.makedirs("dataset/images", exist_ok=True)   # os.makedirs creates the folder if missing; exist_ok=True avoids error if it already exists

# Fixed, deterministic view order. This ordering is what the model code
# (gate_cnn_transformer_model.py) assumes when it builds the 4-token sequence
# and its per-view positional embeddings, so don't reorder this dict without
# updating the model side too.
camera_directions = {
    "left":  [0, 1, 0],
    "front": [1, 0, 0],
    "right": [0, -1, 0],
    "back":  [-1, 0, 0],
}
VIEW_NAMES = list(camera_directions.keys())

# --- Header used for all 3 split CSVs written at the end ---
CSV_HEADER = ["image_left", "image_front", "image_right", "image_back",
              "c1_x","c1_y","c1_z","c2_x","c2_y","c2_z",
              "c3_x","c3_y","c3_z","c4_x","c4_y","c4_z"]
all_rows = []  # collected in memory, then shuffled + split into train/val/test

# --- Gate's 4 corners, in the gate's own local frame ---
# Vertical frame whose opening faces local Y: corners vary in width (X) and
# height (Z), local Y = 0. If your gate isn't square, set half_width/
# half_height separately.
half_width = 0.5
half_height = 0.5
local_corners = [
    [ half_width, 0,  half_height],   # top-left
    [ half_width, 0, -half_height],   # bottom-left
    [-half_width, 0,  half_height],   # top-right
    [-half_width, 0, -half_height],   # bottom-right
]

def local_to_world_vec(rot, local_vec):
    # rot is the flat 9-element rotation matrix from getMatrixFromQuaternion
    x_axis = [rot[0], rot[3], rot[6]]   # plate's local +X, in world coords
    y_axis = [rot[1], rot[4], rot[7]]   # plate's local +Y, in world coords
    z_axis = [rot[2], rot[5], rot[8]]   # plate's local +Z, in world coords

    vx, vy, vz = local_vec
    world_vec = [
        vx*x_axis[0] + vy*y_axis[0] + vz*z_axis[0],
        vx*x_axis[1] + vy*y_axis[1] + vz*z_axis[1],
        vx*x_axis[2] + vy*y_axis[2] + vz*z_axis[2],
    ]
    return world_vec

def capture_depth(eye_pos, target_pos, up_vec, width, height, near=0.1, far=100.0):
    view_matrix = p.computeViewMatrix(eye_pos, target_pos, up_vec)
    proj_matrix = p.computeProjectionMatrixFOV(fov=90, aspect=width/height, nearVal=near, farVal=far)

    img = p.getCameraImage(width, height, view_matrix, proj_matrix)
    depth_buffer = np.reshape(img[3], (height, width))
    real_depth = far * near / (far - (far - near) * depth_buffer)
    depth_normalized = np.clip(real_depth / far, 0, 1)
    return depth_normalized

def get_four_depth_images(plate_id, width=1024, height=1024):
    """
    Returns a dict {view_name: depth_image} instead of one stitched panorama.
    Note: default resolution dropped from 1024 to 224 here, since each image
    now feeds its own CNN branch independently (1024 was only useful for the
    stitched wide-panorama layout). Bump it back up if your CNN wants more detail.
    """
    plate_pos, plate_orn = p.getBasePositionAndOrientation(plate_id)
    rot = p.getMatrixFromQuaternion(plate_orn)
    up_vec = local_to_world_vec(rot, [0, 0, 1])

    depth_images = {}
    for name, local_dir in camera_directions.items():
        world_dir = local_to_world_vec(rot, local_dir)
        # All 4 cameras share the same optical center (plate's own position),
        # avoiding parallax/occlusion mismatches between neighboring views.
        eye_pos = plate_pos
        target_pos = [eye_pos[i] + world_dir[i] for i in range(3)]

        depth_img = capture_depth(eye_pos, target_pos, up_vec, width, height)
        depth_images[name] = depth_img

    return depth_images

for i in range(NUM_SAMPLES):
    # 1. Random plate position: x in [-5,5], y in [-3,3], z fixed at 0 for now
    rand_x = random.uniform(-5, 5)
    rand_y = random.uniform(-3, 3)
    rand_pos = [rand_x, rand_y, 0]

    # 2. Random plate orientation: small random yaw so the gate mostly stays visible
    rand_yaw = random.uniform(-0.3, 0.3)   # ~ -17 to +17 degrees, in radians
    rand_orn = p.getQuaternionFromEuler([0, 0, rand_yaw])

    # 3. Teleport the plate to this new pose
    p.resetBasePositionAndOrientation(plate_id, rand_pos, rand_orn)
    p.stepSimulation()

    depth_images = get_four_depth_images(plate_id, width=512, height=512)

    # 4/5. Save each view as its own file: img_0000_left.png, img_0000_front.png, ...
    image_names = {}
    for name in VIEW_NAMES:
        fname = f"img_{i:04d}_{name}.png"
        image_names[name] = fname
        depth_uint8 = (depth_images[name] * 255).astype(np.uint8)
        Image.fromarray(depth_uint8, mode="L").save(f"dataset/images/{fname}")

    # 6. Compute gate corners relative to plate (the labels) -- unchanged logic,
    # since labels come from simulator ground truth, not from the images.
    gate_pos, gate_orn = p.getBasePositionAndOrientation(gate_id)
    inv_pos, inv_orn = p.invertTransform(rand_pos, rand_orn)

    row = [image_names["left"], image_names["front"], image_names["right"], image_names["back"]]
    for corner in local_corners:
        world_corner, _ = p.multiplyTransforms(gate_pos, gate_orn, corner, [0,0,0,1])
        local_to_plate, _ = p.multiplyTransforms(inv_pos, inv_orn, world_corner, [0,0,0,1])
        row.extend(local_to_plate)

    all_rows.append(row)

    if (i + 1) % 50 == 0 or i == NUM_SAMPLES - 1:
        print(f"[{i+1}/{NUM_SAMPLES}] saved {i:04d}_{{left,front,right,back}}.png | "
              f"plate pos={[round(v,2) for v in rand_pos]} yaw={rand_yaw:.2f}")

# --- Split into train/val/test and write 3 separate CSVs ---
# All samples share the same dataset/images/ pool; only which rows go in
# which CSV differs. 80/10/10 is a standard default: val is used during
# training to watch for overfitting and pick the best checkpoint, test is
# held out completely and only touched once, at the very end, to report a
# final unbiased number.
random.shuffle(all_rows)   # each row is an independent plate pose, so a plain
                            # random shuffle + split is enough (no grouping needed)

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

print(f"Done. {n} samples ({n*4} images) saved in ./dataset/")
