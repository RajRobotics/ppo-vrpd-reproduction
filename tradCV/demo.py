"""
PyBullet demo + accuracy test for the traditional CV gate detector.

Sets up the same scene as the ML datagen (gate at origin, drone at random
positions), runs the CV detector on 4-view RGBD, and compares against
ground truth.  Produces both visual samples and aggregate metrics.

Usage:
    python demo.py              # 500 samples, metrics + 5 visual plots
    python demo.py --visual 10  # 500 samples, metrics + 10 visual plots
    python demo.py --samples 2000  # more samples for tighter statistics
"""

import argparse
import random
import os
import sys

import numpy as np
import pybullet as p
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

from gate_detector import GateDetector


# ── Scene parameters (must match datagen) ─────────────────────────────────
GATE_COLOR_RGBA = [0.8, 0.15, 0.15, 1.0]   # dark red in PyBullet (0-1 RGBA)
GATE_COLOR_RGB_255 = [int(c * 255) for c in GATE_COLOR_RGBA[:3]]  # for the detector

CAM_FOV = 90
CAM_NEAR = 0.1
CAM_FAR = 100.0
IMG_W, IMG_H = 256, 256

CAMERA_DIRECTIONS = {
    "left":  [0,  1,  0],
    "front": [1,  0,  0],
    "right": [0, -1,  0],
    "back":  [-1, 0,  0],
}
VIEW_NAMES = list(CAMERA_DIRECTIONS.keys())

# Gate outer corners in the gate's local frame (matches datagen labels)
HALF_W = 0.5
HALF_H = 0.5
LOCAL_CORNERS = np.array([
    [ HALF_W, 0,  HALF_H],   # c1
    [ HALF_W, 0, -HALF_H],   # c2
    [-HALF_W, 0,  HALF_H],   # c3
    [-HALF_W, 0, -HALF_H],   # c4
])


# ── PyBullet helpers ──────────────────────────────────────────────────────
def local_to_world_vec(rot9, local_vec):
    """Rotate a vector from plate-local frame to world frame."""
    x_ax = [rot9[0], rot9[3], rot9[6]]
    y_ax = [rot9[1], rot9[4], rot9[7]]
    z_ax = [rot9[2], rot9[5], rot9[8]]
    vx, vy, vz = local_vec
    return [
        vx*x_ax[0] + vy*y_ax[0] + vz*z_ax[0],
        vx*x_ax[1] + vy*y_ax[1] + vz*z_ax[1],
        vx*x_ax[2] + vy*y_ax[2] + vz*z_ax[2],
    ]


def capture_rgbd(eye, target, up, w, h, near, far):
    """Capture RGB + raw depth buffer from a single viewpoint."""
    vm = p.computeViewMatrix(eye, target, up)
    pm = p.computeProjectionMatrixFOV(fov=CAM_FOV, aspect=w/h,
                                       nearVal=near, farVal=far)
    img = p.getCameraImage(w, h, vm, pm)

    rgba = np.reshape(img[2], (h, w, 4))
    rgb = rgba[:, :, :3].astype(np.uint8)

    depth_buf = np.reshape(img[3], (h, w)).astype(np.float32)

    return rgb, depth_buf, vm


def get_four_views(plate_id):
    """Capture 4 RGBD views from the plate's position."""
    pos, orn = p.getBasePositionAndOrientation(plate_id)
    rot = p.getMatrixFromQuaternion(orn)
    up = local_to_world_vec(rot, [0, 0, 1])

    rgbs, depths, vms = [], [], []
    for name, local_dir in CAMERA_DIRECTIONS.items():
        world_dir = local_to_world_vec(rot, local_dir)
        eye = list(pos)
        tgt = [eye[i] + world_dir[i] for i in range(3)]
        rgb, db, vm = capture_rgbd(eye, tgt, up, IMG_W, IMG_H, CAM_NEAR, CAM_FAR)
        rgbs.append(rgb)
        depths.append(db)
        vms.append(vm)
    return rgbs, depths, vms


def compute_ground_truth(plate_pos, plate_orn, gate_id):
    """Compute ground-truth gate corners in the plate's local frame."""
    gate_pos, gate_orn = p.getBasePositionAndOrientation(gate_id)
    inv_pos, inv_orn = p.invertTransform(plate_pos, plate_orn)

    corners_plate = []
    for corner in LOCAL_CORNERS:
        wc, _ = p.multiplyTransforms(gate_pos, gate_orn,
                                     corner.tolist(), [0, 0, 0, 1])
        lc, _ = p.multiplyTransforms(inv_pos, inv_orn,
                                     list(wc), [0, 0, 0, 1])
        corners_plate.append(lc)
    return np.array(corners_plate)   # (4, 3)


def world_corners_to_plate_frame(corners_world, plate_pos, plate_orn):
    """Transform detected world-frame corners into the plate's local frame."""
    inv_pos, inv_orn = p.invertTransform(plate_pos, plate_orn)
    out = []
    for c in corners_world:
        lc, _ = p.multiplyTransforms(inv_pos, inv_orn,
                                     c.tolist(), [0, 0, 0, 1])
        out.append(lc)
    return np.array(out)


# ── Visualization ─────────────────────────────────────────────────────────
def draw_gate_3d(ax, corners, color, label):
    order = [0, 1, 3, 2, 0]
    ax.plot([corners[i][0] for i in order],
            [corners[i][1] for i in order],
            [corners[i][2] for i in order],
            color=color, label=label, marker='o', markersize=5)


def show_sample(rgbs, masks, actual, predicted, best_view_idx, sample_name):
    """Plot 4 RGB views, the detection mask, and 3D gate comparison."""
    fig = plt.figure(figsize=(16, 8))

    center_err = np.linalg.norm(predicted.mean(0) - actual.mean(0))
    fig.suptitle(f"{sample_name}  |  Center error: {center_err:.4f} m"
                 f"  |  View used: {VIEW_NAMES[best_view_idx]}", fontsize=12)

    # Row 1: RGB views
    for i in range(4):
        ax = fig.add_subplot(2, 5, i + 1)
        ax.imshow(rgbs[i])
        ax.set_title(VIEW_NAMES[i].capitalize(), fontsize=10)
        ax.axis("off")

    # Row 1, col 5: detection mask from the best view
    ax_mask = fig.add_subplot(2, 5, 5)
    ax_mask.imshow(masks[best_view_idx], cmap="gray")
    ax_mask.set_title(f"Mask ({VIEW_NAMES[best_view_idx]})", fontsize=10)
    ax_mask.axis("off")

    # Row 2: 3D comparison
    ax3d = fig.add_subplot(2, 1, 2, projection='3d')
    draw_gate_3d(ax3d, actual, 'blue', 'Ground Truth')
    draw_gate_3d(ax3d, predicted, 'red', 'CV Detected')

    ax3d.set_xlabel('X (m)')
    ax3d.set_ylabel('Y (m)')
    ax3d.set_zlabel('Z (m)')
    ax3d.legend(fontsize=9)

    all_pts = np.vstack([actual, predicted])
    rng = max(np.ptp(all_pts, axis=0).max() / 2, 0.6)
    mid = all_pts.mean(0)
    ax3d.set_xlim(mid[0] - rng, mid[0] + rng)
    ax3d.set_ylim(mid[1] - rng, mid[1] + rng)
    ax3d.set_zlim(mid[2] - rng, mid[2] + rng)

    plt.tight_layout()
    plt.show()


# ── Main ──────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--samples", type=int, default=500,
                        help="Number of random poses to test")
    parser.add_argument("--visual", type=int, default=5,
                        help="How many samples to plot visually")
    args = parser.parse_args()

    # ── Setup PyBullet ────────────────────────────────────────────────
    p.connect(p.DIRECT)
    p.setGravity(0, 0, 0)

    plate_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=[0.3, 0.3, 0.05])
    plate_vis = p.createVisualShape(p.GEOM_BOX, halfExtents=[0.3, 0.3, 0.05],
                                    rgbaColor=[0.3, 0.3, 0.3, 1])
    plate_id = p.createMultiBody(baseMass=0,
                                  baseCollisionShapeIndex=plate_col,
                                  baseVisualShapeIndex=plate_vis,
                                  basePosition=[0, 0, 0])

    gate_obj = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "..", "gate.obj")
    gate_col = p.createCollisionShape(p.GEOM_MESH, fileName=gate_obj)
    gate_vis = p.createVisualShape(p.GEOM_MESH, fileName=gate_obj,
                                   rgbaColor=GATE_COLOR_RGBA)
    gate_id = p.createMultiBody(baseMass=0,
                                 baseCollisionShapeIndex=gate_col,
                                 baseVisualShapeIndex=gate_vis,
                                 basePosition=[0, 0, 0])

    # ── Detector ──────────────────────────────────────────────────────
    detector = GateDetector(
        gate_color_rgb=tuple(GATE_COLOR_RGB_255),
        fov_deg=CAM_FOV,
        near=CAM_NEAR,
        far=CAM_FAR,
    )

    # ── Run tests ─────────────────────────────────────────────────────
    corner_errors = []
    center_errors = []
    failures = 0
    visual_indices = set(random.sample(range(args.samples),
                                       min(args.visual, args.samples)))

    print(f"Running {args.samples} random poses…\n")

    for i in range(args.samples):
        # Random plate pose (same range as datagen)
        rx = random.uniform(-4, 4)
        ry = random.uniform(-2.5, 2.5)
        plate_pos = [rx, ry, 0]
        yaw = random.uniform(-0.3, 0.3)
        plate_orn = p.getQuaternionFromEuler([0, 0, yaw])

        p.resetBasePositionAndOrientation(plate_id, plate_pos, plate_orn)
        p.stepSimulation()

        # Capture views
        rgbs, depths, vms = get_four_views(plate_id)

        # Detect
        corners_world, best_idx, masks = detector.detect_multi_view(
            rgbs, depths, vms, IMG_W, IMG_H
        )

        # Ground truth
        gt_plate = compute_ground_truth(plate_pos, plate_orn, gate_id)

        if corners_world is None:
            failures += 1
            if i in visual_indices:
                print(f"  [sample {i}] FAILED — no gate detected")
            continue

        # Transform detected corners to plate frame for comparison
        det_plate = world_corners_to_plate_frame(corners_world, plate_pos, plate_orn)

        # Metrics
        cdist = np.linalg.norm(det_plate - gt_plate, axis=1)   # (4,)
        corner_errors.append(cdist)

        center_err = np.linalg.norm(det_plate.mean(0) - gt_plate.mean(0))
        center_errors.append(center_err)

        # Visual
        if i in visual_indices:
            show_sample(rgbs, masks, gt_plate, det_plate, best_idx,
                        f"Sample {i}  (plate [{rx:.1f}, {ry:.1f}], yaw={yaw:.2f})")

        if (i + 1) % 100 == 0:
            print(f"  [{i+1}/{args.samples}]  detected so far: {len(center_errors)},  "
                  f"failures: {failures}")

    # ── Report ────────────────────────────────────────────────────────
    if not center_errors:
        print("\nAll samples failed!")
        return

    corner_errors = np.concatenate([e.reshape(1, -1) for e in corner_errors], axis=0)
    center_errors = np.array(center_errors)

    print("\n" + "="*60)
    print("  🎯 TRADITIONAL CV: TEST METRICS")
    print("="*60)
    print(f"  Samples tested:  {args.samples}")
    print(f"  Detected:        {len(center_errors)}  ({100*len(center_errors)/args.samples:.1f}%)")
    print(f"  Failed:          {failures}  ({100*failures/args.samples:.1f}%)")

    print(f"\n  1. GATE CENTER MISMATCH")
    print(f"     Mean:   {center_errors.mean():.4f} m")
    print(f"     Median: {np.median(center_errors):.4f} m")
    print(f"     P90:    {np.percentile(center_errors, 90):.4f} m")

    print(f"\n  2. CORNER MISMATCH")
    print(f"     Mean:   {corner_errors.mean():.4f} m")
    print(f"     Median: {np.median(corner_errors):.4f} m")
    print(f"     P90:    {np.percentile(corner_errors, 90):.4f} m")

    print("\n  " + "-"*56)
    print("  📊 Comparison with ML Attempt 1:")
    print("     ML Center Error:  0.797 m (mean), 1.633 m (P90)")
    print("     ML Corner Error:  0.804 m (mean), 1.588 m (P90)")
    print("     Gate size: 1.0 m × 1.0 m")
    print("="*60)


if __name__ == "__main__":
    main()
