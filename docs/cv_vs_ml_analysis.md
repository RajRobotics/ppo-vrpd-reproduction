# Gate Detection: Traditional CV vs. Deep Learning

## Overview

This document compares two approaches for detecting a drone racing gate's 3D corner coordinates from onboard camera images:

1. **Traditional CV** — Color segmentation + depth back-projection (zero training)
2. **ML Attempt 1** — CNN + Transformer trained on 3,000 depth-only samples

Both approaches use the same simulation setup: a drone (plate) with 4 cameras (left, front, right, back) at 90° FOV each, detecting a 1m × 1m gate placed at the world origin.

---

## Results Summary

| Metric | Traditional CV | ML (CNN+Transformer) | Improvement |
|--------|---------------|---------------------|-------------|
| **Center Error (Mean)** | **0.163 m** | 0.797 m | **4.9× better** |
| **Center Error (Median)** | **0.107 m** | 0.660 m | **6.2× better** |
| **Center Error (P90)** | **0.405 m** | 1.633 m | **4.0× better** |
| **Corner Error (Mean)** | **0.190 m** | 0.804 m | **4.2× better** |
| **Corner Error (Median)** | **0.100 m** | 0.683 m | **6.8× better** |
| **Corner Error (P90)** | **0.541 m** | 1.588 m | **2.9× better** |
| Detection Rate | 99.6% (498/500) | 100%* | — |
| Training Data Needed | **0** | 2,400 samples | — |
| Training Time | **None** | ~30 min (GPU) | — |
| Inference Time (per frame) | **< 5 ms** (CPU) | ~50 ms (GPU) | **~10× faster** |

> **Note:** ML always produces an output (it regresses coordinates regardless of input), but its predictions can be wildly wrong. The CV approach explicitly reports when it cannot find the gate — a safer behavior for a real drone.

---

## How the Traditional CV Algorithm Works

### Pipeline Overview

```mermaid
flowchart LR
    A["RGB Image\n(256x256x3)"] --> B["HSV Color\nThreshold"]
    B --> C["Binary Mask\n(gate pixels)"]
    C --> D["Contour\nDetection"]
    D --> E["Convex Hull\n4 Corners"]
    E --> F["Depth Lookup\n(median patch)"]
    G["Depth Buffer\n(256x256)"] --> F
    F --> H["Back-project\n(u,v,d) to 3D"]
    H --> I["Camera to World\nTransform"]
    I --> J["Sort Corners\n(match labels)"]
    J --> K["4 x xyz\nin world frame"]
```

### Step 1: Color Segmentation

The gate is rendered in a known color (dark red, RGB approximately `[200, 38, 38]`). We convert the RGB image to HSV and threshold on the gate's hue range.

```python
bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
mask = cv2.inRange(hsv, lower_bound, upper_bound)
```

HSV is used instead of RGB because it separates color (hue) from brightness (value), making the threshold robust to PyBullet's lighting/shading variations.

A morphological close + open cleans up small holes and noise artifacts.

> **Tip:** Red wraps around H=0 in OpenCV's HSV (range 0-179). The detector handles this by using two threshold ranges when needed: `[0, H+tol]` and `[180-tol, 179]`.

### Step 2: Find 4 Corners in Pixel Space

From the binary mask:

1. **Find contours** using `cv2.findContours(mask, RETR_EXTERNAL, ...)` — only the outer boundary (ignoring the gate's inner opening)
2. **Select the largest** contour by area (filters out tiny noise blobs)
3. **Compute convex hull** — guarantees a convex polygon even if the contour has small irregularities
4. **Simplify to 4 vertices** using `cv2.approxPolyDP(hull, epsilon, closed=True)` with progressively larger epsilon until exactly 4 corners are found

The result is 4 pixel coordinates `(u1, v1), ..., (u4, v4)` representing the gate's outer corners in the image.

### Step 3: Depth Lookup

For each corner pixel `(u, v)`, we look up the depth value from PyBullet's depth buffer. To handle edge artifacts (anti-aliasing, subpixel misalignment), we sample a 7x7 patch around the corner and take the **median** of non-background values:

```python
patch = real_depth[v-3:v+4, u-3:u+4]
valid = patch[patch < far * 0.95]     # exclude background (far plane)
corner_depth = median(valid)
```

The raw depth buffer is converted from PyBullet's [0, 1] range to real meters:

```
d_real = (far * near) / (far - (far - near) * d_buffer)
```

### Step 4: Back-Projection to 3D (Camera Frame)

Given a pixel `(u, v)` at depth `d` meters, we compute the 3D point in the camera's coordinate frame using the inverse of the perspective projection.

For a camera with vertical FOV = 90 degrees and aspect ratio = 1:

```
f = 1 / tan(FOV/2) = 1 / tan(45 deg) = 1.0
```

The back-projection (pixel to camera-frame 3D point):

```
x_ndc = 2*u/W - 1          y_ndc = 1 - 2*v/H

x_cam = x_ndc * d / (f/aspect)
y_cam = y_ndc * d / f
z_cam = -d
```

Camera frame follows OpenGL convention: X right, Y up, Z pointing backward (objects in front have negative Z).

### Step 5: Camera Frame to World Frame

PyBullet's `computeViewMatrix()` returns a 4x4 matrix `V` (column-major) that transforms world coordinates to camera coordinates. We invert it:

```
p_world = V_inverse @ [x_cam, y_cam, z_cam, 1]
```

### Step 6: Multi-View Selection

The algorithm runs independently on all 4 camera views. If multiple views detect all 4 corners, we pick the view where the gate appears **largest** (most pixels = closest/most head-on), because larger appearance means more reliable depth values and corner localization.

### Step 7: Corner Sorting

The 4 detected corners are sorted to match the label ordering used in training data:

| Label | Position in gate frame |
|-------|----------------------|
| c1 | High X, High Z (top) |
| c2 | High X, Low Z (bottom) |
| c3 | Low X, High Z (top) |
| c4 | Low X, Low Z (bottom) |

Sorting: split by Z (above/below median = top/bottom pair), then within each pair split by X (larger X first).

---

## Error Analysis

### Where the CV Approach Excels

The **median** errors are extremely good:
- **Center: 0.107 m** — the drone's aim is off by ~10 cm, well within the 0.5 m clearance of the 1m gate
- **Corner: 0.100 m** — the gate shape is reconstructed almost perfectly

These represent the typical case where the gate is clearly visible in at least one camera.

### Where Errors Come From

The **mean** and **P90** are higher than the median, indicating a heavy right tail. The main error sources:

| Error Source | Impact | When It Happens |
|-------------|--------|-----------------|
| **Gate at image edge** | High | Drone far from gate; gate only occupies a few pixels at the edge of one camera view |
| **Depth edge artifacts** | Medium | The depth at the exact corner pixel may belong to the background, not the gate frame |
| **Contour approximation** | Low | `approxPolyDP` may pick a point slightly off from the true geometric corner |
| **Detection failure** (0.4%) | — | Gate too small (< 50 pixels) or split across two cameras with neither seeing all 4 corners |

### The 2 Failed Samples

Out of 500 samples, 2 failed entirely (0.4%). This happens when the drone is at the extreme edge of the spawn range AND has yaw that puts the gate exactly between two camera frustums, so no single camera sees all 4 corners. This is a solvable problem — see "Potential Improvements" below.

---

## Why ML Struggled

The ML model (CNN + Transformer) had several fundamental disadvantages for this specific task:

1. **Depth-only input** — The gate and background objects at the same distance produce identical depth pixels. The model had no color/texture signal to separate the gate from the environment.

2. **Insufficient data** — 2,400 training samples for a 1.5M-parameter model (625:1 ratio) caused severe overfitting: `train_mse` dropped from 0.27 to 0.20 while `val_mse` exploded from 0.82 to 4.00.

3. **No geometric priors** — The ML model must *learn* perspective geometry and depth-to-3D conversion from data, while the CV approach *knows* it analytically.

4. **Unbounded regression** — Raw XYZ labels spanning +/-5.5 meters meant the MSE loss was dominated by distant-gate samples.

---

## When To Use Each Approach

| Scenario | Best Choice | Why |
|----------|------------|-----|
| **Simulation, known gate color, no clutter** | Traditional CV | Near-perfect accuracy, zero training, fastest inference |
| **Real world, known gate color, mild clutter** | Traditional CV + filtering | Color segmentation still works; add contour shape validation to reject false positives |
| **Real world, unknown/varying gate appearance** | ML (with pretrained backbone + RGBD) | Can learn arbitrary visual features; needs large dataset |
| **Real world, heavy occlusion/clutter** | ML with object detection head (e.g., YOLOv8 + depth) | Robust to partial visibility; handles multiple objects |

---

## Potential Improvements to the CV Approach

1. **Multi-view merging**: When no single camera sees all 4 corners, detect partial corners from adjacent cameras and merge them in 3D. This would eliminate the 0.4% failure rate.

2. **Sub-pixel corner refinement**: Use `cv2.cornerSubPix()` on the detected corners for sub-pixel accuracy, reducing the median error further.

3. **Depth averaging**: Instead of using depth at corner pixels only, use ALL gate pixels to fit a 3D plane, then intersect the plane with the known gate dimensions. This would be more robust to depth noise at edges.

4. **Adaptive color thresholding**: Instead of a fixed HSV range, compute the threshold adaptively based on the histogram of non-background pixels. Useful if lighting conditions vary.

---

## File Reference

| File | Description |
|------|-------------|
| [gate_detector.py](file:///f:/Workspace/Working/360drone/ppo-vrpd-reproduction/tradCV/gate_detector.py) | Core detection module (color segmentation, contour, depth back-projection) |
| [demo.py](file:///f:/Workspace/Working/360drone/ppo-vrpd-reproduction/tradCV/demo.py) | PyBullet test harness: 500 random poses, metrics + visual plots |
| [gate_cnn_transformer_model.py](file:///f:/Workspace/Working/360drone/ppo-vrpd-reproduction/gate_cnn_transformer_model.py) | ML model (Attempt 1): CNN + Transformer, depth-only |
| [gate.obj](file:///f:/Workspace/Working/360drone/ppo-vrpd-reproduction/gate.obj) | Gate mesh: inner frame +/-0.3m, outer frame +/-0.5m, thickness 0.1m |
