"""
Traditional Computer Vision gate detector.

Uses color segmentation + depth back-projection to find
the gate's 3D corner coordinates. No ML, no training data.

Algorithm:
  1. Color-threshold the RGB image in HSV space → binary mask
  2. Find the largest external contour → convex hull → 4-corner polygon
  3. For each corner pixel, look up depth (median in small neighborhood)
  4. Back-project (u, v, depth) → 3D point in camera frame (OpenGL convention)
  5. Transform camera frame → world frame using inverse of the view matrix
  6. Sort the 4 corners to match the label ordering
"""

import cv2
import numpy as np


class GateDetector:
    """
    Detects a colored gate in RGB+depth images and returns its 3D corners.

    Designed for PyBullet simulation where the gate has a known, distinct color
    and the scene is free of clutter.
    """

    def __init__(self, gate_color_rgb=(200, 50, 50), fov_deg=90,
                 near=0.1, far=100.0, hue_tol=20, sat_min=40, val_min=40):
        """
        Args:
            gate_color_rgb: expected gate color as (R, G, B) in 0-255
            fov_deg: camera vertical field of view (degrees)
            near, far: depth clipping planes (meters)
            hue_tol: HSV hue tolerance (±) for color thresholding
            sat_min, val_min: minimum saturation/value to filter dark/gray pixels
        """
        self.fov_deg = fov_deg
        self.near = near
        self.far = far

        # Convert the target color to HSV to build the threshold range
        bgr = np.array([[list(reversed(gate_color_rgb))]], dtype=np.uint8)
        hsv_center = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[0][0]
        h = int(hsv_center[0])

        # Red wraps around 0 in OpenCV HSV (H range 0-179)
        if h - hue_tol < 0 or h + hue_tol > 179:
            # Need two ranges for red hue wrap-around
            self.hsv_ranges = [
                (np.array([0, sat_min, val_min]),
                 np.array([min(179, h + hue_tol), 255, 255])),
                (np.array([max(0, 180 + h - hue_tol), sat_min, val_min]),
                 np.array([179, 255, 255])),
            ]
        else:
            self.hsv_ranges = [
                (np.array([h - hue_tol, sat_min, val_min]),
                 np.array([h + hue_tol, 255, 255])),
            ]

    # ------------------------------------------------------------------
    # Step 1: Color segmentation
    # ------------------------------------------------------------------
    def segment_gate(self, rgb):
        """Threshold RGB image by gate color → binary mask (uint8, 0 or 255)."""
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)

        mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
        for lo, hi in self.hsv_ranges:
            mask |= cv2.inRange(hsv, lo, hi)

        # Clean up small holes / noise
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        return mask

    # ------------------------------------------------------------------
    # Step 2: Find 4 corner pixels from the mask
    # ------------------------------------------------------------------
    def find_corners_2d(self, mask, min_area=50):
        """
        Extract 4 outer-corner pixel coordinates from a binary gate mask.
        Returns (4, 2) float32 array of (u, v) or None if not found.
        """
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < min_area:
            return None

        hull = cv2.convexHull(largest)

        # Try progressively larger epsilon until we get exactly 4 vertices
        peri = cv2.arcLength(hull, True)
        for eps_frac in np.arange(0.005, 0.20, 0.005):
            approx = cv2.approxPolyDP(hull, eps_frac * peri, True)
            if len(approx) == 4:
                return approx.reshape(4, 2).astype(np.float32)

        return None  # couldn't simplify to 4 corners

    # ------------------------------------------------------------------
    # Step 3-4: Depth lookup + back-projection to camera frame
    # ------------------------------------------------------------------
    def depth_buffer_to_meters(self, depth_buffer):
        """Convert PyBullet's [0,1] depth buffer to real depth in meters."""
        return self.far * self.near / (self.far - (self.far - self.near) * depth_buffer)

    def backproject_pixel(self, u, v, depth_m, width, height):
        """
        Back-project pixel (u, v) with known depth to a 3D point in camera frame.

        Camera convention (OpenGL): X right, Y up, Z pointing backward.
        Objects in front have negative Z.
        """
        fov_rad = np.radians(self.fov_deg)
        f = 1.0 / np.tan(fov_rad / 2.0)    # focal length in NDC units
        aspect = width / height

        x_ndc = 2.0 * u / width - 1.0       # [-1, +1]
        y_ndc = 1.0 - 2.0 * v / height      # [-1, +1], flipped Y

        x_cam = x_ndc * depth_m / (f / aspect)
        y_cam = y_ndc * depth_m / f
        z_cam = -depth_m                     # negative = in front of camera

        return np.array([x_cam, y_cam, z_cam])

    def sample_depth_at(self, real_depth, u, v, width, height, radius=3):
        """
        Get robust depth at pixel (u,v) by taking the median of a small
        neighborhood, ignoring far-plane (background) values.
        """
        ui, vi = int(round(u)), int(round(v))
        u0 = max(0, ui - radius)
        u1 = min(width, ui + radius + 1)
        v0 = max(0, vi - radius)
        v1 = min(height, vi + radius + 1)

        patch = real_depth[v0:v1, u0:u1]
        valid = patch[patch < self.far * 0.95]
        if len(valid) == 0:
            return None
        return float(np.median(valid))

    # ------------------------------------------------------------------
    # Step 5: Camera frame → world frame
    # ------------------------------------------------------------------
    @staticmethod
    def view_matrix_to_numpy(view_matrix_flat):
        """Convert PyBullet's 16-element column-major view matrix to 4×4 row-major."""
        return np.array(view_matrix_flat, dtype=np.float64).reshape(4, 4).T

    def camera_to_world(self, cam_point, view_matrix_flat):
        """Transform a 3D point from camera frame to world frame."""
        V = self.view_matrix_to_numpy(view_matrix_flat)
        V_inv = np.linalg.inv(V)
        homo = np.array([cam_point[0], cam_point[1], cam_point[2], 1.0])
        world = V_inv @ homo
        return world[:3]

    # ------------------------------------------------------------------
    # Step 6: Sort corners to match label ordering
    # ------------------------------------------------------------------
    @staticmethod
    def sort_corners(corners_3d):
        """
        Sort 4 world-frame corners to match the datagen label ordering:
          c1: high X, high Z    c2: high X, low Z
          c3: low  X, high Z   c4: low  X, low Z
        """
        z_median = np.median(corners_3d[:, 2])
        top_mask = corners_3d[:, 2] >= z_median
        bottom_mask = ~top_mask

        top = corners_3d[top_mask]
        bottom = corners_3d[bottom_mask]

        if len(top) != 2 or len(bottom) != 2:
            return corners_3d  # can't sort reliably, return as-is

        c1 = top[np.argmax(top[:, 0])]
        c3 = top[np.argmin(top[:, 0])]
        c2 = bottom[np.argmax(bottom[:, 0])]
        c4 = bottom[np.argmin(bottom[:, 0])]

        return np.array([c1, c2, c3, c4])

    # ------------------------------------------------------------------
    # Full single-view pipeline
    # ------------------------------------------------------------------
    def detect_single_view(self, rgb, depth_buffer, view_matrix_flat, width, height):
        """
        Run the full detection pipeline on one camera image.

        Args:
            rgb:               (H, W, 3) uint8 RGB image
            depth_buffer:      (H, W) float32 PyBullet depth buffer [0, 1]
            view_matrix_flat:  16-element tuple from PyBullet
            width, height:     image dimensions

        Returns:
            (4, 3) ndarray of corner positions in world frame, or None
        """
        mask = self.segment_gate(rgb)
        corners_2d = self.find_corners_2d(mask)
        if corners_2d is None:
            return None, mask

        real_depth = self.depth_buffer_to_meters(depth_buffer)

        corners_3d = []
        for (u, v) in corners_2d:
            d = self.sample_depth_at(real_depth, u, v, width, height)
            if d is None:
                return None, mask
            cam_pt = self.backproject_pixel(u, v, d, width, height)
            world_pt = self.camera_to_world(cam_pt, view_matrix_flat)
            corners_3d.append(world_pt)

        return np.array(corners_3d), mask

    # ------------------------------------------------------------------
    # Multi-view pipeline: detect across all 4 cameras, pick best
    # ------------------------------------------------------------------
    def detect_multi_view(self, rgb_list, depth_list, view_matrix_list, width, height):
        """
        Run detection on all 4 camera views. Returns corners from the view
        where the gate appears largest (most reliable depth).

        Args:
            rgb_list:          list of 4 × (H, W, 3) uint8 arrays
            depth_list:        list of 4 × (H, W) float32 arrays
            view_matrix_list:  list of 4 × 16-element tuples
            width, height:     shared image dimensions

        Returns:
            corners_world: (4, 3) sorted corners in world frame, or None
            best_view_idx: index of the camera that was used (0-3)
            masks:         list of 4 binary masks (for visualization)
        """
        best_corners = None
        best_area = 0
        best_idx = -1
        masks = []

        for i in range(4):
            corners, mask = self.detect_single_view(
                rgb_list[i], depth_list[i], view_matrix_list[i], width, height
            )
            masks.append(mask)

            if corners is not None:
                area = np.sum(mask > 0)
                if area > best_area:
                    best_area = area
                    best_corners = corners
                    best_idx = i

        if best_corners is not None:
            best_corners = self.sort_corners(best_corners)

        return best_corners, best_idx, masks
