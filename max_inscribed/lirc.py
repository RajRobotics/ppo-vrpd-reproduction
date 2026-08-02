"""
LARGEST INSCRIBED RECTANGLE AND CIRCLE IN A HAND-DRAWN POLYGON
================================================================

Draw any polygon (convex or concave) by clicking points on a canvas,
and this script finds and displays:

  * The largest inscribed rectangle (any rotation angle)
  * The largest inscribed circle

The approach mirrors the method used by the MATLAB File Exchange tool
"Largest inscribed rectangle, square or circle":

  RECTANGLE: the polygon is rotated in small angle steps (0-90 deg).
  At each angle it is rasterized to a binary grid, and the classic
  "largest rectangle in a binary matrix" algorithm (histogram method)
  finds the biggest axis-aligned rectangle. The best rectangle across
  all angles is rotated back to the original orientation. An optional
  refine pass searches more finely around the best angle found.

  CIRCLE: the polygon is rasterized once, and a distance transform
  gives, for every inside pixel, its distance to the nearest boundary.
  The pixel with the largest distance is the center of the largest
  inscribed circle, and that distance is the radius.

Requirements: numpy, scipy, matplotlib, Pillow
    pip install numpy scipy matplotlib Pillow

Run:
    python largest_inscribed_shapes.py

Usage:
    - Left click on the canvas to add polygon points.
    - Right click to undo the last point.
    - Press Enter or click "Done drawing" once you have at least 3 points.
    - The script then computes and plots the largest rectangle & circle.

Set DEMO = True below to skip drawing and try it on a built-in example
polygon first.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Button
from matplotlib.patches import Polygon as MplPolygon, Circle as MplCircle
from PIL import Image, ImageDraw
from scipy.ndimage import distance_transform_edt

# --------------------------------------------------------------------------
# SETTINGS  (tune these for speed vs. accuracy, similar to the MATLAB tool's
# RotationStep / iterate parameters)
# --------------------------------------------------------------------------
DEMO = False            # True -> use a built-in demo polygon instead of drawing
ANGLE_STEP = 2.0        # degrees, coarse search step for the rectangle angle
RESOLUTION = 400        # raster grid size (higher = more accurate, slower)
REFINE = True           # do a finer local search around the best angle found


# --------------------------------------------------------------------------
# 1. INTERACTIVE POLYGON DRAWING
# --------------------------------------------------------------------------
class PolygonDrawer:
    """Click to place vertices, right-click to undo, Enter/button to finish."""

    def __init__(self):
        self.points = []
        self.fig, self.ax = plt.subplots(figsize=(7, 7))
        self.ax.set_xlim(0, 100)
        self.ax.set_ylim(0, 100)
        self.ax.set_aspect('equal')
        self.ax.set_title(
            "Left click: add point   |   Right click: undo\n"
            "Press Enter or click 'Done drawing' to finish (min. 3 points)"
        )
        self.line, = self.ax.plot([], [], 'b-o', lw=2, markersize=5)

        ax_button = self.fig.add_axes([0.78, 0.02, 0.2, 0.06])
        self.button = Button(ax_button, 'Done drawing')
        self.button.on_clicked(self.finish)

        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)

    def on_click(self, event):
        if event.inaxes != self.ax:
            return
        if event.button == 1 and event.xdata is not None:
            self.points.append((event.xdata, event.ydata))
        elif event.button == 3 and self.points:
            self.points.pop()
        self._redraw()

    def on_key(self, event):
        if event.key == 'enter':
            self.finish(event)

    def finish(self, event):
        if len(self.points) >= 3:
            plt.close(self.fig)

    def _redraw(self):
        if self.points:
            xs, ys = zip(*self.points)
            if len(self.points) > 2:
                xs = list(xs) + [xs[0]]
                ys = list(ys) + [ys[0]]
            self.line.set_data(xs, ys)
        else:
            self.line.set_data([], [])
        self.fig.canvas.draw_idle()

    def run(self):
        plt.show()
        return np.array(self.points, dtype=float)


def get_polygon_from_user():
    pts = PolygonDrawer().run()
    if len(pts) < 3:
        raise ValueError("Need at least 3 points to form a polygon.")
    return pts


# --------------------------------------------------------------------------
# 2. RASTERIZATION HELPERS
# --------------------------------------------------------------------------
def rasterize_polygon(pts, resolution=RESOLUTION, pad=6):
    """Turn polygon vertices into a binary numpy mask (1 = inside)."""
    minxy = pts.min(axis=0)
    maxxy = pts.max(axis=0)
    size = np.maximum(maxxy - minxy, 1e-9)
    scale = (resolution - 2 * pad) / max(size)
    shifted = (pts - minxy) * scale + pad
    h = int(np.ceil(size[1] * scale)) + 2 * pad
    w = int(np.ceil(size[0] * scale)) + 2 * pad

    img = Image.new('L', (w, h), 0)
    ImageDraw.Draw(img).polygon([tuple(p) for p in shifted], fill=1)
    mask = np.array(img, dtype=np.uint8)

    transform = dict(minxy=minxy, scale=scale, pad=pad)
    return mask, transform


def mask_to_world(coord_xy, transform):
    """Convert (x=col, y=row) pixel coords back to original coordinates."""
    x, y = coord_xy
    return np.array([
        (x - transform['pad']) / transform['scale'] + transform['minxy'][0],
        (y - transform['pad']) / transform['scale'] + transform['minxy'][1],
    ])


def rotate_pts(pts, angle_deg, center):
    th = np.radians(angle_deg)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return (pts - center) @ R.T + center


# --------------------------------------------------------------------------
# 3. LARGEST RECTANGLE IN A BINARY MATRIX  (histogram method)
# --------------------------------------------------------------------------
def _max_hist_rectangle(heights):
    """Largest rectangle under a histogram. Returns (area, left, right, h)."""
    stack = []
    best = (0, 0, 0, 0)
    h_ext = list(heights) + [0]
    for i, h in enumerate(h_ext):
        start = i
        while stack and stack[-1][1] > h:
            idx, height = stack.pop()
            area = height * (i - idx)
            if area > best[0]:
                best = (area, idx, i, height)
            start = idx
        stack.append((start, h))
    return best


def max_rectangle_in_mask(mask):
    """Largest all-ones axis-aligned rectangle in a 2D binary array."""
    rows, cols = mask.shape
    height = np.zeros(cols, dtype=int)
    best_area, best_rect = 0, None
    for r in range(rows):
        height = np.where(mask[r] == 1, height + 1, 0)
        area, left, right, h = _max_hist_rectangle(height)
        if area > best_area:
            best_area = area
            best_rect = (r - h + 1, left, r + 1, right)  # row0,col0,row1,col1
    return best_area, best_rect


# --------------------------------------------------------------------------
# 4. LARGEST INSCRIBED RECTANGLE (any rotation) & LARGEST INSCRIBED CIRCLE
# --------------------------------------------------------------------------
def largest_inscribed_rectangle(poly_pts, angle_step=ANGLE_STEP,
                                 resolution=RESOLUTION, refine=REFINE):
    """
    Returns (area, angle_deg, corners) where corners is a 4x2 array of the
    rectangle's corners in the polygon's original coordinate system.
    """
    center = poly_pts.mean(axis=0)

    def eval_angle(theta):
        rp = rotate_pts(poly_pts, -theta, center)
        mask, tf = rasterize_polygon(rp, resolution=resolution)
        area_px, rect = max_rectangle_in_mask(mask)
        if not rect or area_px == 0:
            return None
        row0, col0, row1, col1 = rect
        corners_mask = np.array([[col0, row0], [col1, row0],
                                  [col1, row1], [col0, row1]])
        corners_rot_world = np.array([mask_to_world(c, tf) for c in corners_mask])
        corners_world = rotate_pts(corners_rot_world, theta, center)
        area_world = area_px / (tf['scale'] ** 2)
        return area_world, corners_world

    results = []
    for theta in np.arange(0, 90, angle_step):
        r = eval_angle(theta)
        if r:
            results.append((r[0], theta, r[1]))
    results.sort(key=lambda t: -t[0])
    best = results[0]

    if refine:
        step2 = max(angle_step / 6, 0.1)
        fine = []
        for theta in np.arange(best[1] - angle_step, best[1] + angle_step + 1e-9, step2):
            r = eval_angle(theta % 90)
            if r:
                fine.append((r[0], theta % 90, r[1]))
        fine.sort(key=lambda t: -t[0])
        if fine and fine[0][0] > best[0]:
            best = fine[0]

    area, angle, corners = best
    return area, angle, corners


def largest_inscribed_circle(poly_pts, resolution=RESOLUTION):
    """Returns (radius, center_xy) for the largest inscribed circle."""
    mask, tf = rasterize_polygon(poly_pts, resolution=resolution)
    dist = distance_transform_edt(mask)
    row, col = np.unravel_index(np.argmax(dist), dist.shape)
    radius = dist[row, col] / tf['scale']
    center = mask_to_world((col, row), tf)
    return radius, center


# --------------------------------------------------------------------------
# 5. PLOTTING THE RESULT
# --------------------------------------------------------------------------
def plot_result(poly_pts, rect_area, rect_angle, rect_corners, circ_radius, circ_center):
    fig, ax = plt.subplots(figsize=(7.5, 7.5))
    ax.add_patch(MplPolygon(poly_pts, closed=True, facecolor='#dbeafe',
                             edgecolor='#1d4ed8', lw=2, label='Drawn polygon'))
    ax.add_patch(MplPolygon(rect_corners, closed=True, facecolor='#fecaca',
                             edgecolor='#dc2626', lw=2, alpha=0.75,
                             label=f'Largest rectangle (area={rect_area:.1f}, angle={rect_angle:.1f} deg)'))
    ax.add_patch(MplCircle(circ_center, circ_radius, facecolor='none',
                            edgecolor='#059669', lw=2.5,
                            label=f'Largest circle (radius={circ_radius:.1f})'))
    ax.plot(*circ_center, 'o', color='#059669', markersize=5)

    all_pts = np.vstack([poly_pts, rect_corners])
    span_x = all_pts[:, 0].max() - all_pts[:, 0].min()
    span_y = all_pts[:, 1].max() - all_pts[:, 1].min()
    margin = 0.08 * max(span_x, span_y)
    ax.set_xlim(all_pts[:, 0].min() - margin, all_pts[:, 0].max() + margin)
    ax.set_ylim(all_pts[:, 1].min() - margin, all_pts[:, 1].max() + margin)
    ax.set_aspect('equal')
    ax.legend(loc='upper center', bbox_to_anchor=(0.5, -0.03), fontsize=9)
    ax.set_title('Largest Inscribed Rectangle & Circle')
    fig.tight_layout()
    plt.show()


# --------------------------------------------------------------------------
# 6. MAIN
# --------------------------------------------------------------------------
def main():
    if DEMO:
        # A concave star-ish demo polygon
        angles = np.linspace(0, 2 * np.pi, 11)[:-1]
        radii = np.array([80, 35, 90, 30, 85, 40, 95, 32, 88, 38])
        poly_pts = np.column_stack([50 + radii * np.cos(angles),
                                     50 + radii * np.sin(angles)])
    else:
        poly_pts = get_polygon_from_user()

    print(f"Polygon has {len(poly_pts)} vertices.")
    print("Searching for the largest inscribed rectangle...")
    rect_area, rect_angle, rect_corners = largest_inscribed_rectangle(poly_pts)

    print("Searching for the largest inscribed circle...")
    circ_radius, circ_center = largest_inscribed_circle(poly_pts)

    print("\n--- RESULTS ---")
    print(f"Largest rectangle: area = {rect_area:.2f}, angle = {rect_angle:.2f} deg")
    for name, (x, y) in zip(['corner 1', 'corner 2', 'corner 3', 'corner 4'], rect_corners):
        print(f"    {name}: x={x:.2f}, y={y:.2f}")
    print(f"Largest circle: radius = {circ_radius:.2f}, "
          f"area = {np.pi * circ_radius**2:.2f}, "
          f"center = ({circ_center[0]:.2f}, {circ_center[1]:.2f})")

    plot_result(poly_pts, rect_area, rect_angle, rect_corners, circ_radius, circ_center)


if __name__ == "__main__":
    main()
# HI