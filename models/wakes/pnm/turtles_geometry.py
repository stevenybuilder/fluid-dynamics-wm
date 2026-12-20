"""TurtLES wall distance and node type, rebuilt from the case parameters (the files carry neither).

The data hold only node coordinates (<case>_coords.h5: x, y, z) and the solution; the template .vtu
holds cells, not boundary tags. Every case is generated from a closed-form geometry, so we rebuild it
(TurtLES repo @ e77e668, src/turtles/generation/geometry.py and pipeline.py:211-217):
- body: super-ellipse |x/a|^n + |y/b|^n = 1 with b = 0.5, rotated by inflow_angle = radians(alpha)
  (x_rot = x cos - y sin, y_rot = x sin + y cos), extruded over z in [0, 2*pi]; n = inf is a rectangle.
- far field (inlet arc of radius 9, outlet x = 25): NOT in the files. Each snapshot is "restricted to all
  solution nodes inside the rectangular box x/D in [-3, 10], y/D in [-3.5, 3.5]" (paper l.366;
  pipeline.py:61-64 sampling_box). Whole elements are kept, so the stored edge is jagged and reaches about
  0.25-0.5 past the box (measured). Its stand-in here: CROP = node outside the nominal box, plus the
  signed distance to the box (box_distance, negative inside).
- span: the periodic planes z = 0 and z = 2*pi (both are stored, 121 z levels = 30 layers x 4 + 1).
Nodes are `pyfr export --subdivide 4` points merged by `clean` (convert.py:3-7, 86), so boundary nodes
lie on the boundary faces. Wall distance = exact distance in the (x, y) plane to the body curve,
resampled at uniform arc length (spacing <= 2e-5), via a KD-tree.
Node type is a bit mask: WALL 1, CROP 2, SPAN 8 (a node can carry several; 0 = interior).
Wall threshold 1e-3: on Re1233_alpha15_a0p235_n1 wall nodes sit within 1.0e-5 of the analytic
curve and the nearest other node is 6.1e-3 away (Gmsh order-4 curved mesh).
"""

from __future__ import annotations

import math

import numpy as np
from scipy.spatial import cKDTree

SPAN = 2 * math.pi
FARFIELD_RADIUS = 9.0
OUTLET_X = 25.0
B = 0.5
WALL, CROP, SPANF = 1, 2, 8
BOX = ((-3.0, -3.5), (10.0, 3.5))  # sampling_box (x, y)


def _rotate(x, y, alpha_deg):
    t = math.radians(alpha_deg)
    return x * math.cos(t) - y * math.sin(t), x * math.sin(t) + y * math.cos(t)


def body_curve(a: float, n: float, alpha_deg: float, b: float = B, spacing: float = 2e-5) -> np.ndarray:
    """Closed body outline (K, 2), uniform in arc length, in the data's frame."""
    if math.isinf(n):
        cx = np.array([a, -a, -a, a, a])
        cy = np.array([b, b, -b, -b, b])
        x, y = cx, cy
    else:
        t = np.linspace(0, 2 * np.pi, 400_001)
        c, s = np.cos(t), np.sin(t)
        x = a * np.abs(c) ** (2 / n) * np.sign(c)
        y = b * np.abs(s) ** (2 / n) * np.sign(s)
    seg = np.hypot(np.diff(x), np.diff(y))
    arc = np.concatenate([[0], np.cumsum(seg)])
    u = np.arange(0, arc[-1], spacing)
    xu = np.interp(u, arc, x)
    yu = np.interp(u, arc, y)
    return np.stack(_rotate(xu, yu, alpha_deg), -1)


def wall_distance(xyz: np.ndarray, a: float, n: float, alpha_deg: float, workers: int = 8) -> np.ndarray:
    tree = cKDTree(body_curve(a, n, alpha_deg))
    d, _ = tree.query(np.asarray(xyz)[:, :2], workers=workers)
    return d


def first_cell_height(Re: float) -> float:
    """geometry.cell_sizes: power law between l_t = 0.051 at Re 1000 and 0.022 at Re 3900."""
    k = math.log(0.022 / 0.051) / math.log(3900 / 1000)
    return 0.051 * (Re / 1000) ** k


def box_distance(xyz: np.ndarray) -> np.ndarray:
    """Signed distance in (x, y) to the nominal sampling box edge: negative inside, positive outside."""
    x, y = np.asarray(xyz)[:, 0], np.asarray(xyz)[:, 1]
    (x0, y0), (x1, y1) = BOX
    dx = np.maximum(x0 - x, x - x1)
    dy = np.maximum(y0 - y, y - y1)
    out = np.hypot(np.maximum(dx, 0), np.maximum(dy, 0))
    return np.where((dx > 0) | (dy > 0), out, np.maximum(dx, dy))


def node_type(
    xyz: np.ndarray, d_wall: np.ndarray, tol_wall: float = 1e-3, tol_plane: float = 1e-4
) -> np.ndarray:
    """Bit mask per node: WALL (on the body), CROP (outside the nominal box), SPAN (z = 0 or 2*pi)."""
    z = np.asarray(xyz)[:, 2]
    t = np.zeros(len(z), np.uint8)
    t[d_wall < tol_wall] |= WALL
    t[box_distance(xyz) > 0] |= CROP
    t[(z <= tol_plane) | (z >= SPAN - tol_plane)] |= SPANF
    return t
