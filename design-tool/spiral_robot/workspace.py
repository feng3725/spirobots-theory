"""
Workspace analysis for cable-driven spiral arms.

Innovation #5: analytic characterisation of the reachable set.

Wang/Freris/Wei 2024 (Device, arXiv:2303.09861) gives the geometric
forward map (a, b, q0) -> shape and the packing order, but it never
answers the question a designer actually has:

    *Where can the tip go, and how big is the region it can enclose?*

This module answers that for the discretized log-spiral arm, in closed
form where closed form exists and with clearly-labelled numerics where
it does not.

Definitions
-----------
We use the standard robotics definition: the **workspace** is the set of
positions the end effector (the arm tip) can reach.  For a planar arm
that is a curve; the *region* it bounds is the planar workspace area,
and the corresponding 3-D object is the solid of revolution of that
region.

    * **Tip locus** -- the tip position as a function of the total bend
      angle theta_c in [0, N * dtheta].  Computed exactly from the
      forward kinematics and the tip-first packing law.
    * **Planar workspace** -- the region enclosed by the tip locus and
      its mirror image in the base axis.  For the 2-cable arm this is
      the set of points the tip can sweep around the base, i.e. the
      region inside which the arm can wrap.
    * **3-D workspace** -- the surface of revolution of the tip locus
      about the base axis, obtained by letting the base yaw.  Its
      enclosed volume is the "workspace volume".

Three structural results make the analysis cheap
-------------------------------------------------
**R1 (revolution symmetry).**  The bend axis is fixed and the bend
direction is a unit vector in the base cross-section, so the shape for
bend azimuth alpha is the shape for alpha = 0 rotated about the base
x-axis by alpha.  The whole 3-D workspace problem therefore collapses
to the planar one; no separate 3-D machinery is needed.

**R2 (volume from the first moment).**  Rotating a region R in the
half-plane rho >= 0 about the axis gives a solid of volume

    V = 2 pi * integral_R rho dA

which is NOT Pappus' theorem (Pappus needs the axis to be external to
the region, and here the region touches the axis).  For our
axis-symmetric region, with M = integral_R |y| dA the first moment
about the base axis,

    V = pi * M

and M follows from Green's theorem as a boundary integral,

    M = closed_integral of  G(y) dy,   G(y) = sign(y) * y^3 / 6.

**R3 (the cable map is singular exactly at theta_c = 0).**  For the
3-cable arm the actuated coordinates are (theta_c, alpha) and the
cable lengths satisfy l_j = L0 - d theta_c cos(alpha - 2 pi j / 3).
The 2x2 Jacobian of (l_0, l_1) with respect to (theta_c, alpha) has

    det = (sqrt(3) / 2) * d^2 * theta_c

so it vanishes only when the arm is straight.  At theta_c = 0 the
bend direction is undefined -- the arm has no way to say which way it
is about to bend.  This is the arm's only cable-space singularity.

Everything else here is exact for the discrete model; the only
approximation is the discretisation of the bend itself, which
`packed_spiral_deviation` measures.

References:
  * Wang, Freris, Wei, Device 2024, arXiv:2303.09861
  * Green/Gauss theorem, standard vector calculus
  * Classical continuum-robot workspace theory (e.g. Jones, ICRA 2012)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .kinematics import ArmGeometry, tip_first_bend_distribution


# ---------------------------------------------------------------------------
# Small geometric helpers
# ---------------------------------------------------------------------------


def _signed_area(curve: np.ndarray) -> float:
    """Signed area of a closed polygonal curve (shoelace / Green).

    For a self-intersecting curve this is the *winding-weighted* area,
    i.e. a region covered twice by the curve is counted twice.  Use
    `_region_integrals` for the geometric area of the enclosed region.
    """
    curve = np.asarray(curve, dtype=float)
    x = curve[:, 0]
    y = curve[:, 1]
    x_next = np.roll(x, -1)
    y_next = np.roll(y, -1)
    return 0.5 * float(np.sum(x * y_next - x_next * y))


def _event_heights(curve: np.ndarray) -> np.ndarray:
    """Sorted heights at which the scan-line crossing structure changes.

    These are the vertex heights, the heights of the self-intersections,
    and the base axis (where |y| is not differentiable).  Between two
    consecutive heights the set of edges crossing a horizontal line, and
    their left-to-right order, are both constant.
    """
    curve = np.asarray(curve, dtype=float)
    heights = list(curve[:, 1])
    heights.extend(_self_intersection_points(curve)[:, 1])
    heights.append(0.0)
    values = np.sort(np.asarray(heights, dtype=float))
    if values.size == 0:
        return values
    span = float(values[-1] - values[0])
    tol = 1e-12 * max(span, 1.0)
    merged = [values[0]]
    for v in values[1:]:
        if v - merged[-1] > tol:
            merged.append(v)
    return np.asarray(merged)


def _region_integrals(curve: np.ndarray) -> Tuple[float, float, float, float]:
    """Exact integrals over the region enclosed by a closed polyline.

    The region is the set of points with a non-zero winding number, i.e.
    the usual "filled" interpretation of a closed path, and the integrals
    are taken over that set with each point counted once.

    The curve is swept with horizontal scan lines.  Between consecutive
    event heights the crossing edges are fixed and ordered, so the
    enclosed intervals are bounded by affine functions of the height;
    every integral below is then a polynomial of degree at most two in
    the height and is evaluated exactly with two-point Gauss-Legendre.

    Args:
        curve: (n, 2) closed polyline.

    Returns:
        (area, first_moment_abs_y, first_moment_x, first_moment_y), where
        the moments are the integrals of |y|, x and y over the region.
    """
    curve = np.asarray(curve, dtype=float)
    if curve.shape[0] > 1 and np.array_equal(curve[0], curve[-1]):
        curve = curve[:-1]
    n = curve.shape[0]
    if n < 3:
        return 0.0, 0.0, 0.0, 0.0

    x = curve[:, 0]
    y = curve[:, 1]
    x_next = np.roll(x, -1)
    y_next = np.roll(y, -1)

    events = _event_heights(curve)
    area = 0.0
    moment_abs_y = 0.0
    moment_x = 0.0
    moment_y = 0.0

    for k in range(events.size - 1):
        y_lo = float(events[k])
        y_hi = float(events[k + 1])
        if y_hi <= y_lo:
            continue
        y_mid = 0.5 * (y_lo + y_hi)

        # Edges crossing the scan line, using the half-open convention so
        # that a vertex exactly at the scan height is counted once.
        crosses = (y <= y_mid) != (y_next <= y_mid)
        if not np.any(crosses):
            continue
        idx = np.nonzero(crosses)[0]
        direction = np.where(y_next[idx] > y[idx], 1.0, -1.0)
        slope = (x_next[idx] - x[idx]) / (y_next[idx] - y[idx])
        x_at_mid = x[idx] + slope * (y_mid - y[idx])
        order = np.argsort(x_at_mid, kind="stable")
        idx = idx[order]
        direction = direction[order]
        slope = slope[order]
        winding = np.cumsum(direction)
        # The strip between crossing j and crossing j+1 is bounded on the
        # left by crossing j.  The winding number of a point in that
        # strip is the sum of the directions of the crossings to its
        # right, which is the negative of `winding[j]` because the total
        # of all directions is zero for a closed curve.  Only whether it
        # vanishes matters here, so `winding[j]` is used directly.
        for j in range(idx.size - 1):
            if winding[j] == 0.0:
                continue
            left0 = x[idx[j]]
            right0 = x[idx[j + 1]]
            left1 = slope[j]
            right1 = slope[j + 1]
            y0_left = y[idx[j]]
            y0_right = y[idx[j + 1]]

            # Two-point Gauss-Legendre on [y_lo, y_hi]; exact because every
            # integrand below is a polynomial of degree at most two.
            half = 0.5 * (y_hi - y_lo)
            centre = 0.5 * (y_hi + y_lo)
            offset = half / math.sqrt(3.0)
            heights = np.array([centre - offset, centre + offset])
            weights = np.full(2, half)
            sign = 1.0 if y_lo >= 0.0 else -1.0

            xl = left0 + left1 * (heights - y0_left)
            xr = right0 + right1 * (heights - y0_right)
            width = xr - xl

            area += float(np.sum(weights * width))
            moment_abs_y += float(np.sum(weights * sign * heights * width))
            moment_x += float(np.sum(weights * 0.5 * (xr * xr - xl * xl)))
            moment_y += float(np.sum(weights * heights * width))

    return area, moment_abs_y, moment_x, moment_y


def _first_moment_abs_y(curve: np.ndarray) -> float:
    """First moment of the enclosed region about the x-axis, integral |y| dA.

    Green's theorem needs a vector field F = (P, Q) with
    div F = |y|, i.e. Q = x |y| and P = 0, giving

        integral |y| dA = closed_integral of x |y| dy.

    Note that a boundary integral of a function of y alone (such as
    y|y|/2 dy) would vanish on any closed curve and is therefore
    useless here; x|y| is not a function of y alone, so its integral
    does not vanish.

    Because the integral is evaluated on the raw curve, it carries the
    curve's winding number: for a self-intersecting boundary this is
    the winding-weighted first moment, which equals the moment of the
    enclosed region only when the curve is simple.  Use
    `_region_integrals` for the geometric moment.

    Each segment is integrated in closed form, splitting at y = 0 where
    the segment crosses the base axis (where |y| is not differentiable).
    """
    curve = np.asarray(curve, dtype=float)
    total = 0.0
    n = curve.shape[0]
    for i in range(n):
        x0, y0 = curve[i]
        x1, y1 = curve[(i + 1) % n]
        if y1 == y0:
            continue  # horizontal segment: dy = 0
        m = (x1 - x0) / (y1 - y0)
        if y0 * y1 < 0.0:
            # Split at the y = 0 crossing.
            xc = x0 - m * y0
            total += _segment_moment(x0, y0, xc, 0.0)
            total += _segment_moment(xc, 0.0, x1, y1)
        else:
            total += _segment_moment(x0, y0, x1, y1)
    return total


def _segment_moment(x0: float, y0: float, x1: float, y1: float) -> float:
    """Integral of x |y| dy along one segment (y must not change sign).

    The segment is parameterised by y, with x(y) = x0 + m (y - y0) and
    m = dx/dy, so

        integral x |y| dy = x0 * J0 + m * (J2 - y0 * J0)

    where, with s = sign(y) constant over the segment,

        J0 = integral |y| dy  = s (y1^2 - y0^2) / 2
        J2 = integral y |y| dy = s (y1^3 - y0^3) / 3
    """
    if y1 == y0:
        return 0.0
    # Sign of y over the segment.  Using y0 + y1 rather than y0 alone
    # keeps the sign right for a segment that starts exactly on the axis
    # and runs downwards, where |y| = -y throughout.
    s = 1.0 if (y0 + y1) >= 0.0 else -1.0
    j0 = s * (y1 * y1 - y0 * y0) / 2.0
    j2 = s * (y1 ** 3 - y0 ** 3) / 3.0
    m = (x1 - x0) / (y1 - y0)
    return x0 * j0 + m * (j2 - y0 * j0)


def _centroid(curve: np.ndarray) -> Tuple[float, float]:
    """Area centroid of a closed polygonal curve."""
    curve = np.asarray(curve, dtype=float)
    x = curve[:, 0]
    y = curve[:, 1]
    x_next = np.roll(x, -1)
    y_next = np.roll(y, -1)
    cross = x * y_next - x_next * y
    area = 0.5 * float(np.sum(cross))
    if abs(area) < 1e-18:
        return float(np.mean(x)), float(np.mean(y))
    cx = float(np.sum((x + x_next) * cross)) / (6.0 * area)
    cy = float(np.sum((y + y_next) * cross)) / (6.0 * area)
    return cx, cy


def _point_polyline_distance(points: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Minimum distance from each point to a polyline (vectorised).

    Args:
        points: (M, 2) query points.
        poly: (K, 2) polyline vertices (open; segments are v[i] -> v[i+1]).

    Returns:
        (M,) distances.
    """
    points = np.asarray(points, dtype=float)
    poly = np.asarray(poly, dtype=float)
    best = np.full(points.shape[0], np.inf)
    for i in range(poly.shape[0] - 1):
        a = poly[i]
        b = poly[i + 1]
        ab = b - a
        denom = float(ab @ ab)
        ap = points - a
        if denom < 1e-24:
            dist = np.linalg.norm(ap, axis=1)
        else:
            t = np.clip((ap @ ab) / denom, 0.0, 1.0)
            proj = ap - t[:, None] * ab
            dist = np.linalg.norm(proj, axis=1)
        best = np.minimum(best, dist)
    return best


def _crossing_segment_pairs(curve: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Segment index pairs of a closed polyline that properly cross.

    Args:
        curve: (n, 2) closed polyline.

    Returns:
        (i, j) index arrays with j > i + 1, sorted by i then j.  The pair
        (0, n - 1) is excluded because those segments are adjacent.
    """
    curve = np.asarray(curve, dtype=float)
    n = curve.shape[0]
    if n < 4:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=int)
    p = curve
    q = np.roll(curve, -1, axis=0)
    r = q - p
    i, j = np.triu_indices(n, 2)
    keep = (j != i + 1) & ~((i == 0) & (j == n - 1))
    i, j = i[keep], j[keep]
    if i.size == 0:
        return i, j
    # Orientation of the segment endpoints about the other segment.
    d1 = r[j, 0] * (p[i, 1] - p[j, 1]) - r[j, 1] * (p[i, 0] - p[j, 0])
    d2 = r[j, 0] * (q[i, 1] - p[j, 1]) - r[j, 1] * (q[i, 0] - p[j, 0])
    d3 = r[i, 0] * (p[j, 1] - p[i, 1]) - r[i, 1] * (p[j, 0] - p[i, 0])
    d4 = r[i, 0] * (q[j, 1] - p[i, 1]) - r[i, 1] * (q[j, 0] - p[i, 0])
    hit = ((d1 > 0) != (d2 > 0)) & ((d3 > 0) != (d4 > 0))
    return i[hit], j[hit]


def _self_intersections(curve: np.ndarray) -> List[Tuple[int, int]]:
    """Indices of non-adjacent segment pairs that cross."""
    i, j = _crossing_segment_pairs(curve)
    return [(int(a), int(b)) for a, b in zip(i, j)]


def _self_intersection_points(curve: np.ndarray) -> np.ndarray:
    """Points where a closed polyline crosses itself.

    Args:
        curve: (n, 2) closed polyline.

    Returns:
        (m, 2) array of crossing points; empty when the curve is simple.
    """
    curve = np.asarray(curve, dtype=float)
    i, j = _crossing_segment_pairs(curve)
    if i.size == 0:
        return np.zeros((0, 2))
    p = curve
    q = np.roll(curve, -1, axis=0)
    r = q - p
    s = r[j]
    denom = r[i, 0] * s[:, 1] - r[i, 1] * s[:, 0]
    safe = np.where(denom == 0.0, 1.0, denom)
    offset = curve[j] - curve[i]
    t = (offset[:, 0] * s[:, 1] - offset[:, 1] * s[:, 0]) / safe
    return curve[i] + t[:, None] * r[i]


# ---------------------------------------------------------------------------
# Tip locus
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PlanarLocus:
    """The tip trajectory of the arm as the total bend varies.

    Attributes:
        theta_c: total bend angle at each sample (rad), (n,).
        tip: tip position in the bend plane, (n, 2).
        radius: distance from the base to the tip, (n,).
        speed: |d tip / d theta_c|, (n,).
        arclength: arclength along the locus from its first point, (n,).
        tip_speed_radial: radial component of d tip / d theta_c, (n,).
    """
    theta_c: np.ndarray
    tip: np.ndarray
    radius: np.ndarray
    speed: np.ndarray
    arclength: np.ndarray
    tip_speed_radial: np.ndarray

    @property
    def tip_polar(self) -> np.ndarray:
        """(radius, angle) of the tip, with angle in (-pi, pi]."""
        angle = np.arctan2(self.tip[:, 1], self.tip[:, 0])
        return np.stack([self.radius, angle], axis=1)


def planar_tip_locus(
    arm: ArmGeometry,
    n_samples: int = 401,
    bend_sign: float = -1.0,
) -> PlanarLocus:
    """Trace the tip of the arm as the total bend angle sweeps its range.

    The arm is packed tip-first (the tip unit bends first, then the
    propagation toward the root), exactly as in `kinematics.py`.

    Args:
        arm: ArmGeometry.
        n_samples: number of samples along the locus.
        bend_sign: +1 curls the tip toward +y, -1 toward -y.  The 2-cable
            convention in `kinematics.forward_kinematics_2cable` is -1:
            the -y cable is pulled and the arm curls downwards, with the
            +y cable on the convex side.  The sign only mirrors the locus; every metric
            reported below is invariant under it.

    Returns:
        PlanarLocus.
    """
    if n_samples < 2:
        raise ValueError("n_samples must be >= 2.")
    theta_c = np.linspace(0.0, arm.max_total_bend, n_samples)
    alpha = 0.0 if bend_sign > 0 else math.pi
    tips = np.zeros((n_samples, 2))
    for i, tc in enumerate(theta_c):
        phi = tip_first_bend_distribution(tc, arm.n_units, arm.nominal_bend_per_unit)
        points, _ = arm.unit_end_poses(phi, alpha=alpha)
        tips[i] = points[-1][:2]

    radius = np.linalg.norm(tips, axis=1)
    # d tip / d theta_c by central differences on the (uniform) grid.
    grad = np.gradient(tips, theta_c, axis=0)
    speed = np.linalg.norm(grad, axis=1)
    radial = np.zeros(n_samples)
    nonzero = radius > 1e-12
    radial[nonzero] = (
        grad[nonzero, 0] * tips[nonzero, 0] + grad[nonzero, 1] * tips[nonzero, 1]
    ) / radius[nonzero]
    seg = np.linalg.norm(np.diff(tips, axis=0), axis=1)
    arclength = np.concatenate([[0.0], np.cumsum(seg)])
    return PlanarLocus(
        theta_c=theta_c,
        tip=tips,
        radius=radius,
        speed=speed,
        arclength=arclength,
        tip_speed_radial=radial,
    )


# ---------------------------------------------------------------------------
# Planar workspace
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WorkspaceMetrics:
    """Scalar summary of a workspace region (SI units: m, m^2, m^3)."""
    area: float                    # planar area enclosed by the tip locus
    volume: float                  # volume of the solid of revolution
    centroid: Tuple[float, float]  # centroid of the planar region
    max_reach: float               # largest |tip - base| over the locus
    max_reach_theta_c: float       # bend angle at which the reach is largest
    min_reach: float               # smallest |tip - base|
    inscribed_diameter: float      # diameter of the largest disc inside the region
    max_body_radius: float         # largest distance of any point of the arm
    n_self_intersections: int      # crossings of the closed locus curve

    def as_dict(self) -> Dict[str, float]:
        return {
            "area": self.area,
            "volume": self.volume,
            "centroid_x": self.centroid[0],
            "centroid_y": self.centroid[1],
            "max_reach": self.max_reach,
            "max_reach_theta_c": self.max_reach_theta_c,
            "min_reach": self.min_reach,
            "inscribed_diameter": self.inscribed_diameter,
            "max_body_radius": self.max_body_radius,
            "n_self_intersections": float(self.n_self_intersections),
        }


@dataclass(frozen=True)
class PlanarWorkspace:
    """The planar workspace region of the arm.

    Attributes:
        locus: the tip locus of one bending direction.
        boundary: the closed boundary curve of the region, (m, 2).  It runs
            along the tip locus and back along its mirror image.
        metrics: scalar summary.
    """
    locus: PlanarLocus
    boundary: np.ndarray
    metrics: WorkspaceMetrics


def _closed_boundary(locus: PlanarLocus) -> np.ndarray:
    """Close the tip locus with its mirror image to bound the region."""
    mirrored = locus.tip.copy()
    mirrored[:, 1] = -mirrored[:, 1]
    return np.vstack([locus.tip, mirrored[::-1]])


def _max_body_radius(arm: ArmGeometry, n_samples: int = 121) -> float:
    """Largest distance from the base to any point of the arm body."""
    best = 0.0
    for tc in np.linspace(0.0, arm.max_total_bend, n_samples):
        phi = tip_first_bend_distribution(tc, arm.n_units, arm.nominal_bend_per_unit)
        points, _ = arm.unit_end_poses(phi, alpha=math.pi)
        best = max(best, float(np.max(np.linalg.norm(points[:, :2], axis=1))))
    return best


def _points_in_region(curve: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Whether each point lies inside the region enclosed by a closed polyline.

    Vectorised over the query points; uses the same non-zero winding
    convention as `_region_integrals`.
    """
    curve = np.asarray(curve, dtype=float)
    if curve.shape[0] > 1 and np.array_equal(curve[0], curve[-1]):
        curve = curve[:-1]
    points = np.asarray(points, dtype=float)
    if points.size == 0:
        return np.zeros(0, dtype=bool)

    x = curve[:, 0]
    y = curve[:, 1]
    x_next = np.roll(x, -1)
    y_next = np.roll(y, -1)

    px = points[:, 0][None, :]
    py = points[:, 1][None, :]

    winding = np.zeros(points.shape[0], dtype=int)
    for i in range(curve.shape[0]):
        y0 = y[i]
        y1 = y_next[i]
        if y1 == y0:
            continue
        up = (y0 <= py) & (y1 > py)
        down = (y0 > py) & (y1 <= py)
        if not np.any(up) and not np.any(down):
            continue
        x_int = x[i] + (x_next[i] - x[i]) * (py - y0) / (y1 - y0)
        winding += np.sum((up & (x_int > px)).astype(int), axis=0)
        winding -= np.sum((down & (x_int > px)).astype(int), axis=0)
    return winding != 0


def _inscribed_diameter(boundary: np.ndarray, n_grid: int = 160) -> float:
    """Diameter of the largest disc contained in the region.

    A coarse grid of candidate centres is scored by the distance to the
    boundary, then the best cell is refined on a local finer grid.  This
    is a numerical estimate, accurate to a fraction of a percent for
    the smooth boundaries an arm produces.
    """
    x = boundary[:, 0]
    y = boundary[:, 1]
    xmin, xmax = float(x.min()), float(x.max())
    ymin, ymax = float(y.min()), float(y.max())
    if xmax - xmin < 1e-12 or ymax - ymin < 1e-12:
        return 0.0
    gx = np.linspace(xmin, xmax, n_grid)
    gy = np.linspace(ymin, ymax, n_grid)
    gxx, gyy = np.meshgrid(gx, gy, indexing="ij")
    cand = np.stack([gxx.ravel(), gyy.ravel()], axis=1)
    dist = _point_polyline_distance(cand, boundary)
    # Only centres inside the enclosed region can hold a disc.
    inside = _points_in_region(boundary, cand)
    dist = np.where(inside, dist, -np.inf)
    idx = int(np.argmax(dist))
    if not np.isfinite(dist[idx]):
        return 0.0
    best = float(dist[idx])
    cx, cy = cand[idx]
    # Local refinement.
    hx = (xmax - xmin) / n_grid
    hy = (ymax - ymin) / n_grid
    lx = np.linspace(cx - hx, cx + hx, 21)
    ly = np.linspace(cy - hy, cy + hy, 21)
    lxx, lyy = np.meshgrid(lx, ly, indexing="ij")
    cand2 = np.stack([lxx.ravel(), lyy.ravel()], axis=1)
    dist2 = _point_polyline_distance(cand2, boundary)
    inside2 = _points_in_region(boundary, cand2)
    dist2 = np.where(inside2, dist2, -np.inf)
    best = max(best, float(np.max(dist2)))
    return 2.0 * best


def planar_workspace(
    arm: ArmGeometry,
    n_samples: int = 401,
    inscribed_grid: int = 160,
) -> PlanarWorkspace:
    """Compute the planar workspace region and its metrics.

    The region is bounded by the tip locus and its mirror image; it is
    the set of points the tip can sweep around the base, i.e. the area
    the arm can wrap around.

    Args:
        arm: ArmGeometry.
        n_samples: samples along the tip locus.
        inscribed_grid: resolution of the inscribed-disc search.

    Returns:
        PlanarWorkspace.
    """
    locus = planar_tip_locus(arm, n_samples=n_samples)
    boundary = _closed_boundary(locus)

    area, moment, moment_x, moment_y = _region_integrals(boundary)
    volume = math.pi * moment
    if area > 0.0:
        cx = moment_x / area
        cy = moment_y / area
    else:
        cx, cy = _centroid(boundary)

    i_max = int(np.argmax(locus.radius))
    crossings = _self_intersections(boundary)

    metrics = WorkspaceMetrics(
        area=area,
        volume=volume,
        centroid=(cx, cy),
        max_reach=float(locus.radius[i_max]),
        max_reach_theta_c=float(locus.theta_c[i_max]),
        min_reach=float(locus.radius.min()),
        inscribed_diameter=_inscribed_diameter(boundary, n_grid=inscribed_grid),
        max_body_radius=_max_body_radius(arm),
        n_self_intersections=len(crossings),
    )
    return PlanarWorkspace(locus=locus, boundary=boundary, metrics=metrics)


# ---------------------------------------------------------------------------
# 3-D workspace
# ---------------------------------------------------------------------------


def tip_workspace_surface_3d(
    arm: ArmGeometry,
    n_theta: int = 121,
    n_alpha: int = 181,
) -> np.ndarray:
    """The 3-D tip workspace surface.

    By R1 (revolution symmetry) the surface of revolution of the tip
    locus is obtained by rotating the locus about the base x-axis.  The
    rotation angle is the bend azimuth alpha, which is exactly the
    second actuated coordinate of the 3-cable arm.

    Args:
        arm: ArmGeometry.
        n_theta: samples along the locus.
        n_alpha: samples around the revolution.

    Returns:
        (n_theta * n_alpha, 3) array of surface points.
    """
    locus = planar_tip_locus(arm, n_samples=n_theta, bend_sign=+1.0)
    alphas = np.linspace(0.0, 2.0 * math.pi, n_alpha)
    out = np.zeros((n_theta * n_alpha, 3))
    k = 0
    for a in alphas:
        ca, sa = math.cos(a), math.sin(a)
        x = locus.tip[:, 0]
        y = locus.tip[:, 1]
        out[k:k + n_theta, 0] = x
        out[k:k + n_theta, 1] = ca * y
        out[k:k + n_theta, 2] = sa * y
        k += n_theta
    return out


# ---------------------------------------------------------------------------
# Singularities
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Singularity:
    """A singular configuration of the arm.

    Attributes:
        kind: one of "axis", "radial", "stall", "cable_map".
        theta_c: the bend angle at which it occurs (rad).
        alpha: the bend azimuth, for 3-D singularities.
        description: human-readable explanation.
    """
    kind: str
    theta_c: float
    alpha: float
    description: str


def cable_map_determinant(arm: ArmGeometry, theta_c: float) -> float:
    """Determinant of the 3-cable actuation Jacobian d(l_0, l_1)/d(theta_c, alpha).

    For l_j = L0 - d theta_c cos(alpha - 2 pi j / 3) the 2x2 reduced
    Jacobian has

        det = (sqrt(3) / 2) * d^2 * theta_c

    so it vanishes only at theta_c = 0, where the arm is straight and
    the bend direction is undefined.  The full 3x2 Jacobian is rank 1
    there for the same reason: all three cables move together.
    """
    return (math.sqrt(3.0) / 2.0) * arm.cable_offset ** 2 * theta_c


def singular_configurations(
    arm: ArmGeometry,
    n_samples: int = 401,
    tol: float = 1e-9,
) -> List[Singularity]:
    """Enumerate the singular configurations of the arm.

    Three families are reported for the 3-D (2 actuated DOF) arm:

    * **axis** -- the tip lies on the base axis, so the azimuthal
      direction is lost and the arm cannot steer out of plane.  This
      happens at theta_c = 0, where the arm is straight and the bend
      direction is undefined.
    * **radial** -- the radial component of d tip / d theta_c vanishes,
      so the theta_c coordinate no longer changes the tip's distance
      from the base axis; the arm is at an extremum of its reach and
      the tip moves purely azimuthally.  The straight arm is one of
      these, and the fully packed arm is typically another.
    * **stall** -- |d tip / d theta_c| vanishes entirely: the tip stops
      moving even though the arm is still folding.

    The cable-space singularity (R3) is analytic and is reported
    separately by `cable_map_determinant`; it coincides with the axis
    singularity at theta_c = 0.

    Args:
        arm: ArmGeometry.
        n_samples: resolution of the locus used to bracket the roots.
        tol: relative tolerance for declaring a component zero.

    Returns:
        List of Singularity, ordered by theta_c.
    """
    locus = planar_tip_locus(arm, n_samples=n_samples, bend_sign=+1.0)
    out: List[Singularity] = []

    # Axis singularity: the tip is on the base axis.
    on_axis = np.abs(locus.tip[:, 1]) <= tol * max(arm.total_length, 1e-12)
    for i in np.flatnonzero(on_axis):
        out.append(Singularity(
            kind="axis",
            theta_c=float(locus.theta_c[i]),
            alpha=0.0,
            description=(
                "tip lies on the base axis: the azimuthal degree of freedom "
                "is lost and the bend direction is undefined"
            ),
        ))

    # Radial singularity: dr/dtheta_c = 0.
    scale = max(float(np.max(np.abs(locus.tip_speed_radial))), 1e-30)
    sign_change = np.sign(locus.tip_speed_radial[:-1]) * np.sign(locus.tip_speed_radial[1:]) < 0
    for i in np.flatnonzero(sign_change):
        out.append(Singularity(
            kind="radial",
            theta_c=float(locus.theta_c[i]),
            alpha=0.0,
            description=(
                "d(radius)/d(theta_c) = 0: the tip is at a reach extremum "
                "and moves only azimuthally"
            ),
        ))

    # Stall: the tip stops moving altogether.
    stall = locus.speed <= tol * max(float(np.max(locus.speed)), 1e-30)
    for i in np.flatnonzero(stall):
        out.append(Singularity(
            kind="stall",
            theta_c=float(locus.theta_c[i]),
            alpha=0.0,
            description=(
                "|d(tip)/d(theta_c)| = 0: the tip is momentarily stationary "
                "even though the arm keeps folding"
            ),
        ))

    out.sort(key=lambda s: (s.theta_c, s.kind))
    return out


# ---------------------------------------------------------------------------
# Model fidelity: does the packed chain really trace the log spiral?
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpiralDeviation:
    """How closely the discrete packed chain follows the log spiral.

    Attributes:
        max_deviation: largest distance between the chain joints and the
            fitted analytic spiral (m).
        rms_deviation: root-mean-square distance (m).
        tip_deviation: distance at the tip (m).
        arc_length_error: relative error in the total arc length.
    """
    max_deviation: float
    rms_deviation: float
    tip_deviation: float
    arc_length_error: float


def packed_spiral_deviation(arm: ArmGeometry) -> SpiralDeviation:
    """Measure how closely the fully packed chain follows the log spiral.

    The chain is compared against the analytic spiral after the best
    rigid motion (rotation + translation) that aligns the two.  Using a
    rigid motion rather than the paper's frame removes the arbitrary
    choice of where the spiral is cut and how the base is oriented, so
    what is measured is the *shape* error of the discretisation.

    The chain starts at the root (the largest unit) and the 2-cable arm
    bends toward -y, so it runs clockwise and inward: that is the spiral
    r = a e^{b q} traversed from the root angle down to the tip angle
    theta_start.

    The discretisation steps each unit along its midpoint tangent with the
    unit's arc length as the step, which is longer than the chord by a
    factor 1 + O(dtheta^2), the same for every unit.  The chain is therefore
    a slightly enlarged copy of the spiral polygon and the deviation is
    second order in the angular step: halving dtheta reduces it by 4x.
    """
    phi = np.full(arm.n_units, arm.nominal_bend_per_unit)
    points, _ = arm.unit_end_poses(phi, alpha=math.pi)
    chain = points[:, :2]

    # Unit boundaries from the root (q = theta_start + N dtheta) to the tip
    q = arm.theta_start + np.arange(arm.n_units, -1, -1) * arm.dtheta
    spiral = np.stack([
        arm.a * np.exp(arm.b * q) * np.cos(q),
        arm.a * np.exp(arm.b * q) * np.sin(q),
    ], axis=1)

    # Best rigid motion: minimise sum |R spiral + t - chain|^2.
    a_mat = (chain - chain[0]).T @ (spiral - spiral[0])
    u, _s, vt = np.linalg.svd(a_mat)
    d = np.sign(np.linalg.det(u @ vt))
    rot = u @ np.diag([1.0, d]) @ vt
    fitted = (rot @ spiral.T).T + (chain[0] - rot @ spiral[0])
    resid = np.linalg.norm(fitted - chain, axis=1)

    # Analytic arc length of the spiral over the same angular span.
    exact_len = (
        math.sqrt(1.0 + arm.b ** 2) * arm.a * math.exp(arm.b * arm.theta_start)
        * (math.expm1(arm.b * arm.n_units * arm.dtheta)) / arm.b
    )
    arc_err = (arm.total_length - exact_len) / exact_len
    return SpiralDeviation(
        max_deviation=float(resid.max()),
        rms_deviation=float(np.sqrt(np.mean(resid ** 2))),
        tip_deviation=float(resid[-1]),
        arc_length_error=float(arc_err),
    )


# ---------------------------------------------------------------------------
# Design sweeps over the pitch b
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WorkspaceSweep:
    """Workspace metrics as a function of the log-spiral pitch b."""
    b: np.ndarray
    area: np.ndarray
    volume: np.ndarray
    max_reach: np.ndarray
    inscribed_diameter: np.ndarray
    total_length: np.ndarray
    arm: List[ArmGeometry] = field(default_factory=list)

    def as_dict(self) -> Dict[str, np.ndarray]:
        return {
            "b": self.b,
            "area": self.area,
            "volume": self.volume,
            "max_reach": self.max_reach,
            "inscribed_diameter": self.inscribed_diameter,
            "total_length": self.total_length,
        }


def workspace_vs_b(
    total_length: float,
    b_values: Sequence[float],
    n_units: int = 12,
    dtheta: float = math.pi / 6.0,
    cable_offset: float = 0.0025,
    n_samples: int = 241,
    inscribed_grid: int = 96,
) -> WorkspaceSweep:
    """Sweep the pitch b and record the workspace metrics.

    The arm length is held fixed and the scale a is solved for, so the
    sweep answers the design question "for a given arm length, which
    pitch gives the largest workspace?" rather than conflating it with
    a change of overall size.

    Args:
        total_length: neutral-axis arc length of the arm (m).
        b_values: pitches to evaluate.
        n_units: number of units.
        dtheta: angular step per unit (rad).
        cable_offset: perpendicular cable offset d (m).
        n_samples: samples along each tip locus.
        inscribed_grid: resolution of the inscribed-disc search.

    Returns:
        WorkspaceSweep.
    """
    b_arr = np.asarray(b_values, dtype=float)
    if np.any(b_arr <= 0):
        raise ValueError("All b values must be > 0.")
    area = np.zeros(b_arr.size)
    volume = np.zeros(b_arr.size)
    reach = np.zeros(b_arr.size)
    inscribed = np.zeros(b_arr.size)
    lengths = np.zeros(b_arr.size)
    arms: List[ArmGeometry] = []
    for i, b in enumerate(b_arr):
        arm = ArmGeometry.from_total_length(
            total_length=total_length,
            b=float(b),
            n_units=n_units,
            dtheta=dtheta,
            cable_offset=cable_offset,
        )
        ws = planar_workspace(
            arm, n_samples=n_samples, inscribed_grid=inscribed_grid
        )
        area[i] = ws.metrics.area
        volume[i] = ws.metrics.volume
        reach[i] = ws.metrics.max_reach
        inscribed[i] = ws.metrics.inscribed_diameter
        lengths[i] = arm.total_length
        arms.append(arm)
    return WorkspaceSweep(
        b=b_arr,
        area=area,
        volume=volume,
        max_reach=reach,
        inscribed_diameter=inscribed,
        total_length=lengths,
        arm=arms,
    )


def _metric_for_b(
    metric,
    total_length: float,
    b: float,
    n_units: int,
    dtheta: float,
    cable_offset: float,
    n_samples: int,
    inscribed_grid: int,
) -> float:
    arm = ArmGeometry.from_total_length(
        total_length=total_length,
        b=b,
        n_units=n_units,
        dtheta=dtheta,
        cable_offset=cable_offset,
    )
    ws = planar_workspace(arm, n_samples=n_samples, inscribed_grid=inscribed_grid)
    return metric(ws.metrics)


def minimum_b_for_metric(
    metric,
    requirement: float,
    total_length: float,
    b_min: float = 0.02,
    b_max: float = 1.0,
    n_units: int = 12,
    dtheta: float = math.pi / 6.0,
    cable_offset: float = 0.0025,
    n_samples: int = 241,
    inscribed_grid: int = 96,
    n_scan: int = 41,
    n_bisect: int = 30,
) -> Optional[float]:
    """Smallest pitch b whose workspace meets a requirement.

    The metric is evaluated on a scan over b and, if a crossing is
    found, refined by bisection between the last failing and the first
    passing sample.  The scan is used rather than a pure bisection
    because the workspace metrics are not guaranteed to be monotone in b;
    the function returns the smallest b found to satisfy the
    requirement, or None if the whole scan fails.

    Args:
        metric: callable taking a `WorkspaceMetrics` and returning a float.
        requirement: the value the metric must reach.
        total_length: neutral-axis arc length of the arm (m).
        b_min, b_max: range of pitches to search.
        n_units: number of units.
        dtheta: angular step per unit (rad).
        cable_offset: perpendicular cable offset d (m).
        n_samples: samples along each tip locus.
        inscribed_grid: resolution of the inscribed-disc search.
        n_scan: number of samples in the initial scan.
        n_bisect: bisection refinements.

    Returns:
        The pitch b, or None if the requirement is never met.
    """
    grid = np.linspace(b_min, b_max, n_scan)
    values = np.array([
        _metric_for_b(
            metric, total_length, float(b), n_units, dtheta, cable_offset,
            n_samples, inscribed_grid,
        )
        for b in grid
    ])
    ok = values >= requirement
    if not np.any(ok):
        return None
    first = int(np.argmax(ok))
    if first == 0:
        return float(grid[0])
    lo = float(grid[first - 1])
    hi = float(grid[first])
    for _ in range(n_bisect):
        mid = 0.5 * (lo + hi)
        if _metric_for_b(
            metric, total_length, mid, n_units, dtheta, cable_offset,
            n_samples, inscribed_grid,
        ) >= requirement:
            hi = mid
        else:
            lo = mid
    return hi


def minimum_b_for_grasp_diameter(
    required_diameter: float,
    total_length: float,
    **kwargs,
) -> Optional[float]:
    """Smallest pitch whose planar workspace contains a disc of the given diameter.

    This is the design-stage inverse of the workspace analysis: the
    largest object the arm can wrap is the largest disc that fits inside
    the workspace region, so this returns the pitch needed for the arm
    to grasp a given object size.
    """
    return minimum_b_for_metric(
        lambda m: m.inscribed_diameter,
        required_diameter,
        total_length,
        **kwargs,
    )


def minimum_b_for_reach(
    required_reach: float,
    total_length: float,
    **kwargs,
) -> Optional[float]:
    """Smallest pitch whose maximum reach meets the requirement."""
    return minimum_b_for_metric(
        lambda m: m.max_reach,
        required_reach,
        total_length,
        **kwargs,
    )


__all__ = [
    "PlanarLocus",
    "PlanarWorkspace",
    "WorkspaceMetrics",
    "WorkspaceSweep",
    "Singularity",
    "SpiralDeviation",
    "planar_tip_locus",
    "planar_workspace",
    "tip_workspace_surface_3d",
    "singular_configurations",
    "cable_map_determinant",
    "packed_spiral_deviation",
    "workspace_vs_b",
    "minimum_b_for_metric",
    "minimum_b_for_grasp_diameter",
    "minimum_b_for_reach",
]
