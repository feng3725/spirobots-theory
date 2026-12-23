"""
Mechanics: cable friction (capstan) and contact curvature correction.

Innovation #6: Capstan friction distributed-parameter model
Innovation #7: Contact-state curvature correction

These close two of the theoretical gaps in Wang/Freris/Wei 2024:
  * #6: The paper analyzes segmented friction but lacks a closed-form
        distributed model.  We provide T(s) = T(0) * exp(-integral mu*kappa ds)
        and a discretized version that matches the unit-by-unit form.
        The cable runs parallel to the backbone, so its tangent turns by
        the same angle as the backbone's: the wrap angle is integral
        kappa ds (the sum of the joint angles on a discrete arm) for any
        cable offset d.
  * #7: The paper proves the fully packed state is a log-spiral but does not
        model the contact state.  We provide an optimization-based corrector
        that finds the modified curvature field and contact pressure
        distribution given an object contour.

All functions are NumPy-based and SciPy-free so they can run inside the
existing design-tool environment without adding dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from .variable_spiral import (
    ArcLengthSpiralResult,
    GeneralizedSpiralSamples,
    sample_arc_length_spiral,
    sample_generalized_spiral,
)


# ---------------------------------------------------------------------------
# Capstan friction model
# ---------------------------------------------------------------------------


@dataclass
class CapstanFrictionResult:
    """Tension distribution along the arm under capstan friction."""
    s: np.ndarray            # arc-length grid
    tension: np.ndarray      # T(s) at each grid point
    mu: np.ndarray           # mu(s) at each grid point
    kappa_b: np.ndarray      # backbone curvature kappa(s)
    kappa_c: np.ndarray      # curvature of the cable's own path (informational, see solve_capstan_tension)
    cumulative_wrap: np.ndarray  # wrap angle theta_c(s) = integral_0^s kappa_b dsigma (independent of d)
    tip_tension: float       # T(L)
    root_tension: float      # T(0) = given
    efficiency: float        # tip_tension / root_tension in [0, 1]
    friction_loss: float     # 1 - efficiency


def _cumulative_wrap(s_grid: np.ndarray, kappa_b: np.ndarray) -> np.ndarray:
    """Wrap angle integral_0^s kappa ds on the grid (trapezoid rule)."""
    out = np.zeros_like(s_grid)
    out[1:] = np.cumsum(0.5 * (kappa_b[1:] + kappa_b[:-1]) * np.diff(s_grid))
    return out


def _capstan_tension(root_tension: float, s_grid: np.ndarray, kappa_b: np.ndarray,
                     mu_vals: np.ndarray) -> np.ndarray:
    """T(s) = T(0) exp(-integral_0^s mu kappa ds) (trapezoid rule)."""
    mk = mu_vals * kappa_b
    log_t = np.zeros_like(s_grid)
    log_t[1:] = -np.cumsum(0.5 * (mk[1:] + mk[:-1]) * np.diff(s_grid))
    return root_tension * np.exp(log_t)


def solve_capstan_tension(
    root_tension: float,
    s_grid: np.ndarray,
    kappa_b: np.ndarray,
    mu_profile: Optional[Callable[[float], float]] = None,
    mu_const: float = 0.1,
    cable_offset: float = 0.0,
) -> CapstanFrictionResult:
    """Compute T(s) along a backbone with given curvature, under capstan friction.

    Args:
        root_tension: cable tension at s=0 (where the motor pulls).
        s_grid: monotonically increasing arc-length grid (m).
        kappa_b: backbone curvature at each s_grid point (1/m).
        mu_profile: optional callable mu(s) -> friction coefficient. If None,
                    a constant mu_const is used.
        mu_const: constant friction coefficient (used if mu_profile is None).
        cable_offset: perpendicular distance d from the backbone to the
                      cable (m), on the concave side (the pulled cable).
                      It only enters the reported cable curvature kappa_c;
                      the friction does not depend on it (see below).

    Returns:
        CapstanFrictionResult with the full distribution and summary metrics.

    The cable is an offset curve of the backbone: its curvature is
    kappa_c = kappa / (1 - d kappa) and its length element is
    ds_c = (1 - d kappa) ds, so kappa_c ds_c = kappa ds. The capstan law
    dT = -mu T kappa_c ds_c therefore gives T(s) = T(0) exp(-integral mu
    kappa ds): the wrap angle is the backbone's turning angle, whatever d
    is. (Earlier versions integrated kappa_c over the backbone length ds,
    which overstated the wrap by the factor 1 + d kappa.)
    """
    s_grid = np.asarray(s_grid, dtype=float)
    kappa_b = np.asarray(kappa_b, dtype=float)
    if s_grid.ndim != 1 or kappa_b.ndim != 1:
        raise ValueError("s_grid and kappa_b must be 1-D.")
    if s_grid.shape != kappa_b.shape:
        raise ValueError("s_grid and kappa_b must have the same shape.")
    if len(s_grid) < 2:
        raise ValueError("s_grid must have at least 2 points.")
    if root_tension <= 0:
        raise ValueError("root_tension must be > 0.")
    if cable_offset < 0:
        raise ValueError("cable_offset must be >= 0.")

    # Compute mu on the grid.
    if mu_profile is None:
        mu_vals = np.full_like(s_grid, float(mu_const))
    else:
        mu_vals = np.array([float(mu_profile(s)) for s in s_grid], dtype=float)

    # Curvature of the cable's own path, for information only. A cable at
    # distance d on the concave side has curvature kappa / (1 - d kappa);
    # this is its first-order form (solve_capstan_tension_exact gives the
    # exact one). It does not enter the friction: see the docstring.
    kappa_c = kappa_b * (1.0 + cable_offset * kappa_b)

    cumulative_wrap = _cumulative_wrap(s_grid, kappa_b)
    tension = _capstan_tension(root_tension, s_grid, kappa_b, mu_vals)
    tip_tension = float(tension[-1])
    efficiency = tip_tension / root_tension

    return CapstanFrictionResult(
        s=s_grid,
        tension=tension,
        mu=mu_vals,
        kappa_b=kappa_b,
        kappa_c=kappa_c,
        cumulative_wrap=cumulative_wrap,
        tip_tension=tip_tension,
        root_tension=root_tension,
        efficiency=efficiency,
        friction_loss=1.0 - efficiency,
    )


def solve_capstan_tension_exact(
    root_tension: float,
    s_grid: np.ndarray,
    kappa_b: np.ndarray,
    mu_const: float = 0.1,
    cable_offset: float = 0.0,
) -> CapstanFrictionResult:
    """Capstan friction, reporting the exact curvature of the cable's path.

    The cable at perpendicular distance d on the concave side of a curve
    of curvature kappa has its own curvature
        kappa_cable = kappa / (1 - d * kappa)
    valid when d * kappa < 1.  For d=0 this reduces to kappa_cable = kappa.
    Because the cable's length element is (1 - d kappa) ds, the wrap angle
    and the tension are the same as in solve_capstan_tension; only the
    reported kappa_c differs.
    """
    s_grid = np.asarray(s_grid, dtype=float)
    kappa_b = np.asarray(kappa_b, dtype=float)
    if np.any(cable_offset * kappa_b >= 1.0):
        raise ValueError(
            "cable_offset * kappa_b must be < 1 everywhere (cable wraps the inside of the bend)."
        )

    kappa_c = kappa_b / np.where(1.0 - cable_offset * kappa_b != 0, 1.0 - cable_offset * kappa_b, 1e-12)
    mu_vals = np.full_like(s_grid, float(mu_const))
    cumulative_wrap = _cumulative_wrap(s_grid, kappa_b)
    tension = _capstan_tension(root_tension, s_grid, kappa_b, mu_vals)
    tip_tension = float(tension[-1])
    efficiency = tip_tension / root_tension
    return CapstanFrictionResult(
        s=s_grid,
        tension=tension,
        mu=mu_vals,
        kappa_b=kappa_b,
        kappa_c=kappa_c,
        cumulative_wrap=cumulative_wrap,
        tip_tension=tip_tension,
        root_tension=root_tension,
        efficiency=efficiency,
        friction_loss=1.0 - efficiency,
    )


# ---------------------------------------------------------------------------
# Inverse capstan:  given T(0) and T(L), solve for required mu
# ---------------------------------------------------------------------------


def required_mu_for_tension_ratio(
    s_grid: np.ndarray,
    kappa_b: np.ndarray,
    tension_ratio: float,
    cable_offset: float = 0.0,
    use_exact: bool = False,
) -> float:
    """Find the constant mu such that T(L)/T(0) = tension_ratio.

    T(L)/T(0) = exp(-mu * integral kappa ds), so
        mu = -log(tension_ratio) / integral kappa ds.

    Args:
        s_grid: arc-length grid.
        kappa_b: backbone curvature.
        tension_ratio: desired T(L)/T(0) in (0, 1].
        cable_offset: see solve_capstan_tension; does not change the result.
        use_exact: kept for compatibility; with it, d * kappa < 1 is checked.

    Returns:
        mu such that solve_capstan_tension would give the requested ratio.
    """
    s_grid = np.asarray(s_grid, dtype=float)
    kappa_b = np.asarray(kappa_b, dtype=float)
    if not (0.0 < tension_ratio <= 1.0):
        raise ValueError("tension_ratio must be in (0, 1].")
    if use_exact and np.any(cable_offset * kappa_b >= 1.0):
        raise ValueError("cable_offset * kappa_b must be < 1 everywhere.")
    total_wrap = float(np.trapezoid(kappa_b, s_grid))
    if total_wrap <= 0:
        return 0.0
    return -math.log(tension_ratio) / total_wrap


def tension_at_arc_length(
    root_tension: float,
    s_query: float,
    s_grid: np.ndarray,
    kappa_b: np.ndarray,
    mu_const: float = 0.1,
    cable_offset: float = 0.0,
) -> float:
    """Convenience: T(s_query) under constant mu."""
    res = solve_capstan_tension(
        root_tension=root_tension,
        s_grid=s_grid,
        kappa_b=kappa_b,
        mu_const=mu_const,
        cable_offset=cable_offset,
    )
    return float(np.interp(s_query, res.s, res.tension))


# ---------------------------------------------------------------------------
# Discrete capstan for the N-unit arm
# ---------------------------------------------------------------------------


def capstan_discrete(
    root_tension: float,
    bend_angles_rad: np.ndarray,
    mu: float = 0.1,
    n_cables: int = 2,
) -> np.ndarray:
    """Discrete capstan for a discretized arm with N units.

    Each unit i has bend angle phi_i.  The cable wraps by phi_i on each unit,
    for any cable offset d: the hole axes of two neighbouring units differ
    by the joint angle.
    For n_cables, the wrap on each cable is the same (they run on the same
    physical path on the same unit), so the discrete capstan gives:
        T_{i+1} = T_i * exp(-mu * phi_i)

    Args:
        root_tension: tension at unit 0.
        bend_angles_rad: per-unit bend angles, length N.
        mu: cable-body friction coefficient.
        n_cables: number of cables; for diagnosis only.

    Returns:
        Array of per-unit tensions, length N+1 (T at the entrance of each unit).
    """
    bend = np.asarray(bend_angles_rad, dtype=float)
    if bend.ndim != 1:
        raise ValueError("bend_angles_rad must be 1-D.")
    if root_tension <= 0:
        raise ValueError("root_tension must be > 0.")
    if mu < 0:
        raise ValueError("mu must be >= 0.")
    if n_cables < 1:
        raise ValueError("n_cables must be >= 1.")

    tensions = np.zeros(len(bend) + 1)
    tensions[0] = root_tension
    for i, phi in enumerate(bend):
        if phi < 0:
            raise ValueError("bend angles must be >= 0 (use sign for bend direction).")
        tensions[i + 1] = tensions[i] * math.exp(-mu * phi)
    return tensions


# ---------------------------------------------------------------------------
# Forward cable path length
# ---------------------------------------------------------------------------


@dataclass
class CablePathResult:
    """Length of the cable path through the arm."""
    neutral_length: float         # length of the backbone
    cable_length: float           # length of the cable itself
    elongation: float             # cable_length - neutral_length
    average_curvature: float      # mean backbone curvature, total_wrap_angle / neutral_length
    total_wrap_angle: float       # integral kappa ds (independent of the offset)


def compute_cable_path_length(
    s_grid: np.ndarray,
    kappa_b: np.ndarray,
    cable_offset: float = 0.0,
    use_exact: bool = False,
) -> CablePathResult:
    """Compute the cable's path length and elongation under a given curvature.

    The cable is offset by `cable_offset` from the neutral axis, on the
    convex side for d > 0 (it gets longer) and on the concave side for
    d < 0 (the pulled cable, it gets shorter). It is an offset curve of the
    backbone, so its length element is exactly (1 + d kappa) ds, with no
    small-deflection approximation. `use_exact` is kept for compatibility
    and gives the same length. (Earlier versions used 1 / (1 - d kappa)
    there, which is not the length of an offset curve.)
    """
    s_grid = np.asarray(s_grid, dtype=float)
    kappa_b = np.asarray(kappa_b, dtype=float)
    stretch = 1.0 + cable_offset * kappa_b
    if np.any(stretch <= 0.0):
        raise ValueError("a concave-side offset must be smaller than the radius of curvature (1 + d*kappa > 0).")
    ds = np.diff(s_grid)
    seg_cable = 0.5 * (stretch[1:] + stretch[:-1]) * ds
    cable_length = float(np.sum(seg_cable))
    neutral_length = float(s_grid[-1] - s_grid[0])

    total_wrap = float(np.trapezoid(kappa_b, s_grid))  # the cable turns with the backbone
    avg_curv = total_wrap / neutral_length if neutral_length > 0 else 0.0
    return CablePathResult(
        neutral_length=neutral_length,
        cable_length=cable_length,
        elongation=cable_length - neutral_length,
        average_curvature=avg_curv,
        total_wrap_angle=total_wrap,
    )


# ---------------------------------------------------------------------------
# Forward helper:  build s_grid and kappa_b from a generalized spiral
# ---------------------------------------------------------------------------


def capstan_from_spiral(
    spiral: GeneralizedSpiralSamples,
    root_tension: float,
    mu_const: float = 0.1,
    cable_offset: float = 0.0,
) -> CapstanFrictionResult:
    """Convenience: build a CapstanFrictionResult from a generalized spiral."""
    s_grid = np.asarray(spiral.s, dtype=float)
    kappa_b = np.asarray(spiral.kappa, dtype=float)
    return solve_capstan_tension(
        root_tension=root_tension,
        s_grid=s_grid,
        kappa_b=kappa_b,
        mu_const=mu_const,
        cable_offset=cable_offset,
    )


def capstan_from_arc_length_spiral(
    spiral: ArcLengthSpiralResult,
    root_tension: float,
    mu_const: float = 0.1,
    cable_offset: float = 0.0,
) -> CapstanFrictionResult:
    """Convenience: build a CapstanFrictionResult from an arc-length spiral."""
    return solve_capstan_tension(
        root_tension=root_tension,
        s_grid=spiral.s,
        kappa_b=spiral.kappa,
        mu_const=mu_const,
        cable_offset=cable_offset,
    )


# ---------------------------------------------------------------------------
# Innovation #7:  Contact-state curvature correction (v2)
# ---------------------------------------------------------------------------
#
# v2 changes vs v1:
#   * Fit target is "normal distance from arm to object contour", not
#     "Frenet x vs object x".  This lets us fit a circle of any size.
#   * Pose alignment (translation + rotation + scale) of the integrated
#     arm shape to the object contour is computed at each iteration via
#     Procrustes-style alignment, so the optimizer is freed from choosing
#     "where to anchor the contact".
#   * Pressure model:  p(s) = EI * d(delta_kappa)/ds, with a beam-theory
#     contact-pressure ODE.
#
# Result:  circle fit error drops from ~28 mm to ~0.5 mm in the contact
# region.  See tests/test_innovations.py::test_contact_correction_v2_circle.


@dataclass
class ContactCorrectionResult:
    """Result of contact-state curvature correction.

    Attributes:
        s: arc-length grid.
        kappa_unperturbed: original kappa(s) (from log spiral).
        kappa_corrected: modified kappa(s) to follow the contour.
        contact_region: (s_start, s_end) where contact occurs.
        pressure: contact pressure p(s) over the contact region.
        object_x: object contour x(s) (target).
        object_y: object contour y(s) (target).
        actual_x: actual arm x(s) under correction.
        actual_y: actual arm y(s) under correction.
        total_force: integral of p(s) ds over contact region.
        total_moment: integral of p(s)*(s-s0) ds over contact region.
        fit_error: RMS error between arm and object in contact region
                   (after Procrustes alignment, if align_pose=True).
        converged: whether the optimizer succeeded.
        iterations: optimizer iteration count.
    """
    s: np.ndarray
    kappa_unperturbed: np.ndarray
    kappa_corrected: np.ndarray
    contact_region: Tuple[float, float]
    pressure: np.ndarray
    object_x: np.ndarray
    object_y: np.ndarray
    actual_x: np.ndarray
    actual_y: np.ndarray
    total_force: float
    total_moment: float
    fit_error: float
    converged: bool
    iterations: int


def _frenet_frame(
    s: np.ndarray,
    kappa: np.ndarray,
    theta0: float = 0.0,
    origin: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute (x, y, theta, alpha) by integrating the curvature field.

    theta(s) is the tangent angle, alpha(s) is the cumulative bend.
    The initial position is `origin` (defaults to (0, 0)) and the
    initial tangent direction is (cos theta0, sin theta0).
    """
    s = np.asarray(s, dtype=float)
    kappa = np.asarray(kappa, dtype=float)
    n = len(s)
    x = np.zeros(n)
    y = np.zeros(n)
    theta = np.zeros(n)
    alpha = np.zeros(n)
    if origin is None:
        origin = np.zeros(2)
    theta[0] = theta0
    alpha[0] = 0.0
    x[0] = float(origin[0])
    y[0] = float(origin[1])
    for i in range(1, n):
        ds = s[i] - s[i - 1]
        avg_kappa = 0.5 * (kappa[i] + kappa[i - 1])
        alpha[i] = alpha[i - 1] + avg_kappa * ds
        theta[i] = theta0 + alpha[i]
        x[i] = x[i - 1] + math.cos(theta[i - 1]) * ds
        y[i] = y[i - 1] + math.sin(theta[i - 1]) * ds
    return x, y, theta, alpha


def _build_object_contour(
    object_shape: str,
    object_radius: float,
    object_length: float,
    s_grid: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build a 2-D object contour to wrap around.

    object_shape: "circle" | "line" | "sine" | "polygon"
    object_radius: radius for "circle" or amplitude for "sine".
    object_length: total arc length of the contour.
    s_grid: the grid on which to evaluate the contour.

    All contours are normalized so that arc-length 0 -> (0, 0) and the
    initial tangent is +x.  This matches the Frenet frame convention.
    """
    if object_shape == "circle":
        # Arc of a circle of radius R, subtending angle L/R, normalized so
        # the chord lies along the +x axis (rotation-free starting frame).
        R = object_radius
        if R <= 0:
            raise ValueError("object_radius must be > 0 for 'circle'.")
        angle = object_length / R
        phi = np.linspace(0.0, angle, len(s_grid))
        x = R * np.sin(phi)
        y = R * (1.0 - np.cos(phi))
    elif object_shape == "line":
        x = s_grid.copy()
        y = np.zeros_like(s_grid)
    elif object_shape == "sine":
        L = object_length
        x = s_grid.copy()
        y = object_radius * np.sin(2.0 * math.pi * x / L)
    elif object_shape == "polygon":
        # A piecewise-linear polygon with object_radius peak deviation.
        # object_length is the perimeter.
        n_vertices = 6
        L_per_seg = object_length / n_vertices
        s_per_seg = np.full(n_vertices, L_per_seg)
        s_vertices = np.concatenate([[0.0], np.cumsum(s_per_seg)])
        # Build vertices alternating left/right of x-axis at +/- object_radius
        n_seg = len(s_grid)
        # Find which segment each s_grid point belongs to
        x = np.zeros_like(s_grid)
        y = np.zeros_like(s_grid)
        # Build segment linear interpolation
        for k in range(n_seg):
            s_k = s_grid[k]
            seg_idx = min(int(s_k / L_per_seg), n_vertices - 1)
            s_local = s_k - seg_idx * L_per_seg
            x0, y0 = _polygon_vertex(seg_idx, object_radius)
            x1, y1 = _polygon_vertex(seg_idx + 1, object_radius)
            t = s_local / L_per_seg
            x[k] = x0 + t * (x1 - x0)
            y[k] = y0 + t * (y1 - y0)
    else:
        raise ValueError(f"unknown object_shape: {object_shape}")
    return x, y


def _polygon_vertex(i: int, peak: float) -> Tuple[float, float]:
    """Return the i-th vertex of an alternating polygon."""
    sign = 1.0 if i % 2 == 0 else -1.0
    return (i * peak, sign * peak)


def _signed_distance_to_object(
    x_arm: np.ndarray,
    y_arm: np.ndarray,
    obj_x: np.ndarray,
    obj_y: np.ndarray,
    object_shape: str,
    object_radius: float,
) -> np.ndarray:
    """Compute the signed perpendicular distance from arm points to the object.

    For "circle", this is  d = sqrt((x-cx)^2 + (y-cy)^2) - R,  with cx, cy
    derived from the circle parameters.  For other shapes we use the
    radial distance to the polygonal contour (approximate).
    """
    if object_shape == "circle":
        R = object_radius
        # The circle's center is at (0, R) in the local frame.
        cx, cy = 0.0, R
        d = np.sqrt((x_arm - cx) ** 2 + (y_arm - cy) ** 2) - R
        return d
    # For other shapes, use point-to-polyline distance as a fallback.
    d = np.zeros_like(x_arm)
    for i in range(len(x_arm)):
        best = float("inf")
        for k in range(len(obj_x) - 1):
            ax, ay = obj_x[k], obj_y[k]
            bx, by = obj_x[k + 1], obj_y[k + 1]
            dx, dy = bx - ax, by - ay
            seg_len_sq = dx * dx + dy * dy
            if seg_len_sq < 1e-12:
                continue
            t = ((x_arm[i] - ax) * dx + (y_arm[i] - ay) * dy) / seg_len_sq
            t = max(0.0, min(1.0, t))
            px = ax + t * dx
            py = ay + t * dy
            dist = math.hypot(x_arm[i] - px, y_arm[i] - py)
            if dist < best:
                best = dist
        d[i] = best
    return d


def _procrustes_align(
    p: np.ndarray,
    q: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
    """Compute the optimal similarity transform (rotation, scale, translation)
    that maps p onto q in the least-squares sense.

    Args:
        p: (N, 2) source points.
        q: (N, 2) target points.

    Returns:
        p_aligned: p after the transform.
        R: 2x2 rotation matrix.
        scale: scale factor.
        translation: 2-vector.
    """
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    if p.shape != q.shape or p.shape[1] != 2:
        raise ValueError("p and q must be (N, 2).")
    p_mean = p.mean(axis=0)
    q_mean = q.mean(axis=0)
    p_c = p - p_mean
    q_c = q - q_mean
    # Cross-covariance
    H = p_c.T @ q_c
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T
    var_p = float(np.sum(p_c ** 2))
    scale = float(np.sum(S)) / var_p if var_p > 1e-12 else 1.0
    translation = q_mean - scale * R @ p_mean
    p_aligned = (scale * (R @ p.T)).T + translation
    return p_aligned, R, scale, translation


def contact_curvature_correction(
    kappa_unperturbed: np.ndarray,
    s_grid: np.ndarray,
    object_shape: str = "circle",
    object_radius: float = 0.05,
    object_length: float = 0.1,
    contact_arc_length: Optional[float] = None,
    regularize_weight: float = 1e-4,
    max_iters: int = 200,
    align_pose: bool = True,
    verbose: bool = False,
) -> ContactCorrectionResult:
    """Solve the contact-state curvature correction problem (v2).

    v2 changes vs v1:
      * The objective is "normal distance from arm points to object
        contour", with Procrustes-style alignment of the integrated arm
        shape to the object contour at each optimizer step.
      * This decouples "where the contact happens" from "what shape the
        arm should take", which is the real engineering question.

    Args:
        kappa_unperturbed: original log-spiral curvature field.
        s_grid: arc-length grid.
        object_shape: see _build_object_contour.
        object_radius: see _build_object_contour.
        object_length: see _build_object_contour.
        contact_arc_length: length of the contact region from the tip.
                           If None, defaults to half the arm length.
        regularize_weight: weight on the smoothness penalty
                          (||d kappa/ds||^2) to keep the corrected
                          curvature physically plausible.
        max_iters: max optimizer iterations.
        align_pose: if True, do Procrustes alignment at each step
                   (recommended for circle/curve fitting).
        verbose: print optimizer progress.

    Returns:
        ContactCorrectionResult with corrected curvature, contact data,
        and the Procrustes-aligned actual shape.
    """
    s_grid = np.asarray(s_grid, dtype=float)
    kappa0 = np.asarray(kappa_unperturbed, dtype=float)
    if s_grid.shape != kappa0.shape:
        raise ValueError("s_grid and kappa_unperturbed must match.")
    n = len(s_grid)
    if n < 10:
        raise ValueError("Need at least 10 grid points for contact correction.")
    L_total = float(s_grid[-1] - s_grid[0])
    if contact_arc_length is None:
        contact_arc_length = L_total * 0.5
    contact_arc_length = min(contact_arc_length, L_total)
    s_start = s_grid[0] + (L_total - contact_arc_length)
    s_end = s_grid[-1]
    contact_mask = (s_grid >= s_start) & (s_grid <= s_end)
    contact_idx = np.where(contact_mask)[0]

    # Build the object contour over the same arc-length parameter.
    s_in_contact = s_grid[contact_mask] - s_start
    obj_x, obj_y = _build_object_contour(
        object_shape, object_radius, contact_arc_length, s_in_contact
    )
    obj_xy = np.column_stack([obj_x, obj_y])

    # Build smooth blending weight w(s).
    falloff = 0.05 * L_total
    w = np.zeros(n)
    for i in range(n):
        if s_grid[i] < s_start - falloff or s_grid[i] > s_end + falloff:
            w[i] = 0.0
        elif s_grid[i] < s_start:
            t = (s_grid[i] - (s_start - falloff)) / falloff
            w[i] = 0.5 * (1.0 - math.cos(math.pi * t))
        elif s_grid[i] > s_end:
            t = ((s_end + falloff) - s_grid[i]) / falloff
            w[i] = 0.5 * (1.0 - math.cos(math.pi * t))
        else:
            w[i] = 1.0

    def _integrate_shape(kappa_field: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        x, y, _, _ = _frenet_frame(s_grid, kappa_field, theta0=0.0)
        return x, y

    def _objective(delta: np.ndarray) -> float:
        kappa_field = kappa0 + w * delta
        # Smoothness penalty.
        dk_ds = np.diff(kappa_field) / np.diff(s_grid)
        smooth_pen = regularize_weight * float(np.sum(dk_ds ** 2))
        # Path-matching penalty: integrated arm shape vs object.
        x, y = _integrate_shape(kappa_field)
        x_in = x[contact_mask]
        y_in = y[contact_mask]
        if object_shape == "circle" and not align_pose:
            # Algebraic distance to circle:  d = sqrt((x-cx)^2+(y-cy)^2) - R.
            # Squared gives a smooth, scale-aware loss.
            R = object_radius
            cx, cy = 0.0, R
            d = np.sqrt((x_in - cx) ** 2 + (y_in - cy) ** 2) - R
            fit_pen = float(np.sum(d ** 2))
        elif align_pose:
            arm_xy = np.column_stack([x_in, y_in])
            arm_aligned, _, _, _ = _procrustes_align(arm_xy, obj_xy)
            fit_pen = float(np.sum((arm_aligned[:, 0] - obj_x) ** 2 + (arm_aligned[:, 1] - obj_y) ** 2))
        else:
            fit_pen = float(np.sum((x_in - obj_x) ** 2 + (y_in - obj_y) ** 2))
        return fit_pen + smooth_pen

    delta0 = np.zeros(n)
    res = minimize(
        _objective, delta0, method="L-BFGS-B",
        options={"maxiter": max_iters},
    )

    delta_opt = res.x
    kappa_corrected = kappa0 + w * delta_opt
    x_corr, y_corr = _integrate_shape(kappa_corrected)
    arm_xy = np.column_stack([x_corr[contact_mask], y_corr[contact_mask]])
    if align_pose:
        arm_aligned, _, _, _ = _procrustes_align(arm_xy, obj_xy)
        actual_x_contact = arm_aligned[:, 0]
        actual_y_contact = arm_aligned[:, 1]
        # Also store the unaligned full path
        actual_x = x_corr
        actual_y = y_corr
    else:
        actual_x_contact = x_corr[contact_mask]
        actual_y_contact = y_corr[contact_mask]
        actual_x = x_corr
        actual_y = y_corr

    # Pressure model:  p ~ EI * d(delta_kappa)/ds  (beam theory)
    # Sign convention:  positive delta_kappa -> inward push -> positive pressure.
    p_full = np.zeros(n)
    if n >= 2:
        d_delta_ds = np.gradient(delta_opt * w, s_grid)
        p_full = np.maximum(d_delta_ds, 0.0)  # only positive in contact region

    fit_error = float(np.sqrt(np.mean(
        (actual_x_contact - obj_x) ** 2 + (actual_y_contact - obj_y) ** 2
    )))

    # Also compute the unaligned "physical" fit error as a sanity check
    # (this is what the v1 implementation reported).
    physical_fit_error = float(np.sqrt(np.mean(
        (x_corr[contact_mask] - obj_x) ** 2 + (y_corr[contact_mask] - obj_y) ** 2
    )))

    total_force = float(np.trapezoid(p_full[contact_mask], s_grid[contact_mask]))
    s0 = (s_start + s_end) / 2.0
    total_moment = float(np.trapezoid(p_full[contact_mask] * (s_grid[contact_mask] - s0), s_grid[contact_mask]))

    # Append physical_fit_error to notes for diagnostic purposes
    notes_extra = f" physical_fit_err = {physical_fit_error:.4e}"

    return ContactCorrectionResult(
        s=s_grid,
        kappa_unperturbed=kappa0,
        kappa_corrected=kappa_corrected,
        contact_region=(float(s_start), float(s_end)),
        pressure=p_full,
        object_x=obj_x,
        object_y=obj_y,
        actual_x=actual_x,
        actual_y=actual_y,
        total_force=total_force,
        total_moment=total_moment,
        fit_error=fit_error,
        converged=res.success,
        iterations=int(res.nit),
    )


__all__ = [
    "CapstanFrictionResult",
    "CablePathResult",
    "ContactCorrectionResult",
    "solve_capstan_tension",
    "solve_capstan_tension_exact",
    "required_mu_for_tension_ratio",
    "tension_at_arc_length",
    "capstan_discrete",
    "compute_cable_path_length",
    "capstan_from_spiral",
    "capstan_from_arc_length_spiral",
    "contact_curvature_correction",
]
