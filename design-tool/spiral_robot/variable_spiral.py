"""
Generalized spiral with variable pitch b(theta) or b(s).

Extends the constant-b logarithmic spiral of SpiRobs (Wang/Freris/Wei 2024)
to allow a position-dependent pitch b along the curve. This breaks the
self-similarity constraint and decouples load capacity (favored by large b)
from dexterity (favored by small b).

Two parameterizations are supported:
  * b(theta): b is a function of the polar angle theta. Direct integration
    in the original polar form.
  * b(s): b is a function of arc length s. More engineering-friendly
    (specify b at root and tip, interpolate in between). Requires solving
    a coupled ODE in (r, theta, s).

The constant-b logarithmic spiral is the special case b(theta) = const,
which is recovered exactly.

Key properties:
  * Polar tangent angle psi = arctan(1/b)
  * Curvature kappa = sin(psi) / r = 1 / (r * sqrt(1 + b^2))
  * For constant b: r(s) = a + b/sqrt(1+b^2) * s  (linear in s)
  * For constant b: kappa(s) = 1 / ((a + c*s) * sqrt(1+b^2))  (paper Eq.)

References:
  * Wang, Freris, Wei, Device 2024, arXiv:2303.09861
  * OpenSpiRobs design tool, design-tool/spiral_robot/spiral.py
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple, Union

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import interp1d

# A b-profile is any callable mapping a float to a float.
BProfile = Union[float, Callable[[float], float]]


def _resolve_b(b: BProfile) -> Callable[[float], float]:
    """Normalize a b argument to a callable b(theta)."""
    if callable(b):
        return b
    val = float(b)
    return lambda _t: val


def _polar_curvature(
    b: np.ndarray,
    r: np.ndarray,
    db_dtheta: np.ndarray,
) -> np.ndarray:
    """Exact curvature of a spiral whose pitch is b(theta).

    The exact curvature of a polar curve r(theta) is

        kappa = (r^2 + 2 r'^2 - r r'') / (r^2 + r'^2)^(3/2)

    With the pitch b = r'/r (i.e. dr/dtheta = b*r) this reduces to

        kappa = (1 + b^2 - db/dtheta) / (r * (1 + b^2)^(3/2))

    For a *constant* pitch db/dtheta vanishes and this becomes the
    paper's kappa = 1/(r*sqrt(1+b^2)).  For a varying pitch the
    derivative term matters: dropping it makes the reported curvature
    wrong by tens of percent, which propagates into the capstan and
    contact models.

    Args:
        b: pitch at each sample.
        r: radius at each sample.
        db_dtheta: pitch derivative with respect to the polar angle.

    Returns:
        The curvature at each sample.
    """
    b = np.asarray(b, dtype=float)
    r = np.asarray(r, dtype=float)
    denom = 1.0 + b * b
    safe_r = np.where(r < 1e-12, 1e-12, r)
    return (denom - db_dtheta) / (safe_r * denom ** 1.5)


def _b_derivative(
    b_values: np.ndarray,
    parameter: np.ndarray,
) -> np.ndarray:
    """Numerical derivative of a sampled profile against its parameter.

    Uses second-order accurate central differences in the interior and
    one-sided differences at the ends.
    """
    parameter = np.asarray(parameter, dtype=float)
    b_values = np.asarray(b_values, dtype=float)
    return np.gradient(b_values, parameter)


def _resolve_b_of_s(b: BProfile) -> Callable[[float], float]:
    """Normalize a b argument to a callable b(s) for arc-length parameterization."""
    if callable(b):
        return b
    val = float(b)
    return lambda _s: val


@dataclass(frozen=True)
class GeneralizedSpiralSamples:
    """Discrete samples of a generalized spiral.

    All lists have the same length. theta[i] is the polar angle,
    s[i] is the arc length from theta_start, r[i] is the polar radius,
    x[i], y[i] are Cartesian coordinates, b[i] is the local pitch,
    kappa[i] is the local curvature, and psi[i] is the polar tangent angle.
    """
    theta: List[float]
    s: List[float]
    r: List[float]
    x: List[float]
    y: List[float]
    b: List[float]
    kappa: List[float]
    psi: List[float]

    def as_arrays(self) -> dict:
        return {
            "theta": np.array(self.theta),
            "s": np.array(self.s),
            "r": np.array(self.r),
            "x": np.array(self.x),
            "y": np.array(self.y),
            "b": np.array(self.b),
            "kappa": np.array(self.kappa),
            "psi": np.array(self.psi),
        }


# ---------------------------------------------------------------------------
# Direct polar integration:  given b(theta), integrate r(theta) and s(theta).
# ---------------------------------------------------------------------------

def sample_generalized_spiral(
    a: float,
    b: BProfile,
    theta_start: float = 0.0,
    theta_end: float = 4.0 * math.pi,
    dtheta: float = math.pi / 6.0,
) -> GeneralizedSpiralSamples:
    """Sample a generalized spiral with b given as a function of theta.

    Solves the polar ODEs:
        dr/dtheta = b(theta) * r
        ds/dtheta = r * sqrt(1 + b(theta)^2)
        dpsi/dtheta = -1   (tangent angle change is -dtheta in local frame)
    by simple forward Euler on a fine grid.

    Args:
        a: radius at theta_start. r(theta_start) = a * exp(integral_0..0) = a.
        b: pitch profile, either a constant or a callable b(theta).
        theta_start: starting polar angle.
        theta_end: ending polar angle.
        dtheta: integration step in theta.

    Returns:
        GeneralizedSpiralSamples with all the per-sample geometric quantities.
    """
    if a <= 0:
        raise ValueError("a must be > 0.")
    if dtheta <= 0:
        raise ValueError("dtheta must be > 0.")
    if theta_end <= theta_start:
        raise ValueError("theta_end must be > theta_start.")

    b_fn = _resolve_b(b)

    # Use 20x refinement for integration accuracy, then resample.
    # We use the exact discrete formula  r_{i+1} = r_i * exp(b(t_i) * dtheta)
    # which is the analytical solution for a piecewise-constant b.
    # For accuracy when b is rapidly varying, we use the trapezoidal
    # approximation in log-r:  log r_{i+1} - log r_i = average b * dtheta
    # which is O(dtheta^2) accurate (vs O(dtheta) for the left-point rule).
    refine = 20
    fine_dtheta = dtheta / refine

    n_fine = int(math.ceil((theta_end - theta_start) / fine_dtheta)) + 1
    theta_fine = np.linspace(theta_start, theta_end, n_fine)

    r_fine = np.zeros(n_fine)
    s_fine = np.zeros(n_fine)
    r_fine[0] = a
    s_fine[0] = 0.0

    b_fine = np.array([float(b_fn(t)) for t in theta_fine], dtype=float)
    for i in range(n_fine - 1):
        t = theta_fine[i]
        b_t = b_fine[i]
        b_next = b_fine[i + 1]
        # Polar step:  log r_{i+1} = log r_i + (b_i + b_{i+1})/2 * dtheta
        avg_b = 0.5 * (b_t + b_next)
        r_fine[i + 1] = r_fine[i] * math.exp(avg_b * fine_dtheta)
        # Arc length step:  trapezoidal in r * sqrt(1+b^2)
        stretch_t = r_fine[i] * math.sqrt(1.0 + b_t * b_t)
        stretch_next = r_fine[i + 1] * math.sqrt(1.0 + b_next * b_next)
        s_fine[i + 1] = s_fine[i] + 0.5 * (stretch_t + stretch_next) * fine_dtheta

    # Resample at the requested grid (every refine-th fine sample)
    idx = np.arange(0, n_fine, refine)
    if idx[-1] != n_fine - 1:
        idx = np.append(idx, n_fine - 1)

    theta = theta_fine[idx]
    r = r_fine[idx]
    s = s_fine[idx]
    b_vals = np.array([float(b_fn(t)) for t in theta])
    psi = np.arctan(1.0 / np.where(np.abs(b_vals) < 1e-12, 1e-12, b_vals))
    kappa = _polar_curvature(b_vals, r, _b_derivative(b_vals, theta))
    x = r * np.cos(theta)
    y = r * np.sin(theta)

    return GeneralizedSpiralSamples(
        theta=theta.tolist(),
        s=s.tolist(),
        r=r.tolist(),
        x=x.tolist(),
        y=y.tolist(),
        b=b_vals.tolist(),
        kappa=kappa.tolist(),
        psi=psi.tolist(),
    )


# ---------------------------------------------------------------------------
# Arc-length parameterization:  given b(s), solve a coupled ODE in (r, theta, s).
# ---------------------------------------------------------------------------

@dataclass
class ArcLengthSpiralResult:
    """Result of arc-length-parameterized spiral sampling."""
    s: np.ndarray
    r: np.ndarray
    theta: np.ndarray
    x: np.ndarray
    y: np.ndarray
    b: np.ndarray
    kappa: np.ndarray
    psi: np.ndarray
    total_length: float
    final_theta: float


def sample_arc_length_spiral(
    b_of_s: BProfile,
    r0: float,
    theta0: float = 0.0,
    s_max: float = 1.0,
    ds: float = 1e-4,
    rtol: float = 1e-8,
    atol: float = 1e-10,
) -> ArcLengthSpiralResult:
    """Sample a spiral parameterized by arc length, with b given as b(s).

    Solves the coupled ODEs (theta as the integration variable, s as the
    accumulated arc length):
        dr/ds    = b(s) / sqrt(1 + b(s)^2)
        dtheta/ds = 1 / (r * sqrt(1 + b(s)^2))

    Args:
        b_of_s: pitch profile, either a constant or a callable b(s).
        r0: initial radius at s=0.
        theta0: initial polar angle at s=0.
        s_max: total arc length to integrate up to.
        ds: target grid spacing for output samples.
        rtol, atol: tolerances for the ODE solver.

    Returns:
        ArcLengthSpiralResult with per-sample quantities and totals.
    """
    if r0 <= 0:
        raise ValueError("r0 must be > 0.")
    if s_max <= 0:
        raise ValueError("s_max must be > 0.")
    if ds <= 0:
        raise ValueError("ds must be > 0.")

    b_fn = _resolve_b_of_s(b_of_s)

    def _rhs(s: float, y: np.ndarray) -> List[float]:
        r, theta = y
        b_s = float(b_fn(s))
        denom = math.sqrt(1.0 + b_s * b_s)
        if r < 1e-12:
            r = 1e-12
        dr_ds = b_s / denom
        dtheta_ds = 1.0 / (r * denom)
        return [dr_ds, dtheta_ds]

    sol = solve_ivp(
        _rhs,
        t_span=(0.0, s_max),
        y0=[r0, theta0],
        method="RK45",
        t_eval=np.arange(0.0, s_max + 0.5 * ds, ds),
        rtol=rtol,
        atol=atol,
        max_step=ds * 10.0,
    )
    if not sol.success:
        raise RuntimeError(f"ODE integration failed: {sol.message}")

    s = sol.t
    r = sol.y[0]
    theta = sol.y[1]
    b_vals = np.array([float(b_fn(si)) for si in s])
    psi = np.arctan(1.0 / np.where(np.abs(b_vals) < 1e-12, 1e-12, b_vals))
    # The pitch is given as b(s), but the curvature formula needs db/dtheta.
    # Since ds/dtheta = r*sqrt(1+b^2), we have
    #     db/dtheta = (db/ds) * r * sqrt(1 + b^2).
    db_ds = _b_derivative(b_vals, s)
    db_dtheta = db_ds * r * np.sqrt(1.0 + b_vals * b_vals)
    kappa = _polar_curvature(b_vals, r, db_dtheta)
    x = r * np.cos(theta)
    y = r * np.sin(theta)

    return ArcLengthSpiralResult(
        s=s,
        r=r,
        theta=theta,
        x=x,
        y=y,
        b=b_vals,
        kappa=kappa,
        psi=psi,
        total_length=float(s[-1]),
        final_theta=float(theta[-1]),
    )


# ---------------------------------------------------------------------------
# Convenience constructors for common b(s) profiles.
# ---------------------------------------------------------------------------

def linear_b_of_s(b_root: float, b_tip: float) -> Callable[[float], float]:
    """b(s) interpolates linearly between b_root at s=0 and b_tip at s=L.

    Usage:
        >>> b_fn = linear_b_of_s(b_root=0.30, b_tip=0.10)
        >>> result = sample_arc_length_spiral(b_fn, r0=..., s_max=...)
    Note: b_tip is a function value; total length L is set by the caller.
    """
    if b_root <= 0 or b_tip <= 0:
        raise ValueError("b_root and b_tip must be > 0.")
    slope = b_tip - b_root

    def b_s(s_norm: float) -> float:
        # s_norm in [0, 1] is the design-time normalized coordinate.
        # The caller is responsible for the actual arc-length mapping.
        return b_root + slope * s_norm
    return b_s


def linear_b_of_s_with_length(
    b_root: float, b_tip: float, total_length: float
) -> Callable[[float], float]:
    """b(s) interpolates linearly between b_root at s=0 and b_tip at s=L."""
    if total_length <= 0:
        raise ValueError("total_length must be > 0.")
    slope = (b_tip - b_root) / total_length

    def b_s(s: float) -> float:
        if s < 0:
            return b_root
        if s > total_length:
            return b_tip
        return b_root + slope * s
    return b_s


def clamped_b_of_s(b_root: float, b_tip: float, total_length: float) -> Callable[[float], float]:
    """Like linear_b_of_s_with_length but with monotonic b(s) in [b_min, b_max]."""
    if b_root <= 0 or b_tip <= 0:
        raise ValueError("b_root and b_tip must be > 0.")
    if total_length <= 0:
        raise ValueError("total_length must be > 0.")
    b_min = min(b_root, b_tip)
    b_max = max(b_root, b_tip)
    slope = (b_tip - b_root) / total_length

    def b_s(s: float) -> float:
        if s < 0:
            return b_root
        if s > total_length:
            return b_tip
        val = b_root + slope * s
        return max(b_min, min(b_max, val))
    return b_s


# ---------------------------------------------------------------------------
# Non-uniform / adaptive discretization:  choose dtheta(theta) so that
# every unit covers approximately the same arc length, or so that
# high-curvature regions get finer sampling.
# ---------------------------------------------------------------------------


def adaptive_dtheta(
    b_of_theta: BProfile,
    a: float,
    theta_start: float,
    theta_end: float,
    n_units: int,
    mode: str = "iso_arc",
    min_dtheta: float = 1e-4,
    max_dtheta: float = 2.0 * math.pi,
) -> List[float]:
    """Choose a non-uniform grid {theta_k} with prescribed total step count.

    Two modes:
      * "iso_arc":  each unit covers the same arc length (constant-arc
                    sampling).  Best for uniform fabrication density.
      * "iso_curvature":  each unit covers the same curvature.  Best for
                    the tip-first bending model where the tip bends most.

    Returns:
        List of (n_units+1) arc-length step sizes dtheta_k.  Sum equals
        (theta_end - theta_start).
    """
    if n_units < 1:
        raise ValueError("n_units must be >= 1.")
    if theta_end <= theta_start:
        raise ValueError("theta_end must be > theta_start.")
    if mode not in ("iso_arc", "iso_curvature"):
        raise ValueError(f"unknown mode: {mode}")

    b_fn = _resolve_b(b_of_theta)
    # Build a fine grid and compute arc length / curvature density.
    fine_n = 20000
    theta_fine = np.linspace(theta_start, theta_end, fine_n)
    b_fine = np.array([float(b_fn(t)) for t in theta_fine])
    # Arc-length density:  dL/dtheta = r(t) * sqrt(1+b(t)^2)
    r_fine = a * np.exp(np.cumsum(0.5 * (b_fine[1:] + b_fine[:-1]) * np.diff(theta_fine)))
    r_fine = np.concatenate([[a], r_fine])
    stretch_fine = r_fine * np.sqrt(1.0 + b_fine ** 2)
    arc_density = stretch_fine  # dL/dtheta
    curv_density = 1.0 / np.maximum(r_fine * np.sqrt(1.0 + b_fine ** 2), 1e-12)

    if mode == "iso_arc":
        # Cumulative arc length on the fine grid.
        cum_arc = np.concatenate([[0.0], np.cumsum(0.5 * (arc_density[1:] + arc_density[:-1]) * np.diff(theta_fine))])
        target_arc_per_unit = cum_arc[-1] / n_units
        # Find theta_k such that cum_arc(theta_k) = k * target_arc_per_unit.
        dtheta_k = []
        for k in range(1, n_units + 1):
            target = k * target_arc_per_unit
            idx = int(np.searchsorted(cum_arc, target))
            if idx >= len(theta_fine):
                dtheta_k.append(max_dtheta)
                continue
            # Linear interpolate
            t0 = cum_arc[idx - 1] if idx > 0 else 0.0
            t1 = cum_arc[idx]
            if t1 - t0 < 1e-12:
                dtheta_k.append(max_dtheta)
                continue
            theta_k = theta_fine[idx - 1] + (target - t0) / (t1 - t0) * (theta_fine[idx] - theta_fine[idx - 1])
            dtheta_k.append(theta_k - sum(dtheta_k))
        dtheta_k = [max(min_dtheta, min(max_dtheta, x)) for x in dtheta_k]
        return dtheta_k

    # iso_curvature:  each unit covers the same integral of curvature.
    cum_curv = np.concatenate([[0.0], np.cumsum(0.5 * (curv_density[1:] + curv_density[:-1]) * np.diff(theta_fine))])
    target_curv_per_unit = cum_curv[-1] / n_units
    dtheta_k = []
    for k in range(1, n_units + 1):
        target = k * target_curv_per_unit
        idx = int(np.searchsorted(cum_curv, target))
        if idx >= len(theta_fine):
            dtheta_k.append(max_dtheta)
            continue
        t0 = cum_curv[idx - 1] if idx > 0 else 0.0
        t1 = cum_curv[idx]
        if t1 - t0 < 1e-12:
            dtheta_k.append(max_dtheta)
            continue
        theta_k = theta_fine[idx - 1] + (target - t0) / (t1 - t0) * (theta_fine[idx] - theta_fine[idx - 1])
        dtheta_k.append(theta_k - sum(dtheta_k))
    dtheta_k = [max(min_dtheta, min(max_dtheta, x)) for x in dtheta_k]
    return dtheta_k


def sample_generalized_spiral_adaptive(
    a: float,
    b: BProfile,
    theta_start: float = 0.0,
    theta_end: float = 4.0 * math.pi,
    n_units: int = 12,
    mode: str = "iso_arc",
    refine: int = 50,
) -> GeneralizedSpiralSamples:
    """Sample a generalized spiral with adaptive (non-uniform) dtheta_k.

    Args:
        a: log-spiral parameter.
        b: pitch profile (constant or callable).
        theta_start: starting polar angle.
        theta_end: ending polar angle.
        n_units: number of units to use (controls total step count).
        mode: "iso_arc" or "iso_curvature" (see adaptive_dtheta).

    Returns:
        GeneralizedSpiralSamples.  The fields theta, s, r, etc. all have
        length (n_units * refine + 1); the outer-level "unit" boundaries
        are stored implicitly via the cumulative theta spacing.
    """
    if a <= 0:
        raise ValueError("a must be > 0.")
    if n_units < 1:
        raise ValueError("n_units must be >= 1.")

    b_fn = _resolve_b(b)
    dtheta_k = adaptive_dtheta(
        b, a=a, theta_start=theta_start, theta_end=theta_end,
        n_units=n_units, mode=mode,
    )

    refine = 10
    n_fine = sum(refine * int(round(dt / (theta_end - theta_start) * refine * n_units)) for dt in dtheta_k) + 1
    # Easier: build the theta grid by walking the dtheta_k with refine sub-steps.
    theta_list = [theta_start]
    for dt in dtheta_k:
        for j in range(refine):
            theta_list.append(theta_list[-1] + dt / refine)
    theta_fine = np.array(theta_list)
    n_fine = len(theta_fine)

    r_fine = np.zeros(n_fine)
    s_fine = np.zeros(n_fine)
    r_fine[0] = a
    s_fine[0] = 0.0
    b_fine = np.array([float(b_fn(t)) for t in theta_fine])
    for i in range(n_fine - 1):
        b_t = b_fine[i]
        b_next = b_fine[i + 1]
        avg_b = 0.5 * (b_t + b_next)
        r_fine[i + 1] = r_fine[i] * math.exp(avg_b * (theta_fine[i + 1] - theta_fine[i]))
        stretch_t = r_fine[i] * math.sqrt(1.0 + b_t * b_t)
        stretch_next = r_fine[i + 1] * math.sqrt(1.0 + b_next * b_next)
        s_fine[i + 1] = s_fine[i] + 0.5 * (stretch_t + stretch_next) * (theta_fine[i + 1] - theta_fine[i])

    psi = np.arctan(1.0 / np.where(np.abs(b_fine) < 1e-12, 1e-12, b_fine))
    kappa = _polar_curvature(b_fine, r_fine, _b_derivative(b_fine, theta_fine))
    x = r_fine * np.cos(theta_fine)
    y = r_fine * np.sin(theta_fine)

    return GeneralizedSpiralSamples(
        theta=theta_fine.tolist(),
        s=s_fine.tolist(),
        r=r_fine.tolist(),
        x=x.tolist(),
        y=y.tolist(),
        b=b_fine.tolist(),
        kappa=kappa.tolist(),
        psi=psi.tolist(),
    )


# ---------------------------------------------------------------------------
# Inverse design for variable b:  given (r_root, r_tip, L), find a b(s)
# that achieves these boundary values.
# ---------------------------------------------------------------------------

def _solve_b_profile_for_boundary(
    r_root: float,
    r_tip: float,
    total_length: float,
    b_init: Optional[Callable[[float], float]] = None,
    n_iter: int = 50,
    tol: float = 1e-6,
    verbose: bool = False,
) -> Callable[[float], float]:
    """Find a b(s) such that integrating from r0=r_root over s_max=L yields
    r(L)=r_tip.

    Uses a shooting method on the constant-b value (uniform profile) plus a
    nonlinear correction for non-uniformity.  In practice this means:
      1.  Solve for the constant b* such that the constant-b log spiral
          from r0 to r_tip over arc length L exists.  This is the unique
          positive solution of:
              L = (sqrt(1+b^2)/b) * (r_tip - r_root)
      2.  Wrap that constant as the initial guess for the variable profile,
          and use a fixed-point iteration:  b(s) is updated pointwise to
          satisfy the local dr/ds constraint.  In the implementation
          below we use a simple one-shot root find on the endpoint
          residual by adjusting the *average* b while keeping the
          *shape* fixed (linear between b_root and b_tip).

    Returns:
        b_of_s: a function b(s) suitable for sample_arc_length_spiral.
    """
    if r_root <= 0 or r_tip <= 0 or total_length <= 0:
        raise ValueError("r_root, r_tip, total_length must be > 0.")
    if r_root == r_tip:
        # No growth, return a tiny constant b (pure circular)
        return lambda _s: 1e-6
    if r_tip < r_root:
        raise ValueError("This solver assumes r_tip > r_root (spiral growing outward).")

    # Step 1:  find constant b* from the closed-form log-spiral relation.
    # L = (sqrt(1+b^2)/b) * (r_tip - r_root)   =>   b = (r_tip - r_root) / sqrt(L^2 - (r_tip - r_root)^2)
    delta_r = r_tip - r_root
    if total_length <= delta_r:
        raise ValueError(
            f"Total arc length {total_length} is too short for radii "
            f"({r_root} -> {r_tip}); need L > {delta_r}."
        )
    b_star = delta_r / math.sqrt(total_length * total_length - delta_r * delta_r)
    if verbose:
        print(f"[inverse-bs] constant-b reference: b* = {b_star:.6f}")

    # Step 2:  for variable b, the relationship between boundary values and
    # the b(s) profile is a Volterra integral equation.  A simple but
    # effective approach:  parameterize b(s) as a linear profile
    #     b(s) = b_root + (b_tip - b_root) * (s / L)
    # and use a 1-D root find on (b_root, b_tip) to match the endpoint r_tip.
    #
    # In practice the linear profile family is rich enough for engineering
    # use.  More complex b(s) shapes (B-splines) can be supported by
    # extending this function.

    if b_init is not None:
        # User provided an initial guess; use it as the lower bound.
        b_root_init = b_init(0.0)
        b_tip_init = b_init(total_length)
    else:
        # Use b* as a flat starting point.
        b_root_init = b_star
        b_tip_init = b_star

    def residual(mean_b: float) -> float:
        # Try b_root = mean_b * (1 - alpha), b_tip = mean_b * (1 + alpha)
        # with a fixed alpha = 0.3 by default.
        alpha = 0.3
        b_root_try = mean_b * (1.0 - alpha)
        b_tip_try = mean_b * (1.0 + alpha)
        b_fn = linear_b_of_s_with_length(b_root_try, b_tip_try, total_length)
        result = sample_arc_length_spiral(
            b_of_s=b_fn,
            r0=r_root,
            theta0=0.0,
            s_max=total_length,
            ds=total_length / 2000.0,
        )
        return result.r[-1] - r_tip

    # Bracket the mean_b
    lo, hi = 1e-4, 5.0
    f_lo = residual(lo)
    f_hi = residual(hi)
    expand = 0
    while f_lo * f_hi > 0 and expand < 8:
        lo *= 0.5
        hi *= 2.0
        f_lo = residual(lo)
        f_hi = residual(hi)
        expand += 1
    if f_lo * f_hi > 0:
        # Could not bracket; fall back to constant b
        if verbose:
            print("[inverse-bs] no bracket found, returning constant-b fallback")
        return lambda _s: b_star

    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        f_mid = residual(mid)
        if abs(f_mid) < tol:
            lo = hi = mid
            break
        if f_lo * f_mid < 0:
            hi = mid
            f_hi = f_mid
        else:
            lo = mid
            f_lo = f_mid

    mean_b = 0.5 * (lo + hi)
    alpha = 0.3
    b_root_final = mean_b * (1.0 - alpha)
    b_tip_final = mean_b * (1.0 + alpha)
    if verbose:
        print(
            f"[inverse-bs] converged: b_root={b_root_final:.4f}, b_tip={b_tip_final:.4f}, mean={mean_b:.4f}"
        )
    return linear_b_of_s_with_length(b_root_final, b_tip_final, total_length)


# ---------------------------------------------------------------------------
# Self-test:  verify the constant-b special case is recovered exactly.
# ---------------------------------------------------------------------------

def _selftest() -> None:
    """Compare generalized sampling against the original constant-b sampler."""
    # This will be called from the test script, kept here for quick debug.
    from .spiral import sample_spiral, log_spiral_r  # type: ignore

    a, b = 0.005, 0.22
    dtheta = math.pi / 6.0
    n_turns = 2.0
    theta_end = 2.0 * math.pi * n_turns

    gen = sample_generalized_spiral(a, b, 0.0, theta_end, dtheta)
    ref = sample_spiral(a, b, 0.0, theta_end, dtheta)

    r_ref = np.array(ref.r)
    r_gen = np.array(gen.r)
    max_err = float(np.max(np.abs(r_ref - r_gen) / np.maximum(r_ref, 1e-12)))
    print(f"[selftest] constant-b max relative error: {max_err:.2e}")
    assert max_err < 1e-3, f"constant-b recovery failed: {max_err}"


if __name__ == "__main__":
    _selftest()
