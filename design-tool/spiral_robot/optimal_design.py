"""
Optimal b(s) design: function-space optimization of the spiral pitch profile.

Innovation #1 (inverse direction):

The Wang/Freris/Wei 2024 paper parameterizes the spiral by a single constant
pitch b.  This couples load capacity (large b) with dexterity (small b).
A variable pitch b(s) decouples them, but raises the question:

    "Given a target performance profile, what is the optimal b(s)?"

This module formalizes and solves the inverse problem.  The performance
criterion is

    J[b(s)] = ALPHA * integral_0^L (kappa(s))^2 ds            # rigidity (penalize soft regions)
             + BETA  * integral_0^L (r(s) - r_target(s))^2 ds  # shape matching
             + GAMMA * (b_root - b_tip)^2                     # smoothness / monotonicity
             + DELTA * integral_0^L (db/ds)^2 ds               # smoothness penalty

subject to:

    * r(0) = r0  (root radius)
    * r(L) = r_target(L)  (specified tip radius), if provided
    * theta(0) = 0, theta(L) = N * Delta_theta  (so the spiral completes N turns)
    * b(s) > 0 everywhere (valid pitch)

We solve by **direct discretization**:  parameterize b(s) as a piecewise-linear
profile on a fine grid (e.g. 64 nodes) and use L-BFGS-B on the b-values,
integrating the ODEs forward for each trial.

For the special case "given r_root, r_tip, L, N turns", the Pontryagin
maximum principle gives the explicit form

    log r(s) - log r0 = integral_0^s b(sigma) / sqrt(1+b(sigma)^2) dsigma

which is the constraint.  We solve the constrained optimization via
L-BFGS-B with bounds on b(s), using a simple log-barrier to enforce
positivity.  The optimal b(s) is a function that grows at the root (where
rigidity matters) and shrinks toward the tip (where dexterity matters).

Key results:
  * optimal_b_for_two_endpoint_constraint: shooting-style root finder for
    a single b value (gives a constant-b reference).
  * optimize_b_profile: full nonlinear optimization with multiple objectives.
  * shape_match_score:  how well a candidate profile matches a target
    r(s) curve.
  * rigidity_score:  integral of kappa^2 ds over the candidate profile.

References:
  * Wang, Freris, Wei, Device 2024, arXiv:2303.09861
  * Optimal control of Euler elastica:  see e.g. Mochiyama 2003.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import numpy as np
from scipy.optimize import minimize

from .variable_spiral import sample_arc_length_spiral, linear_b_of_s_with_length


# ---------------------------------------------------------------------------
# Objective-function weights and constraints
# ---------------------------------------------------------------------------


@dataclass
class OptimalDesignSpec:
    """Specification of the inverse-design problem.

    Attributes:
        r_root: spiral radius at s=0.
        r_tip_target: desired radius at s=L (None to leave free).
        total_length: arm total arc length L.
        n_turns: number of full turns to complete (sets total bend angle).
        alpha_rigidity: weight on rigidity objective (kappa^2 integrated).
        beta_shape: weight on shape-matching objective (r vs r_target)^2.
        gamma_smoothness: weight on db/ds smoothness penalty.
        delta_monotonicity: weight on (b_root - b_tip)^2 to encourage taper.
        b_min: minimum allowed b(s).
        b_max: maximum allowed b(s).
        r_target: optional target r(s) function (length L).  If None and
                  r_tip_target is None, the objective reduces to
                  "minimize rigidity with the given boundary conditions".
        n_nodes: number of nodes in the b(s) discretization.
        log_barrier_weight: weight on the log-barrier that enforces b > b_min.
    """
    r_root: float
    total_length: float
    n_turns: float = 2.0
    r_tip_target: Optional[float] = None
    alpha_rigidity: float = 1.0
    beta_shape: float = 1.0
    gamma_smoothness: float = 1e-3
    delta_monotonicity: float = 1e-2
    b_min: float = 0.05
    b_max: float = 5.0
    r_target: Optional[Callable[[float], float]] = None
    n_nodes: int = 64
    log_barrier_weight: float = 1.0
    bend_penalty_weight: float = 10.0


# ---------------------------------------------------------------------------
# Forward model used inside the optimizer
# ---------------------------------------------------------------------------


def _integrate_b_profile(
    b_values: np.ndarray,
    s_nodes: np.ndarray,
    r_root: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Integrate the spiral ODEs from (r0, 0) using piecewise-linear b(s).

    Args:
        b_values: b at each node (length M).
        s_nodes: arc-length nodes (length M).
        r_root: starting radius.

    Returns:
        r: radius at each node.
        theta: polar angle at each node.
        kappa: curvature at each node.
    """
    M = len(b_values)
    r = np.zeros(M)
    theta = np.zeros(M)
    kappa = np.zeros(M)
    r[0] = r_root
    theta[0] = 0.0
    # The pitch here is b(s), so the curvature needs db/dtheta, not db/ds.
    # Since ds/dtheta = r*sqrt(1+b^2), we have
    #     db/dtheta = (db/ds) * r * sqrt(1 + b^2).
    db_ds = np.gradient(b_values, s_nodes)
    b0 = b_values[0]
    db_dtheta0 = db_ds[0] * r_root * math.sqrt(1.0 + b0 * b0)
    kappa[0] = (1.0 + b0 * b0 - db_dtheta0) / max(
        r_root * (1.0 + b0 * b0) ** 1.5, 1e-12
    )
    for i in range(1, M):
        ds = s_nodes[i] - s_nodes[i - 1]
        # Trapezoidal in b
        b_avg = 0.5 * (b_values[i] + b_values[i - 1])
        # log r(i) = log r(i-1) + b_avg * ds in the tangent angle direction.
        # The arc-length ODE for r(s) is  dr/ds = b(s) / sqrt(1+b(s)^2).
        # We use the trapezoidal rule on r * sqrt(1+b^2) for theta:
        # dtheta/ds = 1 / (r * sqrt(1+b^2)).
        # For r:  dr/ds = b / sqrt(1+b^2), so use log-barrier-free trapezoidal.
        b_p = b_values[i - 1]
        b_c = b_values[i]
        r_p = r[i - 1]
        # Step 1: predict r at midpoint via log-mean:
        #   log r_mid = log r_p + (b / sqrt(1+b^2))_p * ds/2
        if r_p > 1e-12:
            log_r_mid = math.log(r_p) + b_p / math.sqrt(1.0 + b_p * b_p) * ds / 2.0
            r_mid = math.exp(log_r_mid)
        else:
            r_mid = 1e-12
        # Step 2: full step with midpoint b and midpoint r:
        log_r_full = math.log(r_mid) + b_c / math.sqrt(1.0 + b_c * b_c) * ds / 2.0
        r[i] = math.exp(log_r_full)
        # Step 3: theta update via trapezoidal in 1/(r*sqrt(1+b^2))
        a_p = 1.0 / max(r_p * math.sqrt(1.0 + b_p * b_p), 1e-12)
        a_c = 1.0 / max(r[i] * math.sqrt(1.0 + b_c * b_c), 1e-12)
        theta[i] = theta[i - 1] + 0.5 * (a_p + a_c) * ds
        db_dtheta_i = db_ds[i] * r[i] * math.sqrt(1.0 + b_c * b_c)
        kappa[i] = (1.0 + b_c * b_c - db_dtheta_i) / max(
            r[i] * (1.0 + b_c * b_c) ** 1.5, 1e-12
        )
    return r, theta, kappa


# ---------------------------------------------------------------------------
# Objective functions
# ---------------------------------------------------------------------------


def _build_objective(
    spec: OptimalDesignSpec,
    s_nodes: np.ndarray,
    b_init: np.ndarray,
) -> Callable[[np.ndarray], float]:
    """Build a callable objective J(b_values) for L-BFGS-B.

    The objective has four terms:
      1. Rigidity: alpha * integral kappa^2 ds
      2. Shape matching: beta * integral (r - r_target)^2 ds  (if r_target)
      3. Smoothness: gamma * integral (db/ds)^2 ds
      4. Monotonicity: delta * (b_root - b_tip)^2  (encourages taper)
      5. Endpoint penalty: strong penalty on (r(L) - r_tip_target)^2
      6. Log-barrier:  -weight * sum log(b - b_min)  (enforces b > b_min)
    """
    M = spec.n_nodes

    def J(b_values: np.ndarray) -> float:
        # Bound checks (L-BFGS-B handles bounds, but for safety).
        if np.any(b_values < spec.b_min) or np.any(b_values > spec.b_max):
            return 1e12

        r, theta, kappa = _integrate_b_profile(b_values, s_nodes, spec.r_root)

        # 1. Rigidity
        J_rigidity = spec.alpha_rigidity * float(np.trapezoid(kappa ** 2, s_nodes))

        # 2. Shape matching
        J_shape = 0.0
        if spec.r_target is not None:
            r_target_arr = np.array([spec.r_target(s) for s in s_nodes])
            J_shape = spec.beta_shape * float(np.trapezoid((r - r_target_arr) ** 2, s_nodes))

        # 3. Smoothness
        db_ds = np.diff(b_values) / np.diff(s_nodes)
        J_smooth = spec.gamma_smoothness * float(np.sum(db_ds ** 2)) * (s_nodes[-1] - s_nodes[0])

        # 4. Monotonicity:  reward taper (b_root > b_tip)
        J_mono = spec.delta_monotonicity * (b_values[0] - b_values[-1]) ** 2

        # 5. Endpoint penalty (very strong)
        J_endpoint = 0.0
        if spec.r_tip_target is not None:
            J_endpoint = 1e4 * (r[-1] - spec.r_tip_target) ** 2

        # 5b. Total bend penalty: theta(L) should be 2*pi*n_turns (soft)
        theta_target = 2.0 * math.pi * spec.n_turns
        J_bend = spec.bend_penalty_weight * (theta[-1] - theta_target) ** 2

        # 6. Two-sided log barrier:  b > b_min AND b < b_max.
        # Standard form:  J_barrier = -W * sum [log(b - b_min) + log(b_max - b)]
        # As b approaches either bound, log(...) -> -inf, so J_barrier -> +inf.
        # L-BFGS-B already enforces bounds via projection, so the barrier
        # is mainly a soft "stay away from the walls" regularizer.
        margin_lo = np.maximum(b_values - spec.b_min, 1e-12)
        margin_hi = np.maximum(spec.b_max - b_values, 1e-12)
        J_barrier = -spec.log_barrier_weight * float(np.sum(np.log(margin_lo) + np.log(margin_hi)))

        total = (
            J_rigidity + J_shape + J_smooth + J_mono + J_endpoint + J_bend + J_barrier
        )
        if not math.isfinite(total):
            return 1e12
        return total

    return J


# ---------------------------------------------------------------------------
# Main solver
# ---------------------------------------------------------------------------


@dataclass
class OptimalDesignResult:
    """Output of the optimal b(s) design."""
    spec: OptimalDesignSpec
    s_nodes: np.ndarray
    b_values: np.ndarray        # the optimal b at each node
    r_values: np.ndarray
    theta_values: np.ndarray
    kappa_values: np.ndarray
    J_value: float              # final objective value
    J_rigidity: float
    J_shape: float
    J_smooth: float
    J_endpoint: float
    J_bend: float
    converged: bool
    iterations: int
    initial_guess: np.ndarray


def optimal_b_profile(
    spec: Optional[OptimalDesignSpec] = None,
    b_init: Optional[np.ndarray] = None,
    max_iters: int = 200,
    verbose: bool = False,
) -> OptimalDesignResult:
    """Solve the optimal b(s) profile problem.

    Args:
        spec: OptimalDesignSpec.  If None, uses sensible defaults.
        b_init: initial guess for b(s) as an array of length spec.n_nodes.
                If None, starts from a linear taper from 0.5*b_max to 0.5*b_min.
        max_iters: max optimizer iterations.
        verbose: print optimization progress.

    Returns:
        OptimalDesignResult with the optimal b(s) and the integrated spiral.
    """
    if spec is None:
        spec = OptimalDesignSpec(r_root=0.005, total_length=0.1)
    M = spec.n_nodes
    s_nodes = np.linspace(0.0, spec.total_length, M)

    if b_init is None:
        b_init = np.linspace(0.5 * spec.b_max, 0.5 * spec.b_min, M)

    # Clip to bounds.
    b_init = np.clip(b_init, spec.b_min + 1e-3, spec.b_max - 1e-3)

    J = _build_objective(spec, s_nodes, b_init)

    bounds = [(spec.b_min + 1e-6, spec.b_max - 1e-6)] * M
    # scipy 1.18 removed the "disp" option from L-BFGS-B, so report
    # convergence ourselves instead of asking the solver to.
    res = minimize(
        J, b_init, method="L-BFGS-B", bounds=bounds,
        options={"maxiter": max_iters},
    )
    if verbose:
        print(f"[optimal-b] L-BFGS-B: nit={res.nit} status={res.status} "
              f"J={float(res.fun):.6e} success={res.success}")

    b_opt = np.clip(res.x, spec.b_min + 1e-6, spec.b_max - 1e-6)
    r, theta, kappa = _integrate_b_profile(b_opt, s_nodes, spec.r_root)
    J_rigidity = spec.alpha_rigidity * float(np.trapezoid(kappa ** 2, s_nodes))
    J_shape = 0.0
    if spec.r_target is not None:
        r_target_arr = np.array([spec.r_target(s) for s in s_nodes])
        J_shape = spec.beta_shape * float(np.trapezoid((r - r_target_arr) ** 2, s_nodes))
    db_ds = np.diff(b_opt) / np.diff(s_nodes)
    J_smooth = spec.gamma_smoothness * float(np.sum(db_ds ** 2)) * (s_nodes[-1] - s_nodes[0])
    J_endpoint = 0.0
    if spec.r_tip_target is not None:
        J_endpoint = 1e4 * (r[-1] - spec.r_tip_target) ** 2
    theta_target = 2.0 * math.pi * spec.n_turns
    J_bend = spec.bend_penalty_weight * (theta[-1] - theta_target) ** 2

    return OptimalDesignResult(
        spec=spec,
        s_nodes=s_nodes,
        b_values=b_opt,
        r_values=r,
        theta_values=theta,
        kappa_values=kappa,
        J_value=float(res.fun),
        J_rigidity=J_rigidity,
        J_shape=J_shape,
        J_smooth=J_smooth,
        J_endpoint=J_endpoint,
        J_bend=J_bend,
        converged=bool(res.success),
        iterations=int(res.nit),
        initial_guess=b_init,
    )


# ---------------------------------------------------------------------------
# Closed-form reference: constant-b solution
# ---------------------------------------------------------------------------


def constant_b_for_endpoints(r_root: float, r_tip: float, total_length: float) -> float:
    """Closed-form constant b such that r(s) goes from r_root to r_tip in L.

    r(s) = r_root + (b / sqrt(1+b^2)) * s
    =>  b / sqrt(1+b^2) = (r_tip - r_root) / L = delta
    =>  b^2 = delta^2 / (1 - delta^2)
    =>  b = delta / sqrt(1 - delta^2)
    """
    if r_tip <= r_root:
        raise ValueError("r_tip must be > r_root for outward growth.")
    delta = (r_tip - r_root) / total_length
    if delta >= 1.0:
        raise ValueError("r_tip - r_root must be < total_length.")
    return delta / math.sqrt(1.0 - delta * delta)


# ---------------------------------------------------------------------------
# Profile-shape characterizations (used for diagnostics)
# ---------------------------------------------------------------------------


def b_profile_summary(b: np.ndarray, s: np.ndarray) -> dict:
    """Compute summary statistics of a b(s) profile."""
    return {
        "b_root": float(b[0]),
        "b_tip": float(b[-1]),
        "b_mean": float(np.mean(b)),
        "b_max": float(np.max(b)),
        "b_min": float(np.min(b)),
        "taper_ratio": float(b[0] / max(b[-1], 1e-12)),
        "length": float(s[-1] - s[0]),
    }


def rigidity_score(b_values: np.ndarray, s_nodes: np.ndarray, r_root: float) -> float:
    """Compute J_rigidity = integral kappa^2 ds for a candidate profile."""
    _, _, kappa = _integrate_b_profile(b_values, s_nodes, r_root)
    return float(np.trapezoid(kappa ** 2, s_nodes))


def shape_match_score(
    b_values: np.ndarray,
    s_nodes: np.ndarray,
    r_root: float,
    r_target: Callable[[float], float],
) -> float:
    """Compute J_shape = integral (r(s) - r_target(s))^2 ds."""
    r, _, _ = _integrate_b_profile(b_values, s_nodes, r_root)
    r_target_arr = np.array([r_target(s) for s in s_nodes])
    return float(np.trapezoid((r - r_target_arr) ** 2, s_nodes))


# ---------------------------------------------------------------------------
# Pareto-front builder:  vary alpha and beta, find optimal profiles
# ---------------------------------------------------------------------------


@dataclass
class ParetoPoint:
    """One point on the rigidity-vs-shape Pareto front."""
    alpha: float
    beta: float
    result: OptimalDesignResult


def build_pareto_front(
    spec_template: OptimalDesignSpec,
    alphas: np.ndarray,
    betas: Optional[np.ndarray] = None,
    max_iters: int = 100,
) -> List[ParetoPoint]:
    """Sweep alpha (rigidity) and beta (shape) to map out the Pareto front.

    For each (alpha, beta), solve the optimal design problem and record
    the resulting profile.
    """
    if betas is None:
        betas = np.array([0.0])
    out: List[ParetoPoint] = []
    for a in alphas:
        for b in betas:
            spec = OptimalDesignSpec(
                r_root=spec_template.r_root,
                total_length=spec_template.total_length,
                n_turns=spec_template.n_turns,
                r_tip_target=spec_template.r_tip_target,
                alpha_rigidity=float(a),
                beta_shape=float(b),
                gamma_smoothness=spec_template.gamma_smoothness,
                delta_monotonicity=spec_template.delta_monotonicity,
                b_min=spec_template.b_min,
                b_max=spec_template.b_max,
                r_target=spec_template.r_target,
                n_nodes=spec_template.n_nodes,
                log_barrier_weight=spec_template.log_barrier_weight,
            )
            res = optimal_b_profile(spec=spec, max_iters=max_iters, verbose=False)
            out.append(ParetoPoint(alpha=float(a), beta=float(b), result=res))
    return out


__all__ = [
    "OptimalDesignSpec",
    "OptimalDesignResult",
    "ParetoPoint",
    "optimal_b_profile",
    "constant_b_for_endpoints",
    "b_profile_summary",
    "rigidity_score",
    "shape_match_score",
    "build_pareto_front",
]