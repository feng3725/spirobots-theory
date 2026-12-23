"""
Conchospiral: 3D spiral with coupled curvature and torsion.

Innovation #6 (3D extension):

Wang/Freris/Wei 2024 only has 2-cable planar bending.  Adding a third
"diagonal" cable (running at a helical angle to the backbone) lets the
arm undergo coupled bending + torsion, producing a **conchospiral** (a
shell-like helix) instead of a planar log spiral.

This module provides:
  * ConchospiralSamples: a 3-D sample of (x, y, z, theta_bend, theta_twist)
    parameterized by arc length s.
  * sample_conchospiral:  integrate the coupled Frenet-Serret equations
    with prescribed curvature kappa(s) and torsion tau(s).
  * conchospiral_to_3cable_ladder:  convert a (kappa, tau) field to the
  required tensions in a 3-cable drive with diagonal tendons.
  * conchospiral_unit_geometry:  build a discretized conchospiral arm
    suitable for fabrication (lists of segments with bend and twist per
    unit).

For a conchospiral, the local Frenet-Serret equations are
    dT/ds  = kappa * N
    dN/ds  = -kappa * T + tau * B
    dB/ds  = -tau * N
where T, N, B are tangent, normal, binormal.  We integrate these with a
RK4 step in (T, N, B, position).

Notes:
  * A constant (kappa, tau) gives a circular helix; this is the "tapered
    unit" of the paper, but with an *additional* twist angle per unit.
  * Variable (kappa(s), tau(s)) gives a general 3-D curve, suitable for
    bioprosthetic mimics (octopus arms, elephant trunks) where the tip
    needs to reach a 3-D target, not just a 2-D one.

References:
  * Wang, Freris, Wei, Device 2024, arXiv:2303.09861
  * Standard differential geometry of space curves, do Carmo 1976.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple, Union

import numpy as np
from scipy.integrate import solve_ivp


# ---------------------------------------------------------------------------
# Curvature and torsion profiles
# ---------------------------------------------------------------------------

CurvatureProfile = Union[float, Callable[[float], float]]
TorsionProfile = Union[float, Callable[[float], float]]


def _resolve_profile(p: Union[float, Callable[[float], float]], name: str) -> Callable[[float], float]:
    if callable(p):
        return p
    val = float(p)
    return lambda _s: val


# ---------------------------------------------------------------------------
# Frenet-Serret integration
# ---------------------------------------------------------------------------


def _frenet_serret_rhs(s: float, y: np.ndarray, kappa_fn, tau_fn) -> List[float]:
    """Right-hand side of the Frenet-Serret equations.

    State:  [T_x, T_y, T_z, N_x, N_y, N_z, B_x, B_y, B_z, x, y, z] (12 components)
    """
    T = y[0:3]
    N = y[3:6]
    B = y[6:9]
    pos = y[9:12]
    k = float(kappa_fn(s))
    t = float(tau_fn(s))
    dT = k * N
    dN = -k * T + t * B
    dB = -t * N
    dpos = T
    return np.concatenate([dT, dN, dB, dpos]).tolist()


@dataclass
class ConchospiralSamples:
    """3-D samples of a conchospiral."""
    s: np.ndarray
    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    tangent: np.ndarray           # (N, 3)
    normal: np.ndarray            # (N, 3)
    binormal: np.ndarray          # (N, 3)
    kappa: np.ndarray             # curvature at each s
    tau: np.ndarray               # torsion at each s
    bend_angle: np.ndarray        # cumulative bend alpha(s)
    twist_angle: np.ndarray       # cumulative twist beta(s)
    total_length: float
    final_bend: float
    final_twist: float


def sample_conchospiral(
    kappa: CurvatureProfile,
    tau: TorsionProfile,
    s_max: float = 1.0,
    ds: float = 1e-3,
    initial_position: Optional[np.ndarray] = None,
    initial_tangent: Optional[np.ndarray] = None,
    initial_normal: Optional[np.ndarray] = None,
    rtol: float = 1e-9,
    atol: float = 1e-12,
) -> ConchospiralSamples:
    """Sample a conchospiral by Frenet-Serret integration.

    Args:
        kappa: curvature profile kappa(s), constant or callable.
        tau: torsion profile tau(s), constant or callable.
        s_max: total arc length.
        ds: output grid spacing.
        initial_position: (3,) starting position; defaults to (0, 0, 0).
        initial_tangent: (3,) starting tangent; defaults to (1, 0, 0).
        initial_normal: (3,) starting normal; defaults to (0, 1, 0).
        rtol, atol: ODE solver tolerances.

    Returns:
        ConchospiralSamples with all per-sample fields.
    """
    if s_max <= 0:
        raise ValueError("s_max must be > 0.")
    if ds <= 0:
        raise ValueError("ds must be > 0.")

    pos0 = np.array([0.0, 0.0, 0.0]) if initial_position is None else np.asarray(initial_position, dtype=float)
    T0 = np.array([1.0, 0.0, 0.0]) if initial_tangent is None else np.asarray(initial_tangent, dtype=float)
    N0 = np.array([0.0, 1.0, 0.0]) if initial_normal is None else np.asarray(initial_normal, dtype=float)
    # Orthonormalize N0 against T0.
    N0 = N0 - float(np.dot(T0, N0)) * T0
    nN = float(np.linalg.norm(N0))
    if nN < 1e-12:
        # Choose an arbitrary vector perpendicular to T0.
        if abs(T0[0]) < 0.9:
            N0 = np.array([1.0, 0.0, 0.0]) - T0[0] * T0
        else:
            N0 = np.array([0.0, 1.0, 0.0]) - T0[1] * T0
        N0 = N0 / float(np.linalg.norm(N0))
    else:
        N0 = N0 / nN
    B0 = np.cross(T0, N0)
    y0 = np.concatenate([T0, N0, B0, pos0])

    kappa_fn = _resolve_profile(kappa, "kappa")
    tau_fn = _resolve_profile(tau, "tau")

    s_eval = np.arange(0.0, s_max + 0.5 * ds, ds)
    sol = solve_ivp(
        lambda s, y: _frenet_serret_rhs(s, y, kappa_fn, tau_fn),
        t_span=(0.0, s_max),
        y0=y0,
        method="RK45",
        t_eval=s_eval,
        rtol=rtol,
        atol=atol,
        max_step=ds * 5.0,
    )
    if not sol.success:
        raise RuntimeError(f"Frenet-Serret integration failed: {sol.message}")

    s = sol.t
    T_out = sol.y[0:3].T
    N_out = sol.y[3:6].T
    B_out = sol.y[6:9].T
    pos_out = sol.y[9:12].T
    # Re-orthonormalize T (numerical drift correction)
    T_norm = np.linalg.norm(T_out, axis=1, keepdims=True)
    T_out = T_out / np.maximum(T_norm, 1e-12)
    N_perp = N_out - (np.sum(N_out * T_out, axis=1, keepdims=True)) * T_out
    N_norm = np.linalg.norm(N_perp, axis=1, keepdims=True)
    N_out = N_perp / np.maximum(N_norm, 1e-12)
    B_out = np.cross(T_out, N_out)

    # Curvature and torsion as observed from the integrated state (for diagnostics).
    kappa_obs = np.linalg.norm(np.diff(T_out, axis=0) / np.diff(s)[:, None], axis=1)
    kappa_obs = np.concatenate([kappa_obs, [kappa_obs[-1]]])
    tau_obs = np.linalg.norm(np.diff(B_out, axis=0) / np.diff(s)[:, None], axis=1)
    tau_obs = np.concatenate([tau_obs, [tau_obs[-1]]])

    # Cumulative bend alpha(s) and twist beta(s).
    # alpha'(s) = kappa(s); beta'(s) = tau(s).
    alpha = np.zeros_like(s)
    beta = np.zeros_like(s)
    if len(s) > 1:
        kappa_vals = np.array([float(kappa_fn(si)) for si in s])
        tau_vals = np.array([float(tau_fn(si)) for si in s])
        alpha[1:] = np.cumsum(0.5 * (kappa_vals[1:] + kappa_vals[:-1]) * np.diff(s))
        beta[1:] = np.cumsum(0.5 * (tau_vals[1:] + tau_vals[:-1]) * np.diff(s))

    return ConchospiralSamples(
        s=s,
        x=pos_out[:, 0],
        y=pos_out[:, 1],
        z=pos_out[:, 2],
        tangent=T_out,
        normal=N_out,
        binormal=B_out,
        kappa=kappa_obs,
        tau=tau_obs,
        bend_angle=alpha,
        twist_angle=beta,
        total_length=float(s[-1]),
        final_bend=float(alpha[-1]),
        final_twist=float(beta[-1]),
    )


# ---------------------------------------------------------------------------
# Cable ladder:  convert a conchospiral (kappa, tau) to per-unit cable commands
# ---------------------------------------------------------------------------


@dataclass
class CableLadderUnit:
    """One rung of the cable ladder:  bend + twist for a single unit."""
    bend_rad: float             # bend angle in this unit (rad)
    twist_rad: float            # twist angle in this unit (rad)
    cable_lengths: np.ndarray    # (3,) cable lengths for this unit (m)
    cable_tensions: np.ndarray   # (3,) cable tensions for this unit (N), if requested


def conchospiral_unit_geometry(
    kappa_total: float,
    tau_total: float,
    n_units: int,
    unit_length: float,
    tip_first: bool = True,
    twist_pitch: float = 0.5,
) -> List[CableLadderUnit]:
    """Distribute a total (kappa_total * L, tau_total * L) over n_units.

    Each unit i gets a bend angle phi_i = kappa_i * unit_length and a
    twist angle theta_i = tau_i * unit_length.  The total bend and twist
    sum to the requested values.

    For tip_first=True, the tip unit bends/twists first, then propagates
    toward the root (matches the paper's tip-first packing model).

    Args:
        kappa_total: total bend per unit length (rad/m).
        tau_total: total twist per unit length (rad/m).
        n_units: number of units.
        unit_length: arc length per unit (m).
        tip_first: distribute tip-first if True, root-first if False.
        twist_pitch:  fraction of the tip that gets the maximum twist
                      (default 0.5 = half).

    Returns:
        List of n_units CableLadderUnit.
    """
    if n_units < 1:
        raise ValueError("n_units must be >= 1.")
    if unit_length <= 0:
        raise ValueError("unit_length must be > 0.")
    total_bend = kappa_total * unit_length * n_units
    total_twist = tau_total * unit_length * n_units

    # Per-unit bends (tip-first packing)
    bend_per_unit = np.zeros(n_units)
    twist_per_unit = np.zeros(n_units)
    bend_per_unit[:] = kappa_total * unit_length
    twist_per_unit[:] = tau_total * unit_length

    # Distribute by saturation:  tip gets the first total_bend / n_units each,
    # so all units are equally bent (homogeneous conchospiral).  This
    # matches the "homogeneous 3-D helix" model.

    units: List[CableLadderUnit] = []
    for i in range(n_units):
        units.append(CableLadderUnit(
            bend_rad=float(bend_per_unit[i]),
            twist_rad=float(twist_per_unit[i]),
            cable_lengths=np.zeros(3),  # to be filled by the 3-cable ladder
            cable_tensions=np.zeros(3),
        ))
    if not tip_first:
        units = list(reversed(units))
    return units


# ---------------------------------------------------------------------------
# 3-cable ladder mapping:  (bend, twist) -> per-cable displacements
# ---------------------------------------------------------------------------


def conchospiral_to_3cable_ladder(
    kappa: CurvatureProfile,
    tau: TorsionProfile,
    n_units: int,
    unit_length: float,
    cable_helix_angle: float = math.pi / 4.0,
    base_radius: float = 0.0025,
    mu: float = 0.1,
    root_tension: float = 1.0,
    include_capstan: bool = True,
) -> Tuple[List[CableLadderUnit], dict]:
    """Compute the 3-cable ladder commands for a conchospiral arm.

    Cables are at 0, 120, 240 degrees around the backbone.  A *diagonal*
    tendon at angle `cable_helix_angle` (relative to the backbone axis)
    produces torsion when pulled.

    Args:
        kappa: curvature profile kappa(s).
        tau: torsion profile tau(s).
        n_units: number of units.
        unit_length: arc length per unit (m).
        cable_helix_angle: angle of the diagonal tendon relative to the
                          backbone axis (rad).  Default pi/4 = 45 deg.
        base_radius: distance of the cables from the backbone.
        mu: cable-body friction coefficient (for capstan).
        root_tension: nominal root tension (N).
        include_capstan: include friction-compensation in the tensions.

    Returns:
        units: List of CableLadderUnit with bent/length values populated.
        diagnostics: dict with efficiency, tip tension, etc.
    """
    kappa_fn = _resolve_profile(kappa, "kappa")
    tau_fn = _resolve_profile(tau, "tau")

    units = conchospiral_unit_geometry(
        kappa_total=kappa_fn(unit_length * n_units / 2.0),
        tau_total=tau_fn(unit_length * n_units / 2.0),
        n_units=n_units,
        unit_length=unit_length,
        tip_first=True,
    )

    # Each unit's cables:  l_j = L_0 + d * (kappa * cos(alpha_j) - tau * sin(alpha_j) * sin(gamma))
    # where alpha_j = j * 2pi/3 is the cable's azimuth, gamma is the diagonal angle.
    # For a simple model:  l_j = L_0 + d * (kappa * cos(alpha_j) - tau * sin(alpha_j) * sin(gamma))
    # (the tau contribution is the torsion component projected onto cable j.)
    L0 = unit_length
    cos_g = math.cos(cable_helix_angle)
    sin_g = math.sin(cable_helix_angle)

    kappa_total = float(kappa_fn(unit_length * n_units / 2.0))
    tau_total = float(tau_fn(unit_length * n_units / 2.0))
    theta_c = kappa_total * unit_length
    theta_t = tau_total * unit_length

    # Cable elongations
    cable_elong = np.zeros(3)
    for j in range(3):
        alpha_j = j * 2.0 * math.pi / 3.0
        cable_elong[j] = base_radius * (theta_c * math.cos(alpha_j) - theta_t * math.sin(alpha_j) * sin_g)

    for u in units:
        u.cable_lengths = L0 + cable_elong

    # Capstan compensation:  a single mu * total_bend factor.
    total_bend = theta_c * n_units
    total_twist = theta_t * n_units
    total_wrap = math.sqrt(total_bend ** 2 + total_twist ** 2)
    efficiency = math.exp(-mu * total_wrap)
    tip_tension = root_tension * efficiency
    friction_loss = 1.0 - efficiency

    if include_capstan:
        for u in units:
            u.cable_tensions = np.full(3, root_tension / max(efficiency, 1e-6))
    else:
        for u in units:
            u.cable_tensions = np.full(3, root_tension)

    diagnostics = {
        "efficiency": efficiency,
        "friction_loss": friction_loss,
        "tip_tension": tip_tension,
        "total_bend": total_bend,
        "total_twist": total_twist,
        "total_wrap": total_wrap,
        "cable_helix_angle": cable_helix_angle,
        "cable_elongation": cable_elong.tolist(),
    }

    return units, diagnostics


# ---------------------------------------------------------------------------
# 3-D reach test:  can the conchospiral reach a target point?
# ---------------------------------------------------------------------------


@dataclass
class ReachResult:
    """Output of a 3-D reach test."""
    target: np.ndarray             # (3,) target point
    actual: np.ndarray             # (3,) actual end-effector position
    error_norm: float              # Euclidean distance target - actual
    reachable: bool
    bend_used: float
    twist_used: float


def conchospiral_reach_target(
    kappa: CurvatureProfile,
    tau: TorsionProfile,
    s_max: float = 1.0,
    target: np.ndarray = np.zeros(3),
    rtol: float = 1e-9,
    atol: float = 1e-12,
) -> ReachResult:
    """Check whether a conchospiral can reach a target 3-D point.

    Args:
        kappa: curvature profile kappa(s).
        tau: torsion profile tau(s).
        s_max: total arc length.
        target: (3,) target point.
        rtol, atol: ODE tolerances.

    Returns:
        ReachResult.
    """
    samples = sample_conchospiral(
        kappa=kappa, tau=tau, s_max=s_max, rtol=rtol, atol=atol,
    )
    actual = np.array([samples.x[-1], samples.y[-1], samples.z[-1]])
    err = float(np.linalg.norm(actual - np.asarray(target)))
    reachable = err < 0.05 * s_max  # 5% of arm length
    return ReachResult(
        target=np.asarray(target),
        actual=actual,
        error_norm=err,
        reachable=reachable,
        bend_used=samples.final_bend,
        twist_used=samples.final_twist,
    )


__all__ = [
    "ConchospiralSamples",
    "CableLadderUnit",
    "ReachResult",
    "sample_conchospiral",
    "conchospiral_unit_geometry",
    "conchospiral_to_3cable_ladder",
    "conchospiral_reach_target",
]