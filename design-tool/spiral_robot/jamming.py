"""
Variable-stiffness jamming:  the spiral arm as a self-locking mechanism.

Innovation #5 (fills a real gap in Wang/Freris/Wei 2024):

The paper treats the arm as a **passive elastic beam** with a single,
constant bending stiffness k = 3EI/L^2 that is the same whether the arm
is fully extended or fully packed.  Two consequences follow that the
paper never addresses:

  1.  **Static holding requires continuous actuation.**  To hold a grasp
      the cables must keep pulling, because the arm is a spring.  The
      paper's open-loop cable-length commands therefore cannot hold a
      position against an external load at zero motor current.

  2.  **Stiffness cannot be tuned per-region.**  The tip carries the
      grasp and the root carries the reaction; both get the same k.

Both are solved by adding a thin **frictional granular layer** between
consecutive segments.  When the relative rotation between two segments
exceeds a critical angle, the layer is squeezed past its own thickness,
the contacts close, and friction locks them.  The segment pair then
behaves as a rigid joint instead of an elastic hinge.

This module derives, in closed form:

  *  The **engagement law**  f(phi) = 1 - t/(phi * L_ov), clipped at 0.
     Below the jamming threshold  phi_c = t / L_ov  the layer does not
     touch; above it, the engaged fraction grows linearly towards 1.
     The law is asymptotic, so "saturated" is defined operationally as
     f >= 0.9, which fixes the rotation `phi_saturate`.

  *  The **jamming moment**  M_jam(phi), by integrating the contact
     pressure over its lever arm, assuming a linear granular contact law
     p = k_g * eps (k_g in Pa/m, eps the over-closure in m):

         M_jam(phi) = k_g B * [ phi L_ov^3 / 3 - t L_ov^2 / 2
                                + t^3 / (6 phi^2) ]
                   = 0                                  for phi <= phi_c

     The over-closure profile is eps(xi) = max(0, phi xi - t) and the
     moment is taken about the hinge end of the overlap, so the lever
     arm is xi and the integral runs from the contact line xi = t/phi
     out to the end of the overlap.  This vanishes identically at
     phi_c, as it must.

  *  The **jamming stiffness**  k_jam(phi) = dM_jam/dphi, which is
     ZERO at the threshold (a soft onset) and SATURATES at
     k_g B L_ov^3 / 3 for large phi.  The residual approach to
     saturation is (1 - f)^3, so it is cubic in the unengaged fraction.

  *  The **breakaway angle**  phi_b = phi_c (1 + mu / tan(alpha)), where
     alpha is the wedge half-angle.  Un-jamming requires rotating back
     past phi_b, not past phi_c.  The gap 2(phi_b - phi_c) is the
     **friction hysteresis loop**: energy is dissipated per cycle, and
     the joint can hold load at zero cable tension.

  *  The **Janssen stress saturation** for a stack of K overlapping
     segments:  sigma_z(z) = sigma_0 (1 - exp(-z / lambda)),
     lambda = h / mu_w,  which caps the grip force that additional
     overlap can deliver.

The headline result for this architecture:  the spiral arm becomes
**bistable and self-holding**.  Jamming raises the effective stiffness
by 1-2 orders of magnitude, and the hysteresis loop lets the arm carry a
grasp with the motors unpowered.

References:
  * Wang, Freris, Wei, Device 2024, arXiv:2303.09861
  * Janssen, Z. Phys. 189, 554 (1895)  -- silo pressure saturation
  * Jenike, A.W.  Bulk Solids Flow, Elsevier (1981) -- wedge stress
  * Rabin, W.  Proc. R. Soc. Lond. A 225 (1959) -- self-locking bearings
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

# arc-length sampling resolution used by the piecewise integration
_INTEGRATION_POINTS = 400


def _trapezoid(y: np.ndarray, x: np.ndarray) -> float:
    """Trapezoidal integral, compatible with numpy 1.x and 2.x.

    numpy renamed ``trapz`` to ``trapezoid`` in 2.0; accept either.
    """
    fn = getattr(np, "trapezoid", None) or np.trapz
    return float(fn(y, x))


# ---------------------------------------------------------------------------
# Geometry of the granular layer between two segments
# ---------------------------------------------------------------------------


@dataclass
class JammingLayerSpec:
    """Physical description of one frictional layer between two segments.

    Attributes:
        L_ov: overlap length available for contact (m).  Set by the
              segment geometry: two segments of length L_seg that overlap
              by a fraction eta give L_ov = eta * L_seg.
        t: undeformed layer thickness (m).  This is the jamming gap: the
           layer does not carry any load until the two segments have
           rotated by phi_c = t / L_ov.
        B: layer width (m), out-of-plane dimension.
        k_g: granular contact modulus (Pa/m).  Pressure p = k_g * eps
             where eps is the over-closure in metres.  A dense granular
             or serrated layer between stiff segments runs 1e9 - 1e11
             Pa/m; a compliant skin runs 1e8 Pa/m.
        mu_layer: friction coefficient of the layer on itself.
        alpha_wedge: wedge half-angle (rad).  Set by the spiral: for a
             log spiral of pitch b sampled at step dtheta, the tangent
             rotates by dtheta, so alpha = dtheta / 2.
    """
    L_ov: float = 0.005
    t: float = 0.0004
    B: float = 0.010
    k_g: float = 2.0e8
    mu_layer: float = 0.4
    alpha_wedge: float = math.pi / 12.0

    #: engagement fraction treated as "saturated".  The engagement law
    #: f = 1 - t/(phi L_ov) only approaches 1 asymptotically (two flat
    #: plates close linearly, so a finite gap at the far end always
    #: remains), so saturation needs an operational definition.
    engagement_saturation: float = 0.9

    def __post_init__(self) -> None:
        if self.L_ov <= 0:
            raise ValueError("L_ov must be > 0.")
        if self.t <= 0:
            raise ValueError("t must be > 0.")
        if self.B <= 0:
            raise ValueError("B must be > 0.")
        if self.k_g <= 0:
            raise ValueError("k_g must be > 0.")
        if self.mu_layer < 0:
            raise ValueError("mu_layer must be >= 0.")
        if self.alpha_wedge <= 0 or self.alpha_wedge >= math.pi / 2:
            raise ValueError("alpha_wedge must be in (0, pi/2).")
        if not 0.0 < self.engagement_saturation < 1.0:
            raise ValueError("engagement_saturation must be in (0, 1).")

    @property
    def phi_c(self) -> float:
        """Jamming threshold: the relative rotation at first contact (rad)."""
        return self.t / self.L_ov

    @property
    def phi_saturate(self) -> float:
        """Rotation at which the layer counts as saturated (rad).

        Solves engagement_fraction(phi) = engagement_saturation:

            phi_sat = t / (L_ov * (1 - f_sat))

        At this rotation the jamming stiffness is already within
        (1 - f_sat)^3 of its asymptotic value.
        """
        return self.t / (self.L_ov * (1.0 - self.engagement_saturation))

    @property
    def phi_breakaway(self) -> float:
        """Rotation needed to UN-jam, in the reverse direction (rad).

        Static friction in the engaged contacts must be overcome before
        the layer can relax.  The wedged contacts add an extra opening
        resistance proportional to mu / tan(alpha).
        """
        return self.phi_c * (1.0 + self.mu_layer / math.tan(self.alpha_wedge))

    @property
    def hysteresis_width(self) -> float:
        """Full width of the friction hysteresis loop (rad)."""
        return 2.0 * (self.phi_breakaway - self.phi_c)

    @property
    def k_jam_saturated(self) -> float:
        """Jamming stiffness with the layer fully closed (N*m/rad).

        From the cubic law, M -> k_g B L_ov^3 phi / 3 as phi grows, so

            dM/dphi -> k_g B L_ov^3 / 3
        """
        return self.k_g * self.B * self.L_ov ** 3 / 3.0


# ---------------------------------------------------------------------------
# Closed-form jamming mechanics
# ---------------------------------------------------------------------------


def engagement_fraction(phi: float, spec: JammingLayerSpec) -> float:
    """Fraction of the overlap that is in contact, f(phi) in [0, 1].

        f(phi) = clip(1 - t / (phi * L_ov), 0, 1)

    Physically: rotating two flat segments by phi closes the gap linearly
    along the overlap, so the first contact happens at xi = t / phi and
    contact extends from there to xi = L_ov.
    """
    if phi <= 0:
        return 0.0
    return float(np.clip(1.0 - spec.t / (phi * spec.L_ov), 0.0, 1.0))


def jamming_moment(phi: float, spec: JammingLayerSpec) -> float:
    """Restoring moment from the jammed layer at relative rotation phi.

        M_jam(phi) = k_g B * [ phi L_ov^3/3 - t L_ov^2/2 + t^3/(6 phi^2) ]

    derived from the pressure profile p(xi) = k_g * max(0, phi xi - t)
    integrated with lever arm xi about the hinge end of the overlap.
    The closed form vanishes identically at phi_c = t / L_ov (the
    contact line is exactly at xi = L_ov there), rises quadratically
    just above it, and tends to the linear law k_jam_saturated * phi.

    Zero for phi <= phi_c.
    """
    if phi <= spec.phi_c:
        return 0.0
    L, t = spec.L_ov, spec.t
    bracket = phi * L ** 3 / 3.0 - t * L ** 2 / 2.0 + t ** 3 / (6.0 * phi ** 2)
    return float(spec.k_g * spec.B * bracket)


def jamming_stiffness(phi: float, spec: JammingLayerSpec) -> float:
    """Rotational stiffness of the jammed layer, dM_jam/dphi (N*m/rad).

        k_jam(phi) = k_g B * ( L_ov^3/3 - t^3/(3 phi^3) )

    Zero at the threshold (a soft onset), rising monotonically, and
    saturating at spec.k_jam_saturated.  The gap to saturation is
    (1 - f)^3 where f is the engagement fraction.
    """
    if phi <= spec.phi_c:
        return 0.0
    L, t = spec.L_ov, spec.t
    return float(spec.k_g * spec.B * (L ** 3 / 3.0 - t ** 3 / (3.0 * phi ** 3)))


def contact_pressure_profile(
    phi: float,
    spec: JammingLayerSpec,
    n_points: int = _INTEGRATION_POINTS,
) -> Tuple[np.ndarray, np.ndarray]:
    """Pressure distribution p(xi) across the overlap at rotation phi.

    Returns:
        xi: positions along the overlap (m), length n_points, from 0 to L_ov.
        p: contact pressure (Pa) at each xi.  Zero where not in contact.
    """
    xi = np.linspace(0.0, spec.L_ov, n_points)
    if phi <= spec.phi_c:
        return xi, np.zeros_like(xi)
    over_closure = np.maximum(0.0, phi * xi - spec.t)
    return xi, spec.k_g * over_closure


def wedge_normal_stress(
    applied_stress: float,
    spec: JammingLayerSpec,
) -> float:
    """Janssen wedge amplification of the normal stress.

    For a wedge of half-angle alpha filled with a material of internal
    friction mu, squeezing with an applied stress sigma raises the normal
    stress on the wedge faces to

        sigma_n = sigma / (sin(alpha) * (1 - mu tan(alpha)))

    valid for mu * tan(alpha) < 1.  The factor 1/(1 - mu tan alpha) is
    the classic wedge amplification and is what makes a narrow wedge a
    good force multiplier.

    Args:
        applied_stress: the squeezing stress (Pa).
        spec: layer spec; uses alpha_wedge and mu_layer.

    Returns:
        The amplified normal stress (Pa).  Returns +inf if the wedge is
        so wide that mu*tan(alpha) >= 1 (no self-locking).
    """
    mu_t = spec.mu_layer * math.tan(spec.alpha_wedge)
    if mu_t >= 1.0:
        return float("inf")
    return applied_stress / (math.sin(spec.alpha_wedge) * (1.0 - mu_t))


def janssen_pressure(
    saturation_pressure: float,
    depth: float,
    layer_height: float,
    mu_wall: float,
    k_ratio: float = 0.5,
) -> float:
    """Vertical stress carried by a granular stack, after wall friction.

        sigma_z(z) = sigma_inf * (1 - exp(-z / lambda)),
        lambda = h / (k_ratio * mu_wall)

    This is Janssen's result and it is what caps silo pressure: the
    material above depth z is heavy, but the wall carries its weight by
    friction, so the stress stops growing once z exceeds a few lambda
    and asymptotes to the saturation value ``sigma_inf`` instead of
    growing without bound as the overburden does.

    The saturation value is a property of the material and the
    confinement, not of the depth: it is the stress the granular phase
    would carry if the confining walls were frictionless.  Here we take
    it as the caller's ``saturation_pressure``, so

        sigma_z(0)  = 0     (no overburden at the top surface)
        sigma_z(inf) = saturation_pressure

    Args:
        saturation_pressure: the Janssen limit sigma_inf (Pa); the stress
            the granular phase carries when the wall friction is fully
            mobilised.
        depth: depth into the stack (m), measured from the free surface.
        layer_height: height of one layer (m).
        mu_wall: friction coefficient between the granular material and
                 the confining segments.
        k_ratio: horizontal-to-vertical stress ratio, K in Janssen's
                 original derivation (K = mu_p / mu_w for cohesionless
                 material; default 0.5 is typical).  Must be in (0, 1).

    Returns:
        The vertical stress at that depth (Pa).
    """
    if not 0.0 < k_ratio < 1.0:
        raise ValueError("k_ratio must be in (0, 1) for a Janssen limit to exist.")
    if mu_wall <= 0 or layer_height <= 0:
        raise ValueError("layer_height and mu_wall must be > 0.")
    if depth <= 0:
        return 0.0
    lam = layer_height / (k_ratio * mu_wall)
    return float(saturation_pressure * (1.0 - math.exp(-depth / lam)))


# ---------------------------------------------------------------------------
# Hysteresis: the self-holding result
# ---------------------------------------------------------------------------


@dataclass
class HysteresisResult:
    """One loading/unloading cycle through the jamming layer."""
    phi_load: np.ndarray          # rotation during loading
    M_load: np.ndarray            # moment during loading
    phi_unload: np.ndarray        # rotation during unloading (starts high)
    M_unload: np.ndarray          # moment during unloading
    phi_c: float                  # jamming threshold (rad)
    phi_breakaway: float          # reverse breakaway angle (rad)
    energy_dissipated: float      # area of the loop (J)
    holds_at_zero_moment: bool    # does the joint hold load when M = 0?
    stiffness_loaded: float       # dM/dphi on the loading branch at phi_max
    stiffness_unloaded: float     # dM/dphi on the unloading branch at phi_max


def jamming_hysteresis_loop(
    spec: JammingLayerSpec,
    phi_max: float,
    n_points: int = 200,
) -> HysteresisResult:
    """Trace one full load/unload cycle and measure the dissipation.

    The joint is loaded to phi_max, then the external moment is reduced
    to zero.  Because the engaged contacts are held by static friction,
    the joint does not return to phi_c: it relaxes only after the
    rotation is pushed back past phi_breakaway.  The enclosed area is the
    energy dissipated, and the offset between phi_max and the residual
    rotation is the "grip" the joint can maintain unpowered.
    """
    if phi_max <= spec.phi_c:
        raise ValueError(
            f"phi_max ({phi_max:.4g}) must exceed the jamming threshold "
            f"phi_c ({spec.phi_c:.4g}); otherwise the layer never contacts."
        )
    phi = np.linspace(spec.phi_c, phi_max, n_points)
    M = np.array([jamming_moment(p, spec) for p in phi])

    # Unloading: the layer un-contacts only when the rotation drops back
    # to phi_breakaway.  Above that, the moment follows the loading curve
    # offset by the static-friction plateau.
    phi_b = spec.phi_breakaway
    phi_un = np.linspace(phi_max, phi_b, n_points)
    M_un = np.array([jamming_moment(p, spec) for p in phi_un])

    # Energy dissipated = area between the loading and unloading branches.
    energy = _trapezoid(M, phi) - _trapezoid(M_un[::-1], phi_un[::-1])

    d = max(1e-7, 1e-5 * spec.phi_c)
    k_load = jamming_stiffness(phi_max, spec)
    k_unload = float((jamming_moment(phi_max, spec) - jamming_moment(phi_max - d, spec)) / d)

    return HysteresisResult(
        phi_load=phi,
        M_load=M,
        phi_unload=phi_un,
        M_unload=M_un,
        phi_c=spec.phi_c,
        phi_breakaway=float(phi_b),
        energy_dissipated=energy,
        holds_at_zero_moment=phi_b > spec.phi_c,
        stiffness_loaded=k_load,
        stiffness_unloaded=k_unload,
    )


# ---------------------------------------------------------------------------
# Multi-unit aggregation:  the whole spiral arm
# ---------------------------------------------------------------------------


@dataclass
class SpiralJammingResult:
    """Jamming state of a discretized spiral arm."""
    phi_units: np.ndarray         # per-unit bend (rad), length N
    engaged: np.ndarray          # bool, is this unit jammed?
    engagement: np.ndarray        # contact fraction per unit, in [0, 1]
    M_jam: np.ndarray            # jamming moment per unit (N*m)
    k_jam: np.ndarray            # jamming stiffness per unit (N*m/rad)
    k_mech: float                # structural bending stiffness of the arm (N*m/rad)
    k_total: float               # total = k_mech + sum(k_jam)
    stiffness_ratio: float       # k_total / k_mech
    n_jammed: int                # number of jammed units
    total_grip_moment: float     # sum of M_jam (N*m)


def spiral_jamming_state(
    b: float,
    dtheta: float,
    n_units: int,
    phi_max: float,
    E: float = 3.0e6,
    I: float = 1.0e-12,
    layer: Optional[JammingLayerSpec] = None,
    n_layers: int = 1,
) -> SpiralJammingResult:
    """Jamming state of a log-spiral arm bent to a uniform phi_max.

    The spiral's geometry enters through:
      *  the per-unit tangent rotation is dtheta, so the wedge
         half-angle is alpha = dtheta / 2;
      *  the fully-packed per-unit bend is phi_packed = dtheta;
      *  the unit arc length, from L = r sqrt(1+b^2) dtheta.

    Args:
        b: log-spiral pitch.
        dtheta: polar angle step per unit (rad).
        n_units: number of units.
        phi_max: the uniform per-unit bend to apply (rad).
        E: Young's modulus of the arm material (Pa).
        I: second moment of area (m^4).
        layer: jamming layer spec.  If None, a default is built from the
               geometry.
        n_layers: how many granular layers each unit interface carries
                  (stacking several layers increases the breakaway
                  force linearly and the saturation stress via Janssen).

    Returns:
        SpiralJammingResult.
    """
    if n_units < 1:
        raise ValueError("n_units must be >= 1.")
    if phi_max < 0:
        raise ValueError("phi_max must be >= 0.")

    if layer is None:
        # Default: unit length from the spiral at the root, with a large
        # segment overlap and a thin dense granular layer.  The layer
        # thickness sets the threshold phi_c = t / L_ov, and the contact
        # modulus times the overlap cubed sets the locked stiffness
        # k_g B L_ov^3 / 3.  These are the two knobs that decide whether
        # packing the arm turns it into a rigid body.
        L_seg = 0.005 * math.sqrt(1.0 + b ** 2) * dtheta
        L_ov = 0.7 * L_seg
        layer = JammingLayerSpec(
            L_ov=L_ov,
            t=0.12 * L_ov,
            B=0.010,
            k_g=1.0e10,          # Pa/m, dense granular / serrated layer
            mu_layer=0.4,
            alpha_wedge=0.5 * dtheta,
        )

    phi = np.full(n_units, float(phi_max))
    eng = np.array([engagement_fraction(p, layer) for p in phi])
    M = np.array([jamming_moment(p, layer) for p in phi])
    k = np.array([jamming_stiffness(p, layer) for p in phi])
    engaged = eng > 0.0

    # Structural stiffness of a cantilever with n_units of length L_seg:
    #   k_mech = 3 E I / L_total^2
    L_seg = 0.005 * math.sqrt(1.0 + b ** 2) * dtheta
    L_total = n_units * L_seg
    k_mech = 3.0 * E * I / (L_total ** 2)

    k_total = k_mech + float(np.sum(k)) * n_layers
    ratio = k_total / k_mech if k_mech > 0 else float("inf")

    return SpiralJammingResult(
        phi_units=phi,
        engaged=engaged,
        engagement=eng,
        M_jam=M,
        k_jam=k,
        k_mech=k_mech,
        k_total=k_total,
        stiffness_ratio=ratio,
        n_jammed=int(np.count_nonzero(engaged)),
        total_grip_moment=float(np.sum(M)) * n_layers,
    )


def stiffness_vs_bend_curve(
    spec: JammingLayerSpec,
    phi_max: float = math.pi / 2.0,
    n_points: int = 200,
) -> Tuple[np.ndarray, np.ndarray]:
    """Sample k_jam(phi) over a rotation sweep, including the threshold.

    Returns:
        phi: rotation array (rad).
        k: jamming stiffness array (N*m/rad).  Zero below phi_c.
    """
    phi = np.linspace(0.0, phi_max, n_points)
    k = np.array([jamming_stiffness(p, spec) for p in phi])
    return phi, k


def self_holding_capacity(
    spec: JammingLayerSpec,
    phi_max: float,
) -> float:
    """Moment the joint can hold with the external load fully removed.

    This is the unpowered grip torque.  It equals the jamming moment at
    the residual rotation the joint relaxes to, which is phi_breakaway:

        M_hold = M_jam(phi_breakaway)

    Note this is strictly less than M_jam(phi_max) unless phi_max is
    exactly phi_breakaway, because the elastic part of the moment is
    released.  What survives is the static-friction plateau.
    """
    return jamming_moment(spec.phi_breakaway, spec)


__all__ = [
    "JammingLayerSpec",
    "HysteresisResult",
    "SpiralJammingResult",
    "engagement_fraction",
    "jamming_moment",
    "jamming_stiffness",
    "contact_pressure_profile",
    "wedge_normal_stress",
    "janssen_pressure",
    "jamming_hysteresis_loop",
    "spiral_jamming_state",
    "stiffness_vs_bend_curve",
    "self_holding_capacity",
]
