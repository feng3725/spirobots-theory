"""
Inverse and forward kinematics for cable-driven spiral arms.

Innovation #4: Complete inverse kinematics.

Wang/Freris/Wei 2024 (Device, arXiv:2303.09861) provides only the geometric
forward map (a, b, theta_start, theta_end) -> shape.  It does not provide:
  * inverse kinematics: cable lengths -> shape
  * a forward map of joint angles to Cartesian end-effector pose
  * a velocity-level Jacobian

This module fills those gaps for the discretized, log-spiral arm with
either 2 cables (planar, 1 DOF bend) or 3 cables (3-D, 2 DOF bend).

Notation
--------
* N            : number of units in the arm
* L_i          : neutral-axis length of unit i
* phi_i        : bend angle of unit i (rad, in the unit's local frame)
* d            : perpendicular distance from the backbone to the cable
* cable_offset : synonym for d
* theta_c      : total bend angle = sum(phi_i)
* l_j          : length of cable j (j = 0..n_cables-1)
* l_root       : cable length at the base anchor (where the motor pulls)

For a log-spiral arm, each unit has the same nominal bend angle
phi_nominal = b * dtheta when the arm is in its fully packed state.
During Packing, the tip unit bends first, then propagation toward the
root.  This module implements that "tip-first" bending model.

Limits of this geometric model, and where the physical one lives
-----------------------------------------------------------------
This module uses one cable offset d for every unit and fills units to
their limit one at a time.  A SpiRob has neither property: its holes
shrink with the units, and every joint bends at once, by k_j phi_j =
T r_j(phi_j).  On the design tool's default arm, at the same total bend
as the MuJoCo export, the tip-first shape puts the tip 42-191 mm away
from MuJoCo's (1-60 N), and the offset d that reproduces the bend drifts
from 10.3 to 13.8 mm with tension.  `tendon_statics.py` solves the
statics with per-unit holes and matches MuJoCo to 1e-9 deg; use
`inverse_kinematics_elastic` there for cable lengths -> shape, and
`tendon_statics_3d.inverse_kinematics_elastic_3d` for 3 cables (the same
tip-first rule misses the tip by 42-191 mm there too).

Unit order: index 0 is the root (the largest unit, fixed to the base) and
index N-1 the tip (the smallest), as in the paper (Eq. 5: the tip at the
small end of the spiral, the root at q0) and in the design tool's MuJoCo
export.  Unit i is cut from the spiral between the polar angles
theta_start + (N-1-i) dtheta and theta_start + (N-i) dtheta, so
theta_start is the tip end.  (Before this was fixed, index 0 was the
smallest unit, so the arm grew toward its free end.)

Conventions
-----------
* The arm is rooted at the origin and grows in the +x direction.
* The +y direction is "up" (and the +z direction is out of the page for
  the planar case).
* A positive bend angle phi rotates the next unit's frame by +phi about
  the fixed bend axis.
* `alpha` is the azimuth of the bend direction in the base cross-section
  plane (yz), measured from +y toward +z.  alpha = 0 bends toward +y
  (turning in the xy plane), alpha = pi/2 bends toward +z (turning in the
  xz plane).  Because the bend axis is fixed, the backbone always stays
  planar, in the plane spanned by the base tangent and the bend
  direction.
* For the 2-cable arm the bend plane is fixed by the base and the arm
  curls toward -y as theta_c grows: the -y ("bottom") cable is the one
  pulled, it sits on the concave side and shortens, while the +y ("top")
  cable on the convex side lengthens.
  Hence l_top = L0 + d * theta_c and l_bottom = L0 - d * theta_c.
* For the 3-cable arm the cables sit at 0, 120 and 240 degrees around
  the backbone in the cross-section, and the bend direction has azimuth
  alpha.  A cable on the concave side shortens, so
  l_j = L0 - d * theta_c * cos(alpha - j * 2pi/3).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from .spiral import sample_spiral, log_spiral_r


# ---------------------------------------------------------------------------
# Per-unit geometry for the discretized log-spiral arm
# ---------------------------------------------------------------------------


@dataclass
class ArmGeometry:
    """Geometric parameters of a discretized log-spiral arm.

    Unit 0 is the root and unit N-1 the tip; theta_start is the polar angle
    of the tip end of the spiral (see the module notes on unit order).
    """
    n_units: int                # number of units N
    a: float                    # log-spiral parameter
    b: float                    # log-spiral pitch (constant for SpiRobs)
    dtheta: float               # angular step per unit
    cable_offset: float         # perpendicular distance d from backbone
    r0: float = 0.0             # offset of the spiral start (a + r0)
    theta_start: float = 0.0    # starting polar angle
    theta_end: Optional[float] = None  # ending polar angle, derived if None

    def __post_init__(self) -> None:
        if self.n_units < 1:
            raise ValueError("n_units must be >= 1.")
        if self.b <= 0:
            raise ValueError("b must be > 0.")
        if self.dtheta <= 0:
            raise ValueError("dtheta must be > 0.")
        if self.cable_offset < 0:
            raise ValueError("cable_offset must be >= 0.")
        if self.theta_end is None:
            self.theta_end = self.theta_start + self.n_units * self.dtheta

    # ------------------------------------------------------------------ constructors

    @classmethod
    def from_total_length(
        cls,
        total_length: float,
        b: float,
        n_units: int,
        dtheta: float,
        cable_offset: float = 0.0,
        r0: float = 0.0,
        theta_start: float = 0.0,
    ) -> "ArmGeometry":
        """Build an arm whose neutral-axis arc length equals `total_length`.

        The log-spiral scale `a` is the free parameter, and it is solved
        for in closed form.  Summing the unit arc lengths

            L = sqrt(1 + b^2) * dtheta * a * e^{b theta_start}
                * e^{b dtheta / 2} * (e^{b N dtheta} - 1) / (e^{b dtheta} - 1)

        and solving for `a` gives

            a = L * (e^{b dtheta} - 1) / (sqrt(1 + b^2) * dtheta
                    * e^{b theta_start} * e^{b dtheta / 2} * (e^{b N dtheta} - 1))

        Both differences are evaluated with expm1 so the b -> 0 limit stays
        accurate; in that limit a -> L / (N dtheta), the Archimedean case
        where every unit has the same length.

        This is the constructor to use for design studies in which the
        arm length is the fixed physical quantity and the pitch `b` is
        the variable being swept.
        """
        if total_length <= 0:
            raise ValueError("total_length must be > 0.")
        if b <= 0:
            raise ValueError("b must be > 0.")
        num = math.expm1(b * dtheta)
        den = math.expm1(b * n_units * dtheta)
        a = (
            total_length * num
            / (
                math.sqrt(1.0 + b * b) * dtheta
                * math.exp(b * theta_start) * math.exp(0.5 * b * dtheta) * den
            )
        )
        return cls(
            n_units=n_units,
            a=a,
            b=b,
            dtheta=dtheta,
            cable_offset=cable_offset,
            r0=r0,
            theta_start=theta_start,
        )

    # ------------------------------------------------------------------ properties

    @property
    def unit_angles_rad(self) -> np.ndarray:
        """Polar angle of each unit's center (length N), root first.

        The root unit sits at the large end of the spiral and the tip unit
        at theta_start, so the angles decrease along the arm.
        """
        k = np.arange(self.n_units)[::-1]
        return self.theta_start + (k + 0.5) * self.dtheta

    @property
    def unit_radii(self) -> np.ndarray:
        """Neutral-axis radius of each unit's center (length N)."""
        return self.r0 + self.a * np.exp(self.b * self.unit_angles_rad)

    @property
    def unit_arc_lengths(self) -> np.ndarray:
        """Arc length of each unit along the neutral axis (length N)."""
        radii = self.unit_radii
        return radii * math.sqrt(1.0 + self.b ** 2) * self.dtheta

    @property
    def total_length(self) -> float:
        """Total neutral-axis arc length of the arm."""
        return float(np.sum(self.unit_arc_lengths))

    @property
    def nominal_bend_per_unit(self) -> float:
        """Nominal bend angle per unit when fully packed (rad)."""
        # Each unit spans dtheta in polar angle, and the polar tangent
        # rotates by dtheta as well (in the world frame).  So the unit
        # bend is dtheta.
        return float(self.dtheta)

    @property
    def max_total_bend(self) -> float:
        """Total bend angle when every unit is fully packed (rad)."""
        return self.nominal_bend_per_unit * self.n_units

    # ------------------------------------------------------------------ helpers

    def unit_end_poses(self, phi: np.ndarray, alpha: float = 0.0) -> Tuple[np.ndarray, np.ndarray]:
        """Compute end-of-unit positions (N+1 points) and tangent angles.

        Args:
            phi: per-unit bend angle (length N), each in [0, nominal_bend].
            alpha: azimuth of the bend direction in the base cross-section
                   plane (the yz plane), measured from +y toward +z (rad).
                   alpha = 0 bends toward +y, so the backbone turns in the
                   xy plane; alpha = pi/2 bends toward +z, so the backbone
                   turns in the xz plane.

        Returns:
            points: (N+1, 2) or (N+1, 3) end-of-unit positions.
            tangents: (N+1,) tangent azimuth in the xy projection.

        Notes:
            The bend axis is FIXED, not recomputed per unit.  A fixed axis
            keeps the tangent perpendicular to it, so every unit turns in
            the same plane and the backbone is a planar circular arc in
            that plane.  This is the standard constant-curvature bend model
            generalised to an arbitrary bend plane.

            The previous implementation recomputed the axis as
            cross(tangent, bend_dir) at every unit.  That has two defects
            that matter for workspace analysis:

              * it degenerates when the bend direction is parallel to the
                tangent, which is exactly the alpha = 0 planar case -- the
                arm then failed to bend at all;
              * the axis flips sign once the tangent sweeps past the bend
                direction, so the backbone zig-zagged instead of coiling.

            Recomputing the axis per unit also makes the arm "rotation
            minimising" in the bend direction, which is a different (and
            for a planar-coiling arm, unwanted) mechanism.
        """
        phi = np.asarray(phi, dtype=float)
        if phi.shape != (self.n_units,):
            raise ValueError("phi must have length n_units.")
        n_plus_1 = self.n_units + 1
        points = np.zeros((n_plus_1, 3))
        tangents = np.zeros(n_plus_1)
        # Initial state: at the origin, pointing in +x.
        position = np.zeros(3)
        tangent_vec = np.array([1.0, 0.0, 0.0])

        # Bend direction: unit vector in the cross-section plane (yz) at
        # azimuth alpha measured from +y toward +z.
        bend_dir = np.array([0.0, math.cos(alpha), math.sin(alpha)])
        # Bend axis: fixed, normal to the plane spanned by the base
        # tangent (+x) and the bend direction.  For alpha = 0 this is +z
        # and the arm turns in the xy plane; for alpha = pi/2 it is -y and
        # the arm turns in the xz plane.
        bend_axis = np.array([0.0, -math.sin(alpha), math.cos(alpha)])

        # Rodrigues' rotation about the fixed axis (K is the cross-product
        # matrix of bend_axis).
        K = np.array([
            [0.0, -bend_axis[2], bend_axis[1]],
            [bend_axis[2], 0.0, -bend_axis[0]],
            [-bend_axis[1], bend_axis[0], 0.0],
        ])
        K2 = K @ K

        for i in range(self.n_units):
            ds = float(self.unit_arc_lengths[i])
            phi_i = float(phi[i])
            # Step along the MIDPOINT tangent of the unit.  The unit's
            # bend is split evenly about its midpoint, which is the
            # second-order (midpoint) discretisation of the arc and is
            # what makes the packed chain track the log spiral instead of
            # lagging half a unit behind it.
            R_half = (
                np.eye(3)
                + math.sin(0.5 * phi_i) * K
                + (1.0 - math.cos(0.5 * phi_i)) * K2
            )
            tangent_mid = R_half @ tangent_vec
            # Position at the end of the unit
            position = position + tangent_mid * ds
            points[i + 1] = position
            # Carry the tangent on to the next unit.
            R = np.eye(3) + math.sin(phi_i) * K + (1.0 - math.cos(phi_i)) * K2
            tangent_vec = R @ tangent_vec
            tangents[i + 1] = math.atan2(tangent_vec[1], tangent_vec[0])
        # Drop the z column when the bend really is planar (any azimuth
        # whose bend plane contains the x axis, e.g. alpha = 0 or pi).
        if np.allclose(points[:, 2], 0.0, atol=1e-15):
            points = points[:, :2]
        return points, tangents


# ---------------------------------------------------------------------------
# Forward kinematics:  joint angles -> cable lengths and end-effector pose
# ---------------------------------------------------------------------------


def forward_kinematics_2cable(
    arm: ArmGeometry,
    phi: np.ndarray,
) -> Tuple[float, float, np.ndarray, np.ndarray]:
    """Forward kinematics for a 2-cable planar arm.

    Two cables are placed at +y and -y offsets (d and -d).

    The arm curls toward -y as theta_c grows, because the +y cable runs
    along the convex side of the bend and therefore lengthens.

    Args:
        arm: ArmGeometry.
        phi: per-unit bend angles.

    Returns:
        l_top: cable length on the +y side.
        l_bottom: cable length on the -y side.
        points: (N+1, 2) end-of-unit positions.
        tangents: (N+1,) tangent angles.
    """
    points, _tangents = arm.unit_end_poses(phi, alpha=math.pi)
    theta_c = float(np.sum(phi))
    l_neutral = arm.total_length
    l_top = l_neutral + arm.cable_offset * theta_c
    l_bottom = l_neutral - arm.cable_offset * theta_c
    return l_top, l_bottom, points, _tangents


def forward_kinematics_3cable(
    arm: ArmGeometry,
    phi: np.ndarray,
    alpha: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Forward kinematics for a 3-cable arm in 3-D.

    Three cables at 0, 120, 240 degrees around the backbone in the
    cross-section (cable 0 at +y, cable 1 at 120 deg toward +z, cable 2
    at 240 deg).  The bend direction has azimuth alpha in the same
    cross-section, so alpha = 0 bends toward +y.

    A cable on the concave side of the bend shortens and one on the
    convex side lengthens, which gives
        l_j = L_0 - d * theta_c * cos(alpha - j * 2pi/3)

    Args:
        arm: ArmGeometry.
        phi: per-unit bend angles.
        alpha: azimuth of the bend direction (rad).

    Returns:
        cables: (3,) cable lengths.
        points: (N+1, 3) end-of-unit positions.
        tangents: (N+1,) tangent angles (in xy projection).
    """
    points, tangents = arm.unit_end_poses(phi, alpha=alpha)
    theta_c = float(np.sum(phi))
    l_neutral = arm.total_length
    cables = np.zeros(3)
    for j in range(3):
        cables[j] = l_neutral - arm.cable_offset * theta_c * math.cos(alpha - j * 2.0 * math.pi / 3.0)
    return cables, points, tangents


# ---------------------------------------------------------------------------
# Inverse kinematics
# ---------------------------------------------------------------------------


@dataclass
class IKResult:
    """Result of inverse kinematics."""
    phi: np.ndarray             # per-unit bend angles
    theta_c: float              # total bend
    alpha: float                # bend direction (3-D only, 0 for 2-D)
    points: np.ndarray          # (N+1, 2) or (N+1, 3) end-of-unit positions
    tangents: np.ndarray        # (N+1,) tangent angles
    cable_lengths: np.ndarray   # (n_cables,) cable lengths
    reachable: bool             # whether the request is within the workspace
    notes: str = ""             # any extra diagnostics


def tip_first_bend_distribution(
    theta_c_requested: float,
    n_units: int,
    nominal_per_unit: float,
) -> np.ndarray:
    """Distribute theta_c across units, starting from the tip.

    Each unit's bend is capped at nominal_per_unit.  The first to bend
    is the tip unit (index n_units-1), then n_units-2, etc.
    """
    if theta_c_requested < 0:
        raise ValueError("theta_c_requested must be >= 0.")
    phi = np.zeros(n_units)
    remaining = theta_c_requested
    for i in range(n_units - 1, -1, -1):
        take = min(nominal_per_unit, remaining)
        phi[i] = take
        remaining -= take
        if remaining <= 1e-12:
            break
    return phi


# Backwards-compatible private alias.
_tip_first_bend_distribution = tip_first_bend_distribution


def inverse_kinematics_2cable(
    arm: ArmGeometry,
    l_top: float,
    l_bottom: float,
) -> IKResult:
    """Solve IK for a 2-cable planar arm (geometric tip-first model).

    Given the two cable lengths, find the per-unit bend angles and the
    resulting shape.  The bend distribution is assumed, not computed;
    for the statics-based answer use
    `tendon_statics.inverse_kinematics_elastic`.

    Args:
        arm: ArmGeometry.
        l_top: cable length on the +y side.
        l_bottom: cable length on the -y side.

    Returns:
        IKResult.  If l_top + l_bottom != 2 * L_0 the request is
        inconsistent and the average is used (with notes='inconsistent').
    """
    l_neutral = arm.total_length
    # The two cables have sum = 2 L_0 only if both are pulling on the
    # same neutral axis.  If the user has independently set them, we
    # detect the inconsistency and report it.
    if abs((l_top + l_bottom) - 2.0 * l_neutral) > 1e-6:
        notes = (
            f"inconsistent cable pair: l_top + l_bottom = {l_top + l_bottom:.6f}, "
            f"expected 2 * L_0 = {2.0 * l_neutral:.6f}. "
            "Using average for theta_c."
        )
        l_top_eff = 0.5 * (l_top + l_bottom) + 0.5 * (l_top - l_bottom)
        l_bottom_eff = 0.5 * (l_top + l_bottom) - 0.5 * (l_top - l_bottom)
    else:
        notes = ""
        l_top_eff = l_top
        l_bottom_eff = l_bottom

    # Bend:  theta_c = (l_top - l_bottom) / (2 d)
    theta_c = (l_top_eff - l_bottom_eff) / (2.0 * max(arm.cable_offset, 1e-12))
    max_bend = arm.max_total_bend
    reachable = True
    if theta_c < 0:
        # Bend in the opposite direction; we allow this by flipping sign,
        # but the tip-first distribution always bends positively.  Use
        # negative phi and let the forward map handle it.
        # For simplicity, take absolute value and report direction = -1.
        notes += " negative bend requested; flipping sign."
        theta_c = -theta_c
    if theta_c > max_bend + 1e-9:
        reachable = False
        notes += f" theta_c={theta_c:.3f} exceeds max={max_bend:.3f}; clipping."
        theta_c = max_bend

    phi = _tip_first_bend_distribution(theta_c, arm.n_units, arm.nominal_bend_per_unit)
    l_top_fk, l_bottom_fk, points, tangents = forward_kinematics_2cable(arm, phi)
    return IKResult(
        phi=phi,
        theta_c=float(np.sum(phi)),
        alpha=0.0,
        points=points,
        tangents=tangents,
        cable_lengths=np.array([l_top_fk, l_bottom_fk]),
        reachable=reachable,
        notes=notes.strip(),
    )


def inverse_kinematics_3cable(
    arm: ArmGeometry,
    cable_lengths: np.ndarray,
) -> IKResult:
    """Solve IK for a 3-cable arm in 3-D.

    Args:
        arm: ArmGeometry.
        cable_lengths: (3,) cable lengths.

    Returns:
        IKResult with alpha (bend direction) and phi (per-unit bends).

    Notes:
        The 3-cable configuration has 2 DOF (theta_c, alpha).  Three
        equations over-determine the system; we solve in the
        least-squares sense and report the residual in `notes`.
    """
    cable_lengths = np.asarray(cable_lengths, dtype=float)
    if cable_lengths.shape != (3,):
        raise ValueError("cable_lengths must have shape (3,).")
    l_neutral = arm.total_length

    # The relationship is:
    #   l_j = L_0 - d * theta_c * cos(alpha - j * 2pi/3),  j = 0,1,2
    # Subtract the mean to remove L_0:
    #   l_j - L_0 = - d theta_c * cos(alpha - j * 2pi/3)
    # Sum the three equations: sum_j (l_j - L_0) = 0  (because sum of
    # cosines around 0, 120, 240 is 0).  Use this as a consistency check.
    delta = cable_lengths - l_neutral
    sum_delta = float(np.sum(delta))
    if abs(sum_delta) > 1e-6:
        notes = (
            f"inconsistent cable triplet: sum(l_j - L_0) = {sum_delta:.6f}, "
            "expected 0. Adjusting by subtracting the mean."
        )
        cable_lengths = cable_lengths - sum_delta / 3.0
        delta = cable_lengths - l_neutral
    else:
        notes = ""

    # Now solve for (theta_c, alpha).  Let C = d * theta_c.
    #   -delta_j = C * cos(alpha - j * 2pi/3)
    # Squared sum:  sum_j delta_j^2 = C^2 * sum_j cos^2(...) = (3/2) C^2
    # So C = sqrt(2/3 * sum_j delta_j^2), and theta_c = C / d.
    if arm.cable_offset <= 0:
        raise ValueError("cable_offset must be > 0 for 3-cable IK.")
    sum_sq = float(np.sum(delta ** 2))
    C = math.sqrt(2.0 / 3.0 * sum_sq)
    theta_c = C / arm.cable_offset
    max_bend = arm.max_total_bend
    reachable = True
    if theta_c > max_bend + 1e-9:
        reachable = False
        notes += f" theta_c={theta_c:.3f} exceeds max={max_bend:.3f}; clipping."
        theta_c = max_bend
        C = theta_c * arm.cable_offset

    # Recover alpha from any two equations.  Use j=0 and j=1:
    #   -delta_0 = C * cos(alpha)
    #   -delta_1 = C * cos(alpha - 2pi/3)
    # For numerical stability, use atan2 form: alpha = atan2(sin_a, cos_a)
    if abs(C) < 1e-12:
        alpha = 0.0
    else:
        cos_a = -delta[0] / C
        # delta_1 = -C * cos(alpha - 2pi/3) = -C * (cos a cos 2pi/3 + sin a sin 2pi/3)
        #        = C * (0.5 cos a - (sqrt(3)/2) sin a)
        # So sin a = (C * 0.5 * cos a - delta_1) * 2 / (C * sqrt(3))
        sin_a = (C * 0.5 * cos_a - delta[1]) * 2.0 / (C * math.sqrt(3.0))
        # Clamp for numerical safety
        cos_a = max(-1.0, min(1.0, cos_a))
        sin_a = max(-1.0, min(1.0, sin_a))
        alpha = math.atan2(sin_a, cos_a)

    phi = _tip_first_bend_distribution(theta_c, arm.n_units, arm.nominal_bend_per_unit)
    cables_fk, points, tangents = forward_kinematics_3cable(arm, phi, alpha=alpha)
    residual = float(np.linalg.norm(cables_fk - cable_lengths))
    if residual > 1e-3:
        notes += f" residual after projection = {residual:.2e}."
    return IKResult(
        phi=phi,
        theta_c=float(np.sum(phi)),
        alpha=alpha,
        points=points,
        tangents=tangents,
        cable_lengths=cables_fk,
        reachable=reachable,
        notes=notes.strip(),
    )


# ---------------------------------------------------------------------------
# Forward "cable to shape" convenience used by the design tool / RL
# ---------------------------------------------------------------------------


def forward_cable_to_shape(
    arm: ArmGeometry,
    cable_lengths: np.ndarray,
) -> IKResult:
    """Forward map from cable lengths to shape, dispatching to 2- or 3-cable.

    Args:
        arm: ArmGeometry.
        cable_lengths: (2,) or (3,) cable lengths.

    Returns:
        IKResult.
    """
    cable_lengths = np.asarray(cable_lengths, dtype=float)
    if cable_lengths.shape == (2,):
        return inverse_kinematics_2cable(arm, cable_lengths[0], cable_lengths[1])
    if cable_lengths.shape == (3,):
        return inverse_kinematics_3cable(arm, cable_lengths)
    raise ValueError("cable_lengths must be shape (2,) or (3,).")


# ---------------------------------------------------------------------------
# Jacobian (velocity kinematics)
# ---------------------------------------------------------------------------


def jacobian_2cable(
    arm: ArmGeometry,
    phi: np.ndarray,
) -> np.ndarray:
    """Jacobian of the 2-cable forward map.

    J is (2, N) such that [dl_top; dl_bottom] = J @ dphi.

    For a 2-cable arm in 2-D:
        dl_top / dphi_i    =  d  (only if cable is on +y side and phi_i
                                bends in the right direction)
        dl_bottom / dphi_i = -d

    The Jacobian is the same for all i (each phi_i contributes d to the
    +y cable, -d to the -y cable), so J is rank-1 in 2-D.

    Returns:
        (2, N) array.
    """
    return arm.cable_offset * np.array([[1.0] * arm.n_units, [-1.0] * arm.n_units])


def jacobian_3cable(
    arm: ArmGeometry,
    phi: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Jacobian of the 3-cable forward map with respect to phi.

    J is (3, N).  Each column is the same: dl_j / dphi_i = -d * cos(alpha - j*2pi/3).
    """
    J = np.zeros((3, arm.n_units))
    for j in range(3):
        J[j, :] = -arm.cable_offset * math.cos(alpha - j * 2.0 * math.pi / 3.0)
    return J


__all__ = [
    "ArmGeometry",
    "IKResult",
    "forward_kinematics_2cable",
    "forward_kinematics_3cable",
    "inverse_kinematics_2cable",
    "inverse_kinematics_3cable",
    "forward_cable_to_shape",
    "jacobian_2cable",
    "jacobian_3cable",
]
