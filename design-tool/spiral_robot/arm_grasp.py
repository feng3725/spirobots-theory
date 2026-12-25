"""
Grip of a planar SpiRob on a cylinder: contact forces from the hinge moment
balance, instead of the belt (capstan) formulas of `contact_stability.py`.

Why a different model
---------------------
The capstan relations N = T_root (1 - e^{-mu alpha}) / mu describe a rope
that touches the object.  A SpiRob's cable runs inside the units and never
touches the object; the units do.  What presses a unit on the object is the
torque surplus of the hinges proximal to it,

    tau_j = sum_c T_cj r_cj(phi_j) - k_j (phi_j - phi_rest_j),

the cable torque (moment arm r_cj from `tendon_statics.py`) minus the
spring torque.  The contact forces on the units beyond hinge j must
balance it:

    tau_j + tau_stop_j + sum_{contacts k on units > j} (p_k - h_j) x F_k = 0   (1)

with F_k the force of the object on the unit at point p_k and h_j the
hinge.  This is eq. (3) of `tendon_statics.py` with the contact forces
added.

Wrapping a fixed object without friction
----------------------------------------
For frictionless contact the arm takes the shape of least energy

    min_phi  sum_j k_j (phi_j - phi_rest_j)^2 / 2 + sum_c sum_j T_cj g_cj(phi_j)
    s.t.     gap_i(phi) >= 0  for every unit i,   phi in its range,

where g_cj are the cable gap lengths (`TendonArm._gap_terms`) and gap_i
the clearance between unit i's outline and the object.  The normal
contact forces are the Lagrange multipliers of the gap constraints, and
the KKT conditions are exactly (1).  `wrap_equilibrium` follows this
minimum while the tension rises from zero (the arm curls onto the
object), which is the quasi-static path a ramped tension takes.

On the design tool's default arm (24 units, stiffness 5 N*m/rad), with
a cylinder of radius 15-30 mm held 2 mm beside unit 5, 9, 10 or 12 and
20-40 N on the cable, the arm presses on the object with 6.8-28.3 N in
total, concentrated on two to four units: the unit beside the object and
the tip units that coil back onto it.  MuJoCo with stiff contacts gives
the same forces to within 0.05 N per unit and the same hinge angles to
within 0.07 deg (`check_arm_grasp_mujoco.py`).  For comparison, the belt
formula with the cable tension as T_root caps the normal force at T / mu,
200-400 N for mu = 0.1.

A free object
-------------
`free_object_equilibrium` lets the object move as well (frictionless) and
looks for an equilibrium within a small box around the wrap.  For all four
wraps above there is none: the arm's net push on the object (3.8-11.6 N)
drives it along the arm, toward the tip.  That does not mean the object
is lost.  Followed quasi-statically (`arm_friction.settle` with mu = 0) it
slides 16-29 cm into the coil and comes to rest at a frictionless
equilibrium, caged by the inner turns, and MuJoCo with the object's
translation overdamped ends at the same place (within 1.4 mm).  Without
damping MuJoCo throws it out in three of the four wraps: expulsion is a
matter of momentum, not of a missing equilibrium.

With friction, the jam, its escape under a load and the role of mu are
in `arm_friction.py` (quasi-static, incremental) and
`check_arm_friction_mujoco.py`.

Conventions are those of `tendon_statics.py`: planar base frame, x along
the straight arm, y lateral, unit 0 the root, phi > 0 closes the +y side.
The arm needs unit outlines (`TendonArm.outline`, read from the MuJoCo
meshes by `TendonArm.from_mujoco`).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize, nnls

from .tendon_statics import TendonArm, TendonStatics, _as_tension_matrix, tendon_equilibrium


# ---------------------------------------------------------------------------
# Geometry: unit outlines in the base frame and their clearance to a circle
# ---------------------------------------------------------------------------


def unit_poses(arm: TendonArm, phi: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Origin (N, 2) and orientation (N,) of every unit frame.

    The frame of unit i sits on hinge i-1 (unit 0: the base frame) and is
    turned by phi_0 + ... + phi_{i-1}.
    """
    phi = arm._check_phi(phi)
    pts = arm.points(phi)
    origins = pts[:-1].copy()
    angles = np.concatenate([[0.0], np.cumsum(phi)])
    return origins, angles


def unit_outlines(arm: TendonArm, phi: np.ndarray) -> np.ndarray:
    """(N, K, 2) outline of every unit in the base frame."""
    if arm.outline is None:
        raise ValueError("the arm has no unit outlines (TendonArm.outline).")
    origins, angles = unit_poses(arm, phi)
    c, s = np.cos(angles)[:, None], np.sin(angles)[:, None]
    ox, oy = arm.outline[..., 0], arm.outline[..., 1]
    return np.stack([origins[:, None, 0] + c * ox - s * oy,
                     origins[:, None, 1] + s * ox + c * oy], axis=-1)


def _closest_on_polygon(poly: np.ndarray, point: np.ndarray) -> Tuple[float, np.ndarray, np.ndarray]:
    """Signed distance from `point` to a convex CCW polygon (negative
    inside), the closest boundary point, and the outward normal there."""
    a = poly
    b = np.roll(poly, -1, axis=0)
    e = b - a
    L2 = np.sum(e * e, axis=1)
    keep = L2 > 1e-30
    a, e, L2 = a[keep], e[keep], L2[keep]
    t = np.clip(np.sum((point - a) * e, axis=1) / L2, 0.0, 1.0)
    q = a + t[:, None] * e
    dist = np.linalg.norm(point - q, axis=1)
    k = int(np.argmin(dist))
    p = q[k]
    # Outward edge normals of a CCW polygon: (e_y, -e_x)
    nrm = np.stack([e[:, 1], -e[:, 0]], axis=1) / np.sqrt(L2)[:, None]
    inside = bool(np.all(np.sum((point - a) * nrm, axis=1) <= 0.0))
    if inside:
        # Closest edge (perpendicular distance); its outward normal
        depth = -np.sum((point - a) * nrm, axis=1)
        k = int(np.argmin(depth))
        n = nrm[k]
        p = point + depth[k] * n
        return -float(depth[k]), p, n
    d = float(dist[k])
    if d < 1e-15:
        return 0.0, p, nrm[k]
    return d, p, (point - p) / d


@dataclass
class CircleClearance:
    """Clearance between every unit and a circle (object)."""
    gap: np.ndarray        # (N,) distance between unit outline and circle, < 0 = overlap
    point: np.ndarray      # (N, 2) closest point on each unit outline
    normal: np.ndarray     # (N, 2) outward normal of the unit at that point (toward the circle)
    d_phi: np.ndarray      # (N, J) d gap_i / d phi_j
    d_center: np.ndarray   # (N, 2) d gap_i / d center


def circle_clearance(arm: TendonArm, phi: np.ndarray, center: Sequence[float],
                     radius: float) -> CircleClearance:
    """Clearance of every unit to a circle of `radius` at `center`.

    The gradient follows from the closest point p and the outward normal n:
    turning hinge j moves p by dphi_j * z x (p - h_j), so
    d gap / d phi_j = -n . (z x (p - h_j)) for the units beyond hinge j, and
    d gap / d center = n.  All units are handled at once.
    """
    phi = arm._check_phi(phi)
    c = np.asarray(center, dtype=float).reshape(2)
    polys = unit_outlines(arm, phi)                      # (N, K, 2), counter-clockwise
    N, J = arm.n_units, arm.n_joints
    a = polys
    e = np.roll(polys, -1, axis=1) - a
    L2 = np.sum(e * e, axis=-1)
    real = L2 > 1e-30                                    # padded outlines repeat a vertex
    L2s = np.where(real, L2, 1.0)
    rel = c - a
    t = np.clip(np.sum(rel * e, axis=-1) / L2s, 0.0, 1.0)
    q = a + t[..., None] * e
    dist = np.where(real, np.linalg.norm(c - q, axis=-1), np.inf)
    nrm = np.stack([e[..., 1], -e[..., 0]], axis=-1) / np.sqrt(L2s)[..., None]
    side = np.where(real, np.sum(rel * nrm, axis=-1), -np.inf)     # > 0: outside that edge
    inside = np.all(side <= 0.0, axis=1)
    rows = np.arange(N)
    k_out = np.argmin(dist, axis=1)
    k_in = np.argmax(side, axis=1)                       # nearest edge from inside
    d_out = dist[rows, k_out]
    p_out = q[rows, k_out]
    safe = np.where(d_out > 1e-15, d_out, 1.0)
    n_out = np.where((d_out > 1e-15)[:, None], (c - p_out) / safe[:, None], nrm[rows, k_out])
    depth = -side[rows, k_in]
    n_in = nrm[rows, k_in]
    p_in = c + depth[:, None] * n_in
    gap = np.where(inside, -depth, d_out) - radius
    pts = np.where(inside[:, None], p_in, p_out)
    nn = np.where(inside[:, None], n_in, n_out)
    hinges = arm.points(phi)[1:-1]                       # (J, 2)
    r = pts[:, None, :] - hinges[None, :, :]             # (N, J, 2)
    lower = np.arange(J)[None, :] < np.arange(N)[:, None]
    d_phi = np.where(lower, nn[:, None, 0] * r[..., 1] - nn[:, None, 1] * r[..., 0], 0.0)
    return CircleClearance(gap=gap, point=pts, normal=nn, d_phi=d_phi, d_center=nn.copy())


# ---------------------------------------------------------------------------
# Wrap equilibrium on a fixed object (frictionless)
# ---------------------------------------------------------------------------


@dataclass
class WrapResult:
    """Arm wrapped on a fixed circular object, frictionless contact."""
    phi: np.ndarray             # (J,) hinge angles (rad)
    contact_force: np.ndarray   # (N,) normal force of the object on each unit (N)
    point: np.ndarray           # (N, 2) contact (closest) point on each unit
    normal: np.ndarray          # (N, 2) unit normal at that point, toward the object
    gap: np.ndarray             # (N,) clearance, ~0 where a unit touches
    hinge_torque: np.ndarray    # (J,) cable minus spring torque tau_j (N*m)
    stop_torque: np.ndarray     # (J,) reaction of the hinge stops (N*m)
    statics: TendonStatics      # free equilibrium at the same tensions, for comparison
    kkt_residual: float         # max |eq. (1)| over all hinges (N*m)
    converged: bool             # KKT residual <= kkt_tol and no overlap
    notes: str = ""

    @property
    def total_normal_force(self) -> float:
        return float(np.sum(self.contact_force))

    @property
    def in_contact(self) -> np.ndarray:
        return np.flatnonzero(self.contact_force > 0.0)

    @property
    def force_on_object(self) -> np.ndarray:
        """Resultant force of the arm on the object (N)."""
        return np.sum(self.contact_force[:, None] * self.normal, axis=0)


def _energy_terms(arm: TendonArm, T: np.ndarray, phi: np.ndarray) -> Tuple[float, np.ndarray]:
    g, g1, _ = arm._gap_terms(phi)
    dphi = phi - arm.phi_rest
    E = 0.5 * float(np.sum(arm.stiffness * dphi ** 2)) + float(np.sum(T * g))
    grad = arm.stiffness * dphi + np.sum(T * g1, axis=0)
    return E, grad


def _contact_multipliers(arm: TendonArm, phi: np.ndarray, grad_E: np.ndarray,
                         clr: CircleClearance, active_tol: float) -> Tuple[np.ndarray, np.ndarray, float]:
    """Normal forces and stop torques from the KKT conditions (NNLS).

    grad E = sum_i lambda_i grad gap_i + stop terms, lambda >= 0.
    """
    J = arm.n_joints
    active = np.flatnonzero(clr.gap[1:] < active_tol) + 1
    cols, kinds = [], []
    for i in active:
        cols.append(clr.d_phi[i]); kinds.append(("c", i))
    tol = 1e-9
    for j in range(J):
        if phi[j] >= arm.phi_max[j] - tol:
            e = np.zeros(J); e[j] = -1.0
            cols.append(e); kinds.append(("s", j))
        elif phi[j] <= arm.phi_min[j] + tol:
            e = np.zeros(J); e[j] = 1.0
            cols.append(e); kinds.append(("s", j))
    lam = np.zeros(arm.n_units)
    stop = np.zeros(J)
    if not cols:
        return lam, stop, float(np.max(np.abs(grad_E)))
    A = np.stack(cols, axis=1)
    scale = np.maximum(np.linalg.norm(A, axis=0), 1e-30)
    x, _ = nnls(A / scale, grad_E)
    x = x / scale
    for (kind, idx), v in zip(kinds, x):
        if kind == "c":
            lam[idx] = v
        else:
            # stop torque acting on the distal part (negative at the upper stop)
            stop[idx] = -v if phi[idx] >= arm.phi_max[idx] - tol else v
    res = float(np.max(np.abs(A @ x - grad_E)))
    return lam, stop, res


def wrap_equilibrium(
    arm: TendonArm,
    tensions,
    center: Sequence[float],
    radius: float,
    steps: int = 20,
    phi_start: Optional[np.ndarray] = None,
    active_tol: float = 1e-7,
    kkt_tol: float = 1e-6,
) -> WrapResult:
    """Shape and contact forces of the arm wrapped on a fixed circle.

    The tension rises from 0 to `tensions` in `steps` equal increments and
    each step minimises the energy under the contact constraints, starting
    from the previous shape, so the arm follows the quasi-static path of a
    ramped tension.

    Args:
        arm: TendonArm with unit outlines.
        tensions: cable tensions as in `tendon_equilibrium` (N).
        center: circle centre in the base frame (m).
        radius: circle radius (m).
        steps: tension increments.
        phi_start: starting shape (default: rest).  It must not overlap
            the object.
        active_tol: clearance (m) below which a unit counts as touching
            when the forces are recovered.
        kkt_tol: largest hinge torque imbalance (N*m) of eq. (1) accepted
            as converged.  Optimiser warnings on intermediate steps are
            kept in `notes`; only the final state is judged.

    Returns:
        WrapResult.
    """
    T_full = _as_tension_matrix(arm, tensions)
    c = np.asarray(center, dtype=float).reshape(2)
    if radius <= 0:
        raise ValueError("radius must be > 0.")
    phi = (np.clip(arm.phi_rest, arm.phi_min, arm.phi_max) if phi_start is None
           else np.asarray(phi_start, dtype=float).copy())
    clr0 = circle_clearance(arm, phi, c, radius)
    if clr0.gap[0] < 0:
        raise ValueError("the object overlaps the root unit.")
    if np.any(clr0.gap[1:] < -1e-9):
        raise ValueError("the starting shape overlaps the object.")
    bounds = list(zip(arm.phi_min, arm.phi_max))
    notes = []

    for k in range(1, steps + 1):
        T = T_full * (k / steps)
        cache = {}

        def clear(x):
            key = x.tobytes()
            if key not in cache:
                cache.clear()
                cache[key] = circle_clearance(arm, x, c, radius)
            return cache[key]

        res = minimize(
            lambda x: _energy_terms(arm, T, x), phi, jac=True, method="SLSQP",
            bounds=bounds,
            constraints=[{"type": "ineq", "fun": lambda x: clear(x).gap[1:],
                          "jac": lambda x: clear(x).d_phi[1:]}],
            options=dict(maxiter=500, ftol=1e-14),
        )
        if not res.success:
            notes.append(f"step {k}: {res.message}")
        phi = np.clip(res.x, arm.phi_min, arm.phi_max)

    T = T_full
    clr = circle_clearance(arm, phi, c, radius)
    _, grad = _energy_terms(arm, T, phi)
    lam, stop, kkt = _contact_multipliers(arm, phi, grad, clr, active_tol)
    _, g1, _ = arm._gap_terms(phi)
    tau = -np.sum(T * g1, axis=0) - arm.stiffness * (phi - arm.phi_rest)
    overlap = -float(np.min(clr.gap[1:]))
    if overlap > 1e-9:
        notes.append(f"overlap {overlap * 1e3:.2e} mm.")
    converged = kkt <= kkt_tol and overlap <= 1e-9
    return WrapResult(
        phi=phi,
        contact_force=lam,
        point=clr.point,
        normal=clr.normal,
        gap=clr.gap,
        hinge_torque=tau,
        stop_torque=stop,
        statics=tendon_equilibrium(arm, T),
        kkt_residual=kkt,
        converged=converged,
        notes=" ".join(notes),
    )


# ---------------------------------------------------------------------------
# Free object, frictionless: is there an equilibrium at all?
# ---------------------------------------------------------------------------


@dataclass
class FreeObjectResult:
    """Frictionless equilibrium with the object free to move."""
    held: bool                  # equilibrium in contact, inside the search box
    phi: np.ndarray
    center: np.ndarray          # object centre at the end (m)
    displacement: float         # |center - start| (m)
    contact_force: np.ndarray   # (N,) normal forces at the end (N)
    force_residual: float       # object force balance residual (N)
    notes: str = ""


def free_object_equilibrium(
    arm: TendonArm,
    tensions,
    radius: float,
    center: Sequence[float],
    phi: np.ndarray,
    load: Sequence[float] = (0.0, 0.0),
    travel: float = 0.05,
    active_tol: float = 1e-7,
) -> FreeObjectResult:
    """Release a wrapped object without friction and look for equilibrium.

    Minimises energy - load . center over the shape and the object centre,
    with the object confined to a square of half-width `travel` around its
    start.  The object is held only if the minimiser stops inside the box
    with the object touching the arm and in force balance; otherwise the
    energy keeps falling as the object moves away, i.e. no frictionless
    equilibrium exists within `travel` of the start.  There may be one
    farther along the arm (the object can be caged deeper in the coil); to
    follow the object there use `arm_friction.settle` with mu = 0.

    Args:
        arm, tensions: as in `wrap_equilibrium`.
        radius: object radius (m).
        center, phi: starting state, e.g. from `wrap_equilibrium`.
        load: external force on the object (N), in the base frame.
        travel: half-width of the search box for the centre (m).
        active_tol: clearance (m) below which a unit counts as touching.
    """
    T = _as_tension_matrix(arm, tensions)
    c0 = np.asarray(center, dtype=float).reshape(2)
    F = np.asarray(load, dtype=float).reshape(2)
    J, N = arm.n_joints, arm.n_units
    x0 = np.concatenate([np.asarray(phi, dtype=float), c0])
    bounds = list(zip(arm.phi_min, arm.phi_max)) + [
        (c0[0] - travel, c0[0] + travel), (c0[1] - travel, c0[1] + travel)]
    cache = {}

    def clear(x):
        key = x.tobytes()
        if key not in cache:
            cache.clear()
            cache[key] = circle_clearance(arm, x[:J], x[J:], radius)
        return cache[key]

    def obj(x):
        E, g = _energy_terms(arm, T, x[:J])
        return E - float(F @ x[J:]), np.concatenate([g, -F])

    res = minimize(obj, x0, jac=True, method="SLSQP", bounds=bounds,
                   constraints=[{"type": "ineq", "fun": lambda x: clear(x).gap,
                                 "jac": lambda x: np.hstack([clear(x).d_phi, clear(x).d_center])}],
                   options=dict(maxiter=1000, ftol=1e-14))
    x = res.x
    ph, cen = np.clip(x[:J], arm.phi_min, arm.phi_max), x[J:]
    clr = circle_clearance(arm, ph, cen, radius)
    _, grad = _energy_terms(arm, T, ph)
    # Multipliers of the joint KKT system: hinge rows and the two object rows
    active = np.flatnonzero(clr.gap < active_tol)
    lam = np.zeros(N)
    resid = float(np.linalg.norm(F))
    if active.size:
        A = np.vstack([clr.d_phi[active].T, clr.d_center[active].T])
        rhs = np.concatenate([grad, -F])
        stops = [j for j in range(J) if ph[j] >= arm.phi_max[j] - 1e-9 or ph[j] <= arm.phi_min[j] + 1e-9]
        if stops:
            S = np.zeros((J + 2, len(stops)))
            for k, j in enumerate(stops):
                S[j, k] = -1.0 if ph[j] >= arm.phi_max[j] - 1e-9 else 1.0
            A = np.hstack([A, S])
        sol, _ = nnls(A, rhs)
        lam[active] = sol[:active.size]
        resid = float(np.linalg.norm((A @ sol - rhs)[J:]))
    at_box = bool(np.any(np.abs(cen - c0) > travel * (1.0 - 1e-6)))
    scale = max(1.0, float(np.max(lam, initial=0.0)))
    held = bool(res.success) and not at_box and active.size > 0 and resid < 1e-6 * scale
    notes = "" if res.success else str(res.message)
    if at_box:
        notes = (notes + " object reached the edge of the search box.").strip()
    elif active.size == 0:
        notes = (notes + " object lost contact with the arm.").strip()
    return FreeObjectResult(
        held=held,
        phi=ph,
        center=cen,
        displacement=float(np.linalg.norm(cen - c0)),
        contact_force=lam,
        force_residual=resid,
        notes=notes,
    )


__all__ = [
    "unit_poses",
    "unit_outlines",
    "CircleClearance",
    "circle_clearance",
    "WrapResult",
    "wrap_equilibrium",
    "FreeObjectResult",
    "free_object_equilibrium",
]
