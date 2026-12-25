"""
Contact stability:  can the packed spiral actually HOLD the object?

Innovation #7b (extends the paper's contact-state claim):

Wang/Freris/Wei 2024 shows that in the fully packed state the arm's
neutral axis traces a log spiral, and therefore touches any convex
object.  It never asks the question an experimenter immediately asks:

    **Is that contact stable, or does the arm just slide off?**

This module answers it as a **static friction grasp problem**.  The
contact between the arm and the object is statically indeterminate: the
distribution of normal force along the wrap is not unique, only the
total is constrained by equilibrium.  Classical robotics solved this
with the **friction cone criterion** (Mason 1986; Bicchi 1993): a grasp
is stable iff there EXISTS a set of contact forces inside the friction
cones that balances the applied wrench.  Existence, not uniqueness, is
the criterion.

We implement it as a second-order cone feasibility problem, solved with
SLSQP, and derive two closed-form results that need no solver:

  *  **Capstan normal force.**  For a tensioned member wrapped on the
     object by a total angle alpha, at the point of slip, the capstan
     equation gives T(tip)/T(root) = exp(-mu alpha).  An element dtheta
     presses on the object with dN = T dtheta, and friction changes the
     tension by dT = -mu dN, so the total normal force is

         N_total = (T_root - T_tip) / mu = T_root * (1 - exp(-mu * alpha)) / mu

     It grows with the wrap angle but saturates at T_root / mu: at
     mu = 0.5 one full turn already gives 96 % of it, so coiling further
     buys almost nothing.  (`required_normal_force`)

  *  **Wrap angle for a given load** (called the self-locking angle in
     the docs).  Asking that N_total reach a load F gives

         alpha >= -ln(1 - mu F / T_root) / mu

     which is finite only while mu F < T_root.  (`critical_wrap_angle`)

The solver-based feasibility test then answers the practical question:
for a *given* wrap geometry and cable tensions, is the margin positive,
and how much does it degrade as the object gets heavier?

What T_root and mu are
----------------------
Both closed forms are the capstan (belt) relations for a member that is
itself wrapped on the object and slides on it, like a rope on a bollard
or a belt on a pulley:

  * T_root is the tension in that member where it enters the wrap on the
    loaded side, and T_tip the tension where it leaves;
  * mu is the friction coefficient between that member and the object.

In a SpiRob neither is the cable.  The cable runs inside the holes and
never touches the object; the units do, and the unit body is pressed
together, not stretched.  So T_root is NOT the motor or cable tension,
and mu is NOT the cable-hole friction of `mechanics.py` and
`controller.py` (the controller's default is mu = 0.1).  Plugging those
in describes a rope,
not the arm: 20 N with mu = 0.1 gives a ceiling of 200 N of normal force,
a number unrelated to what the arm can press.

What sets the grip of a SpiRob is the moment balance at every hinge: the
contact forces on the units beyond hinge j must balance the net hinge
torque T r_j(phi_j) - k_j (phi_j - phi_rest_j), with r_j the cable's
moment arm from `tendon_statics.py`, and each contact force must stay in
the friction cone of the unit surface on the object (mu_contact, the
unit material on the object, not the cable).  `arm_grasp.py` solves that
balance for a frictionless wrap on a fixed cylinder (shape and normal
force per unit, checked against MuJoCo), and `arm_friction.py` the
holding capacity of a free object with friction (the load at which it
escapes from the coil, checked against MuJoCo).  For a SpiRob the
`cable_tension_max` cap here is a belt-model stand-in, not the arm's
capacity: on the default arm the jammed object escapes at 3.25-12 N,
nearly independent of mu, where T (1 - e^{-2 pi mu}) gives 14-40 N.

Note on scope: the bare friction-cone criterion asks only whether SOME
admissible contact force set exists, and for that question more gripping
force is always better, so it cannot by itself fail on a heavy load.  The
grip capacity therefore has to come from the actuation, and we impose it
explicitly through `cable_tension_max`, which follows from the same capstan
relation: a wrapped member carrying at most T_max of root tension cannot
sustain more than T_max / mu of total normal force (belt model; see
"What T_root and mu are" above).

References:
  * Wang, Freris, Wei, Device 2024, arXiv:2303.09861
  * Mason, M.T., Mechanics of Robotic Manipulation, MIT Press (1986)
  * Bicchi, A., "On the problem of decomposing grasp and manipulation
    forces in a multifingered robot hand", IJRR 1993
  * Capstan / Euler-Eytelwein relation, standard continuum mechanics
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import linprog


# ---------------------------------------------------------------------------
# Closed-form grip capacity
# ---------------------------------------------------------------------------


def capstan_ratio(alpha: float, mu: float) -> float:
    """Tension ratio across a total wrap angle alpha under friction mu.

        T_tip / T_root = exp(-mu * alpha)
    """
    return math.exp(-mu * alpha)


def required_normal_force(T_root: float, alpha: float, mu: float) -> float:
    """Total normal force of a tensioned member wrapped by alpha, at slip.

    An element dtheta presses with dN = T dtheta and friction changes the
    tension by dT = -mu dN; with the capstan relation for T:

        N_total = (T_root - T_tip) / mu
                = T_root * (1 - exp(-mu alpha)) / mu   <=  T_root / mu

    T_root is the tension of the wrapped member itself where it enters
    the wrap and mu its friction on the object (see the module notes: for
    a SpiRob these are not the cable tension and the cable-hole mu).

    Note this is the force the OBJECT exerts on the arm.  It is zero
    only if T_root = 0, i.e. a passive arm cannot hold a weightless
    object by friction alone.
    """
    if mu <= 0:
        return 0.0
    return T_root * (1.0 - math.exp(-mu * alpha)) / mu


def critical_wrap_angle(load: float, T_root: float, mu: float) -> float:
    """Wrap angle needed to support a load of magnitude `load`.

    Solving required_normal_force(T_root, alpha, mu) = load for alpha:

        alpha* = -ln(1 - mu * load / T_root) / mu

    This is the practical design number for a rope or belt: coil it until
    the wrap reaches alpha* and the grip becomes load-capacity-limited.
    T_root and mu are those of the wrapped member, as in
    `required_normal_force`.

    Valid for mu * load < T_root, i.e. while the required normal force
    stays below the T_root / mu ceiling imposed by the capstan relation.
    Returns +inf outside that range, because no wrap angle can then
    deliver the load with that root tension.
    """
    if T_root <= 0:
        return float("inf")
    if mu <= 0:
        return float("inf")
    if mu * load >= T_root:
        return float("inf")
    return -math.log(1.0 - mu * load / T_root) / mu


def grip_margin(
    load: float,
    T_root: float,
    alpha: float,
    mu: float,
) -> float:
    """Fractional grip margin in (0, inf).  > 1 means stable with margin.

    margin = N_available / load = required_normal_force / load
    """
    if load <= 0:
        return float("inf")
    return required_normal_force(T_root, alpha, mu) / load


def wrap_angle_rad(contacts: Sequence[ContactPoint]) -> float:
    """Total wrap angle swept by the contact normals (rad).

    Computed as the accumulated turning between consecutive contact
    normals, which is the quantity that appears in the capstan relation
    for a wrap that progresses monotonically around the object.  A full
    360-degree wrap gives 2*pi minus the sampling step.
    """
    if len(contacts) < 2:
        return 0.0
    n = np.array([c.normal for c in contacts])
    total = 0.0
    for i in range(len(n) - 1):
        a, b = n[i], n[i + 1]
        cross = a[0] * b[1] - a[1] * b[0]
        dot = float(a @ b)
        total += abs(math.atan2(cross, dot))
    return float(total)


def required_cable_tension(
    load: float,
    alpha: float,
    mu: float,
) -> float:
    """Root tension needed for a wrap of angle alpha to carry a load.

    Inverting the capstan relation N_total = T_root (1 - e^{-mu alpha})/mu
    and setting N_total = load.  The result is the tension of the wrapped
    member (rope/belt), not a SpiRob cable tension; see the module notes.

        T_root = load * mu / (1 - exp(-mu alpha))

    This is the companion to `critical_wrap_angle`: given a load, how hard
    must the cables pull.  It returns +inf when mu = 0, since frictionless
    contact cannot transmit a load at all.
    """
    if mu <= 0:
        return float("inf")
    denom = 1.0 - math.exp(-mu * alpha)
    if denom <= 0:
        return float("inf")
    return float(load * mu / denom)


# ---------------------------------------------------------------------------
# Discrete contact geometry
# ---------------------------------------------------------------------------


@dataclass
class ContactPoint:
    """One contact between the arm and the object.

    Attributes:
        position: (2,) contact point in the object frame.
        normal: (2,) unit normal pointing from the object surface OUT
                toward the arm (i.e. the direction the object pushes
                the arm).
        arc_position: arc length from the first contact, used for
                      moment arms and reporting.
    """
    position: np.ndarray
    normal: np.ndarray
    arc_position: float = 0.0

    def __post_init__(self) -> None:
        self.position = np.asarray(self.position, dtype=float).reshape(2)
        n = np.asarray(self.normal, dtype=float).reshape(2)
        norm = float(np.linalg.norm(n))
        if norm < 1e-12:
            raise ValueError("normal must be non-zero.")
        self.normal = n / norm


def contacts_on_circle(
    radius: float,
    n_contacts: int,
    center: Tuple[float, float] = (0.0, 0.0),
    arc_from_deg: float = 0.0,
    arc_to_deg: float = 360.0,
) -> List[ContactPoint]:
    """Distribute contact points uniformly on a circular object.

    The object is a circle of the given radius.  Contacts span the polar
    angle range [arc_from_deg, arc_to_deg] measured from the +x axis.
    The normal points outward (away from the circle centre, toward the
    arm wrapped around the outside).
    """
    if radius <= 0:
        raise ValueError("radius must be > 0.")
    if n_contacts < 3:
        raise ValueError("n_contacts must be >= 3 to constrain the problem.")
    cx, cy = center
    a0 = math.radians(arc_from_deg)
    a1 = math.radians(arc_to_deg)
    angles = np.linspace(a0, a1, n_contacts, endpoint=False)
    pts: List[ContactPoint] = []
    for i, ang in enumerate(angles):
        pos = np.array([cx + radius * math.cos(ang), cy + radius * math.sin(ang)])
        nrm = np.array([math.cos(ang), math.sin(ang)])
        arc = radius * (ang - a0)
        pts.append(ContactPoint(position=pos, normal=nrm, arc_position=float(arc)))
    return pts


def contacts_from_backbone(
    x: np.ndarray,
    y: np.ndarray,
    object_center: Tuple[float, float] = (0.0, 0.0),
    decimate: int = 1,
) -> List[ContactPoint]:
    """Build contacts by wrapping a backbone polyline around an object.

    The backbone points (x, y) are assumed to lie near the object
    surface.  At each retained point we compute the radial direction
    from the object centre to the backbone point and use that as the
    contact normal.  This is the geometrically correct normal for a
    convex object when the arm conforms to it.

    Args:
        x, y: backbone coordinates (m), same length.
        object_center: centre of the (assumed circular) object.
        decimate: keep every k-th backbone point.

    Returns:
        List of ContactPoint.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.shape != y.shape:
        raise ValueError("x and y must have the same shape.")
    if x.ndim != 1 or len(x) < 3:
        raise ValueError("x and y must be 1-D with at least 3 points.")
    cx, cy = object_center
    pts: List[ContactPoint] = []
    arc = 0.0
    prev = None
    for i in range(0, len(x), max(1, decimate)):
        pos = np.array([x[i], y[i]])
        nrm = pos - np.array([cx, cy])
        if float(np.linalg.norm(nrm)) < 1e-12:
            continue
        if prev is not None:
            arc += float(np.linalg.norm(pos - prev))
        pts.append(ContactPoint(position=pos, normal=nrm, arc_position=arc))
        prev = pos
    if len(pts) < 3:
        raise ValueError("Too few contact points after decimation.")
    return pts


# ---------------------------------------------------------------------------
# Friction-cone feasibility (the grasp criterion)
# ---------------------------------------------------------------------------


@dataclass
class GraspFeasibilityResult:
    """Outcome of the friction-cone feasibility test."""
    feasible: bool                 # does a valid contact force set exist?
    grip_margin: float             # available capstan grip / required grip
    mu_available: float            # the mu we tested at
    total_normal_force: float      # sum of N_i for the returned solution
    total_friction_force: float    # sum of |t_i|
    min_local_margin: float        # worst |t_i| / (mu N_i), < 1 means safe
    residual: float                # equilibrium residual norm, +inf if infeasible
    normal_forces: np.ndarray      # (N,) N_i
    tangential_forces: np.ndarray  # (N, 2) t_i
    applied_wrench: np.ndarray     # (3,) the wrench we tried to balance
    wrap_angle: float              # total wrap angle (rad)
    n_iterations: int
    n_slipping: int                # contacts at their friction limit


def _grip_cap(mu: float, cable_tension_max: Optional[float]) -> Optional[float]:
    """Cap on total normal force implied by the available root tension.

    Belt model: the wrapped member carries the tension and touches the
    object.  For a SpiRob it is not the arm's capacity (module notes).
    The capstan relation bounds the normal force a wrap can produce by
    the tension driving it:

        N_total = (T_root - T_tip) / mu  <=  T_root / mu  <=  T_max / mu

    so a wrap that can only pull T_max of root tension cannot sustain
    more than T_max / mu of total normal force.  This is what makes the
    feasibility test load-sensitive: without it, the bare friction-cone
    criterion always succeeds, because pressing harder is always allowed.
    """
    if cable_tension_max is None:
        return None
    return cable_tension_max / mu


def _friction_cone_feasibility(
    contacts: Sequence[ContactPoint],
    applied_wrench: np.ndarray,
    mu: float,
    cable_tension_max: Optional[float] = None,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float, float, int]:
    """Solve for contact forces inside the friction cones.

    Formulates, for 2-D contact, unknowns {N_i >= 0, t_i in R}:

        min  sum_i N_i                        ( minimise grip force)
        s.t. sum_i (N_i * n_i + t_i * th_i) = -W   (force balance, 2 eqs)
             sum_i r_i x (N_i * n_i + t_i * th_i) = 0
                                                   (moment balance, 1 eq)
             |t_i| <= mu * N_i                (friction cone, N cones)
             sum_i N_i <= cable_tension_max/mu (actuation limit)

    where th_i is the unit tangent at contact i, i.e. n_i rotated by 90
    degrees.  In the plane each contact has exactly ONE tangential
    degree of freedom, so |t_i| <= mu N_i is the pair of linear
    inequalities t_i <= mu N_i and -t_i <= mu N_i.  The whole problem
    is therefore a LINEAR PROGRAM, which is what we solve: it is
    convex, has no local minima, and HiGHS returns a certified optimum
    or a certified proof of infeasibility.  (A generic NLP treatment
    that carries two tangential components per contact, or that states
    the cone constraints as equalities, is both wrong for the planar
    geometry and numerically fragile.)

    Args:
        contacts: contact geometry.
        applied_wrench: (3,) = (Fx, Fy, Mz) wrench the contacts must
                       resist, expressed about the origin.
        mu: friction coefficient.
        cable_tension_max: root tension T_max of the wrapped member (N),
            which caps sum N_i at T_max / mu (belt model, see the module
            notes; not a SpiRob cable tension).  None means unlimited,
            which certifies existence of a force set but says nothing
            about load capacity.

    Returns:
        (N, T, residual, min_margin, n_slipping).  N and T are None
        when the program is infeasible; residual is then +inf.
    """
    n = len(contacts)
    W = np.asarray(applied_wrench, dtype=float).reshape(3)
    positions = np.array([c.position for c in contacts])       # (n, 2)
    normals = np.array([c.normal for c in contacts])            # (n, 2)
    tangents = np.stack([-normals[:, 1], normals[:, 0]], axis=1)  # (n, 2)

    # z = [N_0..N_{n-1}, t_0..t_{n-1}]  ->  length 2n
    # Equilibrium:  A_eq @ z = -W
    A_eq = np.zeros((3, 2 * n))
    A_eq[0, :n] = normals[:, 0]          # x force from normal
    A_eq[0, n:] = tangents[:, 0]         # x force from friction
    A_eq[1, :n] = normals[:, 1]
    A_eq[1, n:] = tangents[:, 1]
    A_eq[2, :n] = positions[:, 0] * normals[:, 1] - positions[:, 1] * normals[:, 0]
    A_eq[2, n:] = positions[:, 0] * tangents[:, 1] - positions[:, 1] * tangents[:, 0]
    b_eq = -W

    # Friction cones:  t_i - mu N_i <= 0  and  -t_i - mu N_i <= 0
    A_ub = np.zeros((2 * n, 2 * n))
    for i in range(n):
        A_ub[2 * i, i] = -mu
        A_ub[2 * i, n + i] = 1.0
        A_ub[2 * i + 1, i] = -mu
        A_ub[2 * i + 1, n + i] = -1.0
    b_ub = np.zeros(2 * n)

    cap = _grip_cap(mu, cable_tension_max)
    if cap is not None:
        row = np.zeros(2 * n)
        row[:n] = 1.0
        A_ub = np.vstack([A_ub, row])
        b_ub = np.concatenate([b_ub, [cap]])

    c = np.zeros(2 * n)
    c[:n] = 1.0            # minimise total normal (grip) force
    bounds = [(0.0, None)] * n + [(None, None)] * n

    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                  bounds=bounds, method="highs")
    if not res.success:
        return None, None, float("inf"), float("inf"), 0

    z = res.x
    N = z[:n]
    t = z[n:]
    residual = float(np.linalg.norm(A_eq @ z - b_eq))

    with np.errstate(divide="ignore", invalid="ignore"):
        denom = mu * N
        margins = np.where(denom > 1e-12, np.abs(t) / denom, 0.0)
    min_margin = float(np.max(margins)) if len(margins) else 0.0
    n_slipping = int(np.count_nonzero(margins > 1.0 - 1e-6))
    T = (t[:, None] * tangents)          # (n, 2) friction force vectors
    return N, T, residual, min_margin, n_slipping


def is_grasp_stable(
    contacts: Sequence[ContactPoint],
    applied_wrench: np.ndarray,
    mu: float,
    cable_tension_max: Optional[float] = None,
) -> GraspFeasibilityResult:
    """Test whether the contact set can hold the applied wrench.

    Args:
        contacts: contact geometry (see contacts_on_circle,
                  contacts_from_backbone).
        applied_wrench: (3,) = (Fx, Fy, Mz) the contacts must resist.
        mu: friction coefficient between the contacting surface and the
            object (for a SpiRob, the unit material on the object).
        cable_tension_max: root tension T_max of the wrapped member (N),
            capping sum N_i at T_max / mu (belt model, see the module
            notes).  Default None = unlimited, which certifies only
            existence of a force set, not load capacity.  Set it to make
            the test load-sensitive.

    Returns:
        GraspFeasibilityResult.  feasible=True means a contact force set
        inside the friction cones exists that balances the wrench.
    """
    if mu <= 0:
        raise ValueError("mu must be > 0.")
    if len(contacts) < 3:
        raise ValueError("Need at least 3 contacts for a 2-D grasp.")
    W = np.asarray(applied_wrench, dtype=float).reshape(3)
    alpha = wrap_angle_rad(contacts)

    N, T, residual, min_margin, n_slip = _friction_cone_feasibility(
        contacts, W, mu, cable_tension_max=cable_tension_max,
    )
    feasible = N is not None
    if feasible:
        total_N = float(np.sum(N))
        total_T = float(np.sum(np.linalg.norm(T, axis=1)))
        residual = float(residual)
        min_margin = float(min_margin)
        n_slipping = int(n_slip)
        cap = _grip_cap(mu, cable_tension_max)
        margin = (cap / total_N) if (cap is not None and total_N > 1e-15) else float("inf")
    else:
        total_N = 0.0
        total_T = 0.0
        N = np.zeros(len(contacts))
        T = np.zeros((len(contacts), 2))
        margin = 0.0
        n_slipping = 0

    return GraspFeasibilityResult(
        feasible=feasible,
        grip_margin=margin,
        mu_available=mu,
        total_normal_force=total_N,
        total_friction_force=total_T,
        min_local_margin=min_margin,
        residual=residual,
        normal_forces=N,
        tangential_forces=T,
        applied_wrench=W,
        wrap_angle=alpha,
        n_iterations=0,
        n_slipping=n_slipping,
    )


def load_capacity(
    contacts: Sequence[ContactPoint],
    direction: Sequence[float],
    mu: float,
    cable_tension_max: Optional[float] = None,
) -> float:
    """Largest wrench magnitude along `direction` this wrap can hold.

    This, not "what friction coefficient is needed", is the useful design
    number.  Asking for a required mu is degenerate here: the normal force
    is a free variable, so for any mu > 0 the arm can always trade friction
    for gripping force (N ~ 1/mu) and the answer collapses to zero.  The
    binding constraint is the actuation limit, here the belt-model cap
    `cable_tension_max`.

    which is again a linear program, so the answer is exact.
    `cable_tension_max = None` means an ideal actuator and returns +inf.

    Note this is the FRICTION-GRASP model, in which each contact carries
    an independent normal force.  Its capacity therefore grows with the
    angular coverage of the contact set and saturates once the contacts
    cover the full circle: extra wrap past full circumferential contact
    buys nothing.  That is a different statement from the capstan/rope
    model in `required_normal_force`, where the whole wrap is one member
    whose tension decays along it, so its normal force saturates at
    T_root / mu.  Use the capstan form for a rope or belt, this one to
    judge a given contact set.

    Args:
        contacts: contact geometry.
        direction: (3,) unit wrench direction to load along; fixed, so
            only the direction matters and it need not be normalised.
        mu: friction coefficient between the contacting surface and the
            object.
        cable_tension_max: root tension T_max of the wrapped member (N);
            belt-model cap sum N_i <= T_max / mu (module notes).

    Returns:
        Maximum load along `direction` (N, or N*m if the direction has a
        moment component), or +inf when unconstrained.
    """
    n = len(contacts)
    if n < 3:
        raise ValueError("Need at least 3 contacts for a 2-D grasp.")
    if mu <= 0:
        return 0.0
    if cable_tension_max is None:
        return float("inf")
    d = np.asarray(direction, dtype=float).reshape(3)
    norm = float(np.linalg.norm(d))
    if norm < 1e-12:
        raise ValueError("direction must be non-zero.")
    d = d / norm

    normals = np.array([c.normal for c in contacts])
    tangents = np.stack([-normals[:, 1], normals[:, 0]], axis=1)
    positions = np.array([c.position for c in contacts])

    # z = [N (n), t (n), s (1)] -> length 2n + 1
    m = 2 * n + 1
    A_eq = np.zeros((3, m))
    A_eq[0, :n] = normals[:, 0]
    A_eq[0, n:2 * n] = tangents[:, 0]
    A_eq[1, :n] = normals[:, 1]
    A_eq[1, n:2 * n] = tangents[:, 1]
    A_eq[2, :n] = positions[:, 0] * normals[:, 1] - positions[:, 1] * normals[:, 0]
    A_eq[2, n:2 * n] = positions[:, 0] * tangents[:, 1] - positions[:, 1] * tangents[:, 0]
    # The load enters as s * d, and d is a FIXED direction, so this stays
    # linear in the combined variable (z, s).
    A_eq[:, 2 * n] = d

    A_ub = np.zeros((2 * n, m))
    for i in range(n):
        A_ub[2 * i, i] = -mu
        A_ub[2 * i, n + i] = 1.0
        A_ub[2 * i + 1, i] = -mu
        A_ub[2 * i + 1, n + i] = -1.0
    b_ub = np.zeros(2 * n)
    cap = _grip_cap(mu, cable_tension_max)
    if cap is not None:
        row = np.zeros(m)
        row[:n] = 1.0
        A_ub = np.vstack([A_ub, row])
        b_ub = np.concatenate([b_ub, [cap]])

    c = np.zeros(m)
    c[2 * n] = -1.0            # maximise s
    bounds = [(0.0, None)] * n + [(None, None)] * n + [(0.0, None)]
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=np.zeros(3),
                  bounds=bounds, method="highs")
    if not res.success:
        return 0.0
    return float(max(0.0, res.x[2 * n]))


# ---------------------------------------------------------------------------
# Normal-force indeterminacy:  what range of grip forces is admissible?
# ---------------------------------------------------------------------------


@dataclass
class IndeterminacyResult:
    """The range of admissible total normal forces for a stable grasp."""
    N_min: float                 # smallest total normal force that works
    N_max: float                 # largest total normal force admissible
    N_nominal: float             # the minimum-grip solution from the LP
    N_feasible_solution: np.ndarray
    is_indeterminate: bool       # N_max > 1.5 * N_min
    width_ratio: float           # N_max / N_min  (grip safety factor)


def normal_force_indeterminacy(
    contacts: Sequence[ContactPoint],
    applied_wrench: np.ndarray,
    mu: float,
    cable_tension_max: Optional[float] = None,
) -> IndeterminacyResult:
    """Bound the total normal force over all statically admissible grasps.

    The contact forces of a multi-contact friction grasp are statically
    indeterminate: many distinct normal-force distributions balance the
    same external wrench.  This is not a modelling defect -- it is the
    mechanism by which a continuum arm adapts its load sharing as the
    object rolls or deforms.  Here we quantify it.

    The two ends of the range come from different places, and both are
    needed for the ratio to mean anything:

      *  N_min is the least gripping force that can balance the wrench.
         It is the value of the minimum-grip linear program, so it is
         an attained optimum, not a bound.
      *  N_max is the largest total normal force the wrapped member can
         produce in the belt model, the capstan ceiling T_max / mu (for a
         SpiRob this is not the arm's limit, see the module notes).
         Without an actuation limit
         N_max is unbounded: an infinitely strong arm can always press
         harder, which is why a bare friction-cone test cannot fail on a
         heavy load.

    Their ratio is the grip safety factor: how much headroom the
    actuator has over what this particular load demands.

    Returns:
        IndeterminacyResult.
    """
    res = is_grasp_stable(contacts, applied_wrench, mu=mu,
                          cable_tension_max=cable_tension_max)
    if not res.feasible:
        raise ValueError(
            "grasp is not feasible at this mu, so the admissible set is "
            "empty and the indeterminacy is undefined."
        )
    N_min = res.total_normal_force
    cap = _grip_cap(mu, cable_tension_max)
    N_max = float("inf") if cap is None else float(cap)
    ratio = (N_max / N_min) if N_min > 1e-15 else float("inf")
    return IndeterminacyResult(
        N_min=N_min,
        N_max=N_max,
        N_nominal=res.total_normal_force,
        N_feasible_solution=res.normal_forces,
        is_indeterminate=ratio > 1.5,
        width_ratio=ratio,
    )


__all__ = [
    "capstan_ratio",
    "required_normal_force",
    "critical_wrap_angle",
    "required_cable_tension",
    "grip_margin",
    "wrap_angle_rad",
    "ContactPoint",
    "contacts_on_circle",
    "contacts_from_backbone",
    "GraspFeasibilityResult",
    "is_grasp_stable",
    "load_capacity",
    "IndeterminacyResult",
    "normal_force_indeterminacy",
]
