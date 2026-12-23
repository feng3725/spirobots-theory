"""
Dynamic whipping:  transverse wave dynamics on the coiled backbone.

Innovation #9 (closes the paper's largest dynamics gap):

Wang/Freris/Wei 2024 is almost entirely quasi-static.  It analyses
cable-length control, packing order, and static grasping -- it says
nothing about what happens when the robot MOVES.  Yet a coiled
continuum arm is exactly the structure most exposed to dynamic
instability: as the arm accelerates, inertia in the outer coils
exceeds the restoring stiffness of the inner ones, and the arm whips,
oscillates, or (past a threshold) buckles into a transverse
instability.

The modelling obstacle is that the Cosserat-rod equations with the
inextensibility constraint |dr/ds| = 1 form a **differential-algebraic
system**: the axial tension is a Lagrange multiplier, not a state, so
you cannot simply write a wave equation and march it in time.

This module works around that with a **hybrid formulation** that is
standard for cable robotics and that we make explicit here.  The
backbone is discretised into N nodes.  We carry a nodal state

    (r_i, v_i)   for i = 0..N,

with r_i the 3-D position, v_i the velocity.  The inextensibility
constraint is enforced by a stiff axial spring between consecutive
nodes, and the bending stiffness by a discrete curvature-energy term.
This is a *penalty / compliant* formulation: it replaces the hard
constraint by a very stiff one.  That choice buys three things:

  1.  The system becomes an ordinary ODE in state space, so it can be
      integrated with a standard explicit Runge-Kutta and analysed with
      a linearised eigenvalue sweep.
  2.  The tension is no longer a Lagrange multiplier; it emerges as the
      axial spring force, which is also what the capstan friction model
      needs (see mechanics.solve_capstan_tension).
  3.  Adding a viscous damping proportional to relative axial strain
      rate gives a Rayleigh-type dissipation that is physically the
      internal (material) damping of the arm, and yields the observed
      high, strongly damped whirling modes.

The energy functional is

    E = 1/2 sum_i m_i |v_i|^2                              (kinetic)
      + 1/2 sum_i k_s (|r_{i+1} - r_i| - ds_0)^2  (stretch, k_s = EA/ds)
      + 1/2 sum_i k_b |r_{i+1} - 2r_i + r_{i-1}|^2          (bending)
      + m g sum_i z_i                                     (gravity)
    with the axial rate-dissipation term 1/2 c sum_i (axial_rate_i)^2

Stretch and bending penalties are the standard discrete curvature-energy
finite-difference forms of the continuous rod energy
    E = (EA/2) int |r'|^2 ds  +  (EI/2) int |r''|^2 ds,
which is the Kirchhoff / Euler-elastica model of a slender rod.  The
stretch term is measured from the STRESS-FREE length
ds_0 = ds (1 - T/EA) rather than from zero, so the straight uniformly
spaced configuration is in equilibrium carrying exactly the pre-tension
T, and its gradient is the tension law  T_i = k_s (|d_i| - ds_0) d_i/|d_i|,
which is the quantity the capstan friction model needs.

Two closed-form results are recovered and used as verification:

  *  **Straight rod, no stretch, no gravity** reduces to a transverse
     wave with group velocity c = sqrt(T/mu) and frequencies
     omega_n = (n*pi/2L)*sqrt(T/mu) for fixed-free, or
     omega_n = (n*pi/L)*sqrt(T/mu) for fixed-fixed.  We check against
     this.

  *  **Taut string limit** (bending stiffness -> 0, tension from the
     cable) gives the familiar "snake slithering" dispersion
     omega = c |k| for a periodic domain; we check the first few
     eigenvalues against c |k|.

The payoff for design:  we can now answer "does the variable-pitch
spiral whip more or less than the constant-pitch one?" and "how fast
can the tip be moved before the arm buckles?"  -- neither of which the
paper addresses at all.

References:
  * Wang, Freris, Wei, Device 2024, arXiv:2303.09861
  * Euler elastica / Kirchhoff rod:  Landau & Lifshitz, Elasticity
  * Snake locomotion & slithering waves:  Alexander & Cantor 1973;
    Hu, Chen, 2014 (ICRA)
  * Discrete elastic rod simulation:  Bergou et al., SIGGRAPH 2006
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import eigh
from scipy.integrate import solve_ivp


# ---------------------------------------------------------------------------
# Material / geometry spec
# ---------------------------------------------------------------------------


@dataclass
class RodParams:
    """Material and geometry of the discretized rod.

    Attributes:
        length: total arc length L (m).
        n_nodes: number of discrete nodes (>= 3).  Segment length is
                 L / (n_nodes - 1).
        mass_per_length: linear density mu (kg/m).
        EA: axial stiffness (N).  Large value => near-inextensible.
        EI: bending stiffness (N*m^2).  Small => flexible / string-like.
        pre_tension: axial tension the arm is held at (N), >= 0.  This is
             what the cables supply in the real device.  It shortens the
             stress-free segment length to seg_length * (1 - T/EA), so
             the geometrically straight configuration is under tension
             and therefore has a transverse restoring force.  Without it
             a straight rod has no transverse stiffness at all: a rigid
             sideways velocity is an exact equilibrium, and the taut
             string limit exists only as a linearization rather than as
             a dynamical regime.  Must be < EA.
        damping_c: axial strain-rate damping coefficient (N*s/m), >= 0.
        gravity: gravitational acceleration (m/s^2), 0 to disable.
        base_pinned: if True the root node is fixed in space.
        tip_free: if True the tip has no restoring term beyond the
                  segment stiffness (the default for a free arm).
    """
    length: float
    n_nodes: int
    mass_per_length: float = 0.05
    EA: float = 2.0
    EI: float = 2.0e-4
    pre_tension: float = 0.0
    damping_c: float = 0.02
    gravity: float = 0.0
    base_pinned: bool = True
    tip_free: bool = True

    def __post_init__(self) -> None:
        if self.length <= 0:
            raise ValueError("length must be > 0.")
        if self.n_nodes < 3:
            raise ValueError("n_nodes must be >= 3.")
        if self.mass_per_length <= 0:
            raise ValueError("mass_per_length must be > 0.")
        if self.EA <= 0:
            raise ValueError("EA must be > 0.")
        if self.EI < 0:
            raise ValueError("EI must be >= 0.")
        if self.pre_tension < 0:
            raise ValueError("pre_tension must be >= 0.")
        if self.pre_tension >= self.EA:
            raise ValueError(
                "pre_tension must be < EA, otherwise the stress-free "
                "segment length is zero or negative."
            )
        if self.damping_c < 0:
            raise ValueError("damping_c must be >= 0.")
        if self.gravity < 0:
            raise ValueError("gravity must be >= 0.")

    @property
    def seg_length(self) -> float:
        """Discrete segment length ds (m)."""
        return self.length / (self.n_nodes - 1)

    @property
    def rest_length(self) -> float:
        """Stress-free length of one segment (m).

        Shorter than the geometric segment length by exactly the amount
        the pre-tension stretches it, so a straight rod at spacing ds is
        in equilibrium under `pre_tension`.
        """
        return self.seg_length - self.pre_tension / self.k_stretch

    @property
    def node_mass(self) -> float:
        """Lumped mass per node (kg)."""
        return self.mass_per_length * self.seg_length

    @property
    def k_stretch(self) -> float:
        """Axial spring stiffness per segment (N/m)."""
        return self.EA / self.seg_length

    @property
    def k_bend(self) -> float:
        """Bending penalty stiffness per interior node (N/m)."""
        if self.EI <= 0:
            return 0.0
        # Discrete curvature energy (EI/2) * |r''|^2 ds  with
        # r'' ~ (r_{i+1} - 2 r_i + r_{i-1}) / ds^2, integrated over ds
        # and lumped:  k_bend * |d2r|^2 with k_bend = EI / ds^3.
        return self.EI / (self.seg_length ** 3)

    @property
    def c_axial(self) -> float:
        """Axial damping coefficient per segment (N*s/m)."""
        return self.damping_c


# ---------------------------------------------------------------------------
# Energy and forces
# ---------------------------------------------------------------------------


def _segment_vectors(r: np.ndarray) -> np.ndarray:
    """Displacement vectors d_i = r_{i+1} - r_i for each segment.

    Args:
        r: (N, 3) node positions.

    Returns:
        (N-1, 3) segment vectors.
    """
    return r[1:] - r[:-1]


def rod_energy(
    r: np.ndarray,
    v: np.ndarray,
    params: RodParams,
) -> float:
    """Total mechanical energy of the discretized rod.

    E = kinetic + stretch + bending + gravity-potential.

    Args:
        r: (N, 3) positions.
        v: (N, 3) velocities.
        params: RodParams.

    Returns:
        Energy in joules.
    """
    r = np.asarray(r, dtype=float)
    v = np.asarray(v, dtype=float)
    n = len(r)
    if r.shape != (n, 3) or v.shape != (n, 3):
        raise ValueError("r and v must both be (N, 3).")

    m = params.node_mass
    # Kinetic
    E = 0.5 * m * float(np.sum(v ** 2))

    # Stretch, measured from the stress-free length so the straight
    # configuration carries only the pre-tension, not a spurious
    # "already stretched" energy.
    d = _segment_vectors(r)
    seg_len = np.linalg.norm(d, axis=1)
    E += 0.5 * params.k_stretch * float(np.sum((seg_len - params.rest_length) ** 2))

    # Bending: second difference on interior nodes
    if params.EI > 0:
        d2 = r[2:] - 2.0 * r[1:-1] + r[:-2]
        E += 0.5 * params.k_bend * float(np.sum(d2 ** 2))

    # Gravity
    if params.gravity > 0:
        E += m * params.gravity * float(np.sum(r[:, 2]))

    return E


def rod_dissipation(
    r: np.ndarray,
    v: np.ndarray,
    params: RodParams,
) -> float:
    """Viscous dissipation power of the axial damper.

    The damper acts on the RATE OF STRETCH, i.e. the axial component of
    the relative nodal velocity:

        d_i = r_{i+1} - r_i,   v_i = v_{i+1} - v_i
        P = c * sum_i ( (v_i . d_i / |d_i|)^2 )

    Returns:
        Instantaneous dissipated power (W, >= 0).
    """
    if params.damping_c <= 0:
        return 0.0
    r = np.asarray(r, dtype=float)
    v = np.asarray(v, dtype=float)
    d = _segment_vectors(r)
    dv = v[1:] - v[:-1]
    seg_len = np.linalg.norm(d, axis=1)
    seg_len = np.where(seg_len > 1e-12, seg_len, 1e-12)
    axial_rate = np.sum(dv * d, axis=1) / seg_len
    return float(params.c_axial * np.sum(axial_rate ** 2))


def internal_forces(
    r: np.ndarray,
    params: RodParams,
) -> np.ndarray:
    """Internal (conservative) forces on each node from stretch + bending.

    These are -grad_r of the elastic energy.

    Stretch: the gradient of 1/2 k_s sum (|d_i| - ds)^2 is the tension
    law, so the force on node i is

        F_i = k_s [ (|d_{i-1}| - ds) d_{i-1}^hat - (|d_i| - ds) d_i^hat ]

    with the missing end segments contributing zero.

    Bending: the gradient of 1/2 k_b sum |d2_j|^2 with
    d2_j = r_{j+2} - 2 r_{j+1} + r_j gives the discrete third
    difference, i.e. the fourth-order stencil

        F_bend_i = -k_b ( r_{i-2} - 4 r_{i-1} + 6 r_i - 4 r_{i+1} + r_{i+2} )

    truncated where an index falls outside [0, n-1].  This is exactly
    what -(k_b * D2^T D2) u gives, with D2 the second-difference matrix
    used in build_linearized_matrices, so the force and the linearized
    stiffness cannot drift apart.

    Args:
        r: (N, 3) positions.
        params: RodParams.

    Returns:
        (N, 3) net internal force on each node.
    """
    r = np.asarray(r, dtype=float)
    n = len(r)
    d = _segment_vectors(r)                             # (N-1, 3)
    seg_len = np.linalg.norm(d, axis=1)
    seg_len = np.where(seg_len > 1e-12, seg_len, 1e-12)
    # Tension in each segment, vector form (the force pulling the ends together)
    seg_force = (params.k_stretch * (seg_len - params.rest_length))[:, None] * (d / seg_len[:, None])

    F = np.zeros((n, 3))
    F[:-1] += seg_force
    F[1:] -= seg_force

    if params.EI > 0 and n >= 3:
        D2 = _second_diff_matrix(n)
        F += -params.k_bend * (D2.T @ (D2 @ r))

    return F


def damping_forces(
    r: np.ndarray,
    v: np.ndarray,
    params: RodParams,
) -> np.ndarray:
    """Axial damping force on each node.

    F_damp_i is assembled segment-by-segment from the axial rate:

        f_i = c * (axial_rate_i) * unit(d_i)
    applied with opposite signs at the two ends of the segment, so the
    total is momentum-conserving (pure internal dissipation).

    Returns:
        (N, 3) damping force on each node.
    """
    r = np.asarray(r, dtype=float)
    v = np.asarray(v, dtype=float)
    n = len(r)
    F = np.zeros((n, 3))
    if params.damping_c <= 0:
        return F
    d = _segment_vectors(r)
    dv = v[1:] - v[:-1]
    seg_len = np.linalg.norm(d, axis=1)
    seg_len = np.where(seg_len > 1e-12, seg_len, 1e-12)
    unit_d = d / seg_len[:, None]
    axial_rate = np.sum(dv * unit_d, axis=1)
    seg_force = (params.c_axial * axial_rate)[:, None] * unit_d
    for i in range(n - 1):
        F[i] += seg_force[i]
        F[i + 1] -= seg_force[i]
    return F


# ---------------------------------------------------------------------------
# Dynamics
# ---------------------------------------------------------------------------


def _rhs(
    t: float,
    y: np.ndarray,
    params: RodParams,
    gravity_vec: np.ndarray,
) -> np.ndarray:
    """RHS of the compliant-constraint rod ODE.

    State layout: y = [r (3N), v (3N)]  -> length 6N.
    """
    n = params.n_nodes
    r = y[: 3 * n].reshape(n, 3)
    v = y[3 * n:].reshape(n, 3)

    m = params.node_mass
    F = internal_forces(r, params)
    F += damping_forces(r, v, params)
    F += m * gravity_vec

    if params.base_pinned:
        F[0] = 0.0

    acc = F / m
    if params.base_pinned:
        acc[0] = 0.0

    return np.concatenate([v.ravel(), acc.ravel()])


def simulate_rod(
    params: RodParams,
    r0: np.ndarray,
    v0: Optional[np.ndarray] = None,
    t_span: Tuple[float, float] = (0.0, 1.0),
    n_outputs: int = 200,
    gravity_vec: Tuple[float, float, float] = (0.0, 0.0, -9.81),
    method: str = "RK45",
) -> dict:
    """Integrate the rod dynamics forward.

    Args:
        params: RodParams.
        r0: (N, 3) initial positions.
        v0: (N, 3) initial velocities (zeros if None).
        t_span: (t0, t1) integration window (s).
        n_outputs: number of output samples.
        gravity_vec: gravity direction/magnitude (m/s^2).
        method: scipy solve_ivp method.

    Returns:
        dict with keys:
            t: (T,) time samples
            r: (T, N, 3) positions
            v: (T, N, 3) velocities
            tip: (T, 3) tip position
            tip_speed: (T,) tip speed magnitude
    """
    n = params.n_nodes
    r0 = np.asarray(r0, dtype=float)
    if r0.shape != (n, 3):
        raise ValueError(f"r0 must have shape ({n}, 3).")
    if v0 is None:
        v0 = np.zeros_like(r0)
    v0 = np.asarray(v0, dtype=float)
    if v0.shape != (n, 3):
        raise ValueError(f"v0 must have shape ({n}, 3).")

    g = np.array(gravity_vec, dtype=float)
    if params.gravity <= 0:
        g = np.zeros(3)

    y0 = np.concatenate([r0.ravel(), v0.ravel()])
    t_eval = np.linspace(t_span[0], t_span[1], n_outputs)
    sol = solve_ivp(
        lambda t, y: _rhs(t, y, params, g),
        t_span=t_span, y0=y0, method=method, t_eval=t_eval,
        rtol=1e-8, atol=1e-10,
    )
    if not sol.success:
        raise RuntimeError(f"Rod integration failed: {sol.message}")

    r = sol.y[: 3 * n].T.reshape(-1, n, 3)
    v = sol.y[3 * n:].T.reshape(-1, n, 3)
    tip = r[:, -1, :]
    tip_speed = np.linalg.norm(v[:, -1, :], axis=1)
    return {"t": sol.t, "r": r, "v": v, "tip": tip, "tip_speed": tip_speed}


# ---------------------------------------------------------------------------
# Linearized modal analysis  (the key design tool)
# ---------------------------------------------------------------------------


def _first_diff_matrix(n: int) -> np.ndarray:
    """(n-1, n) first-difference operator: row i is r_{i+1} - r_i."""
    D = np.zeros((max(n - 1, 0), n))
    for i in range(n - 1):
        D[i, i] = -1.0
        D[i, i + 1] = 1.0
    return D


def _second_diff_matrix(n: int) -> np.ndarray:
    """(n-2, n) second-difference operator: row j is r_{j+2} - 2 r_{j+1} + r_j."""
    D = np.zeros((max(n - 2, 0), n))
    for j in range(n - 2):
        D[j, j] = 1.0
        D[j, j + 1] = -2.0
        D[j, j + 2] = 1.0
    return D


def build_linearized_matrices(
    params: RodParams,
    r0: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build (M, K, C) for the linearized rod about configuration r0.

    The stretch term of the energy is (k_s/2) sum (|d_i| - ds_0)^2, whose
    gradient is the tension law T_i = k_s (|d_i| - ds_0) d_i/|d_i|.
    Differentiating THAT (not the unnormalised vector spring) gives the
    exact per-segment tangent stiffness at the current configuration:

        dF_i/du = k_s [ u u^T + beta_i (I - u u^T) ],
        beta_i = (|d_i| - ds_0) / |d_i|

    so a segment resists motion ALONG itself at k_s = EA/ds and motion
    PERPENDICULAR to itself at k_s * beta_i, which is the actual tension
    divided by the axial stiffness.  That is the whole point of a
    tensioned string -- its wave speed is sqrt(T/mu), not
    sqrt(EA/mu) -- and it is why a slack or coiled segment is floppy
    transverse to itself even though EA is large.

    Two things a plain k_s D1^T D1 stencil gets wrong: it has no
    transverse stiffness at all when T = 0, and it ignores r0 entirely,
    so it reports a tightly coiled backbone as stiff as a straight one.

    Assembled as

        K3 = sum_i k_s [ u_i u_i^T + beta_i (I - u_i u_i^T) ] G_i G_i^T

    with G_i the i-th first-difference row.  Bending is isotropic, so it
    stays a clean Gram matrix:

        K_bend = k_b D2^T D2

    Mass is lumped, M = m * I_{3N}.  The damping matrix is Rayleigh,
    C = (c_axial / k_s) * K, i.e. proportional to the elastic stiffness.

    Args:
        params: RodParams.
        r0: (N, 3) equilibrium configuration.  This DOES enter the
            stiffness: both beta_i and the direction u_i follow the
            local segment geometry.

    Returns:
        (M, K, C) each (3N, 3N), with base-pinned rows/cols zeroed.
    """
    n = params.n_nodes
    r0 = np.asarray(r0, dtype=float)
    if r0.shape != (n, 3):
        raise ValueError(f"r0 must have shape ({n}, 3).")
    if n < 2:
        raise ValueError("n_nodes must be >= 2 to build a stiffness.")

    ks = params.k_stretch

    d = _segment_vectors(r0)                            # (N-1, 3)
    seg = np.linalg.norm(d, axis=1)
    seg = np.where(seg > 1e-12, seg, 1e-12)
    u = d / seg[:, None]                                # (N-1, 3) unit tangents
    # beta_i: transverse stiffness per unit axial stiffness
    beta = (seg - params.rest_length) / seg

    # Per-segment 3x3 tangent stiffness: ks [ u u^T + beta (I - u u^T) ]
    outer = u[:, :, None] * u[:, None, :]              # (N-1, 3, 3)
    eye = np.broadcast_to(np.eye(3), outer.shape)
    M_seg = ks * (outer + beta[:, None, None] * (eye - outer))

    # G: (N-1, N) first differences, row i = e_{i+1} - e_i
    idx = np.arange(n - 1)
    G = np.zeros((n - 1, n))
    G[idx, idx] = -1.0
    G[idx, idx + 1] = 1.0

    # K3[a, b] = sum_i M_seg[i] * G[i, a] * G[i, b], laid out node-major
    # so that K[3a + c, 3b + c'] matches the (r, v) state layout used by
    # _rhs.  (np.kron(K3, I3) would NOT: that is the coord-major order.)
    K3 = np.einsum("icd,ia,ib->acbd", M_seg, G, G).reshape(3 * n, 3 * n)

    if params.EI > 0:
        D2 = _second_diff_matrix(n)
        Kb = params.k_bend * (D2.T @ D2)
        K3 = K3 + np.kron(Kb, np.eye(3))

    K = K3

    # Mass (lumped)
    M = np.diag(np.full(3 * n, params.node_mass))

    # Rayleigh damping proportional to the elastic stiffness
    C = np.zeros((3 * n, 3 * n))
    if params.damping_c > 0 and ks > 0:
        C = (params.c_axial / ks) * K

    # Pin the base
    if params.base_pinned:
        for j in range(3):
            for i in range(3 * n):
                K[i, 3 * 0 + j] = 0.0
                K[3 * 0 + j, i] = 0.0
                C[i, 3 * 0 + j] = 0.0
                C[3 * 0 + j, i] = 0.0
        M[3 * 0: 3 * 0 + 3, 3 * 0: 3 * 0 + 3] = 0.0

    return M, K, C


@dataclass
class ModalResult:
    """Modal analysis of the linearized rod."""
    frequencies_hz: np.ndarray   # (3N,) damped-free natural frequencies
    mode_shapes: np.ndarray       # (3N, n_modes) eigenvectors (columns)
    damping_ratios: np.ndarray    # (n_modes,) modal damping ratio
    fundamental_hz: float         # lowest non-zero frequency


def rigid_mode_tolerance(omega_sq: np.ndarray) -> float:
    """Eigenvalue (omega^2) below which a mode counts as a rigid-body mode.

    A pinned (or free) rod has zero-frequency rigid-body modes. Their
    computed eigenvalues are rounding noise of order eps * max|omega^2|,
    which can come out slightly positive (around 1e-6 Hz for the test
    rods in tests/test_theory_v3.py) and must not be reported as the
    fundamental. An absolute cutoff in Hz depends on the units and on
    the BLAS; this tolerance is relative, like the default rank tolerance
    of numpy.linalg.matrix_rank, with a safety factor of 100:

        tol = 100 * n * eps * max(omega^2)

    For the straight test rods (EI = 1e-4 to 1, EA = 2, 31 nodes) the
    rigid modes come out below 1e-16 * max(omega^2) and the softest
    elastic mode at 4e-7 to 2e-5 * max(omega^2); the tolerance is
    2e-12 * max(omega^2).
    """
    w2 = np.asarray(omega_sq, dtype=float)
    if w2.size == 0:
        return 0.0
    return 100.0 * w2.size * np.finfo(float).eps * max(float(np.max(w2)), 0.0)


def modal_analysis(
    params: RodParams,
    r0: np.ndarray,
    n_modes: int = 10,
) -> ModalResult:
    """Eigen-analysis of the linearized rod.

    Solves the generalized problem K phi = omega^2 M phi and, for a
    Rayleigh-damped system, the first-order problem to obtain the modal
    damping ratio of each mode.

    Args:
        params: RodParams.
        r0: (N, 3) equilibrium configuration.
        n_modes: how many modes to return.

    Returns:
        ModalResult.
    """
    M, K, C = build_linearized_matrices(params, r0)
    dim = K.shape[0]
    n = params.n_nodes

    # Free coordinates (exclude pinned base)
    free = [i for i in range(dim) if not (params.base_pinned and 3 * 0 <= i < 3)]
    Mf = M[np.ix_(free, free)]
    Kf = K[np.ix_(free, free)]
    Cf = C[np.ix_(free, free)]

    # Undamped: solve K phi = omega^2 M phi
    m_vals, phi = eigh(Kf, Mf)
    m_vals = np.maximum(m_vals, 0.0)
    elastic = m_vals > rigid_mode_tolerance(m_vals)   # False for rigid-body modes
    omega = np.sqrt(m_vals)
    freqs = omega / (2.0 * math.pi)

    # Damped:  M qdd + C qd + K q = 0  ->  first-order state
    nf = len(free)
    A = np.zeros((2 * nf, 2 * nf))
    A[:nf, nf:] = np.eye(nf)
    A[nf:, :nf] = -np.linalg.solve(Mf, Kf)
    A[nf:, nf:] = -np.linalg.solve(Mf, Cf)
    eigvals = np.linalg.eigvals(A)
    # Damped frequencies and ratios
    damp_omega = np.abs(eigvals.imag)
    damp_freqs = damp_omega / (2.0 * math.pi)
    # Modal damping ratio: zeta = Re(lambda)/|lambda|
    with np.errstate(divide="ignore", invalid="ignore"):
        zeta = np.where(
            np.abs(eigvals) > 0, -eigvals.real / np.abs(eigvals), 0.0
        )

    # Keep the first n_modes undamped frequencies
    k = min(n_modes, len(freqs))
    idx = np.argsort(freqs)[:k]
    sel_freqs = freqs[idx]
    sel_modes = phi[:, idx]
    # Map the mode shapes back to the full (3N) space, zero on the
    # pinned coordinates.  sel_modes is (nf, k): one COLUMN per mode.
    full_modes = np.zeros((dim, k))
    full_modes[free, :] = sel_modes

    # Match damping ratios to undamped modes by frequency proximity
    sel_zeta = np.zeros(k)
    for j, (f, el) in enumerate(zip(sel_freqs, elastic[idx])):
        if el:
            near = np.argmin(np.abs(damp_freqs - f))
            sel_zeta[j] = zeta[near]

    # Fundamental: lowest elastic (non-rigid-body) mode
    pos = np.sort(freqs[elastic])
    fundamental = float(pos[0]) if len(pos) else 0.0

    return ModalResult(
        frequencies_hz=sel_freqs,
        mode_shapes=full_modes,
        damping_ratios=sel_zeta,
        fundamental_hz=fundamental,
    )


def mode_planarity(
    modal: ModalResult,
    planarity_tol: float = 1e-6,
    degen_tol: float = 1e-8,
) -> np.ndarray:
    """Per mode, the fraction of modal energy out of the x-z plane.

    The modes are laid out node-major as (r, v) triples, so the
    out-of-plane components are every third entry starting at index 1.
    A value near 1 means the mode vibrates purely in y; near 0 means it
    lives in the x-z plane.

    The naive energy-fraction is exact only when the mode is
    non-degenerate.  For a straight rod the two transverse polarisations
    share a frequency exactly, so the eigensolver is free to return any
    rotation of the degenerate subspace, and the raw fractions come out
    as arbitrary numbers in [0, 1] (e.g. 0.31 and 0.69 for the
    fundamental pair at EA = 200) rather than 1.0 and 0.0.  Coiling
    splits the pair, so for a coil the eigenvectors are already clean.

    This function detects frequency-degenerate pairs (relative gap
    smaller than `degen_tol`) and, for each pair, rotates the basis to
    the natural one -- one mode labelled pure y, the other pure z.
    That is what makes the threshold-based classification in
    `modal_spectrum_comparison` work on a straight rod: with the raw
    fractions a transverse pair at EA = 200 sits in the indeterminate
    middle band (0.31, 0.69) and neither member is classified as O or
    i.  After the rotation, the pair reads exactly 1.0 and 0.0 and
    classification is well-defined.

    The mode shapes themselves are NOT modified -- the rotation is
    applied to the energy fractions only, so any code that reads
    `modal.mode_shapes` directly still sees the eigensolver's output.
    For a non-degenerate mode the raw and rotated fractions coincide.
    Clusters of three or more degenerate modes are left as-is: the
    model's only 2D degeneracy is the transverse (y, z) subspace, and
    the rest of the spectrum is non-degenerate in practice.

    Args:
        modal: ModalResult from modal_analysis.
        planarity_tol: treat |energy| below this fraction of the largest
            component energy as zero.
        degen_tol: relative frequency gap below which two modes are
            treated as a degenerate pair.

    Returns:
        (n_modes,) array of out-of-plane energy fractions, each in [0, 1],
        in the natural (y, z) basis.
    """
    phi = np.asarray(modal.mode_shapes, dtype=float)
    if phi.ndim != 2 or phi.shape[1] == 0:
        return np.zeros(0)
    total = np.sum(phi ** 2, axis=0)
    out_of_plane = np.sum(phi[1::3, :] ** 2, axis=0)
    floor = planarity_tol * float(np.max(total)) if total.size else 0.0
    safe = np.where(total > floor, total, 1.0)
    frac = out_of_plane / safe
    planarity = np.where(total > floor, frac, 0.0)

    freq = np.asarray(modal.frequencies_hz, dtype=float)
    n = freq.size
    if n >= 2 and degen_tol > 0.0:
        used = np.zeros(n, dtype=bool)
        for i in range(n):
            if used[i]:
                continue
            scale = max(abs(freq[i]), 1.0)
            group = [j for j in range(n)
                     if not used[j]
                     and abs(freq[j] - freq[i]) < degen_tol * scale]
            for j in group:
                used[j] = True
            if len(group) != 2:
                continue
            i1, i2 = group
            # For a (y, z) pair the two raw fractions sum to 1 (the
            # y-mode and z-mode are orthonormal, the y-block and z-block
            # are spatial mirrors of each other, and the mass matrix
            # is diagonal in (x, y, z)).  So the two fractions are
            # p and 1-p, and the rotation in (y, z) that splits them is
            # just the one that puts p with the y-axis.  Assign
            # 1.0 to the y-mode (the one with the larger y-fraction)
            # and 0.0 to the z-mode.
            if planarity[i1] >= planarity[i2]:
                planarity[i1] = 1.0
                planarity[i2] = 0.0
            else:
                planarity[i1] = 0.0
                planarity[i2] = 1.0

    return planarity


# ---------------------------------------------------------------------------
# Closed-form references (used for verification)
# ---------------------------------------------------------------------------


def string_wave_speeds(
    tension: float,
    mass_per_length: float,
) -> float:
    """Transverse wave speed of a taut string: c = sqrt(T / mu)."""
    if tension <= 0 or mass_per_length <= 0:
        return 0.0
    return math.sqrt(tension / mass_per_length)


def string_mode_frequencies(
    tension: float,
    mass_per_length: float,
    length: float,
    n_modes: int = 6,
    boundary: str = "fixed-free",
) -> np.ndarray:
    """Analytic transverse mode frequencies of a taut string.

    omega_n = (n pi / (2L)) sqrt(T/mu)   for fixed-free (n = 1, 3, 5, ...)
    omega_n = (n pi / L)      sqrt(T/mu)   for fixed-fixed (n = 1, 2, 3, ...)

    Args:
        tension: axial tension T (N).
        mass_per_length: mu (kg/m).
        length: L (m).
        n_modes: number of modes to return.
        boundary: "fixed-free" or "fixed-fixed".

    Returns:
        (n_modes,) frequencies in Hz.
    """
    c = string_wave_speeds(tension, mass_per_length)
    if boundary == "fixed-free":
        k = np.arange(n_modes) * 2 + 1
        return (k * math.pi / (2.0 * length)) * c / (2.0 * math.pi)
    if boundary == "fixed-fixed":
        k = np.arange(1, n_modes + 1)
        return (k * math.pi / length) * c / (2.0 * math.pi)
    raise ValueError(f"unknown boundary: {boundary}")


def critical_tension_for_buckling(
    length: float,
    EI: float,
    n_modes: int = 1,
    boundary: str = "pinned-pinned",
) -> float:
    """Euler critical tension for transverse buckling of a rod.

    A rod of bending stiffness EI under axial tension T buckles when the
    tension-induced straightening fails to offset the bending restoring
    moment.  The critical tension is the one at which the lowest
    transverse-buckling mode has zero frequency:

        T_cr = EI * (n pi / L)^2   for pinned-pinned (n = 1, 2, ...)

    Physically this is the tension at which a straight rod held straight
    by tension alone can still buckle under a lateral perturbation.  In
    the coiled-arm context, the rope-like term scales with T while the
    bending term scales with EI, so T_cr sets the boundary between
    "rope dynamics" (T >> T_cr, low frequency, whippy) and "beam
    dynamics" (T << T_cr, high frequency, stiff).

    Args:
        length: L (m).
        EI: bending stiffness (N*m^2).
        n_modes: which buckling mode (n = 1 is the lowest).
        boundary: "pinned-pinned" or "fixed-free".

    Returns:
        T_cr (N).
    """
    if EI <= 0:
        return 0.0
    if boundary == "pinned-pinned":
        k = n_modes * math.pi / length
    elif boundary == "fixed-free":
        k = (2 * n_modes - 1) * math.pi / (2.0 * length)
    else:
        raise ValueError(f"unknown boundary: {boundary}")
    return float(EI * k ** 2)


# ---------------------------------------------------------------------------
# Design comparison:  does the spiral whip more than the straight rod?
# ---------------------------------------------------------------------------


def spiral_backbone(
    b: float,
    a: float,
    n_turns: float,
    n_nodes: int,
) -> np.ndarray:
    """Sample a planar (x, z) backbone of a log spiral as (N, 3) nodes.

    Uses the closed form r = a * exp(b * theta),  theta in [0, 2*pi*n_turns],
    with the spiral lying in the x-z plane (z vertical) so gravity acts
    on it.

    The nodes are spaced so that every CHORD is the same length, which is
    the only spacing for which the result is an equilibrium of the
    discrete model: the stretch energy (k_s/2) sum (|d_i| - ds)^2 only
    vanishes when |d_i| = ds for every i.  Sampling uniformly in theta
    (the obvious choice, and the old one) puts most nodes on the outer
    turn because the radius grows as exp(b*theta), so the chords come out
    wildly unequal and the "coiled" reference is really a half-stretched,
    half-slack mess that build_linearized_matrices then linearises about a
    non-equilibrium point -- with a slack segment beta_i < 0 and hence a
    negative transverse stiffness, i.e. a spurious buckling mode.

    Spacing uniformly in ARC LENGTH is not enough either: on the tightly
    wound inner part the curve turns through a large angle between two
    nodes, so the chord falls short of the arc (0.75*ds for b=1 at N=13),
    and since the transverse stiffness of a segment is proportional to
    |d_i| - ds that error lands directly in the quantity being measured.

    Equal chords therefore have to be solved for, not estimated.  For two
    points at angles th and th + delta on r = a e^{b th},

        |P(th+delta) - P(th)|
            = a e^{b th} sqrt(e^{2 b delta} + 1 - 2 e^{b delta} cos delta)

    so a given chord length fixes the next angle -- uniquely, as long as
    the step stays on the increasing branch delta in [0, pi] (past pi a
    shallow spiral has come back round and the chord shrinks again).  The
    chord length c is then the single unknown, fixed by the requirement
    that exactly n_nodes - 1 of them span 0 -> 2*pi*n_turns:  define
    reach(c) as the angle reached after that many exact chords and solve
    reach(c) = theta_max by bisection.  reach is strictly increasing in c
    (verified numerically over the whole useful range), and c in
    [0, r(0) (e^{b pi} + 1)] brackets the root, the upper end being the
    longest chord the first (smallest-radius) segment may take while
    staying under half a turn.

    Everything is computed in the frame where the OUTER radius is 1,
    which keeps exp(b*theta) from overflowing and drops `a` out entirely
    (a is a global scale, and the unit-arc normalisation at the end
    removes it anyway).

    Args:
        b: log-spiral pitch.
        a: root radius (m), must be > 0.  Affects nothing but the overall
            scale, which is normalised away.
        n_turns: number of turns, must be > 0.
        n_nodes: number of nodes (N), >= 2.

    Returns:
        (N, 3) node positions, scaled so every chord is exactly
        1 / (N - 1), i.e. the total arc length is normalised to 1.0 (so
        the comparison against a straight rod of the same length is
        fair).  For a tightly wound spiral (large b * n_turns) the nodes
        bunch towards the outer turns, where the curve is straightest;
        that is the correct equal-chord sampling, but it does mean the
        inner coil is coarsely resolved unless n_nodes is large.

    Raises:
        ValueError: if a <= 0, n_nodes < 2 or n_turns <= 0; or if the
            spiral is too tightly wound for the node count to sample with
            equal chords.  No set of n_nodes - 1 equal segments, each
            spanning less than half a turn, can cover a spiral that flares
            by e^{b * 2*pi * n_turns} along its length.  At n_turns = 2 the
            ceiling is b ~ 0.10 for n_nodes = 40 and b ~ 0.30 for
            n_nodes = 120.  This raises rather than quietly returning a
            polyline of unequal segments, because unequal segments make
            beta_i -- and hence the transverse stiffness -- meaningless.
    """
    if a <= 0:
        raise ValueError("a must be > 0.")
    if n_nodes < 2:
        raise ValueError("n_nodes must be >= 2.")
    if n_turns <= 0:
        raise ValueError("n_turns must be > 0.")

    theta_max = 2.0 * math.pi * n_turns
    n_seg = n_nodes - 1

    def radius(th: float) -> float:
        """Spiral radius in the frame where the outer radius is 1."""
        return math.exp(b * (th - theta_max))

    def chord(th: float, delta: float) -> float:
        """Chord from angle `th` to `th + delta`, same frame."""
        w = math.exp(b * delta)
        return radius(th) * math.sqrt(w * w + 1.0 - 2.0 * w * math.cos(delta))

    # The chord is NOT monotone in delta over [0, 2*pi]: for a shallow
    # spiral f(2*pi) is small again because the curve has come back round.
    # f(d)^2 = w^2 - 2 w cos d + 1 has derivative
    #     2 b w (w - cos d) + 2 w sin d,
    # which is >= 0 for d in [0, pi] (sin d >= 0 and w >= 1 >= cos d).
    # So every step is solved on [0, d_hi] with d_hi = min(theta_max, pi),
    # and the bracket is valid because f is increasing there.
    d_hi = min(theta_max, math.pi)

    def step(th: float, c: float, guess: float) -> float:
        """Angular step from `th` whose chord is exactly `c`.

        Safeguarded Newton inside the monotone bracket [0, d_hi].  A
        Newton proposal is used only if it lands strictly inside the
        current bracket, otherwise the step is bisected, so the iterate
        can never leave the region where the chord is monotone.  The
        bracket is only a safety net: the answer is the converged
        iterate `d`, not the bracket midpoint, which is meaningless once
        Newton has collapsed onto the root while the box is still wide.
        """
        if c <= 0.0:
            return 0.0
        lo, hi = 0.0, d_hi
        d = min(max(guess, lo), hi)
        best_d, best_err = d, None
        for _ in range(100):
            w = math.exp(b * d)
            f2 = w * w + 1.0 - 2.0 * w * math.cos(d)
            f = math.sqrt(f2) if f2 > 0.0 else 0.0
            res = radius(th) * f - c
            if best_err is None or abs(res) < best_err:
                best_d, best_err = d, abs(res)
            if res < 0.0:
                lo = d
            else:
                hi = d
            if abs(res) <= 1e-14 * c or hi - lo <= 1e-15 * d_hi:
                break
            # d/dd of sqrt(w^2 - 2 w cos d + 1), w = exp(b d)
            fp = (2.0 * b * w * (w - math.cos(d)) + 2.0 * w * math.sin(d)) / (2.0 * f) \
                if f > 1e-300 else 0.0
            slope = radius(th) * fp
            cand = d - res / slope if slope > 0.0 else 0.5 * (lo + hi)
            d = cand if lo < cand < hi else 0.5 * (lo + hi)
        return best_d if best_err is not None and best_err <= 1e-9 * c \
            else 0.5 * (lo + hi)

    def walk(c: float, n: int) -> float:
        """Angle reached after `n` exact chords of length `c`."""
        th, d = 0.0, 0.5 * d_hi
        for _ in range(n):
            d = step(th, c, d)
            th += d
        return th

    # Upper bracket on the chord.  The first step is the binding one (it
    # starts at the smallest radius) and no step may span more than d_hi,
    # so the largest admissible chord is the one subtending exactly d_hi
    # from theta = 0:  r(0) * (e^{b d_hi} + 1).  Note this is NOT
    # chord(0, theta_max), which collapses to zero for a near-closed
    # spiral and would wrongly declare b ~ 0 unsamplable.
    c_hi = radius(0.0) * (math.exp(b * d_hi) + 1.0)
    if walk(c_hi, n_seg) < theta_max:
        raise ValueError(
            f"spiral (b={b}, n_turns={n_turns}) cannot be sampled with "
            f"{n_nodes} equal segments: even the longest admissible first "
            f"chord ({c_hi:.4g}) leaves the walk short of theta_max. "
            f"Increase n_nodes or reduce b * n_turns."
        )

    # Solve reach(c) = theta_max for the chord length.  reach is strictly
    # increasing in c, and [0, c_hi] brackets the root.
    c_lo = 0.0
    for _ in range(60):
        c_mid = 0.5 * (c_lo + c_hi)
        if walk(c_mid, n_seg) < theta_max:
            c_lo = c_mid
        else:
            c_hi = c_mid
    target = 0.5 * (c_lo + c_hi)

    # Walk it out again to get the node angles.
    angles = [0.0]
    th, d = 0.0, 0.5 * d_hi
    for _ in range(n_seg):
        d = step(th, target, d)
        th += d
        angles.append(th)

    theta = np.asarray(angles)
    r = np.exp(b * (theta - theta_max))
    x = r * np.cos(theta)
    z = r * np.sin(theta)
    # All chords are `target` by construction, so one scale factor makes
    # every segment exactly 1/(n_nodes - 1).
    pts = np.column_stack([x, np.zeros_like(x), z]) / (n_seg * target)

    chord_len = np.linalg.norm(_segment_vectors(pts), axis=1)
    ds = 1.0 / n_seg
    if abs(chord_len.max() - chord_len.min()) > 1e-9 * ds or abs(th - theta_max) > 1e-9 * theta_max:
        raise RuntimeError(
            f"spiral_backbone failed to converge for b={b}, n_turns={n_turns}, "
            f"n_nodes={n_nodes}: chord spread "
            f"{(chord_len.max() - chord_len.min()) / ds:.3e} ds, tip angle error "
            f"{(th - theta_max) / theta_max:.3e}."
        )
    return pts


def straight_backbone(length: float, n_nodes: int, direction=(1.0, 0.0, 0.0)) -> np.ndarray:
    """Straight (N, 3) backbone of the given length along `direction`."""
    u = np.asarray(direction, dtype=float)
    u = u / np.linalg.norm(u)
    s = np.linspace(0.0, length, n_nodes)
    return s[:, None] * u[None, :]


def whipping_comparison(
    length: float = 1.0,
    n_nodes: int = 40,
    b_values: Sequence[float] = (0.01, 0.03, 0.06, 0.10),
    a: float = 0.05,
    n_turns: float = 2.0,
    mu: float = 0.05,
    EA: float = 2.0,
    EI: float = 2.0e-4,
    tension: float = 0.5,
) -> dict:
    """Compare the fundamental whipping frequency across spiral pitches.

    For each b, we build the coiled backbone, build a linearized rod about
    it, and report the fundamental natural frequency.  We also include the
    straight rod and the analytic string frequency as references.

    `tension` is applied as the rod's `pre_tension`, not merely fed to the
    analytic reference.  That is essential: with no pre-tension every
    segment has beta_i = 0 and no transverse stiffness at all, so the
    "whipping" frequencies collapse onto the geometry-independent bending
    stencil k_b D2^T D2 and come out identical (to 1e-6 Hz) for the straight
    rod and every coil.  Whipping is a tensioned-string phenomenon, so the
    comparison is only meaningful with the tension actually in the rod.

    What the sweep then shows: the fundamental is set by total length and
    tension, not by shape, and lands within ~1% of the analytic fixed-free
    string frequency, converging to it as n_nodes grows (0.770 Hz at N=20,
    0.781 at N=40, 0.790 at N=320 against an analytic 0.791).  Coiling
    does not move the fundamental but does split the degenerate fundamental
    pair that a straight rod has into two distinct modes, and that split is
    the first genuinely shape-dependent effect.

    Note on the default b_values.  A log spiral's radius grows by
    e^{b * 2*pi*n_turns} along its length, so b cannot be chosen freely:
    spiral_backbone needs every segment to be an equal chord spanning less
    than half a turn, and past some b the inner coil is far too small
    relative to the outer turn for any such set of segments to exist.  At
    n_turns = 2 the ceiling is b ~ 0.10 for n_nodes = 40 and b ~ 0.30 for
    n_nodes = 120; spiral_backbone raises rather than silently returning a
    wrongly sampled spiral.  The default sweep therefore stays inside the
    resolvable range -- a 0.01 pitch is a tight, nearly circular coil and
    0.10 opens the coil out to a 1.9x radius ratio.

    Also note what "fundamental" means for a coiled backbone: the coil is
    held in shape by whatever actuates it, not by the stretch energy, so
    the linearization is a free-vibration analysis about a held shape.  It
    is not an equilibrium of the bending energy.

    Args:
        length: reference length for normalisation (m).
        n_nodes: number of nodes.
        b_values: spiral pitches to test.  Must stay inside the
            resolvable range for the given n_turns and n_nodes.
        a: root radius.
        n_turns: turns in the backbone.
        mu: mass per length (kg/m).
        EA: axial stiffness (N).
        EI: bending stiffness (N*m^2).
        tension: nominal axial tension (N) for the string reference.

    Returns:
        dict mapping b -> ModalResult, plus "straight" and "string" refs.
    """
    results: dict = {}
    for b in b_values:
        r0 = spiral_backbone(b=b, a=a, n_turns=n_turns, n_nodes=n_nodes)
        params = RodParams(
            length=length, n_nodes=n_nodes,
            mass_per_length=mu, EA=EA, EI=EI,
            pre_tension=tension,
            damping_c=0.0, gravity=0.0, base_pinned=True,
        )
        res = modal_analysis(params, r0, n_modes=6)
        results[b] = res

    # Straight reference
    r0_str = straight_backbone(length, n_nodes)
    params_str = RodParams(
        length=length, n_nodes=n_nodes,
        mass_per_length=mu, EA=EA, EI=EI,
        pre_tension=tension,
        damping_c=0.0, gravity=0.0, base_pinned=True,
    )
    results["straight"] = modal_analysis(params_str, r0_str, n_modes=6)

    # Analytic string reference
    results["string"] = string_mode_frequencies(
        tension=tension, mass_per_length=mu, length=length,
        n_modes=6, boundary="fixed-free",
    )
    return results


# ---------------------------------------------------------------------------
# What does coiling actually change?  The full modal spectrum
# ---------------------------------------------------------------------------


def modal_spectrum_comparison(
    length: float = 1.0,
    n_nodes: int = 40,
    b_values: Sequence[float] = (0.01, 0.03, 0.06, 0.10),
    a: float = 0.05,
    n_turns: float = 2.0,
    mu: float = 0.05,
    EA: float = 2.0,
    EI: float = 2.0e-4,
    tension: float = 0.5,
    n_modes: int = 12,
    n_convergence: Sequence[int] = (20, 40, 80, 160),
    out_of_plane_tol: float = 0.9,
) -> dict:
    """Full modal spectrum of coiled backbones against a straight rod.

    whipping_comparison only reports the fundamental, which turns out to
    be the least informative number in the problem.  This walks the whole
    spectrum and separates it into the part coiling cannot touch and the
    part it can.

    The result is a two-branch structure, and it is exact rather than a
    trend.  A segment resists motion along its own tangent at k_s = EA/ds
    and perpendicular to it at k_s * beta, so:

      * Out-of-plane (y) modes.  The coil lies in the x-z plane, so its
        tangent always lies in that plane and y is ALWAYS perpendicular to
        it.  y-motion is therefore purely transverse everywhere along the
        arm, governed by the same 1D operator as the straight rod's
        transverse modes, and reparametrising the rod by arc length is an
        isometry for that operator.  The out-of-plane frequencies are
        consequently identical to the straight rod's to round-off (rel
        ~1e-13), independent of the pitch.  Coiling cannot move this
        branch at all.

      * In-plane (x-z) modes.  Motion in the plane has a component along
        the local tangent, which is resisted at the full axial stiffness
        EA/ds instead of the much smaller k_s * beta.  These modes are
        therefore markedly stiffer than their out-of-plane counterparts,
        and they arrive two per transverse order, interleaved between the
        out-of-plane ones.

    Two things the returned ratios are NOT, both of which are easy to
    misread.

    The out-of-plane branch is NOT the pure string series unless EI = 0.
    Bending stiffens every transverse mode, and by roughly EI k_n^2 / T
    with k_n = (2n-1)pi/2L, so the stiffening grows like (2n-1)^2 with
    the order.  It is a real tensioned-beam effect and NO amount of mesh
    refinement removes it.  Measured f_n / f_n^string on a straight rod
    with EA = 200, T = 0.5, mu = 0.05:

        N      ord1     ord2     ord3     ord4     ord5     ord6
        40    0.98772  0.99071  0.99661  1.00530  1.01659  1.03023
       160    0.99733  1.00101  1.00834  1.01921  1.03351  1.05107
       320    0.99890  1.00265  1.01008  1.02113  1.03566  1.05353

    Each entry tends to a limit that is NOT 1, and that limit rises with
    the order -- +0.05% at the fundamental up to about +5.8% at the
    sixth, which is what sqrt(1 + EI k_n^2 / T) predicts.  At EI = 0 the
    same column reads 0.98728 / 0.98676 / ... / 0.97949 at N = 40 and
    0.99843 / 0.99843 / ... / 0.99831 at N = 320: every order converges
    to 1 from BELOW, all sharing the same second-order rate in n_nodes
    (the fundamental's error is 1.272% / 0.314% / 0.157% at
    N = 40 / 160 / 320, i.e. a factor 4 per doubling).  So the deviation
    from the string series is the sum of a mesh term that vanishes like
    N^-2 and a physical term that does not vanish at all, and
    "stiffening_vs_string" is the total, not a discretisation error.  The
    two cross over between the third and fourth order at N = 40, and the
    crossover moves down in order as the mesh is refined, which is why
    the high-order ratios sit above 1 while the low-order ones sit below.

    The out-of-plane FUNDAMENTAL is nonetheless a fair discretisation
    check, because the physical term there is only +0.05% -- an order of
    magnitude below the mesh term at any usable N.  Its error falls
    2.55% -> 1.23% -> 0.59% -> 0.27% for N = 20, 40, 80, 160, i.e. by 4x
    per doubling, which is the expected second-order behaviour.  That is
    the column format_spectrum_comparison reports as the convergence
    check, and the high-order stiffening is reported beside it as a
    separate quantity precisely so the two are not conflated.

    So for a planar coil the binding whip constraint is the out-of-plane
    fundamental, and coiling does nothing for it.  Coiling stiffens only
    the in-plane branch, by a margin weakly but monotonically increasing
    in b over the resolvable range: converged (N=160) 26.7% at b=0.01
    rising to 29.3% at b=0.10.

    Args:
        length: arm length (m).
        n_nodes: number of nodes for the reported spectrum.
        b_values: spiral pitches to test; must be inside the resolvable
            range for the given n_turns and n_nodes (see
            spiral_backbone).
        a: root radius.
        n_turns: turns in the backbone.
        mu: mass per length (kg/m).
        EA: axial stiffness (N).
        EI: bending stiffness (N*m^2).
        tension: pre-tension (N); sets the string limit.
        n_modes: how many modes to keep per case.
        n_convergence: node counts to repeat the fundamental and branch
            comparison at, so the discretisation error is visible.  Pass an
            empty sequence to skip.
        out_of_plane_tol: planarity above which a mode is classified as
            out-of-plane.

    Returns:
        dict with:
          "settings"          -- the arguments, for provenance
          "string_hz"         -- analytic fixed-free string frequencies
          "straight"          -- {"modal", "frequencies_hz", "planarity"}
          each b              -- "modal", "frequencies_hz", "planarity",
                                 "out_of_plane", "in_plane"
          "convergence"       -- {n_nodes: {b: {...}}}
        where "out_of_plane" holds the indices, the transverse orders, the
        frequencies, the deviation from the straight rod, and the
        tensioned-beam stiffening "tensioned_beam_ratio" (>= 1, no longer
        called rel_error_vs_string because it is not a discretisation
        error), and "in_plane" holds the indices, frequencies, and the
        stiffening relative to the out-of-plane branch.
    """
    def make_params(n: int) -> RodParams:
        return RodParams(
            length=length, n_nodes=n,
            mass_per_length=mu, EA=EA, EI=EI,
            pre_tension=tension,
            damping_c=0.0, gravity=0.0, base_pinned=True,
        )

    def analyse(r0: np.ndarray, n: int) -> dict:
        modal = modal_analysis(make_params(n), r0, n_modes=n_modes)
        return {
            "modal": modal,
            "frequencies_hz": modal.frequencies_hz,
            "planarity": mode_planarity(modal),
        }

    def branches(case: dict, ref_hz: np.ndarray, string_hz: np.ndarray) -> None:
        """Split a spectrum into out-of-plane / in-plane, annotate both."""
        f = case["frequencies_hz"]
        pl = case["planarity"]
        oop = np.flatnonzero(pl >= out_of_plane_tol)
        inp = np.flatnonzero(pl <= 1.0 - out_of_plane_tol)
        # The k-th out-of-plane mode is the (k+1)-th transverse order, so
        # it lines up with string_hz[k] -- NOT with the same mode index,
        # because the longitudinal modes interleave with them.
        orders = np.arange(1, len(oop) + 1)
        series = string_hz[:len(oop)]
        case["out_of_plane"] = {
            "indices": oop,
            "orders": orders,
            "frequencies_hz": f[oop],
            # how far each sits from the straight rod's mode of the same
            # index.  This must be zero to round-off: the out-of-plane
            # branch is shape-invariant under coiling, so any drift here
            # is a bug, not physics.
            "rel_error_vs_straight": np.abs(f[oop] / ref_hz[oop] - 1.0),
            # The EI = 0 limit: the analytic fixed-free string series.
            "string_series_hz": series,
            # f_n / f_n^string, the tensioned-beam stiffening of order n.
            # >= 1 whenever EI > 0, growing like (2n-1)^2, and NOT
            # shrinking with n_nodes -- it is physics, not discretisation.
            "tensioned_beam_ratio": f[oop] / series,
            "stiffening_vs_string": f[oop] / series - 1.0,
        }
        # Two in-plane modes per transverse order: the stiffening of the
        # lowest one in each band above an out-of-plane mode.
        stiff = []
        for k, m in enumerate(oop):
            lo = f[m]
            hi = f[oop[k + 1]] if k + 1 < len(oop) else np.inf
            band = inp[(f[inp] > lo * (1.0 + 1e-9)) & (f[inp] < hi)]
            stiff.append((float(f[band].min() / lo - 1.0) if band.size
                          else float("nan")))
        case["in_plane"] = {
            "indices": inp,
            "frequencies_hz": f[inp],
            "stiffening_vs_out_of_plane": np.asarray(stiff, dtype=float),
        }

    string_hz = string_mode_frequencies(
        tension=tension, mass_per_length=mu, length=length,
        n_modes=n_modes, boundary="fixed-free",
    )
    result: dict = {
        "settings": {
            "length": length, "n_nodes": n_nodes, "b_values": tuple(b_values),
            "a": a, "n_turns": n_turns, "mu": mu, "EA": EA, "EI": EI,
            "tension": tension, "n_modes": n_modes,
            "n_convergence": tuple(n_convergence),
            "out_of_plane_tol": out_of_plane_tol,
        },
        "string_hz": string_hz,
    }

    result["straight"] = analyse(straight_backbone(length, n_nodes), n_nodes)
    for b in b_values:
        case = analyse(
            spiral_backbone(b=b, a=a, n_turns=n_turns, n_nodes=n_nodes),
            n_nodes,
        )
        branches(case, result["straight"]["frequencies_hz"], string_hz)
        result[b] = case

    if n_convergence:
        conv: dict = {}
        for n in n_convergence:
            ref = modal_analysis(make_params(n), straight_backbone(length, n),
                                 n_modes=n_modes).frequencies_hz
            per_n: dict = {}
            for b in b_values:
                c = analyse(
                    spiral_backbone(b=b, a=a, n_turns=n_turns, n_nodes=n),
                    n,
                )
                branches(c, ref, string_hz)
                per_n[b] = {
                    "f1_hz": float(c["frequencies_hz"][0]),
                    "f1_straight_hz": float(ref[0]),
                    "f1_rel_error": float(abs(c["frequencies_hz"][0] / ref[0] - 1.0)),
                    "f1_stiffening": float(c["in_plane"]["stiffening_vs_out_of_plane"][0]),
                    # The out-of-plane branch must not move under coiling.
                    "out_of_plane_max_rel_error": float(
                        np.max(c["out_of_plane"]["rel_error_vs_straight"])
                    ) if c["out_of_plane"]["indices"].size else float("nan"),
                    # Only the FUNDAMENTAL is a fair discretisation check
                    # against the string series: it is the one mode whose
                    # wavenumber is small enough for k = (2n-1)pi/2L to be
                    # accurate, and it is the one that converges.
                    "f1_rel_error_vs_string": float(
                        abs(c["out_of_plane"]["frequencies_hz"][0]
                            / c["out_of_plane"]["string_series_hz"][0] - 1.0)
                    ) if c["out_of_plane"]["indices"].size else float("nan"),
                    # The high-order stiffening, reported separately: it is
                    # dominated by the highest transverse order and does NOT
                    # shrink with n_nodes, so it must not be read as error.
                    "oop_max_stiffening_vs_string": float(
                        np.max(c["out_of_plane"]["stiffening_vs_string"])
                    ) if c["out_of_plane"]["indices"].size else float("nan"),
                }
            conv[n] = per_n
        result["convergence"] = conv

    return result


def format_spectrum_comparison(result: dict) -> str:
    """Render modal_spectrum_comparison output as a readable report.

    Args:
        result: the dict returned by modal_spectrum_comparison.

    Returns:
        A multi-line string.
    """
    s = result["settings"]
    bs = list(s["b_values"])
    out: list[str] = []
    add = out.append
    W = 12

    add("=" * (30 + W * (len(bs) + 1)))
    add("Modal spectrum: coiled backbone vs straight rod")
    add("=" * (30 + W * (len(bs) + 1)))
    add(f"L={s['length']} m  n_nodes={s['n_nodes']}  n_modes={s['n_modes']}  "
        f"n_turns={s['n_turns']}  a={s['a']}")
    add(f"mu={s['mu']} kg/m  EA={s['EA']} N  EI={s['EI']} N*m^2  "
        f"tension={s['tension']} N")
    add(f"string wave speed sqrt(T/mu) = "
        f"{math.sqrt(s['tension'] / s['mu']):.5f} m/s")
    add("")

    # ---- frequencies ----------------------------------------------------
    add("Full spectrum (Hz)")
    head = "  mode" + f"{'straight':>{W}}" + "".join(
        f"{('b=' + format(b, '.3f')):>{W}}" for b in bs)
    add(head)
    add("  " + "-" * (len(head) - 2))
    str_f = result["straight"]["frequencies_hz"]
    n_show = int(np.min([len(str_f)] + [len(result[b]["frequencies_hz"])
                                        for b in bs]))
    for m in range(n_show):
        row = f"  {m:4d}" + f"{str_f[m]:>{W}.6f}"
        for b in bs:
            row += f"{result[b]['frequencies_hz'][m]:>{W}.6f}"
        add(row)
    add("")

    # ---- which branch each mode belongs to ------------------------------
    add("Branch map (O = out-of-plane, i = in-plane, . = longitudinal)")
    add(head)
    add("  " + "-" * (len(head) - 2))
    for m in range(n_show):
        row = f"  {m:4d}"
        for b in bs:
            pl = result[b]["planarity"][m]
            row += f"{('O' if pl >= 0.9 else 'i' if pl <= 0.1 else '.'):>{W}}"
        add(row)
    add("")
    add("A coil's out-of-plane modes are exactly the straight rod's transverse")
    add("modes; coiling adds a second, stiffer in-plane branch interleaved")
    add("between them.  See the branch summary for the numbers.")
    add("")

    # ---- branch summary --------------------------------------------------
    add("Branch summary")
    add(f"{'b':>8} {'n O':>5} {'n i':>5} "
        f"{'O vs straight':>15} {'O1 vs string':>13} {'O stiff (max)':>14} "
        f"{'f1 stiffening':>14}")
    add("  " + "-" * 78)
    add(f"{'straight':>8} {'-':>5} {'-':>5} {'-':>15} {'-':>13} {'-':>14} "
        f"{'-':>14}")
    for b in bs:
        c = result[b]
        oop = c["out_of_plane"]
        has = oop["indices"].size > 0
        e_str = float(np.max(oop["rel_error_vs_straight"])) if has else float("nan")
        e_ana = float(oop["stiffening_vs_string"][0]) if has else float("nan")
        e_hi = float(np.max(oop["stiffening_vs_string"])) if has else float("nan")
        add(f"{b:8.3f} {oop['indices'].size:5d} "
            f"{c['in_plane']['indices'].size:5d} {e_str:15.2e} "
            f"{e_ana:13.4f} {e_hi:14.4f} "
            f"{float(c['in_plane']['stiffening_vs_out_of_plane'][0]):14.4f}")
    add("")
    add("O vs straight  the out-of-plane branch must NOT move when the arm is")
    add("               coiled.  The residual is round-off, so this is the")
    add("               sharpest test in the table: a real value means a bug.")
    add("O1 vs string   fundamental out-of-plane mode vs the analytic EI=0")
    add("               string series.  At the fundamental the physical")
    add("               bending term is only +0.05%, well under the mesh term,")
    add("               so this column really is a discretisation check and it")
    add("               converges (see the convergence table).")
    add("O stiff (max)  worst tensioned-beam stiffening over the out-of-plane")
    add("               orders: f_n / f_n^string - 1.  Bending stiffens order n")
    add("               by about EI k_n^2 / T with k_n = (2n-1)pi/2L, so this")
    add("               GROWS with the order and does NOT converge away --")
    add("               refining the mesh only resolves it better.  It is a")
    add("               real property of a tensioned beam, not a numerical")
    add("               error, and it rises with N here simply because higher")
    add("               orders become resolvable, not because they drift.")
    add("f1 stiffening  how much coiling raises the lowest in-plane mode above")
    add("               the out-of-plane fundamental.")
    add("")

    # ---- per-order tensioned-beam stiffening ----------------------------
    b_ref = bs[-1]
    oop = result[b_ref]["out_of_plane"]
    if oop["indices"].size:
        add("Out-of-plane branch vs the string series, per transverse order")
        add(f"(shown at b={b_ref:g}; the branch is coil-invariant, so every b")
        add(" gives the same numbers)")
        h = (f"{'order':>6} {'f (Hz)':>12} {'string (Hz)':>12} "
             f"{'f/f_string':>12}")
        add(h)
        add("  " + "-" * (len(h) - 2))
        for j, order in enumerate(oop["orders"]):
            add(f"{order:6d} {oop['frequencies_hz'][j]:12.5f} "
                f"{oop['string_series_hz'][j]:12.5f} "
                f"{oop['tensioned_beam_ratio'][j]:12.5f}")
        add("")
        add("Ratios below 1 are the mesh: at EI = 0 every order converges to 1")
        add("from below at the same second-order rate in N (0.98728 ... 0.97949")
        add("at N = 40, 0.99843 ... 0.99831 at N = 320).  Ratios above 1 are")
        add("real bending stiffness, and at high order they dominate: the")
        add("sixth order is ~5% above the string value and stays there under")
        add("further refinement.  The two cross over between the third and")
        add("fourth order at N = 40, dropping to the first and second as the")
        add("mesh term shrinks.")
        add("")

    # ---- convergence -----------------------------------------------------
    if "convergence" in result:
        add("Convergence in n_nodes")
        add("per b:  f1 (Hz) | f1 in-plane stiffening | f1 error vs string")
        add("        | O vs straight (must stay at round-off) | worst O stiffening")
        cw = 52
        chead = f"{'N':>6}" + "".join(
            f"{('b=' + format(b, '.3f')):>{cw}}" for b in bs)
        add(chead)
        add("  " + "-" * (len(chead) - 2))
        for n, per_n in result["convergence"].items():
            row = f"{n:6d}"
            for b in bs:
                d = per_n[b]
                cell = (f"|{d['f1_hz']:>8.5f} |{d['f1_stiffening']:>8.4f}"
                        f" |{d['f1_rel_error_vs_string']:>8.3%}"
                        f" |{d['out_of_plane_max_rel_error']:>9.1e}"
                        f" |{d['oop_max_stiffening_vs_string']:>8.3f} ")
                row += f"{cell:>{cw}}"
            add(row)
        add("")
        add("The f1 error vs string falls ~4x per doubling of N: that column is")
        add("a genuine convergence check on the discretisation.  The O vs")
        add("straight column is already at round-off at every N, which is the")
        add("claim that coiling cannot move this branch.  The worst-O-")
        add("stiffening column rises with N because higher transverse orders")
        add("become resolvable, each carrying a fixed and non-vanishing")
        add("bending contribution; reading it as a convergence failure would")
        add("be a misreading of a tensioned beam as a mesh artefact.")
        add("")
        return "\n".join(out)

    return "\n".join(out)


__all__ = [
    "RodParams",
    "ModalResult",
    "rod_energy",
    "rod_dissipation",
    "internal_forces",
    "damping_forces",
    "simulate_rod",
    "build_linearized_matrices",
    "modal_analysis",
    "rigid_mode_tolerance",
    "mode_planarity",
    "modal_spectrum_comparison",
    "format_spectrum_comparison",
    "string_wave_speeds",
    "string_mode_frequencies",
    "critical_tension_for_buckling",
    "spiral_backbone",
    "straight_backbone",
    "whipping_comparison",
]
