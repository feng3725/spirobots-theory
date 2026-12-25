"""
Quasi-static frictional grip of a planar SpiRob on a cylinder.

`arm_grasp.py` solves the frictionless wrap.  With friction the state depends
on how it was reached, so this module follows the loading path in small steps
(an incremental, rate-independent model; no inertia):

* unknowns: the hinge angles phi, the object centre c and its rotation psi;
* energy of a step: the arm's elastic and cable energy (`tendon_statics.py`),
  minus the work of the load on the object, plus a stiff normal penalty
  k_n min(0, gap_i)^2 / 2 for every unit outline against the circle;
* friction: one contact per unit, Coulomb with a stick stiffness k_t and
  memory.  Over a step, the slip of the object relative to unit i along the
  tangent t_i = z x n_i is u_i = S_i dq (S evaluated at the step start), and
  the friction potential is mu N_i huber_eps(u_i - f_i / k_t), eps = mu N_i / k_t,
  with f_i the friction force carried over from the previous step.  This is
  elastic-plastic friction: a contact sticks (elastically, k_t) until its
  force reaches mu N_i, then slides, and keeps its force from step to step;
* the normal forces in the friction term are lagged and updated until they
  agree with the penalty forces (fixed-point iterations), and every step is
  solved by Newton's method with a Gauss-Newton Hessian and a line search.

When the object has no equilibrium near its position (it is pushed out of the
coil, or pulled harder than the grip holds), a Newton step wants to move it
far; such steps are capped at `step_max` and taken as a pseudo-time path, so
the object slides until it jams again or leaves (`escaped`).  This replaces the
dynamic slide of a simulation by a quasi-static one; where the object ends up
after a long slide can therefore differ from a dynamic simulation.

Conventions as in `tendon_statics.py` and `arm_grasp.py`: planar base frame
(x along the straight arm, y lateral), unit 0 the root, phi > 0 closes the +y
side, psi counter-clockwise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

from .arm_grasp import CircleClearance, circle_clearance
from .tendon_statics import TendonArm, _as_tension_matrix


@dataclass
class FrictionParams:
    """Contact model and solver settings."""
    mu: float = 0.5               # unit-object friction coefficient
    rotation_free: bool = True    # the object may turn (False: its rotation is locked)
    k_n: float = 1e6              # normal contact stiffness (N/m)
    k_t: float = 1e6              # tangential stick stiffness (N/m)
    eta_c: float = 1e-2           # regularization of the object translation (N/m)
    eta_q: float = 1e-7           # regularization of the angles (N*m/rad)
    step_max: float = 2e-4        # largest object translation per step (m)
    angle_max: float = 0.01       # largest hinge rotation per step (rad)
    load_step: float = 0.05       # largest load increment per step (N)
    tol_force: float = 1e-7       # residual tolerance, object force (N)
    tol_moment: float = 1e-8      # residual tolerance, moments (N*m)
    loose: float = 1e3            # a stalled Newton solve is accepted within loose x tol
    retries: int = 50             # stalled steps in a row before a settle gives up
    tol_normal: float = 1e-4      # agreement of lagged and penalty normal forces (relative)
    max_newton: int = 1000
    max_lag: int = 60


@dataclass
class GraspState:
    """Arm, object and contact forces at the end of a step."""
    phi: np.ndarray          # (J,) hinge angles (rad)
    center: np.ndarray       # (2,) object centre (m)
    psi: float               # object rotation (rad)
    normal: np.ndarray       # (N,) normal force of the object on unit i (N), >= 0
    friction: np.ndarray     # (N,) friction force on the object along t_i (N)

    def copy(self) -> "GraspState":
        return GraspState(self.phi.copy(), self.center.copy(), float(self.psi),
                          self.normal.copy(), self.friction.copy())

    @property
    def in_contact(self) -> np.ndarray:
        return np.flatnonzero(self.normal > 0.0)


@dataclass
class StepInfo:
    converged: bool          # Newton and the normal-force lag converged
    sliding: bool            # the object step was capped (no equilibrium within step_max)
    newton_iterations: int
    lag_iterations: int
    residual: float          # largest force residual on the free unknowns (N or N*m)
    reason: str = ""         # why a step did not converge


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


def slip_jacobian(arm: TendonArm, phi: np.ndarray, clr: CircleClearance, radius: float) -> np.ndarray:
    """(N, J+3) slip of the object over unit i along t_i = z x n_i per unit
    change of (phi, c_x, c_y, psi)."""
    J, N = arm.n_joints, arm.n_units
    hinges = arm.points(phi)[1:-1]
    n = clr.normal
    t = np.stack([-n[:, 1], n[:, 0]], axis=1)
    S = np.zeros((N, J + 3))
    S[:, J:J + 2] = t
    S[:, J + 2] = -radius
    r = clr.point[:, None, :] - hinges[None, :, :]
    lower = np.arange(J)[None, :] < np.arange(N)[:, None]
    S[:, :J] = np.where(lower, -(r[..., 0] * n[:, None, 0] + r[..., 1] * n[:, None, 1]), 0.0)
    return S


def contact_state(arm: TendonArm, phi: np.ndarray, center: Sequence[float], radius: float,
                  forces: np.ndarray, psi: float = 0.0) -> GraspState:
    """State from contact forces given per unit as vectors on the object.

    forces: (N, 2) force of unit i on the object (base frame, N), e.g. summed
    from a simulation.  They are split into the normal and tangential parts
    of the model's contact frame of each unit.
    """
    clr = circle_clearance(arm, phi, center, radius)
    n = clr.normal
    t = np.stack([-n[:, 1], n[:, 0]], axis=1)
    f = np.asarray(forces, dtype=float).reshape(arm.n_units, 2)
    N = np.maximum(np.sum(f * n, axis=1), 0.0)
    ft = np.where(N > 0.0, np.sum(f * t, axis=1), 0.0)
    return GraspState(np.asarray(phi, dtype=float).copy(), np.asarray(center, dtype=float).copy(),
                      float(psi), N, ft)


# ---------------------------------------------------------------------------
# One step
# ---------------------------------------------------------------------------


class _Step:
    """Energy, gradient and Gauss-Newton Hessian of one step in dq."""

    def __init__(self, arm, T, F, prm, st0: GraspState, radius, S, Nbar):
        self.arm, self.T, self.F, self.prm, self.st0, self.R = arm, T, F, prm, st0, radius
        self.S, self.Nbar = S, Nbar
        self.J = arm.n_joints
        self.act = (Nbar > 0.0) & (prm.mu > 0.0)          # contacts with friction
        self.eps = np.where(self.act, prm.mu * Nbar / prm.k_t, 1.0)
        self.v0 = -st0.friction / prm.k_t
        self.reg = np.concatenate([np.full(self.J, prm.eta_q), [prm.eta_c, prm.eta_c], [prm.eta_q]])

    def state(self, x):
        J = self.J
        return self.st0.phi + x[:J], self.st0.center + x[J:J + 2]

    def __call__(self, x, need_hessian=True):
        arm, T, prm, J = self.arm, self.T, self.prm, self.J
        phi, c = self.state(x)
        g, g1, g2 = arm._gap_terms(phi)
        dphi = phi - arm.phi_rest
        E = 0.5 * float(np.sum(arm.stiffness * dphi ** 2)) + float(np.sum(T * g))
        grad = np.zeros(J + 3)
        grad[:J] = arm.stiffness * dphi + np.sum(T * g1, axis=0)
        E -= float(self.F @ c)
        grad[J:J + 2] -= self.F
        clr = circle_clearance(arm, phi, c, self.R)
        G = np.hstack([clr.d_phi, clr.d_center, np.zeros((arm.n_units, 1))])
        pen = np.minimum(clr.gap, 0.0)
        E += 0.5 * prm.k_n * float(pen @ pen)
        grad += prm.k_n * (pen @ G)
        # friction (Huber with memory), contacts with a lagged normal force
        act = self.act
        v = self.S @ x + self.v0
        eps = self.eps
        stick = act & (np.abs(v) < eps)
        hub = np.where(np.abs(v) < eps, 0.5 * v * v / eps, np.abs(v) - 0.5 * eps)
        mN = prm.mu * self.Nbar
        E += float(np.sum(np.where(act, mN * hub, 0.0)))
        dh = np.where(act, mN * np.clip(v / eps, -1.0, 1.0), 0.0)
        grad += dh @ self.S
        E += 0.5 * float(self.reg @ (x * x))
        grad += self.reg * x
        if not need_hessian:
            return E, grad, None, clr
        H = np.diag(self.reg.copy())
        H[np.arange(J), np.arange(J)] += np.maximum(arm.stiffness + np.sum(T * g2, axis=0),
                                                    1e-3 * arm.stiffness)
        a = clr.gap < 0.0
        if np.any(a):
            Ga = G[a]
            H += prm.k_n * (Ga.T @ Ga)
        if np.any(stick):
            Ss = self.S[stick]
            H += prm.k_t * (Ss.T @ Ss)
        return E, grad, H, clr


def _newton(fun: _Step, x0, free, prm: FrictionParams):
    J = fun.J
    tol = np.concatenate([np.full(J, prm.tol_moment), [prm.tol_force, prm.tol_force], [prm.tol_moment]])
    x = x0.copy()
    E, g, H, clr = fun(x)
    for it in range(1, prm.max_newton + 1):
        r = np.where(free, g, 0.0)
        if np.all(np.abs(r) <= tol):
            return x, False, True, it - 1, float(np.max(np.abs(r)))
        idx = np.flatnonzero(free)
        d = np.zeros_like(x)
        try:
            d[idx] = np.linalg.solve(H[np.ix_(idx, idx)], -g[idx])
        except np.linalg.LinAlgError:
            d[idx] = -g[idx]
        capped = False
        s = float(np.linalg.norm(d[J:J + 2]))
        a = float(np.max(np.abs(d[:J])))
        scale = min(1.0, prm.step_max / s if s > 0 else 1.0, prm.angle_max / a if a > 0 else 1.0)
        if scale < 1.0:
            d *= scale
            capped = True
        slope = float(g @ d)
        if slope >= 0.0:
            d = np.where(free, -g, 0.0)
            slope = float(g @ d)
            capped = False
        if capped:
            Ec, gc, Hc, clrc = fun(x + d)
            if Ec <= E + 1e-4 * slope and float(gc @ d) < 0.0:
                # The energy still falls at the cap: the minimum along this
                # direction is farther than step_max, the object is sliding.
                return x + d, True, True, it, float(np.max(np.abs(np.where(free, gc, 0.0))))
            # The minimum along the direction lies inside the cap (the
            # quadratic model misses the kink where a sliding contact would
            # reverse): find it by bisection on the directional derivative and
            # carry on with Newton instead of overshooting.
            lo, hi = 0.0, 1.0
            for _ in range(50):
                mid = 0.5 * (lo + hi)
                if float(fun(x + mid * d, need_hessian=False)[1] @ d) < 0.0:
                    lo = mid
                else:
                    hi = mid
            alpha = lo if lo > 0.0 else hi
            En, gn, Hn, clrn = fun(x + alpha * d)
            if En > E:
                alpha = 1.0
                capped = False          # fall back to the backtracking search below
        if not capped:
            alpha = 1.0
            for _ in range(60):
                En, gn, Hn, clrn = fun(x + alpha * d)
                if En <= E + 1e-4 * alpha * slope:
                    break
                alpha *= 0.5
            else:
                # Line search stalled (round-off in E near a kink of the contact
                # terms): accept if the residual is within the loose tolerance.
                ok = bool(np.all(np.abs(r) <= prm.loose * tol))
                _newton.reason = "" if ok else "line search"
                return x, False, ok, it, float(np.max(np.abs(r)))
        x = x + alpha * d
        E, g, H, clr = En, gn, Hn, clrn
        if alpha * float(np.max(np.abs(d))) < 1e-15:
            return x, False, True, it, float(np.max(np.abs(np.where(free, g, 0.0))))
    r = np.where(free, g, 0.0)
    ok = bool(np.all(np.abs(r) <= prm.loose * tol))
    _newton.reason = "" if ok else "newton iterations"
    return x, False, ok, prm.max_newton, float(np.max(np.abs(r)))


def friction_step(arm: TendonArm, state: GraspState, tensions, load, radius: float,
                  prm: Optional[FrictionParams] = None, fixed_object: bool = False):
    """Advance the state by one quasi-static step.

    Args:
        arm: TendonArm with unit outlines.
        state: state at the start of the step (its normal and friction
            forces are the contact memory).
        tensions: cable tensions as in `tendon_equilibrium`.
        load: (2,) force on the object centre (N).
        radius: object radius (m).
        prm: FrictionParams.
        fixed_object: keep the object still (wrapping with the object held).

    Returns:
        (new GraspState, StepInfo).
    """
    prm = prm or FrictionParams()
    T = _as_tension_matrix(arm, tensions)
    F = np.asarray(load, dtype=float).reshape(2)
    J = arm.n_joints
    free = np.ones(J + 3, dtype=bool)
    if fixed_object:
        free[J:] = False
    if not prm.rotation_free:
        free[J + 2] = False
    clr0 = circle_clearance(arm, state.phi, state.center, radius)
    S = slip_jacobian(arm, state.phi, clr0, radius)
    Nbar = np.maximum(state.normal, 0.0).copy()
    x = np.zeros(J + 3)
    newton_total = 0
    sliding, ok, res = False, False, np.inf
    lag = 0
    reason = ""
    for lag in range(1, prm.max_lag + 1):
        fun = _Step(arm, T, F, prm, state, radius, S, Nbar)
        _newton.reason = ""
        x, sliding, ok, nit, res = _newton(fun, x, free, prm)
        reason = _newton.reason
        newton_total += nit
        phi, c = fun.state(x)
        N = prm.k_n * np.maximum(-circle_clearance(arm, phi, c, radius).gap, 0.0)
        if sliding or not ok:
            Nbar_used = Nbar
            Nbar = N
            break
        if np.max(np.abs(N - Nbar), initial=0.0) <= prm.tol_normal * max(1.0, float(np.max(N, initial=0.0))):
            Nbar_used = Nbar
            Nbar = N
            break
        # Fixed point on the normal forces; under-relaxed once it starts to
        # oscillate (load passing from one unit to the next)
        w = 1.0 if lag <= 5 else (0.5 if lag <= 20 else 0.25)
        Nbar = w * N + (1.0 - w) * Nbar
    else:
        Nbar_used = Nbar
        ok = False
        reason = "normal-force lag"
    # friction memory: return mapping with the forces used in the step
    v = S @ x - state.friction / prm.k_t
    eps = prm.mu * Nbar_used / prm.k_t
    f_new = np.where((Nbar_used > 0.0) & (prm.mu > 0.0), -prm.k_t * np.clip(v, -eps, eps), 0.0)
    f_new = np.where(Nbar > 0.0, f_new, 0.0)
    # cap at the cone of the final normal force
    f_new = np.clip(f_new, -prm.mu * Nbar, prm.mu * Nbar)
    phi, c = state.phi + x[:J], state.center + x[J:J + 2]
    new = GraspState(phi, c, float(state.psi + x[J + 2]), Nbar, f_new)
    return new, StepInfo(converged=bool(ok and not sliding), sliding=bool(sliding),
                         newton_iterations=newton_total, lag_iterations=lag, residual=float(res),
                         reason=reason if not ok else "")


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------


@dataclass
class SettleResult:
    state: GraspState
    held: bool                # came to rest in contact
    travel: float             # object travel during the settle (m)
    steps: int
    notes: str = ""


def settle(arm: TendonArm, state: GraspState, tensions, load, radius: float,
           prm: Optional[FrictionParams] = None, max_steps: int = 2000,
           escape_distance: float = 0.3, origin: Optional[np.ndarray] = None,
           separation: float = 0.02) -> SettleResult:
    """Step at a constant load until the object comes to rest or leaves.

    The object has left when it is clear of every unit by more than
    `separation` or farther than `escape_distance` from `origin` (default:
    its start).
    """
    prm = prm or FrictionParams()
    st = state.copy()
    o = st.center.copy() if origin is None else np.asarray(origin, dtype=float)
    start = st.center.copy()
    travel = 0.0
    stalled = 0
    for k in range(1, max_steps + 1):
        prev = st.center.copy()
        st, info = friction_step(arm, st, tensions, load, radius, prm)
        travel += float(np.linalg.norm(st.center - prev))
        # Left: clear of every unit by more than separation, or far away.
        # (No contact force at the end of a capped sliding step is not an
        # escape: the object may just be grazing the arm on its way.)
        gap_min = float(np.min(circle_clearance(arm, st.phi, st.center, radius).gap[1:]))
        lost = gap_min > separation
        far = float(np.linalg.norm(st.center - o)) > escape_distance
        if lost or far:
            return SettleResult(st, False, travel, k, "object separated from the arm" if lost else "object left")
        if info.converged:
            return SettleResult(st, True, travel, k)
        if info.sliding:
            stalled = 0
            continue
        # neither converged nor sliding: continue the path from where the
        # solve stopped, a few times, before giving up
        stalled += 1
        if stalled > prm.retries:
            return SettleResult(st, False, travel, k,
                                f"step did not converge ({info.reason}, residual {info.residual:.1e})")
    return SettleResult(st, False, travel, max_steps,
                        f"still moving after {max_steps} steps ({np.linalg.norm(st.center - start) * 1e3:.0f} mm)")


@dataclass
class LoadPathResult:
    loads: np.ndarray           # (K,) load magnitudes applied (N)
    displacement: np.ndarray    # (K,) object displacement from the start (m)
    held: np.ndarray            # (K,) object came to rest at that load
    held_up_to: float           # largest load held (N)
    escape_load: float          # first load not held (N), inf if all held
    states: List[GraspState] = field(default_factory=list)
    notes: str = ""


def load_path(arm: TendonArm, state: GraspState, tensions, loads: Sequence[float],
              direction: Sequence[float], radius: float, prm: Optional[FrictionParams] = None,
              escape_distance: float = 0.3, max_steps: int = 2000) -> LoadPathResult:
    """Raise a load on the object along `direction` through `loads` (N),
    in increments of at most prm.load_step, settling after each; stops at
    the first level that is not held."""
    prm = prm or FrictionParams()
    d = np.asarray(direction, dtype=float).reshape(2)
    d = d / np.linalg.norm(d)
    st = state.copy()
    c0 = st.center.copy()
    out_F, out_x, out_h, states = [], [], [], []
    held_up_to, escape, notes = 0.0, float("inf"), ""
    F_now = 0.0
    for Fm in loads:
        n_sub = max(1, int(np.ceil(abs(Fm - F_now) / prm.load_step - 1e-9)))
        ok = True
        for k in range(1, n_sub + 1):
            Fk = F_now + (Fm - F_now) * k / n_sub
            res = settle(arm, st, tensions, Fk * d, radius, prm, max_steps, escape_distance, origin=c0)
            st = res.state
            if not res.held:
                ok = False
                break
        F_now = float(Fm)
        out_F.append(Fm)
        out_x.append(float(np.linalg.norm(st.center - c0)))
        out_h.append(ok)
        states.append(st.copy())
        if not ok:
            escape, notes = float(Fm), res.notes
            break
        held_up_to = float(Fm)
    return LoadPathResult(np.array(out_F), np.array(out_x), np.array(out_h, dtype=bool),
                          held_up_to, escape, states, notes)


def wrap_with_friction(arm: TendonArm, tensions, center: Sequence[float], radius: float,
                       prm: Optional[FrictionParams] = None, steps: int = 40,
                       phi_start: Optional[np.ndarray] = None, max_substeps: int = 2000) -> GraspState:
    """Ramp the cable tension from 0 with the object held still and friction
    between the units and the object (the arm curls and slides onto it).

    The tension rises in `steps` increments; after each the arm is stepped
    until it is in equilibrium (each step turns a hinge by at most
    prm.angle_max).  Raises RuntimeError if an increment does not settle.
    """
    prm = prm or FrictionParams()
    T_full = _as_tension_matrix(arm, tensions)
    phi = (np.zeros(arm.n_joints) if phi_start is None else np.asarray(phi_start, dtype=float).copy())
    st = GraspState(phi, np.asarray(center, dtype=float).copy(), 0.0,
                    np.zeros(arm.n_units), np.zeros(arm.n_units))
    for k in range(1, steps + 1):
        stalled = 0
        for _ in range(max_substeps):
            st, info = friction_step(arm, st, T_full * (k / steps), np.zeros(2), radius, prm, fixed_object=True)
            if info.converged:
                break
            if not info.sliding:
                stalled += 1
                if stalled > prm.retries:
                    raise RuntimeError(f"wrap step {k}: no convergence ({info.reason}, residual {info.residual:.1e})")
        else:
            raise RuntimeError(f"wrap step {k}: still moving after {max_substeps} steps")
    return st


def force_balance(arm: TendonArm, state: GraspState, tensions, load, radius: float) -> np.ndarray:
    """Residual of the generalized forces at a state with its own contact
    forces (hinge moments in N*m, object force in N, object moment in N*m)."""
    T = _as_tension_matrix(arm, tensions)
    J = arm.n_joints
    clr = circle_clearance(arm, state.phi, state.center, radius)
    S = slip_jacobian(arm, state.phi, clr, radius)
    G = np.hstack([clr.d_phi, clr.d_center, np.zeros((arm.n_units, 1))])
    _, g1, _ = arm._gap_terms(state.phi)
    r = np.zeros(J + 3)
    r[:J] = arm.stiffness * (state.phi - arm.phi_rest) + np.sum(T * g1, axis=0)
    r[J:J + 2] -= np.asarray(load, dtype=float)
    # normal force N pushes the gap open: generalized force -N grad(gap);
    # friction f on the object along t: generalized force f * S
    r -= state.normal @ G
    r -= state.friction @ S
    return r


__all__ = [
    "FrictionParams",
    "GraspState",
    "StepInfo",
    "slip_jacobian",
    "contact_state",
    "friction_step",
    "SettleResult",
    "settle",
    "LoadPathResult",
    "load_path",
    "wrap_with_friction",
    "force_balance",
]
