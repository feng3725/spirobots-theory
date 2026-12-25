"""
Elastic statics and inverse kinematics of a 3-cable SpiRob with ball joints.

The 3-cable version of `tendon_statics.py`.  `kinematics.py` maps three
cable lengths to a shape with one cable offset d, one bend direction for the
whole arm and the tip-first rule.  Here, as in the 2-cable module, the
shape follows from the statics of the chain that the design tool exports
for a 3-cable arm:

* rigid units, unit 0 the root (largest) and unit N-1 the tip, each a
  scaled copy of the root unit;
* a ball joint between units j and j+1 at the centre of unit j+1's base,
  with an isotropic spring k_j (the export scales k_j with the square of
  the unit size) and MuJoCo's cone limit |theta_j| <= dtheta on the total
  rotation angle;
* three cables at 120 deg around the axis, each through an entry and an
  exit hole per unit, straight inside the units and across the gaps.

Coordinates are those of the export: z along the straight arm, x and y
across it, cable 0 at +y.  theta_j is the rotation vector of unit j+1
relative to unit j (axis times angle), which is what MuJoCo's ball joint
quaternion describes.

Statics.  The gap of cable c at joint j runs from the exit hole A of unit
j to the entry hole B of unit j+1, both measured from the joint:

    g_cj(theta_j) = | R(theta_j) B_cj - A_cj |,

so it depends on that joint only, and with frictionless holes, no gravity
and no contact the energy

    E = sum_j k_j |theta_j|^2 / 2 + sum_c sum_j T_cj g_cj(theta_j)

splits into one 3-D problem per joint.  Perturbing unit j+1 by a small
rotation delta (in unit j's frame) changes g by delta . (p x n), with
p = R B and n = (p - A) / g, so the equilibrium is the torque balance

    k_j theta_j + sum_c T_cj (p_cj x n_cj) = 0                       (1)

(MuJoCo's ball spring is -k theta, checked).  Each joint is solved for its
global energy minimum inside the cone: a grid over the ball |theta| <= limit,
then Newton on the gradient, and on the cone surface when the limit binds.

Inverse kinematics.  As in 2-D: the least elastic energy with
l_c(theta) <= L_c, by projected Newton on the concave dual in the three
tensions (finite-difference Hessian).  A slack cable gets T = 0.

Not covered: hole friction (a tension per gap can be passed in), gravity,
contact, and a spring rest pose other than straight.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np


# ---------------------------------------------------------------------------
# Rotation helpers (batched over the leading axes)
# ---------------------------------------------------------------------------


def _coeffs(theta: np.ndarray):
    """sin(phi)/phi, (1-cos phi)/phi^2, (phi - sin phi)/phi^3 for |theta| = phi."""
    phi2 = np.sum(theta * theta, axis=-1)
    phi = np.sqrt(phi2)
    small = phi < 1e-4
    safe = np.where(small, 1.0, phi)
    a = np.where(small, 1.0 - phi2 / 6.0, np.sin(safe) / safe)
    b = np.where(small, 0.5 - phi2 / 24.0, (1.0 - np.cos(safe)) / (safe * safe))
    c = np.where(small, 1.0 / 6.0 - phi2 / 120.0, (safe - np.sin(safe)) / (safe ** 3))
    return a[..., None], b[..., None], c[..., None]


def rotate(theta: np.ndarray, v: np.ndarray) -> np.ndarray:
    """R(theta) v for rotation vectors theta (..., 3) and vectors v (..., 3)."""
    a, b, _ = _coeffs(theta)
    tv = np.cross(theta, v)
    return v + a * tv + b * np.cross(theta, tv)


def rotation_matrix(theta: np.ndarray) -> np.ndarray:
    """(..., 3, 3) rotation matrices of rotation vectors (..., 3)."""
    eye = np.broadcast_to(np.eye(3), theta.shape[:-1] + (3, 3))
    cols = [rotate(theta, np.broadcast_to(eye[..., :, k], theta.shape)) for k in range(3)]
    return np.stack(cols, axis=-1)


def _left_jac_T(theta: np.ndarray, w: np.ndarray) -> np.ndarray:
    """J_l(theta)^T w, so that grad_theta f = J_l^T grad_delta f."""
    _, b, c = _coeffs(theta)
    tw = np.cross(theta, w)
    return w - b * tw + c * np.cross(theta, tw)


def quat_to_rotvec(q: np.ndarray) -> np.ndarray:
    """Rotation vector of unit quaternions (w, x, y, z), angle in [0, pi]."""
    q = np.asarray(q, dtype=float)
    q = np.where(q[..., :1] < 0.0, -q, q)
    v = q[..., 1:]
    s = np.linalg.norm(v, axis=-1)
    ang = 2.0 * np.arctan2(s, q[..., 0])
    with np.errstate(invalid="ignore", divide="ignore"):
        scale = np.where(s > 1e-12, ang / np.where(s > 0, s, 1.0), 2.0)
    return v * scale[..., None]


def rotvec_to_quat(theta: np.ndarray) -> np.ndarray:
    theta = np.asarray(theta, dtype=float)
    ang = np.linalg.norm(theta, axis=-1)
    half = 0.5 * ang
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.where(ang > 1e-12, np.sin(half) / np.where(ang > 0, ang, 1.0), 0.5)
    return np.concatenate([np.cos(half)[..., None], theta * k[..., None]], axis=-1)


# ---------------------------------------------------------------------------
# Geometry of the chain
# ---------------------------------------------------------------------------


@dataclass
class TendonArm3D:
    """Chain of rigid units, ball joints and cables (3-D).

    Index 0 is the root unit.  Positions are in metres in the frame of the
    unit that carries them; unit j+1's frame has its origin on joint j.

    Attributes:
        joint_pos: (J, 3) joint j in the frame of unit j.
        entry, exit: (C, N, 3) first and last hole of cable c in unit i.
        stiffness: (J,) isotropic joint stiffness k_j (N*m/rad).
        cone_limit: (J,) largest rotation angle |theta_j| (rad); inf = none.
        spans: (C, J) True where cable c crosses joint j (default all).
        fixed_length: (C,) part of each cable inside the units (default
            from the holes).
        tip_end: (3,) end of the tip unit in its frame (for drawing).
        cable_names: optional labels.
    """

    joint_pos: np.ndarray
    entry: np.ndarray
    exit: np.ndarray
    stiffness: np.ndarray
    cone_limit: np.ndarray
    spans: Optional[np.ndarray] = None
    fixed_length: Optional[np.ndarray] = None
    tip_end: Optional[np.ndarray] = None
    cable_names: Optional[List[str]] = None

    def __post_init__(self) -> None:
        self.joint_pos = np.asarray(self.joint_pos, dtype=float).reshape(-1, 3)
        J = self.joint_pos.shape[0]
        if J < 1:
            raise ValueError("need at least one joint (two units).")
        N = J + 1
        self.entry = np.asarray(self.entry, dtype=float)
        self.exit = np.asarray(self.exit, dtype=float)
        if self.entry.shape != self.exit.shape or self.entry.shape[1:] != (N, 3):
            raise ValueError("entry and exit must have shape (n_cables, n_units, 3).")
        C = self.entry.shape[0]
        self.stiffness = _per_joint(self.stiffness, J, "stiffness")
        if np.any(self.stiffness <= 0):
            raise ValueError("stiffness must be > 0 at every joint.")
        self.cone_limit = _per_joint(self.cone_limit, J, "cone_limit")
        if np.any(self.cone_limit <= 0):
            raise ValueError("cone_limit must be > 0.")
        self.spans = (np.ones((C, J), dtype=bool) if self.spans is None
                      else np.asarray(self.spans, dtype=bool).reshape(C, J))
        if self.fixed_length is None:
            inside = np.linalg.norm(self.exit - self.entry, axis=-1)
            used = np.zeros((C, N), dtype=bool)
            for c in range(C):
                idx = np.flatnonzero(self.spans[c])
                if idx.size:
                    used[c, idx[0]:idx[-1] + 2] = True
            self.fixed_length = np.sum(np.where(used, inside, 0.0), axis=1)
        else:
            self.fixed_length = np.asarray(self.fixed_length, dtype=float).reshape(C)
        if self.tip_end is None:
            last = self.joint_pos[-1]
            ratio = (np.linalg.norm(last) / np.linalg.norm(self.joint_pos[-2])
                     if J >= 2 and np.linalg.norm(self.joint_pos[-2]) > 0 else 1.0)
            self.tip_end = last * ratio
        else:
            self.tip_end = np.asarray(self.tip_end, dtype=float).reshape(3)
        if self.cable_names is None:
            self.cable_names = [f"cable{c}" for c in range(C)]
        self._A = self.exit[:, :-1, :] - self.joint_pos[None, :, :]   # (C, J, 3)
        self._B = self.entry[:, 1:, :].copy()                          # (C, J, 3)

    @property
    def n_units(self) -> int:
        return self.joint_pos.shape[0] + 1

    @property
    def n_joints(self) -> int:
        return self.joint_pos.shape[0]

    @property
    def n_cables(self) -> int:
        return self.entry.shape[0]

    # ------------------------------------------------------------------ constructors

    @classmethod
    def self_similar(
        cls,
        n_units: int,
        unit_height: float,
        scale: float,
        entry: Sequence[float],
        exit: Sequence[float],
        stiffness: float,
        cone_limit: float,
        n_cables: int = 3,
    ) -> "TendonArm3D":
        """Arm of scaled copies, as the design tool exports it.

        entry and exit are (radius, z) of the holes of every cable in the
        root unit; cable c sits at azimuth 90 + c * 360 / n_cables deg from
        +x (cable 0 at +y), as in `xml_generator`.  Unit i is scaled by
        scale**(-i) and joint j sits on the axis at unit_height * s_j.
        """
        if n_units < 2:
            raise ValueError("n_units must be >= 2.")
        s = float(scale) ** (-np.arange(n_units, dtype=float))
        joint = np.stack([np.zeros(n_units - 1), np.zeros(n_units - 1),
                          unit_height * s[:-1]], axis=1)
        (re, ze), (rx, zx) = entry, exit
        ent, ext = [], []
        for c in range(n_cables):
            ang = math.radians(90.0 + c * 360.0 / n_cables)
            ca, sa = math.cos(ang), math.sin(ang)
            ent.append(s[:, None] * np.array([re * ca, re * sa, ze]))
            ext.append(s[:, None] * np.array([rx * ca, rx * sa, zx]))
        return cls(
            joint_pos=joint,
            entry=np.stack(ent),
            exit=np.stack(ext),
            stiffness=stiffness * s[:-1] ** 2,
            cone_limit=np.full(n_units - 1, float(cone_limit)),
            tip_end=np.array([0.0, 0.0, unit_height * s[-1]]),
        )

    @classmethod
    def from_mujoco(cls, model, tendons: Optional[Sequence[Union[int, str]]] = None) -> "TendonArm3D":
        """Read a 3-cable export: a serial chain of bodies with identity
        orientation, one ball joint each, spatial tendons through sites."""
        import mujoco

        if isinstance(model, (str, Path)):
            model = mujoco.MjModel.from_xml_path(str(model))
        ball = int(mujoco.mjtJoint.mjJNT_BALL)
        jids = list(range(model.njnt))
        if not jids or any(int(model.jnt_type[j]) != ball for j in jids):
            raise ValueError("every joint must be a ball joint.")
        bodies = [int(model.jnt_bodyid[j]) for j in jids]
        chain = [int(model.body_parentid[bodies[0]])] + bodies
        for k in range(1, len(chain)):
            if int(model.body_parentid[chain[k]]) != chain[k - 1]:
                raise ValueError("bodies with joints must form one serial chain.")
            if not np.allclose(model.body_quat[chain[k]], [1, 0, 0, 0], atol=1e-12):
                raise ValueError("moving bodies must have identity orientation.")
        for j in jids:
            if not np.allclose(model.qpos_spring[model.jnt_qposadr[j]:model.jnt_qposadr[j] + 4],
                               [1, 0, 0, 0], atol=1e-12):
                raise ValueError("only a straight spring rest pose is supported.")
        jpos = [np.asarray(model.jnt_pos[j], dtype=float) for j in jids]
        origin = [np.zeros(3)] + jpos
        joint_pos = np.array([np.asarray(model.body_pos[chain[k + 1]]) + jpos[k] - origin[k]
                              for k in range(len(jids))])
        J, N = len(jids), len(jids) + 1
        unit_of_body = {b: i for i, b in enumerate(chain)}
        tids = (list(range(model.ntendon)) if tendons is None else
                [t if isinstance(t, (int, np.integer))
                 else mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TENDON, t) for t in tendons])
        if not tids or any(t < 0 for t in tids):
            raise ValueError("no usable tendons.")
        site = int(mujoco.mjtWrap.mjWRAP_SITE)
        C = len(tids)
        entry, exit_ = np.zeros((C, N, 3)), np.zeros((C, N, 3))
        spans, fixed, names = np.zeros((C, J), dtype=bool), np.zeros(C), []
        for c, t in enumerate(tids):
            names.append(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_TENDON, t) or f"tendon{t}")
            path = []
            for w in range(int(model.tendon_adr[t]), int(model.tendon_adr[t] + model.tendon_num[t])):
                if int(model.wrap_type[w]) != site:
                    raise ValueError("tendons must be site-only spatial tendons.")
                sid = int(model.wrap_objid[w])
                u = unit_of_body.get(int(model.site_bodyid[sid]))
                if u is None:
                    raise ValueError("tendon sites must sit on the arm's bodies.")
                path.append((u, np.asarray(model.site_pos[sid], dtype=float) - origin[u]))
            for (u0, p0), (u1, p1) in zip(path[:-1], path[1:]):
                if u1 == u0:
                    fixed[c] += float(np.linalg.norm(p1 - p0))
                elif u1 == u0 + 1:
                    spans[c, u0] = True
                else:
                    raise ValueError("a tendon segment must stay in a unit or cross one joint.")
            seen = set()
            for u, p in path:
                if u not in seen:
                    entry[c, u] = p
                    seen.add(u)
                exit_[c, u] = p
        lim = np.array([float(model.jnt_range[j][1]) if bool(model.jnt_limited[j]) else np.inf
                        for j in jids])
        arm = cls(joint_pos=joint_pos, entry=entry, exit=exit_,
                  stiffness=np.array([float(model.jnt_stiffness[j]) for j in jids]),
                  cone_limit=lim, spans=spans, fixed_length=fixed, cable_names=names)
        arm._mujoco_qposadr = np.array([int(model.jnt_qposadr[j]) for j in jids])
        return arm

    def from_mujoco_qpos(self, qpos: np.ndarray) -> np.ndarray:
        """(J, 3) rotation vectors from a full MuJoCo qpos."""
        adr = getattr(self, "_mujoco_qposadr", None)
        if adr is None:
            raise ValueError("this arm was not built from a MuJoCo model.")
        q = np.stack([np.asarray(qpos, dtype=float)[a:a + 4] for a in adr])
        return quat_to_rotvec(q / np.linalg.norm(q, axis=1, keepdims=True))

    def to_mujoco_qpos(self, theta: np.ndarray, qpos: np.ndarray) -> np.ndarray:
        """Write rotation vectors into a copy of a full MuJoCo qpos."""
        adr = getattr(self, "_mujoco_qposadr", None)
        if adr is None:
            raise ValueError("this arm was not built from a MuJoCo model.")
        out = np.array(qpos, dtype=float, copy=True)
        for a, qq in zip(adr, rotvec_to_quat(self._check(theta))):
            out[a:a + 4] = qq
        return out

    # ------------------------------------------------------------------ cable geometry

    def _check(self, theta: np.ndarray) -> np.ndarray:
        theta = np.asarray(theta, dtype=float)
        if theta.shape[-2:] != (self.n_joints, 3):
            raise ValueError(f"theta must have shape (..., {self.n_joints}, 3).")
        return theta

    def _gap(self, theta: np.ndarray):
        """g (..., C, J) and the spatial gradient w = p x n (..., C, J, 3)."""
        th = theta[..., None, :, :]                      # (..., 1, J, 3)
        p = rotate(np.broadcast_to(th, th.shape[:-3] + self._B.shape), self._B)
        d = p - self._A
        g = np.maximum(np.linalg.norm(d, axis=-1), 1e-300)
        w = np.cross(p, d / g[..., None])
        mask = self.spans
        return np.where(mask, g, 0.0), np.where(mask[..., None], w, 0.0)

    def gap_lengths(self, theta: np.ndarray) -> np.ndarray:
        return self._gap(self._check(theta))[0]

    def cable_lengths(self, theta: np.ndarray) -> np.ndarray:
        """(..., C) cable lengths (m)."""
        return self.fixed_length + np.sum(self._gap(self._check(theta))[0], axis=-1)

    def jacobian_spatial(self, theta: np.ndarray) -> np.ndarray:
        """(C, J, 3) dl_c / d delta_j for a small rotation delta_j of unit
        j+1 expressed in unit j's frame (MuJoCo: R_j times ten_J of the
        joint's local dofs)."""
        return self._gap(self._check(theta))[1]

    def jacobian(self, theta: np.ndarray) -> np.ndarray:
        """(C, J, 3) dl_c / d theta_j in rotation-vector coordinates."""
        theta = self._check(theta)
        w = self._gap(theta)[1]
        return _left_jac_T(np.broadcast_to(theta[None], w.shape), w)

    @property
    def rest_cable_lengths(self) -> np.ndarray:
        return self.cable_lengths(np.zeros((self.n_joints, 3)))

    def frames(self, theta: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Origins (N, 3) and rotation matrices (N, 3, 3) of the unit frames."""
        theta = self._check(theta)
        Rj = rotation_matrix(theta)
        org = np.zeros((self.n_units, 3))
        rot = np.zeros((self.n_units, 3, 3))
        rot[0] = np.eye(3)
        for j in range(self.n_joints):
            org[j + 1] = org[j] + rot[j] @ self.joint_pos[j]
            rot[j + 1] = rot[j] @ Rj[j]
        return org, rot

    def points(self, theta: np.ndarray) -> np.ndarray:
        """(N+1, 3) base, every joint and the tip end, in the base frame."""
        org, rot = self.frames(theta)
        return np.vstack([org, org[-1] + rot[-1] @ self.tip_end])


def _per_joint(value, J: int, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        return np.full(J, float(arr))
    arr = arr.reshape(-1)
    if arr.shape != (J,):
        raise ValueError(f"{name} must be a scalar or have length {J}.")
    return arr.copy()


# ---------------------------------------------------------------------------
# Forward statics: tensions -> joint rotations
# ---------------------------------------------------------------------------


@dataclass
class TendonStatics3D:
    """Equilibrium of the arm under given cable tensions."""
    theta: np.ndarray          # (J, 3) rotation vectors (rad)
    tensions: np.ndarray       # (C, J) tension in each gap (N)
    cable_lengths: np.ndarray  # (C,)
    at_limit: np.ndarray       # (J,) joint on its cone limit
    limit_torque: np.ndarray   # (J,) reaction of the cone limit (N*m), 0 if free
    points: np.ndarray         # (N+1, 3)
    residual: float            # max |torque balance| (N*m), limit included
    below_grid: bool           # every joint's energy is <= all its grid samples
                               # (a necessary check for the global minimum)

    @property
    def tip(self) -> np.ndarray:
        return self.points[-1]

    @property
    def bend_angles(self) -> np.ndarray:
        return np.linalg.norm(self.theta, axis=1)


def _tension_matrix(arm: TendonArm3D, tensions) -> np.ndarray:
    T = np.asarray(tensions, dtype=float)
    C, J = arm.n_cables, arm.n_joints
    if T.ndim == 0:
        T = np.full((C, J), float(T))
    elif T.shape == (C,):
        T = np.repeat(T[:, None], J, axis=1)
    elif T.shape != (C, J):
        raise ValueError(f"tensions must be a scalar, shape ({C},) or ({C}, {J}).")
    if np.any(T < 0) or not np.all(np.isfinite(T)):
        raise ValueError("tensions must be finite and >= 0.")
    return T


def _energy(arm, T, theta):
    g, _ = arm._gap(theta)
    return 0.5 * arm.stiffness * np.sum(theta * theta, axis=-1) + np.sum(T * g, axis=-2)


def _gradient(arm, T, theta):
    """grad_theta E per joint, (..., J, 3)."""
    _, w = arm._gap(theta)
    F = np.sum(T[..., None] * w, axis=-3)                    # spatial cable part
    return arm.stiffness[:, None] * theta + _left_jac_T(theta, F)


def _torque_spatial(arm, T, theta):
    """k theta + sum_c T p x n per joint, eq. (1)."""
    _, w = arm._gap(theta)
    return arm.stiffness[:, None] * theta + np.sum(T[..., None] * w, axis=-3)


def _hessian(arm, T, theta, h=1e-6):
    """(J, 3, 3) finite-difference Hessian of E in theta coordinates."""
    J = arm.n_joints
    H = np.zeros((J, 3, 3))
    for k in range(3):
        e = np.zeros(3)
        e[k] = h
        H[:, :, k] = (_gradient(arm, T, theta + e) - _gradient(arm, T, theta - e)) / (2 * h)
    return 0.5 * (H + np.transpose(H, (0, 2, 1)))


_GRID = 13


def _unit_ball_grid(n: int = _GRID) -> Tuple[np.ndarray, np.ndarray]:
    u = np.linspace(-1.0, 1.0, n)
    X, Y, Z = np.meshgrid(u, u, u, indexing="ij")
    pts = np.stack([X, Y, Z], axis=-1)
    inside = np.sum(pts * pts, axis=-1) <= 1.0 + 1e-12
    return pts, inside


def tendon_equilibrium_3d(arm: TendonArm3D, tensions, tol: float = 1e-13) -> TendonStatics3D:
    """Joint rotations of the arm under the given cable tensions.

    Args:
        arm: TendonArm3D.
        tensions: N, >= 0: a scalar, one per cable (C,) or one per gap (C, J).
        tol: torque tolerance relative to k_j * limit.
    """
    T = _tension_matrix(arm, tensions)
    J = arm.n_joints
    lim = np.minimum(arm.cone_limit, math.pi)
    # 1. Grid over the ball |theta| <= limit, per joint
    pts, inside = _unit_ball_grid()
    flat = pts[inside]                                            # (M, 3)
    grid = flat[:, None, :] * lim[None, :, None]                  # (M, J, 3)
    E = _energy(arm, T, grid)                                     # (M, J)
    best = np.argmin(E, axis=0)
    E_grid = E[best, np.arange(J)]
    theta = grid[best, np.arange(J)].copy()

    scale = arm.stiffness * lim
    on_limit = np.zeros(J, dtype=bool)
    # 2. Newton inside the ball, steps kept inside
    for _ in range(60):
        G = _gradient(arm, T, theta)
        if np.all(np.linalg.norm(G, axis=1) <= tol * scale):
            break
        H = _hessian(arm, T, theta)
        lam_min = np.linalg.eigvalsh(H)[:, 0]
        shift = np.maximum(0.0, -lam_min) + 1e-9 * arm.stiffness
        step = -np.linalg.solve(H + shift[:, None, None] * np.eye(3), G[..., None])[..., 0]
        E0 = _energy(arm, T, theta)
        g0 = np.linalg.norm(G, axis=1)
        alpha = np.ones(J)
        new = theta + step
        for _ in range(50):
            new = theta + alpha[:, None] * step
            out = np.linalg.norm(new, axis=1) > lim
            # Armijo on the energy, or (near the solution, where energy
            # differences drown in round-off) a halved gradient
            armijo = _energy(arm, T, new) <= E0 + 1e-4 * alpha * np.sum(G * step, axis=1)
            smaller = np.linalg.norm(_gradient(arm, T, new), axis=1) <= 0.5 * g0
            bad = out | ~(armijo | smaller)
            if not np.any(bad):
                break
            alpha = np.where(bad, 0.5 * alpha, alpha)
        new = np.where((np.linalg.norm(new, axis=1) > lim)[:, None], theta, new)
        # Joints pressed against the cone: the minimum lies on its surface
        r = np.linalg.norm(new, axis=1)
        outward = np.sum(G * new, axis=1) < 0.0
        on_limit |= (r > lim * (1 - 1e-6)) & outward
        theta = new
        if np.all(alpha * np.linalg.norm(step, axis=1) < 1e-16):
            break
    # 3. Joints on the cone: Newton on the KKT system (theta, nu)
    nu = np.zeros(J)
    if np.any(on_limit | (np.linalg.norm(theta, axis=1) > lim * (1 - 1e-9))):
        theta, nu, on_limit = _solve_on_cone(arm, T, theta, lim, tol)
    th_hat = theta / np.maximum(np.linalg.norm(theta, axis=1, keepdims=True), 1e-300)
    G = _gradient(arm, T, theta)
    resid_vec = G + nu[:, None] * th_hat
    g, _ = arm._gap(theta)
    return TendonStatics3D(
        theta=theta,
        tensions=T,
        cable_lengths=arm.fixed_length + np.sum(g, axis=-1),
        at_limit=on_limit,
        limit_torque=nu,
        points=arm.points(theta),
        residual=float(np.max(np.abs(resid_vec))),
        below_grid=bool(np.all(_energy(arm, T, theta) <= E_grid + 1e-12 * scale)),
    )


def _joint_grad(arm, T, j, x):
    """Gradient of joint j's energy at rotation vector x (3,)."""
    p = rotate(np.broadcast_to(x, arm._B[:, j].shape), arm._B[:, j])     # (C, 3)
    d = p - arm._A[:, j]
    g = np.maximum(np.linalg.norm(d, axis=-1), 1e-300)
    w = np.where(arm.spans[:, j, None], np.cross(p, d / g[:, None]), 0.0)
    F = np.sum(T[:, j, None] * w, axis=0)
    return arm.stiffness[j] * x + _left_jac_T(x, F)


def _joint_hess(arm, T, j, x, h=1e-6):
    H = np.zeros((3, 3))
    for k in range(3):
        e = np.zeros(3)
        e[k] = h
        H[:, k] = (_joint_grad(arm, T, j, x + e) - _joint_grad(arm, T, j, x - e)) / (2 * h)
    return 0.5 * (H + H.T)


def _solve_on_cone(arm, T, theta, lim, tol):
    """Joints whose minimum lies on the cone surface |theta| = lim: Newton on
    the KKT system (theta, nu), nu >= 0 the limit's reaction torque."""
    J = arm.n_joints
    nu = np.zeros(J)
    on = np.zeros(J, dtype=bool)
    G_all = _gradient(arm, T, theta)
    for j in range(J):
        r = np.linalg.norm(theta[j])
        tol_j = tol * arm.stiffness[j] * lim[j]
        if r < lim[j] * (1 - 1e-9) and np.linalg.norm(G_all[j]) <= 1e3 * tol_j:
            continue
        x = theta[j] * (lim[j] / max(r, 1e-300))
        n_j = max(0.0, -float(_joint_grad(arm, T, j, x) @ x) / lim[j])
        for _ in range(60):
            Gj = _joint_grad(arm, T, j, x)
            xh = x / np.linalg.norm(x)
            Phi = np.concatenate([Gj + n_j * xh, [(x @ x - lim[j] ** 2) / (2 * lim[j])]])
            if np.max(np.abs(Phi)) <= tol_j:
                break
            rr = np.linalg.norm(x)
            K = np.zeros((4, 4))
            K[:3, :3] = _joint_hess(arm, T, j, x) + n_j * (np.eye(3) - np.outer(xh, xh)) / rr
            K[:3, 3] = xh
            K[3, :3] = x / lim[j]
            dx = np.linalg.lstsq(K, -Phi, rcond=None)[0]
            x = x + dx[:3]
            n_j = n_j + dx[3]
        if n_j > 0:
            theta[j], nu[j], on[j] = x, n_j, True
            continue
        # The limit does not bind: plain Newton from just inside the cone
        y = x * (1 - 1e-6)
        for _ in range(60):
            Gj = _joint_grad(arm, T, j, y)
            if np.linalg.norm(Gj) <= tol_j:
                break
            y = y - np.linalg.solve(_joint_hess(arm, T, j, y), Gj)
        theta[j] = y
    return theta, nu, on


# ---------------------------------------------------------------------------
# Inverse kinematics: cable lengths -> tensions and shape
# ---------------------------------------------------------------------------


@dataclass
class ElasticIKResult3D:
    theta: np.ndarray
    tensions: np.ndarray        # (C,) N, 0 = slack
    cable_lengths: np.ndarray
    target_lengths: np.ndarray
    points: np.ndarray
    taut: np.ndarray
    reachable: bool
    iterations: int
    statics: TendonStatics3D
    notes: str = ""

    @property
    def tip(self) -> np.ndarray:
        return self.points[-1]


def inverse_kinematics_elastic_3d(
    arm: TendonArm3D,
    cable_lengths: Sequence[float],
    tension_max: float = 1e4,
    length_tol: float = 1e-11,
    max_iter: int = 100,
    taut_tol: float = 1e-4,
) -> ElasticIKResult3D:
    """Shape and tensions for given cable lengths (inf = uncontrolled).

    Least elastic energy with l_c <= L_c, by projected Newton on the dual in
    the tensions; the Hessian dl/dT comes from forward differences.

    A cable is reported taut when its tension exceeds taut_tol times the
    largest tension (at least taut_tol N).  A slack cable whose length is
    given exactly as its path (as MuJoCo reports it) is degenerate: the
    lengths are then also met with a few micronewtons on it.
    """
    L = np.asarray(cable_lengths, dtype=float).reshape(-1)
    C = arm.n_cables
    if L.shape != (C,):
        raise ValueError(f"cable_lengths must have length {C}.")
    fin = np.isfinite(L)
    Lf = np.where(fin, L, 0.0)

    def parts(Tv):
        st = tendon_equilibrium_3d(arm, Tv)
        el = 0.5 * float(np.sum(arm.stiffness * np.sum(st.theta ** 2, axis=1)))
        gap = st.cable_lengths - Lf
        return st, el + float(np.sum(np.where(fin, Tv * gap, 0.0))), np.where(fin, gap, -np.inf)

    T = np.zeros(C)
    st, D, grad = parts(T)
    notes, reachable, it = [], True, 0
    for it in range(1, max_iter + 1):
        # A slack cable is released only if it is longer than requested by
        # more than the tolerance: MuJoCo reports a slack cable's length as
        # its path, so its gap is round-off and must not pick up tension.
        free = ((T > 0) | (grad > length_tol)) & fin
        if np.max(np.where(free, np.abs(grad), 0.0), initial=0.0) < length_tol:
            break
        idx = np.flatnonzero(free)
        Hm = np.zeros((C, C))
        for c in idx:
            h = 1e-6 * max(1.0, T[c])
            Tp = T.copy()
            Tp[c] += h
            Hm[:, c] = (tendon_equilibrium_3d(arm, Tp).cable_lengths - st.cable_lengths) / h
        Hf = -Hm[np.ix_(idx, idx)]
        Hf = 0.5 * (Hf + Hf.T)
        if not np.any(Hf):
            reachable = False
            notes.append("the cables can no longer change the shape.")
            break
        step = np.zeros(C)
        step[idx] = np.linalg.lstsq(Hf, grad[idx], rcond=1e-12)[0]
        alpha, ok = 1.0, False
        for _ in range(60):
            Tn = np.clip(T + alpha * step, 0.0, tension_max)
            stn, Dn, gn = parts(Tn)
            if Dn >= D - 1e-14 * max(1.0, abs(D)):
                ok = True
                break
            alpha *= 0.5
        if not ok:
            notes.append("line search stalled.")
            break
        T, st, D, grad = Tn, stn, Dn, gn
        if np.any((T >= tension_max) & (grad > length_tol)):
            reachable = False
            notes.append(f"no shape has these lengths below tension_max = {tension_max:g} N.")
            break
    else:
        notes.append(f"no convergence in {max_iter} iterations.")
    err = np.where(fin, st.cable_lengths - Lf, -np.inf)
    loose = 1e3 * length_tol
    if reachable and np.any((err > loose) | ((T > taut_tol) & (np.abs(err) > loose))):
        reachable = False
        notes.append(f"cable lengths not met to {loose:.0e} m.")
    if not st.below_grid:
        notes.append("a joint's solution is above one of its grid samples (not the global minimum).")
    taut = T > taut_tol * max(1.0, float(np.max(T, initial=0.0)))
    return ElasticIKResult3D(theta=st.theta, tensions=T, cable_lengths=st.cable_lengths,
                             target_lengths=L, points=st.points, taut=taut,
                             reachable=reachable, iterations=it, statics=st, notes=" ".join(notes))


__all__ = [
    "TendonArm3D",
    "TendonStatics3D",
    "ElasticIKResult3D",
    "tendon_equilibrium_3d",
    "inverse_kinematics_elastic_3d",
    "rotate",
    "rotation_matrix",
    "quat_to_rotvec",
    "rotvec_to_quat",
]
