"""
Elastic statics and inverse kinematics of a planar, tendon-driven SpiRob.

Innovation #4, second version.  `kinematics.py` turns cable lengths into a
shape with one cable offset `d` for the whole arm and a tip-first rule
that fills units to their limit one after another.  A SpiRob has neither:
its cable holes shrink with the units (36 mm from the axis at the root
of the design tool's default arm, 4.4 mm at the tip), and every joint
bends at once, by an amount set by its own spring and moment arm.  This
module replaces both assumptions with the statics of the chain.

Model
-----
The arm is a chain of rigid units joined by elastic hinges, which is
exactly what the design tool exports to MuJoCo:

* unit 0 is the root (fixed to the base; on a SpiRob the largest unit)
  and unit N-1 the tip; hinge j joins unit j to unit j+1;
* coordinates are planar: x runs along the straight arm from the base to
  the tip, y is lateral.  A positive hinge angle turns unit j+1 from +x
  toward +y, i.e. it closes the +y side;
* each cable passes through an entry hole and an exit hole in every unit
  it spans, runs straight inside the unit and straight across each gap.

At hinge j the gap of cable c runs from the exit hole A of unit j to the
entry hole B of unit j+1, both measured from the hinge, so

    g_cj(phi_j) = | R(phi_j) B_cj - A_cj |                       (1)

depends on that one hinge angle only.  The cable length is a constant
(the parts inside the units) plus the sum of the gaps, and its moment
arm about the hinge is

    r_cj(phi_j) = -d g_cj / d phi_j,                             (2)

the perpendicular distance from the hinge to the gap segment, which
changes as the joint closes.  On the design tool's default arm it is
34.1 mm at the root joint when straight, 10.6 mm at 29 deg and zero at
the 30 deg stop: there the closed faces bring both holes onto one line
through the hinge, so cable tension alone never closes a joint fully.

Statics.  With frictionless holes, no gravity and no contact, the
equilibrium under cable tensions T_c is a stationary point of

    E(phi) = sum_j k_j (phi_j - phi_rest_j)^2 / 2 + sum_c T_c l_c(phi),

and because each gap depends on its own hinge only, E splits into one
term per joint:

    k_j (phi_j - phi_rest_j) = sum_c T_cj r_cj(phi_j)             (3)

with phi_j inside its range.  Each joint is a 1-D problem, solved here
for its global minimum of energy, so the bend distribution comes out of
the stiffness and the hole geometry instead of being assumed.  MuJoCo's
model of the export (spatial tendon through sites, hinge springs, joint
ranges) comes to rest in a state that satisfies the same equations,
which is what `check_tendon_statics_mujoco.py` checks.

Inverse kinematics.  Given the cable lengths, the arm settles in the
shape of least elastic energy that the cables allow:

    min_phi  sum_j k_j (phi_j - phi_rest_j)^2 / 2
    s.t.     l_c(phi) <= L_c   for every cable c, phi in range.

A cable can go slack but not stretch, so each length is an upper bound;
the tensions are the Lagrange multipliers.  We solve the dual: for
given tensions the inner minimum is (3), and the dual function is
concave in T >= 0, with gradient l(phi(T)) - L and Hessian
-sum_j r_j r_j^T / (d f_j / d phi_j).  Projected Newton on it returns the
tensions together with the shape, and leaves a cable at T = 0 when it is
slack.

Limits.  Friction in the holes is not modelled inside the solver, but
`tendon_equilibrium` accepts a tension per gap, so a capstan profile
(see `mechanics.py`) can be passed in.  Gravity and contact are not
covered here; the 3-cable (ball-joint) arm is in `tendon_statics_3d.py` and
contact with an object in `arm_grasp.py`.

Sign convention vs. MuJoCo.  The design tool's hinges turn about +x of
the link frame, so a positive MuJoCo angle closes the -y side.  Here
phi = -qpos for those joints; `TendonArm.from_mujoco` handles it, and
`TendonArm.to_mujoco_qpos` maps back.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple, Union

import numpy as np


# ---------------------------------------------------------------------------
# Geometry of the chain
# ---------------------------------------------------------------------------


@dataclass
class TendonArm:
    """Planar chain of rigid units, elastic hinges and cables.

    Index 0 is the root unit and index n_units-1 the tip.  All positions
    are in metres in the frame of the unit that carries them; the frame of
    unit 0 is the base frame and the frame of unit j+1 has its origin on
    hinge j.  Each frame has x along the straight arm and y lateral.

    Attributes:
        hinge_pos: (J, 2) position of hinge j in the frame of unit j,
            J = n_units - 1.
        entry: (C, N, 2) first hole of cable c in unit i (where the cable
            enters the unit from the root side).
        exit: (C, N, 2) last hole of cable c in unit i.
        stiffness: (J,) hinge stiffness k_j (N*m/rad).
        phi_min, phi_max: (J,) hinge range (rad).
        phi_rest: (J,) spring rest angle (rad), default 0.
        spans: (C, J) bool, True where cable c crosses hinge j.  A cable
            that ends before the tip does not cross the last hinges.
            Default all True.
        fixed_length: (C,) part of each cable length that does not depend
            on the hinge angles (inside the units and before the first
            hinge it crosses).  Default: sum of |exit - entry| over the
            units the cable spans.
        tip_end: (2,) end of the tip unit in its own frame; only used to
            draw the shape.  Default: the last hinge spacing scaled by the
            ratio of the last two spacings.
        cable_names: optional labels.
        outline: optional (N, K, 2) convex outline of every unit in its own
            frame (the unit's section in the bend plane), used for contact
            in `arm_grasp.py`.  `from_mujoco` reads it from the link meshes.
    """

    hinge_pos: np.ndarray
    entry: np.ndarray
    exit: np.ndarray
    stiffness: np.ndarray
    phi_min: np.ndarray
    phi_max: np.ndarray
    phi_rest: Optional[np.ndarray] = None
    spans: Optional[np.ndarray] = None
    fixed_length: Optional[np.ndarray] = None
    tip_end: Optional[np.ndarray] = None
    cable_names: Optional[List[str]] = None
    outline: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.hinge_pos = np.asarray(self.hinge_pos, dtype=float).reshape(-1, 2)
        J = self.hinge_pos.shape[0]
        if J < 1:
            raise ValueError("need at least one hinge (two units).")
        N = J + 1
        self.entry = np.asarray(self.entry, dtype=float)
        self.exit = np.asarray(self.exit, dtype=float)
        if self.entry.ndim == 2:
            self.entry = self.entry[None]
        if self.exit.ndim == 2:
            self.exit = self.exit[None]
        if self.entry.shape != self.exit.shape or self.entry.shape[1:] != (N, 2):
            raise ValueError("entry and exit must have shape (n_cables, n_units, 2).")
        C = self.entry.shape[0]
        self.stiffness = _per_joint(self.stiffness, J, "stiffness")
        if np.any(self.stiffness <= 0):
            raise ValueError("stiffness must be > 0 at every hinge.")
        self.phi_min = _per_joint(self.phi_min, J, "phi_min")
        self.phi_max = _per_joint(self.phi_max, J, "phi_max")
        if np.any(self.phi_max <= self.phi_min):
            raise ValueError("phi_max must be > phi_min at every hinge.")
        self.phi_rest = (np.zeros(J) if self.phi_rest is None
                         else _per_joint(self.phi_rest, J, "phi_rest"))
        if self.spans is None:
            self.spans = np.ones((C, J), dtype=bool)
        else:
            self.spans = np.asarray(self.spans, dtype=bool).reshape(C, J)
        if self.fixed_length is None:
            inside = np.linalg.norm(self.exit - self.entry, axis=-1)  # (C, N)
            used = np.zeros((C, N), dtype=bool)
            for c in range(C):
                idx = np.flatnonzero(self.spans[c])
                if idx.size:
                    used[c, idx[0]:idx[-1] + 2] = True
            self.fixed_length = np.sum(np.where(used, inside, 0.0), axis=1)
        else:
            self.fixed_length = np.asarray(self.fixed_length, dtype=float).reshape(C)
        if self.tip_end is None:
            last = self.hinge_pos[-1]
            if J >= 2 and np.linalg.norm(self.hinge_pos[-2]) > 0:
                ratio = np.linalg.norm(last) / np.linalg.norm(self.hinge_pos[-2])
            else:
                ratio = 1.0
            self.tip_end = last * ratio
        else:
            self.tip_end = np.asarray(self.tip_end, dtype=float).reshape(2)
        if self.cable_names is None:
            self.cable_names = [f"cable{c}" for c in range(C)]
        if self.outline is not None:
            self.outline = np.asarray(self.outline, dtype=float)
            if self.outline.ndim != 3 or self.outline.shape[0] != N or self.outline.shape[2] != 2:
                raise ValueError("outline must have shape (n_units, K, 2).")
            # Counter-clockwise order (the contact code takes outward normals
            # from it)
            x, y = self.outline[..., 0], self.outline[..., 1]
            area = np.sum(x * np.roll(y, -1, axis=1) - np.roll(x, -1, axis=1) * y, axis=1)
            self.outline = np.where((area < 0)[:, None, None], self.outline[:, ::-1], self.outline)
        # Gap end points measured from the hinge (eq. 1)
        self._A = self.exit[:, :-1, :] - self.hinge_pos[None, :, :]   # (C, J, 2)
        self._B = self.entry[:, 1:, :].copy()                          # (C, J, 2)
        self._B2 = np.sum(self._B ** 2, axis=-1)                       # (C, J)

    # ------------------------------------------------------------------ sizes

    @property
    def n_units(self) -> int:
        return self.hinge_pos.shape[0] + 1

    @property
    def n_joints(self) -> int:
        return self.hinge_pos.shape[0]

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
        phi_limit: float,
        mirror: bool = True,
        outline: Optional[Sequence[Sequence[float]]] = None,
    ) -> "TendonArm":
        """Arm whose units are scaled copies, as the design tool exports it.

        Unit i is the root unit scaled by s_i = scale**(-i); its hinge to
        unit i+1 sits on the axis at distance unit_height * s_i from its
        own hinge, the hole positions scale with s_i, and the hinge
        stiffness is k_j = stiffness * s_j**2 (the export's rule).

        Args:
            n_units: number of units N.
            unit_height: axial length of the root unit (m).
            scale: gamma > 1, size ratio of a unit to its child
                (exp(b * dtheta) for a log-spiral design).
            entry, exit: (x, y) of the entry and exit holes of the first
                cable in the root unit frame (m).
            stiffness: stiffness of hinge 0 (N*m/rad).
            phi_limit: symmetric hinge range +-phi_limit (rad), the
                design's dtheta.
            mirror: add a second cable mirrored to -y.
            outline: optional (K, 2) convex outline of the root unit in its
                frame (m); the other units get scaled copies.
        """
        if n_units < 2:
            raise ValueError("n_units must be >= 2.")
        if scale <= 0:
            raise ValueError("scale must be > 0.")
        s = float(scale) ** (-np.arange(n_units, dtype=float))
        hinge = np.stack([unit_height * s[:-1], np.zeros(n_units - 1)], axis=1)
        e = np.asarray(entry, dtype=float).reshape(2)
        x = np.asarray(exit, dtype=float).reshape(2)
        ent = [s[:, None] * e[None, :]]
        ext = [s[:, None] * x[None, :]]
        if mirror:
            flip = np.array([1.0, -1.0])
            ent.append(ent[0] * flip)
            ext.append(ext[0] * flip)
        k = stiffness * s[:-1] ** 2
        lim = np.full(n_units - 1, float(phi_limit))
        shape = None
        if outline is not None:
            o = np.asarray(outline, dtype=float).reshape(-1, 2)
            shape = s[:, None, None] * o[None, :, :]
        return cls(
            hinge_pos=hinge,
            entry=np.stack(ent),
            exit=np.stack(ext),
            stiffness=k,
            phi_min=-lim,
            phi_max=lim,
            tip_end=np.array([unit_height * s[-1], 0.0]),
            outline=shape,
        )

    @classmethod
    def from_mujoco(
        cls,
        model,
        tendons: Optional[Sequence[Union[int, str]]] = None,
    ) -> "TendonArm":
        """Read the chain, springs, ranges and cable sites from MuJoCo.

        Expects what the design tool exports for a 2-cable arm: a serial
        chain of bodies with identity orientation, one hinge per body
        about the body's +x or -x axis, the base body welded to the world,
        and spatial tendons through sites that lie in the body's y-z
        plane.  Body z becomes x here and body y stays y.

        Args:
            model: `mujoco.MjModel`, or a path to an MJCF file.
            tendons: tendon ids or names to use as cables, default all.
        """
        import mujoco

        if isinstance(model, (str, Path)):
            model = mujoco.MjModel.from_xml_path(str(model))
        hinge_type = int(mujoco.mjtJoint.mjJNT_HINGE)
        jids = [j for j in range(model.njnt)]
        if not jids or any(int(model.jnt_type[j]) != hinge_type for j in jids):
            raise ValueError("every joint must be a hinge.")
        bodies = [int(model.jnt_bodyid[j]) for j in jids]
        base = int(model.body_parentid[bodies[0]])
        chain = [base] + bodies
        for k in range(1, len(chain)):
            if int(model.body_parentid[chain[k]]) != chain[k - 1]:
                raise ValueError("bodies with hinges must form one serial chain.")
            if sum(1 for j in jids if model.jnt_bodyid[j] == chain[k]) != 1:
                raise ValueError("each moving body needs exactly one hinge.")
        for b in chain[1:]:
            if not np.allclose(model.body_quat[b], [1.0, 0.0, 0.0, 0.0], atol=1e-12):
                raise ValueError("moving bodies must have identity orientation "
                                 "relative to their parent at qpos = 0.")
        sign = np.zeros(len(jids))
        for k, j in enumerate(jids):
            ax = np.asarray(model.jnt_axis[j], dtype=float)
            if np.allclose(ax, [1.0, 0.0, 0.0], atol=1e-12):
                sign[k] = -1.0   # +x hinge: positive qpos closes the -y side
            elif np.allclose(ax, [-1.0, 0.0, 0.0], atol=1e-12):
                sign[k] = 1.0
            else:
                raise ValueError("hinge axes must be +x or -x (planar y-z arm).")

        def yz(p) -> np.ndarray:
            p = np.asarray(p, dtype=float)
            if abs(p[0]) > 1e-9:
                raise ValueError("geometry must lie in the y-z plane (x = 0).")
            return np.array([p[2], p[1]])

        # Frame origins: unit 0 at the base body origin, unit k+1 at hinge k.
        jpos = [yz(model.jnt_pos[j]) for j in jids]      # hinge in its child body
        origin = [np.zeros(2)] + jpos                       # unit frame origin in body frame
        hinge_pos = np.array([
            yz(model.body_pos[chain[k + 1]]) + jpos[k] - origin[k]
            for k in range(len(jids))
        ])
        J = len(jids)
        N = J + 1
        unit_of_body = {b: i for i, b in enumerate(chain)}

        site_type = int(mujoco.mjtWrap.mjWRAP_SITE)
        if tendons is None:
            tids = list(range(model.ntendon))
        else:
            tids = [t if isinstance(t, (int, np.integer))
                    else mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_TENDON, t)
                    for t in tendons]
            if any(t < 0 for t in tids):
                raise ValueError(f"unknown tendon in {tendons}.")
        if not tids:
            raise ValueError("the model has no tendons.")
        C = len(tids)
        entry = np.zeros((C, N, 2))
        exit_ = np.zeros((C, N, 2))
        spans = np.zeros((C, J), dtype=bool)
        fixed = np.zeros(C)
        names = []
        for c, t in enumerate(tids):
            names.append(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_TENDON, t) or f"tendon{t}")
            adr, num = int(model.tendon_adr[t]), int(model.tendon_num[t])
            path = []
            for w in range(adr, adr + num):
                if int(model.wrap_type[w]) != site_type:
                    raise ValueError("tendons must be site-only spatial tendons.")
                sid = int(model.wrap_objid[w])
                body = int(model.site_bodyid[sid])
                if body not in unit_of_body:
                    raise ValueError("tendon sites must sit on the arm's bodies.")
                u = unit_of_body[body]
                path.append((u, yz(model.site_pos[sid]) - origin[u]))
            for k in range(len(path) - 1):
                (u0, p0), (u1, p1) = path[k], path[k + 1]
                if u1 == u0:
                    fixed[c] += float(np.linalg.norm(p1 - p0))
                elif u1 == u0 + 1:
                    spans[c, u0] = True
                else:
                    raise ValueError("a tendon segment must stay in a unit or "
                                     "cross one hinge to the next unit.")
            seen = set()
            for u, p in path:
                if u not in seen:
                    entry[c, u] = p
                    seen.add(u)
                exit_[c, u] = p
            # Units the cable never visits keep zero holes; they are not
            # used because spans is False on both sides of them.

        k = np.array([float(model.jnt_stiffness[j]) for j in jids])
        lo = np.full(J, -math.pi)
        hi = np.full(J, math.pi)
        rest = np.zeros(J)
        for i, j in enumerate(jids):
            if bool(model.jnt_limited[j]):
                a, b = (float(v) for v in model.jnt_range[j])
                lo[i], hi[i] = sorted((sign[i] * a, sign[i] * b))
            rest[i] = sign[i] * float(model.qpos_spring[model.jnt_qposadr[j]])
        arm = cls(
            hinge_pos=hinge_pos,
            entry=entry,
            exit=exit_,
            stiffness=k,
            phi_min=lo,
            phi_max=hi,
            phi_rest=rest,
            spans=spans,
            fixed_length=fixed,
            cable_names=names,
            outline=_mesh_outlines(model, chain, origin),
        )
        arm._mujoco_sign = sign
        arm._mujoco_qposadr = np.array([int(model.jnt_qposadr[j]) for j in jids])
        return arm

    def to_mujoco_qpos(self, phi: np.ndarray) -> np.ndarray:
        """Hinge angles in MuJoCo's sign (only for arms from `from_mujoco`)."""
        sign = getattr(self, "_mujoco_sign", None)
        if sign is None:
            raise ValueError("this arm was not built from a MuJoCo model.")
        return sign * np.asarray(phi, dtype=float)

    def from_mujoco_qpos(self, qpos: np.ndarray) -> np.ndarray:
        """Hinge angles phi from a MuJoCo qpos vector (full qpos)."""
        sign = getattr(self, "_mujoco_sign", None)
        if sign is None:
            raise ValueError("this arm was not built from a MuJoCo model.")
        return sign * np.asarray(qpos, dtype=float)[self._mujoco_qposadr]

    # ------------------------------------------------------------------ cable geometry

    def _gap_terms(self, phi: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """g, dg/dphi and d2g/dphi2 for every cable and hinge.

        phi has shape (..., J); the results have shape (..., C, J).
        """
        phi = np.asarray(phi, dtype=float)[..., None, :]
        c, s = np.cos(phi), np.sin(phi)
        Bx, By = self._B[..., 0], self._B[..., 1]
        Px = c * Bx - s * By
        Py = s * Bx + c * By
        Dx = Px - self._A[..., 0]
        Dy = Py - self._A[..., 1]
        g = np.hypot(Dx, Dy)
        g = np.maximum(g, 1e-300)
        # d/dphi of P is J P = (-Py, Px)
        g1 = (Dx * -Py + Dy * Px) / g
        g2 = (self._B2 - (Dx * Px + Dy * Py) - g1 * g1) / g
        mask = self.spans
        return (np.where(mask, g, 0.0), np.where(mask, g1, 0.0),
                np.where(mask, g2, 0.0))

    def gap_lengths(self, phi: np.ndarray) -> np.ndarray:
        """(C, J) length of each cable's gap segment at each hinge (m)."""
        return self._gap_terms(self._check_phi(phi))[0]

    def moment_arms(self, phi: np.ndarray) -> np.ndarray:
        """(C, J) moment arm r = -dg/dphi of each cable at each hinge (m).

        Positive when pulling that cable drives the hinge toward +phi.
        """
        return -self._gap_terms(self._check_phi(phi))[1]

    def cable_lengths(self, phi: np.ndarray) -> np.ndarray:
        """(C,) cable lengths (m) along the path through the holes."""
        g = self._gap_terms(self._check_phi(phi))[0]
        return self.fixed_length + np.sum(g, axis=-1)

    def jacobian(self, phi: np.ndarray) -> np.ndarray:
        """(C, J) d l_c / d phi_j = -r_cj; each column is a different hinge."""
        return self._gap_terms(self._check_phi(phi))[1]

    @property
    def rest_cable_lengths(self) -> np.ndarray:
        """(C,) cable lengths with every hinge at its rest angle."""
        return self.cable_lengths(np.clip(self.phi_rest, self.phi_min, self.phi_max))

    def points(self, phi: np.ndarray) -> np.ndarray:
        """(N+1, 2) base, every hinge, and the tip end, in the base frame."""
        phi = self._check_phi(phi)
        pts = np.zeros((self.n_units + 1, 2))
        pos = np.zeros(2)
        ang = 0.0
        for j in range(self.n_joints):
            c, s = math.cos(ang), math.sin(ang)
            hx, hy = self.hinge_pos[j]
            pos = pos + np.array([c * hx - s * hy, s * hx + c * hy])
            pts[j + 1] = pos
            ang += float(phi[j])
        c, s = math.cos(ang), math.sin(ang)
        tx, ty = self.tip_end
        pts[-1] = pos + np.array([c * tx - s * ty, s * tx + c * ty])
        return pts

    def _check_phi(self, phi: np.ndarray) -> np.ndarray:
        phi = np.asarray(phi, dtype=float)
        if phi.shape[-1:] != (self.n_joints,):
            raise ValueError(f"phi must have length n_joints = {self.n_joints}.")
        return phi


def _mesh_outlines(model, chain: List[int], origin: List[np.ndarray]) -> Optional[np.ndarray]:
    """Convex outline in the bend plane of each unit's mesh geoms, or None.

    The vertices of every mesh geom of a body are taken to the body frame,
    projected on its y-z plane ((z, y) -> (x, y) here) and reduced to their
    convex hull, which is what MuJoCo collides with.  All outlines are
    resampled to the same vertex count so they stack into one array.
    """
    import mujoco

    mesh_type = int(mujoco.mjtGeom.mjGEOM_MESH)
    hulls = []
    for u, body in enumerate(chain):
        pts = []
        for g in range(model.ngeom):
            if int(model.geom_bodyid[g]) != body or int(model.geom_type[g]) != mesh_type:
                continue
            mid = int(model.geom_dataid[g])
            v = model.mesh_vert[model.mesh_vertadr[mid]: model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
            rot = np.zeros(9)
            mujoco.mju_quat2Mat(rot, model.geom_quat[g])
            vb = v @ rot.reshape(3, 3).T + model.geom_pos[g]
            pts.append(np.stack([vb[:, 2], vb[:, 1]], axis=1) - origin[u])
        if not pts:
            return None
        hulls.append(_convex_hull_2d(np.vstack(pts)))
    K = max(len(h) for h in hulls)
    return np.stack([np.vstack([h, np.repeat(h[-1:], K - len(h), axis=0)]) for h in hulls])


def _convex_hull_2d(points: np.ndarray) -> np.ndarray:
    """Counter-clockwise convex hull (monotone chain), no repeated points."""
    pts = np.unique(np.round(np.asarray(points, dtype=float), 12), axis=0)
    if len(pts) < 3:
        return pts

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 1e-15:
            lower.pop()
        lower.append(p)
    for p in pts[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 1e-15:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


def _per_joint(value, J: int, name: str) -> np.ndarray:
    arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        return np.full(J, float(arr))
    arr = arr.reshape(-1)
    if arr.shape != (J,):
        raise ValueError(f"{name} must be a scalar or have length {J}.")
    return arr.copy()


# ---------------------------------------------------------------------------
# Forward statics: tensions -> hinge angles
# ---------------------------------------------------------------------------


@dataclass
class TendonStatics:
    """Equilibrium of the arm under given cable tensions."""
    phi: np.ndarray            # (J,) hinge angles (rad)
    tensions: np.ndarray       # (C, J) tension in each gap segment (N)
    cable_lengths: np.ndarray  # (C,) cable lengths (m)
    moment_arms: np.ndarray    # (C, J) r_cj at phi (m)
    spring_torque: np.ndarray  # (J,) k_j (phi_j - phi_rest_j) (N*m)
    at_limit: np.ndarray       # (J,) True where the hinge rests on its range
    stiffness: np.ndarray      # (J,) d(net torque)/d phi at phi (N*m/rad)
    points: np.ndarray         # (N+1, 2) base, hinges, tip end (m)
    residual: float            # max |torque balance| over free hinges (N*m)
    multiple_minima: bool      # some hinge has another local energy minimum

    @property
    def tip(self) -> np.ndarray:
        return self.points[-1]

    @property
    def total_bend(self) -> float:
        return float(np.sum(self.phi))


_GRID = 97   # energy samples per hinge range for the global search


def _as_tension_matrix(arm: TendonArm, tensions) -> np.ndarray:
    T = np.asarray(tensions, dtype=float)
    C, J = arm.n_cables, arm.n_joints
    if T.ndim == 0:
        T = np.full((C, J), float(T))
    elif T.shape == (C,):
        T = np.repeat(T[:, None], J, axis=1)
    elif T.shape != (C, J):
        raise ValueError(f"tensions must be a scalar, shape ({C},) or ({C}, {J}).")
    if np.any(T < 0) or not np.all(np.isfinite(T)):
        raise ValueError("tensions must be finite and >= 0 (a cable cannot push).")
    return T


def _solve_hinges(arm: TendonArm, T: np.ndarray) -> Tuple[np.ndarray, bool]:
    """Per-hinge global energy minimum of eq. (3) for tensions T (C, J)."""
    J = arm.n_joints
    k, rest = arm.stiffness, arm.phi_rest
    lo, hi = arm.phi_min, arm.phi_max
    u = np.linspace(0.0, 1.0, _GRID)[:, None]
    grid = lo[None, :] + (hi - lo)[None, :] * u                    # (M, J)
    g, _, _ = arm._gap_terms(grid)                                  # (M, C, J)
    energy = 0.5 * k * (grid - rest) ** 2 + np.sum(T[None] * g, axis=1)
    m = np.argmin(energy, axis=0)                                   # (J,)
    # Another local minimum on the grid means the hinge could snap
    interior = (energy[1:-1] < energy[:-2]) & (energy[1:-1] < energy[2:])
    n_min = np.sum(interior, axis=0) + (energy[0] < energy[1]) + (energy[-1] < energy[-2])
    multiple = bool(np.any(n_min > 1))

    def torque(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        _, g1, g2 = arm._gap_terms(x)
        f = k * (x - rest) + np.sum(T * g1, axis=0)
        df = k + np.sum(T * g2, axis=0)
        return f, df

    cols = np.arange(J)
    a = grid[np.maximum(m - 1, 0), cols]
    b = grid[np.minimum(m + 1, _GRID - 1), cols]
    fa, _ = torque(a)
    fb, _ = torque(b)
    phi = np.full(J, np.nan)
    phi = np.where((m == 0) & (fa >= 0.0), lo, phi)          # held on the lower stop
    phi = np.where((m == _GRID - 1) & (fb <= 0.0), hi, phi)  # held on the upper stop
    todo = np.isnan(phi)
    bracketed = todo & (fa < 0.0) & (fb > 0.0)
    # Safeguarded Newton inside [a, b] with f(a) < 0 < f(b)
    x = 0.5 * (a + b)
    for _ in range(100):
        f, df = torque(x)
        a = np.where(bracketed & (f < 0.0), x, a)
        b = np.where(bracketed & (f >= 0.0), x, b)
        with np.errstate(divide="ignore", invalid="ignore"):
            newton = x - f / df
        ok = (df > 0.0) & (newton > a) & (newton < b)
        x_new = np.where(ok, newton, 0.5 * (a + b))
        step = np.max(np.abs(np.where(bracketed, x_new - x, 0.0)), initial=0.0)
        x = x_new
        if step < 1e-15:
            break
    phi = np.where(bracketed, x, phi)
    # Rare: grid minimum without a clean sign change; refine on the energy
    for j in np.flatnonzero(np.isnan(phi)):
        phi[j] = _golden_min(arm, T, j, a[j], b[j])
    return np.clip(phi, lo, hi), multiple


def _golden_min(arm: TendonArm, T: np.ndarray, j: int, a: float, b: float) -> float:
    k, rest = arm.stiffness[j], arm.phi_rest[j]

    def e(x: float) -> float:
        phi = arm.phi_rest.copy()
        phi[j] = x
        g = arm._gap_terms(phi)[0][:, j]
        return 0.5 * k * (x - rest) ** 2 + float(np.sum(T[:, j] * g))

    inv = (math.sqrt(5.0) - 1.0) / 2.0
    c, d = b - inv * (b - a), a + inv * (b - a)
    fc, fd = e(c), e(d)
    for _ in range(200):
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - inv * (b - a)
            fc = e(c)
        else:
            a, c, fc = c, d, fd
            d = a + inv * (b - a)
            fd = e(d)
        if b - a < 1e-14:
            break
    return 0.5 * (a + b)


def tendon_equilibrium(arm: TendonArm, tensions) -> TendonStatics:
    """Hinge angles of the arm under the given cable tensions.

    Solves eq. (3) hinge by hinge for the global energy minimum inside
    each range, so the bend distribution follows from the stiffness and
    the moment arms.

    Args:
        arm: TendonArm.
        tensions: cable tension(s) in N, >= 0.  A scalar applies to every
            cable, shape (C,) gives one tension per cable (frictionless
            holes), shape (C, J) one per gap segment, e.g. a capstan
            profile that decays from the root.

    Returns:
        TendonStatics.
    """
    T = _as_tension_matrix(arm, tensions)
    phi, multiple = _solve_hinges(arm, T)
    g, g1, g2 = arm._gap_terms(phi)
    spring = arm.stiffness * (phi - arm.phi_rest)
    net = spring + np.sum(T * g1, axis=0)
    df = arm.stiffness + np.sum(T * g2, axis=0)
    at_lo = (phi <= arm.phi_min) & (net >= 0.0)
    at_hi = (phi >= arm.phi_max) & (net <= 0.0)
    at_limit = at_lo | at_hi
    free = ~at_limit
    residual = float(np.max(np.abs(net[free]), initial=0.0))
    return TendonStatics(
        phi=phi,
        tensions=T,
        cable_lengths=arm.fixed_length + np.sum(g, axis=-1),
        moment_arms=-g1,
        spring_torque=spring,
        at_limit=at_limit,
        stiffness=df,
        points=arm.points(phi),
        residual=residual,
        multiple_minima=multiple,
    )


# ---------------------------------------------------------------------------
# Inverse kinematics: cable lengths -> tensions and shape
# ---------------------------------------------------------------------------


@dataclass
class ElasticIKResult:
    """Shape of least elastic energy for given cable lengths."""
    phi: np.ndarray             # (J,) hinge angles (rad)
    tensions: np.ndarray        # (C,) cable tensions (N), 0 = slack
    cable_lengths: np.ndarray   # (C,) path lengths at phi (m)
    target_lengths: np.ndarray  # (C,) requested lengths (m), inf = free
    points: np.ndarray          # (N+1, 2) base, hinges, tip end (m)
    taut: np.ndarray            # (C,) bool, tension above taut_tol
    reachable: bool
    iterations: int
    statics: TendonStatics
    notes: str = ""

    @property
    def tip(self) -> np.ndarray:
        return self.points[-1]

    @property
    def total_bend(self) -> float:
        return float(np.sum(self.phi))


def inverse_kinematics_elastic(
    arm: TendonArm,
    cable_lengths: Sequence[float],
    tension_max: float = 1e5,
    length_tol: float = 1e-11,
    max_iter: int = 200,
    taut_tol: float = 1e-6,
) -> ElasticIKResult:
    """Shape and tensions of the arm for given cable lengths.

    Finds the least-energy shape with l_c(phi) <= L_c for every cable
    (a cable can go slack but not stretch), by projected Newton on the
    concave dual in the tensions.  A cable whose length does not bind
    comes back slack (tension 0).

    Args:
        arm: TendonArm.
        cable_lengths: (C,) cable lengths L_c in m, measured along the
            same path as `arm.cable_lengths` (MuJoCo's ten_length for an
            arm from `from_mujoco`).  Use inf for a cable that is not
            controlled.
        tension_max: give up (reachable = False) once a tension would
            exceed this, which is how lengths shorter than the fully
            closed arm allows are detected.
        length_tol: convergence tolerance on |l_c - L_c| for taut cables
            (m).
        max_iter: Newton iterations.
        taut_tol: tension (N) above which a cable is reported taut.  A
            slack cable whose length equals its path exactly (as MuJoCo
            reports it) is degenerate and can come back with ~1e-8 N.

    Returns:
        ElasticIKResult.  Tensions are only determined up to what the
        lengths can see: with rigid units, equal pulls on two mirrored
        cables of a straight arm leave both lengths unchanged, and the
        smallest tensions that hold the shape are returned.
    """
    L = np.asarray(cable_lengths, dtype=float).reshape(-1)
    C = arm.n_cables
    if L.shape != (C,):
        raise ValueError(f"cable_lengths must have length n_cables = {C}.")
    if np.any(np.isnan(L)):
        raise ValueError("cable_lengths must not be NaN (use inf for a free cable).")

    T = np.zeros(C)
    notes = []
    reachable = True
    it = 0

    def dual_parts(Tv: np.ndarray):
        st = tendon_equilibrium(arm, Tv)
        elastic = 0.5 * float(np.sum(arm.stiffness * (st.phi - arm.phi_rest) ** 2))
        lfin = np.where(np.isfinite(L), L, 0.0)
        gap = st.cable_lengths - lfin
        value = elastic + float(np.sum(np.where(np.isfinite(L), Tv * gap, 0.0)))
        grad = np.where(np.isfinite(L), gap, -np.inf)
        return st, value, grad

    st, D, grad = dual_parts(T)
    for it in range(1, max_iter + 1):
        # Cables at T = 0 that want to stay slack are fixed; the rest move.
        # A slack cable is released only if it is longer than requested by
        # more than the tolerance (a slack cable measured in MuJoCo has
        # exactly its path length, so its gap is round-off).
        free = (T > 0.0) | (grad > length_tol)
        free &= np.isfinite(L)
        viol = np.where(free, np.abs(grad), 0.0)
        if np.max(viol, initial=0.0) < length_tol:
            break
        # Hessian of the dual is -H with H = sum_j r_j r_j^T / f'_j
        movable = ~st.at_limit & (st.stiffness > 0.0)
        r = st.moment_arms[:, movable]
        H = (r / st.stiffness[movable]) @ r.T
        idx = np.flatnonzero(free)
        Hf = H[np.ix_(idx, idx)]
        gf = grad[idx]
        if not np.any(movable) or not np.any(Hf):
            # Locked arm: the cables can no longer change the shape
            reachable = False
            notes.append("cable lengths cannot be met: every hinge that the "
                         "cables move is on its stop.")
            break
        # Least squares, because H is singular when two taut cables pull a
        # mirror-symmetric shape (their moment arms are then opposite).
        step_f = np.linalg.lstsq(Hf, gf, rcond=1e-12)[0]
        step = np.zeros(C)
        step[idx] = step_f
        # Backtracking line search on the concave dual (ascent), with the
        # tensions kept inside [0, tension_max]
        alpha = 1.0
        accepted = False
        for _ in range(60):
            T_new = np.clip(T + alpha * step, 0.0, tension_max)
            st_new, D_new, grad_new = dual_parts(T_new)
            if D_new >= D - 1e-15 * max(1.0, abs(D)):
                accepted = True
                break
            alpha *= 0.5
        if not accepted:
            notes.append("line search stalled.")
            break
        T, st, D, grad = T_new, st_new, D_new, grad_new
        if np.any((T >= tension_max) & (grad > length_tol)):
            # Even tension_max leaves the cable too long: no shape of the
            # arm has these lengths.
            reachable = False
            notes.append(f"no shape of the arm has these cable lengths: at "
                         f"tension_max = {tension_max:g} N a cable is still "
                         "longer than requested.")
            break
    else:
        notes.append(f"no convergence in {max_iter} iterations.")

    finite = np.isfinite(L)
    err = np.where(finite, st.cable_lengths - np.where(finite, L, 0.0), -np.inf)
    loose = 1e3 * length_tol
    if reachable and np.any((err > loose) | ((T > taut_tol) & (np.abs(err) > loose))):
        reachable = False
        notes.append(f"cable lengths not met to {loose:.0e} m.")
    if st.multiple_minima:
        notes.append("some hinge has two energy minima at these tensions; "
                     "the global one is reported.")
    taut = T > taut_tol
    return ElasticIKResult(
        phi=st.phi,
        tensions=T,
        cable_lengths=st.cable_lengths,
        target_lengths=L,
        points=st.points,
        taut=taut,
        reachable=reachable,
        iterations=it,
        statics=st,
        notes=" ".join(notes),
    )


def tension_for_total_bend(
    arm: TendonArm,
    total_bend: float,
    cable: int = 0,
    tension_max: float = 1e5,
) -> TendonStatics:
    """Tension on one cable that gives a requested amount of total bend.

    Convenience for comparing with the geometric model, which is driven
    by the total bend.  `total_bend` is a magnitude: the arm bends toward
    the pulled cable.  The other cables are slack.
    """
    from scipy.optimize import brentq

    def total(Tc: float) -> float:
        T = np.zeros(arm.n_cables)
        T[cable] = Tc
        return tendon_equilibrium(arm, T).total_bend

    sign = 1.0 if total(1.0) >= total(0.0) else -1.0
    target = abs(float(total_bend))
    if sign * total(0.0) - target >= 0:
        T = np.zeros(arm.n_cables)
        return tendon_equilibrium(arm, T)
    hi = 1.0
    while sign * total(hi) - target < 0:
        hi *= 2.0
        if hi > tension_max:
            raise ValueError("total bend not reachable with this cable.")
    Tc = brentq(lambda t: sign * total(t) - target, 0.0, hi, xtol=1e-12, rtol=1e-12)
    T = np.zeros(arm.n_cables)
    T[cable] = Tc
    return tendon_equilibrium(arm, T)


__all__ = [
    "TendonArm",
    "TendonStatics",
    "ElasticIKResult",
    "tendon_equilibrium",
    "inverse_kinematics_elastic",
    "tension_for_total_bend",
]
