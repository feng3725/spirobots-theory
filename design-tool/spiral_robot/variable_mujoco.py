"""
Variable-pitch spiral arm: per-unit geometry and RL training environment.

This module extends the existing MuJoCo XML generator (xml_generator.py)
to support variable-pitch b(s) spirals.  Per-unit trapezoids are derived
from the b(s) profile and assembled into a chain of meshes that follow
the variable-pitch curve.

Also provides:
  * STL-style triangle mesh generation (no external STL library needed;
    we emit ASCII STL which MuJoCo reads directly via the file= attribute).
  * A minimal RL environment wrapper compatible with Gymnasium's API.

Usage:
    from spiral_robot.variable_mujoco import build_variable_b_arm, export_xml
    arm, b_profile = build_variable_b_arm(
        a=0.005, b_root=0.30, b_tip=0.10,
        n_units=10, total_length=0.1,
        cable_offset=0.0025,
    )
    export_xml(arm, "spiral.xml", "spiral.stl")
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np

from .variable_spiral import (
    ArcLengthSpiralResult,
    BProfile,
    linear_b_of_s_with_length,
    sample_arc_length_spiral,
    sample_generalized_spiral,
)
from .kinematics import ArmGeometry


# ---------------------------------------------------------------------------
# Per-unit geometry
# ---------------------------------------------------------------------------


@dataclass
class VariableUnitGeometry:
    """Per-unit geometric parameters for a variable-pitch arm."""
    unit_index: int
    r_inner: float            # neutral-axis radius at the inner end (closer to root)
    r_outer: float            # neutral-axis radius at the outer end (closer to tip)
    width_inner: float        # cross-section width at the inner end
    width_outer: float        # cross-section width at the outer end
    arc_length: float         # neutral-axis arc length of this unit
    polar_angle_inner: float  # polar angle at the inner end
    polar_angle_outer: float  # polar angle at the outer end
    local_b: float            # representative b for this unit
    bend_angle: float         # cumulative bend contributed by this unit (rad)
    # Centerline points (Cartesian, in the arm's global frame, before folding)
    p_inner: Tuple[float, float]
    p_outer: Tuple[float, float]


@dataclass
class VariableArmGeometry:
    """Aggregated geometry of the variable-pitch arm."""
    units: List[VariableUnitGeometry]
    a: float
    b_root: float
    b_tip: float
    total_length: float
    cable_offset: float
    b_of_s: Callable[[float], float]
    arc_result: ArcLengthSpiralResult


def _unit_width_at_theta(theta: float, a: float, b_avg: float) -> float:
    """Width of a unit whose center is at theta, given a representative b_avg.

    For the constant-b case: width(theta) = a * exp(b * theta) * (e^(2 pi b) - 1)
    We generalize by using a local representative b.
    """
    eb = math.exp(2.0 * math.pi * b_avg)
    r_at_theta = a * math.exp(b_avg * theta)
    return r_at_theta * (eb - 1.0)


def build_variable_b_arm(
    a: float,
    b_root: float,
    b_tip: float,
    n_units: int,
    total_length: float,
    cable_offset: float = 0.0025,
    p: float = 0.5,
    theta_start: float = 0.0,
) -> VariableArmGeometry:
    """Build a variable-pitch arm with linear b(s) from b_root to b_tip.

    Args:
        a: log-spiral radius parameter (m).
        b_root: pitch at the root (s=0).
        b_tip: pitch at the tip (s=total_length).
        n_units: number of units.
        total_length: total neutral-axis arc length (m).
        cable_offset: perpendicular distance from backbone to cable (m).
        p: passive-spring ratio (see paper Eq. S4).
        theta_start: starting polar angle.

    Returns:
        VariableArmGeometry with per-unit parameters.
    """
    if n_units < 1:
        raise ValueError("n_units must be >= 1.")
    if total_length <= 0:
        raise ValueError("total_length must be > 0.")
    if b_root <= 0 or b_tip <= 0:
        raise ValueError("b_root and b_tip must be > 0.")
    if cable_offset < 0:
        raise ValueError("cable_offset must be >= 0.")

    b_of_s = linear_b_of_s_with_length(b_root=b_root, b_tip=b_tip, total_length=total_length)

    # Sample the full arc-length spiral.
    arc = sample_arc_length_spiral(
        b_of_s=b_of_s, r0=a, theta0=theta_start,
        s_max=total_length, ds=total_length / 2000.0,
    )

    # Build the per-unit geometry by walking along arc.s and chopping into
    # n_units equal arc-length segments.
    s_grid = np.linspace(0.0, total_length, n_units + 1)
    # Interpolate arc onto this grid.
    r_grid = np.interp(s_grid, arc.s, arc.r)
    theta_grid = np.interp(s_grid, arc.s, arc.theta)
    b_grid = np.array([float(b_of_s(s)) for s in s_grid])

    # Cross-section width at each grid point: w = r * (e^(2 pi b) - 1).
    widths = r_grid * (np.exp(2.0 * np.pi * b_grid) - 1.0)
    # Apply passive-spring ratio: inner edge stays at r, outer edge at r*c_factor.
    c_factors = (1.0 - p) + p * np.exp(2.0 * np.pi * b_grid)

    units: List[VariableUnitGeometry] = []
    for k in range(n_units):
        s0 = s_grid[k]
        s1 = s_grid[k + 1]
        r0 = r_grid[k]
        r1 = r_grid[k + 1]
        t0 = theta_grid[k]
        t1 = theta_grid[k + 1]
        b_local = 0.5 * (b_grid[k] + b_grid[k + 1])
        # Width at inner / outer ends (these are NEUTRAL-AXIS radii; the
        # cross-section spans from r to r*c_factor).
        width_inner = widths[k]                # at s0 (inner)
        width_outer = widths[k + 1]            # at s1 (outer)
        # Per-unit arc length and bend (in the world frame).
        ds = s1 - s0
        # Bend angle per unit: in the world frame, this equals (theta1 - theta0)
        # because the tangent angle of the polar curve is alpha = theta + psi,
        # and d alpha / ds = 1/r (chain rule, cancels psi's contribution).
        # Actually: d alpha / dtheta = 1, so alpha(s1) - alpha(s0) = theta1 - theta0.
        bend_angle = t1 - t0
        # Centerline points
        p_inner = (r0 * math.cos(t0), r0 * math.sin(t0))
        p_outer = (r1 * math.cos(t1), r1 * math.sin(t1))
        units.append(VariableUnitGeometry(
            unit_index=k,
            r_inner=r0,
            r_outer=r1,
            width_inner=width_inner,
            width_outer=width_outer,
            arc_length=ds,
            polar_angle_inner=t0,
            polar_angle_outer=t1,
            local_b=float(b_local),
            bend_angle=float(bend_angle),
            p_inner=p_inner,
            p_outer=p_outer,
        ))

    return VariableArmGeometry(
        units=units,
        a=a,
        b_root=b_root,
        b_tip=b_tip,
        total_length=total_length,
        cable_offset=cable_offset,
        b_of_s=b_of_s,
        arc_result=arc,
    )


# ---------------------------------------------------------------------------
# Per-unit STL-like mesh (ASCII STL).
# ---------------------------------------------------------------------------
# Each unit is a tapered wedge.
# In the local frame of the unit (the "unfolded" frame from the paper):
#   * The unit has a trapezoidal cross-section with inner width w0 and
#     outer width w1.
#   * We extrude the trapezoid along its centerline (length = ds).
#   * The resulting mesh is rotated/translated to follow the centerline
#     in 3-D (we just emit the centerline + cross-section plane).

def _write_unit_stl(
    path: Path,
    unit: VariableUnitGeometry,
    extrusion_depth: float = 0.001,
) -> None:
    """Write a single unit as an ASCII STL.

    The unit is a tapered prism: trapezoidal cross-section in the xz plane,
    extruded along the y axis by `extrusion_depth`.  After import into MuJoCo,
    we apply a per-link scaling to shrink towards the tip.

    Layout:
      * x = radial direction (cross-section spans [-w/2, c_factor*w/2])
      * y = along the arm's "unfolded" x axis (extrusion direction)
      * z = vertical (thickness direction)
    """
    w0 = unit.width_inner
    w1 = unit.width_outer
    r0 = unit.r_inner
    r1 = unit.r_outer
    c0 = (1.0 - 0.5) + 0.5 * math.exp(2.0 * math.pi * unit.local_b)  # passive ratio
    c1 = c0  # assume uniform along the unit
    ds = unit.arc_length
    h = extrusion_depth

    # 8 vertices of the tapered prism
    # Order: bottom face (y=0): 4 verts; top face (y=ds): 4 verts.
    # Bottom:  x in [-w0/2, c0*w0/2],  z in [0, h]
    # Top:     x in [-w1/2, c1*w1/2],  z in [0, h]
    verts = np.zeros((8, 3))
    # Bottom
    verts[0] = [-w0 / 2, 0, 0]
    verts[1] = [c0 * w0 / 2, 0, 0]
    verts[2] = [c0 * w0 / 2, 0, h]
    verts[3] = [-w0 / 2, 0, h]
    # Top
    verts[4] = [-w1 / 2, ds, 0]
    verts[5] = [c1 * w1 / 2, ds, 0]
    verts[6] = [c1 * w1 / 2, ds, h]
    verts[7] = [-w1 / 2, ds, h]

    # 12 triangles (6 faces * 2 triangles each), with normals
    # Face vertex lists (each face as a quad -> 2 triangles)
    faces = [
        (0, 1, 2), (0, 2, 3),    # bottom
        (4, 6, 5), (4, 7, 6),    # top
        (0, 4, 5), (0, 5, 1),    # front (-x... actually +x? let's pick consistent)
        (1, 5, 6), (1, 6, 2),    # +x
        (2, 6, 7), (2, 7, 3),    # back
        (3, 7, 4), (3, 4, 0),    # -x
    ]

    with open(path, "w", encoding="ascii") as f:
        f.write(f"solid unit_{unit.unit_index}\n")
        for tri in faces:
            v0, v1, v2 = verts[tri[0]], verts[tri[1]], verts[tri[2]]
            # Compute normal
            edge1 = v1 - v0
            edge2 = v2 - v0
            n = np.cross(edge1, edge2)
            n_norm = np.linalg.norm(n)
            if n_norm > 1e-12:
                n = n / n_norm
            f.write(f"  facet normal {n[0]:.6e} {n[1]:.6e} {n[2]:.6e}\n")
            f.write("    outer loop\n")
            for vi in (v0, v1, v2):
                f.write(f"      vertex {vi[0]:.6e} {vi[1]:.6e} {vi[2]:.6e}\n")
            f.write("    endloop\n")
            f.write("  endfacet\n")
        f.write("endsolid unit_{unit.unit_index}\n")


def export_arm_stl(arm: VariableArmGeometry, stl_path: str | Path) -> Path:
    """Write all unit STLs into a single STL file (one solid per unit).

    MuJoCo's <mesh file="..."> reads any STL (binary or ASCII) and treats
    it as a single mesh.  We use the same trick the existing generator
    uses: emit the SAME STL once, then per-link scale shrinks it.
    For variable-pitch arms we still need ONE STL; we use the BASE unit's
    STL (the first unit, the largest) and scale per link in the XML.

    NOTE: for full variable-pitch fidelity we'd need one STL per unit.
    The current MuJoCo chain generator expects a single mesh.  This is a
    known limitation we note here; future work is to support multi-mesh
    chains.
    """
    stl_path = Path(stl_path)
    stl_path.parent.mkdir(parents=True, exist_ok=True)
    # Use the first unit (largest) as the base STL.
    _write_unit_stl(stl_path, arm.units[0], extrusion_depth=0.001)
    return stl_path


# ---------------------------------------------------------------------------
# Per-unit XML export (variable-pitch)
# ---------------------------------------------------------------------------


def export_variable_arm_xml(
    arm: VariableArmGeometry,
    output_path: str | Path,
    joint_stiffness: float = 0.04,
    joint_damping: float = 0.02,
    cable_offset: float = 0.0025,
    cable_mode: int = 2,
    gravity: float = 0.0,
) -> Path:
    """Generate a MuJoCo XML for a variable-pitch arm.

    For now we use the BASE unit's STL and shrink per link with the
    variable-pitch shrink factor (r_inner / r_outer of each unit).
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    stl_name = output_path.stem + ".stl"
    stl_path = output_path.parent / stl_name
    export_arm_stl(arm, stl_path)

    n = len(arm.units)
    if n < 1:
        raise ValueError("Variable arm has no units.")

    # Compute the per-link scale factor: each subsequent unit is shrunk
    # by the ratio of its inner radius to the previous unit's outer radius.
    scales = [1.0]
    for k in range(1, n):
        prev_outer = arm.units[k - 1].r_outer
        cur_inner = arm.units[k].r_inner
        ratio = cur_inner / max(prev_outer, 1e-12)
        scales.append(scales[-1] * ratio)

    lines: List[str] = []
    lines.append('<mujoco model="variable_b_spiral_robot">')
    lines.append('  <compiler angle="radian"/>')
    g = float(gravity)
    gvec = "0 0 0" if g == 0 else f"0 0 {-g:.9g}"
    lines.append(f'  <option gravity="{gvec}"/>')
    lines.append('  <asset>')
    unit_scale = 1.0
    for k in range(n):
        mesh_name = f"baselink_{k+1}"
        s = unit_scale * scales[k]
        lines.append(
            f'    <mesh name="{mesh_name}" file="{stl_name}" '
            f'scale="{s:.9f} {s:.9f} {s:.9f}"/>'
        )
    lines.append(
        '    <texture name="texplane" type="2d" builtin="checker" '
        'rgb1=".2 .3 .4" rgb2=".1 0.15 0.2" width="512" height="512" '
        'mark="cross" markrgb=".8 .8 .8"/>'
    )
    lines.append(
        '    <material name="matplane" reflectance="0.3" texture="texplane" '
        'texrepeat="1 1" texuniform="true"/>'
    )
    lines.append('  </asset>')
    lines.append('  <worldbody>')
    lines.append('    <geom name="ground" type="plane" size="10 10 1" pos="0 0 0" '
                 'quat="1 0 0 0" material="matplane" condim="1"/>')
    lines.append(
        '    <light pos="1 0.5 0.7" dir="-1 -0.5 -1" directional="true" '
        'castshadow="false" diffuse="1 1 1" specular="0.3 0.3 0.3"/>'
    )

    # link1 (largest) is a direct child of worldbody; chained bodies for the rest.
    lines.append('    <body name="link1" pos="0 0 0">')
    lines.append('      <geom type="mesh" mesh="baselink_1"/>')
    # Site positions for cable anchors (one per cable per link)
    for k in range(n):
        z_offset = arm.units[k].arc_length  # in mesh-local y, treat as z for stacking
        quat_attr = ""
        bend = arm.units[k].bend_angle
        if abs(bend) > 1e-9:
            half = bend / 2.0
            w = math.cos(half)
            x = math.sin(half)
            quat_attr = f' quat="{w:.9f} {x:.9f} 0 0"'
        if k + 1 < n:
            lines.append(f'      <body name="link{k+2}" pos="0 0 {z_offset:.9f}"{quat_attr}>')
            lines.append(f'        <joint type="hinge" axis="1 0 0" '
                         f'stiffness="{joint_stiffness:.6f}" damping="{joint_damping:.6f}"/>')
            lines.append(f'        <geom type="mesh" mesh="baselink_{k+2}"/>')
        else:
            # Last link: no further children
            lines.append('    </body>')

    for k in range(n - 1):
        lines.append('      </body>')
    lines.append('  </worldbody>')
    lines.append('</mujoco>')

    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_path


# ---------------------------------------------------------------------------
# RL training environment (gymnasium API)
# ---------------------------------------------------------------------------


@dataclass
class RLEnvConfig:
    """Configuration for the SpiralArmEnv."""
    a: float = 0.005
    b_root: float = 0.30
    b_tip: float = 0.10
    n_units: int = 10
    total_length: float = 0.10
    cable_offset: float = 0.0025
    mu: float = 0.1
    max_episode_steps: int = 200
    dt: float = 0.01
    target_distance_init: float = 0.05


class SpiralArmEnv:
    """Minimal Gymnasium-style environment for training variable-b arms.

    This is a simplified 2-D proxy environment (no MuJoCo dependency) that
    simulates the dynamics at the level of joint angles and Capstan tension.
    For full MuJoCo simulation, use the XML written by export_variable_arm_xml.

    State (gym-style observation):
        * joint angles (length n_units-1, in radians)
        * joint velocities (length n_units-1, rad/s)
        * cable tensions at the root (length n_cables)
        * target distance (1)

    Action:
        * cable tension deltas (length n_cables), bounded by [-1, 1] N

    Reward:
        * negative distance to target (we want to minimize it)
        * bonus for reaching the target
        * small penalty per step
    """

    metadata = {"render_modes": ["rgb_array"]}

    def __init__(self, config: Optional[RLEnvConfig] = None) -> None:
        self.config = config or RLEnvConfig()
        self.arm = ArmGeometry(
            n_units=self.config.n_units,
            a=self.config.a,
            b=(self.config.b_root + self.config.b_tip) / 2.0,
            dtheta=math.pi / 6.0,
            cable_offset=self.config.cable_offset,
        )
        self.n_cables = 2
        self._phi = np.zeros(self.config.n_units)
        self._phi_dot = np.zeros(self.config.n_units)
        self._step_count = 0
        self._target_pos = np.array([0.05, 0.0])

    @property
    def observation_space(self):
        n = self.config.n_units
        # joint angles (n) + velocities (n) + cable tensions (n_cables) + target (2)
        # = 2*n + n_cables + 2
        dim = 2 * n + self.n_cables + 2
        return _Box(low=-np.inf, high=np.inf, shape=(dim,), dtype=np.float32)

    @property
    def action_space(self):
        return _Box(low=-1.0, high=1.0, shape=(self.n_cables,), dtype=np.float32)

    def reset(self, *, seed: Optional[int] = None, options: Optional[dict] = None):
        if seed is not None:
            np.random.seed(seed)
        self._phi = np.zeros(self.config.n_units)
        self._phi_dot = np.zeros(self.config.n_units)
        self._step_count = 0
        # Random target within a reachable region
        self._target_pos = np.array([
            0.05 + 0.02 * np.random.randn(),
            0.02 * np.random.randn(),
        ])
        return self._obs(), {}

    def step(self, action):
        action = np.asarray(action, dtype=float)
        action = np.clip(action, -1.0, 1.0)
        # Apply tension to bend the joints (very simple dynamics)
        # +action on cable 0 -> positive bend, -action on cable 1 -> positive bend
        delta_bend = (action[0] - action[1]) * 0.01
        # Distribute the bend tip-first
        per_unit = self.arm.nominal_bend_per_unit
        target_theta_c = np.clip(
            np.sum(self._phi) + delta_bend, 0, self.arm.max_total_bend
        )
        # Compute target per-unit phi distribution (tip-first)
        self._phi = _tip_first_distribution(target_theta_c, self.config.n_units, per_unit)
        # Simple velocity dynamics
        self._phi_dot = (self._phi - getattr(self, "_prev_phi", self._phi)) / self.config.dt
        self._prev_phi = self._phi.copy()
        # Compute observation and reward
        obs = self._obs()
        # Tip pose via FK
        from .kinematics import forward_kinematics_2cable
        _, _, points, _ = forward_kinematics_2cable(self.arm, self._phi)
        tip_pos = points[-1, :2]
        distance = float(np.linalg.norm(tip_pos - self._target_pos))
        reward = -distance
        if distance < 0.005:
            reward += 10.0
        # Step penalty
        reward -= 0.01
        self._step_count += 1
        done = self._step_count >= self.config.max_episode_steps or distance < 0.003
        info = {
            "distance": distance,
            "tip_pos": tip_pos.tolist(),
            "target_pos": self._target_pos.tolist(),
        }
        return obs, reward, done, False, info

    def _obs(self):
        n = self.config.n_units
        target_offset = self._target_pos - np.array([self.arm.total_length, 0.0])
        return np.concatenate([
            self._phi,
            self._phi_dot,
            np.zeros(self.n_cables),  # placeholder for cable tensions
            target_offset,
        ]).astype(np.float32)


def _tip_first_distribution(theta_c: float, n_units: int, nominal_per_unit: float) -> np.ndarray:
    phi = np.zeros(n_units)
    remaining = theta_c
    for i in range(n_units - 1, -1, -1):
        take = min(nominal_per_unit, remaining)
        phi[i] = take
        remaining -= take
        if remaining <= 1e-12:
            break
    return phi


class _Box:
    """Minimal gymnasium.spaces.Box replacement for environments without gym."""

    def __init__(self, low, high, shape, dtype) -> None:
        self.low = low
        self.high = high
        self.shape = shape
        self.dtype = dtype


__all__ = [
    "VariableUnitGeometry",
    "VariableArmGeometry",
    "RLEnvConfig",
    "SpiralArmEnv",
    "build_variable_b_arm",
    "export_arm_stl",
    "export_variable_arm_xml",
]