# OpenSpiRobs Innovations

This document covers the theoretical extensions added on top of the
original SpiRobs toolkit (`spiral_robot/spiral.py`, `spiral_robot/design.py`).

| # | Innovation | Module | Key Function |
|---|---|---|---|
| 1 | Variable-pitch `b(s)` generalized spiral | `variable_spiral.py` | `sample_arc_length_spiral`, `sample_generalized_spiral` |
| 2 | Generalized spiral families (is the log spiral optimal?) | `spiral_family.py` | `family_by_name`, `family_landscape`, `compare_families` |
| 4 | Complete inverse kinematics (cable → shape) | `tendon_statics.py`, `tendon_statics_3d.py`, `kinematics.py` | `inverse_kinematics_elastic`, `tendon_equilibrium` (2 cables), `inverse_kinematics_elastic_3d`, `tendon_equilibrium_3d` (3 cables); geometric: `inverse_kinematics_2cable`, `inverse_kinematics_3cable` |
| 6 | Capstan friction distributed-parameter model | `mechanics.py` | `solve_capstan_tension`, `required_mu_for_tension_ratio` |
| 7 | Contact-state curvature correction | `mechanics.py` | `contact_curvature_correction` |
| 7b | SpiRob grip on a cylinder (hinge moment balance, friction) | `arm_grasp.py`, `arm_friction.py` | `wrap_equilibrium`, `free_object_equilibrium`, `wrap_with_friction`, `settle`, `load_path` |

The original API (`sample_spiral`, `log_spiral_r`, `forward_design`,
`inverse_design`) is preserved unchanged.  All new functions live in
the `spiral_robot` package and are exported from the top level.

Run the test suite to verify the implementation:

```bash
cd design-tool
python -m pytest tests/ -q
```

Expected output: 223 passed, 7 skipped (the 7 are GUI tests that need
PySide6; the MuJoCo tests in `test_tendon_statics.py` skip without
`mujoco`, and so do those in `test_tendon_statics_3d.py` and `test_arm_grasp.py`).

---

## Curvature of a variable-pitch spiral

**The exact formula.** For a polar curve `r(θ)` the curvature is

```
κ = (r² + 2r'² − r·r'') / (r² + r'²)^{3/2}
```

Writing the pitch as `b = r'/r` (so `dr/dθ = b·r`) this becomes

```
κ = (1 + b² − db/dθ) / (r·(1 + b²)^{3/2})
```

For a **constant** pitch `db/dθ = 0` and this reduces to the paper's
`κ = 1/(r·√(1+b²))`.  For a **varying** pitch the derivative term
does not vanish and must be kept.

The `db/dθ` term is what the shorthand `κ = sin(ψ)/r` silently drops:
that identity holds only when the polar tangent angle `ψ` is
constant, i.e. only for the log spiral.  Dropping it misreports the
curvature of a variable-pitch arm by tens of percent (up to ~80% for
a steep pitch taper), and that error then propagates into the capstan
tension model (#6) and the contact-state corrector (#7), both of which
consume `spiral.kappa`.

`variable_spiral.py` and `optimal_design.py` now use the exact
formula.  Where the pitch is given as `b(s)` rather than `b(θ)`, the
derivative is converted with `ds/dθ = r·√(1+b²)`:

```
db/dθ = (db/ds)·r·√(1+b²)
```

**Verification.** `tests/test_curvature.py` checks the reported
curvature against a 4th-order finite-difference curvature computed
from the sampled Cartesian curve — an independent code path that does
not assume either formula.  Constant-pitch profiles reproduce the
paper's closed form to 1e-12; varying-pitch profiles match finite
differences to ~1e-6.

---

## Innovation #1 — Variable-pitch `b(s)` generalized spiral

**What it is.** The original log spiral `r(θ) = a·e^{bθ}` has a single
constant pitch `b`.  This constrains every unit of the arm to have the
same polar tangent angle, which couples load capacity (favored by large
`b`) to dexterity (favored by small `b`).  We relax this by allowing
`b` to vary along the curve.

**Two parameterizations are supported:**

* `b(θ)` — pitch as a function of the polar angle.  Use
  `sample_generalized_spiral(a, b_of_theta, theta_start, theta_end, dtheta)`.
  Direct integration in the original polar form:
  `r(θ) = a · exp(∫ b(τ) dτ)`, `ds/dθ = r·√(1 + b²)`.
  Trapezoidal-rule accuracy in `log r` is O(dθ²).

* `b(s)` — pitch as a function of arc length.  Use
  `sample_arc_length_spiral(b_of_s, r0, theta0, s_max, ds)`.  This is
  the engineering-friendly form: you specify the desired `b` at the root
  and tip and the integrator solves the coupled ODE
  `dr/ds = b/√(1+b²)`, `dθ/ds = 1/(r·√(1+b²))` with `scipy.integrate.solve_ivp`.

**Convenience constructors for common profiles:**

```python
from spiral_robot import linear_b_of_s_with_length, clamped_b_of_s

# Linear profile from b=0.30 at the root to b=0.10 at the tip
b_fn = linear_b_of_s_with_length(b_root=0.30, b_tip=0.10, total_length=0.10)

# Clamped to [b_min, b_max] (robust against bad user input)
b_fn = clamped_b_of_s(b_root=0.30, b_tip=0.10, total_length=0.10)
```

**Key properties computed at every grid point:** polar angle `θ`, arc
length `s`, radius `r`, Cartesian `(x, y)`, local pitch `b`, local
curvature `κ`, polar tangent angle `ψ`.

**Backward compatibility.** For constant `b`, the output exactly
matches `sample_spiral(a, b, …)` (verified to within 1e-14 relative
error in the test suite).

**Use cases.**

* Decoupling load capacity from dexterity: large `b` at the root for
  stiffness, small `b` at the tip for fine contact.
* Non-uniform discretization: small `b` regions can be sampled more
  finely, large `b` regions more coarsely, with `dθ` adapted to the
  local curvature.

---

## Innovation #2 — Generalized spiral families

**What it is.** The paper's curve is the logarithmic spiral
`r = a·e^{bθ}`.  A natural question is whether that family is actually
the right one for a cable-driven spiral arm, or whether another
classical spiral dominates it.  This module answers that by putting
the candidate families on equal footing.

**Families implemented.**  All are written in the common form
`r(θ) = a·f(θ; shape)`, so one scale factor `a` controls the size and
every family can be normalized to a common arc length — which is the
only way the comparison is fair, since a bigger curve is trivially
better at everything.

| Family | Form | Shape parameter |
|---|---|---|
| logarithmic | `r = a·e^{bθ}` | `b` |
| archimedean | `r = a·(1 + c·θ)` | `c` |
| fermat | `r = a·√θ`  (`r² = a²θ`) | — |
| lituus | `r = a/θ`  (hyperbolic) | — |
| algebraic | `r = a·θ^k` | `k` |

**Closed-form geometry.**  With `f`, `f'`, `f''` known per family:

```
ds/dθ   = a·√(f² + f'²)
κ       = (f² + 2f'² − f·f'') / (a·(f² + f'²)^{3/2})
ψ       = atan2(f, f')
```

The curvature reduces to the paper's `1/(r√(1+b²))` for the log
spiral, which is what makes the comparison trustworthy.

**Reuse of the existing machinery.**  The pitch of any family is
`b_eff(θ) = f'(θ)/f(θ)`, so every family can be fed to the existing
`sample_generalized_spiral` integrator.  The module therefore
cross-validates two independent code paths — the closed-form family
geometry and the generic `b(θ)` integrator — and the test suite
requires them to agree (`tests/test_spiral_family.py`).  For the log
spiral they agree to 1e-12; for the other families to ~5e-5, which is
the generic integrator's own discretization error.

**Usage:**

```python
from spiral_robot import (
    family_by_name, family_metrics, compare_families,
    family_landscape, pareto_front,
)

# One family at a prescribed arc length.
fam = family_by_name("logarithmic", 0.5)
met = family_metrics(fam, theta_start=0.0, theta_end=4*math.pi,
                     total_length=0.10)
print(met.area_enclosed, met.fill_ratio, met.min_bend_radius)

# Compare several families at the SAME arc length.
rows = compare_families(
    [("logarithmic", 0.2), ("logarithmic", 0.8), ("archimedean", 0.6),
     ("fermat", 0.0), ("lituus", 0.0), ("algebraic", 1.0)],
    theta_start=0.05, theta_end=4*math.pi, total_length=0.10,
)

# Pareto front: most enclosed area at the smallest peak curvature
# (i.e. the gentlest minimum bend radius).
front = pareto_front(rows, [("area_enclosed", True), ("kappa_max", False)])
```

**Metrics.**  `family_metrics` reports, at a fixed arc length:
`r_min`, `r_max`, `radial_growth`, `area_enclosed` (the geometrically
enclosed region, reusing the exact region integrals from
`workspace.py`), `fill_ratio`, `kappa_min`/`kappa_max`/`kappa_mean`,
`min_bend_radius`, and `turns`.

**The landscape.**  `family_landscape` sweeps the shape parameter of
every family at a common arc length and returns one row per
(family, shape) pair — the "performance landscape" of this innovation,
ready to be plotted or reduced to a Pareto front.

**Use cases.**

* Answering "is the log spiral optimal?" with numbers rather than
  assertion.
* Choosing a curve family for a design whose objective is enclosed
  area, minimum bend radius, or compactness, rather than self-
  similarity per se.
* Providing alternative pitch profiles for the `b(s)` machinery of
  innovation #1: each family's `b_eff(θ)` is a valid variable-pitch
  profile.

---

## Innovation #4 — Complete inverse kinematics

**What it is.** The original toolkit provides only the *geometric*
forward map: `(a, b, q₀) → shape`.  It does not provide:

* The cable-length → shape map (inverse kinematics, IK).
* The cable-velocity → joint-velocity map (Jacobian).
* A forward map from joint angles to end-effector pose.

This module fills those gaps for the discretized, log-spiral arm
with either 2 cables (planar, 1 DOF bend) or 3 cables (3-D, 2 DOF bend).

There are two models.  `tendon_statics.py` (2 cables, hinges) and
`tendon_statics_3d.py` (3 cables, ball joints) compute the shape from the
statics of the chain and are the ones to use.  `kinematics.py` is the
original geometric model (one cable offset, tip-first bending); it stays
for the modules that call it (`controller.py`, `workspace.py`).

### Elastic statics (`tendon_statics.py`)

**Model.** The arm is what the design tool exports to MuJoCo: rigid
units, unit 0 the largest at the root, joined by hinges with springs
`k_j` (the export scales `k_j ∝ s_j²` with the unit size `s_j`) and
stops at `±Δθ`.  Each cable passes an entry and an exit hole in every
unit, and the holes scale with the unit.  At hinge `j` the gap segment
runs from the exit hole `A` of unit `j` to the entry hole `B` of unit
`j+1`, so its length `g_j(φ_j) = |R(φ_j)B − A|` depends on that hinge
alone, and the cable's moment arm is `r_j(φ_j) = −dg_j/dφ_j`.  Without
hole friction, gravity or contact, equilibrium splits into one equation
per hinge:

```
k_j (φ_j − φ_rest) = Σ_c T_c r_cj(φ_j),   φ_j within its stops
```

Each is solved for its global energy minimum, so the bend distribution
comes out of the stiffness and the hole geometry.  On the default arm the
moment arm is 34.1 mm at the root and 4.5 mm at the tip when straight;
a light pull bends each hinge in proportion to `1/s_j`, so the tip
bends first without any rule saying so.  The moment arm falls to zero at
the 30° stop, where the closed faces put both holes on a line through the
hinge, so the cable alone never closes a joint fully (60 N still leaves
the tip hinge at 29.5°).

**IK.** For given cable lengths the arm takes the shape of least elastic
energy with `l_c(φ) ≤ L_c` (a cable can go slack but not stretch).  The
tensions are the Lagrange multipliers; `inverse_kinematics_elastic`
solves the dual by projected Newton and returns the shape and both
tensions, with a slack cable at 0 N.

```python
from spiral_robot import TendonArm, tendon_equilibrium, inverse_kinematics_elastic

arm = TendonArm.from_mujoco("robot.xml")      # or TendonArm.self_similar(...)
st = tendon_equilibrium(arm, [10.0, 0.0])     # N on cable 0 and cable 1
# st.phi, st.points (base, hinges, tip), st.cable_lengths, st.moment_arms
ik = inverse_kinematics_elastic(arm, st.cable_lengths)
# ik.tensions -> [10, 0], ik.phi, ik.points, ik.taut, ik.reachable
```

Angles follow the paper's order (root first) and `φ > 0` closes the +y
side.  The design tool's hinges turn about +x, so `φ = −qpos`;
`arm.from_mujoco_qpos` and `arm.to_mujoco_qpos` convert.

**Validation against MuJoCo** (`python check_tendon_statics_mujoco.py`,
fixture `tests/fixtures/spirob_default_2cable.xml` = the design tool's
default arm, 24 units, stiffness 5 N·m/rad, meshes replaced by their
inertials, no contacts, frictionless tendons).  MuJoCo starts straight,
the tendon motors pull, and the arm settles (max |qvel| < 1e-10 rad/s):

| T1, T2 (N) | total bend | max hinge error | IK from MuJoCo lengths | tip-first rule, same total bend: tip miss | `d` that gives the bend |
|---|---|---|---|---|---|
| 1, 0 | 29.9° | 4e-10° | 1.000000, 0 N | 42 mm | 10.30 mm |
| 3, 0 | 90.1° | 1e-9° | 3.000000, 0 N | 112 mm | 10.29 mm |
| 10, 0 | 289.6° | 2e-10° | 10.000000, 0 N | 191 mm | 10.46 mm |
| 20, 0 | 454.9° | 1e-11° | 20.000000, 0 N | 169 mm | 11.57 mm |
| 30, 0 | 540.2° | 9e-11° | 30.000000, 0 N | 132 mm | 12.51 mm |
| 60, 0 | 638.7° | 2e-13° | 60.000000, 0 N | 60 mm | 13.79 mm |
| 20, 5 | 388.3° | 8e-11° | 20.000000, 5.000000 N | 185 mm | 11.06 mm |
| 30, 15 | 390.7° | 1e-11° | 30.000000, 15.000000 N | 184 mm | 11.16 mm |
| 5, 25 | −454.0° | 5e-12° | 5.000000, 25.000000 N | 170 mm | 11.64 mm |

The cable lengths, their Jacobian and the hinge positions agree with
MuJoCo to about 1e-15 m on 200 random poses.  Agreement to rounding is
expected, because MuJoCo's model of the export makes the same
assumptions (rigid units, hinge springs, straight cable segments between
sites, no hole friction); the check confirms the geometry and the
solver, not the physics of a printed arm.  The last two columns are the
old geometric model on the same states: even when it is given the true
total bend, the tip-first shape puts the tip 42–191 mm away, and the
single offset `d` that would reproduce the bend drifts from 10.3 to
13.8 mm with tension (the holes themselves run from 36.4 mm at the root
to 4.4 mm at the tip).

**Not covered.** Hole friction is not modelled inside the solver, but
`tendon_equilibrium` accepts a tension per gap, so a capstan profile can
be passed in; MuJoCo cannot check it, because its tendon `frictionloss`
is a soft constraint and the arm still creeps to the frictionless
equilibrium (1 N of frictionloss at 3 N of tension: same end state within
2e-7° after 10 s).  Gravity and contact are not covered here (contact:
see #7b, `arm_grasp.py`).

### Elastic statics with 3 cables (`tendon_statics_3d.py`)

The 3-cable export has ball joints instead of hinges: an isotropic spring
`k_j` (MuJoCo's ball spring torque is `−k θ` for the rotation vector `θ`,
checked) and a cone limit `|θ_j| ≤ Δθ` on the total rotation angle.  Each
gap still depends on one joint only, so the equilibrium splits into one
3-D torque balance per joint, `k_j θ_j + Σ_c T_c (p_c × n_c) = 0`, with
`p = R(θ)B` and `n` the unit vector along the gap.  Each joint is solved for
its global energy minimum inside the cone (grid, then Newton, and Newton
on the KKT system where the cone binds).  The IK is the same dual problem
as in 2-D, with three tensions.

```python
from spiral_robot import TendonArm3D, tendon_equilibrium_3d, inverse_kinematics_elastic_3d

arm = TendonArm3D.from_mujoco("robot_3cable.xml")    # or TendonArm3D.self_similar(...)
st = tendon_equilibrium_3d(arm, [10.0, 4.0, 0.0])    # st.theta: (J, 3) rotation vectors
ik = inverse_kinematics_elastic_3d(arm, st.cable_lengths)   # ik.tensions -> [10, 4, 0]
```

**Against MuJoCo** (`python check_tendon_statics_3d_mujoco.py`; fixture
`tests/fixtures/spirob_default_3cable.xml`: the default design exported by
the upstream `xml_generator` with 3 cables and ball joints, see
`tests/fixtures/export_3cable.py`):

| T1, T2, T3 (N) | total bend | joint error | IK tensions from MuJoCo lengths (N) | tip-first rule, same total bend: tip miss |
|---|---|---|---|---|
| 1, 0, 0 | 29.9° | 4e-10° | 1.0000, 0, 0 | 42 mm |
| 10, 0, 0 | 289.6° | 2e-10° | 10.0000, 0, 0 | 191 mm |
| 30, 0, 0 | 540.2° | 9e-11° | 30.0000, 0, 0 | 132 mm |
| 0, 0, 10 | 289.6° | 2e-10° | 0, 0, 10.0000 | 191 mm |
| 3, 2, 0 | 79.7° | 9e-10° | 3.0000, 2.0000, 0 | 101 mm |
| 10, 4, 0 | 261.3° | 1e-9° | 10.0000, 4.0000, 0 | 188 mm |
| 8, 3, 1 | 190.3° | 7e-10° | 8.0000, 3.0000, 1.0000 | 174 mm |

One cable alone gives exactly the 2-cable result (the hinge model with the
same holes).  When two cables pull, the bend lies between their holes and
some joints reach the cone limit before the moment arms vanish: 1, 2 and
7 joints for 20/5/0, 10/20/3 and 20/20/0 N.  MuJoCo's joint limits are
soft (20 ms time constant), so there its joints overshoot the cone, to
30.5°, 31.7° and 41.7°, and the shape differs from the model by up to
10° per joint and 10.6 mm at the tip.  With stiff limits (0.05 ms) the
overshoot falls to 0.03° and the difference to 0.02° and 0.01 mm.

The design tool in this repository (`xml_generator.py`, not yet synced
with upstream) writes ball joints without a limit; upstream added the
±Δθ cone in commit 19beef6, which is what the fixture has.
`TendonArm3D` takes the limit from the model either way.

### Geometric model (`kinematics.py`)

Unit order: index 0 is the root (the largest unit) and index N−1 the
tip, as in the paper (Eq. 5: the root at `q₀`, the tip at the small end)
and in the design tool's export.  Until this was fixed, index 0 was the
smallest unit, so the arm grew toward its free end; tip positions and
the workspace (#5) were computed for that reversed arm.  On the design
tool's default design (24 units, 464 mm) the corrected workspace has an
area of 473 cm² instead of 1179 cm², an inscribed diameter of 146 mm
instead of 269 mm, and its tip locus no longer crosses itself (it had 5
crossings).

**Conceptual model.** The arm is a chain of `N` rigid units connected
by virtual joints.  Each unit `i` has a bend angle `φᵢ` that can range
from 0 (straight) to `Δθ` (the nominal per-unit bend of the log spiral).
The total bend `θ_c = Σ φᵢ`.  A cable on the convex side of the arm at
perpendicular distance `d` from the neutral axis has length
`l = L₀ + d · θ_c`.  For 2 cables on opposite sides:
`l_top = L₀ + d·θ_c`, `l_bottom = L₀ − d·θ_c`.

**Tip-first bending model.** During packing, the tip unit bends first,
then the next, propagating toward the root; each unit is filled to its
limit before the next one moves (`tip_first_bend_distribution`).  The
statics above show that every hinge bends at once, so this is an
approximation (see the table).

**2-cable IK (planar):**

```python
from spiral_robot import ArmGeometry, inverse_kinematics_2cable

arm = ArmGeometry(n_units=12, a=0.005, b=0.22,
                  dtheta=math.pi/6, cable_offset=0.0025)
l0 = arm.total_length
ik = inverse_kinematics_2cable(arm, l_top=l0 + 0.005, l_bottom=l0 - 0.005)
# ik.phi          : per-unit bend angles (length N)
# ik.theta_c      : total bend (rad)
# ik.points       : (N+1, 2) end-of-unit positions
# ik.tangents     : (N+1,) tangent angles
# ik.cable_lengths: (2,) recovered cable lengths
# ik.reachable    : bool
# ik.notes        : diagnostic string
```

The total bend is recovered exactly:
`θ_c = (l_top − l_bottom) / (2d)`.  Round-trip error vs. forward
kinematics is below 1e-12.

**3-cable IK (3-D):** Three cables at 0°, 120°, 240° around the
backbone.  Given three cable lengths, recover both the total bend
`θ_c` and the in-plane bend direction `α`:

```python
from spiral_robot import inverse_kinematics_3cable
ik = inverse_kinematics_3cable(arm, np.array([l0 + 0.001, l0, l0 - 0.001]))
# ik.theta_c : total bend
# ik.alpha   : in-plane direction
```

**Jacobians (velocity kinematics):**

```python
J2 = jacobian_2cable(arm, phi)  # shape (2, N)
J3 = jacobian_3cable(arm, phi, alpha)  # shape (3, N)
```

For 2 cables, the Jacobian has rank 1 (only 1 DOF in the plane), so it
is singular — this is expected and is the reason 3-cable configurations
are needed for full 3-D control.

**Use cases.**

* Closed-loop shape control: read cable lengths from encoders,
  reconstruct the shape via IK, compare to a target.
* Trajectory planning: generate a sequence of cable-length commands
  that produces a desired sequence of shapes (via the FK map).
* Workspace analysis: sweep `θ_c` over `[0, max_total_bend]` to
  characterize the reachable set of the arm.

---

## Innovation #6 — Capstan friction distributed-parameter model

**What it is.** The original paper analyzes cable friction only for the
discrete unit-by-unit case.  This module provides a continuous,
distributed-parameter model that lets you predict tension at any
point along the arm, design the friction coefficient to achieve a
desired tip tension, and explain the non-uniform deformation seen
under uniform cable pull.

**Equation.**  The capstan equation
`dT/ds = −μ(s) · T(s) · κ_b(s)` is integrated numerically along the
backbone.  The cable at offset `d` is a parallel (offset) curve: its own
curvature is `κ_c = κ_b / (1 − d·κ_b)` but its length element is
`(1 − d·κ_b) ds`, so `κ_c ds_c = κ_b ds` and the wrap angle is the
backbone's turning angle for any `d` (the sum of the joint angles on a
discrete arm, as in `capstan_discrete`).  `kappa_c` is still reported
(first-order form here, exact form via `solve_capstan_tension_exact`),
but it does not enter the friction.  Earlier versions integrated `κ_c`
over the backbone length, which overstated the wrap by `1 + d·κ_b`.

**Forward solve (root tension → tip tension):**

```python
from spiral_robot import solve_capstan_tension
import numpy as np

s = np.linspace(0, 0.10, 1000)         # arc-length grid (m)
kappa = np.linspace(0, 50, 1000)       # backbone curvature
res = solve_capstan_tension(
    root_tension=10.0,                 # N at the motor
    s_grid=s,
    kappa_b=kappa,
    mu_const=0.1,                      # cable-body friction
    cable_offset=0.002,                # m, perpendicular distance
)
print(res.tip_tension, res.efficiency)
# res.s, res.tension, res.cumulative_wrap, res.kappa_c are arrays
```

**Inverse solve (target tip tension → required μ):**

```python
from spiral_robot import required_mu_for_tension_ratio
mu = required_mu_for_tension_ratio(s, kappa, tension_ratio=0.5)
# mu such that solve_capstan_tension(...) gives T(L)/T(0) = 0.5
```

**Discrete form for the unit-by-unit case:**

```python
from spiral_robot import capstan_discrete
T = capstan_discrete(root_tension=10.0,
                     bend_angles_rad=np.array([0.1, 0.2, 0.3]),
                     mu=0.1)
# T[0] is the root tension, T[i+1] is the tension at the exit of unit i.
```

**Cable path length** (independent of capstan, useful for IK):

```python
from spiral_robot import compute_cable_path_length
res = compute_cable_path_length(s, kappa, cable_offset=0.002)
# res.cable_length, res.elongation, res.total_wrap_angle
```

**Use cases.**

* **Motor sizing.** Pick `T(0)` large enough that `T(L)` exceeds the
  required contact force, accounting for friction loss.
* **Co-design of cable routing.** For a given arm shape, find the
  minimum-friction cable sheathing that still achieves the target
  tip tension.
* **Explaining non-uniform deformation.** Even with a constant
  motor pull, the tension attenuates from root to tip; this means the
  bend in the tip unit is "delayed" relative to the root.  The model
  quantifies this delay.

---

## Innovation #7 — Contact-state curvature correction

**What it is.** The original paper proves that the *fully packed* state
is a log spiral with linearly varying curvature.  It does not model the
*contact* state — what happens when the arm is constrained to follow
an object's contour.

This module solves a constrained optimization that finds the modified
curvature field `κ(s) = κ₀(s) + Δκ(s)` and the contact pressure
distribution `p(s)` such that:

1. The integrated arm path matches the object contour in the contact
   region.
2. Outside the contact region, `κ(s) → κ₀(s)` smoothly.
3. `p(s) ≥ 0` everywhere (no-penetration).
4. The total force and moment are consistent with the applied load.

**Usage:**

```python
from spiral_robot import (
    sample_generalized_spiral, contact_curvature_correction
)
import math

spiral = sample_generalized_spiral(a=0.005, b=0.22,
                                   theta_start=0.0,
                                   theta_end=4*math.pi,
                                   dtheta=math.pi/6)
res = contact_curvature_correction(
    kappa_unperturbed=np.array(spiral.kappa),
    s_grid=np.array(spiral.s),
    object_shape="circle",        # "circle" | "line" | "sine"
    object_radius=0.05,           # m
    object_length=0.10,          # arc length of the object
    contact_arc_length=spiral.s[-1] / 2.0,  # half the arm contacts
    regularize_weight=1e-4,       # smoothness penalty
    max_iters=200,
)
# res.kappa_corrected : the modified curvature field
# res.actual_x, res.actual_y : the arm path under correction
# res.pressure        : contact pressure distribution
# res.total_force, res.total_moment : integrated loads
# res.fit_error       : RMS path error in the contact region
# res.converged       : whether L-BFGS-B converged
```

**Object shapes supported:**

* `circle` — arc of a circle of radius `object_radius` subtending
  `object_length / object_radius` radians.  This is the geometrically
  most natural case for wrapping.
* `line` — straight line of length `object_length` (degenerate; the
  model has limited ability to "unwind" the spiral, but the algorithm
  still runs and reports a valid result).
* `sine` — sinusoidal contour of wavelength `object_length` and
  amplitude `object_radius`.

**Limitations.**

* The model is local: `Δκ(s)` is parameterized over the grid and
  optimized by L-BFGS-B.  There is no guarantee of a global optimum.
* The contact region's start and length are user-specified, not
  detected automatically.  Future work: automatic detection from
  sensor feedback.
* The line case is geometrically degenerate; the optimizer may find
  a local minimum that does not match the line.  The circle and sine
  cases work well.

**Use cases.**

* **Grasp planning.** Given a target object, compute the contact
  pressure distribution and the modified arm shape.  Use the
  computed force/moment to decide whether the arm can hold the
  object against the expected external load.
* **Stability analysis.** The modified curvature field is the
  *actual* state of the arm during grasping; the original log
  spiral is only the unperturbed reference.  The difference between
  the two is a measure of how "hard" the arm is pressing.

---

### SpiRob grip (`arm_grasp.py`)

The closed forms in `contact_stability.py` are belt (capstan) relations:
`T_root` is the tension of a rope wrapped on the object and `μ` its
friction on the object.  A SpiRob's cable never touches the object, so
neither is the cable tension or the cable–hole friction.  What presses a
unit on the object is the torque surplus of the hinges proximal to it,
`τ_j = Σ_c T_c r_cj(φ_j) − k_j(φ_j − φ_rest)` (moment arms from
`tendon_statics.py`), and the contact forces beyond hinge `j` must balance
it:

```
τ_j + τ_stop,j + Σ_{contacts k on units > j} (p_k − h_j) × F_k = 0
```

`wrap_equilibrium(arm, tensions, center, radius)` wraps the arm on a fixed
circle without friction: it minimises the elastic and cable energy under
non-penetration of every unit outline (read from the MuJoCo meshes) while
the tension rises from zero, and returns the shape and the normal force on
every unit (the Lagrange multipliers; the KKT conditions are the balance
above).  `free_object_equilibrium` then lets the object move, still
without friction, and reports whether an equilibrium exists near the wrap.

**Against MuJoCo** (`python check_arm_grasp_mujoco.py`; the default arm,
cylinder 2 mm beside a unit, MuJoCo contacts stiffened to a 0.2 ms time
constant):

| object | cable | units in contact | total normal force, model / MuJoCo | max hinge error |
|---|---|---|---|---|
| R 30 mm beside unit 9 | 20 N | 9, 10, 22, 23 | 6.84 / 6.85 N | 0.041° |
| R 15 mm beside unit 12 | 40 N | 13, 14, 23 | 28.29 / 28.27 N | 0.065° |
| R 25 mm beside unit 10 | 20 N | 11, 23 | 7.75 / 7.75 N | 0.004° |
| R 30 mm beside unit 5 | 40 N | 5, 6, 18, 19 | 20.24 / 20.23 N | 0.004° |

Per unit the forces agree to 0.04 N.  The force sits on two to four
units: the one beside the object and the tip units that coil back onto
it.  With the 1 ms contact time constant used in the suction study the
units sink 0.3–1.1 mm into the object, the per-unit forces shift by up
to 0.65 N, and in one case (R 15 mm, 40 N) a further unit touches and
carries 2.0 N; the totals still agree to 3 %.

**Releasing the object.**  In all four wraps the arm pushes the object
with a net 3.8–11.6 N, so without friction there is no equilibrium near
the wrap; the object slides along the arm toward the tip.  Followed
quasi-statically (`arm_friction.settle` with μ = 0) it slides 16–29 cm
into the coil and comes to rest there, caged by the inner turns.  MuJoCo
with the object's translation overdamped (50 N·s/m) ends at the same
place, within 0.0–1.4 mm; undamped MuJoCo throws the object out in three
of the four wraps.  So without friction, losing the object is a matter of
its momentum, not of a missing resting place (`check_arm_friction_mujoco.py`,
part D).

### SpiRob grip with friction (`arm_friction.py`)

With friction the grip depends on the path, so `arm_friction.py` follows
it in small quasi-static steps.  Every step minimises the arm's elastic
and cable energy, minus the work of the load, plus a stiff normal penalty
(10⁶ N/m) for every unit outline against the cylinder, plus Coulomb
friction with a stick stiffness (10⁶ N/m) and memory: the slip of the
object over each unit is linearised over the step, and its friction
force is carried from step to step and capped at μN.  The normal forces in
the friction term are lagged and iterated to agreement.  Steps are capped
at 0.2 mm of object travel and 0.01 rad per hinge, so when the object has
no equilibrium nearby it slides along a pseudo-time path until it jams
again or leaves.  `wrap_with_friction` curls the arm onto a held object,
`settle` releases it or holds a load, `load_path` raises a load in steps.

```python
from spiral_robot import FrictionParams, wrap_with_friction, settle, load_path

prm = FrictionParams(mu=0.5)
st = wrap_with_friction(arm, [20.0, 0.0], center, radius, prm)          # object held
rel = settle(arm, st, [20.0, 0.0], [0.0, 0.0], radius, prm, escape_distance=0.6)  # release
lp = load_path(arm, rel.state, [20.0, 0.0], [0.25 * k for k in range(1, 81)], (0, 1), radius, prm)
# lp.held_up_to: last load held (N); lp.displacement, lp.states
```

**Against MuJoCo** (`python check_arm_friction_mujoco.py --jobs 8`; the
four wraps, MuJoCo contacts 0.2 ms, timestep 0.05 ms).  In MuJoCo the arm
curls onto the held object, the object is released and settles for 3 s,
mostly by sliding 13–29 cm into the coil, where it jams; a load then rises
in 0.25 N steps held 2 s each until the object leaves.  The model starts
from MuJoCo's jammed state (angles, object position, per-unit normal and
friction forces) and raises the same load:

| object | cable | last load held, μ 0.5: +y / +x / −x, model (MuJoCo) | displacement at 1 N, +y, model / MuJoCo | model with μ = 0 from the same state, +y / +x / −x |
|---|---|---|---|---|
| R 30 mm beside unit 9 | 20 N | 3.75 (3.75) / 4.00 (4.00) / 3.25 (3.25) N | 16.5 / 16.5 mm | 0 / 4.00 / 0 N |
| R 15 mm beside unit 12 | 40 N | 11.75 (11.75) / 11.75 (11.75) / 11.50 (11.75) N | 5.8 / 5.8 mm | 11.75 / 11.75 / 11.50 N |
| R 25 mm beside unit 10 | 20 N | 4.00 (4.00) / 4.25 (4.25) / 3.75 (3.75) N | 16.8 / 16.8 mm | 4.00 / 4.25 / 0 N |
| R 30 mm beside unit 5 | 40 N | 11.00 (11.00) / 11.50 (11.50) / 9.50 (9.50) N | 3.6 / 3.6 mm | 0 / 11.25 / 0 N |

Friction and rolling (pull +y, last load held, model / MuJoCo):

| object | μ 0.2 | μ 1.0 | rotation locked, μ 0.5 | rotation locked, μ 1.0 |
|---|---|---|---|---|
| R 30 mm beside unit 9 | 3.75 / 3.75 | 3.75 / 3.75 | expelled after release (MuJoCo) | expelled (MuJoCo) |
| R 15 mm beside unit 12 | 11.50 / 11.75 | 11.75 / 11.75 | ≥ 20 / ≥ 20 | ≥ 20 / ≥ 20 |
| R 25 mm beside unit 10 | 4.00 / 4.00 | 4.00 / 4.00 | 7.25 / 7.25 | 15.00 / 14.00 |
| R 30 mm beside unit 5 | expelled (MuJoCo) | 11.00 / 11.00 | 12.75 / 12.75 | 18.00 / 17.75 |

With the object free to turn, all 23 comparisons agree within one load
step (21 identical).  With its rotation locked (MuJoCo: a 10⁶ N·m·s/rad
damper on its hinge; 10³ still let it turn 0.75° and changed the result),
5 of 6 agree within one step and one differs by 1 N (7 %).  MuJoCo itself
gives 13.5–14.0 N for that case depending on how long each load step is
held or ramped; the model gives 15.0 N for every step size and contact
stiffness tried.

What it shows:

* The size of μ hardly matters, because the object rolls.  With its
  rotation free the last load held is the same for μ = 0.2, 0.5 and 1.0
  (at most one step apart): the object turns along the units instead of
  sliding on them.  Locking its rotation lets friction work: beside unit 10
  the hold rises from 4 N to 7.25 N (μ 0.5) and 15 N (μ 1.0), beside unit 5
  from 11 N to 12.75 N and 18 N, beside unit 12 from 11.75 N to more than
  20 N.
* Friction is needed in about half the cases: from the same jammed state
  the model with μ = 0 holds 7 of the 12 (wrap, direction) cases, 6 at the
  same load and one a step lower (the coil cages the object), and none of
  the other 5.  In the one of those 5 that was also run at μ = 0.2 (beside
  unit 9, +y), 0.2 holds as much as 1.0.
* The escape loads, 3.25–4.25 N at 20 N of cable tension and 9.5–11.75 N
  at 40 N, sit near the arm's net push on the fixed object (3.8–11.6 N)
  and far below the belt formula `T(1 − e^{−2πμ})` with the cable tension
  (14–40 N).
* Long before it escapes the object follows the load (10 mm at 0.3–2.1 N),
  because the coil is soft.

Model only (the model wraps, releases and loads, μ 0.5): the object jams
1–9 mm from where it jams in MuJoCo, and the model agrees with MuJoCo on
whether it stays after the release in 17 of 20 settings (it keeps it in
three where MuJoCo throws it out).  The loads held agree within one step
in 5 of 12 cases.  The model holds 3.5 N where MuJoCo holds 9.5 N (beside
unit 5, −x) and nothing where MuJoCo holds 3.25 N (beside unit 9, −x), both
cases that need friction, and 1 N more than MuJoCo in all three directions
beside unit 12, where the jam lies 1 mm from MuJoCo's.  The arm's shape and
friction state after a slide depend on the slide's dynamics, which the
quasi-static slide does not reproduce; starting from a known jammed state
(a measured one, or MuJoCo's) is the reliable use.

**Not covered.**  One cylinder in the bending plane, a 2-cable planar arm,
no gravity on the object, no rolling resistance, hole friction of the
cables not included (`tendon_equilibrium` accepts a tension per gap).
A load path to escape takes 7–95 s on one core.

---|---|---|---|---|---|---|
| R 30 mm beside unit 9 | 20 N | 3.75 / 3.75 / 3.50 N | 3.75 / 3.00 N | 0.61 N | 3.9 N | 14–20 N |
| R 15 mm beside unit 12 | 40 N | 11.75 / 11.75 / 11.75 N | 12.00 / 11.75 N | 1.70 N | 11.6 N | 29–40 N |
| R 25 mm beside unit 10 | 20 N | 4.00 / 4.00 / 3.75 N | 4.25 / 3.75 N | 0.61 N | 3.8 N | 14–20 N |
| R 30 mm beside unit 5 | 40 N | expelled / 11.00 / 11.00 N | 11.50 / 9.50 N | 2.03 N | 10.1 N | 29–40 N |

("Escape load" is the last load held; the object escapes at the next step.)
The escape load hardly depends on μ and sits near the arm's net push on
the fixed object.  That is an observation on four wraps, not a derived
bound: the jammed state comes from a dynamic slide into the coil.
Friction is needed for the jam (at μ = 0.1 the object is expelled, tried
on one wrap), but above μ = 0.2 it hardly changes the escape load.
Long before it escapes the
object follows the load, 10 mm at 0.3–2.1 N, because the coil is soft;
an earlier version of the script stopped at that 10 mm and reported it as
the pull-off force.  A quasi-static model of the jammed hold is not
implemented.

---

## How the four innovations compose

The four modules are designed to be used together.  A typical
analysis pipeline:

1. **Design** (`design.py`): given `(w_root, w_tip, L)`, recover
   `(a, b, q₀)` of the unperturbed log spiral.

2. **Generalize** (`variable_spiral.py`): if the application needs
   non-uniform properties, replace constant `b` with a `b(s)`
   profile and re-sample.

3. **Mechanics** (`mechanics.py`): given the arm's curvature field
   (step 1 or 2), compute the capstan tension distribution
   (innovation #6) and the contact-state curvature correction
   (innovation #7).

4. **Kinematics** (`kinematics.py`): given the cable lengths
   (from a controller or trajectory), compute the arm's shape
   (innovation #4).  Use the Jacobian to design velocity-level
   controllers or to map motor commands to joint angles.

5. **Controller** (`controller.py`): given a *target* end-effector pose
   `(θ_c, α)`, plan the cable commands AND the motor root tension,
   pre-amplifying it for friction compensation so the tip tension
   meets the requirement.  Includes a `FrictionCompensator` that
   closes the loop on observed tip tension.

A worked example is in `tests/test_innovations.py` (see the
`main()` function).

---

## GUI integration (`innovations_panel.py`)

The innovations are bundled into a Qt panel (`InnovationsPanel`)
that can be dropped into the existing DesignTool window as a
`QDockWidget` or run standalone:

```python
from spiral_robot import InnovationsPanel, InnovationsState
state = InnovationsState(
    variable_pitch_enabled=True,
    b_root=0.30, b_tip=0.10,
    mu=0.1, root_tension=1.0,
    controller_n_cables=2,
    target_theta_c_deg=180.0,
)
panel = InnovationsPanel(state)
panel.show()
```

Three sub-panels are provided:

* **Variable Pitch** — sliders for `b_root` and `b_tip`, with a live
  preview of the resulting `b(s)` profile and the unfolded arm
  geometry.
* **Capstan Preview** — sliders for `μ`, root tension, and cable
  offset `d`.  The panel re-solves the capstan equation live and
  plots the resulting tension distribution along the arm, plus
  summary diagnostics (tip tension, efficiency, total wrap angle).
* **Controller** — sliders for target `θ_c`, `α`, and tip tension.
  The panel plans cable commands and shows the friction-compensated
  root tension live.

The panel is **optional**: if PySide6 is not installed, the module
imports cleanly but the GUI widgets are stubs.  All other
functionality (tests, RL env, controller) works headlessly.

---

## Variable-b MuJoCo + RL training (`variable_mujoco.py`)

Generates per-unit geometry for a variable-pitch arm and exports
both an ASCII STL mesh and a MuJoCo XML chain suitable for
simulation:

```python
from spiral_robot import build_variable_b_arm, export_variable_arm_xml

arm = build_variable_b_arm(
    a=0.005, b_root=0.30, b_tip=0.10,
    n_units=10, total_length=0.10,
)
export_variable_arm_xml(arm, "spiral.xml")
```

The arm geometry is derived from a linear `b(s)` profile (you can
plug in any callable).  Per-unit radii, widths, and bend angles are
computed from the integrated arc-length spiral.

A minimal Gymnasium-style RL environment is also provided
(`SpiralArmEnv`) for prototyping control policies without a full
MuJoCo dependency.  It uses the closed-form 2-cable FK + tip-first
bend distribution as the dynamics model.

---
