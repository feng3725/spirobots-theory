"""Check the grip model (spiral_robot/arm_grasp.py) against MuJoCo.

    python check_arm_grasp_mujoco.py

Arm: tests/fixtures/spirob_default_2cable.xml (the design tool's default
arm, frictionless tendons, motors with ctrl = tension in N).  Its unit
meshes are switched on for contact with one cylinder, the object, whose
axis is the hinge axis; arm-arm contacts stay off, as in the model.  The
object sits 2 mm from the +y face of a chosen unit, the +y cable pulls.

1. Fixed object, frictionless: the arm curls onto the object while the
   tension ramps up over 1 s (6 s in total).  Hinge angles and the normal
   force on every unit are compared with `wrap_equilibrium`.  MuJoCo's
   contacts are soft, so they are made stiff (solref time constant 0.2 ms,
   timestep 0.05 ms): with the 1 ms constant of the suction study the
   units sink 0.3-1.1 mm into the object and the forces shift between
   neighbouring units.
2. The same wraps, then the object is released (frictionless).  The model
   (`free_object_equilibrium`) is asked whether there is an equilibrium near
   the wrap, MuJoCo whether the object stays within 2 cm.  Both say no.
   Farther along the arm the object can come to rest in the coil; whether
   it gets there or is thrown out is dynamics (check_arm_friction_mujoco.py,
   part D).
3. Reference only, no model: with unit-object friction 0.2, 0.5 and 1.0,
   the object is released and left to settle for 3 s.  A load on the
   object then rises in steps of 0.25 N, each held 2 s, until the object
   loses contact with the arm (escape).  Reported: the last load held, and
   the load at which the object has moved 10 mm.  The second is set by the
   arm's compliance, not by the grip: the object keeps moving with the load
   long before it escapes.  Printed next to the belt formula of
   contact_stability.py with the cable tension as T_root, T (1 - e^{-2 pi mu}).
"""

from __future__ import annotations

import math
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from spiral_robot.arm_grasp import free_object_equilibrium, wrap_equilibrium  # noqa: E402
from spiral_robot.tendon_statics import TendonArm  # noqa: E402

FIXTURE = HERE / "tests" / "fixtures" / "spirob_default_2cable.xml"


def place_beside_unit(arm: TendonArm, unit: int, radius: float, gap: float = 0.002) -> np.ndarray:
    """Object centre (base frame, m) `gap` from the +y face of a straight unit,
    level with the middle of that unit."""
    poly = arm.outline[unit] + arm.points(np.zeros(arm.n_joints))[unit]
    face_y = float(np.max(poly[:, 1]))
    x_mid = 0.5 * (float(np.min(poly[:, 0])) + float(np.max(poly[:, 0])))
    return np.array([x_mid, face_y + gap + radius])


def build_scene(center, radius, mu=0.0, timeconst=2e-4, timestep=5e-5):
    """MuJoCo model of the fixture plus a cylinder that can slide in the
    bend plane and turn about its axis.  center is in the base frame
    (x along the arm = MuJoCo z, y = MuJoCo y)."""
    import mujoco

    root = ET.parse(FIXTURE).getroot()
    opt = root.find("option")
    opt.set("timestep", f"{timestep:g}")
    opt.set("integrator", "implicitfast")
    opt.set("cone", "elliptic")
    condim = "1" if mu == 0 else "3"
    world = root.find("worldbody")
    for g in world.iter("geom"):
        g.set("contype", "0")
        g.set("conaffinity", "1")
        g.set("condim", condim)
        g.set("friction", f"{mu:g} 0.005 0.0001")
    body = ET.SubElement(world, "body", name="object", pos=f"0 {center[1]:.9g} {center[0]:.9g}")
    ET.SubElement(body, "joint", name="obj_y", type="slide", axis="0 1 0", damping="0.01")
    ET.SubElement(body, "joint", name="obj_z", type="slide", axis="0 0 1", damping="0.01")
    ET.SubElement(body, "joint", name="obj_rot", type="hinge", axis="1 0 0", damping="1e-5")
    ET.SubElement(body, "geom", name="object", type="cylinder", size=f"{radius:.9g} 0.03",
                  quat="0.70710678 0 0.70710678 0", mass="0.05", contype="1", conaffinity="0",
                  condim=condim, friction=f"{mu:g} 0.005 0.0001")
    m = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    m.geom_solref[:] = [timeconst, 1.0]
    m.opt.noslip_iterations = 5
    return m


def _object_dofs(m):
    import mujoco

    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in ("obj_y", "obj_z", "obj_rot")]
    return [int(m.jnt_qposadr[j]) for j in ids], [int(m.jnt_dofadr[j]) for j in ids]


def unit_contact_forces(m, d, n_units: int) -> np.ndarray:
    """Normal force of the object on every unit (N)."""
    import mujoco

    obj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "object")
    out = np.zeros(n_units)
    f6 = np.zeros(6)
    for k in range(d.ncon):
        c = d.contact[k]
        if obj not in (c.geom1, c.geom2):
            continue
        other = c.geom2 if c.geom1 == obj else c.geom1
        mujoco.mj_contactForce(m, d, k, f6)
        out[int(m.geom_bodyid[other]) - 1] += f6[0]
    return out


def mujoco_wrap(arm: TendonArm, m, tension: float, t_wrap: float = 6.0):
    """Curl the arm onto the object, which is held still."""
    import mujoco

    d = mujoco.MjData(m)
    qa, va = _object_dofs(m)
    dt = m.opt.timestep
    for i in range(int(round(t_wrap / dt))):
        d.ctrl[0] = tension * min(1.0, i * dt / 1.0)
        mujoco.mj_step(m, d)
        d.qpos[qa] = 0.0
        d.qvel[va] = 0.0
    mujoco.mj_forward(m, d)
    return d


def release(m, d, t_settle: float):
    """Let the object go; return its drift (m) and max object speed (m/s)."""
    import mujoco

    qa, va = _object_dofs(m)
    for _ in range(int(round(t_settle / m.opt.timestep))):
        mujoco.mj_step(m, d)
    return float(np.linalg.norm(d.qpos[qa[:2]])), float(np.max(np.abs(d.qvel[va[:2]])))


def escape_staircase(m, d, direction, step=0.25, hold=2.0, f_max=40.0):
    """Load the object along `direction` (base frame) in steps of `step` N,
    each held `hold` s.  Returns (last load held, load at 10 mm, list of
    (load, displacement)); the object has escaped when no unit touches it
    or it has moved 0.5 m."""
    import mujoco

    ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "object")
    p0 = d.xpos[ob].copy()
    v = np.array([0.0, direction[1], direction[0]], dtype=float)
    v /= np.linalg.norm(v)
    path = [(0.0, 0.0)]
    F = step
    while F <= f_max + 1e-9:
        d.xfrc_applied[ob, :3] = F * v
        for _ in range(int(round(hold / m.opt.timestep))):
            mujoco.mj_step(m, d)
        disp = float(np.linalg.norm(d.xpos[ob] - p0))
        if not np.any(unit_contact_forces(m, d, n_units=_n_units(m)) > 1e-6) or disp > 0.5:
            break
        path.append((F, disp))
        F += step
    held = path[-1][0]
    at10 = float("nan")
    for (f0, x0), (f1, x1) in zip(path[:-1], path[1:]):
        if x0 < 0.010 <= x1:
            at10 = f0 + (f1 - f0) * (0.010 - x0) / (x1 - x0)
            break
    return held, at10, path


def _n_units(m) -> int:
    import mujoco

    return sum(1 for b in range(m.nbody)
               if (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) or "").startswith("link"))


CASES = [  # (unit beside the object, radius m, tension N)
    (9, 0.030, 20.0),
    (12, 0.015, 40.0),
    (10, 0.025, 20.0),
    (5, 0.030, 40.0),
]


def main() -> int:
    import mujoco

    arm = TendonArm.from_mujoco(FIXTURE)
    print(f"arm: {arm.n_units} units, hinge 0 stiffness {arm.stiffness[0]:g} N*m/rad")

    print("\n1. fixed object, frictionless: model vs MuJoCo\n")
    print("| object | T | units in contact | normal force per unit, model / MuJoCo (N) | total (N) | max hinge error | MuJoCo overlap |")
    print("|---|---|---|---|---|---|---|")
    ok = True
    wraps = {}
    for unit, R, T in CASES:
        c = place_beside_unit(arm, unit, R)
        w = wrap_equilibrium(arm, [T, 0.0], c, R)
        m = build_scene(c, R)
        d = mujoco_wrap(arm, m, T)
        phi_mj = arm.from_mujoco_qpos(d.qpos)
        N_mj = unit_contact_forces(m, d, arm.n_units)
        dist = min((d.contact[k].dist for k in range(d.ncon)), default=0.0)
        idx = sorted(int(i) for i in set(np.flatnonzero(w.contact_force > 1e-3)) | set(np.flatnonzero(N_mj > 1e-3)))
        err = math.degrees(float(np.max(np.abs(w.phi - phi_mj))))
        tot = (w.total_normal_force, float(N_mj.sum()))
        print(f"| R {R * 1e3:.0f} mm beside unit {unit} | {T:g} N | {idx} | "
              + ", ".join(f"{i}: {w.contact_force[i]:.2f} / {N_mj[i]:.2f}" for i in idx)
              + f" | {tot[0]:.2f} / {tot[1]:.2f} | {err:.3f} deg | {-dist * 1e3:.2f} mm |")
        ok &= w.converged and err < 0.2 and abs(tot[0] - tot[1]) < 0.02 * tot[1]
        wraps[(unit, R, T)] = (c, w)

    print("\n2. released without friction: does the object stay near the wrap?\n")
    print("| object | T | model: equilibrium within 5 cm | MuJoCo after 3 s |")
    print("|---|---|---|---|")
    for unit, R, T in CASES:
        c, w = wraps[(unit, R, T)]
        fr = free_object_equilibrium(arm, [T, 0.0], R, c, w.phi)
        m = build_scene(c, R, timeconst=1e-3, timestep=2e-4)
        d = mujoco_wrap(arm, m, T)
        drift, speed = release(m, d, 3.0)
        mj_held = drift < 0.02 and speed < 1e-3
        print(f"| R {R * 1e3:.0f} mm beside unit {unit} | {T:g} N | "
              f"{'held' if fr.held else 'not held: ' + fr.notes} | "
              f"{'held' if mj_held else 'not held'} (moved {drift * 1e3:.0f} mm) |")
        ok &= fr.held == mj_held

    print("\n3. reference: MuJoCo escape load with unit-object friction (no model)\n")
    print("| object | T | mu | pull | after release | held up to (N) | load at 10 mm (N) | belt formula T(1-e^{-2 pi mu}) |")
    print("|---|---|---|---|---|---|---|---|")
    runs = [(mu, (0.0, 1.0), "+y") for mu in (0.2, 0.5, 1.0)] + [
        (0.5, (1.0, 0.0), "+x"), (0.5, (-1.0, 0.0), "-x")]
    for unit, R, T in CASES:
        c, _ = wraps[(unit, R, T)]
        for mu, direction, name in runs:
            m = build_scene(c, R, mu=mu, timeconst=1e-3, timestep=2e-4)
            d = mujoco_wrap(arm, m, T)
            drift, speed = release(m, d, 3.0)
            belt = T * (1.0 - math.exp(-2.0 * math.pi * mu))
            if speed > 1e-3:
                print(f"| R {R * 1e3:.0f} mm beside unit {unit} | {T:g} N | {mu:g} | {name} | "
                      f"expelled (moved {drift * 1e3:.0f} mm) | - | - | {belt:.1f} N |")
                continue
            held, at10, _ = escape_staircase(m, d, direction)
            print(f"| R {R * 1e3:.0f} mm beside unit {unit} | {T:g} N | {mu:g} | {name} | "
                  f"settled {drift * 1e3:.0f} mm away | {held:.2f} | {at10:.2f} | {belt:.1f} N |")

    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    t0 = time.time()
    code = main()
    print(f"({time.time() - t0:.0f} s)")
    sys.exit(code)
