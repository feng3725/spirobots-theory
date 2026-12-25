"""Check the quasi-static friction model (spiral_robot/arm_friction.py) against MuJoCo.

    python check_arm_friction_mujoco.py [--parts A B C] [--out cache.json] [--jobs 8]

Arm and scene as in check_arm_grasp_mujoco.py: the design tool's default arm
(tests/fixtures/spirob_default_2cable.xml), a cylinder 2 mm beside a unit,
the +y cable pulled.  MuJoCo's contacts are made stiff (time constant 0.2 ms,
timestep 0.05 ms), the model's contact stiffness is 1e6 N/m.

In MuJoCo the arm curls onto the object while it is held still (friction on),
the object is released and settles for 3 s, mostly by sliding 13-29 cm into
the coil, where it jams.  A load on the object then rises in 0.25 N steps,
each held 2 s, until the object leaves the arm.

A. From MuJoCo's jammed state: the model starts from MuJoCo's hinge angles,
   object position and contact forces (normal and friction, per unit) and
   raises the same load quasi-statically (0.05 N increments).  Compared: the
   last load held and the object's displacement.  mu = 0.5, three pull
   directions.
B. Friction and rolling: the same with mu 0.2 and 1.0, and with the object's
   rotation locked (MuJoCo: a damper of 1e6 N*m*s/rad on its hinge), pull +y.
C. Model only: the model wraps the arm on the held object (friction on),
   releases it (a quasi-static slide instead of MuJoCo's dynamic one) and
   loads it.  Compared with MuJoCo: whether the object stays after the
   release and where it jams (all settings of A and B), and the last load
   held (mu 0.5, three directions).

A also reports the model with friction switched off (mu 0) from the same
jammed state: where it still holds, the coil cages the object and friction
is not needed.

D. Release without friction: MuJoCo (the object free, and with its
   translation overdamped, 50 N*s/m) against the model's quasi-static slide
   from the frictionless wrap of arm_grasp.wrap_equilibrium, 8 s / until at
   rest.  Shows whether the object is thrown out by its momentum or has no
   resting place.

Pass criterion (set after the first runs, see docs/INNOVATIONS.md): every
comparison of A and B with the object free to turn within one load step.
The runs with its rotation locked are a stress test of the friction and are
reported without a criterion.

With --out, every finished run is stored and skipped when the script is run
again.  MuJoCo runs (including the jammed state the model starts from) and
model runs are stored separately, so after a change of the model only the
model is rerun.  --jobs runs them in parallel (one process per run).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from check_arm_grasp_mujoco import (  # noqa: E402
    CASES, FIXTURE, _object_dofs, build_scene, mujoco_wrap, place_beside_unit, release,
    unit_contact_forces,
)
from spiral_robot.arm_friction import (  # noqa: E402
    FrictionParams, GraspState, contact_state, load_path, settle, wrap_with_friction,
)
from spiral_robot.arm_grasp import free_object_equilibrium, wrap_equilibrium  # noqa: E402
from spiral_robot.tendon_statics import TendonArm  # noqa: E402

DIRS = {"+y": (0.0, 1.0), "+x": (1.0, 0.0), "-x": (-1.0, 0.0)}
LEVELS = [round(0.25 * k, 2) for k in range(1, 81)]          # 0.25 ... 20 N
STIFF = dict(timeconst=2e-4, timestep=5e-5)


def unit_force_vectors(m, d, n_units: int) -> np.ndarray:
    """(N, 2) force of each unit on the object, model frame (x = MuJoCo z, y = MuJoCo y)."""
    import mujoco

    obj = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "object")
    out = np.zeros((n_units, 2))
    f6 = np.zeros(6)
    for k in range(d.ncon):
        c = d.contact[k]
        if obj not in (c.geom1, c.geom2):
            continue
        other = c.geom2 if c.geom1 == obj else c.geom1
        mujoco.mj_contactForce(m, d, k, f6)
        f_world = c.frame.reshape(3, 3).T @ f6[:3]        # force on geom2
        f_obj = f_world if c.geom2 == obj else -f_world
        out[int(m.geom_bodyid[other]) - 1] += [f_obj[2], f_obj[1]]
    return out


def mujoco_jam(arm, unit, R, T, mu, rotation_free=True):
    """Wrap with the object held, release, settle 3 s. Returns the model, data,
    start centre, jammed centre and whether the object stayed."""
    c0 = place_beside_unit(arm, unit, R)
    m = build_scene(c0, R, mu=mu, **STIFF)
    qa, va = _object_dofs(m)
    if not rotation_free:
        # A damper on the object's hinge as the lock. 1e3 N*m*s/rad still lets
        # the object turn 0.75 deg during a staircase, and the last load held
        # then changes (12.5 N against 14.0 N for 1e6 on one wrap); at 1e6 it
        # turns 0.001 deg.
        m.dof_damping[va[2]] = 1e6
    d = mujoco_wrap(arm, m, T)
    drift, speed = release(m, d, 3.0)
    center = c0 + np.array([d.qpos[qa[1]], d.qpos[qa[0]]])
    return m, d, c0, center, speed < 1e-3


def mujoco_staircase(arm, m, d, direction):
    """Load in 0.25 N steps of 2 s; returns {load: displacement} and the last load held."""
    import mujoco

    ob = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "object")
    p0 = d.xpos[ob].copy()
    v = np.array([0.0, direction[1], direction[0]], dtype=float)
    v /= np.linalg.norm(v)
    disp, held = {}, 0.0
    for F in LEVELS:
        d.xfrc_applied[ob, :3] = F * v
        for _ in range(int(round(2.0 / m.opt.timestep))):
            mujoco.mj_step(m, d)
        x = float(np.linalg.norm(d.xpos[ob] - p0))
        if not np.any(unit_contact_forces(m, d, arm.n_units) > 1e-6) or x > 0.3:
            break
        disp[F] = x
        held = F
    return disp, held


def mujoco_run(ci, mu, rotation_free, dname):
    """MuJoCo: jam, then the staircase. Stores the jammed state for the model."""
    arm = TendonArm.from_mujoco(FIXTURE)
    unit, R, T = CASES[ci]
    t0 = time.time()
    m, d, c0, center, stayed = mujoco_jam(arm, unit, R, T, mu, rotation_free)
    rec = dict(stayed=stayed, jam_mm=float(np.linalg.norm(center - c0) * 1e3), center=center.tolist())
    if stayed:
        rec.update(phi=arm.from_mujoco_qpos(d.qpos).tolist(),
                   forces=unit_force_vectors(m, d, arm.n_units).tolist())
        disp, held = mujoco_staircase(arm, m, d, DIRS[dname])
        rec.update(held=held, disp={str(F): x for F, x in disp.items()})
    rec["time_s"] = time.time() - t0
    return rec


def model_from_jam(ci, mu, rotation_free, dname, mj):
    """Model: start from MuJoCo's jammed state, raise the load."""
    arm = TendonArm.from_mujoco(FIXTURE)
    unit, R, T = CASES[ci]
    t0 = time.time()
    st = contact_state(arm, np.array(mj["phi"]), np.array(mj["center"]), R, np.array(mj["forces"]))
    prm = FrictionParams(mu=mu, rotation_free=rotation_free)
    s0 = settle(arm, st, [T, 0.0], [0.0, 0.0], R, prm)
    lp = load_path(arm, s0.state, [T, 0.0], LEVELS, DIRS[dname], R, prm)
    return dict(held=lp.held_up_to, notes=lp.notes, settle_mm=s0.travel * 1e3,
                disp={str(F): float(x) for F, x in zip(lp.loads, lp.displacement)},
                time_s=time.time() - t0)


def model_only(ci, mu, dname):
    """Model only: wrap with friction, quasi-static release, load."""
    arm = TendonArm.from_mujoco(FIXTURE)
    unit, R, T = CASES[ci]
    t0 = time.time()
    c0 = place_beside_unit(arm, unit, R)
    prm = FrictionParams(mu=mu)
    w = wrap_with_friction(arm, [T, 0.0], c0, R, prm, steps=40)
    rel = settle(arm, w, [T, 0.0], [0.0, 0.0], R, prm, max_steps=8000, escape_distance=0.6)
    rec = dict(jam_mm=float(np.linalg.norm(rel.state.center - c0) * 1e3),
               center=rel.state.center.tolist(), stayed=rel.held, notes=rel.notes)
    if rel.held:
        lp = load_path(arm, rel.state, [T, 0.0], LEVELS, DIRS[dname], R, prm)
        rec.update(held=lp.held_up_to, load_notes=lp.notes)
    rec["time_s"] = time.time() - t0
    return rec


def model_no_friction(ci, dname, mj):
    """Model with mu = 0 from MuJoCo's (mu 0.5) jammed state."""
    arm = TendonArm.from_mujoco(FIXTURE)
    unit, R, T = CASES[ci]
    t0 = time.time()
    st = contact_state(arm, np.array(mj["phi"]), np.array(mj["center"]), R, np.array(mj["forces"]))
    st.friction[:] = 0.0
    prm = FrictionParams(mu=0.0)
    s0 = settle(arm, st, [T, 0.0], [0.0, 0.0], R, prm, max_steps=4000, escape_distance=0.6)
    if not s0.held:
        return dict(held=0.0, settle_mm=s0.travel * 1e3, notes=s0.notes, time_s=time.time() - t0)
    lp = load_path(arm, s0.state, [T, 0.0], LEVELS, DIRS[dname], R, prm)
    return dict(held=lp.held_up_to, settle_mm=s0.travel * 1e3, notes=lp.notes, time_s=time.time() - t0)


def mujoco_release_frictionless(ci, damping):
    """MuJoCo, mu 0: wrap with the object held, release for 8 s."""
    import mujoco

    arm = TendonArm.from_mujoco(FIXTURE)
    unit, R, T = CASES[ci]
    t0 = time.time()
    c0 = place_beside_unit(arm, unit, R)
    m = build_scene(c0, R, mu=0.0, **STIFF)
    qa, va = _object_dofs(m)
    if damping:
        m.dof_damping[va[0]] = m.dof_damping[va[1]] = damping
    d = mujoco_wrap(arm, m, T)
    for _ in range(int(round(8.0 / m.opt.timestep))):
        mujoco.mj_step(m, d)
    c = c0 + np.array([d.qpos[qa[1]], d.qpos[qa[0]]])
    rest = float(np.max(np.abs(d.qvel[va[:2]]))) < 1e-3
    touching = bool(np.any(unit_contact_forces(m, d, arm.n_units) > 1e-6))
    return dict(stayed=rest and touching, moved_mm=float(np.linalg.norm(c - c0) * 1e3),
                center=c.tolist(), time_s=time.time() - t0)


def model_release_frictionless(ci):
    """Model: frictionless wrap (arm_grasp), then a quasi-static slide, mu 0."""
    arm = TendonArm.from_mujoco(FIXTURE)
    unit, R, T = CASES[ci]
    t0 = time.time()
    c0 = place_beside_unit(arm, unit, R)
    w = wrap_equilibrium(arm, [T, 0.0], c0, R)
    st = GraspState(w.phi.copy(), c0.copy(), 0.0, w.contact_force.copy(), np.zeros(arm.n_units))
    rel = settle(arm, st, [T, 0.0], [0.0, 0.0], R, FrictionParams(mu=0.0), max_steps=8000, escape_distance=0.6)
    near = free_object_equilibrium(arm, [T, 0.0], R, c0, w.phi)
    return dict(stayed=rel.held, moved_mm=float(np.linalg.norm(rel.state.center - c0) * 1e3),
                center=rel.state.center.tolist(), units=rel.state.in_contact.tolist(),
                equilibrium_near_wrap=near.held, notes=rel.notes, time_s=time.time() - t0)


def model_release(ci, mu, rotation_free):
    """Model only: wrap with friction and release; does the object stay?"""
    arm = TendonArm.from_mujoco(FIXTURE)
    unit, R, T = CASES[ci]
    t0 = time.time()
    c0 = place_beside_unit(arm, unit, R)
    prm = FrictionParams(mu=mu, rotation_free=rotation_free)
    w = wrap_with_friction(arm, [T, 0.0], c0, R, prm, steps=40)
    rel = settle(arm, w, [T, 0.0], [0.0, 0.0], R, prm, max_steps=8000, escape_distance=0.6)
    return dict(stayed=rel.held, jam_mm=float(np.linalg.norm(rel.state.center - c0) * 1e3),
                center=rel.state.center.tolist(), notes=rel.notes, time_s=time.time() - t0)


def _job(task):
    kind, key, args, mj = task
    if kind == "mj":
        return key, mujoco_run(*args)
    if kind == "model":
        return key, model_from_jam(*args, mj)
    if kind == "release":
        return key, model_release(*args)
    if kind == "nofric":
        return key, model_no_friction(*args, mj)
    if kind == "mjrel0":
        return key, mujoco_release_frictionless(*args)
    if kind == "rel0":
        return key, model_release_frictionless(*args)
    return key, model_only(*args)


def _rot(free):
    return "free" if free else "locked"


A_RUNS = [(ci, 0.5, True, dn) for ci in range(len(CASES)) for dn in DIRS]
B_RUNS = [(ci, mu, free, "+y") for ci in range(len(CASES))
          for mu, free in ((0.2, True), (1.0, True), (0.5, False), (1.0, False))]
C_RUNS = [(ci, 0.5, dn) for ci in range(len(CASES)) for dn in DIRS]
SETTINGS = [(0.2, True), (0.5, True), (1.0, True), (0.5, False), (1.0, False)]
REL_RUNS = [(ci, mu, free) for ci in range(len(CASES)) for mu, free in SETTINGS]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--parts", nargs="*", default=["A", "B", "C", "D"])
    ap.add_argument("--out", default=None, help="JSON cache of finished runs")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--fixture", default=None,
                    help="write MuJoCo's jammed states (mu 0.5, +y) and their staircase results to this "
                         "JSON for tests/test_arm_friction.py, then stop (needs part A in --out)")
    args = ap.parse_args()
    out = Path(args.out) if args.out else None
    store = json.loads(out.read_text()) if out and out.exists() else {}
    if args.fixture:
        fx = {"source": "check_arm_friction_mujoco.py (mujoco_run): MuJoCo jammed state after release, "
                        "mu 0.5, contact time constant 0.2 ms, timestep 0.05 ms; staircase 0.25 N per 2 s",
              "levels_N": 0.25, "cases": {}}
        for ci in range(len(CASES)):
            for dn in DIRS:
                rec = store.get(f"mj/c{ci}/mu0.5/free/{dn}")
                if rec is None or not rec["stayed"]:
                    continue
                unit, R, T = CASES[ci]
                fx["cases"][f"c{ci}/{dn}"] = dict(unit=unit, radius=R, tension=T, direction=list(DIRS[dn]),
                                                  phi=rec["phi"], center=rec["center"], forces=rec["forces"],
                                                  mujoco_held=rec["held"],
                                                  mujoco_disp_05=rec["disp"].get("0.5"),
                                                  mujoco_disp_10=rec["disp"].get("1.0"))
        Path(args.fixture).write_text(json.dumps(fx, indent=1))
        print(f"wrote {len(fx['cases'])} jammed states to {args.fixture}")
        return 0

    runs = []
    if "A" in args.parts:
        runs += A_RUNS
    if "B" in args.parts:
        runs += B_RUNS
    mj_key = lambda ci, mu, free, dn: f"mj/c{ci}/mu{mu}/{_rot(free)}/{dn}"
    md_key = lambda ci, mu, free, dn: f"model/c{ci}/mu{mu}/{_rot(free)}/{dn}"
    if "C" in args.parts:
        runs += [(ci, 0.5, True, dn) for ci, _, dn in C_RUNS]       # MuJoCo reference for C
        runs += [(ci, mu, free, "+y") for ci, mu, free in REL_RUNS]

    def execute(tasks):
        tasks = [t for t in tasks if t[1] not in store]
        if not tasks:
            return
        if args.jobs > 1:
            import multiprocessing as mp
            with mp.get_context("fork").Pool(args.jobs) as pool:
                for key, rec in pool.imap_unordered(_job, tasks):
                    store[key] = rec
                    if out:
                        out.write_text(json.dumps(store, indent=1))
                    print(f"  done {key} ({rec.get('time_s', 0):.0f} s)", flush=True)
        else:
            for t in tasks:
                key, rec = _job(t)
                store[key] = rec
                if out:
                    out.write_text(json.dumps(store, indent=1))
                print(f"  done {key} ({rec.get('time_s', 0):.0f} s)", flush=True)

    uniq = list(dict.fromkeys(runs))
    execute([("mj", mj_key(*r), r, None) for r in uniq])
    model_tasks = [("model", md_key(*r), r, store[mj_key(*r)]) for r in uniq
                   if (r in A_RUNS or r in B_RUNS) and store[mj_key(*r)]["stayed"]]
    if "C" in args.parts:
        model_tasks += [("only", f"only/c{ci}/mu{mu}/{dn}", (ci, mu, dn), None) for ci, mu, dn in C_RUNS]
        model_tasks += [("release", f"release/c{ci}/mu{mu}/{_rot(free)}", (ci, mu, free), None)
                        for ci, mu, free in REL_RUNS]
    if "A" in args.parts:
        model_tasks += [("nofric", f"nofric/c{ci}/{dn}", (ci, dn), store[mj_key(ci, 0.5, True, dn)])
                        for ci, _, _, dn in A_RUNS if store[mj_key(ci, 0.5, True, dn)]["stayed"]]
    if "D" in args.parts:
        model_tasks += [("mjrel0", f"D/mj/c{ci}/damp{dmp:g}", (ci, dmp), None)
                        for ci in range(len(CASES)) for dmp in (0.0, 50.0)]
        model_tasks += [("rel0", f"D/model/c{ci}", (ci,), None) for ci in range(len(CASES))]
    execute(model_tasks)
    counts = {"free": [0, 0, 0], "locked": [0, 0, 0]}       # compared, identical, within one step
    worst = (0.0, "")

    ok = True
    label = {i: f"R {R * 1e3:.0f} mm beside unit {u}, {T:g} N" for i, (u, R, T) in enumerate(CASES)}

    def pair(r):
        nonlocal worst
        mj = store[mj_key(*r)]
        if not mj["stayed"]:
            return None, mj, None
        md = store[md_key(*r)]
        diff = md["held"] - mj["held"]
        c = counts[_rot(r[2])]
        c[0] += 1
        c[1] += abs(diff) < 1e-9
        c[2] += abs(diff) <= 0.25 + 1e-9
        if abs(diff) > abs(worst[0]):
            worst = (diff, f"c{r[0]} mu {r[1]} {_rot(r[2])} {r[3]}")
        return md, mj, abs(diff) <= 0.25 + 1e-9 or not r[2]

    if "A" in args.parts:
        print("\nA. from MuJoCo's jammed state, mu 0.5: last load held and displacement\n")
        print("| object | pull | held, model / MuJoCo (N) | at 0.5 N, model / MuJoCo (mm) | at 1 N (mm) | model with mu 0 (N) |")
        print("|---|---|---|---|---|---|")
        for r in A_RUNS:
            md, mj, good = pair(r)
            ci, dn = r[0], r[3]
            if md is None:
                print(f"| {label[ci]} | {dn} | expelled after release in MuJoCo | | |")
                continue
            f = lambda rec, F: rec["disp"].get(str(F), float("nan")) * 1e3
            nf = store.get(f"nofric/c{ci}/{dn}")
            print(f"| {label[ci]} | {dn} | {md['held']:.2f} / {mj['held']:.2f} | "
                  f"{f(md, 0.5):.1f} / {f(mj, 0.5):.1f} | {f(md, 1.0):.1f} / {f(mj, 1.0):.1f} | "
                  f"{'-' if nf is None else format(nf['held'], '.2f')} |")
            ok &= good

    if "B" in args.parts:
        print("\nB. friction and rolling, pull +y: last load held, model / MuJoCo (N)\n")
        print("| object | mu 0.2 | mu 0.5 | mu 1.0 | rotation locked, mu 0.5 | locked, mu 1.0 |")
        print("|---|---|---|---|---|---|")
        for ci in range(len(CASES)):
            cells = []
            for mu, free in ((0.2, True), (0.5, True), (1.0, True), (0.5, False), (1.0, False)):
                md, mj, good = pair((ci, mu, free, "+y"))
                if md is None:
                    cells.append("expelled (MuJoCo)")
                    continue
                top = "≥ " if mj["held"] >= LEVELS[-1] else ""
                cells.append(f"{top}{md['held']:.2f} / {top}{mj['held']:.2f}")
                ok &= good
            print(f"| {label[ci]} | " + " | ".join(cells) + " |")

    if "C" in args.parts:
        print("\nC. model only (wrap, quasi-static release, load), mu 0.5\n")
        print("| object | jam: slide model / MuJoCo, distance between them (mm) | pull | held, model / MuJoCo (N) |")
        print("|---|---|---|---|")
        for ci, mu, dn in C_RUNS:
            r = store[f"only/c{ci}/mu{mu}/{dn}"]
            mj = store[mj_key(ci, mu, True, dn)]
            gap = float(np.linalg.norm(np.array(r["center"]) - np.array(mj["center"])) * 1e3)
            held = f"{r['held']:.2f}" if r["stayed"] else "expelled"
            ref = f"{mj['held']:.2f}" if mj["stayed"] else "expelled"
            print(f"| {label[ci]} | {r['jam_mm']:.0f} / {mj['jam_mm']:.0f}, {gap:.0f} | {dn} | {held} / {ref} |")
        print("\nC. model only, release: stays after the release (jam distance, mm), model / MuJoCo\n")
        print("| object | mu 0.2 | mu 0.5 | mu 1.0 | rotation locked, mu 0.5 | locked, mu 1.0 |")
        print("|---|---|---|---|---|---|")
        agree = [0, 0]
        for ci in range(len(CASES)):
            cells = []
            for mu, free in SETTINGS:
                r = store[f"release/c{ci}/mu{mu}/{_rot(free)}"]
                mj = store[mj_key(ci, mu, free, "+y")]
                cell = lambda rec: f"stays ({rec['jam_mm']:.0f})" if rec["stayed"] else "expelled"
                cells.append(f"{cell(r)} / {cell(mj)}")
                agree[0] += 1
                agree[1] += r["stayed"] == mj["stayed"]
            print(f"| {label[ci]} | " + " | ".join(cells) + " |")
        print(f"\nstays or expelled: model and MuJoCo agree in {agree[1]} of {agree[0]} settings")

    if "D" in args.parts:
        print("\nD. release without friction: where the object ends (distance from the wrap, mm)\n")
        print("| object | MuJoCo | MuJoCo, object overdamped | model, quasi-static | model vs overdamped (mm) | equilibrium within 5 cm of the wrap (model) |")
        print("|---|---|---|---|---|---|")
        for ci in range(len(CASES)):
            a, b, c = store[f"D/mj/c{ci}/damp0"], store[f"D/mj/c{ci}/damp50"], store[f"D/model/c{ci}"]
            cell = lambda r: (f"stays ({r['moved_mm']:.0f})" if r["stayed"] else "expelled")
            gap = float(np.linalg.norm(np.array(c["center"]) - np.array(b["center"])) * 1e3)
            print(f"| {label[ci]} | {cell(a)} | {cell(b)} | {cell(c)} | {gap:.1f} | "
                  f"{'yes' if c['equilibrium_near_wrap'] else 'no'} |")

    for k, (n, same, near) in counts.items():
        if n:
            print(f"object rotation {k}: {n} comparisons, {same} identical, {near} within one 0.25 N step")
    if worst[1]:
        print(f"largest difference: {worst[0]:+.2f} N ({worst[1]})")
    print("\nPASS (every rotation-free comparison of A and B within one 0.25 N step)" if ok else "\nFAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    t0 = time.time()
    code = main()
    print(f"({time.time() - t0:.0f} s)")
    sys.exit(code)
