"""Validate the elastic statics / IK (tendon_statics.py) against MuJoCo.

    python check_tendon_statics_mujoco.py [model.xml]

Default model: tests/fixtures/spirob_default_2cable.xml (the design tool's
export of its default arm, meshes replaced by inertials, no contacts,
frictionless tendons, motors with ctrl = tension in N).  Any 2-cable hinge
export works if its tendon motors pull for positive ctrl.

For each case the MuJoCo arm starts straight, the tendon motors apply the
tensions, and the simulation runs until the joints stop (max |qvel| below
1e-10 rad/s).  The settled hinge angles and tip are compared with
`tendon_equilibrium`, the settled tendon lengths are fed to
`inverse_kinematics_elastic`, and the old geometric rule (tip-first fill
to the 30 deg stop, one cable offset d) is evaluated on the same states.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from spiral_robot.kinematics import tip_first_bend_distribution  # noqa: E402
from spiral_robot.tendon_statics import (  # noqa: E402
    TendonArm,
    inverse_kinematics_elastic,
    tendon_equilibrium,
)

FIXTURE = HERE / "tests" / "fixtures" / "spirob_default_2cable.xml"


def settle(mujoco, m, tensions, dt=5e-4, t_max=30.0, vtol=1e-10):
    m.opt.timestep = dt
    d = mujoco.MjData(m)
    d.ctrl[:] = tensions
    steps = int(round(0.5 / dt))
    t = 0.0
    while t < t_max:
        for _ in range(steps):
            mujoco.mj_step(m, d)
        t += 0.5
        if np.max(np.abs(d.qvel)) < vtol:
            break
    return d, t


def main() -> int:
    import mujoco

    path = Path(sys.argv[1]) if len(sys.argv) > 1 else FIXTURE
    m = mujoco.MjModel.from_xml_path(str(path))
    arm = TendonArm.from_mujoco(m)
    J = arm.n_joints
    limit = float(np.max(arm.phi_max))
    print(f"model: {path.name}, {arm.n_units} units, {arm.n_cables} cables, "
          f"hinge 0 stiffness {arm.stiffness[0]:g} N*m/rad, stop "
          f"{math.degrees(limit):.0f} deg")
    r0 = arm.moment_arms(np.zeros(J))
    print(f"moment arm when straight: root {r0[0, 0] * 1e3:.2f} mm, tip "
          f"{r0[0, -1] * 1e3:.2f} mm")

    # 1. Geometry: cable length, Jacobian and hinge positions vs MuJoCo
    d = mujoco.MjData(m)
    rng = np.random.default_rng(0)
    e_l = e_J = e_p = 0.0
    for _ in range(200):
        phi = rng.uniform(arm.phi_min, arm.phi_max)
        d.qpos[:] = 0.0
        d.qpos[arm._mujoco_qposadr] = arm.to_mujoco_qpos(phi)
        mujoco.mj_forward(m, d)
        e_l = max(e_l, np.max(np.abs(arm.cable_lengths(phi) - d.ten_length)))
        tj = d.ten_J.reshape(m.ntendon, m.nv)[:, arm._mujoco_qposadr] * arm._mujoco_sign
        e_J = max(e_J, np.max(np.abs(arm.jacobian(phi) - tj)))
        e_p = max(e_p, np.max(np.abs(arm.points(phi)[1:-1] - d.xpos[2:, [2, 1]])))
    print(f"\ngeometry, 200 random poses: max |l - ten_length| {e_l:.1e} m, "
          f"max |dl/dphi - ten_J| {e_J:.1e} m, max hinge position error {e_p:.1e} m")

    # 2. Free curl under tension
    cases = [(1.0, 0.0), (3.0, 0.0), (10.0, 0.0), (20.0, 0.0), (30.0, 0.0),
             (60.0, 0.0), (20.0, 5.0), (30.0, 15.0), (5.0, 25.0)]
    L0 = arm.rest_cable_lengths
    show = [0, 5, 11, 17, J - 1]
    rows = []
    for T in cases:
        dd, t_settle = settle(mujoco, m, T)
        phi_mj = arm.from_mujoco_qpos(dd.qpos)
        tip_mj = arm.points(phi_mj)[-1]
        st = tendon_equilibrium(arm, T)
        ik = inverse_kinematics_elastic(arm, dd.ten_length.copy())
        total = float(np.sum(phi_mj))
        # Old rule, given the true total bend: tip-first fill to the stop
        phi_tf = np.sign(total) * tip_first_bend_distribution(abs(total), J, limit)
        tip_tf = arm.points(phi_tf)[-1]
        dl = dd.ten_length - L0
        d_eff = (dl[1] - dl[0]) / (2.0 * total) if abs(total) > 1e-9 else float("nan")
        rows.append(dict(
            T=T, t=t_settle, total=total, joints=np.degrees(phi_mj[show]),
            err_phi=np.max(np.abs(phi_mj - st.phi)),
            err_tip=np.linalg.norm(tip_mj - st.tip),
            ik_T=ik.tensions, ik_phi=np.max(np.abs(ik.phi - phi_mj)),
            ik_ok=ik.reachable,
            tf_tip=np.linalg.norm(tip_tf - tip_mj),
            tf_phi=np.max(np.abs(phi_tf - phi_mj)),
            dl=dl, d_eff=d_eff, tip=tip_mj,
        ))

    print("\nfree curl, MuJoCo settled vs elastic statics (eq. 3):\n")
    print("| T1, T2 (N) | total bend | hinges 1/6/12/18/23 (deg) | hinge error | tip error |")
    print("|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['T'][0]:g}, {r['T'][1]:g} | {math.degrees(r['total']):.1f} deg | "
              + "/".join(f"{v:.1f}" for v in r["joints"])
              + f" | {math.degrees(r['err_phi']):.0e} deg | {r['err_tip'] * 1e3:.0e} mm |")

    print("\nIK from MuJoCo's settled tendon lengths:\n")
    print("| T1, T2 applied (N) | recovered (N) | hinge error |")
    print("|---|---|---|")
    for r in rows:
        print(f"| {r['T'][0]:g}, {r['T'][1]:g} | {r['ik_T'][0]:.6f}, {r['ik_T'][1]:.6f} | "
              f"{math.degrees(r['ik_phi']):.0e} deg |" + ("" if r["ik_ok"] else " unreachable"))

    print("\nold geometric model on the same states (tip-first fill, total bend "
          "taken from MuJoCo; one offset d):\n")
    print("| T1, T2 (N) | tip miss | worst hinge | dl1, dl2 (mm) | d that gives the bend |")
    print("|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['T'][0]:g}, {r['T'][1]:g} | {r['tf_tip'] * 1e3:.0f} mm | "
              f"{math.degrees(r['tf_phi']):.1f} deg | {r['dl'][0] * 1e3:.1f}, "
              f"{r['dl'][1] * 1e3:.1f} | {r['d_eff'] * 1e3:.2f} mm |")

    # 3. MuJoCo's tendon frictionloss (the export sets 0.1 N) is a soft
    # constraint: it slows the curl, but the arm still creeps to the
    # frictionless equilibrium, so it is no model of friction in the holes.
    print("\nT1 = 3 N with tendon frictionloss (the export uses 0.1 N): hinge "
          "error vs. the frictionless statics after t seconds:\n")
    print("| frictionloss | t = 1 s | t = 3 s | t = 10 s |")
    print("|---|---|---|---|")
    st = tendon_equilibrium(arm, (3.0, 0.0))
    for fl in (0.0, 0.1, 1.0):
        m.tendon_frictionloss[:] = fl
        m.opt.timestep = 5e-4
        dd = mujoco.MjData(m)
        dd.ctrl[:] = (3.0, 0.0)
        errs, t = [], 0.0
        for t_mark in (1.0, 3.0, 10.0):
            while t < t_mark - 1e-12:
                mujoco.mj_step(m, dd)
                t += m.opt.timestep
            errs.append(math.degrees(np.max(np.abs(arm.from_mujoco_qpos(dd.qpos) - st.phi))))
        print(f"| {fl:g} N | " + " | ".join(f"{e:.1e} deg" for e in errs) + " |")
    m.tendon_frictionloss[:] = 0.0

    ok = all(r["err_phi"] < 1e-8 and r["err_tip"] < 1e-8 and r["ik_ok"]
             and r["ik_phi"] < 1e-7 for r in rows)
    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
