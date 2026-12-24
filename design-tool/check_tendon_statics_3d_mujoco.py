"""Validate the 3-cable statics / IK (tendon_statics_3d.py) against MuJoCo.

    python check_tendon_statics_3d_mujoco.py

Fixture: tests/fixtures/spirob_default_3cable.xml, the design tool's default
arm exported with 3 cables and ball joints (cone limit 30 deg), meshes as
inertials, no contacts, frictionless tendons, motors with ctrl = tension in N.

1. Geometry: cable lengths, their gradient and the joint positions on random
   poses.
2. Free curl, joints inside the cone: MuJoCo starts straight, the motors pull,
   the arm settles (max |qvel| < 1e-10).  Joint rotations and tip against
   `tendon_equilibrium_3d`; tensions and shape from MuJoCo's tendon lengths
   with `inverse_kinematics_elastic_3d`; and the old geometric rule (the same
   total bend about one axis, filled tip-first to the limit).
3. Joints on the cone limit: MuJoCo's limits are soft (default time constant
   20 ms), so the joints overshoot the cone by up to 12 deg.  The same cases
   with stiff limits (0.05 ms, solimp 0.9999, timestep 12.5 us) show the gap
   closing; they are run for 10 s of simulated time and the joints still
   chatter on the limit, so the numbers are taken at the end.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from spiral_robot.tendon_statics_3d import (  # noqa: E402
    TendonArm3D,
    inverse_kinematics_elastic_3d,
    rotation_matrix,
    tendon_equilibrium_3d,
)

FIXTURE = HERE / "tests" / "fixtures" / "spirob_default_3cable.xml"


def settle(mujoco, m, tensions, dt=5e-4, t_max=40.0, vtol=1e-10):
    m.opt.timestep = dt
    d = mujoco.MjData(m)
    d.ctrl[:] = tensions
    t = 0.0
    while t < t_max:
        for _ in range(int(round(0.5 / dt))):
            mujoco.mj_step(m, d)
        t += 0.5
        if np.max(np.abs(d.qvel)) < vtol:
            break
    return d


def tip_first(arm: TendonArm3D, theta: np.ndarray) -> np.ndarray:
    """Old geometric rule: the same total bend about one axis, tip-first."""
    total = float(np.sum(np.linalg.norm(theta, axis=1)))
    vec = theta.sum(axis=0)
    axis = vec / np.linalg.norm(vec)
    lim = float(np.min(arm.cone_limit))
    ang = np.zeros(arm.n_joints)
    rest = total
    for j in range(arm.n_joints - 1, -1, -1):
        ang[j] = min(lim, rest)
        rest -= ang[j]
        if rest <= 1e-12:
            break
    return ang[:, None] * axis[None, :]


def main() -> int:
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(FIXTURE))
    arm = TendonArm3D.from_mujoco(m)
    print(f"model: {FIXTURE.name}, {arm.n_units} units, {arm.n_cables} cables, joint 0 "
          f"stiffness {arm.stiffness[0]:g} N*m/rad, cone limit {math.degrees(arm.cone_limit[0]):.0f} deg")

    d = mujoco.MjData(m)
    rng = np.random.default_rng(0)
    e_l = e_J = e_p = 0.0
    for _ in range(200):
        th = rng.normal(size=(arm.n_joints, 3))
        th *= (rng.uniform(0.0, 1.0, arm.n_joints) * arm.cone_limit
               / np.linalg.norm(th, axis=1))[:, None]
        d.qpos[:] = arm.to_mujoco_qpos(th, d.qpos)
        mujoco.mj_forward(m, d)
        e_l = max(e_l, np.max(np.abs(arm.cable_lengths(th) - d.ten_length)))
        tj = d.ten_J.reshape(m.ntendon, m.nv)
        R = rotation_matrix(th)
        Js = arm.jacobian_spatial(th)
        for j in range(arm.n_joints):
            a = int(m.jnt_dofadr[j])
            e_J = max(e_J, np.max(np.abs(Js[:, j, :] - tj[:, a:a + 3] @ R[j].T)))
        e_p = max(e_p, np.max(np.abs(arm.points(th)[1:-1] - d.xpos[2:])))
    print(f"\ngeometry, 200 random poses: max |l - ten_length| {e_l:.1e} m, "
          f"max |dl/ddelta - R ten_J| {e_J:.1e} m, joint positions {e_p:.1e} m")

    cases = [(1, 0, 0), (3, 0, 0), (10, 0, 0), (30, 0, 0), (0, 10, 0), (0, 0, 10),
             (3, 2, 0), (10, 4, 0), (8, 3, 1)]
    print("\nfree curl, joints inside the cone: MuJoCo settled vs statics, IK from MuJoCo's lengths\n")
    print("| T1, T2, T3 (N) | total bend | largest joint angle | joint error | tip error | IK tensions (N) | IK joint error | tip-first rule: tip miss |")
    print("|---|---|---|---|---|---|---|---|")
    ok = True
    for T in cases:
        T = np.array(T, dtype=float)
        dd = settle(mujoco, m, T)
        th = arm.from_mujoco_qpos(dd.qpos)
        st = tendon_equilibrium_3d(arm, T)
        ik = inverse_kinematics_elastic_3d(arm, dd.ten_length.copy())
        err = float(np.max(np.abs(th - st.theta)))
        tip = float(np.linalg.norm(arm.points(th)[-1] - st.tip))
        miss = float(np.linalg.norm(arm.points(tip_first(arm, th))[-1] - arm.points(th)[-1]))
        total = float(np.sum(np.linalg.norm(th, axis=1)))
        ik_err = float(np.max(np.abs(ik.theta - th)))
        print(f"| {T[0]:g}, {T[1]:g}, {T[2]:g} | {math.degrees(total):.1f} deg | "
              f"{math.degrees(np.linalg.norm(th, axis=1).max()):.2f} deg | {math.degrees(err):.0e} deg | "
              f"{tip * 1e3:.0e} mm | " + ", ".join(f"{t:.4f}" for t in ik.tensions)
              + f" | {math.degrees(ik_err):.0e} deg | {miss * 1e3:.0f} mm |")
        ok &= (err < 1e-9 and tip < 1e-9 and ik.reachable and ik_err < 1e-6
               and np.allclose(ik.tensions, T, rtol=1e-4, atol=1e-4))

    print("\njoints on the cone limit: model vs MuJoCo with its default (soft) limits and with stiff limits\n")
    print("| T1, T2, T3 (N) | joints on the limit (model) | MuJoCo default: largest angle, joint error, tip error | MuJoCo stiff: largest angle, joint error, tip error |")
    print("|---|---|---|---|")
    for T in [(20, 5, 0), (10, 20, 3), (20, 20, 0)]:
        T = np.array(T, dtype=float)
        st = tendon_equilibrium_3d(arm, T)
        row = []
        for stiff in (False, True):
            mm = mujoco.MjModel.from_xml_path(str(FIXTURE))
            if stiff:
                mm.jnt_solref[:] = [5e-5, 1.0]
                mm.jnt_solimp[:, :2] = [0.9999, 0.9999]
                mm.opt.timestep = 1.25e-5
                dd = mujoco.MjData(mm)
                dd.ctrl[:] = T
                for _ in range(int(round(10.0 / mm.opt.timestep))):
                    mujoco.mj_step(mm, dd)
            else:
                dd = settle(mujoco, mm, T, vtol=1e-9)
            th = arm.from_mujoco_qpos(dd.qpos)
            row.append(f"{math.degrees(np.linalg.norm(th, axis=1).max()):.2f} deg, "
                       f"{math.degrees(np.max(np.abs(th - st.theta))):.2f} deg, "
                       f"{np.linalg.norm(arm.points(th)[-1] - st.tip) * 1e3:.2f} mm")
        print(f"| {T[0]:g}, {T[1]:g}, {T[2]:g} | {int(st.at_limit.sum())} | {row[0]} | {row[1]} |")

    print("\nPASS" if ok else "\nFAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    t0 = time.time()
    code = main()
    print(f"({time.time() - t0:.0f} s)")
    sys.exit(code)
