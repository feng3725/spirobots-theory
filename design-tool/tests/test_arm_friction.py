"""
Tests for the quasi-static frictional grip (`spiral_robot/arm_friction.py`).

The arm is the design tool's default arm, built with `TendonArm.self_similar`
(as in test_arm_grasp.py).  tests/fixtures/friction_jam_states.json holds
MuJoCo's jammed states (hinge angles, object centre, per-unit contact forces)
and MuJoCo's staircase results, written by
`check_arm_friction_mujoco.py --fixture`, so the comparison with MuJoCo runs
without mujoco installed.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np
import pytest

from spiral_robot import TendonArm, circle_clearance, free_object_equilibrium, unit_outlines, wrap_equilibrium
from spiral_robot.arm_grasp import unit_poses
from spiral_robot.arm_friction import (
    FrictionParams, GraspState, contact_state, force_balance, load_path, settle, slip_jacobian,
    wrap_with_friction,
)

JAM = json.loads((HERE / "fixtures" / "friction_jam_states.json").read_text())
SCALE = 1.096762681740216
UNIT_HEIGHT = 0.045951152
OUTLINE = np.array([
    [0.0, 0.0], [0.019313662, -0.041852062], [0.042121784, -0.041852062],
    [0.045951153, 0.0], [0.042121784, 0.041852062], [0.019313662, 0.041852062],
])
LEVELS = [round(0.25 * k, 2) for k in range(1, 81)]


def default_arm() -> TendonArm:
    return TendonArm.self_similar(
        n_units=24, unit_height=UNIT_HEIGHT, scale=SCALE,
        entry=(0.016795002, 0.036394210), exit=(0.042801474, 0.034423562),
        stiffness=5.0, phi_limit=math.radians(30.0), outline=OUTLINE,
    )


def beside_unit(arm: TendonArm, unit: int, radius: float, gap: float = 0.002) -> np.ndarray:
    poly = unit_outlines(arm, np.zeros(arm.n_joints))[unit]
    return np.array([0.5 * (poly[:, 0].min() + poly[:, 0].max()), poly[:, 1].max() + gap + radius])


def jam_state(arm, key):
    c = JAM["cases"][key]
    st = contact_state(arm, np.array(c["phi"]), np.array(c["center"]), c["radius"], np.array(c["forces"]))
    return c, st


# ---------------------------------------------------------------------------
# Kinematics of the contacts
# ---------------------------------------------------------------------------


def test_slip_jacobian_is_the_relative_motion_of_the_contact_points():
    """S dq = tangential motion of the object's surface point facing unit i
    (at c - R n_i) minus that of the unit's material point at its closest
    point p_i."""
    arm = default_arm()
    R = 0.025
    rng = np.random.default_rng(4)
    phi = rng.uniform(0.0, 0.4, arm.n_joints)
    c = np.array([0.30, 0.08])
    clr = circle_clearance(arm, phi, c, R)
    S = slip_jacobian(arm, phi, clr, R)
    J = arm.n_joints
    o0, a0 = unit_poses(arm, phi)
    h = 1e-7
    for k in (0, 5, 12, J, J + 1, J + 2):
        dq = np.zeros(J + 3)
        dq[k] = h
        o1, a1 = unit_poses(arm, phi + dq[:J])
        dpsi = dq[J + 2]
        for i in (3, 11, 20):
            p = clr.point[i]
            t = np.array([-clr.normal[i, 1], clr.normal[i, 0]])
            q = c - R * clr.normal[i]                    # object surface point facing the unit
            r = q - c
            q_new = c + dq[J:J + 2] + np.array([math.cos(dpsi) * r[0] - math.sin(dpsi) * r[1],
                                                math.sin(dpsi) * r[0] + math.cos(dpsi) * r[1]])
            loc = p - o0[i]
            ca, sa = math.cos(-a0[i]), math.sin(-a0[i])
            loc = np.array([ca * loc[0] - sa * loc[1], sa * loc[0] + ca * loc[1]])
            cb, sb = math.cos(a1[i]), math.sin(a1[i])
            p_unit = o1[i] + np.array([cb * loc[0] - sb * loc[1], sb * loc[0] + cb * loc[1]])
            fd = float(t @ ((q_new - q) - (p_unit - p))) / h
            assert fd == pytest.approx(S[i, k], abs=1e-6)


def test_contact_state_splits_forces_into_normal_and_friction():
    arm = default_arm()
    c, st = jam_state(arm, "c2/+y")
    clr = circle_clearance(arm, st.phi, st.center, c["radius"])
    t = np.stack([-clr.normal[:, 1], clr.normal[:, 0]], axis=1)
    rebuilt = st.normal[:, None] * clr.normal + st.friction[:, None] * t
    assert np.allclose(rebuilt, np.array(c["forces"]), atol=1e-6)
    # MuJoCo's jammed state balances with its own contact forces
    r = force_balance(arm, st, [c["tension"], 0.0], [0.0, 0.0], c["radius"])
    assert np.max(np.abs(r[-3:-1])) < 1e-6
    assert np.max(np.abs(r[:-3])) < 2e-4


# ---------------------------------------------------------------------------
# Frictionless limit: consistent with arm_grasp
# ---------------------------------------------------------------------------


def test_frictionless_wrap_is_an_equilibrium_under_its_reaction():
    """force_balance agrees with arm_grasp's KKT forces.  That equilibrium is
    unstable for a free object: with penalty contact (penetration ~ N / k_n)
    the object moves a few millimetres to a stable one nearby."""
    arm = default_arm()
    R, T = 0.025, 20.0
    c = beside_unit(arm, 10, R)
    w = wrap_equilibrium(arm, [T, 0.0], c, R)
    st = GraspState(w.phi.copy(), c.copy(), 0.0, w.contact_force.copy(), np.zeros(arm.n_units))
    load = -w.force_on_object
    r = force_balance(arm, st, [T, 0.0], load, R)
    assert np.max(np.abs(r)) < 1e-6
    res = settle(arm, st, [T, 0.0], load, R, FrictionParams(mu=0.0))
    print(f"[friction] frictionless, reaction load: settles {res.travel * 1e3:.1f} mm away")
    assert res.held and res.travel < 0.01
    r = force_balance(arm, res.state, [T, 0.0], load, R)
    assert np.max(np.abs(r[-3:])) < 1e-4 and np.max(np.abs(r[:-3])) < 1e-5


def test_frictionless_release_cages_the_object_deeper_in_the_coil():
    """Released without friction the object leaves the wrap, but a quasi-static
    slide (no inertia) ends 17 cm further in, at a frictionless equilibrium."""
    arm = default_arm()
    R, T = 0.025, 20.0
    c = beside_unit(arm, 10, R)
    w = wrap_equilibrium(arm, [T, 0.0], c, R)
    st = GraspState(w.phi.copy(), c.copy(), 0.0, w.contact_force.copy(), np.zeros(arm.n_units))
    near = free_object_equilibrium(arm, [T, 0.0], R, c, w.phi, travel=0.01)
    assert not near.held
    rel = settle(arm, st, [T, 0.0], [0.0, 0.0], R, FrictionParams(mu=0.0), max_steps=8000, escape_distance=0.6)
    moved = float(np.linalg.norm(rel.state.center - c))
    print(f"[friction] frictionless release: rests {moved * 1e3:.0f} mm from the wrap, "
          f"units {rel.state.in_contact.tolist()}")
    assert rel.held
    assert 0.15 < moved < 0.19
    there = free_object_equilibrium(arm, [T, 0.0], R, rel.state.center, rel.state.phi, travel=0.01)
    assert there.held and there.displacement < 1e-4


# ---------------------------------------------------------------------------
# Friction
# ---------------------------------------------------------------------------


def test_load_path_stays_in_the_friction_cone_and_in_balance():
    arm = default_arm()
    c, st = jam_state(arm, "c2/-x")
    prm = FrictionParams(mu=0.5)
    T, R = c["tension"], c["radius"]
    s0 = settle(arm, st, [T, 0.0], [0.0, 0.0], R, prm)
    lp = load_path(arm, s0.state, [T, 0.0], [0.5, 1.0, 1.5, 2.0], c["direction"], R, prm)
    assert lp.held.all()
    for F, s in zip(lp.loads, lp.states):
        assert np.all(np.abs(s.friction) <= prm.mu * s.normal + 1e-12)
        r = force_balance(arm, s, [T, 0.0], F * np.asarray(c["direction"]), R)
        assert np.max(np.abs(r[-3:-1])) < 2e-2       # object force, N (loads 0.5-2 N)
        assert np.max(np.abs(r[:-3])) < 2e-3         # hinge moments, N*m
        assert abs(r[-1]) < 1e-6                     # object rotation is free


def test_wrap_with_friction_holds_the_hinges_in_balance():
    arm = default_arm()
    R, T = 0.025, 20.0
    c = beside_unit(arm, 10, R)
    prm = FrictionParams(mu=0.5)
    st = wrap_with_friction(arm, [T, 0.0], c, R, prm, steps=40)
    assert st.in_contact.size > 0
    assert np.all(np.abs(st.friction) <= prm.mu * st.normal + 1e-12)
    r = force_balance(arm, st, [T, 0.0], [0.0, 0.0], R)
    assert np.max(np.abs(r[:-3])) < 2e-3


@pytest.mark.parametrize("key", ["c0/+y", "c2/-x", "c3/-x"])
def test_escape_load_matches_mujoco(key):
    """From MuJoCo's jammed state, the model's last load held is within one
    0.25 N step of MuJoCo's, and the displacement on the way agrees."""
    arm = default_arm()
    c, st = jam_state(arm, key)
    prm = FrictionParams(mu=0.5)
    T, R = c["tension"], c["radius"]
    s0 = settle(arm, st, [T, 0.0], [0.0, 0.0], R, prm)
    lp = load_path(arm, s0.state, [T, 0.0], LEVELS, c["direction"], R, prm)
    disp = dict(zip(lp.loads.tolist(), lp.displacement.tolist()))
    print(f"[friction] {key}: held up to {lp.held_up_to:.2f} N (MuJoCo {c['mujoco_held']:.2f} N), "
          f"at 1 N {disp[1.0] * 1e3:.1f} mm (MuJoCo {c['mujoco_disp_10'] * 1e3:.1f} mm)")
    assert abs(lp.held_up_to - c["mujoco_held"]) <= 0.25 + 1e-9
    assert disp[0.5] == pytest.approx(c["mujoco_disp_05"], rel=0.1)
    assert disp[1.0] == pytest.approx(c["mujoco_disp_10"], rel=0.1)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
