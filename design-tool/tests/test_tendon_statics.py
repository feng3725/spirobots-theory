"""
Tests for the elastic statics / inverse kinematics of the tendon-driven arm
(`spiral_robot/tendon_statics.py`).

The MuJoCo tests use tests/fixtures/spirob_default_2cable.xml, the design
tool's export of its default arm with meshes replaced by inertials, no
contacts and frictionless tendons (see make_statics_fixture.py).  They are
skipped when mujoco is not installed.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np
import pytest
from scipy.optimize import minimize

from spiral_robot import (
    TendonArm,
    inverse_kinematics_elastic,
    tendon_equilibrium,
    tension_for_total_bend,
)
from spiral_robot.kinematics import tip_first_bend_distribution

FIXTURE = HERE / "fixtures" / "spirob_default_2cable.xml"

# Root unit of the design tool's default arm, read off the fixture (m)
UNIT_HEIGHT = 0.045951152
SCALE = 1.096762681740216
ENTRY = (0.016795002, 0.036394210)   # (x along the arm, y lateral)
EXIT = (0.042801474, 0.034423562)


def default_arm() -> TendonArm:
    return TendonArm.self_similar(
        n_units=24, unit_height=UNIT_HEIGHT, scale=SCALE,
        entry=ENTRY, exit=EXIT, stiffness=5.0, phi_limit=math.radians(30.0),
    )


def _mujoco():
    return pytest.importorskip("mujoco")


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


def test_moment_arm_is_minus_gap_derivative():
    arm = default_arm()
    rng = np.random.default_rng(1)
    phi = rng.uniform(arm.phi_min, arm.phi_max)
    h = 1e-7
    r = arm.moment_arms(phi)
    for j in (0, 7, 22):
        dp = np.zeros(arm.n_joints)
        dp[j] = h
        fd = -(arm.gap_lengths(phi + dp)[:, j] - arm.gap_lengths(phi - dp)[:, j]) / (2 * h)
        assert np.allclose(r[:, j], fd, rtol=1e-6, atol=1e-10)
    # The cable Jacobian is diagonal in the hinges: dl_c/dphi_j = -r_cj
    assert np.allclose(arm.jacobian(phi), -r)


def test_root_moment_arm_matches_hole_geometry():
    """r at phi = 0 is the distance from the hinge to the straight gap."""
    arm = default_arm()
    r0 = arm.moment_arms(np.zeros(arm.n_joints))
    A = np.array(EXIT) - np.array([UNIT_HEIGHT, 0.0])
    B = np.array(ENTRY) / SCALE
    cross = B[0] * A[1] - B[1] * A[0]
    expected = cross / np.linalg.norm(B - A)
    print(f"[statics] root moment arm {r0[0, 0] * 1e3:.3f} mm, tip "
          f"{r0[0, -1] * 1e3:.3f} mm")
    assert r0[0, 0] == pytest.approx(expected, rel=1e-12)
    assert r0[0, 0] == pytest.approx(0.03414, abs=1e-5)
    # Self-similar holes: the moment arm scales with the unit
    s = SCALE ** -np.arange(arm.n_joints)
    assert np.allclose(r0[0] / s, r0[0, 0], rtol=1e-12)
    # The mirrored cable pulls the other way
    assert np.allclose(r0[1], -r0[0])


def test_moment_arm_vanishes_where_the_holes_meet():
    """At the 30 deg stop the gap lies along the closed faces, through the
    hinge: r is zero there, so the cable cannot close a joint completely."""
    arm = default_arm()
    at = lambda deg: np.full(arm.n_joints, math.radians(deg))
    assert abs(arm.moment_arms(at(30.0))[0, 0]) < 1e-8
    assert arm.gap_lengths(at(30.0))[0, 0] == pytest.approx(0.00198, abs=1e-5)
    assert arm.moment_arms(at(29.0))[0, 0] == pytest.approx(0.01063, abs=1e-5)
    assert arm.moment_arms(at(31.0))[0, 0] < 0.0


# ---------------------------------------------------------------------------
# Forward statics
# ---------------------------------------------------------------------------


def test_equilibrium_balances_every_hinge():
    arm = default_arm()
    for T in ([1.0, 0.0], [10.0, 0.0], [20.0, 5.0], [0.0, 7.0]):
        st = tendon_equilibrium(arm, T)
        net = arm.stiffness * (st.phi - arm.phi_rest) - np.sum(
            st.tensions * st.moment_arms, axis=0)
        assert st.residual < 1e-12
        assert np.max(np.abs(net)) < 1e-12
        assert np.all(st.phi >= arm.phi_min) and np.all(st.phi <= arm.phi_max)


def test_equilibrium_is_the_energy_minimum():
    """Compare with a general-purpose minimiser of the total energy."""
    arm = default_arm()
    T = np.array([8.0, 1.5])
    st = tendon_equilibrium(arm, T)

    def energy(phi):
        return (0.5 * np.sum(arm.stiffness * phi ** 2)
                + float(T @ arm.cable_lengths(phi)))

    def grad(phi):
        return arm.stiffness * phi + T @ arm.jacobian(phi)

    ref = minimize(energy, np.zeros(arm.n_joints), jac=grad, method="L-BFGS-B",
                   bounds=list(zip(arm.phi_min, arm.phi_max)),
                   options=dict(ftol=1e-15, gtol=1e-13, maxiter=10000))
    assert energy(st.phi) <= ref.fun + 1e-12
    assert np.max(np.abs(st.phi - ref.x)) < 1e-6


def test_small_units_bend_more():
    """k ~ s^2 and r ~ s, so a light pull bends each hinge ~ 1/s."""
    arm = default_arm()
    st = tendon_equilibrium(arm, [0.2, 0.0])
    assert np.all(np.diff(st.phi) > 0)
    s = SCALE ** -np.arange(arm.n_joints)
    ratio = st.phi * s
    assert np.max(ratio) / np.min(ratio) < 1.01
    # Strong pull: the tip hinges approach the stop but never reach it,
    # because the moment arm vanishes there first.
    st = tendon_equilibrium(arm, [300.0, 0.0])
    assert not st.at_limit.any()
    assert np.degrees(st.phi.max()) > 29.5


def test_per_gap_tensions():
    """A (C, J) tension profile is accepted; uniform equals per-cable."""
    arm = default_arm()
    a = tendon_equilibrium(arm, [10.0, 0.0])
    b = tendon_equilibrium(arm, np.array([[10.0] * arm.n_joints, [0.0] * arm.n_joints]))
    assert np.allclose(a.phi, b.phi, atol=1e-15)
    # Tension that decays toward the tip (capstan) bends the tip less
    decay = 10.0 * np.exp(-0.1 * np.cumsum(a.phi))
    c = tendon_equilibrium(arm, np.vstack([decay, np.zeros(arm.n_joints)]))
    assert c.phi[-1] < a.phi[-1]
    assert c.phi[0] == pytest.approx(a.phi[0], rel=0.05)


def test_negative_tension_is_rejected():
    arm = default_arm()
    with pytest.raises(ValueError):
        tendon_equilibrium(arm, [-1.0, 0.0])


def test_tension_for_total_bend():
    arm = default_arm()
    st = tension_for_total_bend(arm, math.radians(100.0))
    assert np.degrees(st.total_bend) == pytest.approx(100.0, abs=1e-8)
    other = tension_for_total_bend(arm, math.radians(100.0), cable=1)
    assert np.degrees(other.total_bend) == pytest.approx(-100.0, abs=1e-8)
    assert other.tensions[1, 0] == pytest.approx(st.tensions[0, 0], rel=1e-10)


# ---------------------------------------------------------------------------
# Inverse kinematics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", [(0.5, 0.0), (10.0, 0.0), (20.0, 5.0), (3.0, 40.0)])
def test_ik_round_trip(T):
    arm = default_arm()
    fwd = tendon_equilibrium(arm, T)
    ik = inverse_kinematics_elastic(arm, fwd.cable_lengths)
    print(f"[statics] IK round trip T={T}: recovered {ik.tensions}, "
          f"{ik.iterations} Newton steps")
    assert ik.reachable, ik.notes
    # A slack cable whose length equals its path is degenerate: a tension
    # of ~1e-8 N on it changes the lengths by less than 1e-10 m.
    assert np.allclose(ik.tensions, T, rtol=1e-6, atol=1e-6)
    assert np.max(np.abs(ik.phi - fwd.phi)) < 1e-9
    assert np.max(np.abs(ik.cable_lengths - fwd.cable_lengths)) < 1e-10
    assert list(ik.taut) == [t > 0 for t in T]


def test_ik_slack_and_uncontrolled_cables():
    arm = default_arm()
    L0 = arm.rest_cable_lengths
    ik = inverse_kinematics_elastic(arm, L0 + 0.001)
    assert np.all(ik.tensions == 0.0) and not ik.taut.any()
    assert np.max(np.abs(ik.phi)) < 1e-14
    # Only cable 0 controlled: cable 1 is left free
    ik = inverse_kinematics_elastic(arm, [L0[0] - 0.05, np.inf])
    assert ik.reachable and ik.tensions[1] == 0.0
    assert ik.cable_lengths[0] == pytest.approx(L0[0] - 0.05, abs=1e-10)
    # Shortening cable 0 lengthens cable 1, which then goes slack
    ik2 = inverse_kinematics_elastic(arm, [L0[0] - 0.05, ik.cable_lengths[1] + 1e-3])
    assert ik2.tensions[1] == 0.0
    assert np.allclose(ik2.phi, ik.phi, atol=1e-10)


def test_ik_unreachable_lengths():
    arm = default_arm()
    L0 = arm.rest_cable_lengths
    # Shorter than the fully closed arm allows
    ik = inverse_kinematics_elastic(arm, [L0[0] - 0.2, np.inf])
    assert not ik.reachable
    # Both cables shorter than straight: hinges cannot shorten both
    ik = inverse_kinematics_elastic(arm, [L0[0] - 0.01, L0[1] - 0.01])
    assert not ik.reachable


def test_tip_first_rule_misplaces_the_tip():
    """Same total bend, different distribution: the tip ends up elsewhere."""
    arm = default_arm()
    for deg in (100.0, 290.0):
        st = tension_for_total_bend(arm, math.radians(deg))
        phi_tf = tip_first_bend_distribution(math.radians(deg), arm.n_joints,
                                             math.radians(30.0))
        tip_tf = arm.points(phi_tf)[-1]
        miss = float(np.linalg.norm(tip_tf - st.tip))
        print(f"[statics] total bend {deg:.0f} deg: tip-first tip is "
              f"{miss * 1e3:.0f} mm from the elastic one")
        assert miss > 0.05


# ---------------------------------------------------------------------------
# MuJoCo
# ---------------------------------------------------------------------------


def test_self_similar_matches_the_export():
    _mujoco()
    a = TendonArm.from_mujoco(FIXTURE)
    b = default_arm()
    assert np.allclose(a.hinge_pos, b.hinge_pos, atol=1e-9)
    assert np.allclose(a.entry, b.entry, atol=1e-9)
    assert np.allclose(a.exit, b.exit, atol=1e-9)
    assert np.allclose(a.stiffness, b.stiffness, rtol=1e-5)   # XML has 6 decimals
    assert np.allclose(a.phi_max, b.phi_max) and np.allclose(a.phi_min, b.phi_min)
    assert np.allclose(a.fixed_length, b.fixed_length, atol=1e-9)


def test_geometry_matches_mujoco():
    mujoco = _mujoco()
    m = mujoco.MjModel.from_xml_path(str(FIXTURE))
    d = mujoco.MjData(m)
    arm = TendonArm.from_mujoco(m)
    rng = np.random.default_rng(0)
    for _ in range(10):
        phi = rng.uniform(arm.phi_min, arm.phi_max)
        d.qpos[:] = 0.0
        d.qpos[arm._mujoco_qposadr] = arm.to_mujoco_qpos(phi)
        mujoco.mj_forward(m, d)
        assert np.max(np.abs(arm.cable_lengths(phi) - d.ten_length)) < 1e-12
        ten_J = d.ten_J.reshape(m.ntendon, m.nv)[:, arm._mujoco_qposadr]
        assert np.max(np.abs(arm.jacobian(phi) - ten_J * arm._mujoco_sign)) < 1e-12
        # Hinge positions = origins of link2..linkN, (z, y) -> (x, y)
        assert np.max(np.abs(arm.points(phi)[1:-1] - d.xpos[2:, [2, 1]])) < 1e-12


def _settle(mujoco, m, tensions, t_end=10.0, dt=5e-4):
    m.opt.timestep = dt
    d = mujoco.MjData(m)
    d.ctrl[:] = tensions
    for _ in range(int(round(t_end / dt))):
        mujoco.mj_step(m, d)
    return d


@pytest.mark.parametrize("T", [(3.0, 0.0), (10.0, 0.0), (20.0, 5.0)])
def test_mujoco_free_curl_matches_statics(T):
    """Settled MuJoCo arm vs. eq. (3), and IK from MuJoCo's cable lengths."""
    mujoco = _mujoco()
    m = mujoco.MjModel.from_xml_path(str(FIXTURE))
    arm = TendonArm.from_mujoco(m)
    d = _settle(mujoco, m, T)
    assert np.max(np.abs(d.qvel)) < 1e-9
    phi_mj = arm.from_mujoco_qpos(d.qpos)
    st = tendon_equilibrium(arm, T)
    tip_mj = arm.points(phi_mj)[-1]
    print(f"[statics] MuJoCo T={T}: max hinge error "
          f"{np.degrees(np.max(np.abs(phi_mj - st.phi))):.1e} deg, "
          f"total bend {np.degrees(st.total_bend):.1f} deg")
    assert np.max(np.abs(phi_mj - st.phi)) < 1e-9
    assert np.linalg.norm(tip_mj - st.tip) < 1e-9
    ik = inverse_kinematics_elastic(arm, d.ten_length.copy())
    assert ik.reachable, ik.notes
    assert np.allclose(ik.tensions, T, rtol=1e-6, atol=1e-6)
    assert np.max(np.abs(ik.phi - phi_mj)) < 1e-8


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
