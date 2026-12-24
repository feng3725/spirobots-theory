"""
Tests for the 3-cable statics / IK with ball joints
(`spiral_robot/tendon_statics_3d.py`).

The arm is the design tool's default arm with 3 cables, built with
`TendonArm3D.self_similar` from the numbers of
tests/fixtures/spirob_default_3cable.xml.  The MuJoCo tests use the fixture
and are skipped when mujoco is not installed.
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
    TendonArm3D,
    inverse_kinematics_elastic_3d,
    tendon_equilibrium,
    tendon_equilibrium_3d,
)
from spiral_robot.tendon_statics_3d import (
    quat_to_rotvec, rotate, rotation_matrix, rotvec_to_quat,
)

FIXTURE = HERE / "fixtures" / "spirob_default_3cable.xml"
UNIT_HEIGHT = 0.045951152
SCALE = 1.096762681740216
ENTRY = (0.036394210, 0.016795002)   # (radius, z)
EXIT = (0.034423562, 0.042801474)


def default_arm(cone_deg: float = 30.0) -> TendonArm3D:
    return TendonArm3D.self_similar(
        n_units=24, unit_height=UNIT_HEIGHT, scale=SCALE, entry=ENTRY, exit=EXIT,
        stiffness=5.0, cone_limit=math.radians(cone_deg),
    )


def _energy(arm, T, theta):
    return (0.5 * float(np.sum(arm.stiffness * np.sum(theta ** 2, axis=1)))
            + float(T @ arm.cable_lengths(theta)))


# ---------------------------------------------------------------------------
# Rotations and geometry
# ---------------------------------------------------------------------------


def test_rotation_helpers():
    rng = np.random.default_rng(0)
    th = rng.normal(size=(5, 3))
    v = rng.normal(size=(5, 3))
    R = rotation_matrix(th)
    assert np.allclose(np.einsum("nij,nj->ni", R, v), rotate(th, v), atol=1e-14)
    assert np.allclose(np.einsum("nij,nkj->nik", R, R), np.eye(3), atol=1e-14)
    th = th / np.linalg.norm(th, axis=1, keepdims=True) * rng.uniform(0, 3, (5, 1))
    assert np.allclose(quat_to_rotvec(rotvec_to_quat(th)), th, atol=1e-12)
    # Small angles use the series branch
    small = np.array([[1e-6, -2e-6, 3e-7]])
    assert np.allclose(rotate(small, np.array([[0.0, 0.0, 1.0]])),
                       [[-2e-6, -1e-6, 1.0]], atol=1e-11)


def test_jacobian_matches_finite_differences():
    arm = default_arm()
    rng = np.random.default_rng(1)
    th = rng.normal(size=(arm.n_joints, 3)) * 0.15
    Jac = arm.jacobian(th)
    h = 1e-7
    for j in (0, 9, 22):
        for k in range(3):
            dt = np.zeros_like(th)
            dt[j, k] = h
            fd = (arm.cable_lengths(th + dt) - arm.cable_lengths(th - dt)) / (2 * h)
            assert np.allclose(fd, Jac[:, j, k], atol=1e-9)


def test_cables_at_120_degrees():
    arm = default_arm()
    az = np.degrees(np.arctan2(arm.entry[:, 0, 1], arm.entry[:, 0, 0]))
    assert np.allclose(np.sort(np.mod(az, 360.0)), [90.0, 210.0, 330.0])


# ---------------------------------------------------------------------------
# Forward statics
# ---------------------------------------------------------------------------


def test_one_cable_equals_the_planar_model():
    """Pulling the +y cable alone bends every joint about -x, exactly as the
    2-cable hinge model with the same holes."""
    arm = default_arm()
    planar = TendonArm.self_similar(
        n_units=24, unit_height=UNIT_HEIGHT, scale=SCALE,
        entry=(ENTRY[1], ENTRY[0]), exit=(EXIT[1], EXIT[0]),
        stiffness=5.0, phi_limit=math.radians(30.0),
    )
    for T in (1.0, 10.0, 30.0):
        st = tendon_equilibrium_3d(arm, np.array([T, 0.0, 0.0]))
        ref = tendon_equilibrium(planar, [T, 0.0])
        assert np.max(np.abs(st.theta[:, 0] + ref.phi)) < 1e-12
        assert np.max(np.abs(st.theta[:, 1:])) < 1e-12


def test_equilibrium_is_the_energy_minimum():
    arm = default_arm()
    T = np.array([8.0, 3.0, 1.0])
    st = tendon_equilibrium_3d(arm, T)
    assert st.residual < 1e-12 and st.below_grid and not st.at_limit.any()
    cons = [{"type": "ineq", "fun": (lambda x, j=j: arm.cone_limit[j] ** 2
                                     - np.sum(x.reshape(-1, 3)[j] ** 2))}
            for j in range(arm.n_joints)]
    ref = minimize(lambda x: _energy(arm, T, x.reshape(-1, 3)), np.zeros(3 * arm.n_joints),
                   method="SLSQP", constraints=cons, options=dict(maxiter=500, ftol=1e-15))
    assert _energy(arm, T, st.theta) <= ref.fun + 1e-12
    assert np.max(np.abs(st.theta - ref.x.reshape(-1, 3))) < 1e-5


def test_cone_limit_binds_with_a_kkt_multiplier():
    """With a 10 deg cone and a strong pull the joints sit on the cone, and
    the gradient there points straight out of it (nu >= 0)."""
    arm = default_arm(cone_deg=10.0)
    T = np.array([20.0, 20.0, 0.0])
    st = tendon_equilibrium_3d(arm, T)
    print(f"[3d] 10 deg cone, T = {T}: {int(st.at_limit.sum())} joints on the limit")
    assert st.at_limit.sum() >= 10
    on = st.at_limit
    assert np.allclose(np.linalg.norm(st.theta[on], axis=1), arm.cone_limit[on], atol=1e-12)
    assert np.all(st.limit_torque[on] > 0) and st.residual < 1e-12
    cons = [{"type": "ineq", "fun": (lambda x, j=j: arm.cone_limit[j] ** 2
                                     - np.sum(x.reshape(-1, 3)[j] ** 2))}
            for j in range(arm.n_joints)]
    ref = minimize(lambda x: _energy(arm, T, x.reshape(-1, 3)), st.theta.reshape(-1) * 0.5,
                   method="SLSQP", constraints=cons, options=dict(maxiter=1000, ftol=1e-15))
    assert _energy(arm, T, st.theta) <= ref.fun + 1e-10


def test_equal_pulls_leave_the_arm_straight():
    arm = default_arm()
    st = tendon_equilibrium_3d(arm, np.array([30.0, 30.0, 30.0]))
    assert np.max(np.abs(st.theta)) < 1e-12


# ---------------------------------------------------------------------------
# Inverse kinematics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("T", [(3.0, 0.0, 0.0), (10.0, 4.0, 0.0), (8.0, 3.0, 1.0), (0.0, 0.0, 10.0)])
def test_ik_round_trip(T):
    arm = default_arm()
    T = np.array(T)
    fwd = tendon_equilibrium_3d(arm, T)
    ik = inverse_kinematics_elastic_3d(arm, fwd.cable_lengths)
    print(f"[3d] IK T={T}: recovered {np.round(ik.tensions, 6)} in {ik.iterations} steps")
    assert ik.reachable, ik.notes
    assert np.allclose(ik.tensions, T, rtol=1e-5, atol=1e-5)
    assert np.max(np.abs(ik.theta - fwd.theta)) < 1e-8
    assert list(ik.taut) == [t > 0 for t in T]


def test_ik_slack_and_unreachable():
    arm = default_arm()
    L0 = arm.rest_cable_lengths
    ik = inverse_kinematics_elastic_3d(arm, L0 + 0.001)
    assert np.all(ik.tensions == 0.0) and np.max(np.abs(ik.theta)) < 1e-14
    ik = inverse_kinematics_elastic_3d(arm, [L0[0] - 0.05, np.inf, np.inf])
    assert ik.reachable and ik.tensions[1] == ik.tensions[2] == 0.0
    ik = inverse_kinematics_elastic_3d(arm, [L0[0] - 0.01, L0[1] - 0.01, L0[2] - 0.01])
    assert not ik.reachable


# ---------------------------------------------------------------------------
# MuJoCo
# ---------------------------------------------------------------------------


def test_self_similar_matches_the_export():
    pytest.importorskip("mujoco")
    a = TendonArm3D.from_mujoco(FIXTURE)
    b = default_arm()
    assert np.allclose(a.joint_pos, b.joint_pos, atol=1e-9)
    assert np.allclose(a.entry, b.entry, atol=1e-9)
    assert np.allclose(a.exit, b.exit, atol=1e-9)
    assert np.allclose(a.stiffness, b.stiffness, rtol=1e-5)
    assert np.allclose(a.cone_limit, b.cone_limit, atol=1e-8)


def test_geometry_matches_mujoco():
    mujoco = pytest.importorskip("mujoco")
    m = mujoco.MjModel.from_xml_path(str(FIXTURE))
    d = mujoco.MjData(m)
    arm = TendonArm3D.from_mujoco(m)
    rng = np.random.default_rng(2)
    for _ in range(5):
        th = rng.normal(size=(arm.n_joints, 3)) * 0.2
        d.qpos[:] = arm.to_mujoco_qpos(th, d.qpos)
        mujoco.mj_forward(m, d)
        assert np.max(np.abs(arm.cable_lengths(th) - d.ten_length)) < 1e-12
        assert np.max(np.abs(arm.points(th)[1:-1] - d.xpos[2:])) < 1e-12
        tj = d.ten_J.reshape(m.ntendon, m.nv)
        R = rotation_matrix(th)
        Js = arm.jacobian_spatial(th)
        for j in range(arm.n_joints):
            a = int(m.jnt_dofadr[j])
            assert np.max(np.abs(Js[:, j] - tj[:, a:a + 3] @ R[j].T)) < 1e-12


def test_mujoco_free_curl_matches_statics():
    mujoco = pytest.importorskip("mujoco")
    sys.path.insert(0, str(HERE.parent))
    from check_tendon_statics_3d_mujoco import settle

    m = mujoco.MjModel.from_xml_path(str(FIXTURE))
    arm = TendonArm3D.from_mujoco(m)
    T = np.array([10.0, 4.0, 0.0])
    d = settle(mujoco, m, T)
    th = arm.from_mujoco_qpos(d.qpos)
    st = tendon_equilibrium_3d(arm, T)
    print(f"[3d] MuJoCo T={T}: joint error {np.degrees(np.max(np.abs(th - st.theta))):.1e} deg")
    assert np.max(np.abs(th - st.theta)) < 1e-9
    ik = inverse_kinematics_elastic_3d(arm, d.ten_length.copy())
    assert ik.reachable, ik.notes
    assert np.allclose(ik.tensions, T, rtol=1e-5, atol=1e-5)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
