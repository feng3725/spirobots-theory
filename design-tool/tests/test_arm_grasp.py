"""
Tests for the SpiRob grip model (`spiral_robot/arm_grasp.py`).

The arm is the design tool's default arm, built with `TendonArm.self_similar`
from the numbers of tests/fixtures/spirob_default_2cable.xml (hexagonal unit
outline included).  The MuJoCo test uses the fixture itself and is skipped
when mujoco is not installed.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np
import pytest

from spiral_robot import (
    TendonArm,
    circle_clearance,
    free_object_equilibrium,
    unit_outlines,
    wrap_equilibrium,
)

FIXTURE = HERE / "fixtures" / "spirob_default_2cable.xml"
SCALE = 1.096762681740216
UNIT_HEIGHT = 0.045951152
# Root unit outline in its frame (x along the arm, y lateral), m
OUTLINE = np.array([
    [0.0, 0.0], [0.019313662, -0.041852062], [0.042121784, -0.041852062],
    [0.045951153, 0.0], [0.042121784, 0.041852062], [0.019313662, 0.041852062],
])


def default_arm() -> TendonArm:
    return TendonArm.self_similar(
        n_units=24, unit_height=UNIT_HEIGHT, scale=SCALE,
        entry=(0.016795002, 0.036394210), exit=(0.042801474, 0.034423562),
        stiffness=5.0, phi_limit=math.radians(30.0), outline=OUTLINE,
    )


def beside_unit(arm: TendonArm, unit: int, radius: float, gap: float = 0.002) -> np.ndarray:
    poly = unit_outlines(arm, np.zeros(arm.n_joints))[unit]
    return np.array([0.5 * (poly[:, 0].min() + poly[:, 0].max()),
                     poly[:, 1].max() + gap + radius])


def _moment(a: np.ndarray, f: np.ndarray) -> float:
    return float(a[0] * f[1] - a[1] * f[0])


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------


def test_outline_follows_the_chain():
    arm = default_arm()
    phi = np.zeros(arm.n_joints)
    polys = unit_outlines(arm, phi)
    # Unit i+1's proximal vertex sits on hinge i, which is unit i's distal vertex
    hinges = arm.points(phi)[1:-1]
    assert np.allclose(polys[1:, 0], hinges, atol=1e-12)
    assert np.allclose(polys[:-1, 3], hinges, atol=1e-12)


def test_outline_from_mujoco_matches_the_self_similar_arm():
    pytest.importorskip("mujoco")
    a = TendonArm.from_mujoco(FIXTURE)
    b = default_arm()
    assert a.outline.shape == b.outline.shape
    assert np.allclose(a.outline, b.outline, atol=1e-9)


def test_clockwise_outline_is_reoriented():
    arm = default_arm()
    flipped = TendonArm.self_similar(
        n_units=24, unit_height=UNIT_HEIGHT, scale=SCALE,
        entry=(0.016795002, 0.036394210), exit=(0.042801474, 0.034423562),
        stiffness=5.0, phi_limit=math.radians(30.0), outline=OUTLINE[::-1],
    )
    phi = np.full(arm.n_joints, 0.2)
    c = beside_unit(arm, 9, 0.03)
    assert np.allclose(circle_clearance(flipped, phi, c, 0.03).gap,
                       circle_clearance(arm, phi, c, 0.03).gap, atol=1e-15)


def test_clearance_gradient_matches_finite_differences():
    arm = default_arm()
    rng = np.random.default_rng(3)
    center = beside_unit(arm, 9, 0.03)
    h = 1e-7
    for _ in range(3):
        phi = rng.uniform(0.0, 0.4, arm.n_joints)
        cl = circle_clearance(arm, phi, center, 0.03)
        for j in (0, 5, 12, 20):
            dp = np.zeros(arm.n_joints)
            dp[j] = h
            fd = (circle_clearance(arm, phi + dp, center, 0.03).gap
                  - circle_clearance(arm, phi - dp, center, 0.03).gap) / (2 * h)
            assert np.allclose(fd, cl.d_phi[:, j], atol=1e-8)
        for e in np.eye(2):
            fd = (circle_clearance(arm, phi, center + h * e, 0.03).gap
                  - circle_clearance(arm, phi, center - h * e, 0.03).gap) / (2 * h)
            assert np.allclose(fd, cl.d_center @ e, atol=1e-8)


def test_clearance_is_negative_inside():
    arm = default_arm()
    phi = np.zeros(arm.n_joints)
    poly = unit_outlines(arm, phi)[0]
    inside = poly.mean(axis=0)
    cl = circle_clearance(arm, phi, inside, 0.001)
    assert cl.gap[0] < -0.001


# ---------------------------------------------------------------------------
# Wrap on a fixed object
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("unit, radius, tension", [(9, 0.030, 20.0), (10, 0.025, 20.0)])
def test_wrap_satisfies_the_hinge_moment_balance(unit, radius, tension):
    """Eq. (1): cable minus spring torque + stops + contact moments = 0."""
    arm = default_arm()
    w = wrap_equilibrium(arm, [tension, 0.0], beside_unit(arm, unit, radius), radius)
    print(f"[grasp] R {radius * 1e3:.0f} mm beside unit {unit}, {tension:g} N: "
          f"units {w.in_contact.tolist()}, total {w.total_normal_force:.3f} N")
    assert w.converged, w.notes
    assert np.min(w.gap[1:]) > -1e-9
    # Forces only where a unit touches
    assert np.all(w.gap[w.contact_force > 0] < 1e-7)
    hinges = arm.points(w.phi)[1:-1]
    for j in range(arm.n_joints):
        m = w.hinge_torque[j] + w.stop_torque[j]
        for i in range(j + 1, arm.n_units):
            m += _moment(w.point[i] - hinges[j], -w.contact_force[i] * w.normal[i])
        assert abs(m) < 1e-6
    # The arm squeezes: a few newtons, not the T / mu of the belt formula
    assert 1.0 < w.total_normal_force < tension


def test_wrap_without_contact_is_the_free_curl():
    """An object far from the arm changes nothing."""
    arm = default_arm()
    w = wrap_equilibrium(arm, [10.0, 0.0], np.array([0.0, -0.5]), 0.02, steps=5)
    assert w.total_normal_force == 0.0
    assert np.max(np.abs(w.phi - w.statics.phi)) < 1e-6


def test_wrap_rejects_overlap():
    arm = default_arm()
    with pytest.raises(ValueError):
        wrap_equilibrium(arm, [10.0, 0.0], beside_unit(arm, 9, 0.03, gap=-0.01), 0.03)


# ---------------------------------------------------------------------------
# Free object
# ---------------------------------------------------------------------------


def test_released_object_has_no_equilibrium_near_the_wrap():
    arm = default_arm()
    c = beside_unit(arm, 9, 0.03)
    w = wrap_equilibrium(arm, [20.0, 0.0], c, 0.03)
    fr = free_object_equilibrium(arm, [20.0, 0.0], 0.03, c, w.phi)
    assert not fr.held
    assert fr.displacement > 0.01


def test_object_loaded_with_the_reaction_stays():
    """Loading the object with minus the arm's push reproduces the wrap."""
    arm = default_arm()
    c = beside_unit(arm, 10, 0.025)
    w = wrap_equilibrium(arm, [20.0, 0.0], c, 0.025)
    fr = free_object_equilibrium(arm, [20.0, 0.0], 0.025, c, w.phi, load=-w.force_on_object)
    assert fr.held, fr.notes
    assert fr.displacement < 1e-6
    assert np.allclose(fr.contact_force, w.contact_force, atol=1e-6)


# ---------------------------------------------------------------------------
# MuJoCo
# ---------------------------------------------------------------------------


def test_wrap_matches_mujoco():
    mujoco = pytest.importorskip("mujoco")
    sys.path.insert(0, str(HERE.parent))
    from check_arm_grasp_mujoco import (
        build_scene, mujoco_wrap, place_beside_unit, unit_contact_forces,
    )

    arm = TendonArm.from_mujoco(FIXTURE)
    R, T = 0.025, 20.0
    c = place_beside_unit(arm, 10, R)
    w = wrap_equilibrium(arm, [T, 0.0], c, R)
    m = build_scene(c, R)
    d = mujoco_wrap(arm, m, T)
    phi_mj = arm.from_mujoco_qpos(d.qpos)
    N_mj = unit_contact_forces(m, d, arm.n_units)
    print(f"[grasp] MuJoCo: forces {np.round(N_mj[N_mj > 0], 3)}, model "
          f"{np.round(w.contact_force[w.contact_force > 0], 3)} N")
    assert np.max(np.abs(phi_mj - w.phi)) < math.radians(0.05)
    assert np.max(np.abs(N_mj - w.contact_force)) < 0.05
    assert abs(N_mj.sum() - w.total_normal_force) < 0.01 * w.total_normal_force
    assert mujoco is not None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
