"""
Tests for the generalized spiral families (innovation #2).

The question these tests address: is the logarithmic spiral the right
family for a cable-driven spiral arm, or does another classical spiral
dominate it?

Every family is written in the common form `r(theta) = a*f(theta; shape)`,
so each can be normalized to a common arc length and compared fairly.

Covered here:

  * closed-form geometry: radius, curvature and tangent angle,
  * the logarithmic family reproducing the paper's kappa = 1/(r*sqrt(1+b^2)),
  * the arc-length constant agreeing with adaptive quadrature,
  * cross-validation against the generic b(theta) integrator in
    `variable_spiral.py` (two independent code paths),
  * the comparison machinery: normalization, metrics, Pareto front,
  * domain errors.

Run from the design-tool/ folder:
    python -m pytest tests/test_spiral_family.py -v
or
    python tests/test_spiral_family.py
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
    arc_length_constant,
    compare_families,
    family_by_name,
    family_catalog,
    family_landscape,
    family_metrics,
    normalize_scale,
    pareto_front,
    sample_family,
)
from spiral_robot.variable_spiral import sample_generalized_spiral

THETA_END = 4.0 * math.pi


# ---------------------------------------------------------------------------
# Closed-form geometry
# ---------------------------------------------------------------------------


def test_logarithmic_family_reproduces_the_paper_formulas():
    """r = a*exp(b*theta), kappa = 1/(r*sqrt(1+b^2)), psi = atan(1/b)."""
    a, b = 0.005, 0.8
    fam = family_by_name("logarithmic", b)
    smp = sample_family(fam, a, 0.0, THETA_END, 401)

    expected_r = a * np.exp(b * smp.theta)
    assert np.max(np.abs(smp.r - expected_r) / expected_r) < 1e-12

    expected_kappa = 1.0 / (smp.r * math.sqrt(1.0 + b * b))
    assert np.max(np.abs(smp.kappa - expected_kappa) / expected_kappa) < 1e-12

    expected_psi = math.atan(1.0 / b)
    assert np.max(np.abs(smp.psi - expected_psi)) < 1e-12


def test_archimedean_family_has_the_expected_radius():
    """r = a*(1 + c*theta) must be exactly linear in theta."""
    a, c = 0.01, 0.5
    fam = family_by_name("archimedean", c)
    smp = sample_family(fam, a, 0.0, THETA_END, 101)
    expected = a * (1.0 + c * smp.theta)
    assert np.max(np.abs(smp.r - expected) / expected) < 1e-12


def test_fermat_family_has_the_expected_radius():
    """r = a*sqrt(theta)."""
    a = 0.01
    fam = family_by_name("fermat")
    smp = sample_family(fam, a, 0.05, THETA_END, 101)
    expected = a * np.sqrt(smp.theta)
    assert np.max(np.abs(smp.r - expected) / expected) < 1e-12


def test_lituus_family_has_the_expected_radius():
    """r = a/theta."""
    a = 0.01
    fam = family_by_name("lituus")
    smp = sample_family(fam, a, 0.05, THETA_END, 101)
    expected = a / smp.theta
    assert np.max(np.abs(smp.r - expected) / expected) < 1e-12


def test_algebraic_family_has_the_expected_radius():
    """r = a*theta**k."""
    a, k = 0.01, 1.5
    fam = family_by_name("algebraic", k)
    smp = sample_family(fam, a, 0.05, THETA_END, 101)
    expected = a * smp.theta ** k
    assert np.max(np.abs(smp.r - expected) / expected) < 1e-12


def test_curvature_is_positive_and_finite_for_every_family():
    for name, shape, t0 in [
        ("logarithmic", 0.8, 0.0),
        ("archimedean", 0.6, 0.0),
        ("fermat", 0.0, 0.05),
        ("lituus", 0.0, 0.05),
        ("algebraic", 0.8, 0.05),
    ]:
        fam = family_by_name(name, shape)
        smp = sample_family(fam, 0.01, t0, THETA_END, 401)
        assert np.all(np.isfinite(smp.kappa)), name
        assert np.all(smp.kappa > 0.0), name


# ---------------------------------------------------------------------------
# Arc length and normalization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,shape,theta_start",
    [
        ("logarithmic", 0.8, 0.0),
        ("logarithmic", 0.15, 0.0),
        ("archimedean", 0.6, 0.0),
        ("fermat", 0.0, 0.05),
        ("lituus", 0.0, 0.05),
        ("algebraic", 0.8, 0.05),
    ],
)
def test_arc_length_matches_adaptive_quadrature(name, shape, theta_start):
    """The trapezoidal arc length must agree with adaptive quadrature."""
    fam = family_by_name(name, shape)
    c_quad = arc_length_constant(fam, theta_start, THETA_END)
    a = normalize_scale(fam, theta_start, THETA_END, 0.1, 4001)
    smp = sample_family(fam, a, theta_start, THETA_END, 4001)
    err = abs(a * c_quad - smp.total_length) / smp.total_length
    print(f"[family] {name}: arc length rel err = {err:.2e}")
    assert err < 1e-4, f"{name} arc length wrong: {err:.2e}"


@pytest.mark.parametrize(
    "name,shape,theta_start",
    [
        ("logarithmic", 0.8, 0.0),
        ("archimedean", 0.6, 0.0),
        ("fermat", 0.0, 0.05),
        ("lituus", 0.0, 0.05),
        ("algebraic", 0.8, 0.05),
    ],
)
def test_normalized_length_is_exact(name, shape, theta_start):
    """After normalization the sampled arc length is the requested one."""
    fam = family_by_name(name, shape)
    target = 0.1
    a = normalize_scale(fam, theta_start, THETA_END, target, 4001)
    smp = sample_family(fam, a, theta_start, THETA_END, 4001)
    assert smp.total_length == pytest.approx(target, rel=1e-9)


# ---------------------------------------------------------------------------
# Cross-validation against the generic b(theta) integrator
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name,shape,theta_start,tol",
    [
        ("logarithmic", 0.8, 0.0, 1e-9),
        ("logarithmic", 0.15, 0.0, 1e-9),
        ("archimedean", 0.6, 0.0, 1e-3),
        ("fermat", 0.0, 0.05, 1e-3),
        ("lituus", 0.0, 0.05, 1e-3),
        ("algebraic", 0.8, 0.05, 1e-3),
    ],
)
def test_family_matches_the_generic_pitch_integrator(name, shape, theta_start, tol):
    """The closed form and the generic integrator must agree.

    The pitch of a family is b_eff(theta) = f'(theta)/f(theta), so
    feeding that to `sample_generalized_spiral` must reproduce the
    family exactly.  This validates two independent code paths.
    """
    fam = family_by_name(name, shape)
    n = 2401
    a = normalize_scale(fam, theta_start, THETA_END, 0.1, n)
    smp = sample_family(fam, a, theta_start, THETA_END, n)

    def b_eff(t, ff=fam):
        return ff.df(t) / ff.f(t)

    gen = sample_generalized_spiral(
        a=a * fam.f(theta_start), b=b_eff, theta_start=theta_start,
        theta_end=THETA_END, dtheta=(THETA_END - theta_start) / (n - 1),
    )
    g = gen.as_arrays()
    m = min(len(g["r"]), len(smp.r))
    err = np.max(np.abs(g["r"][:m] - smp.r[:m]) / smp.r[:m])
    print(f"[family] {name} vs generic integrator: rel err = {err:.2e}")
    assert err < tol, f"{name} disagrees with the generic integrator: {err:.2e}"


# ---------------------------------------------------------------------------
# Metrics and comparison
# ---------------------------------------------------------------------------


def test_family_metrics_are_well_formed():
    fam = family_by_name("logarithmic", 0.5)
    met = family_metrics(fam, 0.0, THETA_END, 0.1, 801)
    assert met.total_length == pytest.approx(0.1, rel=1e-9)
    assert met.area_enclosed > 0.0
    assert met.r_max > met.r_min > 0.0
    assert met.kappa_max > 0.0
    assert met.min_bend_radius == pytest.approx(1.0 / met.kappa_max, rel=1e-12)
    assert 0.0 < met.fill_ratio <= 1.0


def test_compare_families_uses_a_common_length():
    """Every family must be compared at the same arc length."""
    specs = [
        ("logarithmic", 0.2), ("logarithmic", 0.8), ("archimedean", 0.6),
        ("fermat", 0.0), ("lituus", 0.0), ("algebraic", 1.0),
    ]
    rows = compare_families(specs, 0.05, THETA_END, 0.1, 1201)
    assert len(rows) == len(specs)
    for row in rows:
        assert row.total_length == pytest.approx(0.1, rel=1e-9)


def test_landscape_covers_the_families():
    land = family_landscape(0.05, THETA_END, 0.1, n_samples=401)
    assert len(land) > 0
    names = {row.family for row in land}
    assert "logarithmic" in names
    assert "archimedean" in names
    for row in land:
        assert row.total_length == pytest.approx(0.1, rel=1e-9)


def test_pareto_front_keeps_only_non_dominated_points():
    class P:
        def __init__(self, x, y):
            self.x = x
            self.y = y

    pts = [P(1.0, 1.0), P(2.0, 0.5), P(0.5, 2.0), P(1.5, 1.5)]
    front = pareto_front(pts, [("x", True), ("y", True)])
    got = sorted((p.x, p.y) for p in front)
    # (1.0, 1.0) is dominated by (1.5, 1.5).  The other three are mutually
    # non-dominated: each trades one objective for the other.
    assert got == [(0.5, 2.0), (1.5, 1.5), (2.0, 0.5)]


def test_pareto_front_handles_minimization():
    class P:
        def __init__(self, x, y):
            self.x = x
            self.y = y

    # Maximize x, minimize y.  (1,5) is dominated by (2,4), and (2,4) is
    # dominated by (3,1); only (3,1) survives.
    pts = [P(1.0, 5.0), P(2.0, 4.0), P(3.0, 1.0)]
    front = pareto_front(pts, [("x", True), ("y", False)])
    got = sorted((p.x, p.y) for p in front)
    assert got == [(3.0, 1.0)]


def test_pareto_front_on_real_families():
    rows = compare_families(
        [("logarithmic", 0.2), ("logarithmic", 0.8), ("archimedean", 0.6),
         ("fermat", 0.0), ("lituus", 0.0), ("algebraic", 1.0)],
        0.05, THETA_END, 0.1, 801,
    )
    front = pareto_front(rows, [("area_enclosed", True), ("kappa_max", False)])
    assert 0 < len(front) <= len(rows)
    # Every non-front point must be dominated by some front point.
    for row in rows:
        if row in front:
            continue
        assert any(
            other.area_enclosed >= row.area_enclosed
            and other.kappa_max <= row.kappa_max
            and (other.area_enclosed > row.area_enclosed
                 or other.kappa_max < row.kappa_max)
            for other in front
        )


# ---------------------------------------------------------------------------
# Errors and catalog
# ---------------------------------------------------------------------------


def test_unknown_family_raises():
    with pytest.raises(ValueError):
        family_by_name("nonesuch")


def test_families_with_an_origin_singularity_reject_theta_zero():
    for name in ("fermat", "lituus", "algebraic"):
        fam = family_by_name(name)
        with pytest.raises(ValueError):
            sample_family(fam, 0.01, 0.0, THETA_END, 101)


def test_invalid_arguments_raise():
    fam = family_by_name("logarithmic", 0.5)
    with pytest.raises(ValueError):
        sample_family(fam, -1.0, 0.0, THETA_END, 101)
    with pytest.raises(ValueError):
        sample_family(fam, 0.01, THETA_END, 0.0, 101)
    with pytest.raises(ValueError):
        sample_family(fam, 0.01, 0.0, THETA_END, 1)
    with pytest.raises(ValueError):
        normalize_scale(fam, 0.0, THETA_END, -1.0)


def test_family_catalog_lists_every_family():
    catalog = family_catalog()
    names = {row["name"] for row in catalog}
    assert names == {"logarithmic", "archimedean", "fermat", "lituus", "algebraic"}
    for row in catalog:
        assert row["description"]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
