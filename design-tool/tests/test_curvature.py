"""
Regression tests for the exact curvature of a variable-pitch spiral.

The curvature of a spiral whose pitch varies along the curve is

    kappa = (1 + b^2 - db/dtheta) / (r * (1 + b^2)^(3/2))

The `db/dtheta` term vanishes for the constant-pitch log spiral, where
this reduces to the paper's `kappa = 1/(r*sqrt(1+b^2))`.  For a
varying pitch the term does not vanish, and dropping it (as the
formula `kappa = sin(psi)/r` does) misreports the curvature by tens of
percent.

These tests check the reported curvature against an *independent*
finite-difference curvature computed from the sampled Cartesian curve,
so they would catch the error regardless of how the closed form is
derived.

Run from the design-tool/ folder:
    python -m pytest tests/test_curvature.py -v
or
    python tests/test_curvature.py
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
    sample_arc_length_spiral,
    sample_generalized_spiral,
    spiral_family,
)


def _fd_curvature(x: np.ndarray, y: np.ndarray, param: np.ndarray) -> np.ndarray:
    """Curvature by 4th-order finite differences on the sampled curve.

    The samples are uniformly spaced in `param` (theta for the polar
    parameterizations, s for the arc-length one), so a 4th-order
    central stencil applies directly.  A 2nd-order stencil would leave
    ~1e-4 of truncation error, which is too coarse to distinguish the
    exact curvature formula from a slightly wrong one.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    p = np.asarray(param, dtype=float)
    h = float(p[1] - p[0])

    def d1(v: np.ndarray) -> np.ndarray:
        out = np.empty_like(v)
        out[2:-2] = (v[0:-4] - 8.0 * v[1:-3] + 8.0 * v[3:-1] - v[4:]) / (12.0 * h)
        out[0] = (-3.0 * v[0] + 4.0 * v[1] - v[2]) / (2.0 * h)
        out[1] = (v[0] - 8.0 * v[1] + 8.0 * v[2] - v[3]) / (12.0 * h)
        out[-1] = (3.0 * v[-1] - 4.0 * v[-2] + v[-3]) / (2.0 * h)
        out[-2] = (v[-4] - 8.0 * v[-3] + 8.0 * v[-2] - v[-1]) / (12.0 * h)
        return out

    def d2(v: np.ndarray) -> np.ndarray:
        out = np.empty_like(v)
        out[2:-2] = (
            -v[0:-4] + 16.0 * v[1:-3] - 30.0 * v[2:-2] + 16.0 * v[3:-1] - v[4:]
        ) / (12.0 * h * h)
        out[0] = (2.0 * v[0] - 5.0 * v[1] + 4.0 * v[2] - v[3]) / (h * h)
        out[1] = (v[0] - 16.0 * v[1] + 30.0 * v[2] - 16.0 * v[3] + v[4]) / (12.0 * h * h)
        out[-1] = (2.0 * v[-1] - 5.0 * v[-2] + 4.0 * v[-3] - v[-4]) / (h * h)
        out[-2] = (v[-5] - 16.0 * v[-4] + 30.0 * v[-3] - 16.0 * v[-2] + v[-1]) / (12.0 * h * h)
        return out

    dx, dy = d1(x), d1(y)
    ddx, ddy = d2(x), d2(y)
    num = dx * ddy - dy * ddx
    den = (dx * dx + dy * dy) ** 1.5
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0.0, num / den, 0.0)


def _rel_err(a: np.ndarray, b: np.ndarray) -> float:
    scale = np.maximum(np.abs(b), 1e-12)
    return float(np.max(np.abs(a - b) / scale))


# ---------------------------------------------------------------------------
# b(theta) parameterization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "b_fn,label",
    [
        (lambda t: 0.5, "constant"),
        (lambda t: 0.5 + 0.2 * math.sin(t), "sinusoidal"),
        (lambda t: 0.3 + 0.5 * t, "linear"),
        (lambda t: 0.8 * math.exp(-0.5 * t), "decaying"),
    ],
)
def test_generalized_spiral_curvature_matches_finite_difference(b_fn, label):
    """The reported curvature must match a finite-difference curvature."""
    n = 4001
    t0, t1 = 0.0, 4.0 * math.pi
    gen = sample_generalized_spiral(
        a=0.005, b=b_fn, theta_start=t0, theta_end=t1, dtheta=(t1 - t0) / (n - 1)
    )
    g = gen.as_arrays()
    k_fd = _fd_curvature(g["x"], g["y"], g["theta"])
    err = _rel_err(g["kappa"][50:-50], k_fd[50:-50])
    print(f"[curvature] b(theta) {label}: max rel err = {err:.2e}")
    assert err < 1e-4, f"curvature wrong for {label} profile: {err:.2e}"


def test_constant_pitch_curvature_is_the_paper_formula():
    """For constant b, kappa must be exactly 1/(r*sqrt(1+b^2))."""
    b_val = 0.8
    gen = sample_generalized_spiral(
        a=0.005, b=b_val, theta_start=0.0, theta_end=4.0 * math.pi, dtheta=math.pi / 400
    )
    g = gen.as_arrays()
    expected = 1.0 / (g["r"] * math.sqrt(1.0 + b_val * b_val))
    err = _rel_err(g["kappa"], expected)
    print(f"[curvature] constant-pitch vs paper formula: {err:.2e}")
    assert err < 1e-12, f"constant-pitch curvature drifted: {err:.2e}"


def test_curvature_detects_a_varying_pitch():
    """A varying pitch must change the curvature away from sin(psi)/r.

    This is the direct regression guard: with the old formula the
    curvature ignored db/dtheta entirely and equalled 1/(r*sqrt(1+b^2))
    for *every* profile.
    """
    b_val = 0.5
    gen = sample_generalized_spiral(
        a=0.005, b=lambda t: b_val + 0.4 * t, theta_start=0.0,
        theta_end=4.0 * math.pi, dtheta=math.pi / 400,
    )
    g = gen.as_arrays()
    old_formula = 1.0 / (g["r"] * np.sqrt(1.0 + g["b"] ** 2))
    err_old = _rel_err(old_formula, g["kappa"])
    print(f"[curvature] old formula vs module: {err_old:.2e}")
    assert err_old > 1e-2, (
        "the reported curvature still ignores db/dtheta; "
        "the exact formula is not being used"
    )


# ---------------------------------------------------------------------------
# b(s) parameterization
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "b_fn,label",
    [
        (lambda s: 0.5, "constant"),
        (lambda s: 0.5 - 2.0 * s, "decreasing"),
        (lambda s: 0.3 + 3.0 * s, "increasing"),
    ],
)
def test_arc_length_spiral_curvature_matches_finite_difference(b_fn, label):
    """The arc-length parameterization must also report the exact curvature.

    Here the pitch is b(s), so db/dtheta has to be obtained from db/ds
    via ds/dtheta = r*sqrt(1+b^2).
    """
    res = sample_arc_length_spiral(
        b_of_s=b_fn, r0=0.005, theta0=0.0, s_max=0.1, ds=0.1 / 4000
    )
    k_fd = _fd_curvature(res.x, res.y, res.s)
    err = _rel_err(res.kappa[20:-20], k_fd[20:-20])
    print(f"[curvature] b(s) {label}: max rel err = {err:.2e}")
    assert err < 1e-4, f"arc-length curvature wrong for {label}: {err:.2e}"


# ---------------------------------------------------------------------------
# The spiral families share the same machinery
# ---------------------------------------------------------------------------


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
def test_family_curvature_matches_finite_difference(name, shape, theta_start):
    """Each family's closed-form curvature must match finite differences."""
    fam = spiral_family.family_by_name(name, shape)
    theta_end = 4.0 * math.pi
    n = 4001
    a = spiral_family.normalize_scale(fam, theta_start, theta_end, 0.1, n)
    smp = spiral_family.sample_family(fam, a, theta_start, theta_end, n)
    k_fd = _fd_curvature(smp.x, smp.y, smp.theta)
    err = _rel_err(smp.kappa[50:-50], k_fd[50:-50])
    print(f"[curvature] family {name}: max rel err = {err:.2e}")
    assert err < 1e-4, f"family {name} curvature wrong: {err:.2e}"


def test_logarithmic_family_curvature_is_the_paper_formula():
    """The log family must reproduce the paper's kappa exactly."""
    b_val = 0.8
    fam = spiral_family.family_by_name("logarithmic", b_val)
    smp = spiral_family.sample_family(fam, 0.005, 0.0, 4.0 * math.pi, 401)
    expected = 1.0 / (smp.r * math.sqrt(1.0 + b_val * b_val))
    err = _rel_err(smp.kappa, expected)
    print(f"[curvature] log family vs paper formula: {err:.2e}")
    assert err < 1e-12, f"log family curvature drifted: {err:.2e}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
