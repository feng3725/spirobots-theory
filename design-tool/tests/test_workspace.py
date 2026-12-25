"""
Tests for the planar workspace region integrals (workspace.py).

The closed boundary of the planar workspace is the tip locus followed by
its mirror image, reversed.  When the arm curls far enough the tip
locus passes back over the base axis and the closed boundary
self-intersects, so the area and the first moment have to be understood
as *region* integrals over the set of points with a non-zero winding
number, not as winding-weighted sums over the curve.

Covered here:

  * exact region integrals against analytic values,
  * agreement with Green's theorem on simple (non-self-intersecting)
    curves,
  * the non-zero winding fill rule on a figure eight,
  * the moment integral's per-segment closed form, including the
    splitting at the base axis where |y| is not differentiable,
  * workspace-level invariants: positive area and volume, symmetry of
    the region about the base axis, and a graspable disc that really
    lies inside the region.

Run from the design-tool/ folder:
    python -m pytest tests/test_workspace.py -v
or
    python tests/test_workspace.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np
import pytest

from spiral_robot import workspace as ws
from spiral_robot.kinematics import ArmGeometry


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _circle(r: float, n: int = 720) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.stack([r * np.cos(t), r * np.sin(t)], axis=1)


def _square(hx: float, hy: float) -> np.ndarray:
    return np.asarray([(hx, hy), (-hx, hy), (-hx, -hy), (hx, -hy)], dtype=float)


def _arm(n_units: int, b: float, length: float = 0.5) -> ArmGeometry:
    return ArmGeometry.from_total_length(
        total_length=length, b=b, n_units=n_units, dtheta=math.pi / 6.0
    )


# ---------------------------------------------------------------------------
# Region integrals against analytic values
# ---------------------------------------------------------------------------


def test_region_integrals_unit_square():
    area, moment, moment_x, moment_y = ws._region_integrals(_square(1.0, 1.0))
    assert area == pytest.approx(4.0, rel=1e-12)
    assert moment == pytest.approx(2.0, rel=1e-12)   # int |y| dA
    assert moment_x == pytest.approx(0.0, abs=1e-12)
    assert moment_y == pytest.approx(0.0, abs=1e-12)


def test_region_integrals_tall_rectangle():
    area, moment, _, _ = ws._region_integrals(_square(1.0, 2.0))
    assert area == pytest.approx(8.0, rel=1e-12)
    # int_{-2}^{2} |y| dy = 4, times the width 2.
    assert moment == pytest.approx(8.0, rel=1e-12)


def test_region_integrals_fill_is_unsigned():
    """Reversing the traversal must not change the filled region."""
    ccw = _square(1.0, 2.0)
    cw = ccw[::-1].copy()
    for curve in (ccw, cw):
        area, moment, _, _ = ws._region_integrals(curve)
        assert area == pytest.approx(8.0, rel=1e-12)
        assert moment == pytest.approx(8.0, rel=1e-12)


def test_region_integrals_translate():
    """The moments must follow a rigid translation of the region."""
    area, moment, moment_x, moment_y = ws._region_integrals(
        _square(1.0, 1.0) + np.array([3.0, 1.0])
    )
    assert area == pytest.approx(4.0, rel=1e-12)
    assert moment_x == pytest.approx(4.0 * 3.0, rel=1e-12)
    assert moment_y == pytest.approx(4.0 * 1.0, rel=1e-12)


def test_region_integrals_regular_polygon():
    """A regular n-gon has an exactly known area."""
    n = 720
    area, _, _, _ = ws._region_integrals(_circle(1.0, n))
    exact = 0.5 * n * math.sin(2.0 * math.pi / n)
    assert area == pytest.approx(exact, rel=1e-12)


def test_region_integrals_count_a_doubly_wound_region_once():
    """A doubly-covered region is filled once -- not twice, and not at all.

    Traversing the same circle twice gives every interior point a
    winding number of 2.  The three candidate conventions disagree
    completely here: the winding-weighted shoelace sum counts the
    region twice, the even-odd parity rule drops it entirely, and the
    non-zero winding rule used here counts it once.

    This is the case that distinguishes the region semantics from the
    old winding-weighted sums, so it is pinned explicitly.
    """
    circle = _circle(1.0, 720)
    twice = np.vstack([circle, circle])

    area, _, _, _ = ws._region_integrals(twice)
    assert area == pytest.approx(math.pi, rel=1e-3)

    # The shoelace sum would give 2 * pi * r^2 for the same curve.
    assert abs(ws._signed_area(twice)) == pytest.approx(2.0 * math.pi, rel=1e-3)

    # The point test uses the same rule, so the interior is inside.
    points = np.array([[0.0, 0.0], [0.5, 0.0], [2.0, 0.0]])
    assert ws._points_in_region(twice, points).tolist() == [True, True, False]


def test_region_integrals_figure_eight_fills_both_lobes():
    """The non-zero winding rule fills both lobes of a lemniscate.

    The two lobes are traversed in opposite directions, so the
    winding-weighted (shoelace) area cancels to zero while the filled
    region still has the full area.  This is exactly the situation the
    workspace boundary reaches when the tip locus curls past the base
    axis, and it is why the area metric cannot be a shoelace sum.
    """
    t = np.linspace(0.0, 2.0 * math.pi, 4000)
    lemniscate = np.stack([
        np.cos(t) / (1.0 + np.sin(t) ** 2),
        np.sin(t) * np.cos(t) / (1.0 + np.sin(t) ** 2),
    ], axis=1)
    area, _, _, _ = ws._region_integrals(lemniscate)
    assert area == pytest.approx(1.0, rel=1e-3)
    assert abs(ws._signed_area(lemniscate)) == pytest.approx(0.0, abs=1e-9)


def test_points_in_region_matches_region_integrals():
    """The point test and the area integral must use the same rule."""
    curve = _circle(1.0, 360)
    points = np.array([[0.0, 0.0], [0.5, 0.0], [2.0, 0.0]])
    assert ws._points_in_region(curve, points).tolist() == [True, True, False]


# ---------------------------------------------------------------------------
# Green's theorem cross-check
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("radius", [0.7, 1.3, 2.5])
def test_region_integrals_match_green_theorem(radius):
    """On a simple curve the region integrals equal Green's theorem."""
    curve = _circle(radius)
    area, moment, _, _ = ws._region_integrals(curve)
    assert area == pytest.approx(abs(ws._signed_area(curve)), rel=1e-9)
    assert moment == pytest.approx(abs(ws._first_moment_abs_y(curve)), rel=1e-9)


def test_first_moment_abs_y_axis_crossing_segment():
    """A segment running along the base axis must contribute its true moment.

    The integrand x |y| dy vanishes on the axis itself, but a segment
    that *starts* on the axis and runs downwards has |y| = -y along its
    whole length, and a segment that crosses the axis must be split
    there because |y| is not differentiable at y = 0.
    """
    # Triangle (0,0) -> (1,0) -> (0,1): area 1/2, int |y| dA = 1/6.
    triangle = np.asarray([(0.0, 0.0), (1.0, 0.0), (0.0, 1.0)])
    assert abs(ws._first_moment_abs_y(triangle)) == pytest.approx(1.0 / 6.0, rel=1e-12)
    area, moment, _, _ = ws._region_integrals(triangle)
    assert area == pytest.approx(0.5, rel=1e-12)
    assert moment == pytest.approx(1.0 / 6.0, rel=1e-12)

    # Mirror image below the axis: |y| is unchanged, so the moment must
    # be unchanged as well.
    mirrored = triangle * np.array([1.0, -1.0])
    assert abs(ws._first_moment_abs_y(mirrored)) == pytest.approx(1.0 / 6.0, rel=1e-12)


def test_first_moment_abs_y_rectangle_crossing_axis():
    """A rectangle straddling the axis: int |y| dA = width * height^2."""
    rect = _square(1.0, 2.0)
    # int_{-2}^{2} |y| dy = 4, times the width 2.
    assert abs(ws._first_moment_abs_y(rect)) == pytest.approx(8.0, rel=1e-12)


# ---------------------------------------------------------------------------
# Workspace-level invariants
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_units,b", [(6, 0.20), (10, 0.30), (14, 0.80)])
def test_workspace_metrics_are_positive(n_units, b):
    w = ws.planar_workspace(_arm(n_units, b), n_samples=241, inscribed_grid=48)
    assert w.metrics.area > 0.0
    assert w.metrics.volume > 0.0
    assert w.metrics.inscribed_diameter > 0.0


@pytest.mark.parametrize("n_units,b", [(6, 0.20), (10, 0.30), (14, 0.80)])
def test_workspace_region_is_symmetric_about_the_base_axis(n_units, b):
    """The boundary is the locus plus its mirror, so the region is symmetric."""
    w = ws.planar_workspace(_arm(n_units, b), n_samples=241, inscribed_grid=48)
    assert w.metrics.centroid[1] == pytest.approx(0.0, abs=1e-12)


def test_workspace_volume_matches_the_region_moment():
    """The solid of revolution has volume pi * int |y| dA."""
    w = ws.planar_workspace(_arm(10, 0.30), n_samples=241, inscribed_grid=48)
    _, moment, _, _ = ws._region_integrals(w.boundary)
    assert w.metrics.volume == pytest.approx(math.pi * moment, rel=1e-12)


def test_workspace_area_equals_the_region_area():
    w = ws.planar_workspace(_arm(10, 0.30), n_samples=241, inscribed_grid=48)
    area, _, _, _ = ws._region_integrals(w.boundary)
    assert w.metrics.area == pytest.approx(area, rel=1e-12)


def test_workspace_disc_lies_inside_the_region():
    """The graspable disc must be contained in the workspace region.

    A self-intersecting boundary has regions that are inside and
    regions that are outside, so the inscribed-disc search has to
    restrict its candidates to the enclosed region.
    """
    w = ws.planar_workspace(_arm(14, 0.80), n_samples=241, inscribed_grid=64)
    boundary = w.boundary
    x = boundary[:, 0]
    y = boundary[:, 1]
    gx = np.linspace(float(x.min()), float(x.max()), 160)
    gy = np.linspace(float(y.min()), float(y.max()), 160)
    gxx, gyy = np.meshgrid(gx, gy, indexing="ij")
    cand = np.stack([gxx.ravel(), gyy.ravel()], axis=1)
    dist = ws._point_polyline_distance(cand, boundary)
    inside = ws._points_in_region(boundary, cand)
    usable = dist[inside]
    if usable.size:
        # The reported radius may not exceed what actually fits.
        assert w.metrics.inscribed_diameter <= 2.0 * float(usable.max()) * 1.05


def test_workspace_area_grows_with_the_reach():
    """A longer arm at the same pitch encloses more area."""
    small = ws.planar_workspace(_arm(10, 0.30, length=0.30), n_samples=121, inscribed_grid=32)
    large = ws.planar_workspace(_arm(10, 0.30, length=0.60), n_samples=121, inscribed_grid=32)
    assert large.metrics.area > small.metrics.area
    assert large.metrics.volume > small.metrics.volume


# ---------------------------------------------------------------------------
# Self-intersection bookkeeping
# ---------------------------------------------------------------------------


def test_self_intersection_count_matches_a_known_curve():
    """A bow tie has exactly one crossing."""
    bowtie = np.asarray([(0.0, 0.0), (1.0, 1.0), (1.0, 0.0), (0.0, 1.0)])
    assert len(ws._self_intersections(bowtie)) == 1
    points = ws._self_intersection_points(bowtie)
    assert points.shape == (1, 2)
    assert points[0] == pytest.approx([0.5, 0.5], abs=1e-12)


def test_simple_curve_has_no_self_intersections():
    assert len(ws._self_intersections(_circle(1.0, 200))) == 0


def test_self_intersecting_workspace_reports_crossings():
    """With the tip at the small end, a tapered arm's locus stays simple for
    dtheta = 30 deg; a nearly Archimedean arm with 60 deg units, which coils
    through more than a full turn, does cross itself."""
    arm = ArmGeometry.from_total_length(0.5, 0.02, 10, math.pi / 3.0)
    w = ws.planar_workspace(arm, n_samples=241, inscribed_grid=32)
    assert w.metrics.n_self_intersections > 0
    assert ws.planar_workspace(_arm(14, 0.80), n_samples=241,
                               inscribed_grid=32).metrics.n_self_intersections == 0


# ---------------------------------------------------------------------------
# Design sweeps
# ---------------------------------------------------------------------------


def test_minimum_b_for_grasp_diameter_is_monotone():
    """A larger required diameter needs a larger pitch."""
    kwargs = dict(n_units=12, dtheta=math.pi / 6.0, n_samples=121, inscribed_grid=48)
    small = ws.minimum_b_for_grasp_diameter(0.05, 0.5, **kwargs)
    large = ws.minimum_b_for_grasp_diameter(0.15, 0.5, **kwargs)
    if small is not None and large is not None:
        assert large >= small


def test_workspace_vs_b_reports_consistent_metrics():
    b_values = np.linspace(0.1, 0.8, 5)
    sweep = ws.workspace_vs_b(
        0.5, b_values, n_units=12, dtheta=math.pi / 6.0, n_samples=121, inscribed_grid=32
    )
    assert sweep.area.shape == b_values.shape
    assert np.all(sweep.area > 0.0)
    assert np.all(sweep.volume > 0.0)
    assert np.all(np.isfinite(sweep.inscribed_diameter))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
