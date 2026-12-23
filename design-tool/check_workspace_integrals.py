"""Cross-check the workspace region integrals against a scan-line grid.

The closed boundary of the planar workspace is the tip locus followed by
its mirror image, reversed.  For a locus that curls past the base axis
the resulting curve self-intersects, so the area and the first moment
must be understood as *region* integrals over the set of points with a
non-zero winding number:

    area   = int 1[w != 0] dA
    moment = int |y| dA over the same set

This script verifies the exact scan-line implementation in
`workspace._region_integrals` against an independent grid fill that
evaluates the winding number row by row.
"""
import math
import sys

import numpy as np

sys.path.insert(0, r"D:\spirobots\Open-Spiral-Robots\design-tool")
from spiral_robot.kinematics import ArmGeometry  # noqa: E402
from spiral_robot import workspace as ws  # noqa: E402


def grid_metrics(boundary, n=1600):
    """Area and int|y| dA of the non-zero-winding region, by row scan."""
    b = np.asarray(boundary, dtype=float)
    if b.shape[0] > 1 and np.array_equal(b[0], b[-1]):
        b = b[:-1]
    x0 = b[:, 0]
    y0 = b[:, 1]
    x1 = np.roll(x0, -1)
    y1 = np.roll(y0, -1)

    xmin, xmax = float(x0.min()), float(x0.max())
    ymin, ymax = float(y0.min()), float(y0.max())
    ys = np.linspace(ymin, ymax, n + 1)
    xs = np.linspace(xmin, xmax, n + 1)
    cell = (xs[1] - xs[0]) * (ys[1] - ys[0])

    area = 0.0
    moment = 0.0
    for k in range(n):
        ym = 0.5 * (ys[k] + ys[k + 1])
        up = (y0 <= ym) & (y1 > ym)
        dn = (y0 > ym) & (y1 <= ym)
        if not np.any(up) and not np.any(dn):
            continue
        xs_hit = []
        dirs = []
        for mask, d in ((up, 1.0), (dn, -1.0)):
            if not np.any(mask):
                continue
            xi = x0[mask] + (x1[mask] - x0[mask]) * (ym - y0[mask]) / (y1[mask] - y0[mask])
            xs_hit.append(xi)
            dirs.append(np.full(xi.shape, d))
        xi = np.concatenate(xs_hit)
        di = np.concatenate(dirs)
        order = np.argsort(xi, kind="stable")
        xi = xi[order]
        di = di[order]
        # Winding number of each cell row, from the sorted crossings.
        cum = np.cumsum(di)
        for j in range(xi.size - 1):
            if cum[j] == 0.0:
                continue
            lo = xi[j]
            hi = xi[j + 1]
            i0 = int(np.searchsorted(xs, lo, side="right"))
            i1 = int(np.searchsorted(xs, hi, side="left"))
            if i1 <= i0:
                continue
            width = xs[i1] - xs[i0]
            area += width * (ys[k + 1] - ys[k])
            # int |y| dA over the row: |y| is linear in y, so the row
            # average of |y| is the midpoint value.
            moment += width * abs(0.5 * (ys[k] + ys[k + 1])) * (ys[k + 1] - ys[k])
    return area, moment


def main():
    dth = math.pi / 6.0
    cases = [
        # Simple boundaries (no self-intersection).
        ("N=6  b=0.20", ArmGeometry.from_total_length(0.30, 0.20, 6, dth)),
        ("N=8  b=0.35", ArmGeometry.from_total_length(0.40, 0.35, 8, dth)),
        ("N=10 b=0.05", ArmGeometry.from_total_length(0.50, 0.05, 10, dth)),
        # Self-intersecting boundaries: the locus curls past the base axis.
        ("N=10 b=0.30", ArmGeometry.from_total_length(0.50, 0.30, 10, dth)),
        ("N=10 b=0.80", ArmGeometry.from_total_length(0.50, 0.80, 10, dth)),
        ("N=14 b=0.15", ArmGeometry.from_total_length(0.50, 0.15, 14, dth)),
        ("N=14 b=0.80", ArmGeometry.from_total_length(0.50, 0.80, 14, dth)),
        ("N=20 b=0.30", ArmGeometry.from_total_length(0.50, 0.30, 20, dth)),
    ]
    print(f"{'case':>13} {'area(exact)':>12} {'area(grid)':>12} {'rel':>9} "
          f"{'mom(exact)':>12} {'mom(grid)':>12} {'rel':>9} {'xint':>5}")
    worst = 0.0
    for label, arm in cases:
        w = ws.planar_workspace(arm, n_samples=401, inscribed_grid=64)
        b = w.boundary
        a_ex, m_ex, mx_ex, my_ex = ws._region_integrals(b)
        a_g, m_g = grid_metrics(b, n=1600)
        ra = abs(a_g - a_ex) / a_ex
        rm = abs(m_g - m_ex) / m_ex
        worst = max(worst, ra, rm)
        print(f"{label:>13} {a_ex:12.6e} {a_g:12.6e} {ra:9.2e} "
              f"{m_ex:12.6e} {m_g:12.6e} {rm:9.2e} "
              f"{w.metrics.n_self_intersections:5d}")
    print()
    print(f"worst relative error: {worst:.2e}")

    print()
    print("symmetry / consistency checks")
    for label, arm in cases:
        w = ws.planar_workspace(arm, n_samples=401, inscribed_grid=64)
        b = w.boundary
        a, m, mx, my = ws._region_integrals(b)
        alg = abs(ws._signed_area(b))
        alg_m = abs(ws._first_moment_abs_y(b))
        print(f"{label:>13} area alg={alg:.6e} region={a:.6e}  "
              f"centroid_y={my / a:+.3e}  "
              f"mom alg={alg_m:.6e} region={m:.6e}")


if __name__ == "__main__":
    main()
