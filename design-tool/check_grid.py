"""Grid check: equal-chord spiral construction over a wide parameter range."""
import sys
import numpy as np

sys.path.insert(0, r"D:\spirobots\Open-Spiral-Robots\design-tool")
from spiral_robot.whipping import spiral_backbone  # noqa: E402

print(f"{'turns':>6} {'b':>6} {'N':>5} {'status':>10} "
      f"{'chord/ds spread':>16} {'tip ang err':>12} {'max step/pi':>12} {'sec':>6}")
bad = 0
for turns in (0.5, 1.0, 2.0, 3.0):
    for b in (0.0, 0.02, 0.1, 0.3, 0.6, 1.0, 2.0):
        for N in (13, 40, 120):
            try:
                pts = spiral_backbone(b=b, a=0.05, n_turns=turns, n_nodes=N)
            except (ValueError, RuntimeError) as e:
                print(f"{turns:6.1f} {b:6.2f} {N:5d} {'RAISE':>10} "
                      f"{str(e)[:60]}")
                continue
            d = np.diff(pts, axis=0)
            cl = np.linalg.norm(d, axis=1)
            ds = 1.0 / (N - 1)
            spread = (cl.max() - cl.min()) / ds
            # tip angle: unwrap first, atan2 alone wraps at +-pi
            ang = np.unwrap(np.arctan2(pts[:, 2], pts[:, 0]))
            tip_err = abs(ang[-1] - turns * 2 * np.pi)
            steps = np.diff(ang)
            ok = spread < 1e-9
            bad += 0 if ok else 1
            print(f"{turns:6.1f} {b:6.2f} {N:5d} {'ok' if ok else 'BAD':>10} "
                  f"{spread:16.3e} {tip_err:12.3e} {steps.max() / np.pi:12.4f}")

print()
print(f"cases with non-uniform chords: {bad}")
