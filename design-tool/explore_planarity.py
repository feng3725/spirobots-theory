"""Is the shape-invariant branch the out-of-plane (y) polarisation?"""
import sys
import numpy as np

sys.path.insert(0, r"D:\spirobots\Open-Spiral-Robots\design-tool")
from spiral_robot.whipping import (  # noqa: E402
    RodParams, modal_analysis, spiral_backbone, straight_backbone,
    string_mode_frequencies,
)

L, N, MU, EA, EI, T, NM = 1.0, 40, 0.05, 2.0, 2.0e-4, 0.5, 12
p = RodParams(length=L, n_nodes=N, mass_per_length=MU, EA=EA, EI=EI,
              pre_tension=T, damping_c=0.0, gravity=0.0, base_pinned=True)


def planarity(res, n_nodes):
    """Fraction of each mode's energy in the out-of-plane (y) direction."""
    out = []
    for k in range(res.mode_shapes.shape[1]):
        v = res.mode_shapes[:, k]
        tot = float(np.sum(v * v))
        y = float(np.sum(v[1::3] ** 2))
        out.append(y / tot if tot > 0 else 0.0)
    return np.array(out)


cases = {"straight": straight_backbone(L, N)}
for b in (0.03, 0.10):
    cases[b] = spiral_backbone(b=b, a=0.05, n_turns=2.0, n_nodes=N)

ref = string_mode_frequencies(T, MU, L, NM, "fixed-free")
print(f"{'case':>10} {'mode':>5} {'f (Hz)':>11} {'y-energy frac':>14}")
for k, r0 in cases.items():
    res = modal_analysis(p, r0, n_modes=NM)
    pl = planarity(res, N)
    for m in range(NM):
        print(f"{str(k):>10} {m:5d} {res.frequencies_hz[m]:11.6f} {pl[m]:14.6f}")
    print()

print(f"analytic string modes (fixed-free) = {np.round(ref[:6], 5)}")
print("transverse string pattern (2n-1)   =",
      np.round(ref[0] * np.arange(1, 2 * 6, 2), 5))

# Does the out-of-plane branch match the analytic string series exactly?
res = modal_analysis(p, spiral_backbone(b=0.10, a=0.05, n_turns=2.0, n_nodes=N),
                     n_modes=NM)
pl = planarity(res, N)
oop = [m for m in range(NM) if pl[m] > 0.9]
inp = [m for m in range(NM) if pl[m] < 0.1]
print(f"\nout-of-plane modes: {oop}")
print(f"  freqs = {np.round(res.frequencies_hz[oop], 6)}")
print(f"  ratios to first = {np.round(res.frequencies_hz[oop] / res.frequencies_hz[oop][0], 5)}")
print(f"in-plane modes:    {inp}")
print(f"  freqs = {np.round(res.frequencies_hz[inp], 6)}")
print(f"\nout-of-plane freqs vs straight rod:")
rs = modal_analysis(p, straight_backbone(L, N), n_modes=NM)
for m in oop:
    print(f"  mode {m:2d}: {res.frequencies_hz[m]:.8f} vs {rs.frequencies_hz[m]:.8f}"
          f"   rel {abs(res.frequencies_hz[m] / rs.frequencies_hz[m] - 1):.2e}")
