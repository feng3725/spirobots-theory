"""Per-order error of the out-of-plane branch against the analytic series."""
import sys
import numpy as np

sys.path.insert(0, r"D:\spirobots\Open-Spiral-Robots\design-tool")
from spiral_robot import (  # noqa: E402
    RodParams, modal_analysis, mode_planarity, spiral_backbone,
    string_mode_frequencies,
)

L, MU, EA, EI, T = 1.0, 0.05, 2.0, 2.0e-4, 0.5
ana = string_mode_frequencies(T, MU, L, 8, "fixed-free")
print(f"analytic string series = {np.round(ana, 6)}")
print("ratios (2n-1)          =", np.round(np.arange(1, 17, 2), 1))
print()

for n in (20, 40, 80, 160, 320):
    p = RodParams(length=L, n_nodes=n, mass_per_length=MU, EA=EA, EI=EI,
                  pre_tension=T, damping_c=0.0, gravity=0.0, base_pinned=True)
    res = modal_analysis(p, spiral_backbone(b=0.10, a=0.05, n_turns=2.0,
                                            n_nodes=n), n_modes=14)
    pl = mode_planarity(res)
    oop = np.flatnonzero(pl >= 0.9)
    f = res.frequencies_hz
    print(f"N={n:4d}  ({len(oop)} out-of-plane among the lowest 14)")
    for k, m in enumerate(oop):
        ref = ana[k] if k < len(ana) else float("nan")
        print(f"   order {k + 1}: mode {m:2d}  f = {f[m]:10.6f}  "
              f"analytic = {ref:10.6f}  ratio = {f[m] / f[m] / 1.0:.4f}  "
              f"rel = {100 * (f[m] / ref - 1):+7.4f}%  "
              f"f/f_ana1 = {f[m] / ana[0]:.5f} (exact {2 * k + 1})")
    print()
