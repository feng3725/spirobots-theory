"""Is the non-converging order excess the bending term?"""
import sys
import numpy as np

sys.path.insert(0, r"D:\spirobots\Open-Spiral-Robots\design-tool")
from spiral_robot import (  # noqa: E402
    RodParams, modal_analysis, mode_planarity, spiral_backbone,
    string_mode_frequencies,
)

L, MU, EA, T = 1.0, 0.05, 2.0, 0.5
ana = string_mode_frequencies(T, MU, L, 8, "fixed-free")

for EI in (0.0, 2.0e-8, 2.0e-6, 2.0e-4):
    print(f"EI = {EI:g}")
    for n in (40, 160, 320):
        p = RodParams(length=L, n_nodes=n, mass_per_length=MU, EA=EA, EI=EI,
                      pre_tension=T, damping_c=0.0, gravity=0.0, base_pinned=True)
        res = modal_analysis(p, spiral_backbone(b=0.10, a=0.05, n_turns=2.0,
                                                n_nodes=n), n_modes=14)
        pl = mode_planarity(res)
        oop = np.flatnonzero(pl >= 0.9)
        f = res.frequencies_hz
        ratios = np.array([f[m] / f[oop[0]] for m in oop])
        exact = np.arange(1, 2 * len(oop), 2, dtype=float)
        print(f"  N={n:4d}  f/f1      = {np.round(ratios, 5)}")
        print(f"         excess     = {np.round(ratios - exact, 5)}")
    k = (2 * np.arange(1, 7) - 1) * np.pi / 2
    print(f"  beam prediction sqrt(1+EI k^2/T) = "
          f"{np.round(np.sqrt(1 + EI * k ** 2 / T), 5)}")
    print()
