"""Explore the modal spectrum: straight vs coiled, to design the real API."""
import sys
import numpy as np

sys.path.insert(0, r"D:\spirobots\Open-Spiral-Robots\design-tool")
from spiral_robot.whipping import (  # noqa: E402
    RodParams, modal_analysis, spiral_backbone, straight_backbone,
    string_mode_frequencies,
)

L, N, MU, EA, EI, T = 1.0, 40, 0.05, 2.0, 2.0e-4, 0.5
BS = (0.01, 0.03, 0.06, 0.10)
NM = 12


def params(n_nodes, tension=T, EA=EA):
    return RodParams(length=L, n_nodes=n_nodes, mass_per_length=MU, EA=EA,
                    EI=EI, pre_tension=tension, damping_c=0.0, gravity=0.0,
                    base_pinned=True)


print(f"L={L} N={N} mu={MU} EA={EA} EI={EI} T={T}  ({NM} modes)")
print("\nfull spectrum")
shapes = {"straight": straight_backbone(L, N)}
for b in BS:
    shapes[b] = spiral_backbone(b=b, a=0.05, n_turns=2.0, n_nodes=N)
spectra = {}
for k, r0 in shapes.items():
    spectra[k] = modal_analysis(params(N), r0, n_modes=NM).frequencies_hz

hdr = "mode  " + "".join(f"{('b=' + str(k)) if k != 'straight' else 'straight':>12}"
                          for k in shapes)
print(hdr)
for m in range(NM):
    row = f"{m:4d}  "
    for k in shapes:
        row += f"{spectra[k][m]:12.6f}"
    print(row)

print("\nrelative deviation from straight (%)")
print(hdr)
for m in range(NM):
    row = f"{m:4d}  "
    for k in shapes:
        row += f"{100 * (spectra[k][m] / spectra['straight'][m] - 1):12.3f}"
    print(row)

print("\npolarisation splitting: (f[m+1]-f[m])/f[m] for the pairwise modes")
print(hdr)
for m in range(0, 10, 2):
    row = f"{m:4d}  "
    for k in shapes:
        a, c = spectra[k][m], spectra[k][m + 1]
        row += f"{(c - a) / a:12.4f}"
    print(row)

print("\nN-convergence of f1..f6 for b=0.10")
for n in (20, 40, 80, 160):
    r0 = spiral_backbone(b=0.10, a=0.05, n_turns=2.0, n_nodes=n)
    f = modal_analysis(params(n), r0, n_modes=6).frequencies_hz
    fs = modal_analysis(params(n), straight_backbone(L, n), n_modes=6).frequencies_hz
    print(f"  N={n:4d} coil  {np.round(f, 5)}")
    print(f"         strt  {np.round(fs, 5)}")
    print(f"         split {(f[1] - f[0]) / f[0] * 100:7.4f} %   "
          f"f1 dev {100 * (f[0] / fs[0] - 1):+7.4f} %")

print(f"\nanalytic string modes = {np.round(string_mode_frequencies(T, MU, L, 6, 'fixed-free'), 5)}")
print(f"wave speed sqrt(T/mu) = {np.sqrt(T / MU):.5f} m/s")
