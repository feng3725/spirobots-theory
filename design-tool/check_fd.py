"""Finite-difference check of build_linearized_matrices.

K must equal -d(internal_forces)/dr at r0.  Checks a straight rod, a
tensioned straight rod, and coiled spirals, and reports chord uniformity.
"""
import sys
import numpy as np

sys.path.insert(0, r"D:\spirobots\Open-Spiral-Robots\design-tool")

from spiral_robot.whipping import (
    RodParams,
    build_linearized_matrices,
    internal_forces,
    modal_analysis,
    spiral_backbone,
    straight_backbone,
    whipping_comparison,
)


def fd_stiffness(params, r0, h=1e-6):
    """Central-difference -dF/dr at r0, as a dense (3N, 3N) array."""
    n = len(r0)
    J = np.zeros((3 * n, 3 * n))
    for j in range(3 * n):
        rp = r0.copy().reshape(-1)
        rm = r0.copy().reshape(-1)
        rp[j] += h
        rm[j] -= h
        Fp = internal_forces(rp.reshape(n, 3), params)
        Fm = internal_forces(rm.reshape(n, 3), params)
        J[:, j] = -(Fp - Fm).reshape(-1) / (2 * h)
    return J


def compare(name, params, r0, verbose=True):
    M, K, C = build_linearized_matrices(params, r0)
    J = fd_stiffness(params, r0)
    dim = K.shape[0]
    free = [i for i in range(dim) if i >= 3] if params.base_pinned else list(range(dim))
    Kf = K[np.ix_(free, free)]
    Jf = J[np.ix_(free, free)]
    err = np.abs(Kf - Jf).max()
    scale = max(np.abs(Jf).max(), 1e-30)
    asym = np.abs(Kf - Kf.T).max()
    w = np.linalg.eigvalsh(0.5 * (Kf + Kf.T))
    F0 = internal_forces(r0, params)
    # Split the residual: a coiled rod is NOT an equilibrium of the
    # bending energy (nothing holds the shape with gravity off), but it
    # MUST be an equilibrium of the stretch energy, since that is what
    # makes beta_i -- and hence the transverse stiffness -- meaningful.
    import dataclasses
    F0_stretch = internal_forces(r0, dataclasses.replace(params, EI=0.0))
    if verbose:
        chord = np.linalg.norm(np.diff(r0, axis=0), axis=1)
        ds = params.seg_length
        print(f"{name}")
        print(f"  max|K - K_FD| / |K_FD|max         = {err / scale:.3e}")
        print(f"  max|K - K^T|                      = {asym:.3e}")
        print(f"  |F_stretch(r0)|_inf / k_s         = "
              f"{np.abs(F0_stretch).max() / params.k_stretch:.3e}")
        print(f"  |F_total(r0)|_inf (bending part) = {np.abs(F0).max():.4e}")
        print(f"  eig(K_free) min / max             = {w.min():+.6e} / {w.max():.4e}")
        print(f"  chord/ds min/mean/max             = "
              f"{chord.min() / ds:.9f} / {chord.mean() / ds:.9f} / {chord.max() / ds:.9f}")
    return err / scale, np.abs(F0_stretch).max() / params.k_stretch, w.min(), \
        1e-9 + params.pre_tension / params.k_stretch


L, N = 1.0, 13
EA, EI = 480.0, 12.0
base = dict(length=L, n_nodes=N, mass_per_length=0.05, EA=EA, EI=EI,
            damping_c=0.0, gravity=0.0, base_pinned=True)

print("=" * 74)
print("FD check of build_linearized_matrices")
print("=" * 74)
rows = []

p = RodParams(**{**base, "EI": 0.0, "pre_tension": 0.0})
rows.append(compare("straight, EI=0, T=0 (pure axial chain)", p, straight_backbone(L, N)))
p = RodParams(**{**base, "EI": 0.0, "pre_tension": 0.3})
rows.append(compare("straight, EI=0, T=0.3 (taut string)", p, straight_backbone(L, N)))
p = RodParams(**{**base, "EI": EI, "pre_tension": 0.3})
rows.append(compare("straight, EI=12, T=0.3", p, straight_backbone(L, N)))

NS = 25
for b, T, nt in ((0.10, 0.0, 1.0), (0.30, 0.3, 1.0), (0.05, 0.0, 2.0), (0.10, 0.3, 2.0)):
    p = RodParams(**{**base, "n_nodes": NS, "EI": EI, "pre_tension": T})
    r0 = spiral_backbone(b=b, a=0.05, n_turns=nt, n_nodes=NS)
    rows.append(compare(f"spiral b={b}, {nt} turn(s), EI=12, T={T}", p, r0))

print("-" * 74)
print("SUMMARY  (rel K err | stretch residual/k_s | bound | min eig(K_free))")
for rel, f0, mineig, bound in rows:
    print(f"  rel={rel:.2e}  |F_stretch0|/k_s={f0:.2e}  (bound {bound:.2e})  "
          f"min_eig={mineig:+.4e}")
worst_rel = max(r[0] for r in rows)
worst_eig = min(r[2] for r in rows)
bad = [r for r in rows if r[1] > r[3]]
print(f"\nworst relative stiffness error : {worst_rel:.3e}")
print(f"most negative free eigenvalue   : {worst_eig:+.4e}")
print(f"cases exceeding the stretch-residual bound: {len(bad)}")
assert worst_rel < 1e-5, "FD mismatch"
assert not bad, "stretch residual exceeds pre_tension"
assert worst_eig > -1e-8, "stiffness is not positive semi-definite"

print()
print("=" * 74)
print("Modal frequencies: straight vs spiral")
print("=" * 74)
out = whipping_comparison(length=1.0, n_nodes=40,
                          b_values=(0.01, 0.03, 0.06, 0.10),
                          a=0.05, n_turns=2.0, mu=0.05, EA=2.0, EI=2.0e-4,
                          tension=0.5)
p0 = RodParams(length=1.0, n_nodes=40, mass_per_length=0.05, EA=2.0, EI=2.0e-4,
               damping_c=0.0, gravity=0.0, base_pinned=True)
import dataclasses
for b in (0.01, 0.03, 0.06, 0.10):
    r0 = spiral_backbone(b=b, a=0.05, n_turns=2.0, n_nodes=40)
    Fs = np.abs(internal_forces(r0, dataclasses.replace(p0, EI=0.0))).max()
    print(f"spiral b={b:<5} f1 = {out[b].fundamental_hz:.6f} Hz   "
          f"|F_stretch0| = {Fs:.2e}   "
          f"first 4 modes = {np.round(out[b].frequencies_hz[:4], 4)}")
print(f"straight      f1 = {out['straight'].fundamental_hz:.6f} Hz   "
      f"first 4 modes = {np.round(out['straight'].frequencies_hz[:4], 4)}")
print(f"string ref    f1 = {out['string'][0]:.6f} Hz")
print()
print("OK")
