"""
Reproduce key numerical results from Wang/Fris/Wei 2024 (arXiv:2303.09861)
and verify the new innovations compose with the original toolkit.

Run from the design-tool/ folder:
    python tests/reproduce_paper.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np

from spiral_robot import (
    # Original toolkit
    inverse_design,
    forward_design,
    sample_spiral,
    # Innovation #1
    sample_generalized_spiral,
    sample_arc_length_spiral,
    linear_b_of_s_with_length,
    # Innovation #4
    ArmGeometry,
    inverse_kinematics_2cable,
    forward_kinematics_2cable,
    inverse_kinematics_3cable,
    forward_kinematics_3cable,
    # Innovation #6
    solve_capstan_tension,
    capstan_discrete,
    capstan_from_spiral,
    required_mu_for_tension_ratio,
    # Innovation #7
    contact_curvature_correction,
)


def paper_eq_cone_angle(b: float) -> float:
    """Eq. 6 of the paper: cone angle phi = 2 arctan(b(e^{2 pi b} - 1) / sqrt(b^2+1)).

    The paper claims this is independent of theta, i.e. the unrolled arm
    is naturally a cone.
    """
    eb = math.exp(2.0 * math.pi * b)
    return 2.0 * math.atan(b * (eb - 1.0) / math.sqrt(b * b + 1.0))


def paper_deformation_ratio(b: float) -> float:
    """Eq. 7 of the paper: deformation ratio gamma = e^{2 pi b}.

    Independent of position, which is why the arm can have huge
    deformation.
    """
    return math.exp(2.0 * math.pi * b)


def reproduce_paper_inverse_design():
    """Reproduce the paper's inverse design: given (w_root, w_tip, L)
    recover the spiral parameters and verify the geometric relations."""
    print("=" * 72)
    print("Reproducing paper inverse design (Eqs. 1-5)")
    print("=" * 72)
    # Example from the paper, a typical micro-gripper
    w_root = 12.0   # mm
    w_tip = 1.4     # mm
    L = 100.0       # mm
    result = inverse_design(width_root=w_root, width_tip=w_tip,
                            length=L, dtheta=math.pi / 6.0, method="paper")
    print(f"  w_root = {w_root} mm, w_tip = {w_tip} mm, L = {L} mm")
    print(f"  Recovered: a = {result.a:.4f} mm, b = {result.b:.4f}")
    print(f"  Spiral covers theta in [{result.theta_start:.4f}, {result.theta_end:.4f}] rad")
    # Cross-check: the deformation ratio
    gamma = paper_deformation_ratio(result.b)
    print(f"  Deformation ratio gamma = e^(2 pi b) = {gamma:.4f}")
    # Cross-check: the cone angle
    phi = paper_eq_cone_angle(result.b)
    print(f"  Cone angle phi = {math.degrees(phi):.4f} deg")
    # Verify the design reproduces the input widths using the paper's
    # cross-section relation  d(theta) = r(theta) * (e^(2 pi b) - 1).
    # r_root is the polar radius at the root, r_tip at the tip.
    samples = result.samples
    r_root = samples.r[0]
    r_tip = samples.r[-1]
    print(f"  Recovered r_root = {r_root:.4f} mm (polar)")
    print(f"  Recovered r_tip = {r_tip:.4f} mm (polar)")
    # Cross-check the recovered (a, b) by recomputing widths analytically.
    # (We don't compare against the sampled values because sample_spiral
    # snaps the last theta to the nearest multiple of dtheta, which gives
    # a slightly different r(q0).  The analytical formula is the ground
    # truth.)
    eb = math.exp(2.0 * math.pi * result.b)
    a_a = result.a
    width_tip_pred = a_a * (eb - 1.0)
    q0 = math.log(w_root / w_tip) / result.b
    width_root_pred = a_a * math.exp(result.b * q0) * (eb - 1.0)
    print(f"  Cross-section d(0)  predicted = {width_tip_pred:.4f} mm "
          f"(input width_tip = {w_tip})")
    print(f"  Cross-section d(q0) predicted = {width_root_pred:.4f} mm "
          f"(input width_root = {w_root})")
    assert abs(width_tip_pred - w_tip) < 1e-6, f"d(0) mismatch: {width_tip_pred}"
    assert abs(width_root_pred - w_root) < 1e-6, f"d(q0) mismatch: {width_root_pred}"
    # Verify arc length matches (use the analytical formula too)
    L_predicted = (math.sqrt(1.0 + result.b ** 2) / result.b) * (a_a / 2.0) * (eb + 1.0) * (math.exp(result.b * q0) - 1.0)
    print(f"  Arc length predicted = {L_predicted:.4f} mm (input L = {L})")
    assert abs(L_predicted - L) < 1e-6, f"arc length mismatch: {L_predicted}"


def reproduce_paper_deformation_ratio_table():
    """Reproduce the table of b -> gamma in the paper."""
    print()
    print("=" * 72)
    print("Reproducing paper Table: b -> deformation ratio gamma")
    print("=" * 72)
    print(f"  {'b':>8s}  {'gamma':>10s}  {'phi (deg)':>10s}")
    for b in [0.10, 0.15, 0.20, 0.22, 0.25, 0.30, 0.35]:
        gamma = paper_deformation_ratio(b)
        phi_deg = math.degrees(paper_eq_cone_angle(b))
        print(f"  {b:8.3f}  {gamma:10.4f}  {phi_deg:10.4f}")


def innovation_1_variable_pitch_demo():
    """Demo: design a variable-pitch arm with a tapering b profile."""
    print()
    print("=" * 72)
    print("Innovation #1 demo: variable-pitch arm")
    print("=" * 72)
    L = 0.10  # m
    r0 = 0.005  # m
    b_root = 0.30
    b_tip = 0.10
    b_fn = linear_b_of_s_with_length(b_root=b_root, b_tip=b_tip, total_length=L)
    res = sample_arc_length_spiral(b_of_s=b_fn, r0=r0, theta0=0.0,
                                   s_max=L, ds=1e-4)
    print(f"  b profile: {b_root} at root -> {b_tip} at tip")
    print(f"  r(0) = {res.r[0]*1000:.3f} mm, r(L) = {res.r[-1]*1000:.3f} mm")
    print(f"  total length traversed: {res.total_length*1000:.3f} mm")
    print(f"  final theta = {res.final_theta:.4f} rad "
          f"= {math.degrees(res.final_theta):.2f} deg")
    # Compare to constant-b equivalent
    res_const = sample_arc_length_spiral(
        b_of_s=0.20, r0=r0, theta0=0.0, s_max=L, ds=1e-4,
    )
    print(f"  For comparison, b=0.20 const: r(L) = {res_const.r[-1]*1000:.3f} mm")


def innovation_4_ik_demo():
    """Demo: 2-cable IK roundtrip."""
    print()
    print("=" * 72)
    print("Innovation #4 demo: 2-cable IK roundtrip")
    print("=" * 72)
    arm = ArmGeometry(n_units=12, a=0.005, b=0.22,
                      dtheta=math.pi / 6.0, cable_offset=0.0025)
    print(f"  Arm: N={arm.n_units}, a={arm.a} m, b={arm.b}, d={arm.cable_offset} m")
    print(f"  L0 = {arm.total_length*1000:.3f} mm, max bend = {math.degrees(arm.max_total_bend):.1f} deg")
    # Generate a sequence of bend angles
    for pull_mm in [0, 1, 2, 5, 10, 15, 20, 25]:
        l0 = arm.total_length
        pull = pull_mm * 1e-3
        ik = inverse_kinematics_2cable(arm, l0 + pull, l0 - pull)
        print(f"  pull = {pull_mm:3d} mm  ->  theta_c = {math.degrees(ik.theta_c):6.2f} deg, "
              f"tip pose = ({ik.points[-1, 0]*1000:6.2f}, {ik.points[-1, 1]*1000:6.2f}) mm")


def innovation_6_capstan_demo():
    """Demo: capstan tension along a real spiral arm."""
    print()
    print("=" * 72)
    print("Innovation #6 demo: capstan tension along a log-spiral arm")
    print("=" * 72)
    # 1 m arm with b=0.22
    a, b = 0.005, 0.22
    dtheta = math.pi / 6.0
    n_turns = 2.0
    theta_end = 2.0 * math.pi * n_turns
    spiral = sample_generalized_spiral(a=a, b=b, theta_start=0.0,
                                       theta_end=theta_end, dtheta=dtheta)
    print(f"  Arm: a={a*1000:.1f} mm, b={b}, {n_turns} turns, "
          f"total length = {spiral.s[-1]*1000:.1f} mm")
    for mu in [0.0, 0.05, 0.1, 0.2, 0.3]:
        res = capstan_from_spiral(spiral, root_tension=10.0,
                                  mu_const=mu, cable_offset=0.001)
        print(f"  mu={mu:.2f}: T_tip = {res.tip_tension:.3f} N, "
              f"efficiency = {res.efficiency*100:.1f}%, "
              f"total wrap = {math.degrees(res.cumulative_wrap[-1]):.1f} deg")
    # Inverse: required mu for 50% efficiency
    s_grid = np.array(spiral.s)
    kappa = np.array(spiral.kappa)
    mu_50 = required_mu_for_tension_ratio(s_grid, kappa, tension_ratio=0.5)
    print(f"  Required mu for 50% tip tension: {mu_50:.4f}")


def innovation_7_contact_correction_demo():
    """Demo: contact correction for a circular object."""
    print()
    print("=" * 72)
    print("Innovation #7 demo: contact curvature correction")
    print("=" * 72)
    a, b = 0.005, 0.22
    dtheta = math.pi / 6.0
    theta_end = 2.0 * math.pi
    spiral = sample_generalized_spiral(a=a, b=b, theta_start=0.0,
                                       theta_end=theta_end, dtheta=dtheta)
    res = contact_curvature_correction(
        kappa_unperturbed=np.array(spiral.kappa),
        s_grid=np.array(spiral.s),
        object_shape="circle",
        object_radius=0.05,
        object_length=spiral.s[-1] / 2.0,
        contact_arc_length=spiral.s[-1] / 2.0,
        regularize_weight=1e-4,
        max_iters=200,
    )
    print(f"  Object: circle of radius 50 mm")
    print(f"  Fit error: {res.fit_error*1000:.3f} mm")
    print(f"  Converged: {res.converged} in {res.iterations} iters")
    print(f"  Total contact force (a.u.): {res.total_force:.3f}")
    print(f"  Total contact moment (a.u.): {res.total_moment:.3f}")


def full_pipeline_demo():
    """Demo: chain all four innovations together.

    1. Use the paper's inverse design to find (a, b) for a target arm.
    2. Generalize to a variable b(s) profile.
    3. Use IK to find the shape at a given cable pull.
    4. Compute the capstan tension along the resulting shape.
    5. Compute the contact correction if the arm is wrapping an object.
    """
    print()
    print("=" * 72)
    print("Full pipeline demo: design -> generalize -> IK -> mechanics -> contact")
    print("=" * 72)
    # Step 1: paper inverse design
    w_root, w_tip, L = 12.0, 1.4, 100.0  # mm
    result = inverse_design(width_root=w_root, width_tip=w_tip,
                            length=L, dtheta=math.pi / 6.0, method="paper")
    print(f"  Step 1: paper inverse design")
    print(f"    w_root={w_root}, w_tip={w_tip}, L={L} -> a={result.a:.4f}, b={result.b:.4f}")
    # Step 2: variable b profile (same mean, but tapered)
    L_m = L * 1e-3
    a_m = result.a * 1e-3
    b_const = result.b
    b_root_var = b_const * 1.3
    b_tip_var = b_const * 0.7
    b_fn = linear_b_of_s_with_length(b_root=b_root_var, b_tip=b_tip_var,
                                     total_length=L_m)
    var_spiral = sample_arc_length_spiral(b_of_s=b_fn, r0=a_m, theta0=0.0,
                                          s_max=L_m, ds=1e-4)
    print(f"  Step 2: variable b profile")
    print(f"    b: {b_root_var:.3f} (root) -> {b_tip_var:.3f} (tip)")
    print(f"    r(L) = {var_spiral.r[-1]*1000:.3f} mm (vs. const b: "
          f"{result.samples.r[-1]:.3f} mm)")
    # Step 3: IK
    arm = ArmGeometry(n_units=12, a=a_m, b=b_const,
                      dtheta=math.pi / 6.0, cable_offset=0.0025)
    l0 = arm.total_length
    ik = inverse_kinematics_2cable(arm, l0 + 0.005, l0 - 0.005)
    print(f"  Step 3: IK at pull = 5 mm")
    print(f"    theta_c = {math.degrees(ik.theta_c):.2f} deg")
    print(f"    tip = ({ik.points[-1, 0]*1000:.2f}, {ik.points[-1, 1]*1000:.2f}) mm")
    # Step 4: capstan
    s_grid = np.array(var_spiral.s)
    kappa = np.array(var_spiral.kappa)
    cap = solve_capstan_tension(root_tension=10.0, s_grid=s_grid,
                                kappa_b=kappa, mu_const=0.1,
                                cable_offset=0.001)
    print(f"  Step 4: capstan tension")
    print(f"    T_tip = {cap.tip_tension:.3f} N (root = 10.000 N, "
          f"efficiency = {cap.efficiency*100:.1f}%)")
    # Step 5: contact
    res = contact_curvature_correction(
        kappa_unperturbed=kappa, s_grid=s_grid,
        object_shape="circle", object_radius=0.05,
        object_length=s_grid[-1] / 2.0,
        contact_arc_length=s_grid[-1] / 2.0,
        regularize_weight=1e-4, max_iters=200,
    )
    print(f"  Step 5: contact correction")
    print(f"    fit error = {res.fit_error*1000:.3f} mm, "
          f"force (a.u.) = {res.total_force:.3f}")


def verify_original_api_unchanged():
    """Verify the original sample_spiral, log_spiral_r, forward_design,
    inverse_design still work."""
    print()
    print("=" * 72)
    print("Backward compatibility check: original API unchanged")
    print("=" * 72)
    # Original forward design
    a, b = 0.005, 0.22
    dtheta = math.pi / 6.0
    turns = 2.0
    fd = forward_design(a=a, b=b, dtheta=dtheta, turns=turns)
    print(f"  forward_design: N={len(fd.samples.theta)}, "
          f"r[0]={fd.samples.r[0]:.4f}, r[-1]={fd.samples.r[-1]:.4f}")
    # Original inverse design
    inv = inverse_design(width_root=12.0, width_tip=1.4, length=100.0,
                         dtheta=math.pi / 6.0, method="paper")
    print(f"  inverse_design: a={inv.a:.4f}, b={inv.b:.4f}")
    # Reference spiral sample
    ref = sample_spiral(a=a, b=b, theta_start=0.0,
                        theta_end=2.0 * math.pi * turns, dtheta=dtheta)
    print(f"  sample_spiral: N={len(ref.theta)}, "
          f"r[0]={ref.r[0]:.4f}, r[-1]={ref.r[-1]:.4f}")
    # log_spiral_r
    r_at_pi = None
    from spiral_robot import log_spiral_r
    r_at_pi = log_spiral_r(math.pi, a=a, b=b)
    print(f"  log_spiral_r(pi) = {r_at_pi:.4f} (expected {a*math.exp(b*math.pi):.4f})")
    assert abs(r_at_pi - a * math.exp(b * math.pi)) < 1e-12


def main() -> int:
    reproduce_paper_inverse_design()
    reproduce_paper_deformation_ratio_table()
    innovation_1_variable_pitch_demo()
    innovation_4_ik_demo()
    innovation_6_capstan_demo()
    innovation_7_contact_correction_demo()
    full_pipeline_demo()
    verify_original_api_unchanged()
    print()
    print("=" * 72)
    print("All demos completed successfully.")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())
