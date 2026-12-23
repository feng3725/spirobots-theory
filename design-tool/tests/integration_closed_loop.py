"""
Closed-loop simulation: target pose -> IK -> cable commands -> Capstan
friction compensation -> reach target.

This is the system-level validation of Innovations #4 + #6 + the controller
module.  It demonstrates:

  1.  Given a target theta_c, the controller plans cable lengths.
  2.  The motor applies the planned root tension.
  3.  The actual tip tension is computed via the Capstan model.
  4.  The friction compensator updates mu estimate based on observed tension.
  5.  The system converges to the target tip tension despite wrong initial mu.

Run from design-tool/:
    python tests/integration_closed_loop.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np

from spiral_robot import (
    ArmGeometry,
    PoseTarget,
    FrictionCompensator,
    plan_2d_pose_target,
    solve_capstan_tension,
    contact_curvature_correction,
    sample_generalized_spiral,
)


def _arm_to_curvature_grid(arm: ArmGeometry, phi: np.ndarray):
    L = arm.unit_arc_lengths
    kappa_units = phi / np.maximum(L, 1e-12)
    s = np.zeros(arm.n_units + 1)
    s[1:] = np.cumsum(L)
    kappa = np.zeros(arm.n_units + 1)
    kappa[1:] = kappa_units
    s_mid = 0.5 * (s[:-1] + s[1:])
    kappa_mid = kappa_units
    s_grid = np.concatenate([s, s_mid])
    kappa_b = np.concatenate([kappa, kappa_mid])
    idx = np.argsort(s_grid)
    return s_grid[idx], kappa_b[idx]


def simulate_pose_tracking(
    arm: ArmGeometry,
    target_theta_c_deg: float,
    target_tip_tension: float,
    true_mu: float,
    n_steps: int = 20,
    init_mu: float = 0.05,
    n_cables: int = 2,
) -> dict:
    """Run a closed-loop pose tracking simulation with friction compensation.

    Args:
        arm: ArmGeometry.
        target_theta_c_deg: target total bend angle (degrees).
        target_tip_tension: target tip tension (N).
        true_mu: actual friction coefficient in the simulated arm.
        n_steps: number of control steps.
        init_mu: initial estimate of mu in the compensator.
        n_cables: 2 or 3.

    Returns:
        Dict with the trajectory (theta_c, tip_tension, mu estimate).
    """
    comp = FrictionCompensator(mu_init=init_mu, ema_alpha=0.3)
    traj_theta_c = []
    traj_tip_tension = []
    traj_root_tension = []
    traj_mu = []

    target = PoseTarget(theta_c=math.radians(target_theta_c_deg))

    for step in range(n_steps):
        plan = plan_2d_pose_target(
            arm, target, mu=comp.mu,
            tip_tension_target=target_tip_tension,
            return_capstan=False,
        )
        root_tension = plan.root_tensions[0]
        # The "true" tip tension (with the real mu):
        s_grid, kappa_b = _arm_to_curvature_grid(arm, plan.ik.phi)
        true_cap = solve_capstan_tension(
            root_tension=root_tension,
            s_grid=s_grid,
            kappa_b=kappa_b,
            mu_const=true_mu,
            cable_offset=arm.cable_offset,
        )
        T_measured = true_cap.tip_tension
        # Update the compensator
        total_wrap = float(true_cap.cumulative_wrap[-1])
        comp.update(
            T_target=target_tip_tension,
            T_measured=T_measured,
            total_wrap=total_wrap,
            root_tension=root_tension,
        )
        traj_theta_c.append(math.degrees(plan.ik.theta_c))
        traj_tip_tension.append(T_measured)
        traj_root_tension.append(root_tension)
        traj_mu.append(comp.mu)

    return {
        "theta_c": traj_theta_c,
        "tip_tension": traj_tip_tension,
        "root_tension": traj_root_tension,
        "mu": traj_mu,
        "final_tip_tension_error": abs(traj_tip_tension[-1] - target_tip_tension),
        "final_mu_error": abs(comp.mu - true_mu),
    }


def main() -> int:
    print("=" * 72)
    print("Closed-loop simulation: target pose + tip-tension tracking")
    print("=" * 72)
    arm = ArmGeometry(
        n_units=12, a=0.005, b=0.22,
        dtheta=math.pi / 6.0, cable_offset=0.0025,
    )

    # Scenario 1: low friction, low target
    print()
    print("Scenario 1: low mu (0.05), target tip tension = 0.5 N")
    result = simulate_pose_tracking(
        arm, target_theta_c_deg=180.0, target_tip_tension=0.5,
        true_mu=0.05, init_mu=0.20, n_steps=20,
    )
    print(f"  Final mu estimate: {result['mu'][-1]:.4f} (true = 0.05)")
    print(f"  Final tip tension: {result['tip_tension'][-1]:.4f} N (target = 0.5)")
    print(f"  Final tip-tension error: {result['final_tip_tension_error']:.4f} N")
    print(f"  Final mu error: {result['final_mu_error']:.4f}")

    # Scenario 2: high friction
    print()
    print("Scenario 2: high mu (0.30), target tip tension = 0.2 N")
    result = simulate_pose_tracking(
        arm, target_theta_c_deg=120.0, target_tip_tension=0.2,
        true_mu=0.30, init_mu=0.05, n_steps=20,
    )
    print(f"  Final mu estimate: {result['mu'][-1]:.4f} (true = 0.30)")
    print(f"  Final tip tension: {result['tip_tension'][-1]:.4f} N (target = 0.2)")
    print(f"  Final tip-tension error: {result['final_tip_tension_error']:.4f} N")
    print(f"  Final mu error: {result['final_mu_error']:.4f}")

    # Scenario 3: contact correction
    print()
    print("Scenario 3: contact curvature correction around a circle")
    a, b = 0.005, 0.22
    dtheta = math.pi / 6.0
    theta_end = 2.0 * math.pi
    spiral = sample_generalized_spiral(a=a, b=b, theta_start=0.0,
                                       theta_end=theta_end, dtheta=dtheta)
    res = contact_curvature_correction(
        kappa_unperturbed=np.array(spiral.kappa),
        s_grid=np.array(spiral.s),
        object_shape="circle", object_radius=0.05,
        object_length=spiral.s[-1] / 2.0,
        contact_arc_length=spiral.s[-1] / 2.0,
        regularize_weight=1e-4, max_iters=200,
    )
    print(f"  Fit error: {res.fit_error*1000:.3f} mm")
    print(f"  Converged: {res.converged} in {res.iterations} iters")
    print(f"  Total contact force (a.u.): {res.total_force:.3f}")

    # Verify the system converges in scenario 1
    result = simulate_pose_tracking(
        arm, target_theta_c_deg=180.0, target_tip_tension=0.5,
        true_mu=0.05, init_mu=0.20, n_steps=30,
    )
    assert result["final_mu_error"] < 0.05, (
        f"mu did not converge: {result['mu'][-1]} vs true 0.05"
    )
    assert result["final_tip_tension_error"] < 0.02, (
        f"tip tension did not converge: {result['tip_tension'][-1]} vs target 0.5"
    )
    print()
    print("=" * 72)
    print("Closed-loop convergence verified.")
    print("=" * 72)
    return 0


if __name__ == "__main__":
    sys.exit(main())