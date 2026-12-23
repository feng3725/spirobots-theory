"""
Tests for the IK + Capstan controller module.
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
    plan_2d_pose_target,
    plan_3d_pose_target,
    plan_pose_target,
    FrictionCompensator,
)


def test_2d_pose_target_zero_bend():
    """Target with theta_c=0 should give straight arm and low friction loss."""
    arm = ArmGeometry(n_units=8, a=0.005, b=0.22,
                      dtheta=math.pi / 6.0, cable_offset=0.0025)
    plan = plan_2d_pose_target(arm, PoseTarget(theta_c=0.0), mu=0.1)
    assert abs(plan.theta_c if hasattr(plan, "theta_c") else 0.0) < 1e-6 or plan.ik.theta_c < 1e-6
    # Cable lengths should both be L_0
    l0 = arm.total_length
    assert abs(plan.cable_lengths[0] - l0) < 1e-9
    assert abs(plan.cable_lengths[1] - l0) < 1e-9
    # Efficiency should be close to 1.0 (straight = no wrap = no friction)
    assert plan.efficiency[0] > 0.99
    print(f"[ctrl] 2D zero-bend: eff={plan.efficiency[0]:.4f}, cables={plan.cable_lengths}")


def test_2d_pose_target_tip_tension():
    """With a tip tension target, the controller should pre-amplify the root tension."""
    arm = ArmGeometry(n_units=8, a=0.005, b=0.22,
                      dtheta=math.pi / 6.0, cable_offset=0.0025)
    tip_target = 2.0  # N
    plan = plan_2d_pose_target(
        arm, PoseTarget(theta_c=arm.max_total_bend / 2),
        mu=0.1, tip_tension_target=tip_target,
    )
    # Predicted tip tension should equal the target
    assert abs(plan.tip_tensions[0] - tip_target) < 1e-6
    # Root tension should be larger than tip tension
    assert plan.root_tensions[0] > tip_target
    print(f"[ctrl] 2D tip-target: T_tip={plan.tip_tensions[0]:.3f} N, "
          f"T_root={plan.root_tensions[0]:.3f} N, "
          f"eff={plan.efficiency[0]:.3f}")


def test_3d_pose_target_roundtrip():
    """3D pose target should give a consistent controller plan."""
    arm = ArmGeometry(n_units=8, a=0.005, b=0.22,
                      dtheta=math.pi / 6.0, cable_offset=0.0025)
    target = PoseTarget(theta_c=arm.max_total_bend * 0.5, alpha=math.pi / 3.0)
    plan = plan_3d_pose_target(arm, target, mu=0.1)
    assert plan.cable_lengths.shape == (3,)
    assert plan.efficiency.shape == (3,)
    # The IK should match the target theta_c
    assert abs(plan.ik.theta_c - target.theta_c) < 1e-6
    assert abs(plan.ik.alpha - target.alpha) < 1e-6
    print(f"[ctrl] 3D: theta_c={math.degrees(plan.ik.theta_c):.2f} deg, "
          f"alpha={math.degrees(plan.ik.alpha):.2f} deg, "
          f"eff={plan.efficiency[0]:.3f}")


def test_dispatch_helper():
    """plan_pose_target should work for both 2- and 3-cable."""
    arm = ArmGeometry(n_units=8, a=0.005, b=0.22,
                      dtheta=math.pi / 6.0, cable_offset=0.0025)
    target = PoseTarget(theta_c=arm.max_total_bend * 0.3)
    p2 = plan_pose_target(arm, target, n_cables=2)
    p3 = plan_pose_target(arm, target, n_cables=3)
    assert p2.cable_lengths.shape == (2,)
    assert p3.cable_lengths.shape == (3,)
    print(f"[ctrl] dispatch: 2-cable cables={p2.cable_lengths.shape}, "
          f"3-cable cables={p3.cable_lengths.shape}")


def test_friction_compensator_converges():
    """FrictionCompensator should converge to the true friction in closed loop."""
    comp = FrictionCompensator(mu_init=0.05, ema_alpha=0.3)
    true_mu = 0.20
    total_wrap = 5.0
    root_tension = 10.0
    T_target = 1.5
    for _ in range(100):
        T_measured = root_tension * math.exp(-true_mu * total_wrap)
        # Naive (no comp): root_tension is just T_target / eff_obs
        comp.update(T_target=T_target, T_measured=T_measured,
                    total_wrap=total_wrap, root_tension=root_tension)
    print(f"[ctrl] friction compensator: estimate={comp.mu:.4f} "
          f"(true={true_mu:.2f}, init=0.05)")
    assert abs(comp.mu - true_mu) < 0.05, (
        f"compensator failed to converge: {comp.mu} vs true {true_mu}"
    )


def test_plan_matches_ik_roundtrip():
    """plan_2d_pose_target then FK should reproduce the cable lengths."""
    arm = ArmGeometry(n_units=12, a=0.005, b=0.22,
                      dtheta=math.pi / 6.0, cable_offset=0.0025)
    target = PoseTarget(theta_c=arm.max_total_bend * 0.4)
    plan = plan_2d_pose_target(arm, target, mu=0.1)
    # FK with the planned phi
    from spiral_robot import forward_kinematics_2cable
    l_top, l_bottom, _, _ = forward_kinematics_2cable(arm, plan.ik.phi)
    err_top = abs(l_top - plan.cable_lengths[0])
    err_bottom = abs(l_bottom - plan.cable_lengths[1])
    print(f"[ctrl] FK recovery: l_top err={err_top:.2e}, l_bottom err={err_bottom:.2e}")
    assert err_top < 1e-9
    assert err_bottom < 1e-9


def main() -> int:
    print("=" * 72)
    print("Controller module tests")
    print("=" * 72)
    tests = [
        test_2d_pose_target_zero_bend,
        test_2d_pose_target_tip_tension,
        test_3d_pose_target_roundtrip,
        test_dispatch_helper,
        test_friction_compensator_converges,
        test_plan_matches_ik_roundtrip,
    ]
    passed = 0
    failed = 0
    for t in tests:
        try:
            t()
            passed += 1
            print(f"  PASS  {t.__name__}\n")
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {e}\n")
            failed += 1
    print("=" * 72)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 72)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())