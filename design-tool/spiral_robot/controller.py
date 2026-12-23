"""
Closed-loop controller that fuses inverse kinematics and Capstan friction.

Innovation (system-level): Wang/Freris/Wei 2024 only use open-loop piecewise-
linear cable commands.  This module provides a controller that

  1.  Maps a target end-effector pose to (theta_c, alpha) and distributes the
      bend across units (Innovation #4).
  2.  Computes the cable lengths needed to produce that bend.
  3.  Adds a Capstan friction compensation: the motor must pull harder at the
      root than what would be needed in a frictionless arm, so that the tip
      tension still meets the requirement (Innovation #6).

The controller is stateless (a function, not an object) so it can be plugged
into RL envs, GUI controllers, or hardware drivers with the same interface.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from .kinematics import (
    ArmGeometry,
    IKResult,
    forward_cable_to_shape,
    forward_kinematics_2cable,
    forward_kinematics_3cable,
    inverse_kinematics_2cable,
    inverse_kinematics_3cable,
)
from .mechanics import (
    CapstanFrictionResult,
    compute_cable_path_length,
    solve_capstan_tension,
)


# ---------------------------------------------------------------------------
# 2-D controller (planar, 2 cables)
# ---------------------------------------------------------------------------


@dataclass
class Controller2CStep:
    """One step of the 2-cable controller."""
    target_pull: float                    # commanded cable pull (m)
    root_tension_command: float           # commanded tension at the motor (N)
    tip_tension_predicted: float          # T(L) under the predicted friction (N)
    friction_loss: float                  # 1 - T(L)/T(0)
    efficiency: float                     # T(L) / T(0)
    ik: IKResult                          # raw IK before friction compensation
    capstan: Optional[CapstanFrictionResult]  # full tension profile, if requested


def plan_2d_pose_step(
    arm: ArmGeometry,
    target_pull: float,
    mu: float = 0.1,
    cable_offset_correction: float = 0.0,
    tip_tension_target: Optional[float] = None,
    cable_offset: Optional[float] = None,
    return_capstan: bool = False,
) -> Controller2CStep:
    """Plan one step of the 2-cable planar controller.

    Args:
        arm: ArmGeometry.
        target_pull: commanded cable pull (m, signed).  Positive pull = bend.
        mu: cable-body friction coefficient.
        cable_offset_correction: extra offset added to the controller-side
                                 cable geometry (for tuning).
        tip_tension_target: if provided, the controller pre-amplifies the root
                            tension so that the predicted tip tension meets
                            this target (N).  If None, no amplification.
        cable_offset: override the arm's cable_offset (m).  Defaults to the
                      arm's own value.
        return_capstan: include the full CapstanFrictionResult (heavier).

    Returns:
        Controller2CStep with the planned root tension and predicted tip
        tension.
    """
    cable_offset = arm.cable_offset if cable_offset is None else cable_offset
    l0 = arm.total_length
    l_top = l0 + (cable_offset + cable_offset_correction) * (target_pull / (2 * (cable_offset + cable_offset_correction))) * 2
    # Simplify: l_top = l0 + target_pull/2 * 2  ... actually for 2-cable
    # we have l_top - l_bottom = 2 d theta_c.  If user gives target_pull as
    # total displacement (i.e. l_top - l0 = +target_pull/2), then:
    l_top = l0 + target_pull / 2.0
    l_bottom = l0 - target_pull / 2.0
    ik = inverse_kinematics_2cable(arm, l_top, l_bottom)

    # Predict the capstan tension along the arm.
    s_grid, kappa_b = _arm_to_curvature_grid(arm, ik.phi)
    # The cable wraps by theta_c, distributed evenly per unit.
    root_tension = 1.0
    capstan = solve_capstan_tension(
        root_tension=root_tension,
        s_grid=s_grid,
        kappa_b=kappa_b,
        mu_const=mu,
        cable_offset=cable_offset,
    )
    tip_tension_predicted = capstan.tip_tension

    # Pre-amplify the root tension if a tip-tension target is given.
    if tip_tension_target is not None and tip_tension_predicted > 0:
        root_tension_command = tip_tension_target / tip_tension_predicted
    else:
        root_tension_command = root_tension

    return Controller2CStep(
        target_pull=target_pull,
        root_tension_command=root_tension_command,
        tip_tension_predicted=tip_tension_predicted * root_tension_command,
        friction_loss=capstan.friction_loss,
        efficiency=capstan.efficiency,
        ik=ik,
        capstan=capstan if return_capstan else None,
    )


# ---------------------------------------------------------------------------
# 3-D controller (3 cables)
# ---------------------------------------------------------------------------


@dataclass
class Controller3CStep:
    """One step of the 3-cable 3-D controller."""
    target_cables: np.ndarray             # commanded cable lengths (m), shape (3,)
    root_tension_command: np.ndarray      # commanded tensions at the motors (N), shape (3,)
    tip_tension_predicted: np.ndarray     # T(L) under the predicted friction (N), shape (3,)
    friction_loss: np.ndarray             # per-cable friction loss, shape (3,)
    efficiency: np.ndarray                # per-cable efficiency, shape (3,)
    ik: IKResult                          # raw IK before friction compensation
    capstan_list: Optional[list]          # one CapstanFrictionResult per cable, if requested


def plan_3d_pose_step(
    arm: ArmGeometry,
    target_cables: np.ndarray,
    mu: float = 0.1,
    tip_tension_target: Optional[np.ndarray] = None,
    cable_offset: Optional[float] = None,
    return_capstan: bool = False,
) -> Controller3CStep:
    """Plan one step of the 3-cable 3-D controller.

    Args:
        arm: ArmGeometry.
        target_cables: commanded cable lengths (m), shape (3,).
        mu: cable-body friction coefficient.
        tip_tension_target: per-cable tip tension target (N), shape (3,).
                            If None, no amplification.
        cable_offset: override the arm's cable_offset (m).
        return_capstan: include the full CapstanFrictionResult per cable.

    Returns:
        Controller3CStep with planned tensions and IK.
    """
    target_cables = np.asarray(target_cables, dtype=float)
    if target_cables.shape != (3,):
        raise ValueError("target_cables must have shape (3,).")
    cable_offset = arm.cable_offset if cable_offset is None else cable_offset
    ik = inverse_kinematics_3cable(arm, target_cables)
    s_grid, kappa_b = _arm_to_curvature_grid(arm, ik.phi)

    # All three cables run along the same physical path -> same wrap angle.
    # The capstan attenuation is the same for all three (they share the same
    # unit sequence, just routed through different cross-section sites).
    # We compute one tension distribution and use it for all three cables,
    # multiplied by each cable's individual root tension.
    base_cap = solve_capstan_tension(
        root_tension=1.0,
        s_grid=s_grid,
        kappa_b=kappa_b,
        mu_const=mu,
        cable_offset=cable_offset,
    )
    efficiency = base_cap.efficiency
    friction_loss = base_cap.friction_loss

    tip_tension_predicted = np.full(3, efficiency)
    root_tension_command = np.ones(3)
    if tip_tension_target is not None:
        tip_tension_target = np.asarray(tip_tension_target, dtype=float)
        if tip_tension_target.shape != (3,):
            raise ValueError("tip_tension_target must have shape (3,).")
        for k in range(3):
            if efficiency > 0:
                root_tension_command[k] = tip_tension_target[k] / efficiency
                tip_tension_predicted[k] = tip_tension_target[k]

    capstan_list = None
    if return_capstan:
        capstan_list = [base_cap] * 3

    return Controller3CStep(
        target_cables=target_cables,
        root_tension_command=root_tension_command,
        tip_tension_predicted=tip_tension_predicted,
        friction_loss=np.full(3, friction_loss),
        efficiency=np.full(3, efficiency),
        ik=ik,
        capstan_list=capstan_list,
    )


# ---------------------------------------------------------------------------
# Higher-level controller:  target pose -> cable commands
# ---------------------------------------------------------------------------


@dataclass
class PoseTarget:
    """Target end-effector pose for the controller."""
    theta_c: float                # total bend (rad), 0 = straight
    alpha: float = 0.0            # bend direction (rad), only used in 3-D


@dataclass
class ControllerPlan:
    """Output of the controller: cable commands + diagnostics."""
    target: PoseTarget
    cable_lengths: np.ndarray     # (2,) or (3,) cable lengths (m)
    root_tensions: np.ndarray     # (2,) or (3,) root tensions (N)
    tip_tensions: np.ndarray      # (2,) or (3,) predicted tip tensions (N)
    efficiency: np.ndarray        # (2,) or (3,) per-cable efficiency
    friction_loss: np.ndarray     # (2,) or (3,) per-cable friction loss
    ik: IKResult                  # the underlying IK result
    capstan: Optional[object]     # CapstanFrictionResult(s), if requested


def plan_2d_pose_target(
    arm: ArmGeometry,
    target: PoseTarget,
    mu: float = 0.1,
    tip_tension_target: Optional[float] = None,
    cable_offset: Optional[float] = None,
    return_capstan: bool = False,
) -> ControllerPlan:
    """Plan a 2-cable controller step from a target pose.

    Args:
        arm: ArmGeometry.
        target: PoseTarget (theta_c only; alpha is ignored for 2-D).
        mu: cable-body friction coefficient.
        tip_tension_target: desired tip tension on the +y cable (N).
        cable_offset: override arm.cable_offset.
        return_capstan: include full CapstanFrictionResult.

    Returns:
        ControllerPlan with cable commands and diagnostics.
    """
    cable_offset = arm.cable_offset if cable_offset is None else cable_offset
    l0 = arm.total_length
    if cable_offset <= 0:
        raise ValueError("cable_offset must be > 0.")
    theta_c = max(0.0, min(arm.max_total_bend, target.theta_c))
    # Cable lengths that produce theta_c:
    # l_top - l_bottom = 2 d theta_c, l_top + l_bottom = 2 L_0
    l_top = l0 + cable_offset * theta_c
    l_bottom = l0 - cable_offset * theta_c
    ik = inverse_kinematics_2cable(arm, l_top, l_bottom)
    s_grid, kappa_b = _arm_to_curvature_grid(arm, ik.phi)
    base_cap = solve_capstan_tension(
        root_tension=1.0, s_grid=s_grid, kappa_b=kappa_b,
        mu_const=mu, cable_offset=cable_offset,
    )
    eff = base_cap.efficiency
    friction_loss = base_cap.friction_loss
    root_tensions = np.ones(2)
    tip_tensions = np.array([eff, eff])
    if tip_tension_target is not None and eff > 0:
        root_tensions[:] = tip_tension_target / eff
        tip_tensions[:] = tip_tension_target
    return ControllerPlan(
        target=target,
        cable_lengths=np.array([l_top, l_bottom]),
        root_tensions=root_tensions,
        tip_tensions=tip_tensions,
        efficiency=np.full(2, eff),
        friction_loss=np.full(2, friction_loss),
        ik=ik,
        capstan=base_cap if return_capstan else None,
    )


def plan_3d_pose_target(
    arm: ArmGeometry,
    target: PoseTarget,
    mu: float = 0.1,
    tip_tension_target: Optional[np.ndarray] = None,
    cable_offset: Optional[float] = None,
    return_capstan: bool = False,
) -> ControllerPlan:
    """Plan a 3-cable controller step from a target pose (theta_c, alpha)."""
    cable_offset = arm.cable_offset if cable_offset is None else cable_offset
    l0 = arm.total_length
    if cable_offset <= 0:
        raise ValueError("cable_offset must be > 0.")
    theta_c = max(0.0, min(arm.max_total_bend, target.theta_c))
    alpha = target.alpha
    cables = np.zeros(3)
    for k in range(3):
        cables[k] = l0 - cable_offset * theta_c * math.cos(alpha - k * 2.0 * math.pi / 3.0)
    ik = inverse_kinematics_3cable(arm, cables)
    s_grid, kappa_b = _arm_to_curvature_grid(arm, ik.phi)
    base_cap = solve_capstan_tension(
        root_tension=1.0, s_grid=s_grid, kappa_b=kappa_b,
        mu_const=mu, cable_offset=cable_offset,
    )
    eff = base_cap.efficiency
    friction_loss = base_cap.friction_loss
    root_tensions = np.ones(3)
    tip_tensions = np.full(3, eff)
    if tip_tension_target is not None:
        tip_tension_target = np.asarray(tip_tension_target, dtype=float)
        if tip_tension_target.shape != (3,):
            raise ValueError("tip_tension_target must have shape (3,).")
        for k in range(3):
            if eff > 0:
                root_tensions[k] = tip_tension_target[k] / eff
                tip_tensions[k] = tip_tension_target[k]
    return ControllerPlan(
        target=target,
        cable_lengths=cables,
        root_tensions=root_tensions,
        tip_tensions=tip_tensions,
        efficiency=np.full(3, eff),
        friction_loss=np.full(3, friction_loss),
        ik=ik,
        capstan=base_cap if return_capstan else None,
    )


def plan_pose_target(
    arm: ArmGeometry,
    target: PoseTarget,
    n_cables: int = 2,
    mu: float = 0.1,
    tip_tension_target: Optional[float] = None,
    cable_offset: Optional[float] = None,
    return_capstan: bool = False,
) -> ControllerPlan:
    """Dispatch helper for either 2-cable or 3-cable planning."""
    if n_cables == 2:
        return plan_2d_pose_target(
            arm, target, mu=mu,
            tip_tension_target=tip_tension_target,
            cable_offset=cable_offset,
            return_capstan=return_capstan,
        )
    if n_cables == 3:
        tgt = None
        if tip_tension_target is not None:
            tgt = np.full(3, float(tip_tension_target))
        return plan_3d_pose_target(
            arm, target, mu=mu,
            tip_tension_target=tgt,
            cable_offset=cable_offset,
            return_capstan=return_capstan,
        )
    raise ValueError("n_cables must be 2 or 3.")


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _arm_to_curvature_grid(
    arm: ArmGeometry,
    phi: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Convert per-unit bend angles to (s_grid, kappa_b) for the capstan.

    The curvature on each unit's neutral axis is kappa_i = phi_i / L_i
    (constant-curvature assumption).  We sample each unit at its midpoint and
    concatenate.
    """
    phi = np.asarray(phi, dtype=float)
    L = arm.unit_arc_lengths
    # Per-unit curvature (kappa = phi / L)
    kappa_units = phi / np.maximum(L, 1e-12)
    # Build a grid with N+1 sample points (entry and exit of each unit)
    s = np.zeros(arm.n_units + 1)
    s[1:] = np.cumsum(L)
    # Curvature grid: kappa at the exit of each unit equals the curvature of
    # that unit (the unit is at constant curvature from entry to exit).
    kappa = np.zeros(arm.n_units + 1)
    kappa[1:] = kappa_units
    # The "midpoint" curvature (more accurate for capstan integration):
    # we add a midpoint sample
    s_mid = 0.5 * (s[:-1] + s[1:])
    kappa_mid = kappa_units
    s_grid = np.concatenate([s, s_mid])
    kappa_b = np.concatenate([kappa, kappa_mid])
    # Sort by s (the midpoints are already in order)
    idx = np.argsort(s_grid)
    return s_grid[idx], kappa_b[idx]


# ---------------------------------------------------------------------------
# Online friction compensation (a small loop that adapts the mu estimate)
# ---------------------------------------------------------------------------


@dataclass
class FrictionCompensator:
    """Online friction compensator with a Kalman-style update.

    The motor measures (or is told) the tip tension T_tip_measured.  The
    controller estimates an effective mu and adjusts the root tension
    accordingly.

    Usage:
        comp = FrictionCompensator(mu_init=0.1, gain=0.5)
        for step in range(N):
            plan = plan_2d_pose_target(arm, target, mu=comp.mu, ...)
            applied_root_tension = plan.root_tensions[0]
            T_measured = ... (from sensor)
            comp.update(T_target=tip_tension_target, T_measured=T_measured,
                        cable_length=plan.cable_lengths[0] - arm.total_length,
                        root_tension=applied_root_tension)
    """
    mu_init: float
    gain: float = 0.5
    ema_alpha: float = 0.2
    mu_min: float = 0.0
    mu_max: float = 1.0
    mu: float = None             # type: ignore
    last_error: float = 0.0

    def __post_init__(self) -> None:
        if self.mu is None:
            self.mu = float(self.mu_init)

    def predict_tip_tension(self, root_tension: float, total_wrap: float) -> float:
        """Closed-form capstan: T(L) = T(0) * exp(-mu * total_wrap)."""
        return float(root_tension) * math.exp(-self.mu * float(total_wrap))

    def update(self, T_target: float, T_measured: float,
               total_wrap: float, root_tension: float) -> None:
        """Update mu estimate based on observed tip tension."""
        if T_target <= 0 or root_tension <= 0 or total_wrap <= 0:
            return
        # Closed-form inversion: T_measured = root_tension * exp(-mu * total_wrap)
        # => mu = -log(T_measured / root_tension) / total_wrap
        ratio = T_measured / root_tension
        if ratio <= 0 or ratio >= 1:
            return
        mu_obs = -math.log(ratio) / total_wrap
        # Exponential moving average
        self.mu = (1 - self.ema_alpha) * self.mu + self.ema_alpha * mu_obs
        self.mu = max(self.mu_min, min(self.mu_max, self.mu))
        self.last_error = (T_target - T_measured) / T_target


__all__ = [
    "Controller2CStep",
    "Controller3CStep",
    "ControllerPlan",
    "PoseTarget",
    "FrictionCompensator",
    "plan_2d_pose_step",
    "plan_3d_pose_step",
    "plan_2d_pose_target",
    "plan_3d_pose_target",
    "plan_pose_target",
]