"""
Tests for the three remaining theoretical gaps:

  T1  Variable-stiffness jamming (jamming.py)
      * engagement law, threshold, cubic spring, saturation
      * friction hysteresis and unpowered holding
      * Janssen stress saturation
      * spiral-level aggregation and stiffness ratio

  T2  Contact stability (contact_stability.py)
      * closed-form capstan grip bound and critical wrap angle
      * friction-cone feasibility on a circle (stable / unstable cases)
      * critical friction bisection
      * normal-force indeterminacy

  T3  Dynamic whipping (whipping.py)
      * energy is conserved without damping
      * damping dissipates monotonically
      * linearized matrices reproduce the string dispersion relation
      * closed-form string frequencies and buckling tension
      * simulation stability and spiral-vs-straight comparison

Run from the design-tool/ folder:
    python -m pytest tests/test_theory_v3.py -v
or
    python tests/test_theory_v3.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import numpy as np
import pytest

from spiral_robot import (
    # T1
    JammingLayerSpec,
    engagement_fraction,
    jamming_moment,
    jamming_stiffness,
    contact_pressure_profile,
    wedge_normal_stress,
    janssen_pressure,
    jamming_hysteresis_loop,
    spiral_jamming_state,
    stiffness_vs_bend_curve,
    self_holding_capacity,
    # T2
    capstan_ratio,
    required_normal_force,
    required_cable_tension,
    critical_wrap_angle,
    grip_margin,
    wrap_angle_rad,
    contacts_on_circle,
    contacts_from_backbone,
    is_grasp_stable,
    load_capacity,
    normal_force_indeterminacy,
    # T3
    RodParams,
    rod_energy,
    rod_dissipation,
    internal_forces,
    damping_forces,
    simulate_rod,
    build_linearized_matrices,
    modal_analysis,
    rigid_mode_tolerance,
    mode_planarity,
    string_wave_speeds,
    string_mode_frequencies,
    critical_tension_for_buckling,
    spiral_backbone,
    straight_backbone,
    whipping_comparison,
    modal_spectrum_comparison,
    format_spectrum_comparison,
)


# ===========================================================================
# T1: Jamming
# ===========================================================================


def _default_layer() -> JammingLayerSpec:
    return JammingLayerSpec(
        L_ov=0.005,
        t=0.0004,
        B=0.010,
        k_g=2.0e8,
        mu_layer=0.4,
        alpha_wedge=math.pi / 12.0,
    )


def test_jamming_threshold():
    """Below phi_c the layer does not touch; above it contacts start."""
    spec = _default_layer()
    print(f"[T1] phi_c = {spec.phi_c:.6f} rad ({math.degrees(spec.phi_c):.3f} deg), "
          f"phi_saturate = {spec.phi_saturate:.6f} "
          f"(f = {spec.engagement_saturation}), "
          f"k_sat = {spec.k_jam_saturated:.4e} N*m/rad")
    # No engagement below threshold
    assert engagement_fraction(0.0, spec) == 0.0
    assert engagement_fraction(spec.phi_c * 0.99, spec) == 0.0
    assert engagement_fraction(spec.phi_c, spec) == 0.0
    # phi_saturate is defined as the rotation reaching f_sat, not f = 1.
    # The engagement law f = 1 - t/(phi L_ov) is asymptotic: two flat
    # plates closing on a linear wedge always retain a gap at the far
    # end, so f = 1 is only reached as phi -> infinity.
    assert abs(
        engagement_fraction(spec.phi_saturate, spec) - spec.engagement_saturation
    ) < 1e-12
    assert engagement_fraction(1e6, spec) > 1.0 - 1e-6
    # Monotone increasing
    phis = np.linspace(spec.phi_c, spec.phi_saturate, 50)
    engs = [engagement_fraction(p, spec) for p in phis]
    assert all(engs[i] <= engs[i + 1] + 1e-12 for i in range(len(engs) - 1))


def test_jamming_moment_monotone_and_zero_at_threshold():
    """The restoring moment must be zero at phi_c and rise monotonically."""
    spec = _default_layer()
    assert jamming_moment(spec.phi_c, spec) == 0.0
    assert jamming_moment(0.0, spec) == 0.0
    phis = np.linspace(spec.phi_c * 1.0001, spec.phi_saturate * 3, 200)
    M = np.array([jamming_moment(p, spec) for p in phis])
    assert np.all(M > 0.0), "jamming moment must be positive once engaged"
    assert np.all(np.diff(M) > 0), "jamming moment must rise monotonically"
    # The stiff end: M -> k_jam_saturated * phi for large phi.
    M_far = jamming_moment(1e6, spec)
    expected = spec.k_jam_saturated * 1e6
    print(f"[T1] moment saturation: M(1e6) = {M_far:.6e}, "
          f"k_sat * phi = {expected:.6e}, rel err = {abs(M_far-expected)/expected:.2e}")
    assert abs(M_far - expected) / expected < 1e-3


def test_jamming_cubic_spring():
    """Just above threshold the moment should grow like (phi-phi_c)^2."""
    spec = _default_layer()
    M_c = jamming_moment(spec.phi_c, spec)
    assert M_c == 0.0
    # Sample just above threshold and check the growth is steep
    eps = spec.phi_c * 1e-2
    M_1 = jamming_moment(spec.phi_c + eps, spec)
    M_2 = jamming_moment(spec.phi_c + 2 * eps, spec)
    ratio = M_2 / max(M_1, 1e-30)
    print(f"[T1] cubic onset: M(phi_c+eps) = {M_1:.4e}, "
          f"M(phi_c+2eps) = {M_2:.4e}, ratio = {ratio:.3f}")
    # For a quadratic ramp M ~ (phi - phi_c)^2, doubling eps gives 4x
    assert 3.0 < ratio < 5.0, f"expected ~4x for quadratic onset, got {ratio}"


def test_jamming_stiffness_rises_and_saturates():
    """k_jam is zero at threshold and rises toward saturation."""
    spec = _default_layer()
    k_c = jamming_stiffness(spec.phi_c, spec)
    assert k_c == 0.0
    # Monotone increasing over the ramp
    phis = np.linspace(spec.phi_c, spec.phi_saturate * 3, 60)
    ks = [jamming_stiffness(p, spec) for p in phis]
    for i in range(len(ks) - 1):
        assert ks[i + 1] >= ks[i] - 1e-6 * max(abs(ks[i]), 1.0), \
            f"stiffness not monotone at {phis[i]:.5f}"
    # Converges to the analytic saturation value
    k_far = jamming_stiffness(spec.phi_saturate * 20, spec)
    rel = abs(k_far - spec.k_jam_saturated) / spec.k_jam_saturated
    print(f"[T1] stiffness saturation: k_far = {k_far:.5e}, "
          f"k_sat_analytic = {spec.k_jam_saturated:.5e}, rel err = {rel:.2e}")
    assert rel < 1e-2, f"stiffness did not saturate: {rel}"


def test_jamming_hysteresis_and_self_holding():
    """The loop must enclose positive area and leave a residual rotation."""
    spec = _default_layer()
    phi_max = spec.phi_saturate * 4
    res = jamming_hysteresis_loop(spec, phi_max=phi_max)
    print(f"[T1] hysteresis: phi_c = {res.phi_c:.6f}, "
          f"phi_breakaway = {res.phi_breakaway:.6f}, "
          f"energy = {res.energy_dissipated:.6e} J, "
          f"holds = {res.holds_at_zero_moment}")
    # Breakaway must exceed threshold by the friction margin
    assert res.phi_breakaway > res.phi_c
    # Energy dissipated must be positive
    assert res.energy_dissipated > 0.0, "hysteresis loop encloses no area"
    # The joint holds load with the external moment removed
    assert res.holds_at_zero_moment
    # Zero friction -> no hysteresis
    spec_f0 = JammingLayerSpec(
        L_ov=spec.L_ov, t=spec.t, B=spec.B, k_g=spec.k_g,
        mu_layer=0.0, alpha_wedge=spec.alpha_wedge,
    )
    res0 = jamming_hysteresis_loop(spec_f0, phi_max=phi_max)
    print(f"[T1] frictionless: phi_breakaway = {res0.phi_breakaway:.6f} "
          f"(should equal phi_c = {spec.phi_c:.6f}), "
          f"energy = {res0.energy_dissipated:.3e} J")
    assert abs(res0.phi_breakaway - spec.phi_c) < 1e-12
    assert res0.energy_dissipated < 1e-12


def test_self_holding_capacity_positive():
    """With friction, the joint can hold a non-zero moment unpowered."""
    spec = _default_layer()
    hold = self_holding_capacity(spec, phi_max=spec.phi_saturate * 4)
    print(f"[T1] self-holding: M_hold = {hold:.4e} N*m "
          f"({hold*1e3:.4f} mN*m)")
    assert hold > 0.0
    spec_f0 = JammingLayerSpec(
        L_ov=spec.L_ov, t=spec.t, B=spec.B, k_g=spec.k_g,
        mu_layer=0.0, alpha_wedge=spec.alpha_wedge,
    )
    assert self_holding_capacity(spec_f0, spec.phi_saturate * 4) == 0.0


def test_contact_pressure_profile():
    """Pressure must be zero before contact and positive after."""
    spec = _default_layer()
    xi, p_below = contact_pressure_profile(spec.phi_c * 0.5, spec)
    assert np.all(p_below == 0.0)
    xi, p_above = contact_pressure_profile(spec.phi_saturate, spec)
    assert p_above[0] == 0.0, "pressure should be zero at xi=0 (no contact yet)"
    assert np.any(p_above > 0.0)
    # Pressure should grow with xi
    engaged = p_above[p_above > 0]
    assert np.all(np.diff(engaged) >= -1e-12), "pressure not monotone in xi"
    print(f"[T1] pressure: max p = {p_above.max():.4e} Pa, "
          f"engaged points = {np.count_nonzero(p_above)}/{len(p_above)}")


def test_wedge_normal_stress_amplifies():
    """Wedge amplification must exceed the applied stress when locked."""
    spec = _default_layer()
    applied = 1000.0
    s_n = wedge_normal_stress(applied, spec)
    amp = s_n / applied
    expected = 1.0 / (math.sin(spec.alpha_wedge) * (1.0 - spec.mu_layer * math.tan(spec.alpha_wedge)))
    print(f"[T1] wedge: applied = {applied:.1f} Pa -> normal = {s_n:.1f} Pa, "
          f"amplification = {amp:.3f} (closed form {expected:.3f})")
    assert abs(amp - expected) < 1e-9
    assert amp > 1.0, "wedge did not amplify"
    # Too wide a wedge -> no self-locking
    spec_wide = JammingLayerSpec(
        L_ov=spec.L_ov, t=spec.t, B=spec.B, k_g=spec.k_g,
        mu_layer=0.4, alpha_wedge=math.radians(80.0),
    )
    assert math.isinf(wedge_normal_stress(applied, spec_wide))


def test_janssen_saturation():
    """Janssen stress must rise from zero then saturate."""
    sigma_inf = 1000.0
    h = 0.001
    mu_w = 0.3
    k_ratio = 0.5
    depths = [0.0, 0.001, 0.01, 0.1, 1.0]
    vals = [janssen_pressure(sigma_inf, z, h, mu_w, k_ratio) for z in depths]
    sat = janssen_pressure(sigma_inf, 1e6, h, mu_w, k_ratio)
    print(f"[T1] janssen: {[f'{v:.1f}' for v in vals]}, saturated = {sat:.1f} Pa")
    # No overburden at the free surface
    assert vals[0] == 0.0
    for i in range(len(vals) - 1):
        assert vals[i + 1] > vals[i], f"janssen not monotone at {depths[i]}"
    # The saturation limit is a property of the material, not the depth
    assert abs(sat - sigma_inf) < 1e-6 * sigma_inf
    # Analytical value at a finite depth
    lam = h / (k_ratio * mu_w)
    expected = sigma_inf * (1.0 - math.exp(-h / lam))
    print(f"[T1] janssen characteristic length lambda = {lam:.6f} m, "
          f"sigma(h) = {vals[1]:.4f} (expected {expected:.4f})")
    assert abs(vals[1] - expected) < 1e-12
    # The wall friction must be able to build a limit at all
    with pytest.raises(ValueError):
        janssen_pressure(sigma_inf, 0.01, h, mu_w, k_ratio=1.0)


def test_spiral_jamming_aggregation():
    """Aggregating over N units must raise total stiffness."""
    b, dtheta, n_units = 0.22, math.pi / 6.0, 12
    res_low = spiral_jamming_state(
        b=b, dtheta=dtheta, n_units=n_units, phi_max=0.05,
    )
    res_high = spiral_jamming_state(
        b=b, dtheta=dtheta, n_units=n_units, phi_max=math.pi / 3.0,
    )
    print(f"[T1] spiral jamming: phi=0.05 -> ratio = {res_low.stiffness_ratio:.3f}, "
          f"n_jammed = {res_low.n_jammed}; "
          f"phi=pi/3 -> ratio = {res_high.stiffness_ratio:.3f}, "
          f"n_jammed = {res_high.n_jammed}")
    assert res_low.n_jammed == 0
    assert res_high.n_jammed == n_units
    assert res_high.stiffness_ratio > res_low.stiffness_ratio
    # The fully packed state (phi = dtheta) should jam
    res_packed = spiral_jamming_state(
        b=b, dtheta=dtheta, n_units=n_units, phi_max=dtheta,
    )
    print(f"[T1] spiral jamming at packed state (phi=dtheta): "
          f"ratio = {res_packed.stiffness_ratio:.3e}, "
          f"grip moment = {res_packed.total_grip_moment:.4e} N*m")
    assert res_packed.stiffness_ratio > 100.0, \
        f"packing did not produce a large stiffness jump: {res_packed.stiffness_ratio}"
    # Engagement fraction should be reported
    assert np.all(res_packed.engagement > 0.0)


def test_stiffness_curve_monotone():
    """The sweep helper must return a monotone rising curve."""
    spec = _default_layer()
    phi, k = stiffness_vs_bend_curve(spec, phi_max=math.pi / 2.0)
    assert len(phi) == len(k)
    for i in range(len(k) - 1):
        assert k[i + 1] >= k[i] - 1e-6, f"non-monotone at {phi[i]}"
    print(f"[T1] stiffness curve: k(0) = {k[0]:.3e}, "
          f"k(pi/2) = {k[-1]:.3e}")


# ===========================================================================
# T2: Contact stability
# ===========================================================================


def test_capstan_grip_bound():
    """The required normal force must follow the closed-form capstan bound."""
    T_root, mu, alpha = 2.0, 0.3, 2.0
    ratio = capstan_ratio(alpha, mu)
    N = required_normal_force(T_root, alpha, mu)
    N_ref = T_root * (1.0 - ratio) / mu
    print(f"[T2] capstan: ratio = {ratio:.6f}, N = {N:.6f} N (ref {N_ref:.6f})")
    assert abs(N - N_ref) < 1e-12
    # Grows exponentially in wrap angle
    N_2a = required_normal_force(T_root, 2.0 * alpha, mu)
    ratio_growth = N_2a / N
    print(f"[T2] capstan: N(2alpha)/N(alpha) = {ratio_growth:.4f} "
          f"(predicted {1.0 + ratio:.4f})")
    assert abs(ratio_growth - (1.0 + ratio)) < 1e-9
    # Zero wrap -> zero normal force
    assert required_normal_force(T_root, 0.0, mu) == 0.0


def test_critical_wrap_angle():
    """alpha* must exactly cancel the required normal force."""
    T_root, mu, load = 2.0, 0.3, 1.0
    a_star = critical_wrap_angle(load, T_root, mu)
    N_at = required_normal_force(T_root, a_star, mu)
    print(f"[T2] critical wrap: alpha* = {a_star:.6f} rad "
          f"({math.degrees(a_star):.2f} deg), N(alpha*) = {N_at:.6f} N "
          f"(load = {load} N)")
    assert abs(N_at - load) < 1e-9 * max(load, 1.0)
    # Grip margin below and above
    assert grip_margin(load, T_root, 0.5 * a_star, mu) < 1.0
    assert grip_margin(load, T_root, 2.0 * a_star, mu) > 1.0
    print(f"[T2] grip margin at 0.5*alpha* = "
          f"{grip_margin(load, T_root, 0.5*a_star, mu):.4f}, "
          f"at 2*alpha* = {grip_margin(load, T_root, 2.0*a_star, mu):.4f}")
    # The capstan relation has a ceiling: no wrap angle can carry a load
    # whose mu*load exceeds the available root tension.
    assert critical_wrap_angle(2.0, T_root=0.5, mu=0.3) == float("inf")
    assert critical_wrap_angle(load, T_root, mu=0.0) == float("inf")
    assert critical_wrap_angle(load, T_root=0.0, mu=mu) == float("inf")


def test_required_cable_tension_round_trip():
    """required_cable_tension and critical_wrap_angle are exact inverses."""
    mu, alpha = 0.3, math.pi / 2.0
    for load in (0.1, 1.0, 4.0):
        T = required_cable_tension(load, alpha, mu)
        back = critical_wrap_angle(load, T, mu)
        assert abs(back - alpha) < 1e-9 * alpha, \
            f"round trip failed: {back} vs {alpha}"
    # Frictionless contact cannot transmit a load at all
    assert required_cable_tension(1.0, alpha, 0.0) == float("inf")
    # More wrap needs less tension for the same load
    T_90 = required_cable_tension(1.0, math.pi / 2.0, mu)
    T_270 = required_cable_tension(1.0, 3.0 * math.pi / 2.0, mu)
    print(f"[T2] tension for 1 N at mu=0.3: 90deg = {T_90:.4f} N, "
          f"270deg = {T_270:.4f} N")
    assert T_270 < T_90


def test_grasp_stable_on_circle_light_load():
    """A light load on a fully wrapped circular object should be feasible."""
    R = 0.05
    contacts = contacts_on_circle(radius=R, n_contacts=16)
    mu = 0.5
    T_max = 20.0
    # Applied wrench: a small downward force.
    W = np.array([0.0, -0.5, 0.0])
    res = is_grasp_stable(contacts, W, mu=mu, cable_tension_max=T_max)
    print(f"[T2] circle light load: feasible = {res.feasible}, "
          f"residual = {res.residual:.3e}, "
          f"N_total = {res.total_normal_force:.6f} N, "
          f"grip margin = {res.grip_margin:.4f}, "
          f"wrap = {math.degrees(res.wrap_angle):.1f} deg")
    assert res.feasible, f"grasp should be feasible, residual={res.residual}"
    assert res.residual < 1e-6
    # The minimum-grip solution must sit inside every friction cone
    assert res.min_local_margin <= 1.0 + 1e-6
    # And use far less than the actuator can deliver
    assert res.grip_margin > 1.0
    assert res.total_normal_force > 0.0


def test_grasp_capacity_needs_an_actuation_limit():
    """A bare friction cone can never fail on a heavy load.

    The friction-cone criterion asks whether SOME admissible force set
    exists, and pressing harder is always allowed, so a large torque is
    always graspable with an ideal actuator.  Load capacity only becomes
    a meaningful question once the tension the arm can apply is bounded
    by the capstan relation.  This test pins that distinction down.
    """
    R = 0.05
    contacts = contacts_on_circle(radius=R, n_contacts=16)
    W = np.array([0.0, 0.0, 50.0])       # 50 N*m of pure torque
    mu = 0.1

    ideal = is_grasp_stable(contacts, W, mu=mu)
    print(f"[T2] pure torque, ideal actuator: feasible = {ideal.feasible}, "
          f"N_total = {ideal.total_normal_force:.1f} N")
    assert ideal.feasible, "an unbounded actuator can always press harder"
    assert ideal.grip_margin == float("inf")

    # Bound the tension and the same load becomes infeasible.
    capped = is_grasp_stable(contacts, W, mu=mu, cable_tension_max=20.0)
    print(f"[T2] pure torque, 20 N cables: feasible = {capped.feasible}, "
          f"grip margin = {capped.grip_margin:.4f}")
    assert not capped.feasible
    assert capped.residual == float("inf")
    assert capped.grip_margin == 0.0

    # The threshold is monotone in the available tension
    thresholds = []
    for T in (20.0, 200.0, 2000.0):
        r = is_grasp_stable(contacts, W, mu=mu, cable_tension_max=T)
        thresholds.append(r.feasible)
    print(f"[T2] torque feasibility vs tension: {thresholds}")
    assert thresholds == [False, False, True]


def test_load_capacity_grows_with_wrap_coverage():
    """Capacity is set by angular coverage and saturates at full wrap."""
    R, mu, T_max = 0.05, 0.5, 20.0
    down = (0.0, -1.0, 0.0)
    torque = (0.0, 0.0, 1.0)

    caps = {}
    for span in (90, 180, 270, 360):
        c = contacts_on_circle(
            radius=R, n_contacts=16,
            arc_from_deg=-span / 2.0, arc_to_deg=span / 2.0,
        )
        caps[span] = (load_capacity(c, down, mu, T_max),
                      load_capacity(c, torque, mu, T_max),
                      math.degrees(wrap_angle_rad(c)))
    for span, (cd, ct, deg) in caps.items():
        print(f"[T2] wrap {span:3d} deg ({deg:5.1f} swept): "
              f"capacity down = {cd:8.3f} N, torque = {ct:7.4f} N*m")

    # A quadrant of contacts all face the same way: nothing to grip against
    assert caps[90][0] == 0.0
    assert caps[90][1] == 0.0
    # Coverage must help, monotonically
    assert caps[180][0] > 0.0
    assert caps[270][0] > caps[180][0]
    assert caps[360][0] >= caps[270][0] - 1e-6
    # Torque needs contacts on BOTH sides, so it only becomes possible
    # once the wrap reaches a half turn
    assert caps[180][1] > 0.0
    # And the friction-grasp model saturates at full circumferential cover
    assert abs(caps[360][0] - caps[270][0]) / caps[360][0] < 0.05
    # An ideal actuator is unbounded
    c = contacts_on_circle(radius=R, n_contacts=16)
    assert load_capacity(c, down, mu) == float("inf")


def test_normal_force_indeterminacy():
    """Grip has a floor set by the load and a ceiling set by the cables."""
    R = 0.05
    contacts = contacts_on_circle(radius=R, n_contacts=16)
    mu, T_max = 0.6, 20.0
    W = np.array([0.0, -0.3, 0.0])
    ind = normal_force_indeterminacy(contacts, W, mu=mu, cable_tension_max=T_max)
    print(f"[T2] indeterminacy: N_min = {ind.N_min:.6f}, "
          f"N_max = {ind.N_max:.6f}, ratio = {ind.width_ratio:.4f}, "
          f"indeterminate = {ind.is_indeterminate}")
    assert ind.N_min > 0.0
    # The ceiling is the capstan bound T_max / mu
    assert abs(ind.N_max - T_max / mu) < 1e-9
    assert ind.width_ratio >= 1.0
    assert ind.is_indeterminate, "a bounded arm should have grip headroom"
    # The grip actually needed must be the floor
    res = is_grasp_stable(contacts, W, mu=mu, cable_tension_max=T_max)
    assert abs(ind.N_min - res.total_normal_force) < 1e-9
    # Without an actuation limit the ceiling is infinite
    ind_ideal = normal_force_indeterminacy(contacts, W, mu=mu)
    assert ind_ideal.N_max == float("inf")
    assert ind_ideal.width_ratio == float("inf")


def test_contacts_from_backbone():
    """Building contacts from a conformed polyline must work."""
    R = 0.05
    th = np.linspace(-0.5 * math.pi, 0.5 * math.pi, 40)
    x = R * np.cos(th) + R
    y = R * np.sin(th)
    contacts = contacts_from_backbone(x, y, object_center=(R, 0.0), decimate=2)
    assert len(contacts) >= 3
    # Normals must be unit length
    for c in contacts:
        assert abs(np.linalg.norm(c.normal) - 1.0) < 1e-12
    # Arc positions must be increasing
    arcs = [c.arc_position for c in contacts]
    assert all(arcs[i] <= arcs[i + 1] + 1e-12 for i in range(len(arcs) - 1))
    print(f"[T2] backbone contacts: {len(contacts)} points, "
          f"arc span = {arcs[-1]:.4f} m")


# ===========================================================================
# T3: Whipping
# ===========================================================================


def _straight_rod(**overrides) -> tuple:
    n = 21
    length = 1.0
    p = RodParams(
        length=length, n_nodes=n,
        mass_per_length=0.05, EA=5.0, EI=1.0e-3,
        damping_c=0.0, gravity=0.0, base_pinned=True,
    )
    for k, v in overrides.items():
        setattr(p, k, v)
    r0 = straight_backbone(length, n)
    return p, r0


def test_rod_energy_positive_and_quadratic():
    """Energy must be quadratic in displacement about the rest shape."""
    p, r0 = _straight_rod()
    E0 = rod_energy(r0, np.zeros_like(r0), p)
    assert E0 < 1e-9, f"rest configuration should have ~zero energy, got {E0}"
    # Pure stretch
    r = r0.copy()
    r[-1, 0] += 0.01
    E = rod_energy(r, np.zeros_like(r), p)
    print(f"[T3] energy: rest = {E0:.3e}, stretched = {E:.4e} J")
    assert E > 0.0
    # Quadratic: doubling displacement quadruples energy
    r2 = r0.copy()
    r2[-1, 0] += 0.02
    E2 = rod_energy(r2, np.zeros_like(r2), p)
    assert abs(E2 / E - 4.0) < 1e-6, f"energy not quadratic: ratio {E2/E}"


def test_internal_forces_zero_at_rest():
    """A straight uniformly-spaced rod has zero internal force."""
    p, r0 = _straight_rod()
    F = internal_forces(r0, p)
    fmax = float(np.max(np.abs(F)))
    print(f"[T3] internal force at rest: max |F| = {fmax:.3e} N")
    assert fmax < 1e-9, f"straight rod should have zero internal force: {fmax}"


def test_damping_dissipates():
    """Axial damping power must be non-negative and zero when at rest."""
    p, r0 = _straight_rod(damping_c=0.1)
    P0 = rod_dissipation(r0, np.zeros_like(r0), p)
    assert P0 == 0.0
    v = np.zeros_like(r0)
    v[-1, 0] = 0.5
    P = rod_dissipation(r0, v, p)
    assert P > 0.0
    # Damping forces must sum to zero (internal, momentum-conserving)
    Fd = damping_forces(r0, v, p)
    net = Fd.sum(axis=0)
    print(f"[T3] damping: P = {P:.4e} W, net internal force = {net}")
    assert np.max(np.abs(net)) < 1e-9, f"damping not momentum conserving: {net}"


def test_energy_conserved_without_damping():
    """With no damping and no gravity, energy must be conserved."""
    p, r0 = _straight_rod(damping_c=0.0, gravity=0.0)
    v0 = np.zeros_like(r0)
    v0[:, 1] = 0.05 * np.sin(np.linspace(0, math.pi, p.n_nodes))
    E0 = rod_energy(r0, v0, p)
    out = simulate_rod(
        p, r0, v0=v0, t_span=(0.0, 0.5), n_outputs=60, gravity_vec=(0, 0, 0),
    )
    energies = np.array([
        rod_energy(out["r"][k], out["v"][k], p) for k in range(len(out["t"]))
    ])
    drift = float(np.max(np.abs(energies - E0)) / max(abs(E0), 1e-12))
    print(f"[T3] energy conservation: E0 = {E0:.6e} J, "
          f"max drift = {drift:.2e}")
    assert drift < 1e-3, f"energy drifted: {drift}"


def test_string_dispersion_verified():
    """With bending -> 0, the linearized rod must reproduce the string
    dispersion relation f_n = (n pi / 2L) sqrt(T / mu) for fixed-free.

    Which parameter is the tension is the whole point.  A segment resists
    motion along itself at k_s = EA/ds and perpendicular to itself at
    k_s * beta with beta = (|d| - rest)/|d| = T/EA, so the transverse
    stiffness is the actual axial TENSION, not EA.  Setting EA = T and
    leaving pre_tension at 0 -- as this test used to -- gives beta = 0 and
    therefore no transverse stiffness at all, i.e. an all-zero spectrum.

    The transverse modes of a base-pinned arm are 2D polarisations, so
    the computed spectrum comes in degenerate pairs and the longitudinal
    modes (which sit at (1/4L) sqrt(EA/mu) and scale with EA, not T)
    interleave with them.  Taking EA large pushes the longitudinal modes
    well above the transverse ones, so indices 0, 2, 4 are the three
    transverse modes and should track the analytic 1 : 3 : 5 pattern.
    """
    n = 61
    length = 1.0
    tension = 0.5
    mu_lin = 0.05
    EA = 200.0                      # >> tension, so axial modes sit high
    p = RodParams(
        length=length, n_nodes=n, mass_per_length=mu_lin,
        EA=EA, EI=0.0, pre_tension=tension, damping_c=0.0, gravity=0.0,
        base_pinned=True,
    )
    r0 = straight_backbone(length, n)
    res = modal_analysis(p, r0, n_modes=8)
    f_all = res.frequencies_hz[:6]
    f_trans = f_all[0::2]           # one polarisation per transverse mode
    f_ref = string_mode_frequencies(
        tension=tension, mass_per_length=mu_lin, length=length,
        n_modes=3, boundary="fixed-free",
    )
    print(f"[T3] string modes (transverse) = {np.round(f_trans, 4)} Hz")
    print(f"[T3] string modes (ref)        = {np.round(f_ref, 4)} Hz")
    print(f"[T3] rel err per mode          = "
          f"{np.round(np.abs(f_trans - f_ref) / f_ref, 5)}")

    # All three transverse modes must match the analytic 1:3:5 series.
    for k, (fs, fr) in enumerate(zip(f_trans, f_ref)):
        assert abs(fs - fr) / fr < 0.02, \
            f"string mode {k + 1} off by {abs(fs - fr) / fr:.3%}"

    # Each transverse mode must be a degenerate polarisation pair.
    for k in range(3):
        lo, hi = f_all[2 * k], f_all[2 * k + 1]
        assert abs(hi - lo) / lo < 1e-6, f"mode {k + 1} pair not degenerate"

    # The tension sets the scale, not EA:  f1 ~ sqrt(T / mu).
    f_quarter = modal_analysis(
        RodParams(length=length, n_nodes=n, mass_per_length=mu_lin,
                  EA=EA, EI=0.0, pre_tension=tension / 4.0,
                  damping_c=0.0, gravity=0.0, base_pinned=True),
        r0, n_modes=1,
    ).frequencies_hz[0]
    ratio = f_trans[0] / f_quarter
    print(f"[T3] f1(T)/f1(T/4) = {ratio:.4f} (analytic 2.0)")
    assert abs(ratio - 2.0) < 0.02

    # ... and at fixed tension, EA must not move the transverse modes.
    f_soft = modal_analysis(
        RodParams(length=length, n_nodes=n, mass_per_length=mu_lin,
                  EA=2.0, EI=0.0, pre_tension=tension,
                  damping_c=0.0, gravity=0.0, base_pinned=True),
        r0, n_modes=1,
    ).frequencies_hz[0]
    print(f"[T3] f1 at EA=2 vs EA=200: {f_soft:.6f} vs {f_trans[0]:.6f}")
    assert abs(f_soft - f_trans[0]) / f_trans[0] < 1e-9

    # Regression guard for the misconception above: without pre-tension
    # the arm has no transverse stiffness whatsoever.
    f_slack = modal_analysis(
        RodParams(length=length, n_nodes=n, mass_per_length=mu_lin,
                  EA=EA, EI=0.0, pre_tension=0.0,
                  damping_c=0.0, gravity=0.0, base_pinned=True),
        r0, n_modes=2,
    ).frequencies_hz[:2]
    print(f"[T3] modes with no pre-tension = {np.round(f_slack, 6)} Hz")
    assert np.max(f_slack) < 1e-6, \
        "a slack arm should have no transverse stiffness, not a string one"


def test_critical_tension_for_buckling():
    """T_cr must scale as EI / L^2."""
    EI, L = 1.0e-2, 1.0
    T1 = critical_tension_for_buckling(L, EI, n_modes=1, boundary="pinned-pinned")
    T2 = critical_tension_for_buckling(L, EI, n_modes=2, boundary="pinned-pinned")
    print(f"[T3] buckling: T_cr(1) = {T1:.6f} N, T_cr(2) = {T2:.6f} N, "
          f"ratio = {T2/T1:.3f} (expected 4.0)")
    assert abs(T1 - EI * math.pi ** 2) < 1e-12
    assert abs(T2 / T1 - 4.0) < 1e-9
    # Doubling EI doubles T_cr
    assert abs(critical_tension_for_buckling(L, 2 * EI) / T1 - 2.0) < 1e-9
    # Halving L quadruples T_cr
    assert abs(critical_tension_for_buckling(L / 2, EI) / T1 - 4.0) < 1e-9


def test_rigid_mode_tolerance_ignores_rounding_noise():
    """Rigid-body eigenvalues that come out as rounding noise (here 4.3e-11
    against a largest eigenvalue of 1.4e5, i.e. about 1e-6 Hz) must not be
    taken as the fundamental; the softest elastic mode (0.44) must be."""
    w2 = np.array([0.0, 4.3e-11, 0.44, 0.44, 4.6, 1.4e5])
    tol = rigid_mode_tolerance(w2)
    assert 4.3e-11 < tol < 0.44
    assert rigid_mode_tolerance(np.array([])) == 0.0


def test_modal_frequencies_increase_with_EI():
    """A stiffer arm must wh less: fundamental frequency rises with EI."""
    n = 31
    length = 1.0
    r0 = straight_backbone(length, n)
    f0s = []
    for EI in (1e-4, 1e-2):
        p = RodParams(
            length=length, n_nodes=n, mass_per_length=0.05,
            EA=2.0, EI=EI, damping_c=0.0, gravity=0.0, base_pinned=True,
        )
        res = modal_analysis(p, r0, n_modes=4)
        f0s.append(res.fundamental_hz)
    print(f"[T3] fundamental vs EI: EI=1e-4 -> {f0s[0]:.4f} Hz, "
          f"EI=1e-2 -> {f0s[1]:.4f} Hz")
    assert f0s[0] > 0.0
    assert f0s[1] > f0s[0], "stiffer arm should have a higher fundamental frequency"


def test_simulation_runs_and_damps():
    """A pre-tensioned, damped simulation must lose energy monotonically."""
    n = 25
    length = 1.0
    # The cables hold the arm under tension.  Without pre-tension a
    # straight rod has NO transverse stiffness (a rigid sideways velocity
    # is an exact equilibrium), so this test would be checking nothing.
    p = RodParams(
        length=length, n_nodes=n, mass_per_length=0.05,
        EA=2.0, EI=1e-3, pre_tension=0.5, damping_c=0.5,
        gravity=0.0, base_pinned=True,
    )
    r0 = straight_backbone(length, n)
    # A straight rod at nominal spacing is in equilibrium under the
    # pre-tension: every INTERIOR node carries no net force, and the two
    # ends carry exactly +/-T (the base reaction is supplied by the pin,
    # which _rhs zeroes out).
    F0 = internal_forces(r0, p)
    interior = np.max(np.abs(F0[1:-1]))
    print(f"[T3] pre-tension T = {p.pre_tension} N: "
          f"max |F| interior = {interior:.3e} N, "
          f"F_base = {F0[0, 0]:.4f} N, F_tip = {F0[-1, 0]:.4f} N")
    assert interior < 1e-9, \
        f"pre-tensioned straight rod is not in equilibrium inside: {interior}"
    assert abs(F0[0, 0] - p.pre_tension) < 1e-9
    assert abs(F0[-1, 0] + p.pre_tension) < 1e-9

    v0 = np.zeros_like(r0)
    v0[:, 1] = 0.1
    out = simulate_rod(
        p, r0, v0=v0, t_span=(0.0, 1.0), n_outputs=100, gravity_vec=(0, 0, 0),
    )
    energies = np.array([
        rod_energy(out["r"][k], out["v"][k], p) for k in range(len(out["t"]))
    ])
    print(f"[T3] damped sim: E(0) = {energies[0]:.4e}, "
          f"E(end) = {energies[-1]:.4e}, "
          f"loss = {1 - energies[-1]/energies[0]:.2%}, "
          f"tip speed max = {out['tip_speed'].max():.4e} m/s")
    assert energies[0] > 0.0
    assert energies[-1] < energies[0], "damped system did not lose energy"
    assert np.all(np.isfinite(out["r"]))
    # The tip must actually move: the pre-tension has to pull it back.
    assert out["tip_speed"].max() > 0.1
    assert np.std(out["tip"][:, 1]) > 1e-6, "tip never moved off the axis"
    # Damping removes energy, so the trace must be non-increasing
    # (up to integrator noise on a nearly-conservative stretch part).
    assert np.all(np.diff(energies) <= 1e-12 * max(energies[0], 1e-12))


def test_mode_planarity_handles_degenerate_transverse_pair():
    """On a straight rod the y and z transverse polarisations are
    frequency-degenerate, so the eigensolver returns an arbitrary
    rotation in the (y, z) subspace.  The raw energy fractions then
    come back as intermediate values, not 1.0 / 0.0, and threshold
    classification of out-of-plane vs in-plane fails.  `mode_planarity`
    must detect the degenerate pair and rotate the basis to the
    natural one, so that the same threshold that works on a coil also
    works on a straight rod.

    A coil is included as the non-degenerate control: each transverse
    order is well separated in frequency, so the eigensolver returns
    clean y and z eigenvectors and the rotation is the identity.  The
    test asserts both that the rotation does nothing on a coil and that
    it does the right thing on a straight rod.
    """
    n = 40

    def pl(EA):
        p = RodParams(length=1.0, n_nodes=n, mass_per_length=0.05,
                      EA=EA, EI=2.0e-4, pre_tension=0.5, damping_c=0.0,
                      gravity=0.0, base_pinned=True)
        m = modal_analysis(p, straight_backbone(1.0, n), n_modes=8)
        return m.frequencies_hz, mode_planarity(m)

    for EA in (2.0, 200.0):
        f, p = pl(EA)
        print(f"[T3] EA={EA:>5}: planarity = " + " ".join(f"{v:.3f}" for v in p))
        # After the rotation every mode is either 1.0, 0.0, or within
        # round-off of one of those -- the latter only for the singleton
        # in-plane modes (the longitudinal mode), which the rotation
        # does not touch.  Anything materially in (0, 1) is a degenerate
        # pair that escaped detection.
        assert np.all(np.minimum(np.abs(p), np.abs(p - 1.0)) < 1e-9), \
            f"EA={EA} still has intermediate planarity: {p}"
        # And the y/z pair at the fundamental is preserved as a pair:
        # one 1.0 and one 0.0.
        assert p[0] + p[1] == 1.0, f"fundamental pair is not (1, 0): {p[:2]}"
        # Fundamental must be a degenerate pair in frequency.
        assert abs(f[0] - f[1]) < 1e-9, "fundamental pair must be degenerate"

    # Coil control: with a non-degenerate spectrum the rotation is the
    # identity, so the raw and rotated planarities must coincide to
    # round-off, and every transverse order MUST be cleanly 1.0 (y-mode).
    p_coil = RodParams(length=1.0, n_nodes=n, mass_per_length=0.05,
                       EA=2.0, EI=2.0e-4, pre_tension=0.5, damping_c=0.0,
                       gravity=0.0, base_pinned=True)
    r0 = spiral_backbone(b=0.06, a=0.05, n_turns=2.0, n_nodes=n)
    m = modal_analysis(p_coil, r0, n_modes=8)
    pl_coil = mode_planarity(m)
    print("[T3] coil planarity: " + " ".join(f"{v:.3f}" for v in pl_coil))
    # Several y-modes expected.
    n_y = int(np.sum(pl_coil == 1.0))
    assert n_y >= 3, f"coil should expose several y-modes, got {n_y}"
    # All y-modes at exactly 1.0 (no rotation needed).
    assert np.all(pl_coil[pl_coil > 0.5] == 1.0)


def test_spiral_vs_straight_fundamental():
    """Compare the fundamental frequency of coiled backbones against a
    straight one, and confirm the ordering is finite and positive.

    The point of the check is not that the coil has a different
    fundamental -- it does not, because the fundamental of a tensioned arm
    is set by its length and tension -- but that (a) the computed value
    lands near the analytic taut-string frequency, and (b) coiling breaks
    the degenerate fundamental pair that a straight rod has.
    """
    bs = (0.01, 0.03, 0.06, 0.10)
    out = whipping_comparison(
        length=1.0, n_nodes=40,
        b_values=bs,
        a=0.05, n_turns=2.0, mu=0.05, EA=2.0, EI=2.0e-4, tension=0.5,
    )
    print("[T3] whipping comparison (fundamental Hz):")
    for key in bs:
        print(f"       b = {key:.2f}: f1 = {out[key].fundamental_hz:.4f} Hz")
    print(f"       straight: f1 = {out['straight'].fundamental_hz:.4f} Hz")
    print(f"       string ref: f1 = {out['string'][0]:.4f} Hz")
    for key in bs:
        assert out[key].fundamental_hz > 0.0
    assert out["straight"].fundamental_hz > 0.0
    assert out["string"][0] > 0.0

    # (a) The discrete arm must reproduce the analytic fixed-free string
    # frequency to within a few percent, otherwise the transverse
    # stiffness is wrong.
    for key in bs:
        assert abs(out[key].fundamental_hz / out["string"][0] - 1.0) < 0.05, \
            f"b={key} fundamental is far from the taut-string reference"

    # (b) A straight rod's first two modes are degenerate; a coil splits
    # them apart, which is the first shape-dependent effect.
    f1, f2 = out["straight"].frequencies_hz[:2]
    assert abs(f2 - f1) / f1 < 1e-6, "straight rod modes should be degenerate"
    for key in bs:
        g1, g2 = out[key].frequencies_hz[:2]
        assert (g2 - g1) / g1 > 0.1, \
            f"b={key} did not break the fundamental degeneracy"


def test_out_of_plane_branch_is_coil_invariant():
    """Coiling must not move the out-of-plane branch, at all.

    The coil lies in the x-z plane, so its tangent always does too and the
    y direction is perpendicular to it everywhere.  y-motion is therefore
    purely transverse along the whole arm, governed by the same 1D
    operator as the straight rod's transverse modes, and reparametrising
    the rod by arc length is an isometry for that operator.  So the
    out-of-plane spectrum must equal the straight rod's to round-off,
    independent of pitch -- that equality is the sharpest assertion in
    the whole T3 suite, because any coupling leakage shows up here
    immediately rather than as a small trend.

    What coiling DOES do is add a second, in-plane branch, because
    in-plane motion has a component along the local tangent and is
    resisted at the full EA/ds rather than at k_s * beta = T/ds.  That
    branch must be strictly stiffer than the out-of-plane fundamental.
    """
    bs = (0.01, 0.03, 0.06, 0.10)
    res = modal_spectrum_comparison(
        length=1.0, n_nodes=40, b_values=bs,
        a=0.05, n_turns=2.0, mu=0.05, EA=2.0, EI=2.0e-4, tension=0.5,
        n_modes=12, n_convergence=(),
    )
    for b in bs:
        c = res[b]
        oop = c["out_of_plane"]
        drift = float(np.max(oop["rel_error_vs_straight"]))
        stiff = c["in_plane"]["stiffening_vs_out_of_plane"]
        print(f"[T3] b={b:.2f}: {oop['indices'].size} out-of-plane modes, "
              f"max drift from straight = {drift:.2e}, "
              f"f1 in-plane stiffening = {stiff[0]:.4f}")
        assert oop["indices"].size >= 3, "expected several transverse orders"
        assert drift < 1e-9, (
            f"b={b} moved the out-of-plane branch by {drift:.2e}; it must be "
            "identical to the straight rod's, so anything above round-off "
            "is a bug"
        )
        assert stiff[0] > 0.1, (
            f"b={b} in-plane fundamental is only {stiff[0]:.1%} above the "
            "out-of-plane one; axial stiffening should make it much stiffer"
        )
    # The residual must be round-off, not a trend in b.
    drifts = [float(np.max(res[b]["out_of_plane"]["rel_error_vs_straight"]))
              for b in bs]
    assert max(drifts) < 1e-9 and min(drifts) > 0.0


def test_tensioned_beam_stiffening_is_not_discretisation_error():
    """The gap between the transverse modes and the string series is
    physical, and must be attributed correctly.

    The straight rod's transverse modes come in degenerate polarisation
    pairs, so planarity classification is arbitrary for it and cannot be
    used to pick a branch; but the frequencies within a pair are equal, so
    taking every other index isolates one polarisation per order.  With EA
    large the in-plane and longitudinal modes are pushed above the
    transverse ones, so indices 0, 2, 4, ... are exactly the transverse
    orders.

    The claim under test has two halves:

      * With EI = 0 every order converges to the string series from
        BELOW, at the same second-order rate -- a pure discretisation
        error that vanishes under refinement.
      * With EI > 0 each order converges to a limit ABOVE 1, and that
        limit grows with the order as EI k_n^2 / T with
        k_n = (2n-1)pi/2L.  This does not vanish, so the high-order gap
        to the string series is bending stiffness, not a numerical error,
        and reporting it as one would misread a tensioned beam.
    """
    L, MU, T, EA = 1.0, 0.05, 0.5, 200.0
    EI = 2.0e-4

    def transverse(n, ei, n_orders=6):
        p = RodParams(length=L, n_nodes=n, mass_per_length=MU, EA=EA, EI=ei,
                      pre_tension=T, damping_c=0.0, gravity=0.0,
                      base_pinned=True)
        m = modal_analysis(p, straight_backbone(L, n), n_modes=2 * n_orders)
        return m.frequencies_hz[0:2 * n_orders:2]

    def ratio(n, ei, n_orders=6):
        f = transverse(n, ei, n_orders)
        s = string_mode_frequencies(tension=T, mass_per_length=MU,
                                    length=L, n_modes=n_orders)
        return f / s

    # --- EI = 0: every order converges to 1 from below, at one rate -----
    r40 = ratio(40, 0.0)
    r160 = ratio(160, 0.0)
    r320 = ratio(320, 0.0)
    print("[T3] EI=0   f/f_string at N=320: " + " ".join(f"{v:.5f}" for v in r320))
    assert np.all(r40 < 1.0) and np.all(r320 < 1.0), \
        "the EI=0 branch must approach the string series from below"
    assert np.max(np.abs(r320 - 1.0)) < 2e-3, \
        f"EI=0 branch is {np.max(np.abs(r320 - 1.0)):.2%} off the string " \
        "series at N=320; that is a discretisation error and must be small"
    # Second order in n_nodes: a doubling should roughly halve the error.
    # Only the fundamental is far enough into the asymptotic regime at
    # N=40 to show it cleanly -- the sixth order still has k ds ~ 0.44
    # there, so its apparent rate is inflated.  What must hold for every
    # order is that refining the mesh improves it.
    rate = np.abs(r40 - 1.0) / np.abs(r160 - 1.0)
    print(f"[T3] EI=0   error ratio N=40 -> N=160 per order: "
          f"{np.round(rate, 2)} (second order predicts 4.00)")
    assert 3.5 < rate[0] < 4.5, \
        f"the EI=0 fundamental is not converging at second order: {rate[0]}"
    assert np.all(rate > 3.0), \
        f"some EI=0 order is not improving under refinement: {rate}"

    # --- EI > 0: the limit is above 1 and grows with the order -----------
    r_beam = ratio(320, EI)
    print("[T3] EI=2e-4 f/f_string at N=320: "
          + " ".join(f"{v:.5f}" for v in r_beam))
    # Order 1's physical term is tiny, so it still sits below 1 at this N.
    assert abs(r_beam[0] - 1.0) < 3e-3
    # Higher orders are unmistakably above 1, and above the EI=0 branch.
    assert r_beam[-1] > 1.03, \
        f"order 6 is only {(r_beam[-1] - 1):.2%} above the string series"
    assert r_beam[-1] - r320[-1] > 0.05, \
        "bending must raise the high orders well above the EI=0 branch"
    # Monotone in the order: this is the (2n-1)^2 signature.
    assert np.all(np.diff(r_beam) > 0.0), \
        f"stiffening must grow with the order, got {r_beam}"
    # And it tracks sqrt(1 + EI k_n^2 / T), the tensioned-beam result.
    for j, v in enumerate(r_beam):
        k = (2 * (j + 1) - 1) * math.pi / (2.0 * L)
        predicted = math.sqrt(1.0 + EI * k * k / T)
        assert abs(v / predicted - 1.0) < 0.01, (
            f"order {j + 1}: ratio {v:.5f} vs tensioned-beam prediction "
            f"{predicted:.5f}"
        )

    # --- and it does not vanish under refinement -------------------------
    # Doubling the mesh must not walk the high-order ratio back to 1.
    r160 = ratio(160, EI)
    assert r160[-1] > 1.03, \
        "the high-order bending term must persist as the mesh refines"


def test_spectrum_report_renders():
    """The spectrum report must render and name the quantities correctly."""
    res = modal_spectrum_comparison(
        length=1.0, n_nodes=40, b_values=(0.03, 0.10),
        a=0.05, n_turns=2.0, mu=0.05, EA=2.0, EI=2.0e-4, tension=0.5,
        n_modes=8, n_convergence=(20, 40),
    )
    txt = format_spectrum_comparison(res)
    for needle in ("Branch summary", "O vs straight", "O stiff (max)",
                   "f/f_string", "Convergence in n_nodes"):
        assert needle in txt, f"report is missing the {needle!r} section"
    # The misleading name must be gone.
    assert "O vs string" not in txt.replace("O1 vs string", ""), \
        "the string comparison must not be labelled as a bare error again"


def test_spiral_backbone_geometry():
    """The sampled spiral backbone must be finite, equal-chord, and of
    unit arc length.

    Equal chords are the load-bearing requirement, not a nicety: the
    stretch energy (k_s/2) sum (|d_i| - ds)^2 only vanishes when every
    segment has length ds, so unequal chords make the "coiled" reference a
    mix of stretched and slack segments -- and a slack one has beta_i < 0,
    i.e. a negative transverse stiffness and a spurious buckling mode.
    """
    b = 0.06
    a = 0.05
    n_turns = 2.0
    n = 60
    pts = spiral_backbone(b=b, a=a, n_turns=n_turns, n_nodes=n)
    assert pts.shape == (n, 3)
    assert np.all(np.isfinite(pts))
    # Should lie in the x-z plane
    assert np.max(np.abs(pts[:, 1])) < 1e-12
    d = pts[1:] - pts[:-1]
    seg = np.linalg.norm(d, axis=1)
    arc = float(np.sum(seg))
    ds = 1.0 / (n - 1)
    spread = float(seg.max() - seg.min()) / ds
    print(f"[T3] spiral backbone: shape = {pts.shape}, arc length = {arc:.12f}, "
          f"chord spread = {spread:.3e} ds")
    assert abs(arc - 1.0) < 1e-9
    # Every segment the same length
    assert spread < 1e-9

    # Consequently the stretch force at the reference must vanish, which
    # is what makes beta_i and the transverse stiffness well defined.
    p = RodParams(length=1.0, n_nodes=n, mass_per_length=0.05,
                  EA=2.0, EI=0.0, pre_tension=0.0, damping_c=0.0,
                  gravity=0.0, base_pinned=True)
    f0 = internal_forces(pts, p)
    resid = float(np.abs(f0).max()) / p.k_stretch
    print(f"[T3] stretch residual at the coil = {resid:.3e} of k_s")
    assert resid < 1e-12, "coiled reference is not a stretch equilibrium"


def test_spiral_backbone_rejects_unresolvable_pitch():
    """A coil too tightly wound for the node count must raise, not
    silently return a mis-sampled polyline."""
    raised = False
    try:
        spiral_backbone(b=1.0, a=0.05, n_turns=2.0, n_nodes=40)
    except ValueError:
        raised = True
    assert raised, "b=1 over 2 turns at N=40 should be rejected"
    # ... but it becomes samplable once there are enough nodes
    pts = spiral_backbone(b=1.0, a=0.05, n_turns=1.0, n_nodes=40)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    assert (seg.max() - seg.min()) / (1.0 / 39) < 1e-9


# ===========================================================================
# Cross-module integration:  jamming + contact stability
# ===========================================================================


def test_jammed_arm_improves_grip():
    """A jammed (stiff) arm should tolerate a heavier load.

    Integration of T1 and T2:  the jamming layer is what lets the arm
    hold a fixed wrap against a load at all, because it converts the
    relative rotation of consecutive segments into a rigid joint.  We
    check the two halves line up:

      *  the engagement fraction reaches the 0.9 saturation criterion at
         phi_saturate and grows monotonically past it, so a packed arm is
         genuinely locked rather than partially engaged;
      *  the contact set's load capacity at a fixed cable tension is a
         hard, finite number, so "can this arm hold it" has an answer.

    The capstan tension needed for a given load then tells us how much
    the jamming layer is buying the design in cable force.
    """
    spec = _default_layer()
    mu, load = 0.5, 1.0

    # T1: the layer locks up as soon as it is meaningfully engaged.
    eng_packed = engagement_fraction(spec.phi_saturate, spec)
    eng_beyond = engagement_fraction(spec.phi_saturate * 4, spec)
    print(f"[T3] integration: engagement at phi_saturate = {eng_packed:.4f}, "
          f"at 4*phi_saturate = {eng_beyond:.4f}, "
          f"grip moment = {self_holding_capacity(spec, spec.phi_saturate * 4):.4e} N*m")
    assert eng_packed > 0.5
    assert eng_beyond > eng_packed
    assert self_holding_capacity(spec, spec.phi_saturate * 4) > 0.0

    # T2: the wrapped contact set has a finite, positive capacity.
    contacts = contacts_on_circle(radius=0.05, n_contacts=16)
    cap_down = load_capacity(contacts, (0.0, -1.0, 0.0), mu, cable_tension_max=20.0)
    T_needed = required_cable_tension(load, wrap_angle_rad(contacts), mu)
    print(f"[T3] integration: capacity = {cap_down:.3f} N, "
          f"tension for {load} N = {T_needed:.4f} N")
    assert cap_down > load, "a full wrap on 20 N of cable should hold 1 N"
    assert T_needed < 20.0
    # Rougher contact bleeds tension off faster, so a given root tension
    # supports a larger load.  (Read the other way round, the NORMAL
    # FORCE needed to sustain a given root tension, T (1-e^{-mu a})/mu,
    # FALLS with mu, because a grippy contact wastes the tension across
    # the wrap.  Both are the capstan relation from opposite ends.)
    alpha = wrap_angle_rad(contacts)
    hold_smooth = 20.0 / capstan_ratio(alpha, 0.2)
    hold_rough = 20.0 / capstan_ratio(alpha, 0.9)
    print(f"[T3] integration: hold from 20 N tension = "
          f"{hold_smooth:.3f} N at mu=0.2, {hold_rough:.3f} N at mu=0.9")
    assert hold_rough > hold_smooth
    assert hold_rough > load
    # And the ratio falls monotonically with friction
    mus = np.linspace(0.05, 1.0, 20)
    ratios = [capstan_ratio(alpha, m) for m in mus]
    assert all(ratios[i] > ratios[i + 1] for i in range(len(ratios) - 1))


# ===========================================================================
# Main runner
# ===========================================================================


def main() -> int:
    print("=" * 72)
    print("OpenSpiRobs Remaining-Theory Test Suite (v3)")
    print("=" * 72)
    tests = [
        # T1 jamming
        test_jamming_threshold,
        test_jamming_moment_monotone_and_zero_at_threshold,
        test_jamming_cubic_spring,
        test_jamming_stiffness_rises_and_saturates,
        test_jamming_hysteresis_and_self_holding,
        test_self_holding_capacity_positive,
        test_contact_pressure_profile,
        test_wedge_normal_stress_amplifies,
        test_janssen_saturation,
        test_spiral_jamming_aggregation,
        test_stiffness_curve_monotone,
        # T2 contact stability
        test_capstan_grip_bound,
        test_critical_wrap_angle,
        test_required_cable_tension_round_trip,
        test_grasp_stable_on_circle_light_load,
        test_grasp_capacity_needs_an_actuation_limit,
        test_load_capacity_grows_with_wrap_coverage,
        test_normal_force_indeterminacy,
        test_contacts_from_backbone,
        # T3 whipping
        test_rod_energy_positive_and_quadratic,
        test_internal_forces_zero_at_rest,
        test_damping_dissipates,
        test_energy_conserved_without_damping,
        test_string_dispersion_verified,
        test_critical_tension_for_buckling,
        test_rigid_mode_tolerance_ignores_rounding_noise,
        test_modal_frequencies_increase_with_EI,
        test_simulation_runs_and_damps,
        test_spiral_vs_straight_fundamental,
        test_spiral_backbone_geometry,
        test_spiral_backbone_rejects_unresolvable_pitch,
        test_jammed_arm_improves_grip,
    ]
    passed = 0
    failed = 0
    failures: list = []
    for t in tests:
        try:
            t()
            passed += 1
            print(f"  PASS  {t.__name__}\n")
        except Exception as e:
            print(f"  FAIL  {t.__name__}: {type(e).__name__}: {e}\n")
            failed += 1
            failures.append(t.__name__)
    print("=" * 72)
    print(f"Results: {passed} passed, {failed} failed (out of {len(tests)})")
    if failures:
        print(f"Failed: {', '.join(failures)}")
    print("=" * 72)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
