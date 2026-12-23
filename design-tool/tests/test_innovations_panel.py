"""
Tests for the innovations GUI panel.

Verifies that:
  * The panel can be constructed (smoke test)
  * State updates flow through the sub-panels correctly
  * Refresh methods produce valid matplotlib output
  * Controller output text contains expected fields
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

# Import the panel module without launching the GUI
from spiral_robot.innovations_panel import (
    InnovationsPanel,
    InnovationsState,
    _VariablePitchPanel,
    _CapstanPreviewPanel,
    _ControllerPanel,
)


def _make_panel(state: InnovationsState):
    """Construct an InnovationsPanel without showing it."""
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError:
        pytest.skip("PySide6 not available; skipping GUI test")
        return None, None
    app = QApplication.instance() or QApplication(sys.argv)
    panel = InnovationsPanel(state)
    return panel, app


def test_panel_constructs():
    """The panel should construct without raising."""
    try:
        import PySide6  # noqa: F401
    except ImportError:
        import pytest
        pytest.skip("PySide6 not available")
        return
    state = InnovationsState()
    panel, _ = _make_panel(state)
    assert panel.var_panel is not None
    assert panel.cap_panel is not None
    assert panel.ctrl_panel is not None
    print("[panel] InnovationsPanel constructs OK")


def test_variable_pitch_disable_no_crash():
    """Toggling variable pitch off should not crash the refresh."""
    state = InnovationsState(variable_pitch_enabled=False)
    panel, _ = _make_panel(state)
    panel.var_panel._refresh()
    print("[panel] variable pitch disabled refresh OK")


def test_variable_pitch_enable_draws():
    """Toggling variable pitch on should produce a valid plot."""
    state = InnovationsState(
        variable_pitch_enabled=True, b_root=0.30, b_tip=0.10,
        a_mm=4.95, b_const=0.1764, dtheta_deg=30, n_units=12,
    )
    panel, _ = _make_panel(state)
    panel.var_panel._refresh()
    # Check the info label got populated
    info = panel.var_panel.info_label.text()
    assert "r_root" in info and "r_tip" in info
    print(f"[panel] variable pitch enabled: {info}")


def test_capstan_panel_refresh():
    """Capstan panel should produce a tension distribution."""
    state = InnovationsState(mu=0.1, root_tension=1.0, cable_offset=0.0025,
                              n_units=12, a_mm=4.95, b_const=0.1764,
                              dtheta_deg=30)
    panel, _ = _make_panel(state)
    panel.cap_panel._refresh()
    info = panel.cap_panel.info_label.text()
    assert "T_tip" in info
    print(f"[panel] capstan: {info}")


def test_controller_panel_2cable():
    """Controller panel should produce cable commands in 2-cable mode."""
    state = InnovationsState(
        controller_n_cables=2,
        target_theta_c_deg=180.0,
        target_alpha_deg=0.0,
        tip_tension_target=0.5,
        n_units=12, a_mm=4.95, b_const=0.1764,
        dtheta_deg=30, cable_offset=0.0025,
    )
    panel, _ = _make_panel(state)
    panel.ctrl_panel._refresh()
    text = panel.ctrl_panel.output_text.text()
    assert "θ_c" in text
    assert "Cable 1" in text
    assert "Cable 2" in text
    print(f"[panel] controller 2-cable output: {text.split(chr(10))[0]}")


def test_controller_panel_3cable():
    """Controller panel should produce cable commands in 3-cable mode."""
    state = InnovationsState(
        controller_n_cables=3,
        target_theta_c_deg=120.0,
        target_alpha_deg=45.0,
        tip_tension_target=0.5,
        n_units=8, a_mm=4.95, b_const=0.1764,
        dtheta_deg=30, cable_offset=0.0025,
    )
    panel, _ = _make_panel(state)
    panel.ctrl_panel._refresh()
    text = panel.ctrl_panel.output_text.text()
    assert "Cable 3" in text
    print(f"[panel] controller 3-cable output: {text.split(chr(10))[0]}")


def test_state_signals_fire():
    """Changing state via sub-panel should emit the signal."""
    state = InnovationsState()
    panel, _ = _make_panel(state)
    signal_count = [0]
    panel.stateChanged.connect(lambda: signal_count.__setitem__(0, signal_count[0] + 1))
    # Use the var panel's b_root setter
    panel.var_panel._on_b_root_changed(0.25)
    assert signal_count[0] >= 1
    print(f"[panel] stateChanged fired {signal_count[0]} times after b_root change")


def main() -> int:
    print("=" * 72)
    print("Innovations Panel tests")
    print("=" * 72)
    try:
        import PySide6  # noqa: F401
    except ImportError:
        print("PySide6 not available; GUI tests skipped (module itself imports OK).")
        return 0
    tests = [
        test_panel_constructs,
        test_variable_pitch_disable_no_crash,
        test_variable_pitch_enable_draws,
        test_capstan_panel_refresh,
        test_controller_panel_2cable,
        test_controller_panel_3cable,
        test_state_signals_fire,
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