"""
Qt panel that integrates the four innovations with the SpiRobs design tool.

Three sub-panels:
  1. Variable Pitch  - sliders for b_root and b_tip, live preview of the
                       resulting b(s) profile and the arm geometry.
  2. Capstan Preview - live tension distribution along the arm under the
                       current geometry and friction coefficient.
  3. Controller      - target pose (theta_c, alpha) -> cable lengths, with
                       friction compensation displayed live.

The panel is a standalone QWidget that can be dropped into a QDockWidget or
added to the existing DesignTool.py layout.

This module is OPTIONAL: if PySide6 is not installed, only the
InnovationsState dataclass and the constants are exported.  The package
otherwise works fine without GUI dependencies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

# Try to import PySide6; provide stubs if unavailable so the rest of the
# package continues to work in headless / non-GUI environments.
try:
    import numpy as np  # noqa: F401  (numpy is required)

    from PySide6.QtCore import Qt, QTimer, Signal
    from PySide6.QtGui import QFont
    from PySide6.QtWidgets import (
        QCheckBox,
        QComboBox,
        QDoubleSpinBox,
        QFormLayout,
        QGridLayout,
        QGroupBox,
        QHBoxLayout,
        QLabel,
        QPushButton,
        QScrollArea,
        QSizePolicy,
        QSlider,
        QSpinBox,
        QVBoxLayout,
        QWidget,
    )

    from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
    from matplotlib.figure import Figure

    _HAS_QT = True
except ImportError:
    _HAS_QT = False
    # Provide dummy classes so the module can be imported without error
    class _StubWidget:
        def __init__(self, *args, **kwargs):
            pass

    class _StubSignal:
        def __init__(self, *args, **kwargs):
            self._callbacks = []

        def connect(self, callback):
            self._callbacks.append(callback)

        def emit(self, *args, **kwargs):
            for cb in self._callbacks:
                cb(*args, **kwargs)

    QWidget = _StubWidget
    Signal = lambda *args, **kwargs: _StubSignal()
    Qt = type("Qt", (), {"Horizontal": 1, "AlignHCenter": 2, "AlignVCenter": 4})

    def _stub_import(name, *args, **kwargs):
        return _StubWidget()

    # Make all the Qt widget classes be stubs
    for _name in (
        "QCheckBox", "QComboBox", "QDoubleSpinBox", "QFormLayout", "QGridLayout",
        "QGroupBox", "QHBoxLayout", "QLabel", "QPushButton", "QScrollArea",
        "QSizePolicy", "QSlider", "QSpinBox", "QVBoxLayout", "QWidget",
        "QTimer", "QFont",
    ):
        globals()[_name] = _StubWidget

# Imports from the rest of the package are unconditional
from .controller import (
    ControllerPlan,
    FrictionCompensator,
    PoseTarget,
    plan_2d_pose_target,
    plan_3d_pose_target,
    plan_pose_target,
)
from .kinematics import ArmGeometry
from .mechanics import CapstanFrictionResult, solve_capstan_tension
from .variable_spiral import (
    ArcLengthSpiralResult,
    linear_b_of_s_with_length,
    sample_arc_length_spiral,
)


# ---------------------------------------------------------------------------
# Panel state (shared with the main window)
# ---------------------------------------------------------------------------


@dataclass
class InnovationsState:
    """Shared state for the innovations panel and the main window."""
    # 2D geometry (from main Params)
    a_mm: float = 4.95
    b_const: float = 0.1764
    dtheta_deg: int = 30
    n_units: int = 12
    # Variable pitch
    variable_pitch_enabled: bool = False
    b_root: float = 0.30
    b_tip: float = 0.10
    # Capstan
    mu: float = 0.10
    root_tension: float = 1.0
    cable_offset: float = 0.0025  # m
    # Controller
    controller_n_cables: int = 2
    target_theta_c_deg: float = 0.0
    target_alpha_deg: float = 0.0
    tip_tension_target: float = 1.0


# ---------------------------------------------------------------------------
# Sub-panel 1: Variable Pitch
# ---------------------------------------------------------------------------


class _VariablePitchPanel(QWidget):
    """Sliders for b_root and b_tip with a live preview of b(s) and the arm."""

    stateChanged = Signal()

    def __init__(self, state: InnovationsState, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.state = state
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(6)

        # Enable checkbox + sliders
        header = QHBoxLayout()
        self.enable_check = QCheckBox("Enable Variable Pitch")
        self.enable_check.setChecked(state.variable_pitch_enabled)
        self.enable_check.toggled.connect(self._on_enable_toggled)
        header.addWidget(self.enable_check)
        header.addStretch(1)
        main_layout.addLayout(header)

        # b_root slider
        self.b_root_slider, self.b_root_spin = self._make_slider_row(
            main_layout, "b_root", 0.01, 0.40, 0.001, 4,
            state.b_root, self._on_b_root_changed,
        )
        # b_tip slider
        self.b_tip_slider, self.b_tip_spin = self._make_slider_row(
            main_layout, "b_tip", 0.01, 0.40, 0.001, 4,
            state.b_tip, self._on_b_tip_changed,
        )

        # Live preview plot: b(s) profile
        self.fig_b = Figure(figsize=(4, 1.5))
        self.canvas_b = FigureCanvas(self.fig_b)
        self.ax_b = self.fig_b.add_subplot(111)
        main_layout.addWidget(self.canvas_b)

        # Live preview plot: arm geometry in xy
        self.fig_xy = Figure(figsize=(4, 2.0))
        self.canvas_xy = FigureCanvas(self.fig_xy)
        self.ax_xy = self.fig_xy.add_subplot(111)
        main_layout.addWidget(self.canvas_xy)

        # Tip/base info
        self.info_label = QLabel("r_root: --  r_tip: --")
        self.info_label.setStyleSheet("color: #555; font-size: 12px;")
        main_layout.addWidget(self.info_label)

        main_layout.addStretch(1)
        self._refresh()

    def _make_slider_row(
        self,
        parent_layout,
        label: str,
        vmin: float,
        vmax: float,
        step: float,
        decimals: int,
        value: float,
        on_change,
    ):
        row = QHBoxLayout()
        lbl = QLabel(label)
        lbl.setFixedWidth(60)
        row.addWidget(lbl)
        slider = QSlider(Qt.Horizontal)
        slider.setRange(int(vmin * 10000), int(vmax * 10000))
        slider.setValue(int(value * 10000))
        slider.setSingleStep(int(step * 10000))
        row.addWidget(slider, 1)
        spin = QDoubleSpinBox()
        spin.setRange(vmin, vmax)
        spin.setDecimals(decimals)
        spin.setSingleStep(step)
        spin.setValue(value)
        spin.setFixedWidth(70)
        row.addWidget(spin)
        parent_layout.addLayout(row)
        # Wire signals
        def slider_changed(v):
            spin.blockSignals(True)
            spin.setValue(v / 10000)
            spin.blockSignals(False)
            on_change(v / 10000)
        def spin_changed(v):
            slider.blockSignals(True)
            slider.setValue(int(v * 10000))
            slider.blockSignals(False)
            on_change(v)
        slider.valueChanged.connect(slider_changed)
        spin.valueChanged.connect(spin_changed)
        return slider, spin

    def _on_enable_toggled(self, checked: bool):
        self.state.variable_pitch_enabled = checked
        self._refresh()
        self.stateChanged.emit()

    def _on_b_root_changed(self, v: float):
        self.state.b_root = v
        self._refresh()
        self.stateChanged.emit()

    def _on_b_tip_changed(self, v: float):
        self.state.b_tip = v
        self._refresh()
        self.stateChanged.emit()

    def _refresh(self):
        enabled = self.state.variable_pitch_enabled
        self.b_root_slider.setEnabled(enabled)
        self.b_root_spin.setEnabled(enabled)
        self.b_tip_slider.setEnabled(enabled)
        self.b_tip_spin.setEnabled(enabled)
        if not enabled:
            self.ax_b.clear()
            self.ax_b.text(0.5, 0.5, "(variable pitch disabled)",
                           ha="center", va="center", transform=self.ax_b.transAxes,
                           color="#888")
            self.ax_b.set_axis_off()
            self.canvas_b.draw_idle()
            self.ax_xy.clear()
            self.ax_xy.text(0.5, 0.5, "(variable pitch disabled)",
                            ha="center", va="center", transform=self.ax_xy.transAxes,
                            color="#888")
            self.ax_xy.set_axis_off()
            self.canvas_xy.draw_idle()
            self.info_label.setText("r_root: --  r_tip: --")
            return
        # Compute the b(s) profile
        a_m = self.state.a_mm * 1e-3
        L_m = self._approx_length_m()
        b_root = self.state.b_root
        b_tip = self.state.b_tip
        b_fn = linear_b_of_s_with_length(b_root=b_root, b_tip=b_tip, total_length=L_m)
        arc = sample_arc_length_spiral(b_of_s=b_fn, r0=a_m, theta0=0.0,
                                       s_max=L_m, ds=L_m * 1e-3)
        # Plot b(s)
        self.ax_b.clear()
        self.ax_b.plot(arc.s * 1000, arc.b, "b-", lw=1.5)
        self.ax_b.set_xlabel("s (mm)")
        self.ax_b.set_ylabel("b")
        self.ax_b.set_title("Variable Pitch Profile b(s)", fontsize=10)
        self.ax_b.grid(True, alpha=0.3)
        self.fig_b.tight_layout(True)
        self.canvas_b.draw_idle()
        # Plot arm xy
        self.ax_xy.clear()
        self.ax_xy.plot(arc.x * 1000, arc.y * 1000, "r-", lw=1.5)
        self.ax_xy.plot(arc.x[0] * 1000, arc.y[0] * 1000, "go", markersize=6, label="root")
        self.ax_xy.plot(arc.x[-1] * 1000, arc.y[-1] * 1000, "rx", markersize=8, label="tip")
        self.ax_xy.set_xlabel("x (mm)")
        self.ax_xy.set_ylabel("y (mm)")
        self.ax_xy.set_title("Unfolded Arm Geometry", fontsize=10)
        self.ax_xy.set_aspect("equal")
        self.ax_xy.grid(True, alpha=0.3)
        self.ax_xy.legend(loc="best", fontsize=8)
        self.fig_xy.tight_layout(True)
        self.canvas_xy.draw_idle()
        self.info_label.setText(
            f"r_root: {arc.r[0]*1000:.2f} mm   r_tip: {arc.r[-1]*1000:.2f} mm"
        )

    def _approx_length_m(self) -> float:
        """Approximate total length from a, b, n_units, dtheta_deg."""
        b = self.state.b_const
        a = self.state.a_mm * 1e-3
        dtheta = math.radians(self.state.dtheta_deg)
        n = self.state.n_units
        # r(theta) at unit centers
        # Approx total length: integral from 0 to n*dtheta of r(sqrt(1+b^2)) dtheta
        # Use the closed form: L = (sqrt(1+b^2)/b) * a * (e^(b * n * dtheta) - 1)
        if b > 1e-6:
            L = math.sqrt(1 + b * b) / b * a * (math.exp(b * n * dtheta) - 1)
        else:
            L = a * n * dtheta
        return L


# ---------------------------------------------------------------------------
# Sub-panel 2: Capstan Preview
# ---------------------------------------------------------------------------


class _CapstanPreviewPanel(QWidget):
    """Live preview of cable tension distribution along the arm."""

    stateChanged = Signal()

    def __init__(self, state: InnovationsState, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.state = state
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(6)

        # Mu slider
        row_mu = QHBoxLayout()
        row_mu.addWidget(QLabel("μ"))
        self.mu_slider = QSlider(Qt.Horizontal)
        self.mu_slider.setRange(0, 100)
        self.mu_slider.setValue(int(state.mu * 100))
        row_mu.addWidget(self.mu_slider, 1)
        self.mu_spin = QDoubleSpinBox()
        self.mu_spin.setRange(0.0, 1.0)
        self.mu_spin.setDecimals(3)
        self.mu_spin.setSingleStep(0.01)
        self.mu_spin.setValue(state.mu)
        self.mu_spin.setFixedWidth(70)
        row_mu.addWidget(self.mu_spin)
        main_layout.addLayout(row_mu)
        self.mu_slider.valueChanged.connect(lambda v: self._set_mu(v / 100.0))
        self.mu_spin.valueChanged.connect(lambda v: self._set_mu(v))

        # Root tension slider
        row_t = QHBoxLayout()
        row_t.addWidget(QLabel("T_root"))
        self.t_slider = QSlider(Qt.Horizontal)
        self.t_slider.setRange(1, 1000)
        self.t_slider.setValue(int(state.root_tension * 10))
        row_t.addWidget(self.t_slider, 1)
        self.t_spin = QDoubleSpinBox()
        self.t_spin.setRange(0.1, 100.0)
        self.t_spin.setDecimals(2)
        self.t_spin.setSingleStep(0.1)
        self.t_spin.setValue(state.root_tension)
        self.t_spin.setFixedWidth(70)
        row_t.addWidget(self.t_spin)
        main_layout.addLayout(row_t)
        self.t_slider.valueChanged.connect(lambda v: self._set_root_tension(v))
        self.t_spin.valueChanged.connect(lambda v: self._set_root_tension(v))

        # Cable offset slider
        row_d = QHBoxLayout()
        row_d.addWidget(QLabel("d (mm)"))
        self.d_slider = QSlider(Qt.Horizontal)
        self.d_slider.setRange(1, 100)
        self.d_slider.setValue(int(state.cable_offset * 1000))
        row_d.addWidget(self.d_slider, 1)
        self.d_spin = QDoubleSpinBox()
        self.d_spin.setRange(0.1, 100.0)
        self.d_spin.setDecimals(2)
        self.d_spin.setSingleStep(0.1)
        self.d_spin.setValue(state.cable_offset * 1000)
        self.d_spin.setFixedWidth(70)
        row_d.addWidget(self.d_spin)
        main_layout.addLayout(row_d)
        self.d_slider.valueChanged.connect(lambda v: self._set_d(v / 1000.0))
        self.d_spin.valueChanged.connect(lambda v: self._set_d(v / 1000.0))

        # Live tension plot
        self.fig_t = Figure(figsize=(4, 2.0))
        self.canvas_t = FigureCanvas(self.fig_t)
        self.ax_t = self.fig_t.add_subplot(111)
        main_layout.addWidget(self.canvas_t)

        # Diagnostics
        self.info_label = QLabel("T_tip: -- | efficiency: --")
        self.info_label.setStyleSheet("color: #555; font-size: 12px;")
        main_layout.addWidget(self.info_label)
        main_layout.addStretch(1)
        self._refresh()

    def _set_mu(self, v: float):
        self.state.mu = v
        self.mu_slider.blockSignals(True)
        self.mu_spin.blockSignals(True)
        self.mu_slider.setValue(int(v * 100))
        self.mu_spin.setValue(v)
        self.mu_slider.blockSignals(False)
        self.mu_spin.blockSignals(False)
        self._refresh()
        self.stateChanged.emit()

    def _set_root_tension(self, v: float):
        self.state.root_tension = float(v)
        self.t_slider.blockSignals(True)
        self.t_spin.blockSignals(True)
        self.t_slider.setValue(int(v))
        self.t_spin.setValue(v)
        self.t_slider.blockSignals(False)
        self.t_spin.blockSignals(False)
        self._refresh()
        self.stateChanged.emit()

    def _set_d(self, v: float):
        self.state.cable_offset = float(v)
        self.d_slider.blockSignals(True)
        self.d_spin.blockSignals(True)
        self.d_slider.setValue(int(v * 1000))
        self.d_spin.setValue(v * 1000)
        self.d_slider.blockSignals(False)
        self.d_spin.blockSignals(False)
        self._refresh()
        self.stateChanged.emit()

    def _refresh(self):
        # Build an arm and solve capstan with a representative bend
        arm = self._make_arm()
        # Use half-packed pose
        phi = np.zeros(arm.n_units)
        theta_c = arm.max_total_bend / 2.0
        # Distribute tip-first
        remaining = theta_c
        for i in range(arm.n_units - 1, -1, -1):
            take = min(arm.nominal_bend_per_unit, remaining)
            phi[i] = take
            remaining -= take
        s_grid, kappa_b = self._arm_to_curvature_grid(arm, phi)
        cap = solve_capstan_tension(
            root_tension=self.state.root_tension,
            s_grid=s_grid,
            kappa_b=kappa_b,
            mu_const=self.state.mu,
            cable_offset=self.state.cable_offset,
        )
        # Plot
        self.ax_t.clear()
        self.ax_t.plot(cap.s * 1000, cap.tension, "b-", lw=1.5, label="T(s)")
        self.ax_t.axhline(self.state.root_tension, color="g", linestyle="--", lw=0.8,
                          label=f"T_root = {self.state.root_tension:.2f} N")
        self.ax_t.set_xlabel("s (mm)")
        self.ax_t.set_ylabel("Tension (N)")
        self.ax_t.set_title("Capstan Tension Distribution", fontsize=10)
        self.ax_t.grid(True, alpha=0.3)
        self.ax_t.legend(loc="best", fontsize=8)
        self.fig_t.tight_layout(True)
        self.canvas_t.draw_idle()
        self.info_label.setText(
            f"T_tip: {cap.tip_tension:.3f} N | efficiency: {cap.efficiency*100:.1f}% | "
            f"wrap: {math.degrees(cap.cumulative_wrap[-1]):.1f}°"
        )

    def _make_arm(self) -> ArmGeometry:
        return ArmGeometry(
            n_units=self.state.n_units,
            a=self.state.a_mm * 1e-3,
            b=self.state.b_const,
            dtheta=math.radians(self.state.dtheta_deg),
            cable_offset=self.state.cable_offset,
        )

    @staticmethod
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


# ---------------------------------------------------------------------------
# Sub-panel 3: Controller
# ---------------------------------------------------------------------------


class _ControllerPanel(QWidget):
    """Target pose -> cable commands, with live friction compensation display."""

    stateChanged = Signal()

    def __init__(self, state: InnovationsState, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.state = state
        self.compensator = FrictionCompensator(mu_init=state.mu)
        main_layout = QVBoxLayout(self)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(6)

        # N-cables selector
        row_n = QHBoxLayout()
        row_n.addWidget(QLabel("Cables:"))
        self.n_cables_combo = QComboBox()
        self.n_cables_combo.addItems(["2 (planar)", "3 (3-D)"])
        self.n_cables_combo.setCurrentIndex(0 if state.controller_n_cables == 2 else 1)
        self.n_cables_combo.currentIndexChanged.connect(self._on_n_cables_changed)
        row_n.addWidget(self.n_cables_combo, 1)
        main_layout.addLayout(row_n)

        # Target theta_c
        row_t = QHBoxLayout()
        row_t.addWidget(QLabel("θ_c (°)"))
        self.theta_slider = QSlider(Qt.Horizontal)
        self.theta_slider.setRange(0, 720)
        self.theta_slider.setValue(int(state.target_theta_c_deg))
        row_t.addWidget(self.theta_slider, 1)
        self.theta_spin = QDoubleSpinBox()
        self.theta_spin.setRange(0.0, 720.0)
        self.theta_spin.setDecimals(1)
        self.theta_spin.setSingleStep(1.0)
        self.theta_spin.setValue(state.target_theta_c_deg)
        self.theta_spin.setFixedWidth(70)
        row_t.addWidget(self.theta_spin)
        main_layout.addLayout(row_t)
        self.theta_slider.valueChanged.connect(lambda v: self._set_theta(v))
        self.theta_spin.valueChanged.connect(lambda v: self._set_theta(v))

        # Target alpha (only for 3-cable)
        self.alpha_row = QHBoxLayout()
        self.alpha_row.addWidget(QLabel("α (°)"))
        self.alpha_slider = QSlider(Qt.Horizontal)
        self.alpha_slider.setRange(-180, 180)
        self.alpha_slider.setValue(int(state.target_alpha_deg))
        self.alpha_row.addWidget(self.alpha_slider, 1)
        self.alpha_spin = QDoubleSpinBox()
        self.alpha_spin.setRange(-180.0, 180.0)
        self.alpha_spin.setDecimals(1)
        self.alpha_spin.setSingleStep(1.0)
        self.alpha_spin.setValue(state.target_alpha_deg)
        self.alpha_spin.setFixedWidth(70)
        self.alpha_row.addWidget(self.alpha_spin)
        main_layout.addLayout(self.alpha_row)
        self.alpha_slider.valueChanged.connect(lambda v: self._set_alpha(v))
        self.alpha_spin.valueChanged.connect(lambda v: self._set_alpha(v))
        # Show alpha only for 3-cable
        self._update_alpha_visibility()

        # Tip tension target
        row_tt = QHBoxLayout()
        row_tt.addWidget(QLabel("T_tip target"))
        self.tip_t_slider = QSlider(Qt.Horizontal)
        self.tip_t_slider.setRange(1, 1000)
        self.tip_t_slider.setValue(int(state.tip_tension_target * 10))
        row_tt.addWidget(self.tip_t_slider, 1)
        self.tip_t_spin = QDoubleSpinBox()
        self.tip_t_spin.setRange(0.1, 100.0)
        self.tip_t_spin.setDecimals(2)
        self.tip_t_spin.setSingleStep(0.1)
        self.tip_t_spin.setValue(state.tip_tension_target)
        self.tip_t_spin.setFixedWidth(70)
        row_tt.addWidget(self.tip_t_spin)
        main_layout.addLayout(row_tt)
        self.tip_t_slider.valueChanged.connect(lambda v: self._set_tip_t(v / 10.0))
        self.tip_t_spin.valueChanged.connect(lambda v: self._set_tip_t(v))

        # Output display
        self.output_text = QLabel("—")
        self.output_text.setStyleSheet(
            "background-color: #f7f8fa; padding: 8px; border: 1px solid #e0e3e8;"
            " font-family: 'Consolas', monospace; font-size: 11px;"
        )
        self.output_text.setWordWrap(True)
        self.output_text.setMinimumHeight(120)
        main_layout.addWidget(self.output_text)

        main_layout.addStretch(1)
        self._refresh()

    def _on_n_cables_changed(self, idx: int):
        self.state.controller_n_cables = 2 if idx == 0 else 3
        self._update_alpha_visibility()
        self._refresh()
        self.stateChanged.emit()

    def _update_alpha_visibility(self):
        is_3 = self.state.controller_n_cables == 3
        for i in range(self.alpha_row.count()):
            w = self.alpha_row.itemAt(i).widget()
            if w is not None:
                w.setVisible(is_3)

    def _set_theta(self, v: float):
        self.state.target_theta_c_deg = v
        self.theta_slider.blockSignals(True)
        self.theta_spin.blockSignals(True)
        self.theta_slider.setValue(int(v))
        self.theta_spin.setValue(v)
        self.theta_slider.blockSignals(False)
        self.theta_spin.blockSignals(False)
        self._refresh()
        self.stateChanged.emit()

    def _set_alpha(self, v: float):
        self.state.target_alpha_deg = v
        self.alpha_slider.blockSignals(True)
        self.alpha_spin.blockSignals(True)
        self.alpha_slider.setValue(int(v))
        self.alpha_spin.setValue(v)
        self.alpha_slider.blockSignals(False)
        self.alpha_spin.blockSignals(False)
        self._refresh()
        self.stateChanged.emit()

    def _set_tip_t(self, v: float):
        self.state.tip_tension_target = v
        self.tip_t_slider.blockSignals(True)
        self.tip_t_spin.blockSignals(True)
        self.tip_t_slider.setValue(int(v * 10))
        self.tip_t_spin.setValue(v)
        self.tip_t_slider.blockSignals(False)
        self.tip_t_spin.blockSignals(False)
        self._refresh()
        self.stateChanged.emit()

    def _refresh(self):
        arm = ArmGeometry(
            n_units=self.state.n_units,
            a=self.state.a_mm * 1e-3,
            b=self.state.b_const,
            dtheta=math.radians(self.state.dtheta_deg),
            cable_offset=self.state.cable_offset,
        )
        target = PoseTarget(
            theta_c=math.radians(self.state.target_theta_c_deg),
            alpha=math.radians(self.state.target_alpha_deg),
        )
        try:
            plan = plan_pose_target(
                arm, target,
                n_cables=self.state.controller_n_cables,
                mu=self.compensator.mu,
                tip_tension_target=self.state.tip_tension_target,
                cable_offset=self.state.cable_offset,
            )
        except Exception as e:
            self.output_text.setText(f"Plan failed: {e}")
            return
        # Format the output
        lines = []
        lines.append(f"θ_c: {self.state.target_theta_c_deg:6.1f}°   "
                    f"α: {self.state.target_alpha_deg:6.1f}°")
        lines.append("")
        lines.append("Cable commands:")
        for k, (L_c, T_root, T_tip, eff) in enumerate(zip(
            plan.cable_lengths, plan.root_tensions, plan.tip_tensions, plan.efficiency
        )):
            lines.append(
                f"  Cable {k+1}: L = {L_c*1000:6.2f} mm | "
                f"T_root = {T_root:5.2f} N | T_tip = {T_tip:5.2f} N | η = {eff*100:4.1f}%"
            )
        lines.append("")
        lines.append(f"Friction loss: {(1-plan.efficiency[0])*100:.1f}% per cable")
        # Tip pose from the IK result
        ik = plan.ik
        if ik.points.shape[1] >= 2:
            tip_x, tip_y = ik.points[-1, 0], ik.points[-1, 1]
            lines.append(f"Tip pose: ({tip_x*1000:6.2f}, {tip_y*1000:6.2f}) mm")
        self.output_text.setText("\n".join(lines))


# ---------------------------------------------------------------------------
# Main Innovations Panel
# ---------------------------------------------------------------------------


class InnovationsPanel(QWidget):
    """Top-level panel that holds all three sub-panels."""

    stateChanged = Signal()

    def __init__(
        self,
        state: Optional[InnovationsState] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.state = state or InnovationsState()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(8)

        title = QLabel("SpiRobs Innovations")
        title.setStyleSheet("font-weight: 600; color: #444; font-size: 14px;")
        title.setAlignment(Qt.AlignHCenter)
        layout.addWidget(title)

        # Variable pitch
        var_box = QGroupBox("Variable Pitch (Innovation #1)")
        var_layout = QVBoxLayout(var_box)
        self.var_panel = _VariablePitchPanel(self.state)
        self.var_panel.stateChanged.connect(self.stateChanged)
        var_layout.addWidget(self.var_panel)
        layout.addWidget(var_box)

        # Capstan
        cap_box = QGroupBox("Capstan Preview (Innovation #6)")
        cap_layout = QVBoxLayout(cap_box)
        self.cap_panel = _CapstanPreviewPanel(self.state)
        self.cap_panel.stateChanged.connect(self.stateChanged)
        cap_layout.addWidget(self.cap_panel)
        layout.addWidget(cap_box)

        # Controller
        ctrl_box = QGroupBox("Controller (Innovation #4 + #6)")
        ctrl_layout = QVBoxLayout(ctrl_box)
        self.ctrl_panel = _ControllerPanel(self.state)
        self.ctrl_panel.stateChanged.connect(self.stateChanged)
        ctrl_layout.addWidget(self.ctrl_panel)
        layout.addWidget(ctrl_box)

        layout.addStretch(1)


# ---------------------------------------------------------------------------
# Standalone launcher (for development without DesignTool.py)
# ---------------------------------------------------------------------------


def main() -> int:
    """Run the innovations panel as a standalone Qt application."""
    import sys
    from PySide6.QtWidgets import QApplication

    app = QApplication(sys.argv)
    state = InnovationsState(
            a_mm=4.95,
            b_const=0.1764,
            dtheta_deg=30,
            n_units=12,
            variable_pitch_enabled=True,
            b_root=0.30,
            b_tip=0.10,
            mu=0.10,
            root_tension=1.0,
            cable_offset=0.0025,
            controller_n_cables=2,
            target_theta_c_deg=180.0,
            target_alpha_deg=0.0,
            tip_tension_target=0.5,
        )
    panel = InnovationsPanel(state)
    panel.setWindowTitle("SpiRobs Innovations")
    panel.resize(560, 900)
    panel.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()