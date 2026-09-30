"""fast-acbf dashboard: the page of the fast-acbf app.

Left panel (tuck it away with the flap, the ribbon's *Panel* chip or Ctrl+B):
calibration summary, per-aberration values and orientation with *Update Preview*,
automated refinement, and the refinement history (read-only; double-click a row to go
back to its aberrations and orientation).

Right side, under rows of buttons like the data viewer's pane controls:

- **Mode** tcBF / acBF and **Frame** scan / detector of the reconstruction
- **Show** what the second view holds: probe amplitude, probe intensity, complex probe
  (hue = phase), the aberration surface χ, or the vBF image shifts as arrows
- **Depth** 2D / 3D: in 3D a stack of reconstructions (and probes) at *Slices* values of
  C10, *Step* Å apart around the current C10, is computed once and cached; the slider
  steps through it, and *Ortho* shows xz / yz sections next to the slice

Images rotated into the detector frame have a fill outside the data; it is left out of
the display range (``ImagePane(ignore_fill=True)``).
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ....gui.widgets.image_pane import ImagePane, Segmented
from ....gui.widgets.ribbon import tool_button
from ..config import FastAcbfConfig
from ..solver_job import (
    AutoTuneJob,
    DepthStackJob,
    PreviewJob,
    RefineAberrationsJob,
    RefineDefocusJob,
    RefineFlipsJob,
    RefineScanRotationJob,
)
from ._widgets import AberrationForm, OrientationForm
from .views import OrthoView, QuiverView

SIDE_VIEWS = {"probe_amp": "Probe |ψ|", "probe_int": "Probe |ψ|²",
              "probe_complex": "Probe ψ", "chi": "χ", "shifts": "Shifts"}
SIDE_TIPS = {"probe_amp": "Probe amplitude in real space",
             "probe_int": "Probe intensity in real space",
             "probe_complex": "Complex probe in real space (brightness = amplitude, "
                              "hue = phase)",
             "chi": "Aberration surface χ (rad) over the bright-field disk, on the detector "
                    "grid",
             "shifts": "Image shift of each bright-field pixel's vBF image, drawn at that "
                       "pixel of the detector"}
STEP_LABELS = {
    "manual": "manual",
    "auto_tune": "Refine All Params",
    "refine_defocus": "Refine Defocus",
    "refine_scan_rotation": "Refine Scan Rotation",
    "refine_flips": "Refine Flips",
    "refine_aberrations": "Refine Aberrations",
    "simple_menu_reconstruct": "Simple Menu",
    "optimize_orientation": "Optimize Orientation",
}
ROW_LABEL_WIDTH = 52


def _label(text: str, width: int | None = None) -> QLabel:
    lab = QLabel(text)
    lab.setObjectName("paneLabel")
    if width:
        lab.setFixedWidth(width)
    return lab


def _row(label: str, *widgets) -> QHBoxLayout:
    row = QHBoxLayout()
    row.setSpacing(6)
    if label:
        row.addWidget(_label(label, ROW_LABEL_WIDTH))
    for w in widgets:
        row.addWidget(w)
    row.addStretch(1)
    return row


def crop_to_finite(image: np.ndarray, margin: int = 2) -> np.ndarray:
    """``image`` cut to the bounding box of its finite values (the bright-field disk of
    χ), plus ``margin`` pixels."""
    rows, cols = np.nonzero(np.isfinite(image))
    if rows.size == 0:
        return image
    r0, r1 = max(rows.min() - margin, 0), min(rows.max() + 1 + margin, image.shape[0])
    c0, c1 = max(cols.min() - margin, 0), min(cols.max() + 1 + margin, image.shape[1])
    return image[r0:r1, c0:c1]


def restorable(config: FastAcbfConfig) -> dict:
    """The part of a configuration that a history row brings back."""
    return {"aberrations": dict(config.aberrations), "rotation_deg": float(config.rotation_deg),
            "flipud": bool(config.flipud), "fliplr": bool(config.fliplr),
            "transpose": bool(config.transpose)}


class FastAcbfDashboard(QWidget):
    run_requested = Signal(object)
    config_requested = Signal()
    calibration_requested = Signal()
    config_changed = Signal(object)
    restore_requested = Signal(int, object)
    """History row (0-based) and its :func:`restorable` state, on double-click."""

    def __init__(self, config: FastAcbfConfig, parent=None):
        super().__init__(parent=parent)
        self.setWindowTitle("fast-acbf")
        self.resize(1400, 850)
        self.config = config.copy()
        self.history: list[dict] = []
        self.result: dict | None = None
        self.stack: dict | None = None
        self.stack_key: tuple | None = None
        self._pending_stack_key: tuple | None = None
        self.side_view = "probe_amp"
        self.depth_mode = "2D"
        self._build_ui()
        self.set_config(config)
        QTimer.singleShot(0, self._focus_global_calibration)

    # ---- back-compat accessors (existing tests/callers look these up directly)

    @property
    def aberration_inputs(self) -> dict[str, QLineEdit]:
        return self.aberration_form.aberration_inputs

    @property
    def flipud_cb(self) -> QCheckBox:
        return self.orientation_form.flipud_cb

    @property
    def fliplr_cb(self) -> QCheckBox:
        return self.orientation_form.fliplr_cb

    @property
    def transpose_cb(self) -> QCheckBox:
        return self.orientation_form.transpose_cb

    @property
    def rotation_line(self) -> QLineEdit:
        return self.orientation_form.rotation_line

    # ---- build

    def _build_ui(self) -> None:
        main = QHBoxLayout(self)
        main.setContentsMargins(0, 0, 0, 0)
        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        main.addWidget(self.splitter)
        self.left_panel = QScrollArea()
        self.left_panel.setWidgetResizable(True)
        self.left_panel.setMinimumWidth(340)
        inner = QWidget()
        self.left_panel.setWidget(inner)
        self._build_left(QVBoxLayout(inner))
        self.splitter.addWidget(self.left_panel)
        right = QWidget()
        self._build_right(QVBoxLayout(right))
        self.splitter.addWidget(right)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setChildrenCollapsible(False)

        self.panel_action = QAction("Panel", self)
        self.panel_action.setCheckable(True)
        self.panel_action.setChecked(True)
        self.panel_action.setShortcut(QKeySequence("Ctrl+B"))
        self.panel_action.setToolTip("Show or hide the settings panel on the left (Ctrl+B)")
        self.panel_action.toggled.connect(self.set_panel_visible)
        self.addAction(self.panel_action)
        self.flap = tool_button("‹", self.panel_action.toggle,
                                tip="Hide the settings panel (Ctrl+B)")
        self.flap.setObjectName("paneTool")
        self.top_row.insertWidget(0, self.flap)

    def _build_left(self, left: QVBoxLayout) -> None:
        left.setContentsMargins(8, 8, 8, 8)
        calib = QGroupBox("Global Calibration")
        calib_layout = QVBoxLayout(calib)
        self.calib_label = QLabel()
        self.calib_label.setWordWrap(True)
        calib_layout.addWidget(self.calib_label)
        btns = QHBoxLayout()
        self.edit_calib_btn = QPushButton("Edit Calibration...")
        self.edit_calib_btn.clicked.connect(self.calibration_requested.emit)
        open_config = QPushButton("Configuration")
        open_config.clicked.connect(self.config_requested.emit)
        btns.addWidget(self.edit_calib_btn)
        btns.addWidget(open_config)
        calib_layout.addLayout(btns)
        left.addWidget(calib)

        from PySide6.QtWidgets import QTabWidget

        tabs = QTabWidget()
        self.parameter_tabs = tabs
        left.addWidget(tabs)
        aberrations_tab = QWidget()
        aberrations_layout = QVBoxLayout(aberrations_tab)
        aberrations_layout.setContentsMargins(0, 0, 0, 0)
        self.aberration_form = AberrationForm()
        aberrations_layout.addWidget(self.aberration_form)
        self.aberration_form.add_zero_all_button()
        aberrations_layout.addStretch()
        tabs.addTab(aberrations_tab, "Aberrations")
        orient = QWidget()
        orient_layout = QVBoxLayout(orient)
        orient_layout.setContentsMargins(0, 0, 0, 0)
        self.orientation_form = OrientationForm()
        orient_layout.addWidget(self.orientation_form)
        self.orientation_form.add_reset_button()
        orient_layout.addStretch()
        tabs.addTab(orient, "Orientation")

        self.apply_btn = QPushButton("Update Preview")
        self.apply_btn.setAutoDefault(True)
        self.apply_btn.setDefault(True)
        self.apply_btn.setMinimumHeight(34)
        font = self.apply_btn.font()
        font.setBold(True)
        self.apply_btn.setFont(font)
        # min-height here too: ptydy's theme style sheet would otherwise override
        # setMinimumHeight (a style-sheet min-height beats the widget's own minimum)
        self.apply_btn.setStyleSheet(
            "QPushButton { padding: 6px 10px; min-height: 34px; }"
            "QPushButton:default { border: 2px solid #2a82da; }"
        )
        self.apply_btn.clicked.connect(self._apply_overrides)
        left.addWidget(self.apply_btn)
        self.parameter_tabs.currentChanged.connect(self._schedule_update_preview_focus)

        actions = QGroupBox("Automated Refinement")
        action_layout = QVBoxLayout(actions)
        self.auto_btn = QPushButton("Refine All Params")
        self.auto_btn.clicked.connect(lambda: self.run_requested.emit(AutoTuneJob()))
        action_layout.addWidget(self.auto_btn)
        sub = QGridLayout()
        self.flips_btn = QPushButton("Refine Flips")
        self.flips_btn.clicked.connect(lambda: self.run_requested.emit(RefineFlipsJob()))
        self.rotation_btn = QPushButton("Refine Scan Rotation")
        self.rotation_btn.clicked.connect(lambda: self.run_requested.emit(RefineScanRotationJob()))
        self.defocus_btn = QPushButton("Refine Defocus")
        self.defocus_btn.clicked.connect(lambda: self.run_requested.emit(RefineDefocusJob()))
        self.ad_btn = QPushButton("Refine Aberrations")
        self.ad_btn.clicked.connect(lambda: self.run_requested.emit(RefineAberrationsJob()))
        sub.addWidget(self.flips_btn, 0, 0)
        sub.addWidget(self.rotation_btn, 0, 1)
        sub.addWidget(self.defocus_btn, 1, 0)
        sub.addWidget(self.ad_btn, 1, 1)
        action_layout.addLayout(sub)
        left.addWidget(actions)

        history_label = QLabel("Refinement History (double-click a row to go back to it)")
        history_label.setWordWrap(True)
        left.addWidget(history_label)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Step", "C10", "C12a", "C12b", "Rot", "Metric"])
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setToolTip("Double-click a row to restore its aberrations and orientation "
                              "and update the preview")
        self.table.setMinimumHeight(170)
        self.table.cellDoubleClicked.connect(lambda row, _col: self.restore_row(row))
        left.addWidget(self.table, 1)
        self.status_label = QLabel()
        self.status_label.setWordWrap(True)
        left.addWidget(self.status_label)

    def _build_right(self, right: QVBoxLayout) -> None:
        right.setContentsMargins(6, 6, 6, 0)
        right.setSpacing(5)
        self.mode_buttons = Segmented([("tcBF", "tcBF"), ("acBF", "acBF")])
        self.mode_buttons.picked.connect(self._mode_changed)
        self.frame_buttons = Segmented([("Scan", "scan"), ("Detector", "detector")])
        self.frame_buttons.setToolTip("Frame of the reconstruction, probe, χ and shifts "
                                      "(detector = PtyRAD's frame)")
        self.frame_buttons.picked.connect(self._output_frame_changed)
        self.top_row = _row("", _label("Mode"), self.mode_buttons,
                            _label("Frame"), self.frame_buttons)
        right.addLayout(self.top_row)

        self.side_buttons = Segmented(((label, key) for key, label in SIDE_VIEWS.items()),
                                      tips=SIDE_TIPS)
        self.side_buttons.picked.connect(self.set_side_view)
        right.addLayout(_row("Show", self.side_buttons))

        self.depth_buttons = Segmented([("2D", "2D"), ("3D", "3D")])
        self.depth_buttons.setToolTip("3D: a stack of reconstructions over C10 (depth)")
        self.depth_buttons.picked.connect(self.set_depth_mode)
        self.slices_spin = QSpinBox()
        self.slices_spin.setRange(3, 201)
        self.slices_spin.setSingleStep(2)
        self.slices_spin.setValue(11)
        self.slices_spin.setToolTip("Number of slices, centred on the current C10")
        self.step_spin = QDoubleSpinBox()
        self.step_spin.setRange(0.1, 1e5)
        self.step_spin.setDecimals(1)
        self.step_spin.setValue(20.0)
        self.step_spin.setSuffix(" Å")
        self.step_spin.setToolTip("C10 step between slices")
        for spin in (self.slices_spin, self.step_spin):
            spin.valueChanged.connect(lambda *_: self._update_stack_label())
        self.compute_btn = QPushButton("Compute stack")
        self.compute_btn.clicked.connect(self.compute_stack)
        self.ortho_btn = tool_button("Ortho", checkable=True,
                                     tip="Orthogonal sections (xz below, yz beside) through "
                                         "the crosshair; drag the lines to move it")
        self.ortho_btn.setObjectName("chipButton")
        self.ortho_btn.toggled.connect(lambda _on: self._show_depth())
        self.stack_label = QLabel("")
        self.stack_label.setObjectName("paneInfo")
        right.addLayout(_row("Depth", self.depth_buttons, _label("Slices"), self.slices_spin,
                             _label("Step"), self.step_spin, self.compute_btn, self.ortho_btn,
                             self.stack_label))

        self.slice_slider = QSlider(Qt.Orientation.Horizontal)
        self.slice_spin = QSpinBox()
        self.slice_slider.valueChanged.connect(self.set_slice)
        self.slice_spin.valueChanged.connect(self.set_slice)
        self.slice_label = QLabel("")
        self.slice_label.setObjectName("paneInfo")
        self.slice_label.setMinimumWidth(220)
        self.slice_row = QWidget()
        sl = _row("Slice", self.slice_slider, self.slice_spin, self.slice_label)
        sl.setContentsMargins(0, 0, 0, 0)
        sl.setStretch(1, 1)
        self.slice_row.setLayout(sl)
        right.addWidget(self.slice_row)

        views = QSplitter(Qt.Orientation.Horizontal)
        self.recon_pane = ImagePane("Reconstruction", ignore_fill=True, percentiles=(0.5, 99.5))
        self.recon_ortho = OrthoView("Reconstruction")
        self.recon_stack = QStackedWidget()
        self.recon_stack.addWidget(self.recon_pane)
        self.recon_stack.addWidget(self.recon_ortho)
        self.side_pane = ImagePane("Probe", ignore_fill=True, percentiles=(0.5, 99.5))
        self.quiver = QuiverView()
        self.side_ortho = OrthoView("Probe |ψ|")
        self.side_stack = QStackedWidget()
        for w in (self.side_pane, self.quiver, self.side_ortho):
            self.side_stack.addWidget(w)
        views.addWidget(self.recon_stack)
        views.addWidget(self.side_stack)
        views.setSizes([600, 400])
        right.addWidget(views, 1)
        self.recon_ortho.z_changed.connect(self.set_slice)
        self.side_ortho.z_changed.connect(self.set_slice)
        for pane in (self.recon_pane, self.side_pane):
            pane.exportRequested.connect(lambda fmt, p=pane: self._export(p, fmt))
            pane.copyRequested.connect(lambda p=pane: self._copy(p))
        self.side_buttons.set_current(self.side_view)
        self.depth_buttons.set_current(self.depth_mode)
        self._show_depth()

    # ---- left panel

    def set_panel_visible(self, on: bool) -> None:
        self.left_panel.setVisible(on)
        self.flap.setText("‹" if on else "›")
        self.flap.setToolTip(("Hide" if on else "Show") + " the settings panel (Ctrl+B)")
        self.panel_action.blockSignals(True)
        self.panel_action.setChecked(on)
        self.panel_action.blockSignals(False)

    # ---- behavior

    def _mode_changed(self, mode: str) -> None:
        self.config.mode = mode
        messages = self.config.coerce_upscale_method_for_mode()
        if messages:
            self.set_status(" ".join(messages))
        self.config_changed.emit(self.config.copy())
        self.run_requested.emit(PreviewJob())

    def _output_frame_changed(self, frame: str) -> None:
        self.config.output_frame = frame
        self.config_changed.emit(self.config.copy())
        self.run_requested.emit(PreviewJob())

    def _schedule_update_preview_focus(self, *_args) -> None:
        QTimer.singleShot(0, self._focus_update_preview)

    def _focus_update_preview(self) -> None:
        self.apply_btn.setFocus(Qt.FocusReason.OtherFocusReason)

    def _focus_global_calibration(self) -> None:
        self.edit_calib_btn.setFocus(Qt.FocusReason.OtherFocusReason)

    def _apply_overrides(self) -> None:
        try:
            self.config = self.config_with_overrides()
        except ValueError as exc:
            QMessageBox.warning(self, "Invalid overrides", str(exc))
            return
        self.config_changed.emit(self.config.copy())
        self.run_requested.emit(PreviewJob())

    def config_with_overrides(self) -> FastAcbfConfig:
        cfg = self.config.copy()
        orient = self.orientation_form.read_values()
        cfg.rotation_deg = float(orient["rotation_deg"])
        cfg.flipud = bool(orient["flipud"])
        cfg.fliplr = bool(orient["fliplr"])
        cfg.transpose = bool(orient["transpose"])
        cfg.focus_sign = str(orient["focus_sign"])
        cfg.aberrations.update(self.aberration_form.read_values(quiet=False))
        return cfg

    def set_config(self, config: FastAcbfConfig) -> None:
        self.config = config.copy()
        messages = self.config.coerce_upscale_method_for_mode()
        if messages:
            self.set_status(" ".join(messages))
        self.mode_buttons.set_current(self.config.mode)
        self.frame_buttons.set_current(self.config.output_frame)
        self.orientation_form.set_values(
            rotation_deg=float(self.config.rotation_deg),
            flipud=bool(self.config.flipud),
            fliplr=bool(self.config.fliplr),
            transpose=bool(self.config.transpose),
            focus_sign=str(self.config.focus_sign),
        )
        kv_text = "unset" if self.config.voltage_kv is None else f"{self.config.voltage_kv:.3g}"
        alpha_mrad_text = (
            "unset" if self.config.max_alpha_mrad is None else f"{self.config.max_alpha_mrad:.3g}"
        )
        alpha_px_text = (
            "unset" if self.config.max_alpha_px is None else f"{self.config.max_alpha_px:.3g}"
        )
        self.calib_label.setText(
            f"kV: {kv_text}    step: {self.config.scan_step_angstrom:.3g} Å    "
            f"dk: {self.config.dk_inv_angstrom:.3g} 1/Å    "
            f"alpha: {alpha_mrad_text} mrad ({alpha_px_text} px)"
        )
        self.aberration_form.set_max_order(int(self.config.max_order))
        self.aberration_form.set_values(self.config.aberrations)
        self._update_stack_label()

    def set_status(self, message: str) -> None:
        self.status_label.setText(message)

    # ---- results

    def set_result(self, result: dict) -> None:
        """Show a finished job: the reconstruction, the side view and a history row (a
        depth-stack job fills the stack instead)."""
        if "stack" in result:
            self.set_stack(result)
            return
        self.result = result
        self.add_history(result)
        self._show_depth()
        self._update_stack_label()

    def add_history(self, result: dict) -> None:
        cfg: FastAcbfConfig = result.get("config", self.config)
        entry = {"label": result.get("label") or STEP_LABELS.get(result["command"],
                                                                 result["command"]),
                 "state": restorable(cfg), "metric_text": result.get("metric_text", "")}
        self.history.append(entry)
        row = self.table.rowCount()
        self.table.insertRow(row)
        values = [
            entry["label"],
            cfg.aberrations.get("C10", 0.0),
            cfg.aberrations.get("C12a", 0.0),
            cfg.aberrations.get("C12b", 0.0),
            cfg.rotation_deg,
            entry["metric_text"],
        ]
        for col, value in enumerate(values):
            text = f"{value:.5g}" if isinstance(value, float) else str(value)
            self.table.setItem(row, col, QTableWidgetItem(text))
        self.table.selectRow(row)

    def restore_row(self, row: int) -> None:
        if 0 <= row < len(self.history):
            self.restore_requested.emit(row, dict(self.history[row]["state"]))

    def reset_for_new_dataset(self, config: FastAcbfConfig) -> None:
        """Clear dataset-specific history, previews and the depth stack, then show fresh
        settings."""
        self.aberration_form.zero_all()
        self.set_config(config)
        self.table.setRowCount(0)
        self.history = []
        self.result = None
        self.stack = self.stack_key = self._pending_stack_key = None
        for pane in (self.recon_pane, self.side_pane):
            pane.clear()
        for view in (self.quiver, self.recon_ortho, self.side_ortho):
            view.clear()
        self.depth_mode = "2D"
        self.depth_buttons.set_current("2D")
        self._show_depth()

    # ---- side view (probe, χ, shifts)

    def set_side_view(self, key: str) -> None:
        self.side_view = key
        self.side_buttons.set_current(key)
        self._show_side()

    def _probe(self) -> np.ndarray | None:
        """The complex probe to show: the current slice's in 3D, else the result's."""
        if self.depth_mode == "3D" and self.stack is not None:
            return self.stack["probe_stack"][self._slice()]
        if self.result is not None:
            probe = self.result.get("probe_complex")
            return probe if probe is not None else self.result.get("probe")
        return None

    def _show_side(self) -> None:
        key = self.side_view
        frame = self.config.output_frame
        if self.result is None:
            return
        if key == "shifts":
            self.side_stack.setCurrentWidget(self.quiver)
            if self.result.get("shifts_yx") is not None:
                chi = self.result.get("chi")
                shape = chi.shape if chi is not None else (
                    int(self.result["bf_rows"].max()) + 1, int(self.result["bf_cols"].max()) + 1)
                self.quiver.set_data(self.result["bf_rows"], self.result["bf_cols"],
                                     self.result["shifts_yx"], shape, frame=frame)
            return
        if key != "chi" and self._ortho_on():
            self.side_stack.setCurrentWidget(self.side_ortho)
            return
        self.side_stack.setCurrentWidget(self.side_pane)
        if key == "chi":
            chi = self.result.get("chi")
            if chi is not None:
                chi = crop_to_finite(chi)
                self.side_pane.set_image(chi, reset=self._new_shape(chi),
                                         pixel_size=self.result.get("chi_pixel_size", 1.0),
                                         units="A^-1",
                                         title=f"χ in rad over the bright-field disk ({frame} frame)")
            return
        probe = self._probe()
        if probe is None:
            return
        shown = {"probe_amp": np.abs, "probe_int": lambda p: np.abs(p) ** 2,
                 "probe_complex": lambda p: p}[key](np.asarray(probe))
        size = self.result.get("probe_pixel_size")
        self.side_pane.set_image(
            shown, reset=self._new_shape(shown), pixel_size=size or 1.0,
            units="A" if size else "pixels",
            title=f"{SIDE_VIEWS[key]} ({frame} frame)" + self._slice_suffix())

    def _new_shape(self, image) -> bool:
        return self.side_pane.raw is None or self.side_pane.raw.shape != np.shape(image)

    # ---- depth stack

    def stack_request_key(self) -> tuple:
        """What a cached stack depends on: aberrations, orientation, mode, frame,
        upscale, slices and step."""
        c = self.config
        return (tuple(sorted((k, round(float(v), 6)) for k, v in c.aberrations.items())),
                round(float(c.rotation_deg), 6), bool(c.flipud), bool(c.fliplr),
                bool(c.transpose), c.mode, c.output_frame, float(c.upscale),
                int(self.slices_spin.value()), round(float(self.step_spin.value()), 6))

    def stack_is_current(self) -> bool:
        return self.stack is not None and self.stack_key == self.stack_request_key()

    def compute_stack(self) -> None:
        self._pending_stack_key = self.stack_request_key()
        self.run_requested.emit(DepthStackJob(n_slices=int(self.slices_spin.value()),
                                              step=float(self.step_spin.value())))

    def set_stack(self, result: dict) -> None:
        self.stack = {k: result[k] for k in ("stack", "stack_c10", "probe_stack",
                                             "stack_step")}
        self.stack_key = self._pending_stack_key or self.stack_request_key()
        self._pending_stack_key = None
        cfg = result.get("config", self.config)
        self.stack["pixel_size"] = cfg.output_pixel_size_angstrom()
        self.stack["probe_pixel_size"] = result.get("probe_pixel_size", 1.0)
        n = len(self.stack["stack"])
        for w in (self.slice_slider, self.slice_spin):
            w.blockSignals(True)
            w.setRange(0, n - 1)
            w.setValue(n // 2)
            w.blockSignals(False)
        self.recon_ortho.set_stack(self.stack["stack"], self.stack["stack_step"],
                                   self.stack["pixel_size"])
        self.side_ortho.set_stack(np.abs(self.stack["probe_stack"]), self.stack["stack_step"],
                                  self.stack["probe_pixel_size"])
        if self.result is None:
            self.result = result
        self.depth_mode = "3D"
        self.depth_buttons.set_current("3D")
        self._show_depth()
        self._update_stack_label()

    def set_depth_mode(self, mode: str) -> None:
        self.depth_mode = mode
        self.depth_buttons.set_current(mode)
        if mode == "3D" and not self.stack_is_current() and self.result is not None:
            self.compute_stack()  # the stack comes back through set_stack
        self._show_depth()

    def _slice(self) -> int:
        return int(self.slice_spin.value())

    def _ortho_on(self) -> bool:
        return self.depth_mode == "3D" and self.stack is not None and self.ortho_btn.isChecked()

    def _slice_suffix(self) -> str:
        if self.depth_mode != "3D" or self.stack is None:
            return ""
        return f", slice {self._slice()}"

    def set_slice(self, z: int) -> None:
        for w in (self.slice_slider, self.slice_spin):
            if w.value() != z:
                w.blockSignals(True)
                w.setValue(int(z))
                w.blockSignals(False)
        self._show_depth()

    def _show_depth(self) -> None:
        """Put the 2D result or the current slice of the stack into the views."""
        in_3d = self.depth_mode == "3D"
        for w in (self.slices_spin, self.step_spin, self.compute_btn, self.ortho_btn):
            w.setEnabled(in_3d)
        have_stack = in_3d and self.stack is not None
        self.slice_row.setVisible(have_stack)
        if not have_stack:
            self.recon_stack.setCurrentWidget(self.recon_pane)
            image = None if self.result is None else self.result.get("image")
            if image is not None:
                cfg = self.result.get("config", self.config)
                image = np.asarray(image)
                reset = self.recon_pane.raw is None or self.recon_pane.raw.shape != image.shape
                self.recon_pane.set_autoscale(True)
                self.recon_pane.set_image(
                    image, reset=reset, pixel_size=cfg.output_pixel_size_angstrom(), units="A",
                    title=f"{self.result.get('mode', cfg.mode)} ({cfg.output_frame} frame)")
            self._show_side()
            return
        z = self._slice()
        c10 = self.stack["stack_c10"]
        centre = c10[len(c10) // 2]
        self.slice_label.setText(f"C10 = {c10[z]:.1f} Å  (Δ {c10[z] - centre:+.1f} Å)")
        if self._ortho_on():
            self.recon_stack.setCurrentWidget(self.recon_ortho)
            self.recon_ortho.set_z(z)
            self.side_ortho.set_z(z)
        else:
            self.recon_stack.setCurrentWidget(self.recon_pane)
            img = self.stack["stack"][z]
            reset = self.recon_pane.raw is None or self.recon_pane.raw.shape != img.shape
            self.recon_pane.set_image(img, reset=reset, pixel_size=self.stack["pixel_size"],
                                      units="A", title=f"{self.config.mode} depth stack "
                                                       f"({self.config.output_frame} frame)")
            self.recon_pane.set_fixed_levels(*self.recon_ortho.levels)  # one range for all
        self._show_side()

    def _update_stack_label(self) -> None:
        if self.stack is None:
            self.stack_label.setText("")
        elif self.stack_is_current():
            self.stack_label.setText(f"cached: {len(self.stack['stack'])} slices")
        else:
            self.stack_label.setText("from an earlier state: Compute stack to update")

    # ---- export

    def _export(self, pane: ImagePane, fmt: str) -> None:
        from ....gui.export import save_png, save_tiff

        if pane.raw is None:
            return
        ext = {"tiff": "tif", "png": "png"}[fmt]
        path, _ = QFileDialog.getSaveFileName(self, "Export", f"fast_acbf.{ext}", f"*.{ext}")
        if not path:
            return
        if fmt == "tiff":
            save_tiff(path, pane.raw, pane.pixel_size, pane.units)
        else:
            save_png(path, pane.displayed())

    def _copy(self, pane: ImagePane) -> None:
        from PySide6.QtWidgets import QApplication

        from ....gui.export import to_qimage

        img = pane.displayed()
        if img is not None:
            QApplication.clipboard().setImage(to_qimage(img))
