"""fast-acbf controls in the data viewer's ribbon: the everyday tcBF / acBF workflow.

``tcBF ▾``  runs a tilt-corrected bright-field reconstruction; the arrow has the dataset
           orientation, the defocus searches and "reset aberrations"
``acBF ▾``  runs an aberration-corrected one (needs calibration); the arrow has the
           calibration
``C10``     the current defocus (-df); a new value updates the reconstruction
``⚙``       C10 step and upscale factor
``Advanced`` opens the fast-acbf app (previews, per-aberration values, refinement)

The widget only emits requests; :class:`~ptydy.plugins.fast_acbf.plugin.FastAcbfPlugin`
runs them.
"""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from ptydy.gui.widgets.ribbon import RibbonGroup, labeled, menu_widget

C10_STEP = 10.0


def _spin(lo: float, hi: float, value: float, step: float, suffix: str = "",
          decimals: int = 2) -> QtWidgets.QDoubleSpinBox:
    s = QtWidgets.QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(decimals)
    s.setSingleStep(step)
    s.setValue(value)
    s.setSuffix(suffix)
    s.setKeyboardTracking(False)  # typed values count on Enter or when leaving the field
    return s


class AcbfRibbonGroup(RibbonGroup):
    tcbf_requested = QtCore.Signal()
    acbf_requested = QtCore.Signal()
    orientation_requested = QtCore.Signal()
    coarse_defocus_requested = QtCore.Signal()
    refine_defocus_requested = QtCore.Signal()
    reset_aberrations_requested = QtCore.Signal()
    calibration_requested = QtCore.Signal()
    advanced_requested = QtCore.Signal()
    c10_value_requested = QtCore.Signal(float)
    upscale_changed = QtCore.Signal(float)

    def __init__(self, upscale: float = 1.0, parent=None):
        super().__init__("fast-acbf", parent)
        self.orientation_action = QtGui.QAction("Dataset orientation…", self)
        self.orientation_action.setToolTip("Flips, transpose and scan rotation, with "
                                           "automatic optimisation")
        self.coarse_defocus_action = QtGui.QAction("Coarse defocus search", self)
        self.refine_defocus_action = QtGui.QAction("Refine defocus", self)
        self.reset_aberrations_action = QtGui.QAction("Reset aberrations", self)
        self.reset_aberrations_action.setToolTip(
            "Set all aberrations, including C10 (-df), to zero and update the reconstruction")
        self.calibration_action = QtGui.QAction("Calibration…", self)
        tcbf_menu = QtWidgets.QMenu(self)
        for a in (self.orientation_action, self.coarse_defocus_action,
                  self.refine_defocus_action):
            tcbf_menu.addAction(a)
        tcbf_menu.addSeparator()
        tcbf_menu.addAction(self.reset_aberrations_action)
        tcbf_menu.setToolTipsVisible(True)
        acbf_menu = QtWidgets.QMenu(self)
        acbf_menu.addAction(self.calibration_action)

        self.tcbf_button = self.add_button(
            "tcBF", self.tcbf_requested.emit, menu=tcbf_menu,
            tip="Tilt-corrected bright field of the open dataset (no calibration needed); "
                "the arrow has the orientation and defocus searches")
        self.acbf_button = self.add_button(
            "acBF", self.acbf_requested.emit, menu=acbf_menu,
            tip="Aberration-corrected bright field (needs the scan step, detector pixel "
                "and voltage)")

        self.c10_spin = _spin(-1e6, 1e6, 0.0, C10_STEP, " Å")
        self.c10_spin.setMinimumWidth(96)
        self.c10_spin.setToolTip("Current C10 (-df). Enter a value, or step it with the "
                                 "arrows, to update the reconstruction.")
        lab = QtWidgets.QLabel("C10")
        lab.setObjectName("paneLabel")
        self.add(lab)
        self.add(self.c10_spin)

        options = QtWidgets.QMenu(self)
        self.step_spin = _spin(0.01, 1e5, C10_STEP, 1.0, " Å")
        self.upscale_spin = _spin(1.0, 100.0, float(upscale), 1.0, "×")
        menu_widget(options, labeled("C10 step", self.step_spin))
        menu_widget(options, labeled("Upscale", self.upscale_spin))
        self.options_button = self.add_button("⚙", menu=options,
                                              tip="C10 step and upscale factor")
        self.advanced_button = self.add_button(
            "Advanced ›", self.advanced_requested.emit,
            tip="fast-acbf app: previews, per-aberration values, automated refinement, "
                "configuration")
        self.result_label = QtWidgets.QLabel("")
        self.result_label.setObjectName("paneLabel")
        self.add(self.result_label)

        self.orientation_action.triggered.connect(self.orientation_requested.emit)
        self.coarse_defocus_action.triggered.connect(self.coarse_defocus_requested.emit)
        self.refine_defocus_action.triggered.connect(self.refine_defocus_requested.emit)
        self.reset_aberrations_action.triggered.connect(self.reset_aberrations_requested.emit)
        self.calibration_action.triggered.connect(self.calibration_requested.emit)
        self.c10_spin.valueChanged.connect(self.c10_value_requested.emit)
        self.step_spin.valueChanged.connect(self.c10_spin.setSingleStep)
        self.upscale_spin.valueChanged.connect(self.upscale_changed.emit)
        self._run_widgets = (self.tcbf_button, self.acbf_button, self.c10_spin,
                             self.options_button, self.advanced_button)
        self._run_actions = (self.orientation_action, self.coarse_defocus_action,
                             self.refine_defocus_action, self.reset_aberrations_action,
                             self.calibration_action)

    def set_enabled(self, enabled: bool, dataset: bool = True) -> None:
        """Disable the controls while a job runs, and those that work on the dataset
        while none is open (the options and the app stay available)."""
        for w in (*self._run_widgets, *self._run_actions):
            w.setEnabled(enabled and (dataset or w in (self.options_button,
                                                       self.advanced_button)))

    def set_c10(self, value: float | None) -> None:
        """Show ``value`` without asking for another reconstruction."""
        self.c10_spin.blockSignals(True)
        self.c10_spin.setValue(0.0 if value is None else float(value))
        self.c10_spin.blockSignals(False)

    def set_status(self, message: str) -> None:
        self.tcbf_button.setToolTip(self.tcbf_button.toolTip().split("\n\n")[0]
                                    + (f"\n\n{message}" if message else ""))

    def set_result(self, mode: str, c10: float | None, device) -> None:
        self.set_c10(c10)
        self.result_label.setText(f"{mode} on {device}" if device else str(mode))

    def state(self) -> dict:
        """What the group shows for the dataset on screen (see :meth:`restore`)."""
        return {"c10": self.c10_spin.value(), "result": self.result_label.text(),
                "step": self.step_spin.value(), "upscale": self.upscale_spin.value()}

    def restore(self, state: dict) -> None:
        """Show a :meth:`state` again (another dataset came back), asking for nothing."""
        for spin, value in ((self.upscale_spin, state["upscale"]),
                            (self.step_spin, state["step"]), (self.c10_spin, state["c10"])):
            spin.blockSignals(True)
            spin.setValue(float(value))
            spin.blockSignals(False)
        self.c10_spin.setSingleStep(float(state["step"]))
        self.result_label.setText(state["result"])

    def reset_for_new_dataset(self, config) -> None:
        """Back to a fresh configuration (a new or closed dataset)."""
        for spin, value in ((self.upscale_spin, float(config.upscale)),
                            (self.step_spin, C10_STEP)):
            spin.blockSignals(True)
            spin.setValue(value)
            spin.blockSignals(False)
        self.c10_spin.setSingleStep(C10_STEP)
        self.set_c10(config.aberrations.get("C10", 0.0))
        self.result_label.setText("")
