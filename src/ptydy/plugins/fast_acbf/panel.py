"""The fast-acbf rail panel: one-click reconstructions and the entry points to the dialogs."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6 import QtCore, QtWidgets

if TYPE_CHECKING:
    from .plugin import FastAcbfPlugin

HELP = (
    "Uses the open dataset. Max alpha (the bright-field disk radius) comes from a "
    "Circle detector if you draw one, otherwise it is detected from the mean pattern. "
    "tcBF works without calibration; acBF needs the scan step, detector pixel and "
    "voltage (Calibration…)."
)


class FastAcbfPanel(QtWidgets.QWidget):
    def __init__(self, plugin: FastAcbfPlugin):
        super().__init__()
        self.plugin = plugin
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)

        run = QtWidgets.QHBoxLayout()
        self.tcbf = QtWidgets.QPushButton("tcBF")
        self.tcbf.setToolTip("Tilt-corrected bright field (Simple Menu settings)")
        self.tcbf.clicked.connect(lambda *_: plugin._run_simple_menu("tcBF"))
        self.acbf = QtWidgets.QPushButton("acBF")
        self.acbf.setToolTip("Aberration-corrected bright field (needs calibration)")
        self.acbf.clicked.connect(lambda *_: plugin._run_simple_menu("acBF"))
        run.addWidget(self.tcbf)
        run.addWidget(self.acbf)
        lay.addLayout(run)

        self.toolbar = QtWidgets.QCheckBox("Show the Simple Menu toolbar")
        self.toolbar.toggled.connect(plugin.simple_menu_action.setChecked)
        plugin.simple_menu_action.toggled.connect(self._sync_toolbar)
        lay.addWidget(self.toolbar)
        self.buttons = []
        for text, slot in (("Advanced Dashboard…", plugin.launch_dashboard),
                           ("Configuration…", plugin.launch_config),
                           ("Calibration…", plugin.launch_calibration)):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(lambda *_, s=slot: s())
            lay.addWidget(b)
            self.buttons.append(b)

        form = QtWidgets.QFormLayout()
        self.last = QtWidgets.QLabel("–")
        self.c10 = QtWidgets.QLabel("–")
        self.device = QtWidgets.QLabel("–")
        form.addRow("Last run", self.last)
        form.addRow("C10 (defocus)", self.c10)
        form.addRow("Device", self.device)
        lay.addLayout(form)
        self.status = QtWidgets.QLabel("")
        self.status.setWordWrap(True)
        self.status.setObjectName("hint")
        lay.addWidget(self.status)
        help_text = QtWidgets.QLabel(HELP)
        help_text.setWordWrap(True)
        help_text.setObjectName("hint")
        lay.addWidget(help_text)
        lay.addStretch(1)

    def _sync_toolbar(self, on: bool) -> None:
        self.toolbar.blockSignals(True)
        self.toolbar.setChecked(on)
        self.toolbar.blockSignals(False)

    def set_status(self, message: str) -> None:
        self.status.setText(message)

    def set_enabled(self, enabled: bool) -> None:
        for w in (self.tcbf, self.acbf, self.toolbar, *self.buttons):
            w.setEnabled(enabled)

    def set_result(self, mode: str, c10: float | None, device) -> None:
        self.last.setText(str(mode))
        self.c10.setText("–" if c10 is None else f"{c10:.1f} Å")
        self.device.setText(str(device or "–"))

    def reset(self) -> None:
        self.last.setText("–")
        self.c10.setText("–")
        QtCore.QTimer.singleShot(0, lambda: self.status.setText(""))
