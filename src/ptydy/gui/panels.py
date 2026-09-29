"""Side panels of the main window: Dataset, Detectors and Display.

Each panel reads and writes the main window's state; ``sync()`` / ``refresh()`` pull the
current state into the widgets after it changed elsewhere (menus, keyboard, plugins).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6 import QtCore, QtWidgets

from ..core.detectors import DetectorMode, DetectorShape
from ..core.imaging import Scaling
from .widgets.image_pane import format_units

if TYPE_CHECKING:
    from .main_window import MainWindow


def _section(title: str) -> QtWidgets.QLabel:
    lab = QtWidgets.QLabel(title)
    lab.setObjectName("sectionTitle")
    return lab


def _button_row(labels, on_pick, checkable=True) -> tuple[QtWidgets.QWidget, dict]:
    w = QtWidgets.QWidget()
    lay = QtWidgets.QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(4)
    group = QtWidgets.QButtonGroup(w)
    group.setExclusive(True)
    buttons = {}
    for text in labels:
        b = QtWidgets.QToolButton()
        b.setText(text)
        b.setCheckable(checkable)
        b.setAutoRaise(False)
        b.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding,
                        QtWidgets.QSizePolicy.Policy.Fixed)
        group.addButton(b)
        b.clicked.connect(lambda *_, t=text: on_pick(t))
        lay.addWidget(b)
        buttons[text] = b
    return w, buttons


class DatasetPanel(QtWidgets.QWidget):
    def __init__(self, win: MainWindow):
        super().__init__()
        self.win = win
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        self.name = QtWidgets.QLabel("No dataset")
        self.name.setObjectName("datasetName")
        self.name.setWordWrap(True)
        self.name.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.name)
        self.form = QtWidgets.QFormLayout()
        self.form.setLabelAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        self.fields = {}
        for key in ("Scan", "Detector", "Type", "Memory", "Scan step", "Detector pixel",
                    "Rotation", "Voltage"):
            lab = QtWidgets.QLabel("–")
            lab.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
            self.form.addRow(key, lab)
            self.fields[key] = lab
        lay.addLayout(self.form)
        self.calibrate = QtWidgets.QPushButton("Calibration…")
        self.calibrate.clicked.connect(lambda *_: win.open_calibration())
        lay.addWidget(self.calibrate)
        lay.addWidget(_section("Reader notes"))
        self.notes = QtWidgets.QLabel("")
        self.notes.setWordWrap(True)
        self.notes.setObjectName("readerNotes")
        self.notes.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)
        lay.addWidget(self.notes)
        lay.addStretch(1)

    def refresh(self) -> None:
        dc = self.win.datacube
        if dc is None:
            return
        cal = dc.calibration
        self.name.setText(dc.name)
        self.name.setToolTip(str(dc.source or ""))
        f = self.fields
        f["Scan"].setText(f"{dc.scan_shape[0]} × {dc.scan_shape[1]}")
        f["Detector"].setText(f"{dc.det_shape[0]} × {dc.det_shape[1]}")
        f["Type"].setText(str(dc.data.dtype))
        from ..io.base import is_memmap

        where = "memory-mapped" if is_memmap(dc.data) else "in memory"
        f["Memory"].setText(f"{dc.nbytes / 1e9:.2f} GB, {where}")
        f["Scan step"].setText(f"{cal.get_R_pixel_size():.4g} "
                               f"{format_units(cal.get_R_pixel_units())}")
        f["Detector pixel"].setText(f"{cal.get_Q_pixel_size():.4g} "
                                    f"{format_units(cal.get_Q_pixel_units())}")
        import math

        flip = ", transposed" if cal.get_QR_flip() else ""
        f["Rotation"].setText(f"{math.degrees(cal.get_QR_rotation()):.1f}°{flip}")
        f["Voltage"].setText(f"{cal.voltage_kv:g} kV" if cal.voltage_kv else "not set")
        self.notes.setText("\n".join(f"• {n}" for n in dc.notes) or "none")


class DetectorPanel(QtWidgets.QWidget):
    def __init__(self, win: MainWindow):
        super().__init__()
        self.win = win
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.addWidget(_section("Virtual detector (diffraction)"))
        w, self.shape_buttons = _button_row(
            [s.value for s in (DetectorShape.POINT, DetectorShape.RECTANGLE,
                               DetectorShape.CIRCLE, DetectorShape.ANNULUS)],
            lambda t: win.set_detector_shape(DetectorShape(t)))
        lay.addWidget(w)
        self.mode = QtWidgets.QComboBox()
        for m in (DetectorMode.INTEGRATING, DetectorMode.MAXIMUM, DetectorMode.COM,
                  DetectorMode.COM_X, DetectorMode.COM_Y, DetectorMode.ICOM):
            self.mode.addItem(m.value, m)
        self.mode.activated.connect(
            lambda i: win.set_detector_mode(self.mode.itemData(i)))
        row = QtWidgets.QFormLayout()
        row.addRow("Response", self.mode)
        lay.addLayout(row)

        lay.addWidget(_section("Scan selector (virtual image)"))
        w, self.scan_buttons = _button_row(
            [DetectorShape.POINT.value, DetectorShape.RECTANGLE.value],
            lambda t: win.set_scan_shape(DetectorShape(t)))
        lay.addWidget(w)
        self.scan_mode = QtWidgets.QComboBox()
        for m in (DetectorMode.INTEGRATING, DetectorMode.MAXIMUM):
            self.scan_mode.addItem("Sum" if m is DetectorMode.INTEGRATING else "Maximum", m)
        self.scan_mode.activated.connect(
            lambda i: win.set_scan_mode(self.scan_mode.itemData(i)))
        row = QtWidgets.QFormLayout()
        row.addRow("Patterns", self.scan_mode)
        lay.addLayout(row)
        hint = QtWidgets.QLabel("Drag the selections, or use W A S D (detector) and "
                                "I J K L (scan); hold Shift for 5 px steps.")
        hint.setWordWrap(True)
        hint.setObjectName("hint")
        lay.addWidget(hint)
        lay.addStretch(1)
        self.sync()

    def sync(self) -> None:
        self.shape_buttons[self.win.detector.shape.value].setChecked(True)
        self.scan_buttons[self.win.scan_selector.shape.value].setChecked(True)
        self.mode.setCurrentIndex(self.mode.findData(self.win.detector.mode))
        self.scan_mode.setCurrentIndex(self.scan_mode.findData(self.win.scan_selector.mode))
        # a scan rectangle is the only case where the pattern response matters
        self.scan_mode.setEnabled(self.win.scan_selector.shape is DetectorShape.RECTANGLE)


class DisplayPanel(QtWidgets.QWidget):
    PERCENTILES = ((0.0, 100.0), (0.1, 99.9), (0.5, 99.5), (1.0, 99.0), (2.0, 98.0),
                   (5.0, 95.0))

    def __init__(self, win: MainWindow):
        super().__init__()
        self.win = win
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        self.rows = {}
        for key, label in (("diffraction", "Diffraction"), ("virtual", "Virtual image"),
                           ("result", "Result")):
            lay.addWidget(_section(label))
            form = QtWidgets.QFormLayout()
            scaling = QtWidgets.QComboBox()
            for s in Scaling:
                scaling.addItem(s.value, s)
            scaling.activated.connect(
                lambda i, k=key, c=scaling: win.panes[k].set_scaling(c.itemData(i)))
            pct = QtWidgets.QComboBox()
            for lo, hi in self.PERCENTILES:
                pct.addItem(f"{lo:g} – {hi:g} %", (lo, hi))
            pct.activated.connect(
                lambda i, k=key, c=pct: win.panes[k].set_percentiles(*c.itemData(i)))
            auto = QtWidgets.QCheckBox("Autoscale on every update")
            auto.toggled.connect(lambda on, k=key: win.panes[k].set_autoscale(on))
            once = QtWidgets.QPushButton("Autoscale now")
            once.clicked.connect(lambda *_, k=key: win.panes[k].autoscale_once())
            form.addRow("Scaling", scaling)
            form.addRow("Range", pct)
            form.addRow(auto)
            form.addRow(once)
            lay.addLayout(form)
            self.rows[key] = (scaling, pct, auto)
        lay.addStretch(1)
        self.sync()

    def sync(self) -> None:
        for key, (scaling, pct, auto) in self.rows.items():
            pane = self.win.panes[key]
            scaling.setCurrentIndex(scaling.findData(pane.scaling))
            i = next((j for j, p in enumerate(self.PERCENTILES) if p == pane.percentiles), 1)
            pct.setCurrentIndex(i)
            auto.blockSignals(True)
            auto.setChecked(pane.autoscale)
            auto.blockSignals(False)
