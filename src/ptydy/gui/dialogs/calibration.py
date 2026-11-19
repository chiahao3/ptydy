"""Calibration of a dataset: scan step, detector pixel, beam voltage and orientation.

The detector pixel can be set directly or from the circle detector: draw a circle over a
feature of known size (the bright-field disk for a known convergence angle, or a Bragg
ring for a known spacing) and enter that size; the pixel size is the value divided by the
circle's radius in pixels. The same circle (or an annulus) on the bright-field disk sets
the pattern centre, k = 0 for the cursor's |k| / mrad readout; unset, it is the detector
centre (N // 2, as in an FFT).
"""

from __future__ import annotations

import math

from PySide6 import QtWidgets

from ...core.datacube import DataCube
from ...core.detectors import DetectorInfo, DetectorShape
from ..widgets.scalebar import format_units

R_UNITS = (("Å", "A"), ("nm", "nm"), ("pixels", "pixels"))
Q_UNITS = (("Å⁻¹", "A^-1"), ("nm⁻¹", "nm^-1"), ("mrad", "mrad"), ("pixels", "pixels"))


def _spin(value: float, decimals: int = 5, hi: float = 1e9) -> QtWidgets.QDoubleSpinBox:
    s = QtWidgets.QDoubleSpinBox()
    s.setDecimals(decimals)
    s.setRange(0.0, hi)
    s.setValue(value)
    return s


def _combo(items, current: str) -> QtWidgets.QComboBox:
    """The units offered, plus ``current`` if it is another (a file's own, e.g. µm), so
    that OK keeps it."""
    c = QtWidgets.QComboBox()
    for label, value in items:
        c.addItem(label, value)
    if current and c.findData(current) < 0:
        c.addItem(format_units(current), current)
    i = c.findData(current)
    c.setCurrentIndex(i if i >= 0 else len(items) - 1)
    return c


class CalibrationDialog(QtWidgets.QDialog):
    def __init__(self, datacube: DataCube, detector: DetectorInfo | None = None, parent=None):
        super().__init__(parent)
        self.datacube = datacube
        cal = datacube.calibration
        self.setWindowTitle(f"Calibration — {datacube.name}")
        lay = QtWidgets.QVBoxLayout(self)

        # ---- real space
        box = QtWidgets.QGroupBox("Scan (real space)")
        form = QtWidgets.QFormLayout(box)
        self.r_size = _spin(cal.get_R_pixel_size())
        self.r_units = _combo(R_UNITS, cal.get_R_pixel_units())
        self.r_fov = _spin(cal.get_R_pixel_size() * datacube.scan_shape[1], 4)
        self.r_size.valueChanged.connect(lambda v: self._set_quiet(
            self.r_fov, v * datacube.scan_shape[1]))
        self.r_fov.valueChanged.connect(lambda v: self._set_quiet(
            self.r_size, v / datacube.scan_shape[1]))
        form.addRow("Scan step", _row(self.r_size, self.r_units))
        form.addRow(f"Field of view ({datacube.scan_shape[1]} columns)", self.r_fov)
        lay.addWidget(box)

        # ---- diffraction
        box = QtWidgets.QGroupBox("Detector (diffraction)")
        form = QtWidgets.QFormLayout(box)
        self.q_size = _spin(cal.get_Q_pixel_size())
        self.q_units = _combo(Q_UNITS, cal.get_Q_pixel_units())
        form.addRow("Detector pixel", _row(self.q_size, self.q_units))
        self.radius_px = None
        if detector is not None and detector["shape"] is DetectorShape.CIRCLE:
            self.radius_px = float(detector["geometry"]["R"])
        self.known = _spin(0.0, 4)
        self.known_units = _combo(Q_UNITS[:3], "mrad")
        self.from_circle = QtWidgets.QPushButton("Set pixel from circle")
        self.from_circle.clicked.connect(lambda *_: self._from_circle())
        if self.radius_px is None:
            hint = QtWidgets.QLabel("Tip: draw a Circle detector over the bright-field disk "
                                    "(or a Bragg ring) to calibrate from its known size.")
            hint.setWordWrap(True)
            form.addRow(hint)
        else:
            form.addRow(f"Circle radius ({self.radius_px:.2f} px) is",
                        _row(self.known, self.known_units))
            form.addRow("", self.from_circle)
        self._add_origin_rows(form, cal, detector)
        lay.addWidget(box)

        # ---- beam and orientation
        box = QtWidgets.QGroupBox("Beam and orientation")
        form = QtWidgets.QFormLayout(box)
        self.voltage = _spin(cal.voltage_kv or 0.0, 2, 10_000)
        self.voltage.setSuffix(" kV")
        self.voltage.setSpecialValueText("not set")
        self.rotation = _spin(0.0, 3, 360)
        self.rotation.setRange(-360, 360)
        self.rotation.setValue(math.degrees(cal.get_QR_rotation()))
        self.rotation.setSuffix(" °")
        self.flip = QtWidgets.QCheckBox("Detector transposed relative to the scan")
        self.flip.setChecked(cal.get_QR_flip())
        form.addRow("Accelerating voltage", self.voltage)
        form.addRow("Detector rotation", self.rotation)
        form.addRow(self.flip)
        lay.addWidget(box)

        buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)
        self._shown = self.values()
        """What the fields showed at first: :meth:`apply` writes only what changed (the
        boxes round, e.g. to 5 decimals)."""

    def _add_origin_rows(self, form: QtWidgets.QFormLayout, cal, detector) -> None:
        """Pattern centre (k = 0): the detector centre, or a pixel (from the circle)."""
        rows, cols = self.datacube.det_shape
        origin = cal.get_Q_origin()
        shown = origin or cal.q_origin((rows, cols))
        self.origin_auto = QtWidgets.QCheckBox("Detector centre")
        self.origin_auto.setToolTip(f"k = 0 at pixel [y, x] = [{rows // 2}, {cols // 2}], "
                                    "as in an FFT")
        self.origin_auto.setChecked(origin is None)
        self.origin_row = _spin(shown[0], 2, rows)
        self.origin_col = _spin(shown[1], 2, cols)
        self.origin_row.setPrefix("y ")
        self.origin_col.setPrefix("x ")
        self.origin_auto.toggled.connect(lambda on: self._origin_auto_toggled(on))
        self._origin_auto_toggled(self.origin_auto.isChecked())
        form.addRow("Pattern centre (k = 0)",
                    _row(self.origin_auto, self.origin_row, self.origin_col))
        self.circle_centre = None
        if detector is not None and detector["shape"] in (DetectorShape.CIRCLE,
                                                          DetectorShape.ANNULUS):
            g = detector["geometry"]
            self.circle_centre = (float(g["row"]), float(g["col"]))
        self.from_circle_centre = QtWidgets.QPushButton("Set centre from circle")
        self.from_circle_centre.setToolTip(
            "The centre of the Circle (or Annulus) detector: draw it on the bright-field "
            "disk")
        self.from_circle_centre.setEnabled(self.circle_centre is not None)
        self.from_circle_centre.clicked.connect(lambda *_: self._origin_from_circle())
        form.addRow("", self.from_circle_centre)

    def _origin_auto_toggled(self, on: bool) -> None:
        if on:
            rows, cols = self.datacube.det_shape
            self.origin_row.setValue(rows // 2)
            self.origin_col.setValue(cols // 2)
        self.origin_row.setEnabled(not on)
        self.origin_col.setEnabled(not on)

    def _origin_from_circle(self) -> None:
        if self.circle_centre is None:
            return
        self.origin_auto.setChecked(False)
        self.origin_row.setValue(self.circle_centre[0])
        self.origin_col.setValue(self.circle_centre[1])

    @staticmethod
    def _set_quiet(box: QtWidgets.QDoubleSpinBox, value: float) -> None:
        box.blockSignals(True)
        box.setValue(value)
        box.blockSignals(False)

    def _from_circle(self) -> None:
        if not self.radius_px or self.known.value() <= 0:
            return
        self.q_size.setValue(self.known.value() / self.radius_px)
        self.q_units.setCurrentIndex(self.q_units.findData(self.known_units.currentData()))

    def values(self) -> dict:
        return {"R_pixel_size": self.r_size.value(), "R_pixel_units": self.r_units.currentData(),
                "Q_pixel_size": self.q_size.value(), "Q_pixel_units": self.q_units.currentData(),
                "voltage": self.voltage.value() * 1000.0 or None,
                "QR_rotation": math.radians(self.rotation.value()),
                "QR_flip": self.flip.isChecked(),
                "Q_origin": None if self.origin_auto.isChecked() else
                (self.origin_row.value(), self.origin_col.value())}

    def apply(self) -> None:
        """Write the fields the user changed ("not set" clears the voltage)."""
        cal = self.datacube.calibration
        for key, value in self.values().items():
            if value == self._shown[key]:
                continue
            if key == "Q_origin":
                cal.set_Q_origin(*(value or (None, None)))
            else:
                cal[key] = value


def _row(*widgets) -> QtWidgets.QWidget:
    w = QtWidgets.QWidget()
    lay = QtWidgets.QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    for x in widgets:
        lay.addWidget(x)
    return w
