"""Dataset details (shape, memory, calibration, reader notes), shown from the viewer's
ribbon (*Info*)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from PySide6 import QtCore, QtWidgets

from .widgets.scalebar import format_units

if TYPE_CHECKING:
    from .viewer import DataViewer

FIELDS = ("Scan", "Detector", "Type", "Memory", "Scan step", "Detector pixel", "Rotation",
          "Voltage")


def summary(dc) -> str:
    """One line for the ribbon, e.g. ``scan 128 × 128 · detector 128 × 128 · 1.07 GB``."""
    return (f"scan {dc.scan_shape[0]} × {dc.scan_shape[1]} · detector {dc.det_shape[0]} × "
            f"{dc.det_shape[1]} · {dc.nbytes / 1e9:.2f} GB")


class DatasetInfo(QtWidgets.QWidget):
    def __init__(self, viewer: DataViewer):
        super().__init__()
        self.viewer = viewer
        self.setMinimumWidth(320)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(12, 10, 12, 10)
        self.name = QtWidgets.QLabel("No dataset")
        self.name.setObjectName("datasetName")
        self.name.setWordWrap(True)
        self.name.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        lay.addWidget(self.name)
        self.form = QtWidgets.QFormLayout()
        self.form.setLabelAlignment(QtCore.Qt.AlignmentFlag.AlignRight)
        self.fields = {}
        for key in FIELDS:
            lab = QtWidgets.QLabel("–")
            lab.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
            self.form.addRow(key, lab)
            self.fields[key] = lab
        lay.addLayout(self.form)
        notes = QtWidgets.QLabel("Reader notes")
        notes.setObjectName("sectionTitle")
        lay.addWidget(notes)
        self.notes = QtWidgets.QLabel("")
        self.notes.setWordWrap(True)
        self.notes.setObjectName("readerNotes")
        lay.addWidget(self.notes)

    def refresh(self) -> None:
        dc = self.viewer.datacube
        if dc is None:
            self.name.setText("No dataset")
            self.name.setToolTip("")
            for lab in self.fields.values():
                lab.setText("–")
            self.notes.setText("")
            return
        from ..io.base import is_memmap

        cal = dc.calibration
        self.name.setText(dc.name)
        self.name.setToolTip(str(dc.source or ""))
        f = self.fields
        f["Scan"].setText(f"{dc.scan_shape[0]} × {dc.scan_shape[1]}")
        f["Detector"].setText(f"{dc.det_shape[0]} × {dc.det_shape[1]}")
        f["Type"].setText(str(dc.data.dtype))
        where = "memory-mapped" if is_memmap(dc.data) else "in memory"
        f["Memory"].setText(f"{dc.nbytes / 1e9:.2f} GB, {where}")
        f["Scan step"].setText(f"{cal.get_R_pixel_size():.4g} "
                               f"{format_units(cal.get_R_pixel_units())}")
        f["Detector pixel"].setText(f"{cal.get_Q_pixel_size():.4g} "
                                    f"{format_units(cal.get_Q_pixel_units())}")
        flip = ", transposed" if cal.get_QR_flip() else ""
        f["Rotation"].setText(f"{math.degrees(cal.get_QR_rotation()):.1f}°{flip}")
        f["Voltage"].setText(f"{cal.voltage_kv:g} kV" if cal.voltage_kv else "not set")
        self.notes.setText("\n".join(f"• {n}" for n in dc.notes) or "none")
