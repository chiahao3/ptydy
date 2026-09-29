"""Options for raw binary frames: detector size, data type, header, per-frame gap, scan shape."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PySide6 import QtWidgets

from ...io.formats import scan_shape_from_name
from ...io.selection import default_scan_shape

DTYPES = ("float32", "uint16", "uint32", "int16", "int32", "uint8", "float64")


class RawOptionsDialog(QtWidgets.QDialog):
    def __init__(self, path: str, parent=None):
        super().__init__(parent)
        self.path = Path(path)
        self.size = os.path.getsize(path)
        self.setWindowTitle(f"Raw frames — {self.path.name}")
        form = QtWidgets.QFormLayout(self)
        form.addRow(QtWidgets.QLabel(f"{self.size:,} bytes"))

        def spin(lo, hi, value):
            s = QtWidgets.QSpinBox()
            s.setRange(lo, hi)
            s.setValue(value)
            s.valueChanged.connect(lambda *_: self._check())
            return s

        self.det_rows, self.det_cols = spin(1, 16384, 128), spin(1, 16384, 128)
        self.dtype = QtWidgets.QComboBox()
        self.dtype.addItems(DTYPES)
        self.dtype.currentTextChanged.connect(lambda *_: self._check())
        self.offset = spin(0, 2**31 - 1, 0)
        self.gap = spin(0, 2**31 - 1, 1024)
        self.scan_rows, self.scan_cols = spin(1, 1_000_000, 1), spin(1, 1_000_000, 1)
        empad = QtWidgets.QPushButton("EMPAD preset")
        empad.clicked.connect(lambda *_: self._empad())
        det = QtWidgets.QHBoxLayout()
        det.addWidget(self.det_rows)
        det.addWidget(QtWidgets.QLabel("×"))
        det.addWidget(self.det_cols)
        scan = QtWidgets.QHBoxLayout()
        scan.addWidget(self.scan_rows)
        scan.addWidget(QtWidgets.QLabel("×"))
        scan.addWidget(self.scan_cols)
        form.addRow("Detector rows × cols", det)
        form.addRow("Data type", self.dtype)
        form.addRow("Header bytes", self.offset)
        form.addRow("Gap after each frame (bytes)", self.gap)
        form.addRow("", empad)
        form.addRow("Scan rows × cols", scan)
        self.status = QtWidgets.QLabel("")
        self.status.setWordWrap(True)
        form.addRow(self.status)
        self.buttons = QtWidgets.QDialogButtonBox(
            QtWidgets.QDialogButtonBox.StandardButton.Ok
            | QtWidgets.QDialogButtonBox.StandardButton.Cancel)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        form.addRow(self.buttons)
        self._suggest_scan()

    def _empad(self) -> None:
        self.det_rows.setValue(128)
        self.det_cols.setValue(128)
        self.dtype.setCurrentText("float32")
        self.gap.setValue(1024)
        self._suggest_scan()

    def n_frames(self) -> tuple[int, int]:
        frame = self.det_rows.value() * self.det_cols.value() * \
            np.dtype(self.dtype.currentText()).itemsize + self.gap.value()
        return divmod(self.size - self.offset.value(), frame)

    def _suggest_scan(self) -> None:
        n, _ = self.n_frames()
        shape = scan_shape_from_name(self.path.name)
        if shape is None or shape[0] * shape[1] != n:
            shape = default_scan_shape(max(n, 1))
        self.scan_rows.setValue(shape[0])
        self.scan_cols.setValue(shape[1])
        self._check()

    def _check(self) -> bool:
        n, rest = self.n_frames()
        scan = self.scan_rows.value() * self.scan_cols.value()
        problems = []
        if rest:
            problems.append(f"{rest} bytes left over after {n} frames")
        if scan != n:
            problems.append(f"scan {scan} positions ≠ {n} frames")
        self.status.setText("; ".join(problems) or f"{n} frames — OK")
        ok = not problems and n > 0
        self.buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).setEnabled(ok)
        return ok

    def options(self) -> dict:
        return {"det_shape": (self.det_rows.value(), self.det_cols.value()),
                "dtype": self.dtype.currentText(), "offset": self.offset.value(),
                "gap": self.gap.value(),
                "scan_shape": (self.scan_rows.value(), self.scan_cols.value())}
