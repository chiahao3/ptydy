"""A slider and a spin box over the slices of a stack, with a note on the slice (e.g. its
depth), as the fast-acbf dashboard's *Slice* row (used by the result inspector)."""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

SLIDER_WIDTH = 240
"""The fast-acbf dashboard's slice slider width."""


class SliceSlider(QtWidgets.QWidget):
    """``slider | spin | note``; :attr:`moved` is emitted when the user picks a slice."""

    moved = QtCore.Signal(int)

    def __init__(self, tip: str = "", parent=None):
        super().__init__(parent)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider.setFixedWidth(SLIDER_WIDTH)
        self.slider.setPageStep(1)
        self.spin = QtWidgets.QSpinBox()
        self.spin.setKeyboardTracking(False)
        for w in (self.slider, self.spin):
            w.setToolTip(tip)
            w.valueChanged.connect(self._picked)
        self.label = QtWidgets.QLabel("")
        self.label.setObjectName("paneInfo")
        lay.addWidget(self.slider)
        lay.addWidget(self.spin)
        lay.addWidget(self.label)

    def set_count(self, n: int) -> None:
        """Slices ``0 .. n - 1`` (no signal)."""
        for w in (self.slider, self.spin):
            w.blockSignals(True)
            w.setRange(0, max(int(n) - 1, 0))
            w.blockSignals(False)

    def set_value(self, z: int) -> None:
        """Show slice ``z`` (no signal)."""
        for w in (self.slider, self.spin):
            if w.value() != z:
                w.blockSignals(True)
                w.setValue(int(z))
                w.blockSignals(False)

    def value(self) -> int:
        return int(self.slider.value())

    def _picked(self, z: int) -> None:
        self.set_value(z)
        self.moved.emit(int(z))
