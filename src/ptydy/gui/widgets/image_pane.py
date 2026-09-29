"""One image view of the 4D browser: title, image with histogram, scale bar, scaling.

The pane keeps the *unscaled* image it was given (``raw``); scaling (linear / log /
square root) and display levels only change what is drawn. Autoscale sets the levels at
the chosen percentiles on every update while ``autoscale`` is on; turning it off keeps
the levels the user set in the histogram.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ...core.imaging import Scaling, complex_to_rgb, image_stats, percentile_levels, scale
from .. import theme

NICE_STEPS = (1, 2, 5)


def nice_length(target: float) -> float:
    """The largest 1/2/5 × 10^n not above ``target`` (> 0)."""
    if target <= 0 or not np.isfinite(target):
        return 1.0
    exp = np.floor(np.log10(target))
    for step in reversed(NICE_STEPS):
        v = step * 10**exp
        if v <= target:
            return float(v)
    return float(10**exp)


def format_units(units: str) -> str:
    """ASCII calibration units as display text (``A^-1`` -> ``Å⁻¹``)."""
    table = {"A": "Å", "A^-1": "Å⁻¹", "nm^-1": "nm⁻¹", "um": "µm", "pixels": "px"}
    return table.get(units, units.replace("^-1", "⁻¹").replace("A", "Å"))


class ImagePane(QtWidgets.QWidget):
    """Image view with a title bar, histogram, scale bar and cursor readout."""

    cursorMoved = QtCore.Signal(str)
    """Human-readable ``(row, col) = value`` under the mouse, or ``""`` outside."""

    def __init__(self, title: str, parent=None, histogram: bool = True):
        super().__init__(parent)
        self.setObjectName("imagePane")
        self.raw: np.ndarray | None = None
        self.scaling = Scaling.LINEAR
        self.percentiles = (0.1, 99.9)
        self.autoscale = True
        self.pixel_size = 1.0
        self.units = "pixels"

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        head = QtWidgets.QWidget()
        head.setObjectName("paneHeader")
        hl = QtWidgets.QHBoxLayout(head)
        hl.setContentsMargins(8, 3, 8, 3)
        self.title = QtWidgets.QLabel(title)
        self.title.setObjectName("paneTitle")
        self.info = QtWidgets.QLabel("")
        self.info.setObjectName("paneInfo")
        self.info.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight
                               | QtCore.Qt.AlignmentFlag.AlignVCenter)
        hl.addWidget(self.title)
        hl.addStretch(1)
        hl.addWidget(self.info)
        lay.addWidget(head)

        self.view = pg.ImageView()
        self.view.ui.roiBtn.hide()
        self.view.ui.menuBtn.hide()
        if not histogram:
            self.view.ui.histogram.hide()
        self.vb: pg.ViewBox = self.view.getView()
        self.vb.setAspectLocked(True)
        self.vb.invertY(True)
        self.image_item: pg.ImageItem = self.view.getImageItem()
        self.scale_bar = pg.ScaleBar(size=10, suffix="")
        self.scale_bar.setParentItem(self.vb)
        self.scale_bar.anchor((1, 1), (1, 1), offset=(-16, -16))
        self.scale_bar.hide()
        self.vb.sigRangeChanged.connect(lambda *_: self._update_scale_bar())
        self.view.scene.sigMouseMoved.connect(self._mouse_moved)
        # levels edited in the histogram turn autoscale off (it would overwrite them)
        self.view.ui.histogram.item.sigLevelChangeFinished.connect(self._levels_edited)
        self._setting_levels = False
        lay.addWidget(self.view, 1)
        self.restyle()

    # ------------------------------------------------------------------ image
    def set_image(self, raw: np.ndarray | None, reset: bool = False,
                  pixel_size: float | None = None, units: str | None = None,
                  title: str | None = None) -> None:
        if title is not None:
            self.title.setText(title)
        if pixel_size is not None:
            self.pixel_size = float(pixel_size)
        if units is not None:
            self.units = str(units)
        self.raw = None if raw is None else np.asarray(raw)
        self.render(reset=reset)

    def clear(self) -> None:
        self.raw = None
        self.image_item.clear()
        self.scale_bar.hide()

    def render(self, reset: bool = False) -> None:
        if self.raw is None:
            return
        raw = self.raw
        self._setting_levels = True
        try:
            if np.iscomplexobj(raw):
                rgb = complex_to_rgb(raw, *self.percentiles)
                self.view.setImage(rgb, autoLevels=False, levels=(0, 1), autoRange=reset,
                                   autoHistogramRange=False)
            else:
                shown = scale(raw, self.scaling)
                levels = None
                if reset or self.autoscale:
                    levels = percentile_levels(shown, *self.percentiles)
                self.view.setImage(shown, autoLevels=False, levels=levels, autoRange=reset,
                                   autoHistogramRange=reset or self.autoscale)
        finally:
            self._setting_levels = False
        self._update_scale_bar()

    def displayed(self) -> np.ndarray | None:
        """The image as drawn (scaled and clipped to the levels), for PNG export."""
        if self.raw is None:
            return None
        if np.iscomplexobj(self.raw):
            return complex_to_rgb(self.raw, *self.percentiles)
        shown = scale(self.raw, self.scaling)
        lo, hi = self.image_item.getLevels() if self.image_item.levels is not None \
            else percentile_levels(shown, *self.percentiles)
        return np.clip((shown - lo) / (hi - lo or 1.0), 0, 1)

    def stats(self) -> dict[str, float]:
        return image_stats(self.raw) if self.raw is not None else {}

    # ------------------------------------------------------------------ display settings
    def set_scaling(self, mode: Scaling) -> None:
        self.scaling = mode
        self.render(reset=False)
        if self.raw is not None and not self.autoscale:  # new value range: rescale once
            self.autoscale_once()

    def set_percentiles(self, low: float, high: float) -> None:
        self.percentiles = (float(low), float(high))
        self.autoscale_once()

    def set_autoscale(self, on: bool) -> None:
        self.autoscale = bool(on)
        if on:
            self.render()

    def autoscale_once(self) -> None:
        if self.raw is None or np.iscomplexobj(self.raw):
            return
        self._setting_levels = True
        try:
            self.image_item.setLevels(percentile_levels(scale(self.raw, self.scaling),
                                                        *self.percentiles))
        finally:
            self._setting_levels = False

    def _levels_edited(self, *_):
        if not self._setting_levels:
            self.autoscale = False

    # ------------------------------------------------------------------ scale bar
    def _update_scale_bar(self) -> None:
        if self.raw is None or self.units == "pixels" or self.pixel_size <= 0:
            self.scale_bar.hide()
            return
        (x0, x1), _ = self.vb.viewRange()
        width_px = max(x1 - x0, 1.0)
        length = nice_length(0.25 * width_px * self.pixel_size)
        self.scale_bar.size = length / self.pixel_size
        self.scale_bar.text.setText(f"{length:g} {format_units(self.units)}")
        self.scale_bar.show()
        self.scale_bar.updateBar()

    # ------------------------------------------------------------------ cursor
    def _mouse_moved(self, pos) -> None:
        if self.raw is None or not self.vb.sceneBoundingRect().contains(pos):
            self.cursorMoved.emit("")
            return
        p = self.vb.mapSceneToView(pos)
        col, row = int(np.floor(p.x())), int(np.floor(p.y()))
        if 0 <= row < self.raw.shape[0] and 0 <= col < self.raw.shape[1]:
            v = self.raw[row, col]
            text = (f"{abs(v):.4g}∠{np.degrees(np.angle(v)):.0f}°" if np.iscomplexobj(v)
                    else f"{float(v):.5g}")
            self.cursorMoved.emit(f"{self.title.text()} [{row}, {col}] = {text}")
        else:
            self.cursorMoved.emit("")

    def restyle(self) -> None:
        t = theme.current()
        self.view.setStyleSheet("")
        self.view.ui.graphicsView.setBackground(t.image_bg)
        self.view.ui.histogram.setBackground(t.image_bg)
