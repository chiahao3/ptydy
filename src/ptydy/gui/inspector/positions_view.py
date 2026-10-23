"""The positions tab: the shape of the reconstructed scan pattern.

The refined probe centres as dots, in object pixels, optionally over the object phase
(the full canvas, so they line up), rows down. Like the fast-acbf shift arrows, a dense
scan is thinned to every k-th row and column of the raster (at most *Max* dots) so its
shape stays readable. The dots are coloured by their fast-scan index (dark to bright
along each row: the fast-scan direction), by their place in the scan, or all alike.
The footer gives the RMS / largest / mean displacement in Å from the initial positions
(v2) or the first saved model (v1).
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ...recon import views
from ...recon.model import ReconModel
from .. import theme
from ..widgets.image_pane import Segmented, colormap
from .common import Context, View, hbox, label

MAX_DOTS = 1024
"""Dots drawn by default (a 128 x 128 scan: every 4th row and column)."""
DOT_CMAP = "viridis"
DOT_RANGE = (0.25, 1.0)
"""The part of the map used: its darkest purple vanishes over the object phase."""
DOT_LEVELS = 64

def _ordinal(k: int) -> str:
    return f"{k}{'st' if k == 1 else 'nd' if k == 2 else 'rd' if k == 3 else 'th'}"


class PositionsView(View):
    title = "Positions"

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.plot = pg.PlotWidget()
        self.plot.setAspectLocked(True)
        self.plot.invertY(True)
        self.plot.setMenuEnabled(False)
        self.plot.setLabel("bottom", "x (object px)")
        self.plot.setLabel("left", "y (object px)")
        self.image = pg.ImageItem()
        self.image.setOpacity(0.85)
        self.plot.addItem(self.image)
        self.dots = pg.ScatterPlotItem(pen=None)
        self.plot.addItem(self.dots)
        lay.addWidget(self.plot, 1)
        footer = QtWidgets.QWidget()
        footer.setObjectName("paneFooter")
        footer.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground, True)
        fl = QtWidgets.QVBoxLayout(footer)
        fl.setContentsMargins(8, 4, 8, 6)
        self.stats = label("", "paneStats")
        self.stats.setWordWrap(True)
        fl.addWidget(self.stats)
        self.show_dots = QtWidgets.QCheckBox("Positions")
        self.show_dots.setChecked(True)
        self.show_dots.toggled.connect(lambda *_: self._draw())
        self.over_object = QtWidgets.QCheckBox("Over the object phase")
        self.over_object.setChecked(True)
        self.over_object.toggled.connect(lambda *_: self._draw())
        self.most = QtWidgets.QSpinBox()
        self.most.setRange(4, 1_000_000)
        self.most.setSingleStep(256)
        self.most.setValue(MAX_DOTS)
        self.most.setToolTip("At most this many dots (every k-th row and column of the scan)")
        self.size = QtWidgets.QDoubleSpinBox()
        self.size.setRange(1.0, 30.0)
        self.size.setSingleStep(1.0)
        self.size.setValue(6.0)
        self.size.setSuffix(" px")
        self.size.setToolTip("Dot size on screen")
        for spin in (self.most, self.size):
            spin.valueChanged.connect(lambda *_: self._draw())
        self.color_buttons = Segmented(
            [("Fast scan", "fast"), ("Scan order", "order"), ("One colour", "plain")],
            tips={"fast": "Dark to bright along each row of the scan (the fast-scan "
                          "direction)",
                  "order": "Dark to bright from the first position to the last"})
        self.color_buttons.picked.connect(self.set_color)
        self.color_by = "fast"
        self.color_buttons.set_current(self.color_by)
        fl.addWidget(hbox(self.show_dots, label("Max"), self.most, label("Size"), self.size,
                          12, label("Colour"), self.color_buttons, 12, self.over_object,
                          stretch=True))
        self.footer = footer
        lay.addWidget(footer)
        self.model: ReconModel | None = None
        self.ctx = Context()
        self.result: dict | None = None
        self.grid: tuple[np.ndarray, np.ndarray] | None = None
        self._palette: list | None = None
        self._fitted = False
        self._shape = None
        """The object size last fitted: another run of the same size keeps the zoom."""

    def set_color(self, how: str) -> None:
        self.color_by = how
        self.color_buttons.set_current(how)
        self._draw()

    def show_model(self, model: ReconModel, ctx: Context) -> None:
        refit = self._shape != model.object_shape
        self._shape = model.object_shape
        self.model, self.ctx = model, ctx
        self.result = views.position_stats(model, ctx.first)
        self.grid = views.scan_grid(model)
        if self.grid is not None and len(self.grid[0]) != len(self.result["positions"]):
            self.grid = None
        self._draw()
        if refit or not self._fitted:
            self.plot.autoRange()
            self._fitted = True

    def _brushes(self, keep: np.ndarray) -> list | QtGui.QBrush:
        t = theme.current()
        n = len(keep)
        if self.color_by == "plain":
            accent = pg.mkColor(t.accent)
            accent.setAlpha(200)
            return pg.mkBrush(accent)
        if self.color_by == "fast" and self.grid is not None:
            fast = self.grid[1]
            value = fast[keep] / max(int(fast.max()), 1)
        else:  # the scan order (also the fast scan when the raster is unknown)
            value = np.flatnonzero(keep) / max(n - 1, 1)
        # a few shared brushes: the scatter caches one sprite per brush (all 16k dots of a
        # 128 x 128 scan in ~40 ms instead of ~0.5 s)
        if self._palette is None:
            colors = colormap(DOT_CMAP).mapToQColor(np.linspace(*DOT_RANGE, DOT_LEVELS))
            for c in colors:
                c.setAlpha(220)
            self._palette = [pg.mkBrush(c) for c in colors]
        level = np.rint(value * (DOT_LEVELS - 1)).astype(int)
        return [self._palette[i] for i in level]

    def _draw(self) -> None:
        m, r = self.model, self.result
        if m is None or r is None or r["positions"] is None:
            return
        t = theme.current()
        self.plot.setBackground(t.plot_bg)
        if self.over_object.isChecked():
            img = m.obj_phase[:, :, :, :].sum(1)
            img = (img * m.occupancies()[:, None, None]).sum(0)
            lo, hi = np.percentile(img, (0.5, 99.5))
            self.image.setImage(img, levels=(lo, hi))
            self.image.show()
        else:
            self.image.hide()
        # pixel (row, col) covers [col, col + 1] x [row, row + 1]: centres at + 0.5
        pos = r["positions"] + 0.5
        n = len(pos)
        keep, k = views.sample_positions(n, self.grid, self.most.value())
        shown = pos[keep]
        self.dots.setData(shown[:, 1], shown[:, 0], brush=self._brushes(keep),
                          size=self.size.value())
        self.dots.setVisible(self.show_dots.isChecked())
        if k == 1:
            drawn = f"all {n} positions drawn"
        elif self.grid is not None:
            drawn = f"{len(shown)} of {n} positions drawn (every {_ordinal(k)} row and column)"
        else:
            drawn = f"{len(shown)} of {n} positions drawn (every {_ordinal(k * k)})"
        dx = m.dx or 1.0
        unit = "Å" if m.dx else "px"
        d = r["displacement"]
        if d is None:
            moved = ("no reference to compare with (v1 keeps no initial positions; open the "
                     "run's folder to compare with its first saved model)")
        else:
            mean = r["mean"]
            moved = (f"displacement from {r['reference']}: RMS {r['rms'] * dx:.3g} {unit}, "
                     f"largest {r['max'] * dx:.3g} {unit}, mean [y, x] = "
                     f"[{mean[0] * dx:.3g}, {mean[1] * dx:.3g}] {unit}")
        self.stats.setText(f"iter {m.niter} · {drawn} · {moved}")

    def clear(self) -> None:
        self.model = None
        self.result = None
        self.grid = None
        self.dots.setData([], [])
        self.image.clear()
        self.stats.setText("")

    def set_controls_visible(self, on: bool) -> None:
        self.footer.setVisible(on)
