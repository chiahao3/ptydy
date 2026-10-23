"""The positions tab: the shape of the reconstructed scan pattern.

The refined probe centres as dots, optionally over the object phase (the full canvas, so
they line up), rows down. As PtyRAD's scan-position figure, a red arrow runs from the
first position to the 10th (the fast-scan direction); it comes and goes with the dots.
Alone, the dots are coloured by their place in the scan (dark to bright, first to
last); with the reference positions they take PtyRAD's colours (initial C0, optimised
C1), and the reference is always C0.
Like the fast-acbf shift arrows, a dense scan is thinned to every k-th row and column of
the raster (at most *Max* dots) so its shape stays readable. The reference positions
(initial positions for v2, the first saved model's for v1) can be drawn beside them.

The axes read in object pixels or Å. *Range* sets one view for the whole run: the
reference positions ± 10 px (PtyRAD's scan-position figure), or the object canvas; it is
kept while stepping through the iterations, so a drift or an affine distortion shows as a
change against a fixed frame. The footer gives the RMS / largest / mean displacement
from the reference and, for a run with affine position refinement, the affine it started
from and the refined one.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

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
REF_COLOR = "#1f77b4"
"""matplotlib's C0: PtyRAD's initial positions."""
OPT_COLOR = "#ff7f0e"
"""matplotlib's C1: PtyRAD's optimised positions (beside the initial ones)."""
ARROW_COLOR = "#e5383b"
ARROW_TO = 9
"""PtyRAD's scan arrow: from position 0 to position 9."""
ARROW_HEAD = 16
"""Head length in screen px: a head in object px (PtyRAD's 5 px) vanishes when the whole
scan is in view."""
RANGE_MARGIN = 10.0
"""PtyRAD's scan-position figure: the initial positions ± 10 px."""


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
        self.image = pg.ImageItem()
        self.image.setOpacity(0.85)
        self.plot.addItem(self.image)
        self.ref = pg.ScatterPlotItem(pen=None)
        self.dots = pg.ScatterPlotItem(pen=None)
        self.arrow = pg.PlotDataItem()
        self.arrow_head = pg.ArrowItem(headLen=ARROW_HEAD, tipAngle=36, tailLen=0,
                                       pen=pg.mkPen(None), brush=pg.mkBrush(ARROW_COLOR))
        for z, it in enumerate((self.ref, self.dots, self.arrow, self.arrow_head)):
            it.setZValue(z + 1)
            self.plot.addItem(it)
        self.arrow_ends: tuple[float, float, float, float] | None = None
        """``(x0, y0, x1, y1)`` of the scan arrow drawn, in object px."""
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
        self.show_dots.setToolTip("The reconstructed positions and the scan arrow (first to "
                                  "10th position)")
        self.show_ref = QtWidgets.QCheckBox("Reference")
        self.show_ref.setToolTip("Where the positions started: the initial positions (v2) or "
                                 "the first saved model's (v1)")
        self.over_object = QtWidgets.QCheckBox("Over the object phase")
        self.over_object.setChecked(True)
        for box in (self.show_dots, self.show_ref, self.over_object):
            box.toggled.connect(lambda *_: self._draw())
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
        self.units = "px"
        self.unit_buttons = Segmented([("px", "px"), ("Å", "A")],
                                      tips={"px": "Object pixels", "A": "Ångström"})
        self.unit_buttons.picked.connect(self.set_units)
        self.range_mode = "scan"
        self.range_buttons = Segmented(
            [("Scan", "scan"), ("Object", "object")],
            tips={"scan": "The reference positions ± 10 px, the same for every iteration "
                          "(PtyRAD's scan-position figure)",
                  "object": "The whole object canvas"})
        self.range_buttons.picked.connect(self.set_range)
        fl.addWidget(hbox(self.show_dots, self.show_ref, label("Max"), self.most, label("Size"),
                          self.size, 12, self.over_object, stretch=True))
        fl.addWidget(hbox(label("Axes"), self.unit_buttons, 12, label("Range"),
                          self.range_buttons, stretch=True))
        self.footer = footer
        lay.addWidget(footer)
        self.model: ReconModel | None = None
        self.ctx = Context()
        self.result: dict | None = None
        self.affine: dict | None = None
        self.grid: tuple[np.ndarray, np.ndarray] | None = None
        self._palette: list | None = None
        self._fitted = False
        self._shape = None
        """The object size last fitted: another run of the same size keeps the zoom."""
        self._sync()

    # ------------------------------------------------------------------ controls
    def set_units(self, units: str) -> None:
        self.units = units
        self._sync()
        self._draw()

    def set_range(self, mode: str) -> None:
        self.range_mode = mode
        self._sync()
        self._fit()

    def _sync(self) -> None:
        calibrated = self.model is not None and bool(self.model.dx)
        self.unit_buttons.set_item_enabled("A", calibrated)
        units = self.units if calibrated else "px"
        self.unit_buttons.set_current(units)
        self.range_buttons.set_current(self.range_mode)
        scale, unit = (self.model.dx, "Å") if units == "A" else (1.0, "object px")
        for side, axis in (("bottom", "x"), ("left", "y")):
            self.plot.getAxis(side).setScale(scale)
            self.plot.setLabel(side, f"{axis} ({unit})")

    def _fit(self) -> None:
        """The view of :attr:`range_mode`: the reference positions ± 10 px (the current
        ones if there is no reference), or the object canvas."""
        m, r = self.model, self.result
        if m is None or r is None or r["positions"] is None:
            return
        if self.range_mode == "object":
            ny, nx = m.object_shape[-2:]
            self.plot.setRange(xRange=(0, nx), yRange=(0, ny), padding=0)
            return
        ref = r["reference_positions"] if r["reference_positions"] is not None \
            else r["positions"]
        ref = ref.astype(np.float64)  # float32 limits overflow in the view box's checks
        lo, hi = ref.min(0) + 0.5 - RANGE_MARGIN, ref.max(0) + 0.5 + RANGE_MARGIN
        self.plot.setRange(xRange=(lo[1], hi[1]), yRange=(lo[0], hi[0]), padding=0)

    # ------------------------------------------------------------------ model
    def show_model(self, model: ReconModel, ctx: Context) -> None:
        refit = self._shape != model.object_shape
        self._shape = model.object_shape
        self.model, self.ctx = model, ctx
        self.result = views.position_stats(model, ctx.first)
        self.affine = views.position_affine(model)
        self.grid = views.scan_grid(model)
        if self.grid is not None and len(self.grid[0]) != len(self.result["positions"]):
            self.grid = None
        self._sync()
        self._draw()
        if refit or not self._fitted:
            self._fit()
            self._fitted = True

    @staticmethod
    def _brush(color: str):
        c = pg.mkColor(color)
        c.setAlpha(220)
        return pg.mkBrush(c)

    def _brushes(self, keep: np.ndarray) -> list:
        """Dark to bright from the first position to the last."""
        value = np.flatnonzero(keep) / max(len(keep) - 1, 1)
        # a few shared brushes: the scatter caches one sprite per brush (all 16k dots of a
        # 128 x 128 scan in ~40 ms instead of ~0.5 s)
        if self._palette is None:
            colors = colormap(DOT_CMAP).mapToQColor(np.linspace(*DOT_RANGE, DOT_LEVELS))
            for c in colors:
                c.setAlpha(220)
            self._palette = [pg.mkBrush(c) for c in colors]
        level = np.rint(value * (DOT_LEVELS - 1)).astype(int)
        return [self._palette[i] for i in level]

    def _draw_arrow(self, pos: np.ndarray) -> None:
        """PtyRAD's scan arrow, from position 0 to position 9 (or the last); the head is
        drawn in screen pixels at the tip."""
        (y0, x0), (y1, x1) = pos[0], pos[min(ARROW_TO, len(pos) - 1)]
        self.arrow_ends = (float(x0), float(y0), float(x1), float(y1))
        self.arrow.setData([x0, x1], [y0, y1], pen=pg.mkPen(ARROW_COLOR, width=3))
        # the head ignores the view's transform: its angle is on screen, where y points
        # down (rows down) and 0° points left, clockwise positive
        angle = float(np.degrees(np.arctan2(-(y1 - y0), -(x1 - x0))))
        self.arrow_head.setStyle(angle=angle)
        self.arrow_head.setPos(float(x1), float(y1))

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
        size = self.size.value()
        d = r["displacement"]
        with_ref = d is not None and self.show_ref.isChecked()
        brush = self._brush(OPT_COLOR) if with_ref else self._brushes(keep)
        self.dots.setData(shown[:, 1], shown[:, 0], brush=brush, size=size)
        self._draw_arrow(pos)
        for it in (self.dots, self.arrow, self.arrow_head):
            it.setVisible(self.show_dots.isChecked() and (it is self.dots or n > 1))
        if d is not None:
            ref = r["reference_positions"][keep] + 0.5
            self.ref.setData(ref[:, 1], ref[:, 0], brush=self._brush(REF_COLOR), size=size)
        else:
            self.ref.setData([], [])
        self.ref.setVisible(with_ref)
        if k == 1:
            drawn = f"all {n} positions drawn"
        elif self.grid is not None:
            drawn = f"{len(shown)} of {n} positions drawn (every {_ordinal(k)} row and column)"
        else:
            drawn = f"{len(shown)} of {n} positions drawn (every {_ordinal(k * k)})"
        dx, unit = (m.dx, "Å") if self.units == "A" and m.dx else (1.0, "px")
        if d is None:
            moved = ("no reference to compare with (v1 keeps no initial positions; open the "
                     "run's folder to compare with its first saved model)")
        else:
            mean = r["mean"]
            moved = (f"displacement from {r['reference']}: RMS {r['rms'] * dx:.3g} {unit}, "
                     f"largest {r['max'] * dx:.3g} {unit}, mean [y, x] = "
                     f"[{mean[0] * dx:.3g}, {mean[1] * dx:.3g}] {unit}")
        a = self.affine
        if a is not None:
            moved += (f" · affine {self._affine_text(a['initial'])} at the start, now "
                      f"{self._affine_text(a['current'])}")
        self.stats.setText(f"iter {m.niter} · {drawn} · {moved}")

    @staticmethod
    def _affine_text(p) -> str:
        scale, asym, rot, shear = p
        # fixed decimals: the fit leaves ~1e-12 where PtyRAD's value is exactly 0
        asym, rot, shear = (round(v, n) + 0.0 for v, n in ((asym, 4), (rot, 2), (shear, 2)))
        return (f"(scale {scale:.4f}, asymmetry {asym:.4f}, rotation {rot:.2f}°, "
                f"shear {shear:.2f}°)")

    def clear(self) -> None:
        self.model = None
        self.result = None
        self.affine = None
        self.grid = None
        self.arrow_ends = None
        for it in (self.ref, self.dots, self.arrow):
            it.setData([], [])
        self.arrow_head.hide()
        self.image.clear()
        self.stats.setText("")

    def set_controls_visible(self, on: bool) -> None:
        self.footer.setVisible(on)
