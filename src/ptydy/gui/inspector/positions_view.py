"""The positions tab: where the probe positions moved during the reconstruction.

Refined probe centres (dots) and their displacement from a reference (arrows, magnified):
v2 stores the initial positions; for v1 the reference is the first saved model. Drawn in
object pixels, optionally over the object phase (the full canvas, so they line up),
rows down. The footer gives the RMS / largest / mean displacement in Å.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ...recon import views
from ...recon.model import ReconModel
from .. import theme
from .common import Context, View, hbox, label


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
        self.ref = pg.ScatterPlotItem(size=3, pen=None)
        self.dots = pg.ScatterPlotItem(size=4, pen=None)
        self.arrows = pg.PlotDataItem(connect="pairs")
        for it in (self.ref, self.arrows, self.dots):
            self.plot.addItem(it)
        lay.addWidget(self.plot, 1)
        footer = QtWidgets.QWidget()
        footer.setObjectName("paneFooter")
        footer.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground, True)
        fl = QtWidgets.QVBoxLayout(footer)
        fl.setContentsMargins(8, 4, 8, 6)
        self.stats = label("", "paneStats")
        self.stats.setWordWrap(True)
        fl.addWidget(self.stats)
        self.scale = QtWidgets.QDoubleSpinBox()
        self.scale.setRange(0.1, 1000)
        self.scale.setValue(10.0)
        self.scale.setPrefix("× ")
        self.scale.setToolTip("Arrow magnification")
        self.scale.valueChanged.connect(lambda *_: self._draw())
        self.over_object = QtWidgets.QCheckBox("Over the object phase")
        self.over_object.setChecked(True)
        self.over_object.toggled.connect(lambda *_: self._draw())
        self.show_ref = QtWidgets.QCheckBox("Reference positions")
        self.show_ref.setChecked(True)
        self.show_ref.toggled.connect(lambda *_: self._draw())
        fl.addWidget(hbox(label("Arrows"), self.scale, 12, self.over_object, self.show_ref,
                          stretch=True))
        self.footer = footer
        lay.addWidget(footer)
        self.model: ReconModel | None = None
        self.ctx = Context()
        self.result: dict | None = None
        self._fitted = False
        self._shape = None
        """The object size last fitted: another run of the same size keeps the zoom."""

    def show_model(self, model: ReconModel, ctx: Context) -> None:
        refit = self._shape != model.object_shape
        self._shape = model.object_shape
        self.model, self.ctx = model, ctx
        self.result = views.position_stats(model, ctx.first)
        self._draw()
        if refit or not self._fitted:
            self.plot.autoRange()
            self._fitted = True

    def _draw(self) -> None:
        m, r = self.model, self.result
        if m is None or r is None or r["positions"] is None:
            return
        t = theme.current()
        self.plot.setBackground(t.plot_bg)
        # pixel (row, col) covers [col, col + 1] x [row, row + 1]: centres at + 0.5
        pos = r["positions"] + 0.5
        if self.over_object.isChecked():
            img = m.obj_phase[:, :, :, :].sum(1)
            img = (img * m.occupancies()[:, None, None]).sum(0)
            lo, hi = np.percentile(img, (0.5, 99.5))
            self.image.setImage(img, levels=(lo, hi))
            self.image.show()
        else:
            self.image.hide()
        n = len(pos)
        size = 5 if n < 2000 else 3 if n < 12000 else 2  # the object must show through
        accent = pg.mkColor(t.accent)
        accent.setAlpha(170)
        self.dots.setData(pos[:, 1], pos[:, 0], brush=pg.mkBrush(accent), size=size)
        d = r["displacement"]
        if d is not None and self.show_ref.isChecked():
            ref = r["reference_positions"] + 0.5
            muted = pg.mkColor(t.muted)
            muted.setAlpha(150)
            self.ref.setData(ref[:, 1], ref[:, 0], brush=pg.mkBrush(muted), size=size)
            self.ref.show()
            tips = ref + self.scale.value() * d
            seg = np.empty((2 * len(ref), 2))
            seg[0::2], seg[1::2] = ref, tips
            self.arrows.setData(seg[:, 1], seg[:, 0], pen=pg.mkPen(t.accent, width=1))
            self.arrows.show()
        else:
            self.ref.hide()
            self.arrows.hide()
        dx = m.dx or 1.0
        unit = "Å" if m.dx else "px"
        if d is None:
            text = (f"{len(pos)} reconstructed positions · no reference to compare with (v1 keeps no initial "
                    "positions; open the run's folder to compare with its first saved model)")
        else:
            mean = r["mean"]
            text = (f"{len(pos)} reconstructed positions · displacement from {r['reference']}: RMS "
                    f"{r['rms'] * dx:.3g} {unit}, largest {r['max'] * dx:.3g} {unit}, mean "
                    f"[y, x] = [{mean[0] * dx:.3g}, {mean[1] * dx:.3g}] {unit} · arrows "
                    f"× {self.scale.value():g}")
        self.stats.setText(f"iter {m.niter} · " + text)

    def clear(self) -> None:
        self.model = None
        self.result = None
        for it in (self.ref, self.dots, self.arrows):
            it.setData([], [])
        self.image.clear()
        self.stats.setText("")

    def set_controls_visible(self, on: bool) -> None:
        self.footer.setVisible(on)
