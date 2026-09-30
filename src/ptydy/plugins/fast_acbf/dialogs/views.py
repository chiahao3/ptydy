"""Views of the fast-acbf dashboard that the viewer's image pane does not cover.

- :class:`QuiverView`: the image shift of each bright-field pixel's vBF image, drawn at
  that pixel on the detector grid (same grid, orientation and origin as the χ and
  probe-in-k-space images: x = column, y = row, row 0 at the top)
- :class:`OrthoView`: a depth stack as three sections through a point: the xy slice,
  the xz section under it and the yz section beside it, with crosshairs to move the point
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ptydy.core.imaging import fill_mask, percentile_levels
from ptydy.gui import theme
from ptydy.gui.widgets.image_pane import colormap

MAX_ARROWS = 400


def stack_levels(stack: np.ndarray, low: float = 0.5, high: float = 99.5) -> tuple[float, float]:
    """One display range for every slice of a stack: the median over the slices of each
    slice's percentile range, over its data pixels (:func:`fill_mask`).

    Robust to a few degenerate slices, e.g. a tcBF slice at C10 ≈ 0 with zero-insert
    upscaling, where no shifts fill the inserted pixels and most of the slice is zero.
    """
    ranges = []
    for s in np.asarray(stack):
        valid = fill_mask(s)
        ranges.append(percentile_levels(s if valid is None else s[valid], low, high))
    lo, hi = np.median(np.asarray(ranges), axis=0)
    return (float(lo), float(hi)) if hi > lo else percentile_levels(stack, low, high)


class QuiverView(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        self.title = QtWidgets.QLabel("vBF image shifts")
        self.title.setObjectName("paneTitle")
        lay.addWidget(self.title)
        self.plot = pg.PlotWidget()
        self.plot.setAspectLocked(True)
        self.plot.invertY(True)
        self.plot.setLabel("bottom", "detector column")
        self.plot.setLabel("left", "detector row")
        self.aperture = pg.ImageItem()
        self.aperture.setOpacity(0.35)
        self.plot.addItem(self.aperture)
        self.arrows = pg.PlotDataItem(connect="pairs", pen=pg.mkPen(theme.current().accent,
                                                                    width=1.5))
        self.bases = pg.ScatterPlotItem(size=3, pen=None,
                                        brush=pg.mkBrush(theme.current().accent))
        self.plot.addItem(self.arrows)
        self.plot.addItem(self.bases)
        lay.addWidget(self.plot, 1)
        self.caption = QtWidgets.QLabel("")
        self.caption.setObjectName("paneInfo")
        self.caption.setWordWrap(True)
        lay.addWidget(self.caption)
        self.segments: np.ndarray | None = None

    def set_data(self, rows, cols, shifts_yx, mask_shape, frame: str = "scan") -> None:
        """``shifts_yx[i]`` (Å) belongs to detector pixel ``(rows[i], cols[i])``."""
        rows, cols = np.asarray(rows), np.asarray(cols)
        s = np.asarray(shifts_yx, dtype=np.float64).reshape(-1, 2)
        if len(s) != len(rows) or len(s) == 0:
            self.clear()
            return
        # every k-th pixel on a regular grid keeps the field readable
        k = max(1, int(np.ceil(np.sqrt(len(s) / MAX_ARROWS))))
        keep = (rows % k == 0) & (cols % k == 0)
        r, c, sy, sx = rows[keep] + 0.5, cols[keep] + 0.5, s[keep, 0], s[keep, 1]
        longest = float(np.hypot(s[:, 0], s[:, 1]).max())
        scale = 0.9 * k / longest if longest > 0 else 0.0  # longest arrow = grid spacing
        seg = np.empty((2 * len(r), 2))
        seg[0::2] = np.column_stack([c, r])
        seg[1::2] = np.column_stack([c + scale * sx, r + scale * sy])
        self.segments = seg
        self.arrows.setData(seg[:, 0], seg[:, 1])
        self.bases.setData(c, r)
        mask = np.zeros(mask_shape, np.float32)
        mask[rows, cols] = 1.0
        self.aperture.setImage(mask, levels=(0, 1))
        per = "every bright-field pixel" if k == 1 else f"one arrow per {k} × {k} pixels"
        self.caption.setText(f"Longest arrow = {longest:.3g} Å ({frame} frame); {per}; "
                             f"length × {scale:.3g} px/Å")
        pad = 2 + k
        self.plot.setRange(xRange=(cols.min() - pad, cols.max() + 1 + pad),
                           yRange=(rows.min() - pad, rows.max() + 1 + pad), padding=0)

    def clear(self) -> None:
        self.segments = None
        self.arrows.setData([], [])
        self.bases.setData([], [])
        self.aperture.clear()
        self.caption.setText("")


class OrthoView(QtWidgets.QWidget):
    """xy slice with its xz (below) and yz (right) sections through a movable point."""

    z_changed = QtCore.Signal(int)

    def __init__(self, title: str = "", parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(2)
        self.title = QtWidgets.QLabel(title)
        self.title.setObjectName("paneTitle")
        lay.addWidget(self.title)
        self.view = pg.GraphicsLayoutWidget()
        self.view.setBackground(theme.current().image_bg)
        self.vb_xy = self.view.addViewBox(row=0, col=0)
        self.vb_yz = self.view.addViewBox(row=0, col=1)
        self.vb_xz = self.view.addViewBox(row=1, col=0)
        for vb in (self.vb_xy, self.vb_yz, self.vb_xz):
            vb.invertY(True)
            vb.setMenuEnabled(False)
        self.vb_xy.setAspectLocked(True)
        self.vb_xz.setXLink(self.vb_xy)
        self.vb_yz.setYLink(self.vb_xy)
        lay_ = self.view.ci.layout
        lay_.setColumnStretchFactor(0, 3)
        lay_.setColumnStretchFactor(1, 1)
        lay_.setRowStretchFactor(0, 3)
        lay_.setRowStretchFactor(1, 1)
        self.img_xy, self.img_xz, self.img_yz = pg.ImageItem(), pg.ImageItem(), pg.ImageItem()
        self.vb_xy.addItem(self.img_xy)
        self.vb_xz.addItem(self.img_xz)
        self.vb_yz.addItem(self.img_yz)
        pen = pg.mkPen(theme.current().accent, width=1)
        self.line_x = pg.InfiniteLine(angle=90, movable=True, pen=pen)
        self.line_y = pg.InfiniteLine(angle=0, movable=True, pen=pen)
        self.vb_xy.addItem(self.line_x)
        self.vb_xy.addItem(self.line_y)
        self.xz_x = pg.InfiniteLine(angle=90, pen=pen)
        self.xz_z = pg.InfiniteLine(angle=0, movable=True, pen=pen)
        self.yz_y = pg.InfiniteLine(angle=0, pen=pen)
        self.yz_z = pg.InfiniteLine(angle=90, movable=True, pen=pen)
        for vb, items in ((self.vb_xz, (self.xz_x, self.xz_z)),
                          (self.vb_yz, (self.yz_y, self.yz_z))):
            for it in items:
                vb.addItem(it)
        self.line_x.sigPositionChanged.connect(self._point_moved)
        self.line_y.sigPositionChanged.connect(self._point_moved)
        self.xz_z.sigPositionChangeFinished.connect(lambda: self._z_dragged(self.xz_z.value()))
        self.yz_z.sigPositionChangeFinished.connect(lambda: self._z_dragged(self.yz_z.value()))
        lay.addWidget(self.view, 1)
        self.caption = QtWidgets.QLabel("")
        self.caption.setObjectName("paneInfo")
        lay.addWidget(self.caption)
        self.stack: np.ndarray | None = None
        self.z = 0
        self.z_height = 1.0
        """Height of one slice in the sections, in xy pixels."""
        self.levels = (0.0, 1.0)

    def set_stack(self, stack: np.ndarray, step: float, pixel_size: float,
                  cmap: str = "gray") -> None:
        """``stack`` (Nz, Ny, Nx), real; slices ``step`` apart, pixels ``pixel_size``
        apart (same unit). Depth is drawn to scale unless that would make the sections
        thinner than a quarter or taller than the full image."""
        stack = np.asarray(stack, dtype=np.float32)
        nz, ny, nx = stack.shape
        first = self.stack is None or self.stack.shape != stack.shape
        self.stack = stack
        true_height = nz * step / pixel_size if pixel_size > 0 else nz
        shown = float(np.clip(true_height, 0.25 * max(ny, nx), 1.0 * max(ny, nx)))
        self.z_height = shown / nz
        to_scale = np.isclose(shown, true_height)
        self.levels = stack_levels(stack)
        lut = colormap(cmap).getLookupTable(0.0, 1.0, 256)
        for img in (self.img_xy, self.img_xz, self.img_yz):
            img.setLookupTable(lut)
        # the sections' rectangles go with each setImage (a rect set before the first
        # image is scaled against a 1-pixel image and ends up far too large)
        self.rect_xz = QtCore.QRectF(0, 0, nx, nz * self.z_height)
        self.rect_yz = QtCore.QRectF(0, 0, nz * self.z_height, ny)
        if first:
            self.line_x.setValue(nx / 2)
            self.line_y.setValue(ny / 2)
        self.caption.setText("depth to scale" if to_scale
                             else f"depth scaled ×{shown / true_height:.3g} to fit")
        self.set_z(min(self.z, nz - 1))
        self._point_moved()
        if first:
            self.vb_xy.autoRange(padding=0.02)
            self.vb_xz.setYRange(0, nz * self.z_height, padding=0.02)
            self.vb_yz.setXRange(0, nz * self.z_height, padding=0.02)

    def set_z(self, z: int) -> None:
        if self.stack is None:
            return
        self.z = int(np.clip(z, 0, len(self.stack) - 1))
        self.img_xy.setImage(self.stack[self.z], levels=self.levels, autoLevels=False)
        pos = (self.z + 0.5) * self.z_height
        for line in (self.xz_z, self.yz_z):
            line.blockSignals(True)
            line.setValue(pos)
            line.blockSignals(False)

    def point(self) -> tuple[int, int]:
        """The (y, x) pixel the sections go through."""
        ny, nx = self.stack.shape[1:]
        return (int(np.clip(np.floor(self.line_y.value()), 0, ny - 1)),
                int(np.clip(np.floor(self.line_x.value()), 0, nx - 1)))

    def _point_moved(self, *_) -> None:
        if self.stack is None:
            return
        y, x = self.point()
        self.img_xz.setImage(self.stack[:, y, :], levels=self.levels, autoLevels=False,
                             rect=self.rect_xz)
        self.img_yz.setImage(self.stack[:, :, x].T, levels=self.levels, autoLevels=False,
                             rect=self.rect_yz)
        self.xz_x.setValue(self.line_x.value())
        self.yz_y.setValue(self.line_y.value())

    def _z_dragged(self, pos: float) -> None:
        if self.stack is not None:
            z = int(np.clip(pos // self.z_height, 0, len(self.stack) - 1))
            self.set_z(z)
            self.z_changed.emit(z)

    def clear(self) -> None:
        self.stack = None
        for img in (self.img_xy, self.img_xz, self.img_yz):
            img.clear()
        self.caption.setText("")
