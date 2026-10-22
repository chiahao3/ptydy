"""Draggable selections on an image pane: the virtual detector and the scan-position selector.

A :class:`Selector` owns the pyqtgraph items of one selection and converts them to a
:class:`~ptydy.core.detectors.DetectorInfo` in array coordinates. With pyqtgraph's
row-major images, pixel ``(row, col)`` covers ``x ∈ [col, col+1], y ∈ [row, row+1]`` in
view coordinates, so a pixel centre sits at ``(col + 0.5, row + 0.5)``.

``changed`` fires while dragging (only for cheap selections: a point, or any selection
when ``live`` is on); ``finished`` fires when a drag ends.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore

from ...core import detectors as det
from ...core.detectors import DetectorMode, DetectorShape
from . import destroy_item


class Selector(QtCore.QObject):
    changed = QtCore.Signal()
    finished = QtCore.Signal()

    def __init__(self, view: pg.ViewBox, shapes: tuple[DetectorShape, ...],
                 color: str = "#f0a020", parent=None):
        super().__init__(parent)
        self.view = view
        self.shapes = shapes
        self.shape = shapes[0]
        self.mode = DetectorMode.INTEGRATING
        self.color = color
        self.live = False
        """Emit ``changed`` while dragging area selections too (for small datasets)."""
        self.image_shape: tuple[int, int] = (1, 1)
        self._items: list = []
        self._point: pg.TargetItem | None = None
        self._roi: pg.ROI | None = None
        self._inner: pg.CircleROI | None = None
        self._syncing = False

    # ------------------------------------------------------------------ pens
    def _pens(self) -> dict:
        return {"pen": pg.mkPen(self.color, width=2),
                "hoverPen": pg.mkPen("#ffffff", width=2),
                "handlePen": pg.mkPen(self.color, width=2),
                "handleHoverPen": pg.mkPen("#ffffff", width=2)}

    def set_color(self, color: str) -> None:
        self.color = color
        info = self.info() if self._items else None
        if info is not None:
            self.set_shape(self.shape, keep=info)

    # ------------------------------------------------------------------ geometry
    def set_image_shape(self, shape: tuple[int, int], reset: bool = False) -> None:
        """Adopt a new image size; ``reset`` recentres the selection."""
        changed = tuple(shape) != self.image_shape
        self.image_shape = (int(shape[0]), int(shape[1]))
        if reset or changed:
            self._remove()  # else set_shape keeps the old centre (off a smaller image)
        if reset or changed or not self._items:
            self.set_shape(self.shape)

    def default_geometry(self, shape: DetectorShape) -> det.DetectorInfo:
        nr, nc = self.image_shape
        r, c = (nr - 1) / 2, (nc - 1) / 2
        size = max(1.0, min(nr, nc) / 10)
        match shape:
            case DetectorShape.POINT:
                return det.point(r, c, self.mode)
            case DetectorShape.RECTANGLE:
                h = max(1, int(round(size)))
                return det.rectangle(int(r) - h // 2, int(r) - h // 2 + h,
                                     int(c) - h // 2, int(c) - h // 2 + h, self.mode)
            case DetectorShape.CIRCLE:
                return det.circle(r, c, size, self.mode)
            case DetectorShape.ANNULUS:
                return det.annulus(r, c, size, 2 * size, self.mode)
        raise ValueError(shape)

    def set_shape(self, shape: DetectorShape, keep: det.DetectorInfo | None = None) -> None:
        """Switch to ``shape``, centred where the previous selection was (if any)."""
        if shape not in self.shapes:
            raise ValueError(f"{shape} not available here")
        old = keep or (self.info() if self._items else None)
        self._remove()
        self.shape = shape
        g = self.default_geometry(shape)
        if old is not None:
            center = _center(old)
            g = _moved_to(g, center)
            if shape in (DetectorShape.CIRCLE, DetectorShape.ANNULUS) and \
                    old["shape"] in (DetectorShape.CIRCLE, DetectorShape.ANNULUS):
                og = old["geometry"]
                radius = og.get("R", og.get("R_outer"))
                if shape is DetectorShape.CIRCLE:
                    g["geometry"]["R"] = radius
                else:
                    g["geometry"]["R_outer"] = radius
                    g["geometry"]["R_inner"] = og.get("R_inner", radius / 2)
        self._build(g)
        self.finished.emit()

    def set_geometry(self, info: det.DetectorInfo) -> None:
        """Place the selection exactly (shape taken from ``info``)."""
        self._remove()
        self.shape = info["shape"]
        self._build(info)
        self.finished.emit()

    def _build(self, info: det.DetectorInfo) -> None:
        g = info["geometry"]
        pens = self._pens()
        match info["shape"]:
            case DetectorShape.POINT:
                item = pg.TargetItem(pos=(g["col"] + 0.5, g["row"] + 0.5), size=14,
                                     symbol="crosshair", pen=pens["pen"],
                                     hoverPen=pens["hoverPen"], movable=True)
                item.sigPositionChanged.connect(lambda *_: self._point_moved())
                item.sigPositionChangeFinished.connect(lambda *_: self._point_released())
                self._point = item
                self._add(item)
            case DetectorShape.RECTANGLE:
                roi = pg.RectROI((g["col0"], g["row0"]), (g["col1"] - g["col0"],
                                                         g["row1"] - g["row0"]),
                                 snapSize=1, translateSnap=True, scaleSnap=True, **pens)
                self._roi = roi
                self._connect_roi(roi)
                self._add(roi)
            case DetectorShape.CIRCLE:
                roi = pg.CircleROI(*_circle_rect(g["row"], g["col"], g["R"]), **pens)
                self._roi = roi
                self._connect_roi(roi)
                self._add(roi)
            case DetectorShape.ANNULUS:
                outer = pg.CircleROI(*_circle_rect(g["row"], g["col"], g["R_outer"]), **pens)
                inner = pg.CircleROI(*_circle_rect(g["row"], g["col"], g["R_inner"]),
                                     movable=False, **pens)
                self._roi, self._inner = outer, inner
                outer.sigRegionChanged.connect(lambda *_: self._sync_inner())
                inner.sigRegionChanged.connect(lambda *_: self._sync_inner())
                self._connect_roi(outer)
                self._connect_roi(inner)
                self._add(outer)
                self._add(inner)

    def _connect_roi(self, roi: pg.ROI) -> None:
        roi.sigRegionChanged.connect(lambda *_: self.live and self.changed.emit())
        roi.sigRegionChangeFinished.connect(lambda *_: self.finished.emit())

    def _add(self, item) -> None:
        self.view.addItem(item)
        self._items.append(item)

    def _remove(self) -> None:
        for item in self._items:
            self.view.removeItem(item)
            destroy_item(item)  # not left to the garbage collector (a segfault)
        self._items = []
        self._point = self._roi = self._inner = None

    def _sync_inner(self) -> None:
        """Keep the annulus' inner circle concentric with (and inside) the outer one."""
        if self._syncing or self._roi is None or self._inner is None:
            return
        self._syncing = True
        try:
            cx, cy, r_out = _roi_circle(self._roi)
            _, _, r_in = _roi_circle(self._inner)
            r_in = min(r_in, 0.98 * r_out)
            x, y = cx - r_in, cy - r_in
            self._inner.setPos((x, y), update=False, finish=False)
            self._inner.setSize((2 * r_in, 2 * r_in), update=True, finish=False)
        finally:
            self._syncing = False

    def _point_moved(self) -> None:
        # snap to pixel centres so the readout and the selection agree
        p = self._point.pos()
        snapped = (np.floor(p.x()) + 0.5, np.floor(p.y()) + 0.5)
        if (p.x(), p.y()) != snapped:
            self._point.setPos(snapped)
            return
        self.changed.emit()

    def _point_released(self) -> None:
        self.finished.emit()

    # ------------------------------------------------------------------ reading
    def info(self) -> det.DetectorInfo:
        nr, nc = self.image_shape
        match self.shape:
            case DetectorShape.POINT:
                p = self._point.pos()
                return det.point(np.clip(np.floor(p.y()), 0, nr - 1),
                                 np.clip(np.floor(p.x()), 0, nc - 1), self.mode)
            case DetectorShape.RECTANGLE:
                x, y = self._roi.pos()
                w, h = self._roi.size()
                r0, c0 = int(round(y)), int(round(x))
                return det.rectangle(r0, r0 + max(1, int(round(h))), c0,
                                     c0 + max(1, int(round(w))), self.mode)
            case DetectorShape.CIRCLE:
                cx, cy, r = _roi_circle(self._roi)
                return det.circle(cy - 0.5, cx - 0.5, r, self.mode)
            case DetectorShape.ANNULUS:
                cx, cy, r_out = _roi_circle(self._roi)
                _, _, r_in = _roi_circle(self._inner)
                return det.annulus(cy - 0.5, cx - 0.5, r_in, r_out, self.mode)
        raise ValueError(self.shape)

    def nudge(self, drow: float, dcol: float) -> None:
        """Move the selection by whole pixels (keyboard control)."""
        if self._point is not None:
            p = self._point.pos()
            self._point.setPos((p.x() + dcol, p.y() + drow))
            self.finished.emit()
        elif self._roi is not None:
            x, y = self._roi.pos()
            self._roi.setPos((x + dcol, y + drow))  # finish=True emits finished


def _circle_rect(row: float, col: float, radius: float) -> tuple[tuple, tuple]:
    """pos/size of a ``CircleROI`` centred on pixel ``(row, col)``."""
    cx, cy = col + 0.5, row + 0.5
    return (cx - radius, cy - radius), (2 * radius, 2 * radius)


def _roi_circle(roi: pg.ROI) -> tuple[float, float, float]:
    x, y = roi.pos()
    w, h = roi.size()
    return x + w / 2, y + h / 2, (w + h) / 4


def _center(info: det.DetectorInfo) -> tuple[float, float]:
    g = info["geometry"]
    if info["shape"] is DetectorShape.RECTANGLE:
        return ((g["row0"] + g["row1"] - 1) / 2, (g["col0"] + g["col1"] - 1) / 2)
    return float(g["row"]), float(g["col"])


def _moved_to(info: det.DetectorInfo, center: tuple[float, float]) -> det.DetectorInfo:
    g = dict(info["geometry"])
    r, c = center
    if info["shape"] is DetectorShape.POINT:
        g.update(row=int(round(r)), col=int(round(c)))
    elif info["shape"] is DetectorShape.RECTANGLE:
        h, w = g["row1"] - g["row0"], g["col1"] - g["col0"]
        r0, c0 = int(round(r - (h - 1) / 2)), int(round(c - (w - 1) / 2))
        g.update(row0=r0, row1=r0 + h, col0=c0, col1=c0 + w)
    else:
        g.update(row=r, col=c, y=r, x=c)
    out = det.DetectorInfo(info)
    out["geometry"] = g
    return out
