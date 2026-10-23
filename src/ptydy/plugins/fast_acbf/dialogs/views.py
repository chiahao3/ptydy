"""Views of the fast-acbf dashboard that the viewer's image pane does not cover.

- :class:`QuiverView`: a vector per bright-field pixel (the vBF image shifts, or ∇χ),
  drawn as an arrow at that pixel on the detector grid (same grid, orientation and origin
  as the χ and probe-in-k-space images: x = column, y = row, row 0 at the top), with a
  footer of controls for the arrow length, width and density
- :class:`OrthoView` (orthogonal sections of a depth stack) now lives in
  :mod:`ptydy.gui.widgets.ortho`, shared with the result inspector; it is re-exported here
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ptydy.core.imaging import stack_levels  # noqa: F401 (re-exported)
from ptydy.gui import theme
from ptydy.gui.widgets.image_pane import control_row
from ptydy.gui.widgets.ortho import HANDLE_SIZE, OrthoView  # noqa: F401 (re-exported)

MAX_ARROWS = 400


def _pane_label(text: str) -> QtWidgets.QLabel:
    lab = QtWidgets.QLabel(text)
    lab.setObjectName("paneLabel")
    return lab


def arrow_heads(bases: np.ndarray, tips: np.ndarray, head: float = 0.35,
                half_width: float = 0.7) -> tuple[np.ndarray, np.ndarray]:
    """Shaft ends and head triangles of arrows from ``bases`` to ``tips`` (``(n, 2)``,
    x / y). The head is ``head`` of the arrow long and ``half_width`` of its own length
    wide on each side; the shaft stops at the head so it does not poke through the tip.
    Returns ``(shaft_ends (n, 2), triangles (n, 3, 2))``."""
    v = tips - bases
    length = np.hypot(v[:, 0], v[:, 1])[:, None]
    u = np.divide(v, length, out=np.zeros_like(v), where=length > 0)
    normal = np.column_stack([-u[:, 1], u[:, 0]])
    h = head * length
    neck = tips - h * u
    tri = np.stack([tips, neck + half_width * h * normal, neck - half_width * h * normal], 1)
    return neck, tri


class QuiverView(QtWidgets.QWidget):
    """Arrows on the detector grid with a footer: a caption with the scale, then rows of
    controls (length ×, width in px, most arrows; :meth:`add_control` adds rows)."""

    def __init__(self, title: str = "vBF image shifts", parent=None):
        super().__init__(parent)
        self.setObjectName("imagePane")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        head = QtWidgets.QWidget()
        head.setObjectName("paneHeader")
        head.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground, True)
        hl = QtWidgets.QHBoxLayout(head)
        hl.setContentsMargins(8, 2, 4, 2)
        self.title = QtWidgets.QLabel(title)
        self.title.setObjectName("paneTitle")
        hl.addWidget(self.title)
        hl.addStretch(1)
        lay.addWidget(head)

        self.plot = pg.PlotWidget()
        self.plot.setAspectLocked(True)
        self.plot.invertY(True)
        self.plot.setMenuEnabled(False)
        self.plot.setLabel("bottom", "detector column")
        self.plot.setLabel("left", "detector row")
        self.aperture = pg.ImageItem()
        self.aperture.setOpacity(0.35)
        self.plot.addItem(self.aperture)
        accent = theme.current().accent
        self.arrows = pg.PlotDataItem(connect="pairs")
        self.heads = QtWidgets.QGraphicsPathItem()
        self.heads.setPen(QtGui.QPen(QtCore.Qt.PenStyle.NoPen))
        self.heads.setBrush(pg.mkBrush(accent))
        self.bases = pg.ScatterPlotItem(size=3, pen=None, brush=pg.mkBrush(accent))
        self.plot.addItem(self.arrows)
        self.plot.addItem(self.heads)
        self.plot.addItem(self.bases)
        lay.addWidget(self.plot, 1)

        self.footer = QtWidgets.QWidget()
        self.footer.setObjectName("paneFooter")
        self.footer.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground, True)
        fl = QtWidgets.QVBoxLayout(self.footer)
        fl.setContentsMargins(8, 4, 8, 6)
        fl.setSpacing(4)
        self.caption = QtWidgets.QLabel("")  # one line, as the panes' statistics
        self.caption.setObjectName("paneStats")
        self.caption.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,
                                   QtWidgets.QSizePolicy.Policy.Preferred)
        fl.addWidget(self.caption)
        self.control_rows = QtWidgets.QVBoxLayout()
        self.control_rows.setSpacing(5)
        self._rows: dict[QtWidgets.QWidget, QtWidgets.QWidget] = {}
        fl.addLayout(self.control_rows)
        fl.addStretch(1)
        lay.addWidget(self.footer)

        self.length_spin = QtWidgets.QDoubleSpinBox()
        self.length_spin.setRange(0.1, 20.0)
        self.length_spin.setSingleStep(0.25)
        self.length_spin.setValue(1.0)
        self.length_spin.setPrefix("× ")
        self.length_spin.setToolTip("Arrow length (× 1: the longest arrow spans one grid step)")
        self.width_spin = QtWidgets.QDoubleSpinBox()
        self.width_spin.setRange(0.5, 10.0)
        self.width_spin.setSingleStep(0.5)
        self.width_spin.setValue(2.5)
        self.width_spin.setSuffix(" px")
        self.width_spin.setToolTip("Width of the arrow shafts on screen")
        self.count_spin = QtWidgets.QSpinBox()
        self.count_spin.setRange(10, 20000)
        self.count_spin.setSingleStep(50)
        self.count_spin.setValue(MAX_ARROWS)
        self.count_spin.setToolTip("At most this many arrows (every k-th pixel on a grid)")
        for spin in (self.length_spin, self.width_spin, self.count_spin):
            spin.valueChanged.connect(lambda *_: self._draw())
        row = QtWidgets.QWidget()
        rl = QtWidgets.QHBoxLayout(row)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(6)
        for text, spin in (("Length", self.length_spin), ("Width", self.width_spin),
                           ("Max", self.count_spin)):
            rl.addWidget(_pane_label(text))
            rl.addWidget(spin)
        self.add_control(row, "Arrows")

        self.segments: np.ndarray | None = None
        """Base and tip of each arrow drawn, ``(2 n, 2)`` as x / y."""
        self._data: dict | None = None

    def add_control(self, widget: QtWidgets.QWidget, label: str = "") -> QtWidgets.QWidget:
        row = control_row(widget, label)
        self._rows[widget] = row
        self.control_rows.addWidget(row)
        return widget

    def set_control_visible(self, widget: QtWidgets.QWidget, on: bool) -> None:
        self._rows[widget].setVisible(on)

    def control_row_widgets(self) -> list[QtWidgets.QWidget]:
        return list(self._rows.values())

    def set_controls_visible(self, on: bool) -> None:
        self.footer.setVisible(on)

    def set_data(self, rows, cols, vectors_yx, mask_shape, units: str = "Å",
                 note: str = "", title: str | None = None,
                 longest: float | None = None) -> None:
        """``vectors_yx[i]`` (in ``units``) belongs to detector pixel ``(rows[i],
        cols[i])``; ``note`` goes into the caption (e.g. the axes of the vectors).
        ``longest``: the length drawn one grid step long (default: the longest vector
        here), e.g. the longest over a stack so every slice has the same scale."""
        if title is not None:
            self.title.setText(title)
        rows, cols = np.asarray(rows), np.asarray(cols)
        v = np.asarray(vectors_yx, dtype=np.float64).reshape(-1, 2)
        if len(v) != len(rows) or len(v) == 0:
            self.clear()
            return
        refit = self._data is None or self._data["shape"] != tuple(mask_shape)
        self._data = {"rows": rows, "cols": cols, "v": v, "shape": tuple(mask_shape),
                      "units": units, "note": note, "longest": longest}
        mask = np.zeros(mask_shape, np.float32)
        mask[rows, cols] = 1.0
        self.aperture.setImage(mask, levels=(0, 1))
        self._draw()
        if refit:
            self.fit()

    def _step(self) -> int:
        """Draw every k-th pixel (on a regular grid) to stay under the arrow limit."""
        return max(1, int(np.ceil(np.sqrt(len(self._data["v"]) / self.count_spin.value()))))

    def _draw(self) -> None:
        d = self._data
        if d is None:
            return
        rows, cols, v = d["rows"], d["cols"], d["v"]
        k = self._step()
        keep = (rows % k == 0) & (cols % k == 0)
        r, c, vy, vx = rows[keep] + 0.5, cols[keep] + 0.5, v[keep, 0], v[keep, 1]
        here = float(np.hypot(v[:, 0], v[:, 1]).max())
        longest = d["longest"] if d["longest"] else here
        # the longest arrow (here, or over the stack) spans one grid step at length × 1
        scale = 0.9 * k * self.length_spin.value() / longest if longest > 0 else 0.0
        bases = np.column_stack([c, r])
        tips = np.column_stack([c + scale * vx, r + scale * vy])
        neck, tri = arrow_heads(bases, tips)
        seg = np.empty((2 * len(r), 2))
        seg[0::2], seg[1::2] = bases, tips
        self.segments = seg
        shaft = np.empty_like(seg)
        shaft[0::2], shaft[1::2] = bases, neck
        self.arrows.setData(shaft[:, 0], shaft[:, 1],
                            pen=pg.mkPen(theme.current().accent, width=self.width_spin.value()))
        path = QtGui.QPainterPath()
        for t in tri:
            path.addPolygon(QtGui.QPolygonF([QtCore.QPointF(x, y) for x, y in t]))
        self.heads.setPath(path)
        self.bases.setData(c, r)
        per = "every bright-field pixel" if k == 1 else f"one arrow per {k} × {k} pixels"
        note = f"; {d['note']}" if d["note"] else ""
        scope = f" (stack: {longest:.3g})" if d["longest"] else ""
        text = (f"Longest = {here:.3g} {d['units']}{scope}{note}; {per}; "
                f"length × {scale:.3g} px per {d['units']}")
        self.caption.setText(text)
        self.caption.setToolTip(text)  # one line in the footer: the whole of it here

    def fit(self) -> None:
        if self._data is None:
            return
        rows, cols = self._data["rows"], self._data["cols"]
        pad = 2 + self._step()
        self.plot.setRange(xRange=(cols.min() - pad, cols.max() + 1 + pad),
                           yRange=(rows.min() - pad, rows.max() + 1 + pad), padding=0)

    def clear(self) -> None:
        self.segments = None
        self._data = None
        self.arrows.setData([], [])
        self.heads.setPath(QtGui.QPainterPath())
        self.bases.setData([], [])
        self.aperture.clear()
        self.caption.setText("")
