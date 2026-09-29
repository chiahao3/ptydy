"""One image view of the data viewer, with its display controls next to it.

Layout, top to bottom:

- header: title, a short description (e.g. the scan position), extra header tools, and
  *Fit* / *Copy* / *Export*
- the image (row-major, row 0 at the top) with a scale bar
- statistics of the image (mean, min, max, std) and the value under the cursor
- footer: the pane's own controls (e.g. the detector shape, added with
  :meth:`add_control`), colour map, intensity scaling, *Auto* and a small histogram whose
  handles set the display levels

The pane keeps the *unscaled* image it was given (``raw``); scaling (linear / log /
square root), colour map and levels only change what is drawn. While *Auto* is on, the
levels are set at the chosen percentiles on every update; dragging the histogram handles
turns it off.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ...core.imaging import Scaling, complex_to_rgb, image_stats, percentile_levels, scale
from .. import theme
from .ribbon import tool_button
from .scalebar import CalibratedScaleBar

COLORMAPS = ("gray", "inferno", "magma", "viridis", "cividis", "turbo")
SCALING_LABELS = {Scaling.LINEAR: "Linear", Scaling.LOG: "Log", Scaling.SQRT: "Sqrt"}
PERCENTILES = ((0.0, 100.0), (0.1, 99.9), (0.5, 99.5), (1.0, 99.0), (2.0, 98.0), (5.0, 95.0))
HISTOGRAM_SIZE = (180, 56)


def colormap(name: str) -> pg.ColorMap:
    if name == "gray":
        return pg.ColorMap([0.0, 1.0], [(0, 0, 0), (255, 255, 255)])
    return pg.colormap.get(name)


def _fmt(v: float) -> str:
    return "–" if not np.isfinite(v) else f"{v:.4g}"


class ImagePane(QtWidgets.QWidget):
    exportRequested = QtCore.Signal(str)
    """``"tiff"`` or ``"png"``: the user asked to save this pane."""
    copyRequested = QtCore.Signal()

    def __init__(self, title: str, parent=None, scaling: Scaling = Scaling.LINEAR,
                 cmap: str = "gray"):
        super().__init__(parent)
        self.setObjectName("imagePane")
        self.raw: np.ndarray | None = None
        self.scaling = scaling
        self.cmap = cmap
        self.percentiles = (0.1, 99.9)
        self.autoscale = True
        self.pixel_size = 1.0
        self.units = "pixels"
        self._setting_levels = False

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(self._build_header(title))

        self.view = pg.GraphicsLayoutWidget()
        self.vb: pg.ViewBox = self.view.addViewBox()
        self.vb.setAspectLocked(True)
        self.vb.invertY(True)
        self.vb.setMenuEnabled(False)
        self.image_item = pg.ImageItem()
        self.vb.addItem(self.image_item)
        self.scale_bar = CalibratedScaleBar()
        self.scale_bar.setParentItem(self.vb)
        self.scale_bar.anchor((1, 1), (1, 1), offset=(-16, -16))
        self.scale_bar.hide()
        self.view.scene().sigMouseMoved.connect(self._mouse_moved)
        lay.addWidget(self.view, 1)

        self.footer = QtWidgets.QWidget()
        self.footer.setObjectName("paneFooter")
        self.footer.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground, True)
        fl = QtWidgets.QVBoxLayout(self.footer)
        fl.setContentsMargins(8, 4, 8, 6)
        fl.setSpacing(4)
        fl.addLayout(self._build_stats())
        fl.addLayout(self._build_controls())
        lay.addWidget(self.footer)
        self._sync_controls()
        self.restyle()

    # ------------------------------------------------------------------ building
    def _build_header(self, title: str) -> QtWidgets.QWidget:
        head = QtWidgets.QWidget()
        head.setObjectName("paneHeader")
        head.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground, True)
        hl = QtWidgets.QHBoxLayout(head)
        hl.setContentsMargins(8, 2, 4, 2)
        hl.setSpacing(4)
        self.title = QtWidgets.QLabel(title)
        self.title.setObjectName("paneTitle")
        self.info = QtWidgets.QLabel("")
        self.info.setObjectName("paneInfo")
        hl.addWidget(self.title)
        hl.addSpacing(6)
        hl.addWidget(self.info)
        hl.addStretch(1)
        self.header_tools = QtWidgets.QHBoxLayout()
        self.header_tools.setSpacing(4)
        hl.addLayout(self.header_tools)
        fit = tool_button("Fit", self.fit, tip="Show the whole image")
        copy = tool_button("Copy", self.copyRequested.emit,
                           tip="Copy the image as displayed to the clipboard")
        menu = QtWidgets.QMenu(self)
        menu.addAction("TIFF (raw values)…").triggered.connect(
            lambda *_: self.exportRequested.emit("tiff"))
        menu.addAction("PNG (as displayed)…").triggered.connect(
            lambda *_: self.exportRequested.emit("png"))
        export = tool_button("Export", menu=menu, tip="Save the image")
        for b in (fit, copy, export):
            b.setObjectName("paneTool")
            hl.addWidget(b)
        return head

    def _build_stats(self) -> QtWidgets.QHBoxLayout:
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(12)
        self.stats_label = QtWidgets.QLabel("")
        self.stats_label.setObjectName("paneStats")
        self.readout = QtWidgets.QLabel("")
        self.readout.setObjectName("paneReadout")
        self.readout.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight
                                  | QtCore.Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(self.stats_label)
        row.addStretch(1)
        row.addWidget(self.readout)
        return row

    def _build_controls(self) -> QtWidgets.QHBoxLayout:
        row = QtWidgets.QHBoxLayout()
        row.setSpacing(10)
        left = QtWidgets.QVBoxLayout()
        left.setSpacing(4)
        self.control_row = QtWidgets.QHBoxLayout()
        self.control_row.setSpacing(6)
        self.control_row.addStretch(1)
        left.addLayout(self.control_row)

        display = QtWidgets.QHBoxLayout()
        display.setSpacing(6)
        self.cmap_combo = QtWidgets.QComboBox()
        for name in COLORMAPS:
            self.cmap_combo.addItem(name.capitalize(), name)
        self.cmap_combo.activated.connect(
            lambda i: self.set_colormap(self.cmap_combo.itemData(i)))
        self.scale_combo = QtWidgets.QComboBox()
        for mode, label in SCALING_LABELS.items():
            self.scale_combo.addItem(label, mode)
        self.scale_combo.setToolTip("Intensity scaling (display only)")
        self.scale_combo.activated.connect(
            lambda i: self.set_scaling(self.scale_combo.itemData(i)))
        range_menu = QtWidgets.QMenu(self)
        self.range_group = QtGui.QActionGroup(self)
        for lo, hi in PERCENTILES:
            a = range_menu.addAction(f"{lo:g} – {hi:g} %")
            a.setCheckable(True)
            a.setData((lo, hi))
            self.range_group.addAction(a)
        self.range_group.triggered.connect(lambda a: self.set_percentiles(*a.data()))
        range_menu.addSeparator()
        range_menu.addAction("Autoscale now").triggered.connect(
            lambda *_: self.autoscale_once())
        self.auto_button = tool_button("Auto", menu=range_menu, checkable=True,
                                       tip="Set the levels at the chosen percentiles on "
                                           "every update (arrow: range, autoscale once)")
        self.auto_button.setObjectName("chipButton")
        self.auto_button.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.MenuButtonPopup)
        self.auto_button.toggled.connect(self.set_autoscale)
        for label, w in (("Color", self.cmap_combo), ("Scale", self.scale_combo)):
            lab = QtWidgets.QLabel(label)
            lab.setObjectName("paneLabel")
            display.addWidget(lab)
            display.addWidget(w)
        display.addWidget(self.auto_button)
        display.addStretch(1)
        left.addLayout(display)
        row.addLayout(left, 1)

        self.hist = pg.HistogramLUTWidget(orientation="horizontal", gradientPosition="bottom")
        self.hist.item.axis.hide()
        self.hist.item.layout.setContentsMargins(0, 0, 0, 0)
        self.hist.item.gradient.showTicks(False)
        self.hist.setFixedSize(*HISTOGRAM_SIZE)
        self.hist.setImageItem(self.image_item)
        self.hist.item.sigLevelChangeFinished.connect(self._levels_edited)
        self.hist.setToolTip("Drag the handles to set the display levels")
        row.addWidget(self.hist, 0, QtCore.Qt.AlignmentFlag.AlignBottom)
        self.set_colormap(self.cmap)
        return row

    def add_control(self, widget: QtWidgets.QWidget, label: str = "") -> QtWidgets.QWidget:
        """Add a pane-specific control (e.g. the detector shape) to the footer."""
        i = self.control_row.count() - 1  # before the stretch
        if label:
            lab = QtWidgets.QLabel(label)
            lab.setObjectName("paneLabel")
            self.control_row.insertWidget(i, lab)
            i += 1
        self.control_row.insertWidget(i, widget)
        return widget

    def add_header_tool(self, widget: QtWidgets.QWidget) -> QtWidgets.QWidget:
        widget.setObjectName(widget.objectName() or "paneTool")
        self.header_tools.addWidget(widget)
        return widget

    def set_controls_visible(self, on: bool) -> None:
        self.footer.setVisible(on)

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
        self.info.setText("")
        self.stats_label.setText("")
        self.readout.setText("")

    def render(self, reset: bool = False) -> None:
        if self.raw is None:
            return
        raw = self.raw
        is_complex = np.iscomplexobj(raw)
        self._setting_levels = True
        try:
            if is_complex:
                self.image_item.setImage(complex_to_rgb(raw, *self.percentiles),
                                         autoLevels=False, levels=(0, 1))
            else:
                shown = scale(raw, self.scaling)
                kwargs = {}
                if reset or self.autoscale:
                    kwargs["levels"] = percentile_levels(shown, *self.percentiles)
                self.image_item.setImage(shown, autoLevels=False, **kwargs)
        finally:
            self._setting_levels = False
        if reset:
            self.fit()
        self.hist.setVisible(not is_complex)
        self.scale_combo.setEnabled(not is_complex)
        self.cmap_combo.setEnabled(not is_complex)
        self._update_stats()
        self._update_scale_bar()

    def fit(self) -> None:
        if self.raw is not None:
            self.vb.autoRange(padding=0.02)

    def displayed(self) -> np.ndarray | None:
        """The image as drawn (scaled and clipped to the levels, then coloured), for PNG
        export and the clipboard: ``(rows, cols, 3)`` float in ``[0, 1]``, or
        ``(rows, cols)`` for the gray colour map."""
        if self.raw is None:
            return None
        if np.iscomplexobj(self.raw):
            return complex_to_rgb(self.raw, *self.percentiles)
        shown = scale(self.raw, self.scaling)
        lo, hi = self.image_item.getLevels() if self.image_item.levels is not None \
            else percentile_levels(shown, *self.percentiles)
        norm = np.clip((shown - lo) / (hi - lo or 1.0), 0, 1)
        if self.cmap == "gray":
            return norm
        lut = colormap(self.cmap).getLookupTable(0.0, 1.0, 256, alpha=False) / 255.0
        return lut[np.round(np.nan_to_num(norm) * 255).astype(int)]

    def stats(self) -> dict[str, float]:
        return image_stats(self.raw) if self.raw is not None else {}

    def _update_stats(self) -> None:
        s = self.stats()
        muted = theme.current().muted
        self.stats_label.setText("&nbsp;&nbsp;&nbsp;".join(
            f"<span style='color:{muted}'>{k.capitalize()}</span> {_fmt(s[k])}"
            for k in ("mean", "min", "max", "std")) if s else "")

    # ------------------------------------------------------------------ display settings
    def set_scaling(self, mode: Scaling) -> None:
        self.scaling = mode
        self._sync_controls()
        self.render(reset=False)
        if self.raw is not None and not self.autoscale:  # new value range: rescale once
            self.autoscale_once()

    def set_colormap(self, name: str) -> None:
        self.cmap = name
        self.hist.item.gradient.setColorMap(colormap(name))
        self._sync_controls()

    def set_percentiles(self, low: float, high: float) -> None:
        self.percentiles = (float(low), float(high))
        self._sync_controls()
        self.autoscale_once()

    def set_autoscale(self, on: bool) -> None:
        self.autoscale = bool(on)
        self._sync_controls()
        if on:
            self.render()

    def autoscale_once(self) -> None:
        if self.raw is None:
            return
        if np.iscomplexobj(self.raw):
            self.render()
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
            self._sync_controls()

    def _sync_controls(self) -> None:
        for w, value in ((self.scale_combo, self.scaling), (self.cmap_combo, self.cmap)):
            w.blockSignals(True)
            w.setCurrentIndex(w.findData(value))
            w.blockSignals(False)
        self.auto_button.blockSignals(True)
        self.auto_button.setChecked(self.autoscale)
        self.auto_button.blockSignals(False)
        for a in self.range_group.actions():
            a.setChecked(a.data() == self.percentiles)

    # ------------------------------------------------------------------ scale bar
    def _update_scale_bar(self) -> None:
        if self.raw is None:
            self.scale_bar.hide()
            return
        self.scale_bar.pixel_size = self.pixel_size
        self.scale_bar.units = self.units
        self.scale_bar.updateBar()

    # ------------------------------------------------------------------ cursor
    def _mouse_moved(self, pos) -> None:
        if self.raw is None or not self.vb.sceneBoundingRect().contains(pos):
            self.readout.setText("")
            return
        p = self.vb.mapSceneToView(pos)
        col, row = int(np.floor(p.x())), int(np.floor(p.y()))
        if 0 <= row < self.raw.shape[0] and 0 <= col < self.raw.shape[1]:
            v = self.raw[row, col]
            text = (f"{abs(v):.4g}∠{np.degrees(np.angle(v)):.0f}°" if np.iscomplexobj(v)
                    else f"{float(v):.5g}")
            self.readout.setText(f"[{row}, {col}]  {text}")
        else:
            self.readout.setText("")

    def restyle(self) -> None:
        t = theme.current()
        self.view.setBackground(t.image_bg)
        self.hist.setBackground(t.image_bg)
        self._update_stats()
