"""One image view of the data viewer, with its display controls next to it.

Layout, as py4DGUI's panes (almost all image):

- header: title, a short description (e.g. the scan position), extra header tools, and
  *Fit* / *Copy* / *Export*
- the image (row-major, row 0 at the top) with a scale bar, and beside it the histogram
  of the values drawn, on a numbered axis (log₁₀ or √ when that scaling is drawn), whose
  handles set the display levels
- footer: the statistics of the image (mean, min, max, std) and the value under the
  cursor, then the controls, a row each: the pane's own (e.g. the detector shape, added
  with :meth:`add_control`) and the display row (intensity scaling, colour map, *Auto*)

The pane keeps the *unscaled* image it was given (``raw``); scaling (linear / log /
square root), colour map and levels only change what is drawn. While *Auto* is on, the
levels are set at the chosen percentiles on every update; dragging the histogram handles
turns it off. With :meth:`ImagePane.set_level_stack` the percentiles are taken over a
whole stack instead (one range for every slice; for a complex stack, one magnitude
range). The wrapped colour maps (offered to panes that list them, e.g. for phases), gray
or cyclic, draw the value modulo 2π over a fixed 0 – 2π range.

The scaling buttons show the scaling that is drawn. Log and Sqrt clip negative values
(e.g. of a background-subtracted diffraction pattern): Sqrt at 0, Log at ``LOG_DECADES``
below the maximum (of the level stack, when one is set),
and the scaling tooltip says so. A quantity where they make no sense (a probe phase, an
angle) is set *linear only* (``linear_only`` in the display state): it is drawn linearly
and offers Linear only; a wrapped colour map or a complex image draws no scaling at
all. The choice comes back with the next image that can take it.
:meth:`ImagePane.display_state` / :meth:`ImagePane.apply_display` let a view keep one
display per quantity it shows.

The histogram keeps its width when it is hidden (complex images), and the cursor readout
has a fixed width, so neither makes the image jump. A pane can show a colour bar beside
the image instead (:meth:`ImagePane.enable_colorbar`) and keep only the statistics and
the readout in its footer (``set_footer_mode("readout")``, no histogram).

An image can be *placed*: drawn through an affine map from its pixels to view
coordinates instead of one view unit per pixel (``set_image(..., transform=M)`` with
``M`` 2 × 3, ``(x, y)_view = M @ (col, row, 1)``, or ``rect=(x, y, w, h)`` for a plain
rectangle). The data viewer uses it to draw a plugin's image (another pixel size, e.g.
0.1 Å instead of the scan step, possibly with the scan distortion its positions were
corrected for) over the scan grid, so the selections drawn in scan pixels stay where they
belong; the scale bar follows the image's own pixel size and the cursor readout gives the
view position (``placed_label``, e.g. "scan") and the image value there.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ...core.imaging import (
    LOG_DECADES,
    Scaling,
    complex_to_rgb,
    fill_mask,
    image_stats,
    log_floor,
    percentile_levels,
    scale,
    stack_levels,
)
from .. import theme
from .ribbon import tool_button
from .scalebar import CalibratedScaleBar

COLORMAPS = ("gray", "inferno", "magma", "viridis", "cividis", "turbo")
CYCLIC = "cyclic"
"""Colour map for phases: the value modulo 2π on a cyclic map (CET-C2), levels 0 – 2π."""
GRAY_2PI = "gray_2pi"
"""The value modulo 2π in gray, levels 0 – 2π."""
WRAPPED = (GRAY_2PI, CYCLIC)
CMAP_LABELS = {CYCLIC: "Cyclic 2π", GRAY_2PI: "Gray 2π"}
TWO_PI = 2 * np.pi
READOUT_TEMPLATE = "[y, x] = [0000, 0000]   -0.0000e-00∠-000°"
"""Longest cursor readout; its width is reserved so the pane never changes width."""
SCALING_LABELS = {Scaling.LINEAR: "Linear", Scaling.LOG: "Log", Scaling.SQRT: "Sqrt"}
PERCENTILES = ((0.0, 100.0), (0.1, 99.9), (0.5, 99.5), (1.0, 99.0), (2.0, 98.0), (5.0, 95.0))
HISTOGRAM_WIDTH = 116
"""The histogram beside the image: its numbered axis, the histogram and the gradient."""
ROW_LABEL_WIDTH = 64
AXIS_LABELS = {Scaling.LOG: "log₁₀ value", Scaling.SQRT: "√ value"}


def colormap(name: str) -> pg.ColorMap:
    if name == CYCLIC:
        return pg.colormap.get("CET-C2")
    if name in ("gray", GRAY_2PI):
        return pg.ColorMap([0.0, 1.0], [(0, 0, 0), (255, 255, 255)])
    return pg.colormap.get(name)


GRADIENT_STOPS = 17


@lru_cache(maxsize=32)
def lookup_table(name: str) -> np.ndarray:
    """512 colours of a map, as pyqtgraph draws float images."""
    return colormap(name).getLookupTable(0.0, 1.0, 512, alpha=False).astype(np.uint8)


def gray_qimage(img: np.ndarray, cmap: str = "gray", levels=None) -> QtGui.QImage:
    """A real image as an 8-bit QImage through a colour map (thumbnails)."""
    a = np.asarray(img, dtype=np.float64)
    finite = np.isfinite(a)
    if levels is None:
        lo, hi = (np.percentile(a[finite], (0.5, 99.5)) if finite.any() else (0.0, 1.0))
    else:
        lo, hi = levels
    norm = np.clip((np.nan_to_num(a, nan=lo) - lo) / ((hi - lo) or 1.0), 0, 1)
    lut = colormap(cmap).getLookupTable(0.0, 1.0, 256, alpha=False).astype(np.uint8)
    rgb = np.ascontiguousarray(lut[np.round(norm * 255).astype(int)])
    h, w = rgb.shape[:2]
    q = QtGui.QImage(rgb.data, w, h, 3 * w, QtGui.QImage.Format.Format_RGB888)
    return q.copy()


def _fmt(v: float) -> str:
    return "–" if not np.isfinite(v) else f"{v:.4g}"


def control_row(widget: QtWidgets.QWidget, label: str) -> QtWidgets.QWidget:
    """``label`` (fixed width, so rows line up) and ``widget`` as one footer row."""
    row = QtWidgets.QWidget()
    r = QtWidgets.QHBoxLayout(row)
    r.setContentsMargins(0, 0, 0, 0)
    r.setSpacing(6)
    lab = QtWidgets.QLabel(label)
    lab.setObjectName("paneLabel")
    lab.setFixedWidth(ROW_LABEL_WIDTH)
    r.addWidget(lab)
    r.addWidget(widget)
    r.addStretch(1)
    return row


class Segmented(QtWidgets.QWidget):
    """A row of exclusive toggle buttons (all choices visible, nothing to open)."""

    picked = QtCore.Signal(object)
    """The data of the button the user clicked."""

    def __init__(self, items, tips: dict | None = None, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.group = QtWidgets.QButtonGroup(self)
        self.group.setExclusive(True)
        self.buttons: dict = {}
        items = list(items)
        for i, (label, data) in enumerate(items):
            b = QtWidgets.QToolButton()
            b.setObjectName("segment")
            b.setText(label)
            b.setCheckable(True)
            # never narrower than the label (a squeezed pane elided "Linear" to "L…r")
            b.setSizePolicy(QtWidgets.QSizePolicy.Policy.Minimum,
                            QtWidgets.QSizePolicy.Policy.Fixed)
            b.setProperty("first", i == 0)
            b.setProperty("last", i == len(items) - 1)
            if tips and data in tips:
                b.setToolTip(tips[data])
            b.clicked.connect(lambda *_, d=data: self.picked.emit(d))
            self.group.addButton(b)
            lay.addWidget(b)
            self.buttons[data] = b

    def set_current(self, data) -> None:
        if data in self.buttons:
            self.buttons[data].setChecked(True)

    def current(self):
        return next((d for d, b in self.buttons.items() if b.isChecked()), None)

    def set_item_enabled(self, data, on: bool) -> None:
        self.buttons[data].setEnabled(on)

    def set_item_visible(self, data, on: bool) -> None:
        """Show or hide one choice; the first and last shown keep the rounded ends."""
        self.buttons[data].setVisible(on)
        shown = [b for b in self.buttons.values() if not b.isHidden()]
        for b in self.buttons.values():
            first, last = bool(shown) and b is shown[0], bool(shown) and b is shown[-1]
            if (b.property("first"), b.property("last")) != (first, last):
                b.setProperty("first", first)
                b.setProperty("last", last)
                b.style().unpolish(b)
                b.style().polish(b)


class ImagePane(QtWidgets.QWidget):
    exportRequested = QtCore.Signal(str)
    """``"tiff"``, ``"png"`` or ``"tiff_stack"``: the user asked to save this pane."""
    copyRequested = QtCore.Signal()

    def __init__(self, title: str, parent=None, scaling: Scaling = Scaling.LINEAR,
                 cmap: str = "gray", ignore_fill: bool = False,
                 percentiles: tuple[float, float] = (0.1, 99.9),
                 colormaps: tuple[str, ...] = COLORMAPS):
        super().__init__(parent)
        self.colormaps = tuple(colormaps)
        self.setObjectName("imagePane")
        self.raw: np.ndarray | None = None
        self.valid: np.ndarray | None = None
        """Pixels that hold data (``None``: all); see ``ignore_fill``."""
        self.ignore_fill = ignore_fill
        """Leave a border-connected fill (rotated / padded output) out of the levels and
        statistics (:func:`~ptydy.core.imaging.fill_mask`)."""
        self.scaling = scaling
        self.cmap = cmap
        self.percentiles = (float(percentiles[0]), float(percentiles[1]))
        self.autoscale = True
        self.level_stack: np.ndarray | None = None
        """Take the Auto levels over this stack (all slices) instead of the image."""
        self._stack_levels: dict = {}
        self.pixel_size = 1.0
        self.units = "pixels"
        self.transform: np.ndarray | None = None
        """2 × 3 map from image pixels ``(col, row, 1)`` to view ``(x, y)`` of a placed
        image; None: one view unit per pixel from (0, 0)."""
        self.placed_label = "scan"
        """Name of the view coordinates in the cursor readout of a placed image."""
        self._setting_levels = False
        self._signed = False
        """The real image on screen has negative values (Log / Sqrt clip them)."""
        self.linear_only = False
        """The quantity shown takes no Log / Sqrt (e.g. a probe phase): drawn linearly."""
        self.value_units = ""
        """Unit appended to the value in the cursor readout (e.g. "rad")."""
        self._kspace = None
        self._gradient: str | None = None
        """The colour map drawn (:meth:`_set_gradient`)."""
        self._bar_ticks: list = []
        self.colorbar: pg.ColorBarItem | None = None
        self._hist_off = False
        """No histogram (``set_footer_mode("readout")``: a colour bar shows the levels)."""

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
        body = QtWidgets.QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        body.addWidget(self.view, 1)
        body.addWidget(self._build_side())
        lay.addLayout(body, 1)

        self.footer = QtWidgets.QWidget()
        self.footer.setObjectName("paneFooter")
        self.footer.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground, True)
        fl = QtWidgets.QVBoxLayout(self.footer)
        fl.setContentsMargins(8, 3, 8, 5)
        fl.setSpacing(3)
        fl.addLayout(self._build_stats())
        self.k_readout = QtWidgets.QLabel("")
        self.k_readout.setObjectName("paneReadout")
        self.k_readout.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight
                                    | QtCore.Qt.AlignmentFlag.AlignVCenter)
        self.k_readout.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,
                                     QtWidgets.QSizePolicy.Policy.Preferred)
        self.k_readout.hide()
        fl.addWidget(self.k_readout)
        self.controls = self._build_controls()
        fl.addWidget(self.controls)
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
        self.stack_export_action = menu.addAction("TIFF stack (raw values, all slices)…")
        self.stack_export_action.triggered.connect(
            lambda *_: self.exportRequested.emit("tiff_stack"))
        self.stack_export_action.setVisible(False)  # offered by panes that show a stack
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
        # neither label may widen the pane: statistics are clipped, the readout's width
        # is reserved for its longest text
        self.stats_label.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,
                                       QtWidgets.QSizePolicy.Policy.Preferred)
        self.stats_label.setMinimumWidth(40)
        self.readout = QtWidgets.QLabel("")
        self.readout.setObjectName("paneReadout")
        self.readout.setFixedWidth(self.readout.fontMetrics().horizontalAdvance(
            READOUT_TEMPLATE) + 8)
        self.readout.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight
                                  | QtCore.Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(self.stats_label, 1)
        row.addWidget(self.readout)
        return row

    def _build_side(self) -> QtWidgets.QWidget:
        """Beside the image: the histogram on a numbered axis (as py4DGUI)."""
        side = self.side = QtWidgets.QWidget()
        side.setObjectName("paneSide")
        side.setFixedWidth(HISTOGRAM_WIDTH)
        col = QtWidgets.QVBoxLayout(side)
        col.setContentsMargins(0, 0, 4, 4)
        col.setSpacing(0)
        self.hist = pg.HistogramLUTWidget()  # vertical, the gradient on the right
        self.hist.item.layout.setContentsMargins(0, 4, 2, 4)
        self.hist.item.gradient.showTicks(False)
        self.hist.item.getLookupTable = self._lookup_table
        policy = self.hist.sizePolicy()
        policy.setRetainSizeWhenHidden(True)  # a complex image must not widen the image
        self.hist.setSizePolicy(policy)
        self.hist.setImageItem(self.image_item)
        self.hist.item.sigLevelChangeFinished.connect(self._levels_edited)
        self.hist.setToolTip("Drag the handles to set the display levels")
        col.addWidget(self.hist, 1)
        return side

    def _build_controls(self) -> QtWidgets.QWidget:
        """The footer's controls, a row each (the display row last)."""
        controls = QtWidgets.QWidget()
        self.control_rows = QtWidgets.QVBoxLayout(controls)
        self.control_rows.setContentsMargins(0, 0, 0, 0)
        self.control_rows.setSpacing(5)
        self._rows: dict[QtWidgets.QWidget, QtWidgets.QWidget] = {}
        self.cmap_combo = QtWidgets.QComboBox()
        for name in self.colormaps:
            self.cmap_combo.addItem(CMAP_LABELS.get(name, name.capitalize()), name)
        self.cmap_combo.setMaxVisibleItems(len(self.colormaps))
        self.cmap_combo.activated.connect(
            lambda i: self.set_colormap(self.cmap_combo.itemData(i)))
        self.scale_buttons = Segmented([(label, mode) for mode, label in SCALING_LABELS.items()])
        self.scale_buttons.setToolTip("Intensity scaling (display only)")
        self.scale_buttons.picked.connect(self.set_scaling)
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
        display = self.display_box = QtWidgets.QWidget()
        dl = QtWidgets.QHBoxLayout(display)
        dl.setContentsMargins(0, 0, 0, 0)
        dl.setSpacing(6)
        dl.addWidget(self.scale_buttons)
        dl.addWidget(self.cmap_combo)
        dl.addWidget(self.auto_button)
        self._add_row(display, "Display")
        self.set_colormap(self.cmap)
        return controls

    def _add_row(self, widget: QtWidgets.QWidget, label: str, index: int | None = None) -> None:
        row = control_row(widget, label)
        self._rows[widget] = row
        if index is None:
            self.control_rows.addWidget(row)
        else:
            self.control_rows.insertWidget(index, row)

    def add_control(self, widget: QtWidgets.QWidget, label: str = "") -> QtWidgets.QWidget:
        """Add a row of pane-specific controls (e.g. the detector shape) to the footer,
        above the display row."""
        self._add_row(widget, label, self.control_rows.count() - 1)
        return widget

    def set_control_visible(self, widget: QtWidgets.QWidget, on: bool) -> None:
        """Show or hide the row of a control added with :meth:`add_control`."""
        self._rows[widget].setVisible(on)

    def control_row_visible(self, widget: QtWidgets.QWidget) -> bool:
        """Whether the row of ``widget`` is shown (ignoring the footer's own visibility)."""
        return not self._rows[widget].isHidden()

    def control_row_widgets(self) -> list[QtWidgets.QWidget]:
        return list(self._rows.values())

    def add_header_tool(self, widget: QtWidgets.QWidget) -> QtWidgets.QWidget:
        widget.setObjectName(widget.objectName() or "paneTool")
        self.header_tools.addWidget(widget)
        return widget

    def set_controls_visible(self, on: bool) -> None:
        """The footer (the histogram beside the image stays: it sets the levels)."""
        self.footer.setVisible(on)

    def set_footer_mode(self, mode: str) -> None:
        """``"full"``: statistics, readout, controls and the histogram; ``"readout"``: the
        cursor readout only (a small pane whose display the caller sets, e.g. with a
        colour bar)."""
        full = mode == "full"
        self.controls.setVisible(full)
        self.stats_label.setVisible(full)  # the readout gets the whole row
        self._hist_off = not full
        self.side.setVisible(full)  # a colour bar replaces the histogram column

    def enable_colorbar(self, label: str = "", ticks=None) -> None:
        """A colour bar right of the image that follows the levels and the colour map;
        ``ticks``: ``[(value, text), ...]`` instead of the automatic ones."""
        if self.colorbar is None:
            self.colorbar = pg.ColorBarItem(values=(0, 1), interactive=False, width=12,
                                            label=label or None)
            self.view.addItem(self.colorbar, row=0, col=1)
        if ticks is not None:
            self.colorbar.axis.setTicks([list(ticks)])
        self._update_colorbar()

    def _update_colorbar(self) -> None:
        if self.colorbar is None:
            return
        self.colorbar.setColorMap(colormap(self.cmap))
        if self.image_item.levels is not None and not np.iscomplexobj(self.raw):
            lo, hi = (float(v) for v in self.image_item.getLevels())
            self.colorbar.setLevels((lo, hi))
        self.colorbar.setVisible(self.raw is not None and not np.iscomplexobj(self.raw))

    # ------------------------------------------------------------------ image
    def set_image(self, raw: np.ndarray | None, reset: bool = False,
                  pixel_size: float | None = None, units: str | None = None,
                  title: str | None = None,
                  rect: tuple[float, float, float, float] | None = None,
                  transform: np.ndarray | None = None) -> None:
        """Show ``raw``; ``pixel_size`` / ``units`` are those of its pixels. ``transform``
        (2 × 3) or ``rect`` place it in view coordinates (see the module docstring;
        neither = the pixel grid)."""
        if title is not None:
            self.title.setText(title)
        if pixel_size is not None:
            self.pixel_size = float(pixel_size)
        if units is not None:
            self.units = str(units)
        if raw is None:  # nothing to show: not the previous image either
            self.clear()
            return
        self.raw = np.asarray(raw)
        self.transform = None
        if transform is not None:
            self.transform = np.asarray(transform, dtype=np.float64).reshape(2, 3)
        elif rect is not None and self.raw is not None:
            x, y, w, h = (float(v) for v in rect)
            rows, cols = self.raw.shape[:2]
            self.transform = np.array([[w / cols, 0.0, x], [0.0, h / rows, y]])
        self.valid = (fill_mask(self.raw) if self.ignore_fill and self.raw is not None
                      and self.raw.ndim == 2 else None)
        self._signed = (self.raw is not None and not np.iscomplexobj(self.raw)
                        and bool(np.any(self.raw < 0)))
        self.render(reset=reset)

    def clear(self) -> None:
        self.raw = None
        self.valid = None
        self.transform = None
        self.image_item.clear()
        self.scale_bar.hide()
        self.info.setText("")
        self.stats_label.setText("")
        self.readout.setText("")
        self.k_readout.setText("")

    def render(self, reset: bool = False) -> None:
        if self.raw is None:
            return
        raw = self.raw
        is_complex = np.iscomplexobj(raw)
        self._setting_levels = True
        try:
            kwargs = {}
            if is_complex:
                self.image_item.setImage(self._complex_rgb(raw), autoLevels=False,
                                         levels=(0, 1), **kwargs)
            else:
                shown = self._shown(raw)
                if reset or self.autoscale:
                    kwargs["levels"] = self._levels(shown)
                self.image_item.setImage(shown, autoLevels=False, **kwargs)
        finally:
            self._setting_levels = False
        m = self.transform if self.transform is not None else np.array([[1.0, 0, 0],
                                                                         [0, 1.0, 0]])
        # QTransform(m11, m12, m21, m22, dx, dy): x' = m11 x + m21 y + dx, y' = m12 x + ...
        self.image_item.setTransform(QtGui.QTransform(m[0, 0], m[1, 0], m[0, 1], m[1, 1],
                                                      m[0, 2], m[1, 2]))
        if reset:
            self.fit()
        self.hist.setVisible(not is_complex and not self._hist_off)
        self.cmap_combo.setEnabled(not is_complex)
        self._sync_controls()
        self._update_stats()
        self._update_scale_bar()
        self._update_colorbar()

    def view_pixel_size(self) -> float:
        """Calibrated length of one view unit (the image's pixel size unless placed)."""
        if self.transform is None:
            return self.pixel_size
        return self.pixel_size / np.sqrt(abs(np.linalg.det(self.transform[:, :2])))

    def view_to_pixel(self, x: float, y: float) -> tuple[float, float]:
        """Image ``(row, col)`` (continuous) under view point ``(x, y)``."""
        if self.transform is None:
            return y, x
        col, row = np.linalg.solve(self.transform[:, :2], [x - self.transform[0, 2],
                                                           y - self.transform[1, 2]])
        return float(row), float(col)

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
            return self._complex_rgb(self.raw)
        shown = self._shown(self.raw)
        lo, hi = self.image_item.getLevels() if self.image_item.levels is not None \
            else self._levels(shown)
        norm = np.clip((shown - lo) / (hi - lo or 1.0), 0, 1)
        if self.cmap in ("gray", GRAY_2PI):
            return norm
        lut = colormap(self.cmap).getLookupTable(0.0, 1.0, 256, alpha=False) / 255.0
        return lut[np.round(np.nan_to_num(norm) * 255).astype(int)]

    def effective_scaling(self) -> Scaling:
        """The scaling drawn: the chosen one, or linear for a linear-only quantity, a
        wrapped colour map or a complex image."""
        if self.cmap in WRAPPED or self.linear_only or np.iscomplexobj(self.raw):
            return Scaling.LINEAR
        return self.scaling

    def _shown(self, raw: np.ndarray) -> np.ndarray:
        """``raw`` as drawn before the levels: scaled, or modulo 2π (wrapped maps)."""
        if self.cmap in WRAPPED:
            return np.mod(np.asarray(raw, dtype=np.float64), TWO_PI)
        stack, scaling = self.level_stack, self.effective_scaling()
        floor = (self._stack_floor() if scaling is Scaling.LOG and stack is not None
                 and not np.iscomplexobj(stack)
                 else None)  # the slices of a stack share their floor and levels
        return scale(raw, scaling, floor)

    def _stack_floor(self) -> float:
        if "floor" not in self._stack_levels:
            self._stack_levels["floor"] = log_floor(self.level_stack)
        return self._stack_levels["floor"]

    def _complex_rgb(self, raw: np.ndarray) -> np.ndarray:
        """Hue = phase, brightness = magnitude between the percentiles of this image, or
        of the whole level stack when one is set."""
        levels = None
        if self.level_stack is not None and np.iscomplexobj(self.level_stack):
            key = ("complex", self.percentiles)
            if key not in self._stack_levels:
                self._stack_levels[key] = percentile_levels(np.abs(self.level_stack),
                                                            *self.percentiles)
            levels = self._stack_levels[key]
        return complex_to_rgb(raw, *self.percentiles, levels=levels)

    def _levels(self, shown: np.ndarray) -> tuple[float, float]:
        if self.cmap in WRAPPED:
            return (0.0, TWO_PI)
        if self.level_stack is not None and not np.iscomplexobj(self.level_stack):
            # a complex stack only sets the magnitude range of complex images
            # (_complex_rgb); a real image shown meanwhile (e.g. before the caller swaps
            # the image after the stack) takes its own levels
            scaling = self.effective_scaling()
            key = (scaling, self.percentiles)
            if key not in self._stack_levels:
                self._stack_levels[key] = stack_levels(self.level_stack, *self.percentiles,
                                                       scaling=scaling)
            return self._stack_levels[key]
        return percentile_levels(shown if self.valid is None else shown[self.valid],
                                 *self.percentiles)

    def set_level_stack(self, stack: np.ndarray | None) -> None:
        """Take the Auto levels over every slice of ``stack`` (``(n, rows, cols)``; e.g.
        the depth stack the pane shows a slice of), or over the image (``None``). A real
        stack sets the levels of real images, a complex one the magnitude range of
        complex images; an image of the other kind keeps its own range."""
        if stack is self.level_stack:
            return  # same stack: keep its cached levels
        self.level_stack = None if stack is None else np.asarray(stack)
        self._stack_levels = {}
        if self.raw is not None and self.autoscale:
            self.render()

    def stats(self) -> dict[str, float]:
        if self.raw is None:
            return {}
        return image_stats(self.raw if self.valid is None else self.raw[self.valid])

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
        wraps = (name in WRAPPED) != (self.cmap in WRAPPED)
        self.cmap = name
        self._gradient = None  # also when the bar's own menu changed it meanwhile
        self._set_gradient(name)
        self._sync_controls()
        self._update_colorbar()
        if wraps and self.raw is not None:  # other values drawn: new levels too
            self.render(reset=False)
            self.autoscale_once()

    def _set_gradient(self, name: str) -> None:
        """The colour map on the histogram's gradient bar and the image. The bar makes a
        tick item per colour, and most maps have 256 (~30 ms, on every change of quantity
        or space): it gets every 16th, the image the whole map."""
        if name == self._gradient:
            return
        self._gradient = name
        full, bar = colormap(name), self.hist.item.gradient
        if len(full.pos) > GRADIENT_STOPS:
            pos = np.linspace(0, 1, GRADIENT_STOPS)
            full = pg.ColorMap(pos, full.map(pos, mode="byte"))
        bar.setColorMap(full)
        self._bar_ticks = bar.saveState()["ticks"]

    def _lookup_table(self, img=None, n=None, alpha=None) -> np.ndarray:
        """In place of :meth:`HistogramLUTItem.getLookupTable`: the whole colour map, unless
        the gradient bar's own menu picked another."""
        item = self.hist.item
        if self._gradient is None or len(colormap(self._gradient).pos) <= GRADIENT_STOPS \
                or item.gradient.saveState()["ticks"] != self._bar_ticks:
            return type(item).getLookupTable(item, img, n, alpha)
        return lookup_table(self._gradient)

    def set_percentiles(self, low: float, high: float) -> None:
        self.percentiles = (float(low), float(high))
        self._sync_controls()
        self.autoscale_once()

    def set_autoscale(self, on: bool) -> None:
        self.autoscale = bool(on)
        self._sync_controls()
        if on:
            self.render()

    def set_fixed_levels(self, low: float, high: float) -> None:
        """Hold these levels (in scaled units) until Auto is turned back on, e.g. one
        range for every slice of a stack."""
        self.autoscale = False
        self._sync_controls()
        self._setting_levels = True
        try:
            self.image_item.setLevels((float(low), float(high)))
        finally:
            self._setting_levels = False
        self._update_colorbar()

    def display_state(self) -> dict:
        """Scaling, colour map, linear only, Auto, percentiles and (Auto off) the levels,
        for :meth:`apply_display`."""
        state = {"scaling": self.scaling, "cmap": self.cmap, "autoscale": self.autoscale,
                 "percentiles": self.percentiles, "linear_only": self.linear_only}
        if not self.autoscale and self.image_item.levels is not None:
            state["levels"] = tuple(float(v) for v in self.image_item.getLevels())
        return state

    def apply_display(self, state: dict) -> None:
        """Take a :meth:`display_state` (keys may be missing) for the next image; the
        image on screen is not redrawn (the caller sets the next one). A state without
        ``linear_only`` allows every scaling."""
        self.scaling = state.get("scaling", self.scaling)
        self.linear_only = bool(state.get("linear_only", False))
        self.cmap = state.get("cmap", self.cmap)
        self._set_gradient(self.cmap)
        self.percentiles = tuple(state.get("percentiles", self.percentiles))
        self.autoscale = bool(state.get("autoscale", True))
        if not self.autoscale and "levels" in state:
            self._setting_levels = True
            try:
                self.image_item.setLevels(state["levels"])
            finally:
                self._setting_levels = False
        elif not self.autoscale:
            self.autoscale = True  # no levels to hold
        self._sync_controls()

    def autoscale_once(self) -> None:
        if self.raw is None:
            return
        if np.iscomplexobj(self.raw):
            self.render()
            return
        self._setting_levels = True
        try:
            self.image_item.setLevels(self._levels(self._shown(self.raw)))
        finally:
            self._setting_levels = False
        self._update_colorbar()

    def _levels_edited(self, *_):
        if not self._setting_levels:
            self.autoscale = False
            self._sync_controls()
            self._update_colorbar()

    def _sync_controls(self) -> None:
        drawn = self.effective_scaling()
        self.scale_buttons.set_current(drawn)
        self.scale_buttons.setEnabled(not np.iscomplexobj(self.raw) and self.cmap not in WRAPPED)
        for mode in (Scaling.LOG, Scaling.SQRT):
            self.scale_buttons.set_item_enabled(mode, not self.linear_only)
        note = ""
        if self.linear_only:
            note = "; this quantity is drawn linearly (Log and Sqrt do not apply)"
        elif self._signed:
            note = ("; the image has negative values: Sqrt clips them at 0, Log at "
                    f"10⁻{LOG_DECADES} of the maximum")
        self.scale_buttons.setToolTip("Intensity scaling (display only)" + note)
        label = "" if np.iscomplexobj(self.raw) else AXIS_LABELS.get(drawn, "")
        self.hist.item.axis.setLabel(label or None)
        self.cmap_combo.blockSignals(True)
        self.cmap_combo.setCurrentIndex(self.cmap_combo.findData(self.cmap))
        self.cmap_combo.blockSignals(False)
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
        self.scale_bar.pixel_size = self.view_pixel_size()
        self.scale_bar.units = self.units
        self.scale_bar.updateBar()

    # ------------------------------------------------------------------ cursor
    def _mouse_moved(self, pos) -> None:
        if self.raw is None or not self.vb.sceneBoundingRect().contains(pos):
            self.readout.setText("")
            self.k_readout.setText("")
            return
        p = self.vb.mapSceneToView(pos)
        row, col = (int(np.floor(v)) for v in self.view_to_pixel(p.x(), p.y()))
        self.show_value_at(row, col, p)

    def show_value_at(self, row: int, col: int, p=None) -> None:
        """The readout for image pixel ``(row, col)`` (``p``: the view point of a placed
        image)."""
        rows, cols = self.raw.shape[:2]
        if 0 <= row < rows and 0 <= col < cols:
            v = self.raw[row, col]
            text = (f"{abs(v):.4g}∠{np.degrees(np.angle(v)):.0f}°" if np.iscomplexobj(v)
                    else f"{float(v):.5g}")
            if self.value_units:
                text += f" {self.value_units}"
            ks = self.current_kspace()
            self.k_readout.setText(ks.text(row, col) if ks is not None else "")
            if self.transform is None or p is None:
                self.readout.setText(f"[y, x] = [{row}, {col}]   {text}")
            else:  # a placed image: where the cursor is on the view's grid (e.g. the scan)
                self.readout.setText(f"{self.placed_label} [y, x] = "
                                     f"[{int(np.floor(p.y()))}, {int(np.floor(p.x()))}]   {text}")
        else:
            self.readout.setText("")
            self.k_readout.setText("")

    @property
    def kspace(self):
        """Where the pixels sit in reciprocal space (:class:`~ptydy.core.units.KSpace`), or
        a callable giving it for the image on screen (``None``: not a k-space image). A
        pane with one has a second readout line, under the first: |k| in Å⁻¹ and the
        angle in mrad (its own line, so the panes keep their width)."""
        return self._kspace

    @kspace.setter
    def kspace(self, value) -> None:
        self._kspace = value
        self.k_readout.setVisible(value is not None)
        if value is None:
            self.k_readout.setText("")

    def current_kspace(self):
        """:attr:`kspace` for the image on screen (``None`` if it has none)."""
        ks = self.kspace
        if callable(ks):
            try:
                ks = ks()
            except Exception:  # a readout must never break the mouse handler
                ks = None
        return ks

    def restyle(self) -> None:
        t = theme.current()
        self.view.setBackground(t.image_bg)
        self.hist.setBackground(t.image_bg)
        self._update_stats()
