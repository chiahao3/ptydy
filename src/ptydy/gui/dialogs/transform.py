"""Dataset ▸ Transform: crop, slice, sub-sample, bin, flip, transpose and reorder the axes
of the dataset on screen (:mod:`ptydy.core.transform`).

The dialog stays open next to the panes. While it is open, a box on the virtual-image
pane (scan) and one on the diffraction pane (detector) show the crop: drag them or their
handles, or type the ranges; with a step or bin, dots mark the positions kept (one per
output pixel, at the centre of its bin). Applying computes the result in the background;
the original stays open in its own tab (the default: a copy to go back to) or the result
takes its place (frees the original's memory).
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ...core.transform import (
    AXIS_NAMES,
    AxisCrop,
    Flips,
    Transform,
    parse_slice,
    result_dtype,
    slice_text,
    transform_calibration,
)
from ...io.base import is_memmap
from .. import theme
from ..widgets import destroy_item
from ..widgets.image_pane import ImagePane

if TYPE_CHECKING:
    from ..viewer import DataViewer

MAX_DOTS = 20000
"""More sampled positions than this are not drawn (they would hide the image)."""
SHORT_AXES = ("Scan rows", "Scan columns", "Detector rows", "Detector columns")


def format_bytes(n: float) -> str:
    for unit in ("B", "kB", "MB", "GB"):
        if abs(n) < 1000 or unit == "GB":
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.3g} {unit}"
        n /= 1000
    return f"{n:.3g} GB"


# ---------------------------------------------------------------------- crop box
class CropBox(QtCore.QObject):
    """A draggable crop rectangle on an image pane, snapped to whole pixels and kept
    inside the image, with dots at the sampled positions.

    Pixel ``(row, col)`` covers ``x ∈ [col, col+1]``, ``y ∈ [row, row+1]`` (as for the
    :class:`~ptydy.gui.widgets.selectors.Selector`)."""

    changed = QtCore.Signal(int, int, int, int)
    """``(row0, row1, col0, col1)`` while dragging."""

    def __init__(self, pane: ImagePane, shape: tuple[int, int], color: str):
        super().__init__()
        self.pane = pane
        self.shape = (int(shape[0]), int(shape[1]))
        nr, nc = self.shape
        pen = pg.mkPen(color, width=2, style=QtCore.Qt.PenStyle.DashLine)
        self.roi = pg.ROI((0, 0), (nc, nr), pen=pen, hoverPen=pg.mkPen("#ffffff", width=2),
                          handlePen=pg.mkPen(color, width=2),
                          maxBounds=QtCore.QRectF(0, 0, nc, nr),
                          translateSnap=True, scaleSnap=True, snapSize=1.0)
        for handle, center in (((0, 0), (1, 1)), ((1, 1), (0, 0)), ((1, 0), (0, 1)),
                               ((0, 1), (1, 0)), ((0.5, 0), (0.5, 1)), ((0.5, 1), (0.5, 0)),
                               ((0, 0.5), (1, 0.5)), ((1, 0.5), (0, 0.5))):
            self.roi.addScaleHandle(handle, center)
        self.roi.setZValue(50)
        self.roi.sigRegionChanged.connect(self._moved)
        self.dots = pg.ScatterPlotItem(size=4, pen=None, brush=pg.mkBrush(color),
                                       pxMode=True)
        self.dots.setZValue(49)
        pane.vb.addItem(self.roi)
        pane.vb.addItem(self.dots)
        self._quiet = False

    def region(self) -> tuple[int, int, int, int]:
        """``(row0, row1, col0, col1)``: whole pixels, inside the image, at least one."""
        nr, nc = self.shape
        x, y = self.roi.pos()
        w, h = self.roi.size()
        c0 = int(np.clip(round(x), 0, nc - 1))
        r0 = int(np.clip(round(y), 0, nr - 1))
        c1 = int(np.clip(round(x + w), c0 + 1, nc))
        r1 = int(np.clip(round(y + h), r0 + 1, nr))
        return r0, r1, c0, c1

    def set_region(self, r0: int, r1: int, c0: int, c1: int) -> None:
        self._quiet = True
        try:
            self.roi.setPos((c0, r0), update=False)
            self.roi.setSize((c1 - c0, r1 - r0))
        finally:
            self._quiet = False

    def set_sampling(self, rows: AxisCrop, cols: AxisCrop) -> None:
        """Dots at the output pixels' centres when there is a step or bin."""
        nr, nc = self.shape
        if all(c.step == 1 and c.bin == 1 for c in (rows, cols)):
            self.dots.setData([], [])
            return
        ys, xs = (_centres(c, n) for c, n in ((rows, nr), (cols, nc)))
        if ys.size * xs.size > MAX_DOTS or ys.size * xs.size == 0:
            self.dots.setData([], [])
            return
        gx, gy = np.meshgrid(xs, ys)
        self.dots.setData(gx.ravel(), gy.ravel())

    def _moved(self) -> None:
        if not self._quiet:
            self.changed.emit(*self.region())

    def remove(self) -> None:
        for item in (self.roi, self.dots):
            self.pane.vb.removeItem(item)
            destroy_item(item)  # not left to the garbage collector (a segfault)


def _centres(crop: AxisCrop, n: int) -> np.ndarray:
    start, stop, step = crop.resolved(n)
    samples = np.arange(start, stop, step, dtype=np.float64)
    b = max(crop.bin, 1)
    if samples.size == 0:
        return samples
    return samples.reshape(-1, b).mean(axis=1) + 0.5


# ---------------------------------------------------------------------- dialog
class _AxisRow:
    """The controls of one axis: slice text, start, stop, step, bin and the length."""

    def __init__(self, n: int):
        self.n = n
        self.text = QtWidgets.QLineEdit(":")
        self.text.setToolTip("Python slice: start:stop:step, e.g. 10:100, ::2, or one index")
        self.text.setMinimumWidth(96)
        self.start = _spin(0, n - 1, 0, "First index kept")
        self.stop = _spin(1, n, n, "One past the last index kept")
        self.step = _spin(1, n, 1, "Keep every step-th index (sub-sampling)")
        self.bin = _spin(1, n, 1, "Sum this many neighbours into one pixel (binning)")
        self.length = QtWidgets.QLabel(str(n))
        self.length.setMinimumWidth(40)
        self.spins = (self.start, self.stop, self.step, self.bin)

    def crop(self) -> AxisCrop:
        stop = self.stop.value()
        return AxisCrop(self.start.value(), None if stop >= self.n else stop,
                        self.step.value(), self.bin.value())

    def set_crop(self, crop: AxisCrop) -> None:
        start, stop, step = slice(crop.start, crop.stop, crop.step).indices(self.n)
        for spin, v in zip(self.spins, (start, stop, step, crop.bin), strict=True):
            spin.blockSignals(True)
            spin.setValue(v)
            spin.blockSignals(False)
        self.text.setText(slice_text(start, max(stop, start + 1), step, self.n))


def _spin(lo: int, hi: int, value: int, tip: str) -> QtWidgets.QSpinBox:
    s = QtWidgets.QSpinBox()
    s.setRange(lo, max(lo, hi))
    s.setValue(value)
    s.setToolTip(tip)
    s.setKeyboardTracking(False)
    s.setMinimumWidth(72)
    return s


class TransformDialog(QtWidgets.QDialog):
    def __init__(self, viewer: DataViewer):
        super().__init__(viewer)
        self.viewer = viewer
        self.datacube = dc = viewer.datacube
        assert dc is not None
        self.setWindowTitle(f"Transform — {dc.name}")
        self.setModal(False)
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)  # a child of the viewer
        self._syncing = False
        self._closed = False
        self._error: str | None = None
        lay = QtWidgets.QVBoxLayout(self)

        # ---- crop / slice / sub-sample / bin
        box = QtWidgets.QGroupBox("Crop, slice, sub-sample, bin")
        grid = QtWidgets.QGridLayout(box)
        for col, title in enumerate(("", "Slice", "Start", "Stop", "Step", "Bin", "→")):
            lab = QtWidgets.QLabel(title)
            lab.setObjectName("sectionTitle")
            grid.addWidget(lab, 0, col)
        self.rows: list[_AxisRow] = []
        for i, (name, n) in enumerate(zip(SHORT_AXES, dc.shape, strict=True)):
            row = _AxisRow(n)
            grid.addWidget(QtWidgets.QLabel(f"{name} ({n})"), i + 1, 0)
            grid.addWidget(row.text, i + 1, 1)
            for j, spin in enumerate(row.spins):
                grid.addWidget(spin, i + 1, 2 + j)
                spin.valueChanged.connect(lambda *_, r=row: self._spins_edited(r))
            grid.addWidget(row.length, i + 1, 6)
            row.text.editingFinished.connect(lambda r=row: self._text_edited(r))
            self.rows.append(row)
        hint = QtWidgets.QLabel("Drag the dashed boxes on the images to crop; dots mark the "
                                "positions kept.")
        hint.setObjectName("hint")
        hint.setWordWrap(True)
        grid.addWidget(hint, 5, 0, 1, 7)
        lay.addWidget(box)

        # ---- flips and transposes
        box = QtWidgets.QGroupBox("Flip and transpose")
        grid = QtWidgets.QGridLayout(box)
        self.flips: dict[str, dict[str, QtWidgets.QCheckBox]] = {}
        for i, space in enumerate(("scan", "detector")):
            grid.addWidget(QtWidgets.QLabel(space.capitalize()), i, 0)
            self.flips[space] = {}
            for j, (key, label, tip) in enumerate((
                    ("ud", "Flip ↕", "Reverse the rows (up/down)"),
                    ("lr", "Flip ↔", "Reverse the columns (left/right)"),
                    ("transpose", "Transpose", "Swap rows and columns"))):
                c = QtWidgets.QCheckBox(label)
                c.setToolTip(tip)
                c.toggled.connect(lambda *_: self._changed())
                grid.addWidget(c, i, 1 + j)
                self.flips[space][key] = c
        lay.addWidget(box)

        # ---- axis order
        box = QtWidgets.QGroupBox("Axis order (applied last)")
        grid = QtWidgets.QGridLayout(box)
        self.order: list[QtWidgets.QComboBox] = []
        for i, name in enumerate(SHORT_AXES):
            grid.addWidget(QtWidgets.QLabel(f"{name} ←"), i // 2, 2 * (i % 2))
            c = QtWidgets.QComboBox()
            for k, src in enumerate(AXIS_NAMES):
                c.addItem(f"{k}: {src}", k)
            c.setCurrentIndex(i)
            c.currentIndexChanged.connect(lambda *_: self._changed())
            grid.addWidget(c, i // 2, 2 * (i % 2) + 1)
            self.order.append(c)
        lay.addWidget(box)

        # ---- result and the original
        self.summary = QtWidgets.QLabel()
        self.summary.setWordWrap(True)
        lay.addWidget(self.summary)
        self.notes = QtWidgets.QLabel()
        self.notes.setWordWrap(True)
        self.notes.setObjectName("readerNotes")
        lay.addWidget(self.notes)
        box = QtWidgets.QGroupBox("The original")
        v = QtWidgets.QVBoxLayout(box)
        self.keep_button = QtWidgets.QRadioButton()
        self.replace_button = QtWidgets.QRadioButton()
        self.keep_button.setChecked(True)
        for b in (self.keep_button, self.replace_button):
            v.addWidget(b)
            b.toggled.connect(lambda *_: self._changed())
        lay.addWidget(box)

        buttons = QtWidgets.QDialogButtonBox()
        role = QtWidgets.QDialogButtonBox.ButtonRole
        self.apply_button = buttons.addButton("Apply", role.AcceptRole)
        self.reset_button = buttons.addButton("Reset", role.ResetRole)
        close = buttons.addButton(QtWidgets.QDialogButtonBox.StandardButton.Close)
        self.apply_button.clicked.connect(self._apply)
        self.reset_button.clicked.connect(lambda: self.set_transform(Transform()))
        close.clicked.connect(self.close)
        lay.addWidget(buttons)

        # ---- boxes on the panes
        color = theme.current().accent
        self.boxes: dict[str, CropBox] = {}
        vp = viewer.virtual_pane
        if (not viewer._virtual_from_plugin and vp.raw is not None
                and tuple(vp.raw.shape[:2]) == dc.scan_shape and vp.transform is None):
            self.boxes["scan"] = CropBox(vp, dc.scan_shape, "#40c0f0")
        self.boxes["detector"] = CropBox(viewer.diffraction_pane, dc.det_shape, color)
        for space, box in self.boxes.items():
            box.changed.connect(lambda *r, s=space: self._box_moved(s, r))
        self._changed()

    # ------------------------------------------------------------------ state
    def transform(self) -> Transform:
        return Transform(
            crop=tuple(r.crop() for r in self.rows),  # type: ignore[arg-type]
            scan=Flips(**{k: c.isChecked() for k, c in self.flips["scan"].items()}),
            det=Flips(**{k: c.isChecked() for k, c in self.flips["detector"].items()}),
            permutation=self.permutation())

    def permutation(self) -> tuple[int, int, int, int]:
        return tuple(int(c.currentData()) for c in self.order)  # type: ignore[return-value]

    def set_permutation(self, p) -> None:
        self._syncing = True
        try:
            for c, k in zip(self.order, p, strict=True):
                c.setCurrentIndex(int(k))
        finally:
            self._syncing = False
        self._changed()

    def set_transform(self, t: Transform) -> None:
        self._syncing = True
        try:
            for row, crop in zip(self.rows, t.crop, strict=True):
                row.set_crop(crop)
            for space, flips in (("scan", t.scan), ("detector", t.det)):
                for key, c in self.flips[space].items():
                    c.setChecked(getattr(flips, key))
            for c, k in zip(self.order, t.permutation, strict=True):
                c.setCurrentIndex(int(k))
            self._error = None
        finally:
            self._syncing = False
        self._changed()

    @property
    def keep_original(self) -> bool:
        return self.keep_button.isChecked()

    # ------------------------------------------------------------------ edits
    def _spins_edited(self, row: _AxisRow) -> None:
        if self._syncing:
            return
        self._error = None
        start, stop, step = row.start.value(), row.stop.value(), row.step.value()
        row.text.setText(slice_text(start, max(stop, start + 1), step, row.n)
                         if stop > start else f"{start}:{stop}")
        self._changed()

    def _text_edited(self, row: _AxisRow) -> None:
        if self._closed:
            return
        try:
            start, stop, step = parse_slice(row.text.text(), row.n)
        except ValueError as e:
            self._error = f"{SHORT_AXES[self.rows.index(row)]}: {e}"
            self._changed()
            return
        self._error = None
        row.set_crop(AxisCrop(start, stop, step, row.bin.value()))
        self._changed()

    def _box_moved(self, space: str, region) -> None:
        r0, r1, c0, c1 = region
        a = 0 if space == "scan" else 2
        self._syncing = True
        try:
            for row, (lo, hi) in ((self.rows[a], (r0, r1)), (self.rows[a + 1], (c0, c1))):
                old = row.crop()
                row.set_crop(AxisCrop(lo, hi, old.step, old.bin))
            self._error = None
        finally:
            self._syncing = False
        self._changed(moving=space)

    def _changed(self, moving: str | None = None) -> None:
        if self._syncing or self._closed:  # an edit finishing as the dialog closes
            return
        dc = self.datacube
        t = self.transform()
        error = self._error
        if error is None:
            try:
                out_shape = t.output_shape(dc.shape)
            except ValueError as e:
                error = str(e)
        for i, row in enumerate(self.rows):
            try:
                row.length.setText(str(t.crop[i].length(row.n)))
            except ValueError:
                row.length.setText("–")
        for space, box in self.boxes.items():
            a = 0 if space == "scan" else 2
            rows, cols = t.crop[a], t.crop[a + 1]
            if space != moving:  # the box being dragged is where the user puts it
                (r0, r1, _), (c0, c1, _) = (
                    slice(c.start, c.stop, c.step).indices(n)
                    for c, n in ((rows, box.shape[0]), (cols, box.shape[1])))
                if r1 > r0 and c1 > c0:
                    box.set_region(r0, r1, c0, c1)
            try:
                box.set_sampling(rows, cols)
            except ValueError:
                box.set_sampling(AxisCrop(), AxisCrop())
        if error is not None:
            self.summary.setText(f"<span style='color:#e05050'>{error}</span>")
            self.notes.setText("")
            self.apply_button.setEnabled(False)
            self._memory_texts(None)
            return
        dtype = result_dtype(dc.data.dtype, t)
        nbytes = int(np.prod(out_shape)) * dtype.itemsize
        self.result_bytes = nbytes
        identity = t.is_identity(dc.shape)
        self.summary.setText(
            "No change yet." if identity else
            f"Result: scan {out_shape[0]} × {out_shape[1]}, detector {out_shape[2]} × "
            f"{out_shape[3]}, {dtype}, {format_bytes(nbytes)}<br>"
            f"<i>{t.describe(dc.shape)}</i>")
        _, notes = transform_calibration(dc.calibration, t, dc.shape)
        self.notes.setText("\n".join(notes))
        self.apply_button.setEnabled(not identity)
        self._memory_texts(nbytes)

    def _memory_texts(self, nbytes: int | None) -> None:
        dc = self.datacube
        extra = "" if nbytes is None else f" (+{format_bytes(nbytes)} in memory)"
        self.keep_button.setText(f"Keep it open: the result opens in a new tab{extra}")
        if is_memmap(dc.data):
            freed = "its file stays on disk; reopen it to go back"
        elif dc.source is not None and Path(dc.source).exists() \
                and not dc.metadata.get("transforms"):
            freed = f"frees {format_bytes(dc.nbytes)}; reopen the file to go back"
        else:  # made in memory, or an earlier transform's result: no file holds it
            freed = f"frees {format_bytes(dc.nbytes)}; it cannot be brought back"
        self.replace_button.setText(f"Replace it: the result takes its tab ({freed})")

    # ------------------------------------------------------------------ apply / close
    def _apply(self) -> None:
        if self.apply_button.isEnabled():
            self.viewer.apply_transform(self.transform(), keep_original=self.keep_original)

    def _cleanup(self) -> None:
        """Take the boxes off the panes and let go of the dataset (it may be closed next)."""
        self._closed = True
        self.datacube = None
        for box in self.boxes.values():
            try:
                box.remove()
            except RuntimeError:  # the pane went first (the window closing)
                pass
        self.boxes = {}
        if self.viewer.transform_dialog is self:
            self.viewer.transform_dialog = None

    def done(self, r: int) -> None:
        self._cleanup()
        super().done(r)

    def closeEvent(self, e) -> None:
        self._cleanup()
        super().closeEvent(e)

