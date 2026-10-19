"""Small pieces shared by the inspector's views."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ...recon.folder import ReconFolder
from ..widgets.image_pane import COLORMAPS, CYCLIC, GRAY_2PI, colormap

if TYPE_CHECKING:
    from ...recon.model import ReconModel

PHASE_COLORMAPS = COLORMAPS + (GRAY_2PI, CYCLIC)
UNITS = "A"
"""PtyRAD's length unit is Å (the scale bar writes "Å")."""


@dataclass
class Context:
    """What a view needs besides the model on screen."""

    folder: ReconFolder | None = None
    first: ReconModel | None = None
    """The first saved model (initial probe / positions where the file has none)."""
    iteration: int | None = None
    previous: ReconModel | None = None
    """The model saved before the one on screen, if it is in the cache."""
    previous_iteration: int | None = None
    """Its iteration (``None``: the model on screen is the first saved one)."""
    request_previous: object = None
    """Callable that reads the previous model (the view is updated when it arrives)."""


class DisplayMemory:
    """One display (scaling, colour map, Auto, levels) per kind of image a pane shows,
    e.g. per (space, quantity): switching from a square-rooted amplitude to a phase
    takes the phase's own display (its defaults the first time), and switching back
    restores the amplitude's. ``defaults(key)`` gives a :meth:`ImagePane.display_state`."""

    def __init__(self, pane, defaults):
        self.pane = pane
        self.defaults = defaults
        self.key = None
        self.saved: dict = {}

    def use(self, key) -> bool:
        """Give the pane the display of ``key``; True if it changed."""
        if key == self.key:
            return False
        if self.key is not None:
            self.saved[self.key] = self.pane.display_state()
        self.pane.apply_display(self.saved.get(key) or self.defaults(key))
        self.key = key
        return True


class View(QtWidgets.QWidget):
    """A tab of the inspector. ``show_model`` is called when the model changes and the
    tab is on screen (or when it comes on screen with a newer model)."""

    title = ""

    def show_model(self, model: ReconModel, ctx: Context) -> None:  # pragma: no cover
        raise NotImplementedError

    def clear(self) -> None:
        """No run open."""

    def set_controls_visible(self, on: bool) -> None:
        """The ribbon's *Controls* toggle (pane footers)."""


def label(text: str, name: str = "paneLabel") -> QtWidgets.QLabel:
    lab = QtWidgets.QLabel(text)
    lab.setObjectName(name)
    return lab


def hbox(*widgets, spacing: int = 6, stretch: bool = False) -> QtWidgets.QWidget:
    w = QtWidgets.QWidget()
    lay = QtWidgets.QHBoxLayout(w)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(spacing)
    for x in widgets:
        if isinstance(x, int):
            lay.addSpacing(x)
        else:
            lay.addWidget(x)
    if stretch:
        lay.addStretch(1)
    return w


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


def rgba_from_qimage(img: QtGui.QImage) -> np.ndarray:
    """``(H, W, 4)`` uint8 of a QImage."""
    img = img.convertToFormat(QtGui.QImage.Format.Format_RGBA8888)
    h, w = img.height(), img.width()
    ptr = img.constBits()
    arr = np.frombuffer(ptr, np.uint8, count=img.sizeInBytes()).reshape(h, img.bytesPerLine())
    return arr[:, : 4 * w].reshape(h, w, 4).copy()


def fmt_duration(seconds: float | None) -> str:
    if seconds is None or not np.isfinite(seconds):
        return "–"
    s = int(round(seconds))
    if s < 60:
        return f"{s} s"
    m, s = divmod(s, 60)
    if m < 60:
        return f"{m} min {s:02d} s"
    h, m = divmod(m, 60)
    return f"{h} h {m:02d} min"


def fmt_ago(t: float | None, now: float | None = None) -> str:
    if t is None:
        return "–"
    d = (time.time() if now is None else now) - t
    if d < 5:
        return "just now"
    if d < 90:
        return f"{d:.0f} s ago"
    if d < 5400:
        return f"{d / 60:.0f} min ago"
    if d < 172800:
        return f"{d / 3600:.1f} h ago"
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(t))


def fmt_value(v) -> str:
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:.6g}"
    return str(v)


def set_busy_cursor(on: bool) -> None:
    app = QtWidgets.QApplication.instance()
    if app is None:
        return
    if on:
        app.setOverrideCursor(QtCore.Qt.CursorShape.BusyCursor)
    else:
        app.restoreOverrideCursor()
