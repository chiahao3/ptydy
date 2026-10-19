"""Widgets of the inspector: the run header, the loss plot and the probe-mode strip."""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ...recon import folder as fo
from ...recon import probe as pr
from .. import theme
from .common import fmt_ago, fmt_duration, gray_qimage, label

STATE_COLORS = {fo.RUNNING: "#2fbf71", fo.STALLED: "#e0a030", fo.FAILED: "#e5534b"}
"""As the state chips (theme.py); other states are drawn in the theme's muted colour."""


def state_icon(state: str | None, size: int = 10) -> QtGui.QIcon:
    """A dot in the colour of a run's state (hollow when it is not running)."""
    color = QtGui.QColor(STATE_COLORS.get(state, theme.current().muted))
    dpr = 2
    pm = QtGui.QPixmap(size * dpr, size * dpr)
    pm.setDevicePixelRatio(dpr)
    pm.fill(QtCore.Qt.GlobalColor.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
    r = QtCore.QRectF(1.5, 1.5, size - 3, size - 3)
    if state in (fo.RUNNING, fo.FAILED, fo.STALLED):
        p.setPen(QtCore.Qt.PenStyle.NoPen)
        p.setBrush(color)
    else:
        p.setPen(QtGui.QPen(color, 1.4))
        p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
    p.drawEllipse(r)
    p.end()
    return QtGui.QIcon(pm)


def run_caption(run) -> str:
    """``v2 · Finished · iter 200/200`` for an :class:`~.session.OpenRun`."""
    st = run.status
    parts = [run.format_label.replace("PtyRAD ", "")] if run.format_label else []
    if st is not None:
        parts.append(st.label)
        if st.iteration is not None:
            parts.append(f"iter {st.iteration}" + (f"/{st.planned}" if st.planned else ""))
    elif run.wanted is not None and run.folder is None:
        parts.append("model file")
    return " · ".join(parts)


class Kpi(QtWidgets.QWidget):
    """A small caption over a value."""

    def __init__(self, caption: str, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.caption = label(caption.upper(), "kpiLabel")
        self.value = label("–", "kpiValue")
        lay.addWidget(self.caption)
        lay.addWidget(self.value)

    def set(self, text: str, tip: str = "") -> None:
        self.value.setText(text)
        self.setToolTip(tip)


class RunHeader(QtWidgets.QWidget):
    """Run name and path, format and state chips, and the numbers to check at a glance."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("runHeader")
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground, True)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(12, 6, 12, 6)
        lay.setSpacing(16)
        names = QtWidgets.QVBoxLayout()
        names.setSpacing(0)
        top = QtWidgets.QHBoxLayout()
        top.setSpacing(8)
        self.title = label("", "runTitle")
        self.title.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.title.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,
                                 QtWidgets.QSizePolicy.Policy.Preferred)
        self.format_chip = label("", "formatChip")
        self.state_chip = label("", "statusChip")
        top.addWidget(self.format_chip)
        top.addWidget(self.state_chip)
        top.addWidget(self.title, 1)
        self._top = top
        names.addLayout(top)
        self.path = label("", "paneInfo")
        self.path.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.path.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,
                                QtWidgets.QSizePolicy.Policy.Preferred)
        names.addWidget(self.path)
        lay.addLayout(names, 1)
        self.iteration = Kpi("Iteration")
        self.progress = QtWidgets.QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(4)
        self.progress.setFixedWidth(120)
        self.iteration.layout().addWidget(self.progress)
        self.loss = Kpi("Loss")
        self.speed = Kpi("Time / iter")
        self.eta = Kpi("Remaining")
        self.updated = Kpi("Updated")
        for k in (self.iteration, self.loss, self.speed, self.eta, self.updated):
            lay.addWidget(k)

    def set_compact(self) -> None:
        """One line: the chips and the path (a tab above has the name)."""
        self.title.hide()
        self._top.removeWidget(self.title)
        self._top.addWidget(self.path, 1)
        self.layout().setContentsMargins(12, 4, 12, 4)

    def set_run(self, title: str, path: str, fmt: str) -> None:
        self.title.setText(title)
        self.title.setToolTip(title)
        self.path.setText(path)
        self.path.setToolTip(path)
        self.format_chip.setText(fmt)
        self.format_chip.setVisible(bool(fmt))

    def set_status(self, st: fo.RunStatus | None, shown: int | None = None) -> None:
        if st is None:
            for k in (self.iteration, self.loss, self.speed, self.eta, self.updated):
                k.set("–")
            self.state_chip.hide()
            self.progress.hide()
            return
        self.state_chip.show()
        self.state_chip.setText(("● " if st.state == fo.RUNNING else "") + st.label)
        self.state_chip.setToolTip(st.message)
        self.state_chip.setProperty("state", st.state)
        self.state_chip.style().unpolish(self.state_chip)
        self.state_chip.style().polish(self.state_chip)
        it = "–" if st.iteration is None else str(st.iteration)
        text = f"{it} / {st.planned}" if st.planned else it
        tip = (f"Saved models up to iteration {st.saved_iteration}"
               if st.saved_iteration is not None else "No model saved yet")
        if shown is not None:
            tip += f"; showing iteration {shown}"
        self.iteration.set(text, tip)
        p = st.progress
        self.progress.setVisible(p is not None)
        if p is not None:
            self.progress.setRange(0, 1000)
            self.progress.setValue(int(1000 * p))
        self.loss.set("–" if st.loss is None else f"{st.loss:.5g}")
        spi = st.seconds_per_iter
        self.speed.set("–" if spi is None else (fmt_duration(spi) if spi >= 60 else f"{spi:.3g} s"),
                       "Wall-clock time between iterations (from the log's time stamps)"
                       + (f"; compute {st.compute_seconds_per_iter:.3g} s"
                          if st.compute_seconds_per_iter else ""))
        self.eta.set("done" if st.state == fo.FINISHED else fmt_duration(st.eta_s))
        self.updated.set(fmt_ago(st.updated))


class LossPlot(QtWidgets.QWidget):
    """Total loss per iteration (the log's, live), the saved iterations as dots and the
    iteration on screen as a line. Clicking jumps to the nearest saved iteration."""

    iteration_clicked = QtCore.Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.plot = pg.PlotWidget()
        self.plot.setMenuEnabled(False)
        self.plot.setLabel("bottom", "iteration")
        self.plot.setLabel("left", "total loss")
        self.plot.showGrid(x=True, y=True, alpha=0.2)
        self.curve = self.plot.plot([], [], pen=pg.mkPen(theme.current().accent, width=1.6))
        self.saved = pg.ScatterPlotItem(size=7, pen=None,
                                        brush=pg.mkBrush(theme.current().accent))
        self.plot.addItem(self.saved)
        self.cursor = pg.InfiniteLine(angle=90, pen=pg.mkPen(theme.current().muted, width=1,
                                                             style=QtCore.Qt.PenStyle.DashLine))
        self.plot.addItem(self.cursor, ignoreBounds=True)
        self.plot.scene().sigMouseClicked.connect(self._clicked)
        lay.addWidget(self.plot)
        self.saved_iterations: list[int] = []
        self.iterations = np.zeros(0)
        self.losses = np.zeros(0)
        self.restyle()

    def set_data(self, iterations, losses, saved: list[int], current: int | None) -> None:
        self.iterations = np.asarray(iterations, float)
        self.losses = np.asarray(losses, float)
        self.saved_iterations = list(saved)
        ok = np.isfinite(self.losses) & (self.losses > 0)
        log = bool(ok.any() and np.nanmax(self.losses[ok]) / np.nanmin(self.losses[ok]) > 20)
        self.plot.setLogMode(y=log)
        self.curve.setData(self.iterations[ok], self.losses[ok])
        if len(self.iterations):
            lut = dict(zip(self.iterations.astype(int), self.losses, strict=False))
            xs = [i for i in self.saved_iterations if i in lut]
            ys = [lut[i] for i in xs]
            self.saved.setData(xs, np.log10(ys) if log else ys)
        else:
            self.saved.setData([], [])
        self.set_current(current)

    def set_current(self, iteration: int | None) -> None:
        self.cursor.setVisible(iteration is not None)
        if iteration is not None:
            self.cursor.setValue(iteration)

    def _clicked(self, ev) -> None:
        if not self.saved_iterations:
            return
        p = self.plot.plotItem.vb.mapSceneToView(ev.scenePos())
        i = min(self.saved_iterations, key=lambda s: abs(s - p.x()))
        self.iteration_clicked.emit(int(i))

    def clear(self) -> None:
        self.set_data([], [], [], None)

    def restyle(self) -> None:
        t = theme.current()
        self.plot.setBackground(t.plot_bg)
        if t.plot_fg:
            for ax in ("left", "bottom"):
                self.plot.getAxis(ax).setPen(t.plot_fg)
                self.plot.getAxis(ax).setTextPen(t.plot_fg)


class ModeStrip(QtWidgets.QWidget):
    """One thumbnail per probe mode (|ψ| in real space) with its share of the intensity;
    clicking one selects it, *Σ* the incoherent sum."""

    mode_selected = QtCore.Signal(object)
    """An index, or ``None`` for the incoherent sum."""

    THUMB = 54

    def __init__(self, selectable: bool = True, parent=None):
        super().__init__(parent)
        self.selectable = selectable
        self.lay = QtWidgets.QHBoxLayout(self)
        self.lay.setContentsMargins(0, 0, 0, 0)
        self.lay.setSpacing(4)
        self.group = QtWidgets.QButtonGroup(self)
        self.group.setExclusive(True)
        self.buttons: dict = {}
        self.lay.addStretch(1)

    def set_modes(self, modes: np.ndarray, current=0) -> None:
        key = (modes.shape, float(np.abs(modes).sum()) if modes.size else 0.0)
        if key == getattr(self, "_key", None):  # same probe: keep the thumbnails
            self.set_current(current)
            return
        self._key = key
        for b in list(self.buttons.values()):
            self.group.removeButton(b)
            b.hide()  # deleteLater alone leaves it drawn under the new one until deleted
            b.deleteLater()
        self.buttons = {}
        while self.lay.count():
            self.lay.takeAt(0)
        powers = pr.mode_powers(modes)
        amp = np.abs(modes)
        keys: list = ([None] if len(modes) > 1 else []) + list(range(len(modes)))
        for key in keys:
            img = pr.incoherent_amplitude(modes) if key is None else amp[key]
            b = QtWidgets.QToolButton()
            b.setObjectName("modeThumb")
            b.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            b.setIcon(QtGui.QIcon(QtGui.QPixmap.fromImage(gray_qimage(img, "inferno"))))
            b.setIconSize(QtCore.QSize(self.THUMB, self.THUMB))
            b.setText("Σ all" if key is None else f"{key} · {100 * powers[key]:.1f}%")
            b.setToolTip("Incoherent sum of all modes" if key is None else
                         f"Mode {key}: {100 * powers[key]:.2f} % of the intensity")
            b.setCheckable(self.selectable)
            b.setAutoRaise(True)
            if self.selectable:
                self.group.addButton(b)
                b.clicked.connect(lambda *_, k=key: self.mode_selected.emit(k))
            self.lay.addWidget(b)
            self.buttons[key] = b
        self.lay.addStretch(1)
        self.set_current(current)

    def set_current(self, key) -> None:
        b = self.buttons.get(key)
        if b is not None and self.selectable:
            b.setChecked(True)
