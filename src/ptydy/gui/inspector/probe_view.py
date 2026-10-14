"""The probe tab: probe modes in real or Fourier space, the probe propagated through z in
an orthogonal view, and the fitted aberrations.

- *Space* real / Fourier, *Show* amplitude / intensity / phase / complex (hue = phase),
  and the mode strip under the image (one mode, or *Σ all* = the incoherent sum). The
  Fourier phase is PtyRAD's ``-arg psi_k`` (reads as χ), blank outside the aperture.
- *Propagate* computes ``sqrt(sum_m |psi_m(z)|^2)`` over a z range (default: the sample
  and the focus, as PtyRAD v2's probe-propagation figure) and shows it as xy / xz / yz
  sections; the entrance (z = 0) and exit (z = thickness) of the sample and the focus
  are marked on the sections.
- *Aberrations* (the drawer on the right) fits χ to one mode
  (:func:`ptydy.recon.aberrations.fit_aberrations`): the coefficients (Krivanek Cartesian,
  with magnitude and angle), the fitted χ and the residual, the PtyRAD params to copy,
  and the coefficients over every saved iteration (*Track*). For a v2 aberration probe
  the coefficients PtyRAD optimised are shown next to the fit.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ...recon import aberrations as ab
from ...recon import probe as pr
from ...recon.model import ReconModel, open_model
from .. import theme
from ..widgets.image_pane import GRAY_2PI, ImagePane, Segmented
from ..widgets.ortho import OrthoView
from ..widgets.ribbon import tool_button
from ..workers import run_async
from .common import PHASE_COLORMAPS, UNITS, Context, View, hbox, label
from .widgets import ModeStrip

QUANTITIES = (("Amplitude", "amplitude"), ("Intensity", "intensity"), ("Phase", "phase"),
              ("Complex", "complex"))
TRACKED = ("C10", "C12", "C21", "C23", "C30")


def aperture_box(support: np.ndarray, margin: float = 0.2) -> tuple[slice, slice]:
    """Slices of the k grid around the aperture (with ``margin`` of its size each side):
    the aperture is a small disk in the middle of the Fourier window."""
    rows, cols = np.nonzero(support)
    if not len(rows):
        return slice(None), slice(None)
    out = []
    for idx, n in ((rows, support.shape[0]), (cols, support.shape[1])):
        lo, hi = int(idx.min()), int(idx.max()) + 1
        pad = max(2, int(margin * (hi - lo)))
        out.append(slice(max(lo - pad, 0), min(hi + pad, n)))
    return tuple(out)


class PropagationControls(QtWidgets.QWidget):
    changed = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        self.z0 = QtWidgets.QDoubleSpinBox()
        self.z1 = QtWidgets.QDoubleSpinBox()
        for s in (self.z0, self.z1):
            s.setRange(-1e6, 1e6)
            s.setDecimals(1)
            s.setSuffix(" Å")
            s.setSingleStep(10.0)
            s.setKeyboardTracking(False)
            s.valueChanged.connect(lambda *_: self._edited())
        self.steps = QtWidgets.QSpinBox()
        self.steps.setRange(5, 401)
        self.steps.setValue(81)
        self.steps.setSuffix(" planes")
        self.steps.setKeyboardTracking(False)
        self.steps.valueChanged.connect(lambda *_: self._edited())
        self.auto = tool_button("Auto", None, checkable=True,
                                tip="z range from the sample thickness and the focus")
        self.auto.setObjectName("chipButton")
        self.auto.setChecked(True)
        self.auto.toggled.connect(lambda on: self.changed.emit() if on else None)
        for w in (label("z"), self.z0, label("to"), self.z1, self.steps, self.auto):
            lay.addWidget(w)
        lay.addStretch(1)
        self._setting = False

    def _edited(self) -> None:
        if self._setting:
            return
        self.auto.blockSignals(True)
        self.auto.setChecked(False)
        self.auto.blockSignals(False)
        self.changed.emit()

    def set_range(self, lo: float, hi: float) -> None:
        self._setting = True
        self.z0.setValue(lo)
        self.z1.setValue(hi)
        self._setting = False

    def z(self) -> np.ndarray:
        return np.linspace(self.z0.value(), self.z1.value(), self.steps.value())


class AberrationPanel(QtWidgets.QFrame):
    """The fit controls, table, χ / residual maps and the trajectory over iterations."""

    fitted = QtCore.Signal(object)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("drawer")
        self.setMinimumWidth(360)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(8, 6, 8, 8)
        lay.setSpacing(6)
        lay.addWidget(label("Aberration fit", "paneTitle"))
        self.order = QtWidgets.QSpinBox()
        self.order.setRange(1, 5)
        self.order.setValue(3)
        self.order.setToolTip("Highest radial order (1: C10, C12; 2: + C21, C23; 3: + C30, "
                              "C32, C34; ...)")
        self.mode = QtWidgets.QComboBox()
        self.mode.setToolTip("The probe mode to fit (the strongest by default)")
        self.threshold = QtWidgets.QDoubleSpinBox()
        self.threshold.setRange(0.02, 0.9)
        self.threshold.setSingleStep(0.05)
        self.threshold.setValue(0.25)
        self.threshold.setToolTip("Aperture: |ψ(k)| above this fraction of its maximum")
        self.fit_button = QtWidgets.QPushButton("Fit")
        self.fit_button.setProperty("primary", True)
        self.fit_button.clicked.connect(lambda *_: self.fit_now())
        lay.addWidget(hbox(label("Order"), self.order, label("Mode"), self.mode,
                           label("Aperture >"), self.threshold, self.fit_button))
        self.summary = label("", "paneStats")
        self.summary.setWordWrap(True)
        # a wrapped label in a layout gets one line's height unless told otherwise
        self.summary.setMinimumHeight(3 * self.summary.fontMetrics().lineSpacing() + 4)
        self.summary.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop
                                  | QtCore.Qt.AlignmentFlag.AlignLeft)
        lay.addWidget(self.summary)
        self.table = QtWidgets.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Term", "Value (Å)", "|C| (Å)", "φ (°)"])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeMode.Stretch)
        lay.addWidget(self.table, 2)
        maps = QtWidgets.QHBoxLayout()
        self.chi_pane = ImagePane("χ fitted", cmap=GRAY_2PI, colormaps=PHASE_COLORMAPS)
        self.res_pane = ImagePane("Residual", cmap="gray", percentiles=(0.0, 100.0))
        for p in (self.chi_pane, self.res_pane):
            p.set_controls_visible(False)
            p.setMinimumHeight(170)
            maps.addWidget(p)
        lay.addLayout(maps, 2)
        self.copy_button = tool_button("Copy as PtyRAD params", self.copy_yaml,
                                       tip="probe_aberrations: {C10: ..., ...} to paste into "
                                           "a params file")
        self.track_button = tool_button("Track over iterations", self.track,
                                        tip="Fit every saved iteration and plot the "
                                            "coefficients")
        for b in (self.copy_button, self.track_button):
            b.setObjectName("chipButton")
        lay.addWidget(hbox(self.copy_button, self.track_button, stretch=True))
        self.track_plot = pg.PlotWidget()
        self.track_plot.setMenuEnabled(False)
        self.track_plot.setLabel("bottom", "iteration")
        self.track_plot.setLabel("left", "|C| (Å)")
        self.track_plot.addLegend(offset=(5, 5))
        self.track_plot.setMinimumHeight(150)
        self.track_plot.hide()
        lay.addWidget(self.track_plot, 2)

        self.model: ReconModel | None = None
        self.ctx = Context()
        self.result: ab.AberrationFit | None = None
        self.track_result: dict[int, dict[str, float]] = {}
        self.busy = False
        self.restyle()

    def set_model(self, model: ReconModel, ctx: Context) -> None:
        n_changed = self.model is None or self.model.n_pmodes != model.n_pmodes
        self.model, self.ctx = model, ctx
        if n_changed:
            self.mode.blockSignals(True)
            self.mode.clear()
            self.mode.addItem("strongest", None)
            for i in range(model.n_pmodes):
                self.mode.addItem(str(i), i)
            self.mode.blockSignals(False)
        if self.isVisible():
            self.fit_now()

    def fit_now(self) -> None:
        m = self.model
        if m is None or m.probe is None or not m.dx or not m.lambd or self.busy:
            return
        self.busy = True
        self.fit_button.setEnabled(False)
        self.summary.setText("Fitting…")
        run_async(ab.fit_aberrations, m.probe, m.dx, m.lambd, self.order.value(),
                  self.mode.currentData(), self.threshold.value(),
                  on_done=self._fitted, on_error=self._failed)

    def _failed(self, msg: str) -> None:
        self.busy = False
        self.fit_button.setEnabled(True)
        self.summary.setText("Fit failed: " + msg.strip().splitlines()[-1])

    def _fitted(self, fit: ab.AberrationFit) -> None:
        self.busy = False
        self.fit_button.setEnabled(True)
        self.result = fit
        saved = {}
        if self.model is not None and self.model.aberrations:
            k = fit.mode if fit.mode < len(self.model.aberrations) else 0
            saved = self.model.aberrations[k]
        cols = ["Term", "Value (Å)", "|C| (Å)", "φ (°)"] + (["PtyRAD (Å)"] if saved else [])
        self.table.setColumnCount(len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        rows = fit.rows()
        self.table.setRowCount(len(rows))
        polar_seen = set()
        for r, (name, value, mag, ang) in enumerate(rows):
            n, m_, _ = ab.parse_name(name)
            key = f"C{n}{m_}"
            first = key not in polar_seen
            polar_seen.add(key)
            cells = [name, f"{value:.4g}", f"{mag:.4g}" if first else "",
                     (f"{ang:.1f}" if m_ else "") if first else ""]
            if saved:
                cells.append(f"{saved[name]:.4g}" if name in saved else "")
            for c, text in enumerate(cells):
                item = QtWidgets.QTableWidgetItem(text)
                if c:
                    item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignRight
                                          | QtCore.Qt.AlignmentFlag.AlignVCenter)
                self.table.setItem(r, c, item)
        oy, ox = fit.probe_offset
        self.summary.setText(
            f"Mode {fit.mode} ({100 * fit.mode_power:.1f} % of the intensity) · aperture "
            f"{fit.alpha_mrad:.3g} mrad · phase RMS {fit.phase_rms:.3f} rad · fidelity "
            f"{fit.fidelity:.4f} · defocus {fit.defocus:.4g} Å · offset [y, x] = "
            f"[{oy:.3g}, {ox:.3g}] Å" + ("".join(f"\n⚠ {n}" for n in fit.notes)))
        x0, x1 = fit.k_extent_mrad[:2]
        mrad = (x1 - x0) / fit.chi.shape[1]  # one k pixel
        crop = aperture_box(fit.support)
        chi = np.where(fit.support, fit.chi, np.nan)[crop]
        self.chi_pane.set_image(chi, reset=True, pixel_size=mrad, units="mrad")
        self.res_pane.set_image(fit.residual[crop], reset=True, pixel_size=mrad, units="mrad")
        self.res_pane.set_fixed_levels(-np.pi / 2, np.pi / 2)
        self.fitted.emit(fit)

    def copy_yaml(self) -> None:
        if self.result is not None:
            QtWidgets.QApplication.clipboard().setText(self.result.as_ptyrad_yaml())

    def track(self) -> None:
        folder = self.ctx.folder
        if folder is None or not folder.iterations or self.model is None:
            return
        paths = [(it, str(folder.model_path(it))) for it in folder.iterations]
        order, mode, thr = self.order.value(), self.mode.currentData(), self.threshold.value()
        self.track_button.setEnabled(False)
        self.track_button.setText("Tracking…")

        def work(progress=None):
            out = {}
            for i, (it, p) in enumerate(paths):
                m = open_model(p, arrays=False)  # the probe only
                if m.probe is None or not m.dx or not m.lambd:
                    continue
                fit = ab.fit_aberrations(m.probe, m.dx, m.lambd, order, mode, thr)
                out[it] = {k: v[0] for k, v in fit.polar().items()}
                if progress is not None:
                    progress(i + 1, len(paths))
            return out

        run_async(work, on_done=self._tracked, on_error=self._track_failed,
                  on_progress=lambda i, n: self.track_button.setText(f"Tracking… {i}/{n}"))

    def _track_failed(self, msg: str) -> None:
        self.track_button.setEnabled(True)
        self.track_button.setText("Track over iterations")
        self.summary.setText("Tracking failed: " + msg.strip().splitlines()[-1])

    def _tracked(self, result: dict) -> None:
        self.track_button.setEnabled(True)
        self.track_button.setText("Track over iterations")
        self.track_result = result
        self.track_plot.clear()
        self.track_plot.show()
        its = sorted(result)
        for i, key in enumerate(TRACKED):
            ys = [result[it].get(key) for it in its]
            if any(y is None for y in ys):
                continue
            pen = pg.mkPen(pg.intColor(i, hues=len(TRACKED)), width=1.6)
            self.track_plot.plot(its, np.abs(ys), pen=pen, symbol="o", symbolSize=4,
                                 symbolBrush=pen.color(), name=key)
        self.track_plot.setLogMode(y=True)

    def restyle(self) -> None:
        self.track_plot.setBackground(theme.current().plot_bg)


class ProbeView(View):
    title = "Probe"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.space = "real"
        self.quantity = "amplitude"
        self.mode: int | None = 0
        self.depth = "plane"
        self.model: ReconModel | None = None
        self.ctx = Context()
        self._prop_key = None
        self._prop_busy = False
        self._auto_mode = False
        self.focus_z: float | None = None
        self.prop_z: np.ndarray | None = None

        outer = QtWidgets.QHBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)
        self.split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        outer.addWidget(self.split)
        left = QtWidgets.QWidget()
        ll = QtWidgets.QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ll.setSpacing(0)
        self.stack = QtWidgets.QStackedWidget()
        self.pane = ImagePane("Probe", cmap="inferno", percentiles=(0.0, 100.0),
                              colormaps=PHASE_COLORMAPS)
        self.ortho = OrthoView("Probe through z")
        self.ortho.set_colormap("inferno")
        self.stack.addWidget(self.pane)
        self.stack.addWidget(self.ortho)
        ll.addWidget(self.stack, 1)
        self.strip = ModeStrip(selectable=True)
        self.strip.mode_selected.connect(self.set_mode)
        ll.addWidget(self.strip)
        self.split.addWidget(left)
        self.aberrations = AberrationPanel()
        self.aberrations.hide()
        self.split.addWidget(self.aberrations)
        self.split.setStretchFactor(0, 3)
        self.split.setStretchFactor(1, 2)

        self.space_buttons = Segmented([("Real space", "real"), ("Fourier space", "fourier")])
        self.space_buttons.picked.connect(self.set_space)
        self.quantity_buttons = Segmented(QUANTITIES, tips={
            "phase": "Real space: arg ψ. Fourier space: -arg ψ(k), which reads as χ "
                     "(PtyRAD's convention), blank outside the aperture. With Σ all "
                     "selected, the strongest mode's phase",
            "complex": "Hue = phase, brightness = amplitude"})
        self.quantity_buttons.picked.connect(self.set_quantity)
        self.depth_buttons = Segmented([("Plane", "plane"), ("Propagate (3D)", "propagate")],
                                       tips={"propagate": "The incoherent probe propagated "
                                                          "through z, as xy / xz / yz sections"})
        self.depth_buttons.picked.connect(self.set_depth)
        self.pane.add_control(self.space_buttons, "Space")
        self.pane.add_control(self.quantity_buttons, "Show")
        self.pane.add_control(self.depth_buttons, "View")
        self.fit_toggle = tool_button("Aberrations ›", None, checkable=True,
                                      tip="Fit the aberration function χ to a mode")
        self.fit_toggle.setObjectName("chipButton")
        self.fit_toggle.toggled.connect(self.show_aberrations)
        self.pane.add_header_tool(self.fit_toggle)

        self.depth_buttons2 = Segmented([("Plane", "plane"), ("Propagate (3D)", "propagate")])
        self.depth_buttons2.picked.connect(self.set_depth)
        self.prop = PropagationControls()
        self.prop.changed.connect(lambda: self._propagate(force=True))
        self.focus_label = label("", "paneStats")
        self.ortho.add_control(self.depth_buttons2, "View")
        self.ortho.add_control(self.prop, "Range")
        self.ortho.add_control(self.focus_label, "Focus")
        self.z_lines = []
        accent = theme.current().accent
        for vb, angle in ((self.ortho.vb_xz, 0), (self.ortho.vb_yz, 90)):
            for style, color in ((QtCore.Qt.PenStyle.DashLine, "#bbbbbb"),
                                 (QtCore.Qt.PenStyle.DashLine, "#bbbbbb"),
                                 (QtCore.Qt.PenStyle.SolidLine, accent)):
                line = pg.InfiniteLine(angle=angle, pen=pg.mkPen(color, width=1, style=style))
                line.hide()
                vb.addItem(line, ignoreBounds=True)
                self.z_lines.append(line)
        self._sync()

    # ------------------------------------------------------------------ controls
    def set_space(self, s: str) -> None:
        self.space = s
        self._render(reset=True)

    def set_quantity(self, q: str) -> None:
        self.quantity = q
        if q in ("phase", "complex") and self.mode is None and self.model is not None:
            # a sum of modes has no phase: show the strongest mode's
            self.mode = int(np.argmax(pr.mode_powers(self.model.probe)))
            self._auto_mode = True
        if q == "phase" and self.pane.cmap not in PHASE_COLORMAPS[-2:]:
            self.pane.set_colormap("cyclic" if self.space == "real" else GRAY_2PI)
        elif q != "phase" and self.pane.cmap in PHASE_COLORMAPS[-2:]:
            self.pane.set_colormap("inferno")
        self._render()

    def set_mode(self, m) -> None:
        self.mode = m
        self._auto_mode = False
        self._prop_key = None if self.depth == "propagate" else self._prop_key
        self._render()

    def set_depth(self, d: str) -> None:
        self.depth = d
        self._render(reset=True)

    def show_aberrations(self, on: bool) -> None:
        self.fit_toggle.blockSignals(True)
        self.fit_toggle.setChecked(on)
        self.fit_toggle.blockSignals(False)
        self.aberrations.setVisible(on)
        if on and self.model is not None:
            self.aberrations.set_model(self.model, self.ctx)

    def _sync(self) -> None:
        self.space_buttons.set_current(self.space)
        self.quantity_buttons.set_current(self.quantity)
        for b in (self.depth_buttons, self.depth_buttons2):
            b.set_current(self.depth)
        self.strip.set_current(self.mode)
        self.stack.setCurrentWidget(self.ortho if self.depth == "propagate" else self.pane)

    # ------------------------------------------------------------------ model
    def show_model(self, model: ReconModel, ctx: Context) -> None:
        new_modes = self.model is None or self.model.n_pmodes != model.n_pmodes
        self.model, self.ctx = model, ctx
        if model.probe is None:
            return
        if self.mode is not None and self.mode >= model.n_pmodes:
            self.mode = 0
        self.strip.set_modes(model.probe, self.mode)
        if new_modes:
            self.strip.set_current(self.mode)
        self._render(reset=new_modes)
        if self.aberrations.isVisible():
            self.aberrations.set_model(model, ctx)

    def _render(self, reset: bool = False) -> None:
        if self.mode is None and self.quantity in ("phase", "complex"):
            self.quantity = "amplitude"
        self._sync()
        m = self.model
        if m is None or m.probe is None:
            return
        if self.depth == "propagate":
            self._propagate()
            return
        img = pr.view(m.probe, self.space, self.quantity, self.mode)
        ny, nx = m.probe_shape
        if self.space == "fourier":
            # pixels of k: 1 / (N dx) Å^-1; in mrad: lambda / (N dx) * 1e3
            px, units = (1e3 * m.lambd / (nx * m.dx), "mrad") if m.lambd and m.dx else (1, "pixels")
        else:
            px, units = (m.dx, UNITS) if m.dx else (1.0, "pixels")
        which = "Σ all modes" if self.mode is None else f"mode {self.mode}"
        if self._auto_mode and self.mode is not None:
            which += " (the strongest; Σ all has no phase)"
        name = {"amplitude": "|ψ|", "intensity": "|ψ|²", "phase": "phase",
                "complex": "ψ"}[self.quantity]
        space = "real space" if self.space == "real" else "Fourier space"
        self.pane.set_image(img, reset=reset, pixel_size=px, units=units,
                            title=f"Probe {name}")
        self.pane.info.setText(f"iter {m.niter} · {which} · {space}")
        if reset and self.space == "fourier":
            self.zoom_to_aperture()

    def zoom_to_aperture(self, factor: float = 1.5) -> None:
        """Show the aperture (1.5 × its radius, as PtyRAD v2's probe figure) instead of the
        whole Fourier window, where it is a small disk; *Fit* shows the whole window."""
        m = self.model
        if m is None or m.probe is None:
            return
        support = pr.aperture_support(pr.incoherent_amplitude(pr.fourier(m.probe)))
        rows, cols = np.nonzero(support)
        if not len(rows):
            return
        cy, cx = (rows.min() + rows.max() + 1) / 2, (cols.min() + cols.max() + 1) / 2
        r = factor * max(rows.max() + 1 - rows.min(), cols.max() + 1 - cols.min()) / 2
        self.pane.vb.setRange(xRange=(cx - r, cx + r), yRange=(cy - r, cy + r), padding=0)

    # ------------------------------------------------------------------ propagation
    def _propagate(self, force: bool = False) -> None:
        m = self.model
        if m is None or not m.dx or not m.lambd:
            return
        modes = m.probe if self.mode is None else m.probe[self.mode:self.mode + 1]
        thickness = (m.slice_thickness or 0.0) * max(m.n_slices, 1)
        if self.prop.auto.isChecked():
            key_auto = (m.path, self.mode, "auto")
            if key_auto != getattr(self, "_auto_key", None):
                lo, hi = pr.default_z_range(modes, m.dx, m.lambd, thickness, m.conv_angle)
                self._auto_key = key_auto
                self.prop.set_range(lo, hi)
        z = self.prop.z()
        key = (m.path, self.mode, float(z[0]), float(z[-1]), len(z))
        if key == self._prop_key and not force:
            return
        if self._prop_busy:
            self._prop_pending = True
            return
        self._prop_key = key
        self._prop_busy = True
        self._prop_pending = False
        self.focus_label.setText("Propagating…")
        run_async(pr.propagate, modes, m.dx, m.lambd, z,
                  on_done=lambda amp, z=z, t=thickness: self._propagated(amp, z, t),
                  on_error=self._prop_failed)

    def _prop_failed(self, msg: str) -> None:
        self._prop_busy = False
        self.focus_label.setText("Propagation failed: " + msg.strip().splitlines()[-1])

    def _propagated(self, amp: np.ndarray, z: np.ndarray, thickness: float) -> None:
        self._prop_busy = False
        if getattr(self, "_prop_pending", False):
            self._prop_pending = False
            self._propagate(force=True)
            return
        m = self.model
        step = float(z[1] - z[0]) if len(z) > 1 else 1.0
        sharp = (amp.astype(np.float64) ** 4).sum((-2, -1))
        iz = int(np.argmax(sharp))
        self.focus_z, self.prop_z = float(z[iz]), z
        first = self.ortho.stack is None or self.ortho.stack.shape != amp.shape
        self.ortho.set_stack(amp, step=abs(step), pixel_size=m.dx, units=UNITS)
        self.ortho.set_z(iz)
        if first:
            ny, nx = amp.shape[1:]
            self.ortho.set_point(ny / 2, nx / 2)
        which = "Σ all modes" if self.mode is None else f"mode {self.mode}"
        self.ortho.title.setText(f"Probe |ψ(z)| · {which}")
        h = self.ortho.z_height
        for i, zz in enumerate((0.0, thickness, self.focus_z)):
            pos = ((zz - z[0]) / step + 0.5) * h if step else 0.0
            for line in (self.z_lines[i], self.z_lines[3 + i]):
                line.setValue(pos)
                line.setVisible(bool(z[0] <= zz <= z[-1]))
        self.focus_label.setText(
            f"focus at z = {self.focus_z:.4g} Å (L4 sharpness; entrance C10 = "
            f"{-self.focus_z:.4g} Å) · sample z = 0 to {thickness:.4g} Å (dashed)")

    def clear(self) -> None:
        self.model = None
        self.pane.clear()
        self.ortho.clear()
        self._prop_key = None

    def set_controls_visible(self, on: bool) -> None:
        self.pane.set_controls_visible(on)
        self.ortho.set_controls_visible(on)

