"""The probe tab: probe modes in real or Fourier space, the probe propagated through z in
an orthogonal view, and the fitted aberrations.

- *Space* real / Fourier, *Show* amplitude / intensity / phase / complex (hue = phase),
  and the mode strip under the image (one mode, or *Σ all* = the incoherent sum). The
  Fourier phase is PtyRAD's ``-arg psi_k`` (reads as χ), blank outside the aperture.
- *Propagate* computes ``sqrt(sum_m |psi_m(z)|^2)`` over a z range (default: the sample
  and the focus, as PtyRAD v2's probe-propagation figure) and shows it as xy / xz / yz
  sections, with a slider over the planes (it opens at the focus). The sample (shaded,
  its entrance z = 0 and exit z = thickness dashed) and the focus (solid) are marked
  and labelled on the sections; *Sample & focus* turns the marks off.
- Each (space, quantity) keeps its own display: a phase starts on a wrapped colour map
  and linear, whatever the amplitude was shown with, and the amplitude's settings come
  back with it.
- *Aberrations* (the drawer on the right) fits χ to one mode
  (:func:`ptydy.recon.aberrations.fit_aberrations`). Tab *Fit*: the coefficients
  (Krivanek Cartesian, with magnitude and angle), the saved probe's phase -arg ψ(k) next
  to the fitted χ or the residual (fitted − saved; each with a colour bar and the value under the cursor,
  in rad), the PtyRAD params to copy; the fitted tilt and global phase are always
  removed, *Show tilt & φ0* only displays them (table rows, added back to both maps).
  Tab *Track*: the signed Cartesian coefficients over every saved iteration, one plot
  per radial order up to *Show order*, fitted at max(*Order*, *Show order*). The
  residual is drawn on a fixed symmetric range (±π/4, Rayleigh's quarter wave, by
  default) so that its colours mean the same on every probe, and its intensity-weighted
  RMS σ is compared with the Maréchal limit (σ ≤ 0.45 rad). For a v2 parametric probe
  the coefficients PtyRAD optimised are shown next to the fit.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ...core.imaging import Scaling, stack_levels
from ...recon import aberrations as ab
from ...recon import probe as pr
from ...recon.model import ReconModel, open_model
from .. import theme
from ..widgets.image_pane import CYCLIC, GRAY_2PI, ImagePane, Segmented
from ..widgets.ortho import OrthoView
from ..widgets.ribbon import tool_button
from ..widgets.slice_slider import SliceSlider
from ..workers import run_async
from .common import PHASE_COLORMAPS, UNITS, Context, DisplayMemory, View, hbox, label
from .widgets import ModeStrip

QUANTITIES = (("Amplitude", "amplitude"), ("Intensity", "intensity"), ("Phase", "phase"),
              ("Complex", "complex"))
MARECHAL_RAD = 2 * np.pi / 14
"""Maréchal's limit on the RMS phase error, λ/14 of wavefront = 0.449 rad (Strehl ratio
≈ exp(-σ²) ≈ 0.8): below it a probe is as good as its χ says."""
RESIDUAL_RANGES = ((np.pi, "π"), (np.pi / 4, "π/4"), (0.1, "0.1"))
"""Symmetric ranges (rad) of the residual map; π/4 = Rayleigh's quarter wave (λ/4 of
wavefront peak to valley = π/2 of phase)."""
RESIDUAL_CMAP = "CET-D1"
"""Diverging: white = no residual."""
PHASE_TICKS = [(0.0, "0"), (np.pi, "π"), (2 * np.pi, "2π")]
SAMPLE_COLOR = "#bbbbbb"
"""Sample entrance / exit lines and shading on the propagation sections."""
KEPT_PROPAGATIONS = 4
"""Through-focus stacks kept per iteration (81 planes of 512 × 512: 85 MB each)."""


def _probe_display(key) -> dict:
    """Defaults per (space, quantity): phases wrapped (cyclic in real space, gray 2π in
    Fourier space, where it reads as χ) and linear only (an angle takes no Log / Sqrt,
    whatever its colour map), everything linear with Auto over the full range."""
    space, quantity = key
    cmap = "inferno"
    if quantity == "phase":
        cmap = CYCLIC if space == "real" else GRAY_2PI
    return {"scaling": Scaling.LINEAR, "cmap": cmap, "autoscale": True,
            "percentiles": (0.0, 100.0), "linear_only": quantity == "phase"}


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
    """The fit controls over two tabs: *Fit* (the table, χ / residual maps) and *Track*
    (the coefficients over every saved iteration)."""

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
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setObjectName("analysisTabs")
        self.tabs.setDocumentMode(True)
        lay.addWidget(self.tabs, 1)

        fit_tab = QtWidgets.QWidget()
        fl = QtWidgets.QVBoxLayout(fit_tab)
        fl.setContentsMargins(0, 6, 0, 0)
        fl.setSpacing(6)
        self.summary = label("", "paneStats")
        self.summary.setWordWrap(True)
        # a wrapped label in a layout gets one line's height unless told otherwise
        self.summary.setMinimumHeight(3 * self.summary.fontMetrics().lineSpacing() + 4)
        self.summary.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop
                                  | QtCore.Qt.AlignmentFlag.AlignLeft)
        fl.addWidget(self.summary)
        self.table = QtWidgets.QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Term", "Value (Å)", "|C| (Å)", "φ (°)"])
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(
            QtWidgets.QHeaderView.ResizeMode.Stretch)
        fl.addWidget(self.table, 2)
        self.map_buttons = Segmented([("Fitted χ", "chi"), ("Residual", "residual")], tips={
            "chi": "The fitted χ (aberrations only; + tilt - φ0 when they are shown), on "
                   "the saved probe's colours",
            "residual": "Fitted χ minus the saved phase, wrapped to (-π, π]: white = "
                        "explained, red = χ above the saved phase, blue = below"})
        self.map_buttons.picked.connect(self.set_map)
        self.range_buttons = Segmented([(f"±{t}", r) for r, t in RESIDUAL_RANGES], tips={
            np.pi / 4: "Rayleigh's quarter wave: a residual inside ±π/4 everywhere is "
                       "diffraction limited"})
        self.range_buttons.picked.connect(self.set_residual_range)
        self.tilt_box = QtWidgets.QCheckBox("Show tilt && φ0")
        self.tilt_box.setToolTip(
            "The fit always removes the global phase φ0 and the tilt C01 (the probe's "
            "offset from the window centre: a phase ramp across k). Neither changes the "
            "probe's shape, so χ, the residual and the PtyRAD params never include them.\n"
            "This box is for display only: it lists them in the table and adds them back "
            "to both maps (the saved probe as saved, and χ + tilt - φ0).")
        self.tilt_box.toggled.connect(lambda *_: self._show_fit())
        fl.addWidget(hbox(self.map_buttons, label("Residual range"), self.range_buttons,
                          stretch=True))
        maps = QtWidgets.QHBoxLayout()
        self.probe_pane = ImagePane("Saved probe", cmap=CYCLIC, colormaps=PHASE_COLORMAPS)
        self.probe_pane.title.setToolTip("-arg ψ(k) of the fitted mode: what χ is fitted "
                                         "to (the tilt and φ0 removed unless shown)")
        self.fit_pane = ImagePane("Fitted χ", cmap=CYCLIC,
                                  colormaps=(*PHASE_COLORMAPS, RESIDUAL_CMAP))
        for p in (self.probe_pane, self.fit_pane):
            p.set_footer_mode("readout")
            p.enable_colorbar(ticks=PHASE_TICKS)
            p.value_units = "rad"
            p.setMinimumHeight(190)
            maps.addWidget(p)
        fl.addLayout(maps, 2)
        self.verdict = label("", "paneStats")
        self.verdict.setWordWrap(True)
        self.verdict.setMinimumHeight(2 * self.verdict.fontMetrics().lineSpacing() + 4)
        fl.addWidget(self.verdict)
        self.copy_button = tool_button("Copy as PtyRAD params", self.copy_yaml,
                                       tip="probe_aberrations: {C10: ..., ...} to paste into "
                                           "a params file (never the tilt or φ0)")
        self.copy_button.setObjectName("chipButton")
        fl.addWidget(hbox(self.copy_button, self.tilt_box, stretch=True))
        self.tabs.addTab(fit_tab, "Fit")

        track_tab = QtWidgets.QWidget()
        tl = QtWidgets.QVBoxLayout(track_tab)
        tl.setContentsMargins(0, 6, 0, 0)
        tl.setSpacing(6)
        self.track_order = QtWidgets.QSpinBox()
        self.track_order.setRange(1, 5)
        self.track_order.setValue(2)
        self.track_order.setToolTip(
            "Plot the signed coefficients up to this radial order, one plot per order. "
            "They are fitted at the order above (the same values as the Fit table), or at "
            "this order if it is higher: a lower fit order lets the missing terms leak "
            "into the lower ones (even flipping their signs)")
        self.track_order.setKeyboardTracking(False)
        self.track_order.valueChanged.connect(lambda *_: self._track_order_changed())
        self.track_button = tool_button("Track again", self.track,
                                        tip="Fit every saved iteration again (new "
                                            "iterations, or other fit settings)")
        self.track_button.setObjectName("chipButton")
        self.track_status = label("", "paneStats")
        tl.addWidget(hbox(label("Show order"), self.track_order, self.track_button,
                          self.track_status, stretch=True))
        self.track_plot = pg.GraphicsLayoutWidget()
        self.track_plot.setMinimumHeight(150)
        tl.addWidget(self.track_plot, 1)
        tl.addWidget(label("Dashed: the b (sin) parts · click a legend entry to hide it",
                           "paneStats"))
        self.tabs.addTab(track_tab, "Track")
        self.tabs.currentChanged.connect(lambda *_: self._track_if_stale())

        self.map = "residual"
        self.residual_range = np.pi / 4
        self.crop: tuple[slice, slice] = (slice(None), slice(None))
        self.model: ReconModel | None = None
        self.ctx = Context()
        self.result: ab.AberrationFit | None = None
        self.fitted_path: str | None = None
        """The model file of :attr:`result`."""
        self._fitting: ReconModel | None = None
        self.track_result: dict[int, dict[str, float]] = {}
        """``{iteration: {Cartesian name: Å}}`` at :attr:`track_fit_order`."""
        self.track_fit_order = 0
        self.track_curves: dict[str, pg.PlotDataItem] = {}
        self._track_key = None
        """(folder, fit order, mode, threshold) of :attr:`track_result`."""
        self._track_plots: list[pg.PlotItem] = []
        self._tracking = False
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
        if self._track_key is not None and self._wanted_track_key()[0] != self._track_key[0]:
            self._clear_track()  # another run
        if self.isVisible():
            self.fit_now()
        self._mark_iteration()

    def fit_now(self) -> None:
        m = self.model
        if m is None or m.probe is None or not m.dx or not m.lambd or self.busy:
            return
        self.busy = True
        self._fitting = m
        self.fit_button.setEnabled(False)
        self.summary.setText("Fitting…")
        run_async(ab.fit_aberrations, m.probe, m.dx, m.lambd, self.order.value(),
                  self.mode.currentData(), self.threshold.value(),
                  on_done=self._fitted, on_error=self._failed)
        self._track_if_stale()

    def _failed(self, msg: str) -> None:
        self.busy = False
        self.fit_button.setEnabled(True)
        self.summary.setText("Fit failed: " + msg.strip().splitlines()[-1])

    def _fitted(self, fit: ab.AberrationFit) -> None:
        self.busy = False
        self.fit_button.setEnabled(True)
        if self._fitting is not self.model and self.isVisible():
            self.fit_now()  # the model changed while fitting (another run or iteration)
            return
        self.result = fit
        self.fitted_path = self._fitting.path if self._fitting is not None else None
        oy, ox = fit.probe_offset
        self.summary.setText(
            f"Mode {fit.mode} ({100 * fit.mode_power:.1f} % of the intensity) · aperture "
            f"{fit.alpha_mrad:.3g} mrad · phase RMS {fit.phase_rms:.3f} rad · fidelity "
            f"{fit.fidelity:.4f} · defocus {fit.defocus:.4g} Å · offset [y, x] = "
            f"[{oy:.3g}, {ox:.3g}] Å" + ("".join(f"\n⚠ {n}" for n in fit.notes)))
        self.crop = aperture_box(fit.support)
        self._show_fit(reset=True)
        self.verdict.setText(self._verdict(fit))
        self.fitted.emit(fit)

    def _show_fit(self, reset: bool = False) -> None:
        """The table and both maps, with or without the tilt and φ0 (:attr:`tilt_box`)."""
        fit = self.result
        if fit is None:
            return
        tilt = self.tilt_box.isChecked()
        saved = {}
        if self.model is not None and self.model.aberrations:
            k = fit.mode if fit.mode < len(self.model.aberrations) else 0
            saved = self.model.aberrations[k]
        cols = ["Term", "Value (Å)", "|C| (Å)", "φ (°)"] + (["PtyRAD (Å)"] if saved else [])
        self.table.setColumnCount(len(cols))
        self.table.setHorizontalHeaderLabels(cols)
        rows = [(name, f"{value:.4g}", mag, ang) for name, value, mag, ang in fit.rows(tilt)]
        if tilt:
            rows.append(("φ0 (rad)", f"{fit.global_phase:.3f}", None, None))
        self.table.setRowCount(len(rows))
        polar_seen = set()
        for r, (name, value, mag, ang) in enumerate(rows):
            cells = [name, value, "", ""]
            if mag is not None:
                n, m_, _ = ab.parse_name(name)
                key = f"C{n}{m_}"
                if key not in polar_seen:
                    cells[2:] = [f"{mag:.4g}", f"{ang:.1f}" if m_ else ""]
                polar_seen.add(key)
            if saved:
                cells.append(f"{saved[name]:.4g}" if name in saved else "")
            for c, text in enumerate(cells):
                item = QtWidgets.QTableWidgetItem(text)
                if c:
                    item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignRight
                                          | QtCore.Qt.AlignmentFlag.AlignVCenter)
                if name.startswith("C01") or name.startswith("φ0"):
                    item.setToolTip("Removed by the fit; shown for display only (C01a / "
                                    "C01b: the probe's x / y offset from the window centre)")
                self.table.setItem(r, c, item)
        self.probe_pane.set_image(fit.saved_phase(tilt)[self.crop], reset=reset,
                                  pixel_size=self._mrad(), units="mrad")
        self.probe_pane.info.setText(
            f"-arg ψ(k) as saved · mode {fit.mode}" if tilt else
            f"-arg ψ(k), tilt & φ0 removed · mode {fit.mode}")
        self._show_map(reset=reset)

    def _mrad(self) -> float:
        x0, x1 = self.result.k_extent_mrad[:2]
        return (x1 - x0) / self.result.chi.shape[1]  # one k pixel

    def set_map(self, which: str) -> None:
        """``"chi"`` or ``"residual"`` beside the saved probe."""
        self.map = which
        self._show_map()

    def set_residual_range(self, r: float) -> None:
        self.residual_range = float(r)
        self._show_map()

    def _show_map(self, reset: bool = False) -> None:
        self.map_buttons.set_current(self.map)
        self.range_buttons.set_current(self.residual_range)
        self.range_buttons.setEnabled(self.map == "residual")
        fit = self.result
        if fit is None:
            return
        p = self.fit_pane
        if self.map == "chi":
            tilt = self.tilt_box.isChecked()
            p.apply_display({"cmap": CYCLIC, "scaling": Scaling.LINEAR, "autoscale": True})
            p.enable_colorbar(ticks=PHASE_TICKS)
            img = fit.fitted_phase(tilt)[self.crop]
            title = "Fitted χ + tilt - φ0" if tilt else "Fitted χ"
            note = "mod 2π"
        else:
            r = self.residual_range
            p.apply_display({"cmap": RESIDUAL_CMAP, "scaling": Scaling.LINEAR,
                             "autoscale": False, "levels": (-r, r)})
            text = next(t for v, t in RESIDUAL_RANGES if np.isclose(v, r))
            p.enable_colorbar(ticks=[(-r, f"-{text}"), (0.0, "0"), (r, text)])
            img, title = fit.residual[self.crop], "Residual"
            note = f"±{text} rad"
        p.set_image(img, reset=reset, pixel_size=self._mrad(), units="mrad", title=title)
        if self.map == "residual":  # (a reset takes the levels from the image)
            p.set_fixed_levels(-self.residual_range, self.residual_range)
        p.info.setText(note)

    @staticmethod
    def _verdict(fit: ab.AberrationFit) -> str:
        """The residual RMS against the Maréchal limit, and how much of the aperture's
        intensity is inside Rayleigh's quarter wave."""
        s = fit.phase_rms
        w = fit.amplitude[fit.support] ** 2
        inside = float(np.sum(w[np.abs(fit.residual[fit.support]) <= np.pi / 4]) / np.sum(w))
        mark = (f"✓ below the Maréchal limit ({MARECHAL_RAD:.2f} rad = λ/14): χ explains "
                "the phase" if s <= MARECHAL_RAD else
                f"⚠ above the Maréchal limit ({MARECHAL_RAD:.2f} rad = λ/14): χ leaves much "
                "of the phase unexplained (a higher order, another mode, or a probe that "
                "is not a pure phase plate)")
        return (f"Residual RMS σ = {s:.3f} rad (intensity weighted) · exp(-σ²) = "
                f"{np.exp(-s * s):.3f} · {100 * inside:.1f} % of the aperture intensity "
                f"within ±π/4\n{mark}")

    def copy_yaml(self) -> None:
        if self.result is not None:
            QtWidgets.QApplication.clipboard().setText(self.result.as_ptyrad_yaml())

    def _wanted_track_key(self):
        folder = self.ctx.folder
        return (str(folder.path) if folder is not None else None,
                max(self.order.value(), self.track_order.value()),
                self.mode.currentData(), self.threshold.value())

    def _track_if_stale(self) -> None:
        """Track when the Track tab is showing and the fit settings or run changed."""
        if self.tabs.currentIndex() == 1 and self.isVisible() \
                and self._wanted_track_key() != self._track_key:
            self.track()

    def _track_order_changed(self) -> None:
        if self.track_result and self.track_order.value() <= self.track_fit_order:
            self._draw_track()  # those terms are fitted already
        else:
            self._track_if_stale()

    def track(self) -> None:
        folder = self.ctx.folder
        if folder is None or not folder.iterations or self.model is None or self._tracking:
            return
        key = self._wanted_track_key()
        paths = [(it, str(folder.model_path(it))) for it in folder.iterations]
        _, order, mode, thr = key
        self._tracking = True
        self.track_button.setEnabled(False)
        self.track_status.setText("Tracking…")

        def work(progress=None):
            out = {}
            for i, (it, p) in enumerate(paths):
                m = open_model(p, arrays=False)  # the probe only
                if m.probe is None or not m.dx or not m.lambd:
                    continue
                out[it] = ab.fit_aberrations(m.probe, m.dx, m.lambd, order, mode,
                                             thr).coefficients
                if progress is not None:
                    progress(i + 1, len(paths))
            return out

        run_async(work, on_done=lambda r: self._tracked(r, key), on_error=self._track_failed,
                  on_progress=lambda i, n: self.track_status.setText(f"Tracking… {i}/{n}"))

    def _track_failed(self, msg: str) -> None:
        self._tracking = False
        self.track_button.setEnabled(True)
        self.track_status.setText("Tracking failed: " + msg.strip().splitlines()[-1])

    def _tracked(self, result: dict, key) -> None:
        self._tracking = False
        self.track_button.setEnabled(True)
        self.track_result, self._track_key, self.track_fit_order = result, key, key[1]
        self._draw_track()
        self._track_if_stale()  # the settings changed while tracking

    def _clear_track(self) -> None:
        self.track_result, self._track_key, self.track_fit_order = {}, None, 0
        self._draw_track()

    def _draw_track(self) -> None:
        """One plot per radial order up to :attr:`track_order` (shared iteration axis):
        the signed Cartesian coefficients (b parts dashed), a zero line."""
        self.track_plot.clear()
        self._track_plots, self.track_curves = [], {}
        result = self.track_result
        its = sorted(result)
        if not its:
            self.track_status.setText("")
            return
        names = [n for n in ab.term_names(self.track_order.value()) if n in result[its[0]]]
        fg = theme.current().plot_fg
        for order in sorted({ab.parse_name(n)[0] for n in names}):
            plot = self.track_plot.addPlot(row=len(self._track_plots), col=0)
            plot.setMenuEnabled(False)
            plot.setLabel("left", f"order {order} (Å)")
            terms = [n for n in names if ab.parse_name(n)[0] == order]
            plot.addLegend(offset=(5, 5), colCount=len(terms))
            plot.addLine(y=0, pen=pg.mkPen(fg or "#888888", width=1,
                                           style=QtCore.Qt.PenStyle.DotLine))
            if self._track_plots:
                plot.setXLink(self._track_plots[0])
            if fg:
                for ax in ("left", "bottom"):
                    plot.getAxis(ax).setPen(fg)
                    plot.getAxis(ax).setTextPen(fg)
            for i, name in enumerate(terms):
                color = pg.intColor(i, hues=max(len(terms), 3))
                pen = pg.mkPen(color, width=1, style=QtCore.Qt.PenStyle.DashLine
                               if name.endswith("b") else QtCore.Qt.PenStyle.SolidLine)
                self.track_curves[name] = plot.plot(
                    its, [result[it][name] for it in its], pen=pen, symbol="o",
                    symbolSize=4, symbolBrush=color, name=name, antialias=True)
            self._track_plots.append(plot)
        self._track_plots[-1].setLabel("bottom", "iteration")
        self._mark_iteration()
        mode = "strongest" if self._track_key[2] is None else self._track_key[2]
        self.track_status.setText(f"{len(its)} iterations · fitted at order "
                                  f"{self.track_fit_order} · mode {mode}")

    def _mark_iteration(self) -> None:
        """A vertical line at the shown iteration on every track plot."""
        it = getattr(self.model, "niter", None)
        for plot in self._track_plots:
            line = getattr(plot, "_iter_line", None)
            if line is None:
                line = plot._iter_line = plot.addLine(x=0, pen=pg.mkPen(
                    theme.current().accent, width=1))
            line.setVisible(it is not None)
            if it is not None:
                line.setValue(it)

    def restyle(self) -> None:
        self.track_plot.setBackground(theme.current().plot_bg)
        if self.track_result:
            self._draw_track()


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
        self._prop_pending = False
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
        self.z_slider = SliceSlider("The plane shown in xy (z down the beam)")
        self.z_slider.moved.connect(self._z_picked)
        self.ortho.z_changed.connect(self._z_dragged)
        self.focus_label = label("", "paneStats")
        self.ortho.add_control(self.depth_buttons2, "View")
        self.ortho.add_control(self.prop, "Range")
        self.ortho.add_control(self.z_slider, "Plane")
        accent = theme.current().accent
        self.markers = QtWidgets.QCheckBox("Sample && focus")
        self.markers.setChecked(True)
        self.markers.setToolTip("Mark the sample (shaded, entrance and exit dashed) and the "
                                "focus (solid) on the xz / yz sections")
        self.markers.toggled.connect(lambda *_: self._place_markers())
        self.marker_legend = label(
            f"<span style='color:{SAMPLE_COLOR}'>┄ sample entrance (z = 0) / exit "
            f"(z = thickness), shaded between</span> &nbsp; "
            f"<span style='color:{accent}'>━ focus</span>", "paneStats")
        self.ortho.add_control(hbox(self.markers, self.marker_legend, spacing=10), "Marks")
        self.ortho.add_control(self.focus_label, "Focus")
        self.z_lines = []
        """entrance, exit, focus on xz; the same on yz."""
        self.sample_regions = []
        fill = QtGui.QColor(SAMPLE_COLOR)
        fill.setAlpha(40)
        for vb, angle, names in ((self.ortho.vb_xz, 0, ("entrance", "exit", "focus")),
                                 (self.ortho.vb_yz, 90, (None, None, None))):
            region = pg.LinearRegionItem(
                orientation="horizontal" if angle == 0 else "vertical", movable=False,
                brush=pg.mkBrush(fill), pen=pg.mkPen(None))
            region.hide()
            vb.addItem(region, ignoreBounds=True)
            self.sample_regions.append(region)
            # entrance above its line and exit below it on the right, focus on the left:
            # a thin sample or a focus near it must not stack the labels
            places = ((0.97, (1, 1)), (0.97, (1, 0)), (0.03, (0, 1)))
            for name, style, color, (at, anchor) in zip(
                    names, (QtCore.Qt.PenStyle.DashLine, QtCore.Qt.PenStyle.DashLine,
                            QtCore.Qt.PenStyle.SolidLine),
                    (SAMPLE_COLOR, SAMPLE_COLOR, accent), places, strict=True):
                opts = {"position": at, "color": color, "anchors": [anchor, anchor]}
                line = pg.InfiniteLine(angle=angle, pen=pg.mkPen(color, width=1, style=style),
                                       label=name, labelOpts=opts if name else None)
                line.hide()
                vb.addItem(line, ignoreBounds=True)
                self.z_lines.append(line)
        self._marks: tuple | None = None
        """(z range, step, thickness, focus) of the stack on screen."""
        self.display = DisplayMemory(self.pane, _probe_display)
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
        self.display.use((self.space, self.quantity))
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
        """Propagate the probe over the z range in the background: the planes, their focus
        and the display range, kept with the model (:func:`.probe.through_focus`). With
        *Auto*, the range follows the sample and the focus."""
        m = self.model
        if m is None or not m.dx or not m.lambd:
            return
        if self._prop_busy:
            self._prop_pending = True
            return
        auto = self.prop.auto.isChecked()
        n = self.prop.steps.value()
        z = None if auto else self.prop.z()
        key = (m.path, self.mode, n, "auto" if auto else (float(z[0]), float(z[-1])))
        if key == self._prop_key and not force:
            return
        kept = ("propagation", *key[1:])
        thickness = (m.slice_thickness or 0.0) * max(m.n_slices, 1)
        self._prop_pending = False
        if kept in m.derived:
            self._keep(m, kept, m.derived[kept])
            self._propagated(m.derived[kept], key, thickness)
            return
        self._prop_busy = True
        self.focus_label.setText("Propagating…")
        modes = m.probe if self.mode is None else m.probe[self.mode:self.mode + 1]
        display = (self.ortho.effective_scaling(), self.ortho.percentiles)

        def work() -> pr.ThroughFocus:
            out = pr.through_focus(modes, m.dx, m.lambd, z, n, thickness, m.conv_angle)
            out.levels[display] = stack_levels(out.amplitude, *display[1], scaling=display[0])
            return out

        def done(out: pr.ThroughFocus) -> None:
            self._keep(m, kept, out)
            self._propagated(out, key, thickness)

        run_async(work, on_done=done, on_error=self._prop_failed)

    @staticmethod
    def _keep(m: ReconModel, kept: tuple, out: pr.ThroughFocus) -> None:
        """Keep a propagation with its model, the ``KEPT_PROPAGATIONS`` used last only: every
        range tried is a whole stack."""
        m.derived.pop(kept, None)
        m.derived[kept] = out
        old = [k for k in list(m.derived) if isinstance(k, tuple) and k[0] == "propagation"]
        for k in old[:-KEPT_PROPAGATIONS]:
            del m.derived[k]

    def _prop_failed(self, msg: str) -> None:
        self._prop_busy = False
        self.focus_label.setText("Propagation failed: " + msg.strip().splitlines()[-1])
        if self._prop_pending:  # asked for since: try that
            self._prop_pending = False
            self._propagate(force=True)

    def _propagated(self, out: pr.ThroughFocus, key: tuple, thickness: float) -> None:
        self._prop_busy = False
        if self._prop_pending:
            self._prop_pending = False
            self._propagate(force=True)
            return
        m = self.model
        if m is None:  # its run was closed meanwhile
            return
        self._prop_key = key
        z, amp = out.z, out.amplitude
        if key[-1] == "auto":
            self.prop.set_range(z[0], z[-1])
        step = float(z[1] - z[0]) if len(z) > 1 else 1.0
        self.focus_z, self.prop_z = out.focus, z
        iz = int(np.argmin(np.abs(z - out.focus)))
        first = self.ortho.stack is None or self.ortho.stack.shape != amp.shape
        self.ortho.z = iz  # drawn once, at the focus
        self.ortho.set_stack(amp, step=abs(step), pixel_size=m.dx, units=UNITS,
                             levels=out.levels)
        if first:
            ny, nx = amp.shape[1:]
            self.ortho.set_point(ny / 2, nx / 2)
        which = "Σ all modes" if self.mode is None else f"mode {self.mode}"
        self.ortho.title.setText(f"Probe |ψ(z)| · {which}")
        self.z_slider.set_count(len(z))
        self._marks = (z, step, thickness, self.focus_z)
        self._z_dragged(iz)
        self._place_markers()
        self.focus_label.setText(
            f"focus at z = {self.focus_z:.4g} Å (L4 sharpness; entrance C10 = "
            f"{-self.focus_z:.4g} Å) · sample z = 0 to {thickness:.4g} Å")

    def _section_pos(self, zz: float) -> float:
        """Where depth ``zz`` (Å) is on the sections (slice centres at (i + 0.5) h)."""
        z, step = self._marks[:2]
        return ((zz - z[0]) / step + 0.5) * self.ortho.z_height if step else 0.0

    def _place_markers(self) -> None:
        on = self.markers.isChecked() and self._marks is not None
        if self._marks is None:
            for item in (*self.z_lines, *self.sample_regions):
                item.hide()
            return
        z, step, thickness, focus = self._marks
        depth = len(z) * self.ortho.z_height
        for i, zz in enumerate((0.0, thickness, focus)):
            pos = self._section_pos(zz)
            for line in (self.z_lines[i], self.z_lines[3 + i]):
                line.setValue(pos)
                line.setVisible(on and bool(z[0] <= zz <= z[-1]))
            label = getattr(self.z_lines[i], "label", None)
            if label is not None:  # its side of the line; inward near an edge (clipped)
                below = i == 1
                if pos < 0.15 * depth:
                    below = True
                elif pos > 0.85 * depth:
                    below = False
                x = label.anchors[0][0]
                label.anchors = [(x, 0 if below else 1)] * 2
                label.updatePosition()
        lo = self._section_pos(max(0.0, float(z[0])))
        hi = self._section_pos(min(thickness, float(z[-1])))
        for region in self.sample_regions:
            region.setRegion((lo, hi))
            region.setVisible(bool(on and thickness > 0 and hi > lo))

    def _z_picked(self, i: int) -> None:
        self.ortho.set_z(i)
        self._z_dragged(i)

    def _z_dragged(self, i: int) -> None:
        self.z_slider.set_value(i)
        if self.prop_z is not None and i < len(self.prop_z):
            zz = float(self.prop_z[i])
            focus = "" if self.focus_z is None else f" ({zz - self.focus_z:+.4g} Å from focus)"
            self.z_slider.label.setText(f"z = {zz:.4g} Å{focus}")

    def clear(self) -> None:
        self.model = None
        self.pane.clear()
        self.ortho.clear()
        self._prop_key = None
        self._marks = None
        self._place_markers()

    def set_controls_visible(self, on: bool) -> None:
        self.pane.set_controls_visible(on)
        self.ortho.set_controls_visible(on)

