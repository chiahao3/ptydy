"""The object tab: phase / amplitude / complex, one mode or their weighted sum, a depth
projection or one slice, an orthogonal view of the slices, the scanned area or the whole
canvas, and the image's FFT. On the FFT the cursor readout gives |k| (Å⁻¹) and the angle
(mrad), and *Rings* draws the convergence semi-angle α and 2α (k = α / λ, 2α / λ).

The projections offered follow the quantity (:data:`~ptydy.recon.views.PROJECTIONS`):
the phase's depth sum or mean, the amplitude's depth mean or product (PtyRAD's
obja_zmean / obja_zprod) and the complex transmissions' product. Each quantity keeps
its own choice while another is shown.

The controls sit in the pane's footer (as in the data viewer). *Slice* and *Ortho* add a
slice slider (as the fast-acbf dashboard) with the slice's depth. The ortho view shows
the same stack as three sections (xy slice, xz below, yz beside) with draggable handles;
its levels are taken over the whole stack. Each kind of image (phase, amplitude, their
FFT or change) keeps its own display settings.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ...core.imaging import Scaling, image_fft
from ...core.units import electron_wavelength, fft_kspace
from ...recon import views
from ...recon.model import ReconModel
from ..widgets import clear_layout
from ..widgets.image_pane import WRAPPED, ImagePane, Segmented
from ..widgets.ortho import OrthoView
from ..widgets.slice_slider import SliceSlider
from .common import PHASE_COLORMAPS, UNITS, Context, DisplayMemory, View, hbox


def _display_defaults(key) -> dict:
    """Every object image starts linear, gray, Auto at 0.5 – 99.5 % (a phase or a
    difference is signed: Log / Sqrt would clip it)."""
    return {"scaling": Scaling.LINEAR, "cmap": "gray", "autoscale": True,
            "percentiles": (0.5, 99.5)}


class ObjectView(View):
    title = "Object"

    def __init__(self, parent=None):
        super().__init__(parent)
        self.quantity = "phase"
        self.mode: int | None = None
        """``None``: occupancy-weighted sum of the modes."""
        self.depth = "sum"
        """A projection of the quantity (``"sum"``, ``"mean"``, ``"prod"``), ``"slice"``
        or ``"ortho"``."""
        self.projections = {q: views.default_projection(q) for q in views.PROJECTIONS}
        """Each quantity's projection, kept while another quantity is shown."""
        self.slice = 0
        self.fov = "scan"
        self.fft = False
        self.change = False
        """Show the change since the previous saved iteration."""
        self.model: ReconModel | None = None
        self.ctx = Context()
        self.waiting = False
        """The arrays of the quantity asked for are still being read."""

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        self.stack = QtWidgets.QStackedWidget()
        lay.addWidget(self.stack)
        self.pane = ImagePane("Object", cmap="gray", percentiles=(0.5, 99.5),
                              colormaps=PHASE_COLORMAPS)
        self.ortho = OrthoView("Object slices")
        self.ortho.colormaps = PHASE_COLORMAPS
        self.ortho.z_changed.connect(self._ortho_slice)
        self.stack.addWidget(self.pane)
        self.stack.addWidget(self.ortho)

        self.panes = (self.pane, self.ortho)
        self.quantity_buttons, self.mode_buttons, self.depth_buttons = [], [], []
        self.fov_buttons, self.fft_buttons, self.slice_sliders = [], [], []
        self.change_buttons = []
        for p in self.panes:
            q = Segmented([("Phase", "phase"), ("Amplitude", "amplitude"), ("Complex", "complex")],
                          tips={"complex": "Hue = phase, brightness = amplitude"})
            q.picked.connect(self.set_quantity)
            p.add_control(q, "Show")
            self.quantity_buttons.append(q)
            m = QtWidgets.QWidget()
            QtWidgets.QHBoxLayout(m).setContentsMargins(0, 0, 0, 0)
            p.add_control(m, "Mode")
            self.mode_buttons.append(m)
            d = Segmented([("Depth sum", "sum"), ("Depth mean", "mean"),
                           ("Depth product", "prod"), ("Slice", "slice"), ("Ortho", "ortho")],
                          tips={"sum": "Phase summed over the slices",
                                "mean": "Averaged over the slices",
                                "prod": "Multiplied over the slices (what the beam sees)",
                                "ortho": "xy slice with xz / yz sections"})
            d.picked.connect(self.set_depth)
            p.add_control(d, "Depth")
            self.depth_buttons.append(d)
            sl = SliceSlider("Slice (0 = beam entrance)")
            sl.moved.connect(self.set_slice)
            p.add_control(sl, "Slice")
            self.slice_sliders.append(sl)
            f = Segmented([("Scanned area", "scan"), ("Full object", "full")],
                          tips={"scan": "The probe-centre bounding box (PtyRAD's *_crop "
                                        "outputs)"})
            f.picked.connect(self.set_fov)
            fft = Segmented([("Image", False), ("FFT", True)],
                            tips={True: "sqrt |F| of the image (Hann window)"})
            fft.picked.connect(self.set_fft)
            ch = Segmented([("Value", False), ("Δ previous save", True)],
                           tips={True: "What changed since the iteration saved before this one "
                                       "(this image minus that one)"})
            ch.picked.connect(self.set_change)
            p.add_control(hbox(f, fft, ch, spacing=10), "Field")
            self.fov_buttons.append(f)
            self.fft_buttons.append(fft)
            self.change_buttons.append(ch)
        self.ortho.set_control_visible(self.fft_buttons[1].parentWidget(), False)
        self.rings = {"alpha": False, "2alpha": False}
        """The α / 2α rings asked for on the FFT (kept while the image is shown)."""
        self._build_rings()
        self._update_rings()
        self._last_key = None
        self.displays = (DisplayMemory(self.pane, _display_defaults),
                         DisplayMemory(self.ortho, _display_defaults))
        self._sync()

    def _build_rings(self) -> None:
        """The *Rings* row (α, 2α; on the FFT only) and the rings drawn over it."""
        self.ring_buttons: dict[str, QtWidgets.QToolButton] = {}
        self.ring_items: dict[str, tuple[QtWidgets.QGraphicsEllipseItem, pg.TextItem]] = {}
        for key, text, color in (("alpha", "α", "#40c0f0"), ("2alpha", "2α", "#f0a030")):
            b = QtWidgets.QToolButton()
            b.setText(text)
            b.setCheckable(True)
            b.setObjectName("chipButton")
            b.toggled.connect(lambda on, k=key: self.set_ring(k, on))
            self.ring_buttons[key] = b
            ellipse = QtWidgets.QGraphicsEllipseItem()
            pen = pg.mkPen(color, width=1.5, style=QtCore.Qt.PenStyle.DashLine)
            pen.setCosmetic(True)
            ellipse.setPen(pen)
            ellipse.setZValue(20)
            label = pg.TextItem(text, color=color, anchor=(0, 1))
            label.setZValue(21)
            for item in (ellipse, label):
                item.hide()
                self.pane.vb.addItem(item, ignoreBounds=True)
            self.ring_items[key] = (ellipse, label)
        self.rings_row = hbox(*self.ring_buttons.values(), spacing=6)
        self.pane.add_control(self.rings_row, "Rings")

    def set_ring(self, key: str, on: bool) -> None:
        self.rings[key] = bool(on)
        self._update_rings()

    def _ring_angles(self) -> dict[str, float] | None:
        """mrad of each ring (``None`` without the convergence angle)."""
        a = self.model.conv_angle if self.model is not None else None
        return {"alpha": float(a), "2alpha": 2.0 * float(a)} if a else None

    def _update_rings(self) -> None:
        """The rings row and the rings follow the FFT on screen."""
        on_fft = self.fft and self.depth != "ortho" and self.model is not None
        self.pane.set_control_visible(self.rings_row, on_fft)
        angles = self._ring_angles()
        ks = self.pane.current_kspace() if on_fft else None
        lam = self.wavelength
        for key, b in self.ring_buttons.items():
            b.blockSignals(True)
            b.setChecked(self.rings[key])
            b.blockSignals(False)
            b.setEnabled(angles is not None and ks is not None and ks.dtheta is not None)
            if angles is None or lam is None:
                b.setToolTip("Needs the run's convergence angle and beam energy")
            else:
                k = angles[key] * 1e-3 / lam
                what = ("the bright-field disk's edge" if key == "alpha" else
                        "the highest frequency the bright-field disk overlaps transfer")
                b.setToolTip(f"{b.text()} = {angles[key]:.4g} mrad: k = {k:.4g} Å⁻¹, "
                             f"d = {1 / k:.3g} Å ({what})")
            ellipse, label = self.ring_items[key]
            r = ks.radius_px(angles[key]) if b.isEnabled() else None
            show = bool(self.rings[key] and r)
            ellipse.setVisible(show)
            label.setVisible(show)
            if show:
                # pixel (row, col) spans [col, col + 1] x [row, row + 1] in the view
                cx, cy = ks.origin[1] + 0.5, ks.origin[0] + 0.5
                ellipse.setRect(QtCore.QRectF(cx - r, cy - r, 2 * r, 2 * r))
                label.setPos(cx + r * 0.7071, cy - r * 0.7071)

    # ------------------------------------------------------------------ controls
    def set_quantity(self, q: str) -> None:
        self.quantity = q
        if self.projected:
            self.depth = self.projections[q]
        self._render()

    def set_mode(self, m) -> None:
        self.mode = m
        self._render()

    @property
    def projected(self) -> bool:
        return self.depth in ("sum", "mean", "prod")

    def _projection(self, wanted: str) -> str:
        """``wanted`` if the quantity offers it, else the quantity's own projection."""
        if wanted in views.PROJECTIONS[self.quantity]:
            return wanted
        return self.projections[self.quantity]

    def set_depth(self, d: str) -> None:
        if d in ("sum", "mean", "prod"):
            d = self._projection(d)
            self.projections[self.quantity] = d
        self.depth = d
        if d == "ortho":
            self.fft = False
        self._render()

    def set_slice(self, z: int) -> None:
        if z == self.slice:
            return
        self.slice = int(z)
        if self.projected:
            self.depth = "slice"
        if self.depth == "ortho" and self.ortho.stack is not None:
            self.ortho.set_z(self.slice)  # same stack: no new sections to compute
            self._sync()
            return
        self._render()

    def set_fov(self, f: str) -> None:
        self.fov = f
        self._render(reset=True)

    def set_fft(self, on: bool) -> None:
        self.fft = bool(on)
        self._render(reset=True)

    def set_change(self, on: bool) -> None:
        self.change = bool(on)
        self._render(reset=False)

    def _ortho_slice(self, z: int) -> None:
        self.slice = int(z)
        self._sync()

    def _sync(self) -> None:
        nz = self.model.n_slices if self.model is not None else 1
        nm = self.model.n_omodes if self.model is not None else 1
        for i, p in enumerate(self.panes):
            self.quantity_buttons[i].set_current(self.quantity)
            self.depth_buttons[i].set_current(self.depth)
            for how in ("sum", "mean", "prod"):
                self.depth_buttons[i].set_item_visible(
                    how, how in views.PROJECTIONS[self.quantity])
            self.depth_buttons[i].set_item_enabled("ortho", nz > 1)
            self.depth_buttons[i].set_item_enabled("slice", nz > 1)
            sl = self.slice_sliders[i]
            sl.set_count(nz)
            z = min(self.slice, max(nz - 1, 0))
            sl.set_value(z)
            sl.label.setText(self._slice_note(z, nz))
            p.set_control_visible(sl, nz > 1 and not self.projected)
            self.fov_buttons[i].set_current(self.fov)
            self.fft_buttons[i].set_current(self.fft)
            self.change_buttons[i].set_current(self.change)
            p.set_control_visible(self.mode_buttons[i], nm > 1)
        self.stack.setCurrentWidget(self.ortho if self.depth == "ortho" else self.pane)

    def _slice_note(self, z: int, nz: int) -> str:
        dz = self.model.slice_thickness if self.model is not None else None
        where = f"slice {z} of {nz}"
        if dz:
            where += f" · z = {z * dz:.4g} – {(z + 1) * dz:.4g} Å from the entrance"
        return where

    def _rebuild_modes(self) -> None:
        nm = self.model.n_omodes if self.model is not None else 1
        occ = self.model.occupancies() if self.model is not None else [1.0]
        for holder in self.mode_buttons:
            lay = holder.layout()
            clear_layout(lay)
            if nm > 1:
                items = [("Σ weighted", None)] + [(f"{i} ({100 * occ[i]:.0f}%)", i)
                                                   for i in range(nm)]
                seg = Segmented(items)
                seg.picked.connect(self.set_mode)
                seg.set_current(self.mode)
                lay.addWidget(seg)

    # ------------------------------------------------------------------ model
    def arrays(self) -> tuple[str, ...]:
        """The object arrays the quantity shown is computed from."""
        return views.ARRAYS[self.quantity]

    def images(self) -> list[tuple]:
        """What the pane shows of a model, to be computed ahead (:func:`.views.prepare`):
        a projection or the ortho view's levels; a slice costs nothing."""
        if self.projected:
            return [(self.quantity, self.mode, self.depth, self.fov)]
        if self.depth == "ortho" and self._levels_kept():
            return [(self.quantity, self.mode, "ortho", self.fov, *self._ortho_display())]
        return []

    def _levels_kept(self) -> bool:
        """The ortho view draws the values at Auto levels, which are kept with the model."""
        return (self.quantity != "complex" and not self.change and self.ortho.autoscale
                and self.ortho.cmap not in WRAPPED)

    def _ortho_display(self) -> tuple:
        return self.ortho.scaling, self.ortho.percentiles

    def show_model(self, model: ReconModel, ctx: Context) -> None:
        modes_changed = self.model is None or self.model.n_omodes != model.n_omodes
        self.model, self.ctx = model, ctx
        if self.mode is not None and self.mode >= model.n_omodes:
            self.mode = None
        if model.n_slices <= 1 and not self.projected:
            self.depth = self.projections[self.quantity]
        if modes_changed:
            self._rebuild_modes()
        self._render()

    def _render(self, reset: bool = False) -> None:
        self._sync()
        m = self.model
        if m is None:
            return
        key = (m.object_shape, self.fov, self.fft, self.depth == "ortho")
        reset = reset or key != self._last_key
        self._last_key = key
        dx = m.dx or 1.0
        units = UNITS if m.dx else "pixels"
        # the sum and the product of the slices have their own ranges (the mean and a
        # slice share one)
        self.displays[self.depth == "ortho"].use(
            (self.quantity, self.fft and self.depth != "ortho", self.change,
             self.depth if self.depth in ("sum", "prod") else None))
        q = self.quantity
        self.waiting = False
        if not m.has(self.arrays()) and callable(self.ctx.request_arrays):
            pane = self.panes[self.depth == "ortho"]  # not the last quantity's image
            pane.clear()
            pane.title.setText(f"Object {q}")
            pane.info.setText(f"reading the {q} of iteration {self.ctx.iteration}…")
            self._update_rings()
            self.waiting = True
            self.ctx.request_arrays()  # shown again when it arrives
            return
        what = {"phase": "phase (rad)", "amplitude": "amplitude",
                "complex": "complex (hue = phase)"}[q]
        change_note = ""
        before: ReconModel | None = None
        if self.change:
            prev = self.ctx.previous
            if prev is not None and not prev.has(self.arrays()):
                prev = None
            if prev is None and callable(self.ctx.request_previous):
                prev = self.ctx.request_previous() or None  # drawn again when it arrives
            if self.ctx.previous_iteration is None:
                change_note = "first saved iteration: nothing to compare"
            elif prev is None:
                change_note = f"reading iteration {self.ctx.previous_iteration}…"
            elif prev.object_shape != m.object_shape:
                change_note = "the object size changed: no difference"
            else:
                before = prev
                what = f"Δ {what}"
                change_note = f"change since iter {self.ctx.previous_iteration}"
        mode = "Σ modes" if self.mode is None and m.n_omodes > 1 else (
            f"mode {self.mode}" if self.mode is not None else "")
        if self.depth == "ortho":
            dz = m.slice_thickness or 1.0
            stack = views.object_stack(m, q, self.mode, self.fov)
            if before is not None:
                stack = stack - views.object_stack(before, q, self.mode, self.fov)
            levels = None
            if before is None and self._levels_kept():
                display = self._ortho_display()
                levels = {display: views.object_levels(m, q, self.mode, self.fov, *display)}
            self.ortho.set_stack(stack, step=dz, pixel_size=dx, units=units, levels=levels)
            self.ortho.set_z(min(self.slice, len(stack) - 1))
            self.ortho.title.setText(f"Object {what} · {mode}".rstrip(" ·"))
            self._update_rings()  # no FFT here: the rings go
            return
        nz = m.n_slices
        if self.projected:
            at = self.depth
            word = {"sum": "sum", "mean": "mean", "prod": "product"}[at]
            where = f"{word} of {nz} slices" if nz > 1 else ""
        else:
            at = min(self.slice, nz - 1)
            where = f"slice {at} of {nz}"
        if before is not None:
            img = views.object_change(m, before, q, self.mode, at, self.fov)
        else:
            img = views.object_image(m, q, self.mode, at, self.fov)
        title = f"Object {what}"
        self.pane.kspace = None
        if self.fft:
            img = image_fft(img)
            title = f"FFT of the object {q}"
            self.pane.kspace = fft_kspace(img.shape[1], m.dx, self.wavelength)
            units, dx = "A^-1", 1.0 / (dx * img.shape[1])  # square: one k step
        self.pane.set_image(img, reset=reset, pixel_size=dx, units=units, title=title)
        self._update_rings()
        self.pane.info.setText(" · ".join(s for s in (f"iter {m.niter}", where, mode,
                                                      "scanned area" if self.fov == "scan"
                                                      else "full canvas", change_note) if s))

    @property
    def wavelength(self) -> float | None:
        """The electron wavelength (Å) of the model's beam energy, if it is known."""
        kv = self.model.kv if self.model is not None else None
        return electron_wavelength(kv) if kv else None

    def clear(self) -> None:
        self.model = None
        self.pane.kspace = None
        self.pane.clear()
        self._update_rings()
        self.ortho.clear()

    def set_controls_visible(self, on: bool) -> None:
        for p in self.panes:
            p.set_controls_visible(on)

    def current_image(self) -> np.ndarray | None:
        return (self.ortho.raw if self.depth == "ortho" else self.pane.raw)
