"""The inspector's first tab: a dashboard to check a run at a glance.

Four tiles: the object phase (depth sum over the scanned area), the probe (incoherent
|ψ| with one thumbnail per mode), the loss curve of the whole run so far (live from the
log), and the facts (setup, positions, timing). Each tile links to its full tab, where
the controls are; the tiles themselves have none.
"""

from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtWidgets

from ...recon import probe as pr
from ...recon import views
from ...recon.model import ReconModel
from ..widgets.image_pane import ImagePane
from ..widgets.ribbon import tool_button
from .common import UNITS, Context, View, fmt_value, label
from .widgets import LossPlot, ModeStrip


class Tile(QtWidgets.QFrame):
    open_requested = QtCore.Signal()

    def __init__(self, title: str, body: QtWidgets.QWidget, link: str = "Open ›",
                 parent=None):
        super().__init__(parent)
        self.setObjectName("tile")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        head = QtWidgets.QWidget()
        head.setObjectName("paneHeader")
        head.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground, True)
        hl = QtWidgets.QHBoxLayout(head)
        hl.setContentsMargins(8, 2, 4, 2)
        self.title = label(title, "paneTitle")
        self.info = label("", "paneInfo")
        hl.addWidget(self.title)
        hl.addSpacing(6)
        hl.addWidget(self.info, 1)
        if link:
            b = tool_button(link, self.open_requested.emit, tip=f"Open the {title.lower()} tab")
            b.setObjectName("paneTool")
            hl.addWidget(b)
        lay.addWidget(head)
        lay.addWidget(body, 1)


class OverviewView(View):
    title = "Overview"
    open_tab = QtCore.Signal(str)
    iteration_clicked = QtCore.Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        grid = QtWidgets.QGridLayout(self)
        grid.setContentsMargins(8, 8, 8, 8)
        grid.setSpacing(8)

        self.object_pane = ImagePane("", cmap="gray", percentiles=(0.5, 99.5))
        self.object_pane.set_controls_visible(False)
        self.object_pane.header_tools.parentWidget().hide()  # the tile has the header
        self.object_tile = Tile("Object phase", self.object_pane)
        self.object_tile.open_requested.connect(lambda: self.open_tab.emit("object"))

        probe_body = QtWidgets.QWidget()
        pl = QtWidgets.QVBoxLayout(probe_body)
        pl.setContentsMargins(0, 0, 0, 0)
        pl.setSpacing(0)
        self.probe_pane = ImagePane("", cmap="inferno", percentiles=(0.0, 100.0))
        self.probe_pane.set_controls_visible(False)
        self.probe_pane.header_tools.parentWidget().hide()
        self.modes = ModeStrip(selectable=False)
        pl.addWidget(self.probe_pane, 1)
        pl.addWidget(self.modes)
        self.probe_tile = Tile("Probe |ψ|", probe_body)
        self.probe_tile.open_requested.connect(lambda: self.open_tab.emit("probe"))

        self.loss = LossPlot()
        self.loss.iteration_clicked.connect(self.iteration_clicked.emit)
        self.loss_tile = Tile("Loss", self.loss, link="Figures ›")
        self.loss_tile.open_requested.connect(lambda: self.open_tab.emit("figures"))

        self.facts = QtWidgets.QTreeWidget()
        self.facts.setObjectName("factsTree")
        self.facts.setHeaderHidden(True)
        self.facts.setColumnCount(2)
        self.facts.setRootIsDecorated(False)
        self.facts.setIndentation(0)
        self.facts.setUniformRowHeights(True)
        self.facts_tile = Tile("Run", self.facts, link="Metadata ›")
        self.facts_tile.open_requested.connect(lambda: self.open_tab.emit("metadata"))

        self.problem = label("", "paneTitle")  # why the run's model could not be read
        self.problem.setWordWrap(True)
        self.problem.setTextInteractionFlags(
            QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.problem.hide()

        grid.addWidget(self.problem, 0, 0, 1, 2)
        grid.addWidget(self.object_tile, 1, 0)
        grid.addWidget(self.probe_tile, 1, 1)
        grid.addWidget(self.loss_tile, 2, 0)
        grid.addWidget(self.facts_tile, 2, 1)
        grid.setRowStretch(1, 3)
        grid.setRowStretch(2, 2)
        grid.setColumnStretch(0, 1)
        grid.setColumnStretch(1, 1)
        self._shape = None

    def show_problem(self, text: str) -> None:
        """Why there is no model on screen, above the tiles (``""`` hides it)."""
        self.problem.setText(text)
        self.problem.setVisible(bool(text))

    def show_model(self, model: ReconModel, ctx: Context) -> None:
        self.show_problem("")
        img = views.object_image(model, "phase", None, "sum", "scan")
        first = self._shape != img.shape
        self._shape = img.shape
        self.object_pane.set_image(img, reset=first, pixel_size=model.dx or 1.0,
                                   units=UNITS if model.dx else "pixels")
        nz = model.n_slices
        self.object_tile.info.setText(
            f"iter {model.niter} · sum of {nz} slice{'s' * (nz != 1)} · scanned area"
            + (f" · {model.n_omodes} modes" if model.n_omodes > 1 else ""))
        if model.probe is not None:
            amp = pr.incoherent_amplitude(model.probe)
            self.probe_pane.set_image(amp, reset=first, pixel_size=model.dx or 1.0,
                                      units=UNITS if model.dx else "pixels")
            self.modes.set_modes(model.probe)
            self.probe_tile.info.setText(f"{model.n_pmodes} mode(s), real space, incoherent sum")
        self.update_loss(ctx, model)
        self._facts(model, ctx)

    def update_loss(self, ctx: Context, model: ReconModel | None) -> None:
        it, loss = views.loss_curve(ctx.folder, model)
        saved = ctx.folder.iterations if ctx.folder is not None else (
            [model.niter] if model is not None and model.niter else [])
        self.loss.set_data(it, loss, saved, ctx.iteration)
        last = f"{loss[-1]:.5g} at iter {int(it[-1])}" if len(it) else ""
        self.loss_tile.info.setText(last)

    def set_current(self, iteration: int | None) -> None:
        self.loss.set_current(iteration)

    def show_pending(self, ctx: Context, iteration: int | None) -> None:
        """A running job with no saved model yet: when the first one is due, the loss so
        far, and the settings from the params file."""
        from ...recon.model import param, params_version

        folder = ctx.folder
        nxt = folder.next_save(iteration) if folder is not None else None
        every = folder.save_every() if folder is not None else None
        text = "no model saved yet" + (f" · the first at iteration {nxt}" if nxt else "") + (
            f" (saved every {every})" if every else "")
        self.object_tile.info.setText(text)
        self.probe_tile.info.setText(text)
        self.update_loss(ctx, None)
        params = folder.params() if folder is not None else {}
        fmt = params_version(params)
        rows = [("Params file", folder.params_path.name if folder and folder.params_path else None),
                ("Format", {"ptyrad-v1": "PtyRAD v1 params", "ptyrad-v2": "PtyRAD v2 params"}.get(fmt))]
        for label_text, key, unit in (("Planned iterations", "niter", ""),
                                      ("Saved every", "save_iters", " iterations"),
                                      ("Beam", "kv", " kV"), ("Convergence", "conv_angle", " mrad"),
                                      ("Slices", "n_slices", ""), ("Slice thickness", "slice_thickness", " Å"),
                                      ("Probe modes", "pmodes", ""), ("Object type", "object_type", ""),
                                      ("Probe type", "probe_type", ""), ("Batch", "batch_size", ""),
                                      ("Data", "data_path", "")):
            v = param(params, key, fmt)
            rows.append((label_text, None if v is None else f"{v}{unit}"))
        if folder is not None and folder.log.path is not None:
            rows.append(("Device", folder.log.device))
            rows.append(("Log", folder.log.path.name))
        self.facts.clear()
        for k, v in rows:
            if v is not None:
                self.facts.addTopLevelItem(QtWidgets.QTreeWidgetItem([k, str(v)]))
        self.facts.resizeColumnToContents(0)

    def _facts(self, m: ReconModel, ctx: Context) -> None:
        step, batch = m.param("scan_step"), m.param("batch_size")  # phaser saves neither
        rows = [("Format", f"{m.format_label} (schema {m.schema})"),
                ("Iteration", f"{m.niter}" + (f" of {m.planned_iterations}" if m.planned_iterations else "")),
                ("Started from", m.started_from),
                ("Object", f"{m.object_type}, {m.n_omodes} × {m.n_slices} × "
                           f"{m.object_shape[2]} × {m.object_shape[3]}"),
                ("Pixel", f"{m.dx:.4g} Å" if m.dx else None),
                ("Slices", f"{m.n_slices} × {m.slice_thickness:.4g} Å = "
                           f"{m.n_slices * m.slice_thickness:.4g} Å"
                 if m.slice_thickness else None),
                ("Probe", f"{m.probe_type}, {m.n_pmodes} modes, {m.probe_shape[0]} px"),
                ("Beam", f"{fmt_value(m.kv)} kV, {fmt_value(m.conv_angle)} mrad"),
                ("Scan", f"{m.n_scan_slow} × {m.n_scan_fast}"
                         + (f", step {fmt_value(step)} Å" if step else "")
                 if m.n_scan_slow else None),
                ("Batch", None if batch is None else fmt_value(batch)),
                ("Device", (ctx.folder.log.device if ctx.folder is not None else None) or m.device),
                ("Time / iter", f"{m.avg_iter_t:.3g} s" if m.avg_iter_t else None)]
        st = views.position_stats(m, ctx.first)
        if st["rms"] is not None and m.dx:
            rows.append(("Positions", f"moved {st['rms'] * m.dx:.3g} Å RMS, "
                                      f"{st['max'] * m.dx:.3g} Å max (vs {st['reference']})"))
        if m.aberrations:
            a = m.aberrations[0]
            rows.append(("Aberrations", ", ".join(f"{k} {v:.4g}" for k, v in list(a.items())[:4])
                         + " Å (first wave, PtyRAD)"))
        if m.learned_extras:
            rows.append(("Also learned", ", ".join(m.learned_extras)))
        rows += [("Note", w) for w in m.warnings]
        self.facts.clear()
        for k, v in rows:
            if v is None:
                continue
            item = QtWidgets.QTreeWidgetItem([k, str(v)])
            item.setToolTip(1, str(v))
            self.facts.addTopLevelItem(item)
        self.facts.resizeColumnToContents(0)

    def clear(self) -> None:
        self.show_problem("")
        self.object_tile.info.setText("")
        self.probe_tile.info.setText("")
        self.object_pane.clear()
        self.probe_pane.clear()
        self.modes.set_modes(np.zeros((0, 2, 2), np.complex64))
        self.loss.clear()
        self.facts.clear()  # _shape stays: a run of the same size keeps the zoom
