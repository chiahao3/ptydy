"""The files panel (as in Velox), next to the run tabs; hidden until asked for.

A collapsible panel on the left of the run page (View ▸ *Files*,
:class:`~ptydy.gui.widgets.files_panel.FilesPanel`): *Open*, a card per open run (a
thumbnail of its object phase, its name with the tokens that tell it apart from the
others in the accent colour, format, state and iteration, a close button), and, when a
folder of runs was opened, *Folder*: the runs found in it (click one to open it next to
the others).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6 import QtCore, QtGui

from ..widgets.files_panel import FileCard, FilesPanel
from ..widgets.files_panel import thumbnail as _thumbnail
from .widgets import run_caption, state_icon

if TYPE_CHECKING:
    from ...recon.model import ReconModel
    from .app import ResultInspector
    from .session import OpenRun


def object_thumbnail(model: ReconModel) -> QtGui.QPixmap:
    """The object phase (summed over slices, scanned area), small."""
    from ...recon import views

    return _thumbnail(views.object_image(model, "phase", None, "sum", "scan"))


class RunCard(FileCard):
    def __init__(self, run: OpenRun, parent=None):
        super().__init__("Close this run", parent)
        self.run = run

    def update_run(self, segments, current: bool, thumb: QtGui.QPixmap | None) -> None:
        run = self.run
        self.update_card(segments, run_caption(run), current, str(run.path), thumb,
                         state_icon(run.status.state if run.status else None))


class ExplorerPanel(FilesPanel):
    def __init__(self, ins: ResultInspector, parent=None):
        super().__init__(ins.open_menu, "Open another run (model file, folder, recent)",
                         "Folder", parent)
        self.ins = ins
        self.cards: list[RunCard] = []
        self._thumbs: dict[str, tuple[str, QtGui.QPixmap]] = {}
        """Run key -> (model path, thumbnail) of the model last shown for that run."""
        self._pending: dict[str, ReconModel] = {}
        """Run key -> the model to draw its thumbnail from (the last one shown)."""
        self._thumb_timer = QtCore.QTimer(self)
        self._thumb_timer.setSingleShot(True)
        self._thumb_timer.setInterval(250)  # not on every step while playing
        self._thumb_timer.timeout.connect(self._draw_thumb)
        ins.runs_changed.connect(self.refresh)
        ins.model_shown.connect(self._model_shown)
        self.restyle()

    def set_folder_panel(self, panel) -> None:
        """The runs of the folder that was opened (the inspector's runs panel)."""
        self.set_section(panel, "explorerRuns")

    def showEvent(self, e) -> None:
        super().showEvent(e)
        self.refresh()  # it does not follow the runs while hidden

    def refresh(self) -> None:
        if not self.isVisible():
            return
        ins = self.ins
        runs = ins.open_runs
        keep = {c.run.key: c for c in self.cards if c.run in runs}
        for c in self.cards:
            if c.run.key not in keep or keep[c.run.key] is not c:
                c.hide()
                c.deleteLater()
        self.cards = []
        for run in runs:
            card = keep.get(run.key)
            if card is None:
                card = RunCard(run)
                card.clicked.connect(lambda r=run: ins.switch_to(r))
                card.close_clicked.connect(lambda r=run: ins.close_run(r))
            self.cards_lay.insertWidget(len(self.cards), card)
            self.cards.append(card)
            thumb = self._thumbs.get(run.key)
            card.update_run(ins.session.label_segments(run), run is ins.current,
                            thumb[1] if thumb else None)
        for key in list(self._thumbs):
            if key not in {r.key for r in runs}:
                del self._thumbs[key]
        self.open_title.setText(f"Open · {len(runs)}")

    def _model_shown(self, model: ReconModel) -> None:
        run = self.ins.current
        if run is None:
            return
        old = self._thumbs.get(run.key)
        if old is not None and old[0] == model.path:
            return
        self._pending[run.key] = model
        self._thumb_timer.start()

    def _draw_thumb(self) -> None:
        """Also while the panel is hidden, when it has no cards: :meth:`refresh` puts the
        thumbnails on them (keeping the models until then would keep their arrays)."""
        pending, self._pending = self._pending, {}
        open_keys = {r.key for r in self.ins.open_runs}
        for key, model in pending.items():
            if key not in open_keys:  # closed meanwhile
                continue
            try:
                pm = object_thumbnail(model)
            except Exception:  # a model without an object: no thumbnail
                continue
            self._thumbs[key] = (model.path, pm)
            card = next((c for c in self.cards if c.run.key == key), None)
            if card is not None:
                card.thumb.setPixmap(pm)

    def popup(self):
        return None

    def restyle(self) -> None:
        super().restyle()
        if hasattr(self, "ins"):
            self.refresh()
