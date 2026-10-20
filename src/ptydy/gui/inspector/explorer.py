"""The files panel (as in Velox), next to the run tabs; hidden until asked for.

A collapsible panel on the left of the run page (View ▸ *Files*): *Open*, a card per open
run (a thumbnail of its object phase, its name with the tokens that tell it apart from
the others in the accent colour, format, state and iteration, a close button), and,
when a folder of runs was opened, *Folder*: the runs found in it (click one to open it
next to the others).
"""

from __future__ import annotations

import html
from typing import TYPE_CHECKING

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from .. import theme
from .common import gray_qimage, label
from .widgets import run_caption, state_icon

if TYPE_CHECKING:
    from ...recon.model import ReconModel
    from .app import ResultInspector
    from .session import OpenRun

_ICONS = {
    "sw_close": '<path d="M4.5 4.5l7 7M11.5 4.5l-7 7" stroke="{c}" stroke-width="1.4" '
                'stroke-linecap="round"/>',
    "sw_add": '<path d="M8 3.5v9M3.5 8h9" stroke="{c}" stroke-width="1.4" '
              'stroke-linecap="round"/>',
    "sw_collapse": '<path d="M9.5 3.5L5 8l4.5 4.5M13 3.5v9" fill="none" stroke="{c}" '
                   'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>',
}
for _k, _v in _ICONS.items():
    theme.register_icon(_k, _v)

THUMB = 52
THUMB_PX = 160
"""The object is reduced to about this many pixels across before it is drawn."""


def icon(name: str, color: str | None = None) -> QtGui.QIcon:
    return QtGui.QIcon(theme.icon_path(name, color or theme.current().text))


def name_html(segments: list[tuple[str, bool]]) -> str:
    accent = theme.current().accent
    # a zero-width space after each separator lets long names wrap there
    return "".join(f'<b style="color:{accent}">{html.escape(t)}</b>' if d
                   else html.escape(t).replace("_", "_​").replace("/", "/​")
                   for t, d in segments)


def object_thumbnail(model: ReconModel) -> QtGui.QPixmap:
    """The object phase (summed over slices, scanned area), small."""
    from ...recon import views

    img = views.project(views.object_stack(model, "phase", None, "scan"), "phase")
    step = max(1, int(np.ceil(max(img.shape) / THUMB_PX)))
    q = gray_qimage(img[::step, ::step], "gray")
    return QtGui.QPixmap.fromImage(q).scaled(
        THUMB, THUMB, QtCore.Qt.AspectRatioMode.KeepAspectRatio,
        QtCore.Qt.TransformationMode.SmoothTransformation)


class RunCard(QtWidgets.QFrame):
    clicked = QtCore.Signal()
    close_clicked = QtCore.Signal()

    def __init__(self, run: OpenRun, parent=None):
        super().__init__(parent)
        self.run = run
        self.current = False
        self.setObjectName("runCard")
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_Hover, True)
        self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(8, 6, 4, 6)
        lay.setSpacing(8)
        self.thumb = QtWidgets.QLabel()
        self.thumb.setObjectName("runThumb")
        self.thumb.setFixedSize(THUMB, THUMB)
        self.thumb.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.thumb, 0, QtCore.Qt.AlignmentFlag.AlignTop)
        col = QtWidgets.QVBoxLayout()
        col.setSpacing(2)
        self.name = label("", "runCardName")
        self.name.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.name.setWordWrap(True)
        self.name.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,
                                QtWidgets.QSizePolicy.Policy.Preferred)
        cap = QtWidgets.QHBoxLayout()
        cap.setSpacing(5)
        self.dot = QtWidgets.QLabel()
        self.caption = label("", "paneInfo")
        cap.addWidget(self.dot)
        cap.addWidget(self.caption, 1)
        col.addWidget(self.name)
        col.addLayout(cap)
        col.addStretch(1)
        lay.addLayout(col, 1)
        self.close_button = QtWidgets.QToolButton()
        self.close_button.setObjectName("rowClose")
        self.close_button.setAutoRaise(True)
        self.close_button.setToolTip("Close this run")
        self.close_button.clicked.connect(lambda *_: self.close_clicked.emit())
        lay.addWidget(self.close_button, 0, QtCore.Qt.AlignmentFlag.AlignTop)

    def update_run(self, segments, current: bool, thumb: QtGui.QPixmap | None) -> None:
        run = self.run
        self.current = current
        self.setProperty("current", current)
        self.style().unpolish(self)
        self.style().polish(self)
        self.name.setText(name_html(segments))
        self.caption.setText(run_caption(run))
        self.dot.setPixmap(state_icon(run.status.state if run.status else None).pixmap(10, 10))
        self.setToolTip(str(run.path))
        if thumb is not None:
            self.thumb.setPixmap(thumb)
        self.close_button.setIcon(icon("sw_close", theme.current().muted))

    def mouseReleaseEvent(self, e: QtGui.QMouseEvent) -> None:
        if e.button() == QtCore.Qt.MouseButton.LeftButton \
                and self.rect().contains(e.position().toPoint()):
            self.clicked.emit()
        super().mouseReleaseEvent(e)


class ExplorerPanel(QtWidgets.QWidget):
    collapsed = QtCore.Signal()

    def __init__(self, ins: ResultInspector, parent=None):
        super().__init__(parent)
        self.ins = ins
        self.setObjectName("explorer")
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setMinimumWidth(220)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        head = QtWidgets.QWidget()
        head.setObjectName("explorerHead")
        hl = QtWidgets.QHBoxLayout(head)
        hl.setContentsMargins(10, 4, 4, 4)
        hl.setSpacing(2)
        hl.addWidget(label("FILES", "ribbonCaption"))
        hl.addStretch(1)
        self.add_button = QtWidgets.QToolButton()
        self.add_button.setObjectName("runTabAdd")
        self.add_button.setAutoRaise(True)
        self.add_button.setToolTip("Open another run (model file, folder, recent)")
        self.add_button.setMenu(ins.open_menu)
        self.add_button.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        self.collapse_button = QtWidgets.QToolButton()
        self.collapse_button.setObjectName("runTabAdd")
        self.collapse_button.setAutoRaise(True)
        self.collapse_button.setToolTip("Hide the files panel (View ▸ Files shows it again)")
        self.collapse_button.clicked.connect(lambda *_: self.collapsed.emit())
        hl.addWidget(self.add_button)
        hl.addWidget(self.collapse_button)
        lay.addWidget(head)

        self.split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.split.setChildrenCollapsible(False)
        top = QtWidgets.QWidget()
        tl = QtWidgets.QVBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.setSpacing(0)
        self.open_title = label("Open", "sectionTitle")
        self.open_title.setContentsMargins(10, 0, 10, 4)
        tl.addWidget(self.open_title)
        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setObjectName("explorerScroll")
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QtWidgets.QWidget()
        body.setObjectName("explorerBody")
        self.cards_lay = QtWidgets.QVBoxLayout(body)
        self.cards_lay.setContentsMargins(0, 0, 0, 0)
        self.cards_lay.setSpacing(1)
        self.cards_lay.addStretch(1)
        self.scroll.setWidget(body)
        tl.addWidget(self.scroll, 1)
        self.split.addWidget(top)
        self.folder_box = QtWidgets.QWidget()
        fl = QtWidgets.QVBoxLayout(self.folder_box)
        fl.setContentsMargins(0, 0, 0, 0)
        fl.setSpacing(0)
        fl.addWidget(label("Folder", "sectionTitle"), 0)
        fl.itemAt(0).widget().setContentsMargins(10, 0, 10, 0)
        self.split.addWidget(self.folder_box)
        self.folder_box.hide()
        lay.addWidget(self.split, 1)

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

    def set_folder_panel(self, panel: QtWidgets.QWidget) -> None:
        """The runs of the folder that was opened (the inspector's runs panel)."""
        self.folder_box.layout().addWidget(panel, 1)
        panel.setObjectName("explorerRuns")

    def show_folder(self, on: bool) -> None:
        self.folder_box.setVisible(on)
        if on:
            h = max(self.split.height(), 400)
            self.split.setSizes([h // 2, h - h // 2])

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
        pending, self._pending = self._pending, {}
        for key, model in pending.items():
            card = next((c for c in self.cards if c.run.key == key), None)
            if card is None:  # closed meanwhile
                continue
            try:
                pm = object_thumbnail(model)
            except Exception:  # a model without an object: no thumbnail
                continue
            self._thumbs[key] = (model.path, pm)
            card.thumb.setPixmap(pm)

    def popup(self):
        return None

    def restyle(self) -> None:
        self.add_button.setIcon(icon("sw_add"))
        self.collapse_button.setIcon(icon("sw_collapse", theme.current().muted))
        self.refresh()

