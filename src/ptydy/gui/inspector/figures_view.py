"""The figures tab: PtyRAD's summary figures, following the iteration bar.

Two lists: the figures PtyRAD *saved* in the recon folder (``summary_*_iterNNNN.png``;
for the iteration on screen, the latest one saved at or before it), and the figures that
can be *drawn* now from the model on screen with PtyRAD's own plotting functions
(:mod:`ptydy.recon.figures`; needs PtyRAD installed). Images are cached, so flipping or
playing through iterations re-reads nothing.
"""

from __future__ import annotations

from collections import OrderedDict
from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from ...recon import figures as rfig
from ...recon.model import ReconModel
from .. import theme
from ..workers import run_async
from .common import Context, View, label, rgba_from_qimage

SAVED, DRAWN = "saved", "drawn"
PREFERRED = ("summary_convergence", "summary_loss", "summary_probe_modes_real_amp")
CACHE_ITEMS = 96


class FiguresView(View):
    title = "Figures"

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        lay.addWidget(split)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderHidden(True)
        self.tree.setMinimumWidth(220)
        self.tree.currentItemChanged.connect(lambda *_: self._show())
        self.saved_root = QtWidgets.QTreeWidgetItem(["Saved by PtyRAD"])
        self.drawn_root = QtWidgets.QTreeWidgetItem(["Draw with PtyRAD"])
        for r in (self.saved_root, self.drawn_root):
            r.setFlags(r.flags() & ~QtCore.Qt.ItemFlag.ItemIsSelectable)
            self.tree.addTopLevelItem(r)
        split.addWidget(self.tree)
        right = QtWidgets.QWidget()
        rl = QtWidgets.QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        rl.setSpacing(0)
        head = QtWidgets.QWidget()
        head.setObjectName("paneHeader")
        head.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground, True)
        hl = QtWidgets.QHBoxLayout(head)
        hl.setContentsMargins(8, 2, 4, 2)
        self.heading = label("", "paneTitle")
        self.info = label("", "paneInfo")
        hl.addWidget(self.heading)
        hl.addSpacing(6)
        hl.addWidget(self.info, 1)
        rl.addWidget(head)
        self.view = pg.GraphicsLayoutWidget()
        self.vb = self.view.addViewBox()
        self.vb.setAspectLocked(True)
        self.vb.invertY(True)
        self.vb.setMenuEnabled(False)
        self.image = pg.ImageItem()
        self.vb.addItem(self.image)
        rl.addWidget(self.view, 1)
        self.note = label("", "emptyHint")
        self.note.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.note.setWordWrap(True)
        rl.addWidget(self.note)
        split.addWidget(right)
        split.setStretchFactor(1, 4)

        self.model: ReconModel | None = None
        self.ctx = Context()
        self._images: OrderedDict = OrderedDict()
        self._drawing: set = set()
        self._shape = None
        self.shown: tuple | None = None
        """What is on screen: ``(kind, name, path or model path)``."""
        self.restyle()

    # ------------------------------------------------------------------ lists
    def _fill(self) -> None:
        folder = self.ctx.folder
        current = self.tree.currentItem()
        keep = current.data(0, QtCore.Qt.ItemDataRole.UserRole) if current else None
        names = folder.figure_names() if folder is not None else []
        drawn = rfig.available(self.model) if self.model is not None else []
        old = ([self.saved_root.child(i).data(0, QtCore.Qt.ItemDataRole.UserRole)
                for i in range(self.saved_root.childCount())],
               [self.drawn_root.child(i).data(0, QtCore.Qt.ItemDataRole.UserRole)
                for i in range(self.drawn_root.childCount())])
        new = ([(SAVED, n) for n in names], [(DRAWN, k) for k, _ in drawn])
        if old == new:
            return
        self.tree.blockSignals(True)
        for root in (self.saved_root, self.drawn_root):
            root.takeChildren()
        for n in names:
            it = QtWidgets.QTreeWidgetItem([n.removeprefix("summary_").replace("_", " ")])
            it.setData(0, QtCore.Qt.ItemDataRole.UserRole, (SAVED, n))
            it.setToolTip(0, n)
            self.saved_root.addChild(it)
        for key, text in drawn:
            it = QtWidgets.QTreeWidgetItem([text])
            it.setData(0, QtCore.Qt.ItemDataRole.UserRole, (DRAWN, key))
            self.drawn_root.addChild(it)
        self.saved_root.setHidden(not names)
        self.drawn_root.setHidden(not drawn)
        self.tree.expandAll()
        target = self._find(keep) or next((self._find((SAVED, n)) for n in PREFERRED
                                           if self._find((SAVED, n))), None) \
            or (self.saved_root.child(0) if names else self.drawn_root.child(0) if drawn else None)
        self.tree.blockSignals(False)
        if target is not None:
            self.tree.setCurrentItem(target)

    def _find(self, data):
        if data is None:
            return None
        for root in (self.saved_root, self.drawn_root):
            for i in range(root.childCount()):
                if root.child(i).data(0, QtCore.Qt.ItemDataRole.UserRole) == tuple(data):
                    return root.child(i)
        return None

    def select(self, kind: str, name: str) -> bool:
        it = self._find((kind, name))
        if it is not None:
            self.tree.setCurrentItem(it)
        return it is not None

    # ------------------------------------------------------------------ showing
    def show_model(self, model: ReconModel, ctx: Context) -> None:
        self.model, self.ctx = model, ctx
        self._fill()
        self._show()

    def refresh_list(self, ctx: Context) -> None:
        """New files in the folder (live)."""
        self.ctx = ctx
        self._fill()

    def _show(self) -> None:
        item = self.tree.currentItem()
        data = item.data(0, QtCore.Qt.ItemDataRole.UserRole) if item else None
        if not data:
            return
        kind, name = data
        it = self.ctx.iteration
        if kind == SAVED:
            folder = self.ctx.folder
            path = folder.figure_path(name, it) if folder is not None else None
            if path is None:
                self._blank(name, f"not saved at or before iteration {it}")
                return
            img = self._images.get(str(path))
            if img is None:
                q = QtGui.QImage(str(path))
                if q.isNull():
                    self._blank(name, f"cannot read {path.name}")
                    return
                img = rgba_from_qimage(q)
                self._remember(str(path), img)
            saved_it = _iter_of(path)
            info = (f"{path.name}" + (f" · saved at iter {saved_it}" if saved_it is not None
                                     else " · drawn once") +
                    (f" (showing iter {it})" if saved_it not in (None, it) else ""))
            self._set(img, name.removeprefix("summary_").replace("_", " "), info,
                      (SAVED, name, str(path)))
            return
        if self.model is None:
            return
        key = (name, self.model.path)
        img = self._images.get(key)
        label_text = rfig.SPECS[name].label
        if img is None:
            self._blank(label_text, "Drawing with PtyRAD…")
            if key not in self._drawing:
                self._drawing.add(key)
                run_async(rfig.draw_image, name, self.model, self.ctx.first,
                          on_done=lambda a, k=key: self._drawn(k, a),
                          on_error=lambda msg, k=key: self._draw_failed(k, msg))
            return
        self._set(img, label_text, f"drawn by PtyRAD's {rfig.SPECS[name].function} from "
                                   f"{Path(self.model.path).name}", (DRAWN, name, self.model.path))

    def _drawn(self, key, img: np.ndarray) -> None:
        self._drawing.discard(key)
        self._remember(key, img)
        self._show()

    def _draw_failed(self, key, msg: str) -> None:
        self._drawing.discard(key)
        self._blank(key[0], "PtyRAD could not draw it: " + msg.strip().splitlines()[-1])

    def _remember(self, key, img) -> None:
        self._images[key] = img
        self._images.move_to_end(key)
        while len(self._images) > CACHE_ITEMS:
            self._images.popitem(last=False)

    def _set(self, img: np.ndarray, title: str, info: str, shown) -> None:
        self.note.hide()
        self.view.show()
        self.image.setImage(img, levels=(0, 255))
        if img.shape[:2] != self._shape:
            self._shape = img.shape[:2]
            self.vb.autoRange(padding=0.01)
        self.heading.setText(title)
        self.info.setText(info)
        self.shown = shown

    def _blank(self, title: str, note: str) -> None:
        self.heading.setText(title)
        self.info.setText("")
        self.note.setText(note)
        self.note.show()
        self.shown = None

    def clear(self) -> None:
        self.model = None
        self.ctx = Context()
        for root in (self.saved_root, self.drawn_root):
            root.takeChildren()
        self.image.clear()
        self._images.clear()  # _shape stays: the same figure of another run keeps the zoom
        self.shown = None

    def restyle(self) -> None:
        self.view.setBackground(theme.current().image_bg)


def _iter_of(path: Path) -> int | None:
    from ...recon.folder import split_iter

    parts = split_iter(path)
    return parts[1] if parts else None
