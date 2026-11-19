"""The data viewer's files panel (View ▸ *Files*), the inspector's
:class:`~ptydy.gui.widgets.files_panel.FilesPanel` with datasets:

- *Open*: a card per open dataset (a thumbnail of its virtual image, its name with what
  tells it apart in the accent colour, scan and detector size, memory, a close button);
  click one to show it
- *Folder*: a file browser of the folder of the dataset on screen, listing the files
  ptydy reads (and the folders); double-click one to open it next to the others. Open
  datasets are in bold. It stays where the user browsed while the dataset on screen is
  under it.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ..io.base import is_memmap, supported_suffixes
from ..io.hierarchy import zarr_store_root
from . import theme
from .open_items import path_key
from .widgets.files_panel import FileCard, FilesPanel, icon, thumbnail

if TYPE_CHECKING:
    from .viewer import DataViewer, OpenDataset

theme.register_icon("fp_up", '<path d="M8 12.5v-9M4 7.5l4-4 4 4" fill="none" stroke="{c}" '
                             'stroke-width="1.5" stroke-linecap="round" '
                             'stroke-linejoin="round"/>')
theme.register_icon("fp_folder", '<path d="M2.5 4.5h4l1.5 1.5h5.5v6.5h-11z" fill="none" '
                                 'stroke="{c}" stroke-width="1.3" stroke-linejoin="round"/>')

THUMB_DELAY_MS = 250
"""The thumbnail follows the virtual image this long after it changed (not while dragging)."""


def caption(dc) -> str:
    """``24×28 · 32×36 · 0.10 GB · RAM`` (scan, detector, size, where the data are)."""
    (sr, sc), (dr, dcol) = dc.scan_shape, dc.det_shape
    return (f"{sr}×{sc} · {dr}×{dcol} · {dc.nbytes / 1e9:.2f} GB · "
            + ("memory-mapped" if is_memmap(dc.data) else "RAM"))


class DatasetCard(FileCard):
    def __init__(self, entry: OpenDataset, parent=None):
        super().__init__("Close this dataset", parent)
        self.entry = entry
        self.thumb_of = None
        """The image the thumbnail was drawn from."""


class _Model(QtWidgets.QFileSystemModel):
    """Files ptydy reads; the open ones in bold."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.open_keys: set[str] = set()
        self.setNameFilters([f"*{s}" for s in sorted(supported_suffixes())])
        self.setNameFilterDisables(False)  # hide what does not match (not grey it)
        self.setFilter(QtCore.QDir.Filter.AllDirs | QtCore.QDir.Filter.Files
                       | QtCore.QDir.Filter.NoDotAndDotDot)
        self._bold = QtGui.QFont()
        self._bold.setBold(True)

    def data(self, index, role=QtCore.Qt.ItemDataRole.DisplayRole):
        if role == QtCore.Qt.ItemDataRole.FontRole and self.open_keys \
                and path_key(Path(self.filePath(index))) in self.open_keys:
            return self._bold
        return super().data(index, role)


class FolderBrowser(QtWidgets.QWidget):
    """A folder row (name, *up*, *choose*) over a tree of the dataset files in it."""

    open_requested = QtCore.Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        row = QtWidgets.QHBoxLayout()
        row.setContentsMargins(10, 2, 4, 2)
        row.setSpacing(2)
        self.folder_label = QtWidgets.QLabel("")
        self.folder_label.setObjectName("paneInfo")
        self.folder_label.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,
                                        QtWidgets.QSizePolicy.Policy.Preferred)
        self.up_button = QtWidgets.QToolButton()
        self.up_button.setObjectName("runTabAdd")
        self.up_button.setAutoRaise(True)
        self.up_button.setToolTip("The folder above")
        self.up_button.clicked.connect(lambda *_: self.go_up())
        self.choose_button = QtWidgets.QToolButton()
        self.choose_button.setObjectName("runTabAdd")
        self.choose_button.setAutoRaise(True)
        self.choose_button.setToolTip("Browse another folder…")
        self.choose_button.clicked.connect(lambda *_: self.choose())
        row.addWidget(self.folder_label, 1)
        row.addWidget(self.up_button)
        row.addWidget(self.choose_button)
        lay.addLayout(row)
        self.model = _Model(self)
        self.tree = QtWidgets.QTreeView()
        self.tree.setObjectName("explorerTree")
        self.tree.setModel(self.model)
        for col in (1, 2, 3):  # size, type, date: the name is enough in a side panel
            self.tree.hideColumn(col)
        self.tree.setHeaderHidden(True)
        self.tree.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.tree.setUniformRowHeights(True)
        self.tree.setToolTip("Double-click a file to open it next to the datasets open")
        self.tree.activated.connect(self._activated)
        self.tree.setSortingEnabled(True)
        self.tree.sortByColumn(0, QtCore.Qt.SortOrder.AscendingOrder)
        lay.addWidget(self.tree, 1)
        self._root: Path | None = None
        self.restyle()

    def root(self) -> Path | None:
        return self._root

    def set_root(self, folder) -> None:
        folder = Path(folder)
        if self._root is not None and path_key(self._root) == path_key(folder):
            return
        self._root = folder
        self.model.setRootPath(str(folder))
        self.tree.setRootIndex(self.model.index(str(folder)))
        self.folder_label.setText(folder.name or str(folder))
        self.folder_label.setToolTip(str(folder))

    def follow(self, path: Path | None) -> None:
        """Show the folder of ``path`` (the dataset on screen) unless it is under the
        folder browsed already."""
        if path is None or not path.parent.is_dir():
            return
        if self._root is not None:
            root = path_key(self._root)
            if path_key(path.parent) == root or path_key(path).startswith(root.rstrip("/") + "/"):
                return
        self.set_root(path.parent)

    def go_up(self) -> None:
        if self._root is not None and self._root.parent != self._root:
            self.set_root(self._root.parent)

    def choose(self) -> None:
        folder = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Browse a folder of datasets", str(self._root or ""))
        if folder:
            self.set_root(folder)

    def names(self) -> list[str]:
        """The entries under the folder, as listed (for tests)."""
        root = self.tree.rootIndex()
        return [self.model.fileName(self.model.index(i, 0, root))
                for i in range(self.model.rowCount(root))]

    def is_open(self, path) -> bool:
        return path_key(Path(path)) in self.model.open_keys

    def set_open(self, keys: set[str]) -> None:
        """The open datasets' files (shown in bold)."""
        keys = {k.split("::", 1)[0] for k in keys}
        if keys != self.model.open_keys:
            self.model.open_keys = keys
            self.tree.viewport().update()

    def open_file(self, path) -> None:
        self.open_requested.emit(str(path))

    def _activated(self, index) -> None:
        p = Path(self.model.filePath(index))
        # a .zarr is a folder, and so is a store not named .zarr
        if p.is_file() or p.suffix.lower() in supported_suffixes() or \
                zarr_store_root(p) == p:
            self.open_file(p)

    def restyle(self) -> None:
        self.up_button.setIcon(icon("fp_up"))
        self.choose_button.setIcon(icon("fp_folder"))


class DatasetFilesPanel(FilesPanel):
    def __init__(self, viewer: DataViewer, parent=None):
        super().__init__(viewer.open_menu, "Open another dataset (the loaders, recent files)",
                         "Folder", parent)
        self.viewer = viewer
        self.cards: list[DatasetCard] = []
        self.browser = FolderBrowser()
        self.browser.open_requested.connect(viewer.open_path)
        self.set_section(self.browser, "explorerFolder")
        self.show_folder(True)
        self._thumb_timer = QtCore.QTimer(self)
        self._thumb_timer.setSingleShot(True)
        self._thumb_timer.setInterval(THUMB_DELAY_MS)
        self._thumb_timer.timeout.connect(self._draw_thumbs)
        self._sources: dict[str, np.ndarray] = {}
        """Dataset key -> the image its thumbnail shows (its last virtual image)."""
        viewer.datasets_changed.connect(self.refresh)
        viewer.virtual_image_changed.connect(self._virtual_changed)
        self.restyle()

    def showEvent(self, e) -> None:
        super().showEvent(e)
        self.refresh()  # it does not follow the datasets while hidden

    def refresh(self) -> None:
        v = self.viewer
        entries = v.open_datasets
        # closed datasets go even while hidden: a card (or a source) would keep one alive
        keep = {id(c.entry): c for c in self.cards if c.entry in entries}
        for c in self.cards:
            if keep.get(id(c.entry)) is not c:
                c.hide()
                c.deleteLater()
        self.cards = [c for c in self.cards if keep.get(id(c.entry)) is c]
        for key in list(self._sources):
            if key not in {e.key for e in entries}:
                del self._sources[key]
        self._note_current()
        if not self.isVisible():
            return
        self.cards = []
        for entry in entries:
            card = keep.get(id(entry))
            if card is None:
                card = DatasetCard(entry)
                card.clicked.connect(lambda e=entry: v.switch_to(e))
                card.close_clicked.connect(lambda e=entry: v.close_dataset(e))
            self.cards_lay.insertWidget(len(self.cards), card)
            self.cards.append(card)
            from .viewer import dataset_tooltip

            card.update_card(v.session.label_segments(entry), caption(entry.datacube),
                             entry is v.current, dataset_tooltip(entry))
        self.open_title.setText(f"Open · {len(entries)}")
        self.browser.set_open({e.key for e in entries if e.datacube.source})
        if v.current is not None and v.current.datacube.source:
            self.browser.follow(Path(v.current.datacube.source))
        elif self.browser.root() is None:
            last = v.settings.value("last_dir", "")
            if last and Path(last).is_dir():
                self.browser.set_root(last)
        self._draw_thumbs()

    def _note_current(self) -> None:
        v = self.viewer
        if v.current is not None and v.virtual_of is v.current \
                and v.virtual_pane.raw is not None:
            self._sources[v.current.key] = v.virtual_pane.raw

    def _virtual_changed(self) -> None:
        self._note_current()
        if self.isVisible():
            self._thumb_timer.start()

    def _draw_thumbs(self) -> None:
        """Thumbnails whose image changed (a reduced copy: ~1 ms each)."""
        for card in self.cards:
            src = self._sources.get(card.entry.key)
            if src is None or src is card.thumb_of:
                continue
            try:
                card.thumb.setPixmap(thumbnail(src))
            except Exception:  # an image that cannot be drawn small: keep the old one
                continue
            card.thumb_of = src

    def restyle(self) -> None:
        super().restyle()
        if hasattr(self, "browser"):
            self.browser.restyle()
            self.refresh()
