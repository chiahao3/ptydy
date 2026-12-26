"""The metadata tab: everything the model file says, as a filterable tree.

Sections: the summary, the parameters PtyRAD ran with (v1: ``init_params`` /
``recon_params`` / ...; v2: ``experiment`` / ``data`` / ``probe`` / ``object`` / ...),
the run and its components (v2) or model attributes (v1), the provenance record, and the
raw HDF5 listing of the file (read when first expanded). Type in the filter to show only
matching keys or values; right-click (or Ctrl+C) copies a value or its path.
"""

from __future__ import annotations

import json

import h5py
import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ...recon import h5
from ...recon.model import ReconModel
from .common import Context, View

PATH_ROLE = QtCore.Qt.ItemDataRole.UserRole
MAX_TEXT = 300


def _text(v) -> str:
    if isinstance(v, h5.ArrayInfo):
        return str(v)
    if isinstance(v, np.ndarray):
        if v.size <= 12:
            return np.array2string(v, precision=6, separator=", ")
        return f"{v.dtype} array {' × '.join(map(str, v.shape))}"
    if isinstance(v, float):
        return f"{v:.8g}"
    s = repr(v) if isinstance(v, (list, tuple)) else str(v)
    return s if len(s) <= MAX_TEXT else s[:MAX_TEXT] + " …"


def _kind(v) -> str:
    if isinstance(v, h5.ArrayInfo):
        return "dataset"
    if isinstance(v, np.ndarray):
        return f"{v.dtype}{list(v.shape)}"
    if v is None:
        return "None"
    return type(v).__name__


class MetadataView(View):
    title = "Metadata"

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(4)
        self.filter = QtWidgets.QLineEdit()
        self.filter.setPlaceholderText("Filter keys and values (e.g. kv, niter, lr, C10)…")
        self.filter.setClearButtonEnabled(True)
        self.filter.textChanged.connect(self.apply_filter)
        lay.addWidget(self.filter)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setColumnCount(3)
        self.tree.setHeaderLabels(["Key", "Value", "Type"])
        self.tree.setUniformRowHeights(True)
        self.tree.setAlternatingRowColors(True)
        self.tree.header().setSectionResizeMode(0, QtWidgets.QHeaderView.ResizeMode.Interactive)
        self.tree.header().setStretchLastSection(False)
        self.tree.header().setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.tree.setContextMenuPolicy(QtCore.Qt.ContextMenuPolicy.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._menu)
        self.tree.itemExpanded.connect(self._expanded)
        lay.addWidget(self.tree, 1)
        copy = QtGui.QAction(self)
        copy.setShortcut(QtGui.QKeySequence.StandardKey.Copy)
        copy.setShortcutContext(QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut)
        copy.triggered.connect(lambda *_: self.copy_current())
        self.tree.addAction(copy)
        self.model: ReconModel | None = None
        self.raw_root: QtWidgets.QTreeWidgetItem | None = None
        self._raw_loaded = False

    # ------------------------------------------------------------------ building
    def show_model(self, model: ReconModel, ctx: Context) -> None:
        if self.model is not None and self.model.path == model.path:
            return
        expanded = self._expanded_paths()
        self.model = model
        self.tree.clear()
        self._raw_loaded = False
        summary = self._section("Summary", "summary")
        for k, v in model.summary():
            self._leaf(summary, k, v, f"summary/{k}")
        params = self._section(f"Parameters ({model.format_label})", "params")
        self._fill(params, model.params, "params")
        if model.run:
            self._fill(self._section("Run", "run"), model.run, "run")
        comp = "Components" if model.format == "ptyrad-v2" else "Model attributes"
        self._fill(self._section(comp, "components"), model.components, "components")
        if model.history:
            hist = self._section("Histories", "history")
            for k, v in model.history.items():
                if isinstance(v, dict):
                    node = self._node(hist, k, "", f"history/{k}")
                    for kk, vv in v.items():
                        self._leaf(node, kk, vv, f"history/{k}/{kk}")
                else:
                    self._leaf(hist, k, v, f"history/{k}")
        if model.extra_tensors:
            ext = self._section("Other tensors (not read)", "extra")
            for k, v in sorted(model.extra_tensors.items()):
                self._leaf(ext, k, v, v.path)
        if model.provenance:
            self._fill(self._section("Provenance", "provenance"), model.provenance, "provenance")
        self.raw_root = self._section("Model file (HDF5)", "raw")
        QtWidgets.QTreeWidgetItem(self.raw_root, ["(expand to read)", "", ""])
        self.tree.resizeColumnToContents(0)
        self.tree.setColumnWidth(0, min(self.tree.columnWidth(0), 360))
        for item in self._all_items():
            if item.data(0, PATH_ROLE) in expanded:
                item.setExpanded(True)
        if not expanded:
            self.tree.topLevelItem(0).setExpanded(True)
        self.apply_filter(self.filter.text())

    def _section(self, title: str, key: str) -> QtWidgets.QTreeWidgetItem:
        item = QtWidgets.QTreeWidgetItem([title, "", ""])
        f = item.font(0)
        f.setBold(True)
        item.setFont(0, f)
        item.setData(0, PATH_ROLE, key)
        self.tree.addTopLevelItem(item)
        return item

    def _node(self, parent, key, text, path):
        item = QtWidgets.QTreeWidgetItem(parent, [str(key), text, ""])
        item.setData(0, PATH_ROLE, path)
        return item

    def _leaf(self, parent, key, value, path):
        item = QtWidgets.QTreeWidgetItem(parent, [str(key), _text(value), _kind(value)])
        item.setData(0, PATH_ROLE, path)
        item.setToolTip(1, _text(value))
        return item

    def _fill(self, parent, d, path: str) -> None:
        if isinstance(d, dict):
            for k, v in d.items():
                if isinstance(v, dict):
                    self._fill(self._node(parent, k, "", f"{path}/{k}"), v, f"{path}/{k}")
                elif isinstance(v, list) and v and all(isinstance(x, dict) for x in v):
                    node = self._node(parent, k, f"{len(v)} entries", f"{path}/{k}")
                    for i, x in enumerate(v):
                        self._fill(self._node(node, i, "", f"{path}/{k}/{i}"), x,
                                   f"{path}/{k}/{i}")
                else:
                    self._leaf(parent, k, v, f"{path}/{k}")

    def _expanded(self, item: QtWidgets.QTreeWidgetItem) -> None:
        if item is self.raw_root and not self._raw_loaded and self.model is not None:
            self._raw_loaded = True
            self.load_raw()

    def load_raw(self) -> None:
        """Read the file's listing into the *Model file* section."""
        root = self.raw_root
        if root is None or self.model is None:
            return
        root.takeChildren()
        items: dict[str, QtWidgets.QTreeWidgetItem] = {"": root}
        with h5py.File(self.model.path, "r") as f:
            nodes = h5.walk(f)
            attrs = {k: v for k, v in f.attrs.items()}
        for k, v in attrs.items():
            text = v if not isinstance(v, (bytes, str)) or len(v) < MAX_TEXT else \
                f"{len(v)} characters (see Provenance)"
            self._leaf(root, f"@{k}", text, f"raw/@{k}")
        for n in nodes:
            parent_path, _, name = n.path.rpartition("/")
            parent = items.get(parent_path, root)
            if n.is_group:
                items[n.path] = self._node(parent, name, "", f"raw/{n.path}")
            else:
                value = n.value if n.value is not None else h5.ArrayInfo(n.path, n.shape, n.dtype)
                item = self._leaf(parent, name, value, f"raw/{n.path}")
                item.setText(2, f"{n.dtype} {list(n.shape)}")
        self.apply_filter(self.filter.text())

    # ------------------------------------------------------------------ filter / copy
    def _all_items(self):
        out = []

        def visit(item):
            out.append(item)
            for i in range(item.childCount()):
                visit(item.child(i))

        for i in range(self.tree.topLevelItemCount()):
            visit(self.tree.topLevelItem(i))
        return out

    def _expanded_paths(self) -> set:
        return {it.data(0, PATH_ROLE) for it in self._all_items() if it.isExpanded()}

    def apply_filter(self, text: str) -> int:
        """Show the items whose key or value contains ``text`` (and their parents);
        returns the number of matches."""
        text = text.strip().lower()
        matches = 0

        def visit(item) -> bool:
            nonlocal matches
            own = bool(text) and (text in item.text(0).lower() or text in item.text(1).lower())
            if own:
                matches += 1
            child = False
            for i in range(item.childCount()):
                child = visit(item.child(i)) or child
            show = not text or own or child
            item.setHidden(not show)
            if text and child:
                item.setExpanded(True)
            return own or child

        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            visit(top)
            top.setHidden(False)
        return matches

    def _menu(self, pos) -> None:
        item = self.tree.itemAt(pos)
        if item is None:
            return
        menu = QtWidgets.QMenu(self)
        menu.addAction("Copy value").triggered.connect(
            lambda *_: QtWidgets.QApplication.clipboard().setText(item.text(1)))
        menu.addAction("Copy path").triggered.connect(
            lambda *_: QtWidgets.QApplication.clipboard().setText(str(item.data(0, PATH_ROLE))))
        menu.addAction("Copy section as JSON").triggered.connect(
            lambda *_: QtWidgets.QApplication.clipboard().setText(self.section_json(item)))
        menu.exec(self.tree.viewport().mapToGlobal(pos))

    def copy_current(self) -> None:
        item = self.tree.currentItem()
        if item is not None:
            QtWidgets.QApplication.clipboard().setText(
                f"{item.data(0, PATH_ROLE)}: {item.text(1)}")

    def section_json(self, item) -> str:
        def build(it):
            if it.childCount() == 0:
                return it.text(1)
            return {it.child(i).text(0): build(it.child(i)) for i in range(it.childCount())}

        return json.dumps({item.text(0): build(item)}, indent=2, ensure_ascii=False)

    def clear(self) -> None:
        self.model = None
        self.tree.clear()
        self.raw_root = None
