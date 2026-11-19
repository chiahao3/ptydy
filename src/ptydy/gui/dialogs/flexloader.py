"""Flexible loader: pick an array inside an HDF5 / MATLAB / Zarr / NumPy file and map its axes.

Ported from py4D-browser-flexloader (same author) to PySide6. Changes: the largest
array with at least three dimensions is selected on open, previews are drawn row-major
(no transposes), and ``dataset_path()`` returns the chosen array for
:func:`ptydy.io.open_datacube`.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ...io.hierarchy import DataNode, DataSource, open_source, store_path
from ...io.selection import (
    ALL_ROLES,
    ROLE_FIXED,
    ROLE_FLATTENED_SCAN,
    DimensionSelection,
    default_roles,
    default_scan_shape,
    load_preview_arrays,
    validate_selection,
)
from ..widgets import clear_layout
from ..workers import run_async

USER_ROLE = QtCore.Qt.ItemDataRole.UserRole


class FlexLoaderDialog(QtWidgets.QDialog):
    def __init__(self, filepath: str, parent=None):
        super().__init__(parent)
        filepath = str(store_path(filepath))  # a file inside a Zarr folder: the folder
        self.filepath = filepath
        self.source: DataSource | None = None
        self.root_node: DataNode | None = None
        self.selected_node: DataNode | None = None
        self.role_boxes: list[QtWidgets.QComboBox] = []
        self.index_boxes: list[QtWidgets.QSpinBox] = []
        self.scan_y_boxes: list[QtWidgets.QSpinBox] = []
        self.scan_x_boxes: list[QtWidgets.QSpinBox] = []
        self._preview_key = None
        """The array and mapping of the preview being read."""

        self.setWindowTitle(f"Flexible loader — {Path(filepath).name}")
        self.resize(980, 640)
        self._build_layout()
        self._open_source(filepath)

    # ------------------------------------------------------------------ lifecycle
    def done(self, result: int) -> None:
        self.close_source()
        super().done(result)

    def close_source(self) -> None:
        if self.source is not None:
            self.source.close()
            self.source = None

    # ------------------------------------------------------------------ layout
    def _build_layout(self) -> None:
        layout = QtWidgets.QVBoxLayout(self)
        splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        layout.addWidget(splitter)

        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabels(["Dataset", "Shape", "Type"])
        self.tree.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.tree.currentItemChanged.connect(self._tree_selection_changed)
        splitter.addWidget(self.tree)

        right = QtWidgets.QWidget()
        right_layout = QtWidgets.QVBoxLayout(right)
        splitter.addWidget(right)

        self.details = QtWidgets.QTextEdit()
        self.details.setReadOnly(True)
        right_layout.addWidget(self.details, stretch=1)

        self.mapping_box = QtWidgets.QGroupBox("Dimension mapping")
        self.mapping_layout = QtWidgets.QGridLayout(self.mapping_box)
        right_layout.addWidget(self.mapping_box)

        preview_box = QtWidgets.QGroupBox("Preview")
        preview_layout = QtWidgets.QVBoxLayout(preview_box)
        top = QtWidgets.QHBoxLayout()
        self.preview_button = QtWidgets.QPushButton("Update preview")
        self.preview_button.setEnabled(False)
        self.preview_button.clicked.connect(lambda *_: self._update_preview())
        top.addWidget(self.preview_button)
        self.preview_status = QtWidgets.QLabel("Select a dataset and a valid mapping.")
        top.addWidget(self.preview_status, stretch=1)
        preview_layout.addLayout(top)
        images = QtWidgets.QHBoxLayout()
        self.diffraction_preview = _make_image_view()
        self.axial_bf_preview = _make_image_view()
        images.addWidget(_labeled("Central diffraction pattern", self.diffraction_preview))
        images.addWidget(_labeled("Axial bright field", self.axial_bf_preview))
        preview_layout.addLayout(images)
        right_layout.addWidget(preview_box, stretch=1)

        buttons = QtWidgets.QHBoxLayout()
        buttons.addStretch()
        self.load_button = QtWidgets.QPushButton("Load")
        self.load_button.setDefault(True)
        self.load_button.setEnabled(False)
        self.load_button.clicked.connect(self.accept)
        buttons.addWidget(self.load_button)
        cancel = QtWidgets.QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        layout.addLayout(buttons)
        splitter.setSizes([360, 620])

    def _open_source(self, filepath: str) -> None:
        try:
            self.source = open_source(filepath)
            self.root_node = self.source.scan()
        except Exception as exc:
            QtWidgets.QMessageBox.critical(self, "Could not open file", str(exc))
            QtCore.QTimer.singleShot(0, self.reject)
            return
        self._populate_tree()

    def _populate_tree(self) -> None:
        self.tree.clear()
        if self.root_node is None:
            return
        root_item = self._make_tree_item(self.root_node)
        self.tree.addTopLevelItem(root_item)
        self._add_tree_children(root_item, self.root_node)
        self.tree.expandAll()
        for c in range(3):
            self.tree.resizeColumnToContents(c)
        best = self._largest_array_item(root_item)
        if best is not None:
            self.tree.setCurrentItem(best)

    def _largest_array_item(self, item: QtWidgets.QTreeWidgetItem):
        best, best_size = None, -1
        stack = [item]
        while stack:
            it = stack.pop()
            node = it.data(0, USER_ROLE)
            if isinstance(node, DataNode) and node.is_array and node.shape and \
                    len(node.shape) >= 3 and int(np.prod(node.shape)) > best_size:
                best, best_size = it, int(np.prod(node.shape))
            stack.extend(it.child(i) for i in range(it.childCount()))
        return best

    def _add_tree_children(self, parent_item, parent_node: DataNode) -> None:
        for child in parent_node.children:
            item = self._make_tree_item(child)
            parent_item.addChild(item)
            self._add_tree_children(item, child)

    def _make_tree_item(self, node: DataNode) -> QtWidgets.QTreeWidgetItem:
        shape = "" if node.shape is None else " × ".join(str(n) for n in node.shape)
        dtype = node.kind if node.dtype is None else node.dtype
        item = QtWidgets.QTreeWidgetItem([node.name, shape, dtype])
        item.setData(0, USER_ROLE, node)
        item.setToolTip(0, node.path)
        return item

    def _tree_selection_changed(self, current, _previous) -> None:
        node = current.data(0, USER_ROLE) if current is not None else None
        self.selected_node = node if isinstance(node, DataNode) else None
        self._update_details()
        self._build_mapping_controls()
        self._mapping_changed()
        self._clear_preview()

    def _update_details(self) -> None:
        node = self.selected_node
        if node is None:
            self.details.clear()
            return
        lines = [f"Path: {node.path}", f"Backend: {node.backend}", f"Kind: {node.kind}"]
        if node.shape is not None:
            lines.append(f"Shape: {node.shape}")
        if node.dtype is not None:
            lines.append(f"Dtype: {node.dtype}")
        if node.chunks is not None:
            lines.append(f"Chunks: {node.chunks}")
        if node.attrs:
            lines += ["", "Attributes:"]
            lines += [f"  {k}: {v}" for k, v in sorted(node.attrs.items())]
        self.details.setPlainText("\n".join(lines))

    # ------------------------------------------------------------------ mapping
    def _build_mapping_controls(self) -> None:
        self._clear_mapping_controls()
        node = self.selected_node
        if node is None or node.shape is None:
            return
        for col, label in enumerate(["Axis", "Size", "Role", "Fixed index", "Scan Y",
                                     "Scan X"]):
            self.mapping_layout.addWidget(QtWidgets.QLabel(label), 0, col)
        defaults = default_roles(len(node.shape))
        for axis, size in enumerate(node.shape):
            role_box = QtWidgets.QComboBox()
            role_box.addItems(ALL_ROLES)
            role_box.setCurrentText(defaults[axis])
            role_box.currentTextChanged.connect(lambda *_: self._mapping_changed())
            index_box = QtWidgets.QSpinBox()
            index_box.setRange(0, max(0, int(size) - 1))
            index_box.valueChanged.connect(lambda *_: self._mapping_changed())
            scan_y, scan_x = default_scan_shape(int(size))
            y_box, x_box = QtWidgets.QSpinBox(), QtWidgets.QSpinBox()
            for box, value in ((y_box, scan_y), (x_box, scan_x)):
                box.setRange(1, max(1, int(size)))
                box.setValue(value)
                box.valueChanged.connect(lambda *_: self._mapping_changed())
            self.role_boxes.append(role_box)
            self.index_boxes.append(index_box)
            self.scan_y_boxes.append(y_box)
            self.scan_x_boxes.append(x_box)
            row = axis + 1
            for col, w in enumerate((QtWidgets.QLabel(str(axis)), QtWidgets.QLabel(str(size)),
                                     role_box, index_box, y_box, x_box)):
                self.mapping_layout.addWidget(w, row, col)
        self._update_axis_control_states()

    def _clear_mapping_controls(self) -> None:
        clear_layout(self.mapping_layout)
        self.role_boxes.clear()
        self.index_boxes.clear()
        self.scan_y_boxes.clear()
        self.scan_x_boxes.clear()

    def _update_axis_control_states(self) -> None:
        for role_box, index_box, y_box, x_box in zip(
                self.role_boxes, self.index_boxes, self.scan_y_boxes, self.scan_x_boxes,
                strict=True):
            role = role_box.currentText()
            index_box.setEnabled(role == ROLE_FIXED)
            y_box.setEnabled(role == ROLE_FLATTENED_SCAN)
            x_box.setEnabled(role == ROLE_FLATTENED_SCAN)

    def _mapping_changed(self) -> None:
        self._update_axis_control_states()
        self._update_load_enabled()
        self._clear_preview()

    def _update_load_enabled(self) -> None:
        node = self.selected_node
        ok = False
        if node is not None and node.is_array and node.shape is not None:
            try:
                validate_selection(node.shape, self.get_selection())
                ok = True
            except ValueError as exc:
                self.preview_status.setText(str(exc))
        self.load_button.setEnabled(ok)
        self.preview_button.setEnabled(ok)

    # ------------------------------------------------------------------ preview
    def _clear_preview(self) -> None:
        self.diffraction_preview.clear()
        self.axial_bf_preview.clear()
        if self.load_button.isEnabled():
            self.preview_status.setText("Preview not updated.")

    def _update_preview(self) -> None:
        """Read the central pattern and the axial bright field in the background (the
        latter reads every scan position: the whole file when it is compressed), from a
        handle of its own (the dialog may close meanwhile)."""
        node = self.selected_node
        if node is None or self.source is None or not node.is_array:
            return
        key = (node.path, self.get_selection())
        self._preview_key = key
        self.preview_button.setEnabled(False)
        self.preview_status.setText("Reading the preview…")
        path, filepath = node.path, self.filepath

        def read():
            source = open_source(filepath)
            try:
                source.scan()
                return load_preview_arrays(source.get_array(path), key[1])
            finally:
                source.close()

        run_async(read, on_done=lambda previews: self._preview_read(key, previews),
                  on_error=lambda tb: self._preview_failed(key, tb))

    def _preview_current(self, key) -> bool:
        """The preview of ``key`` still matters (the dialog is open, the mapping unchanged);
        the button comes back either way."""
        if self.source is None:
            return False
        self._update_load_enabled()
        return key == self._preview_key and self.selected_node is not None \
            and key == (self.selected_node.path, self.get_selection())

    def _preview_read(self, key, previews) -> None:
        if not self._preview_current(key):
            return
        self.diffraction_preview.setImage(np.sqrt(np.maximum(previews.diffraction, 0)),
                                          autoLevels=True)
        self.axial_bf_preview.setImage(np.asarray(previews.axial_bf, dtype=float),
                                       autoLevels=True)
        self.preview_status.setText(previews.description)

    def _preview_failed(self, key, tb: str) -> None:
        if self._preview_current(key):
            self.preview_status.setText("Could not update the preview: "
                                        + tb.strip().splitlines()[-1])

    # ------------------------------------------------------------------ result
    def dataset_path(self) -> str | None:
        return self.selected_node.path if self.selected_node is not None else None

    def get_selection(self) -> DimensionSelection:
        scan_shapes = []
        for role_box, y_box, x_box in zip(self.role_boxes, self.scan_y_boxes,
                                          self.scan_x_boxes, strict=True):
            flat = role_box.currentText() == ROLE_FLATTENED_SCAN
            scan_shapes.append((y_box.value(), x_box.value()) if flat else None)
        return DimensionSelection(tuple(b.currentText() for b in self.role_boxes),
                                  tuple(b.value() for b in self.index_boxes),
                                  tuple(scan_shapes))


def _make_image_view() -> pg.ImageView:
    view = pg.ImageView()
    view.setMinimumHeight(180)
    view.ui.roiBtn.hide()
    view.ui.menuBtn.hide()
    view.getView().invertY(True)
    return view


def _labeled(label: str, widget: QtWidgets.QWidget) -> QtWidgets.QWidget:
    panel = QtWidgets.QWidget()
    lay = QtWidgets.QVBoxLayout(panel)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.addWidget(QtWidgets.QLabel(label))
    lay.addWidget(widget)
    return panel
