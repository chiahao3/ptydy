"""The log tab (the end of PtyRAD's log, live) and the runs panel (all runs under a folder)."""

from __future__ import annotations

from pathlib import Path

from PySide6 import QtCore, QtWidgets

from ...recon import folder as fo
from ...recon.model import ReconModel
from ..widgets.code_view import CodeView, FindBar
from .common import Context, View, fmt_ago, label


class LogView(View):
    """The whole PtyRAD log with line numbers, following the job (new lines are appended;
    the view stays at the end if it was there), with a find field."""

    title = "Log"

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.text = CodeView()
        self.find_bar = FindBar(self.text)
        self.path = label("", "paneInfo")
        self.path.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.path.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,
                                QtWidgets.QSizePolicy.Policy.Preferred)
        head = QtWidgets.QWidget()
        hl = QtWidgets.QHBoxLayout(head)
        hl.setContentsMargins(8, 4, 8, 4)
        hl.addWidget(self.path, 1)
        hl.addWidget(self.find_bar)
        lay.addWidget(head)
        lay.addWidget(self.text, 1)
        self.error = label("", "logError")
        self.error.setWordWrap(True)
        self.error.setContentsMargins(8, 4, 8, 4)
        self.error.hide()
        lay.addWidget(self.error)
        self._shown_lines = 0
        self._log_path = None

    def show_model(self, model: ReconModel, ctx: Context) -> None:
        self.update_log(ctx.folder)

    def update_log(self, folder: fo.ReconFolder | None) -> None:
        log = folder.log if folder is not None else None
        if log is None or log.path is None:
            self.path.setText("No PtyRAD log in this folder")
            self.text.clear()
            self._shown_lines = 0
            self._log_path = None
            self.error.hide()
            return
        lines = log.lines
        if log.path != self._log_path or self._shown_lines > len(lines):
            self._log_path = log.path
            self.text.set_text("\n".join(lines), keep_position=False)
            self._shown_lines = len(lines)
        elif len(lines) > self._shown_lines:
            self.text.append_lines(lines[self._shown_lines:])
            self._shown_lines = len(lines)
        self.path.setText(f"{log.path}  ·  {len(lines)} lines")
        self.path.setToolTip(str(log.path))
        self.error.setVisible(bool(log.error))
        self.error.setText("Error after the last iteration:\n" + log.error if log.error else "")

    def find(self, text: str) -> bool:
        return self.text.find_text(text)

    def clear(self) -> None:
        self.text.clear()
        self.path.setText("")
        self._shown_lines = 0
        self._log_path = None
        self.error.hide()

    def restyle(self) -> None:
        self.text.restyle()


class RunsPanel(QtWidgets.QWidget):
    """The recon folders under the folder that was opened, with their state; clicking one
    opens it."""

    run_selected = QtCore.Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("drawer")
        self.setMinimumWidth(260)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        lay.setSpacing(4)
        self.root_label = label("", "paneTitle")
        self.root_label.setWordWrap(True)
        lay.addWidget(self.root_label)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setColumnCount(4)
        self.tree.setHeaderLabels(["Run", "State", "Iter", "Loss"])
        self.tree.setRootIsDecorated(False)
        self.tree.setUniformRowHeights(True)
        self.tree.setSortingEnabled(True)
        self.tree.itemActivated.connect(self._activated)
        self.tree.itemClicked.connect(self._activated)
        lay.addWidget(self.tree, 1)
        self.root: Path | None = None
        self.runs: list[fo.RunInfo] = []

    def set_scanning(self, root: Path) -> None:
        """While the runs under ``root`` are being listed."""
        self.root = Path(root)
        self.runs = []
        self.tree.clear()
        self.root_label.setText(f"Looking for runs in {self.root.name}…")
        self.root_label.setToolTip(str(self.root))

    def set_runs(self, root: Path, runs: list[fo.RunInfo], current: Path | None = None) -> None:
        self.root = Path(root)
        self.runs = runs
        self.root_label.setText(f"{len(runs)} runs in {self.root.name}")
        self.root_label.setToolTip(str(self.root))
        self.tree.setSortingEnabled(False)
        self.tree.clear()
        for r in runs:
            try:
                rel = str(r.path.relative_to(self.root))
            except ValueError:
                rel = r.path.name
            if rel == ".":
                rel = "(collated outputs)"  # the folder opened is a run too (hypertune)
            it_text = "–" if r.iteration is None else (
                f"{r.iteration}/{r.planned}" if r.planned else str(r.iteration))
            item = QtWidgets.QTreeWidgetItem([rel, fo.STATE_LABELS.get(r.state, r.state),
                                              it_text,
                                              "–" if r.loss is None else f"{r.loss:.5g}"])
            item.setData(0, QtCore.Qt.ItemDataRole.UserRole, str(r.path))
            item.setToolTip(0, f"{r.path}\nupdated {fmt_ago(r.updated)}")
            self.tree.addTopLevelItem(item)
            if current is not None and Path(current) == r.path:
                self.tree.setCurrentItem(item)
        self.tree.setSortingEnabled(True)
        for c in range(1, 4):
            self.tree.resizeColumnToContents(c)

    def _activated(self, item, *_):
        path = item.data(0, QtCore.Qt.ItemDataRole.UserRole)
        if path:
            self.run_selected.emit(path)
