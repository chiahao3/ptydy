"""Switching between the open runs, tab design.

One tab per open run between the ribbon and the run header, like documents in an
editor: the tab says what tells the run apart from the others open (the whole name when
it is alone), with a dot in the colour of its state; its tooltip has the path, format,
state and iteration. Tabs close, move (the order is the open runs' order) and a "+"
after them opens more. The run header under the tabs keeps the path and the numbers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6 import QtCore, QtGui, QtWidgets

from .. import theme
from .widgets import run_caption, state_icon

if TYPE_CHECKING:
    from .app import ResultInspector

theme.register_icon("sw_add", '<path d="M8 3.5v9M3.5 8h9" stroke="{c}" stroke-width="1.4" '
                              'stroke-linecap="round"/>')

MAX_TAB_CHARS = 40
"""Longer tab texts are cut in the middle (the tooltip has the whole name)."""


class RunTabs(QtWidgets.QWidget):
    def __init__(self, ins: ResultInspector, parent=None):
        super().__init__(parent)
        self.ins = ins
        self.setObjectName("runTabStrip")
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground, True)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(6, 0, 6, 0)
        lay.setSpacing(2)
        self.tabs = QtWidgets.QTabBar()
        self.tabs.setObjectName("runTabs")
        self.tabs.setDocumentMode(True)
        self.tabs.setTabsClosable(True)
        self.tabs.setMovable(True)
        self.tabs.setExpanding(False)
        self.tabs.setUsesScrollButtons(True)
        self.tabs.setElideMode(QtCore.Qt.TextElideMode.ElideMiddle)
        self.tabs.setIconSize(QtCore.QSize(10, 10))
        self.tabs.setSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred,
                                QtWidgets.QSizePolicy.Policy.Fixed)
        self.tabs.currentChanged.connect(self._current_changed)
        self.tabs.tabCloseRequested.connect(self._close_requested)
        self.tabs.tabMoved.connect(self._moved)
        lay.addWidget(self.tabs, 0, QtCore.Qt.AlignmentFlag.AlignBottom)
        self.add_button = QtWidgets.QToolButton()
        self.add_button.setObjectName("runTabAdd")
        self.add_button.setAutoRaise(True)
        self.add_button.setToolTip("Open another run next to these (model file, folder, recent)")
        self.add_button.setMenu(ins.open_menu)
        self.add_button.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        lay.addWidget(self.add_button, 0, QtCore.Qt.AlignmentFlag.AlignVCenter)
        lay.addStretch(1)
        self._syncing = False
        ins.runs_changed.connect(self.refresh)
        self.restyle()
        self.refresh()

    def refresh(self) -> None:
        """Mirror the open runs (texts, states, the one on screen)."""
        ins = self.ins
        runs = ins.open_runs
        short = ins.session.short_labels()
        self._syncing = True
        try:
            while self.tabs.count() > len(runs):
                self.tabs.removeTab(self.tabs.count() - 1)
            while self.tabs.count() < len(runs):
                self.tabs.addTab("")
            for i, run in enumerate(runs):
                text = short.get(run, run.label)
                if len(text) > MAX_TAB_CHARS:
                    half = (MAX_TAB_CHARS - 1) // 2
                    text = f"{text[:half]}…{text[-half:]}"
                self.tabs.setTabText(i, text)
                self.tabs.setTabIcon(i, state_icon(run.status.state if run.status else None))
                self.tabs.setTabToolTip(i, f"{run.path}\n{run_caption(run)}")
                self.tabs.setTabData(i, run.key)
            if ins.current in runs:
                self.tabs.setCurrentIndex(runs.index(ins.current))
        finally:
            self._syncing = False
        self.setVisible(bool(runs))

    def _run_at(self, index: int):
        key = self.tabs.tabData(index)
        return next((r for r in self.ins.open_runs if r.key == key), None)

    def _current_changed(self, index: int) -> None:
        if self._syncing:
            return
        run = self._run_at(index)
        if run is not None and run is not self.ins.current:
            self.ins.switch_to(run)

    def _close_requested(self, index: int) -> None:
        run = self._run_at(index)
        if run is not None:
            self.ins.close_run(run)

    def _moved(self, src: int, dst: int) -> None:
        self.ins.session.move(src, dst)

    def restyle(self) -> None:
        self.add_button.setIcon(QtGui.QIcon(theme.icon_path("sw_add", theme.current().text)))
        self.refresh()


RunSwitcher = RunTabs
