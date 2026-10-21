"""One tab per open file, like documents in an editor (the inspector's runs, the data
viewer's datasets).

The strip sits between the ribbon and the page. Each tab has a text (what tells the file
apart from the others open), an optional icon and a tooltip; tabs close, move, and a "+"
after them opens the app's *Open* menu. The strip only mirrors the app's list
(:meth:`DocumentTabs.set_items`) and asks for changes through its signals.
"""

from __future__ import annotations

from dataclasses import dataclass

from PySide6 import QtCore, QtGui, QtWidgets

from .. import theme

theme.register_icon("sw_add", '<path d="M8 3.5v9M3.5 8h9" stroke="{c}" stroke-width="1.4" '
                              'stroke-linecap="round"/>')

MAX_TAB_CHARS = 40
"""Longer tab texts are cut in the middle (the tooltip has the whole name)."""


@dataclass
class TabItem:
    key: str
    text: str
    tooltip: str = ""
    icon: QtGui.QIcon | None = None


def elide_middle(text: str, n: int = MAX_TAB_CHARS) -> str:
    if len(text) <= n:
        return text
    half = (n - 1) // 2
    return f"{text[:half]}…{text[-half:]}"


class DocumentTabs(QtWidgets.QWidget):
    current_requested = QtCore.Signal(str)
    """The user picked the tab of this key."""
    close_requested = QtCore.Signal(str)
    moved = QtCore.Signal(int, int)
    """A tab was dragged from index ``src`` to ``dst`` (move the app's list the same way)."""

    def __init__(self, open_menu: QtWidgets.QMenu | None = None, add_tip: str = "",
                 parent=None):
        super().__init__(parent)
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
        self.tabs.tabCloseRequested.connect(
            lambda i: self.close_requested.emit(self.tabs.tabData(i)))
        self.tabs.tabMoved.connect(self.moved.emit)
        lay.addWidget(self.tabs, 0, QtCore.Qt.AlignmentFlag.AlignBottom)
        self.add_button = QtWidgets.QToolButton()
        self.add_button.setObjectName("runTabAdd")
        self.add_button.setAutoRaise(True)
        self.add_button.setToolTip(add_tip)
        if open_menu is not None:
            self.add_button.setMenu(open_menu)
            self.add_button.setPopupMode(
                QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        lay.addWidget(self.add_button, 0, QtCore.Qt.AlignmentFlag.AlignVCenter)
        lay.addStretch(1)
        self._syncing = False
        self.restyle()

    def set_items(self, items: list[TabItem], current: str | None) -> None:
        """Mirror the open files (texts, icons, the one on screen); hidden when none."""
        self._syncing = True
        try:
            while self.tabs.count() > len(items):
                self.tabs.removeTab(self.tabs.count() - 1)
            while self.tabs.count() < len(items):
                self.tabs.addTab("")
            for i, item in enumerate(items):
                self.tabs.setTabText(i, elide_middle(item.text))
                self.tabs.setTabIcon(i, item.icon or QtGui.QIcon())
                self.tabs.setTabToolTip(i, item.tooltip)
                self.tabs.setTabData(i, item.key)
            keys = [item.key for item in items]
            if current in keys:
                self.tabs.setCurrentIndex(keys.index(current))
        finally:
            self._syncing = False
        self.setVisible(bool(items))

    def _current_changed(self, index: int) -> None:
        if not self._syncing and index >= 0:
            self.current_requested.emit(self.tabs.tabData(index))

    def restyle(self) -> None:
        self.add_button.setIcon(QtGui.QIcon(theme.icon_path("sw_add", theme.current().text)))
