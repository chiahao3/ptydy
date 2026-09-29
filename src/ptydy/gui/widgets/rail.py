"""App rail: the vertical icon bar on the left edge of the main window.

One icon per pipeline app (data viewer, fast-acbf, and later the experiment planner,
PtyRAD plan helper, monitor, result inspector and simulator). Exactly one app is on
screen; clicking an icon switches to it. Panels and settings of an app belong in that
app's page or ribbon, not on the rail.
"""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from .. import theme


class AppRail(QtWidgets.QToolBar):
    app_selected = QtCore.Signal(str)

    def __init__(self, parent=None):
        super().__init__("Apps", parent)
        self.setObjectName("rail")
        self.setMovable(False)
        self.setFloatable(False)
        self.setIconSize(QtCore.QSize(20, 20))
        self.toggleViewAction().setVisible(False)
        self.group = QtGui.QActionGroup(self)
        self.group.setExclusive(True)
        self.actions_by_id: dict[str, QtGui.QAction] = {}
        self._icons: dict[str, str] = {}

    def add_app(self, app_id: str, title: str, icon: str, tip: str = "") -> QtGui.QAction:
        a = QtGui.QAction(title, self)
        a.setCheckable(True)
        a.setToolTip(tip or title)
        a.triggered.connect(lambda *_: self.app_selected.emit(app_id))
        self.group.addAction(a)
        self.addAction(a)
        self.actions_by_id[app_id] = a
        self._icons[app_id] = icon
        self._set_icon(app_id)
        return a

    def set_current(self, app_id: str) -> None:
        self.actions_by_id[app_id].setChecked(True)

    def _set_icon(self, app_id: str) -> None:
        th = theme.current()
        name = self._icons[app_id]
        ic = QtGui.QIcon()
        ic.addFile(theme.icon_path(name, th.muted), QtCore.QSize(),
                   QtGui.QIcon.Mode.Normal, QtGui.QIcon.State.Off)
        ic.addFile(theme.icon_path(name, th.accent), QtCore.QSize(),
                   QtGui.QIcon.Mode.Normal, QtGui.QIcon.State.On)
        self.actions_by_id[app_id].setIcon(ic)

    def restyle(self) -> None:
        """Redraw the icons in the current theme's colours."""
        for app_id in self.actions_by_id:
            self._set_icon(app_id)
