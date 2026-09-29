"""Activity rail: the vertical icon bar on the left edge of the main window.

Every panel of the main window is registered here, one checkable icon each: a click
shows the panel (bringing it in front of its tab group), or hides it when it is
already on screen, and the icon is highlighted while the panel is on screen. New
panels should be added the same way (``add_panel`` / ``add_dock``) rather than as
extra menus or buttons.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from PySide6 import QtCore, QtGui, QtWidgets

from .. import theme


@dataclass
class RailPanel:
    key: str
    icon: str
    """Name of a ``theme.icon_path`` icon."""
    action: QtGui.QAction
    on_screen: Callable[[], bool]
    show: Callable[[], None]
    hide: Callable[[], None]
    tracked: bool
    """True if the panel reports its own visibility changes (the check follows them)."""


def dock_on_screen(dock: QtWidgets.QDockWidget) -> bool:
    """A dock tabbed behind another is still ``isVisible()`` but has no visible region."""
    return dock.isVisible() and not dock.visibleRegion().isEmpty()


class ActivityRail(QtWidgets.QToolBar):
    def __init__(self, parent=None):
        super().__init__("Panels", parent)
        self.setObjectName("rail")
        self.setMovable(False)
        self.setFloatable(False)
        self.setIconSize(QtCore.QSize(20, 20))
        self.toggleViewAction().setVisible(False)
        self.panels: dict[str, RailPanel] = {}

    # ------------------------------------------------------------------ registration
    def add_panel(self, key: str, icon: str, tip: str, on_screen: Callable[[], bool],
                  show: Callable[[], None], hide: Callable[[], None],
                  visibility_signal=None) -> QtGui.QAction:
        """Register a panel. ``visibility_signal`` (optional) emits ``bool`` when the
        panel appears or disappears; without it, call ``sync`` after changes."""
        a = QtGui.QAction(key, self)
        a.setCheckable(True)
        a.setToolTip(tip)
        a.triggered.connect(lambda *_: self._clicked(key))
        self.panels[key] = RailPanel(key, icon, a, on_screen, show, hide,
                                     visibility_signal is not None)
        if visibility_signal is not None:
            visibility_signal.connect(lambda v, act=a: act.setChecked(bool(v)))
        self._set_icon(self.panels[key])
        self.addAction(a)
        a.setChecked(on_screen())
        return a

    def add_dock(self, key: str, icon: str, dock: QtWidgets.QDockWidget, tip: str = "",
                 before_show: Callable[[], None] | None = None) -> QtGui.QAction:
        def show():
            if before_show is not None:
                before_show()
            dock.show()
            dock.raise_()

        return self.add_panel(key, icon, tip or f"{key} panel", lambda: dock_on_screen(dock),
                              show, dock.close, dock.visibilityChanged)

    def action(self, key: str) -> QtGui.QAction:
        return self.panels[key].action

    # ------------------------------------------------------------------ state
    def _clicked(self, key: str) -> None:
        p = self.panels[key]
        (p.hide if p.on_screen() else p.show)()
        if not p.tracked:  # tracked panels update the check from their own signal
            self.sync(key)

    def sync(self, key: str | None = None) -> None:
        for p in ([self.panels[key]] if key else self.panels.values()):
            p.action.setChecked(p.on_screen())

    def _set_icon(self, p: RailPanel) -> None:
        th = theme.current()
        ic = QtGui.QIcon()
        ic.addFile(theme.icon_path(p.icon, th.muted), QtCore.QSize(),
                   QtGui.QIcon.Mode.Normal, QtGui.QIcon.State.Off)
        ic.addFile(theme.icon_path(p.icon, th.accent), QtCore.QSize(),
                   QtGui.QIcon.Mode.Normal, QtGui.QIcon.State.On)
        p.action.setIcon(ic)

    def restyle(self) -> None:
        """Redraw the icons in the current theme's colours."""
        for p in self.panels.values():
            self._set_icon(p)
