"""Ribbon: the one-row tool strip under the main menu that belongs to the active app.

Each pipeline app owns one :class:`Ribbon`; the main window shows the ribbon of the app on
screen. A ribbon is a row of :class:`RibbonGroup` s (a small caption followed by tool
buttons), separated by thin rules, with an optional status area on the right. Plugins add
their own groups to an app's ribbon rather than to the main menu.
"""

from __future__ import annotations

from collections.abc import Callable

from PySide6 import QtCore, QtGui, QtWidgets


class RibbonGroup(QtWidgets.QWidget):
    """A caption and a row of widgets."""

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.setObjectName("ribbonGroup")
        self.lay = QtWidgets.QHBoxLayout(self)
        self.lay.setContentsMargins(0, 0, 0, 0)
        self.lay.setSpacing(4)
        self.caption = QtWidgets.QLabel(title.upper())
        self.caption.setObjectName("ribbonCaption")
        self.lay.addWidget(self.caption)
        self.lay.addSpacing(2)

    def add(self, widget: QtWidgets.QWidget) -> QtWidgets.QWidget:
        self.lay.addWidget(widget)
        return widget

    def add_button(self, text: str, slot: Callable | None = None, *, tip: str = "",
                   menu: QtWidgets.QMenu | None = None, checkable: bool = False,
                   action: QtGui.QAction | None = None) -> QtWidgets.QToolButton:
        """A flat tool button. With ``menu`` and ``slot`` it is a split button (click runs
        ``slot``, the arrow opens the menu); with ``menu`` alone the whole button opens it.
        With ``action`` the button mirrors that action (text, check state, enabled)."""
        b = tool_button(text, slot, tip=tip, menu=menu, checkable=checkable, action=action)
        return self.add(b)


def tool_button(text: str, slot: Callable | None = None, *, tip: str = "",
                menu: QtWidgets.QMenu | None = None, checkable: bool = False,
                action: QtGui.QAction | None = None) -> QtWidgets.QToolButton:
    b = QtWidgets.QToolButton()
    b.setObjectName("ribbonButton")
    b.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextOnly)
    if action is not None:
        b.setDefaultAction(action)
    else:
        b.setText(text)
        b.setCheckable(checkable)
    if tip:
        b.setToolTip(tip)
    if slot is not None:
        b.clicked.connect(lambda *_: slot())
    if menu is not None:
        b.setMenu(menu)
        b.setPopupMode(QtWidgets.QToolButton.ToolButtonPopupMode.MenuButtonPopup
                       if slot is not None or action is not None
                       else QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
    return b


def menu_widget(menu: QtWidgets.QMenu, widget: QtWidgets.QWidget) -> QtWidgets.QWidgetAction:
    """Embed ``widget`` (a spin box row, a small form) in a drop-down menu."""
    a = QtWidgets.QWidgetAction(menu)
    a.setDefaultWidget(widget)
    menu.addAction(a)
    return a


def labeled(label: str, widget: QtWidgets.QWidget) -> QtWidgets.QWidget:
    """``label`` followed by ``widget`` in one row (for menus and ribbon groups)."""
    w = QtWidgets.QWidget()
    lay = QtWidgets.QHBoxLayout(w)
    lay.setContentsMargins(8, 3, 8, 3)
    lay.setSpacing(6)
    lab = QtWidgets.QLabel(label)
    lay.addWidget(lab)
    lay.addWidget(widget)
    return w


class Ribbon(QtWidgets.QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("ribbon")
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground, True)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(10, 4, 10, 4)
        lay.setSpacing(10)
        self._groups = QtWidgets.QHBoxLayout()
        self._groups.setSpacing(10)
        lay.addLayout(self._groups)
        self.status = QtWidgets.QLabel("")
        self.status.setObjectName("ribbonStatus")
        self.status.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.status.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight
                                 | QtCore.Qt.AlignmentFlag.AlignVCenter)
        # the status never widens the window; it is cut when space runs out
        self.status.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,
                                  QtWidgets.QSizePolicy.Policy.Preferred)
        lay.addWidget(self.status, 1)
        self.groups: dict[str, RibbonGroup | QtWidgets.QWidget] = {}

    def add_group(self, key: str, title_or_widget: str | QtWidgets.QWidget) -> RibbonGroup:
        """Append a group: a new :class:`RibbonGroup` called ``title``, or a ready-made
        widget (a plugin's group)."""
        if self._groups.count():
            rule = QtWidgets.QFrame()
            rule.setObjectName("ribbonRule")
            rule.setFrameShape(QtWidgets.QFrame.Shape.VLine)
            rule.setFixedWidth(1)
            self._groups.addWidget(rule)
        group = (RibbonGroup(title_or_widget) if isinstance(title_or_widget, str)
                 else title_or_widget)
        self._groups.addWidget(group)
        self.groups[key] = group
        return group
