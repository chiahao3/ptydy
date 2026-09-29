"""Window chrome used by styled themes: dock title bars."""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from .. import theme


class DockTitleBar(QtWidgets.QWidget):
    """Compact dock title: label (small capitals if the theme says so), float and close
    buttons.

    Dragging and double-click-to-float are handled by ``QDockWidget`` as for the native
    title bar.
    """

    def __init__(self, dock: QtWidgets.QDockWidget):
        super().__init__(dock)
        self.dock = dock
        self.setObjectName("dockTitle")
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground, True)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(10, 4, 4, 4)
        lay.setSpacing(2)
        self.label = QtWidgets.QLabel()
        self.label.setObjectName("dockTitleLabel")
        dock.windowTitleChanged.connect(lambda *_: self.restyle())
        lay.addWidget(self.label)
        lay.addStretch(1)
        self.buttons = {}
        for name, tip, slot in (("float", "Float / dock", lambda: dock.setFloating(
                                    not dock.isFloating())),
                                ("close", "Hide (the rail on the left shows it again)",
                                 dock.close)):
            b = QtWidgets.QToolButton()
            b.setObjectName("dockTitleButton")
            b.setIconSize(QtCore.QSize(14, 14))
            b.setToolTip(tip)
            b.setAutoRaise(True)
            b.clicked.connect(slot)
            lay.addWidget(b)
            self.buttons[name] = b
        self.restyle()

    def restyle(self) -> None:
        th = theme.current()
        caps = th.title_caps and th.styled
        self.label.setText(self.dock.windowTitle().upper() if caps
                           else self.dock.windowTitle())
        f = QtGui.QFont(QtWidgets.QApplication.font())
        f.setWeight(QtGui.QFont.Weight.DemiBold)
        if caps:
            f.setPointSizeF(max(f.pointSizeF() - 1.5, 7))
            f.setLetterSpacing(QtGui.QFont.SpacingType.PercentageSpacing, 112)
        self.label.setFont(f)
        for name, b in self.buttons.items():
            b.setIcon(QtGui.QIcon(theme.icon_path(name, th.muted)))


class Drawer(QtWidgets.QWidget):
    """Holds ``content`` and slides it in or out (animated width or height).

    Used for panels that should stay out of the way until needed; ``toggled`` reports
    the new state.
    """

    toggled = QtCore.Signal(bool)
    DURATION_MS = 180

    def __init__(self, content: QtWidgets.QWidget, vertical: bool = False,
                 is_open: bool = False, parent=None):
        super().__init__(parent)
        self.content = content
        self.vertical = vertical
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(content)
        prop = b"maximumHeight" if vertical else b"maximumWidth"
        self.anim = QtCore.QPropertyAnimation(self, prop, self)
        self.anim.setDuration(self.DURATION_MS)
        self.anim.setEasingCurve(QtCore.QEasingCurve.Type.OutCubic)
        self.anim.finished.connect(self._finished)
        self._open = is_open
        self._set_max(16777215 if is_open else 0)
        self.setVisible(is_open)

    def is_open(self) -> bool:
        return self._open

    def _set_max(self, v: int) -> None:
        (self.setMaximumHeight if self.vertical else self.setMaximumWidth)(v)

    def _extent(self) -> int:
        hint = self.content.sizeHint()
        return hint.height() if self.vertical else hint.width()

    def set_open(self, is_open: bool, animate: bool = True) -> None:
        if is_open == self._open:
            return
        self._open = is_open
        self.anim.stop()
        current = self.height() if self.vertical else self.width()
        if not self.isVisible():
            current = 0
        target = self._extent() if is_open else 0
        self.setVisible(True)
        if not animate or not self.window().isVisible():
            self._set_max(target)
            self._finished()
        else:
            self._set_max(current)
            self.anim.setStartValue(current)
            self.anim.setEndValue(target)
            self.anim.start()
        self.toggled.emit(is_open)

    def toggle(self) -> None:
        self.set_open(not self._open)

    def _finished(self) -> None:
        if self._open:
            self._set_max(16777215)  # let the content resize freely once open
        else:
            self.setVisible(False)
