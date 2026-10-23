"""Controls that flow: labelled groups laid out left to right, wrapping to the width they
get, so a pane's footer takes as few rows as its width allows (py4DGUI's panes are almost
all image; a row per control made ptydy's footers as tall as their images)."""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets


class FlowLayout(QtWidgets.QLayout):
    """Items left to right, wrapped to the layout's width (Qt's flow layout example)."""

    def __init__(self, parent=None, h_spacing: int = 14, v_spacing: int = 5):
        super().__init__(parent)
        self._items: list[QtWidgets.QLayoutItem] = []
        self._h, self._v = h_spacing, v_spacing
        self.setContentsMargins(0, 0, 0, 0)

    def addItem(self, item: QtWidgets.QLayoutItem) -> None:  # noqa: N802 (Qt naming)
        self._items.append(item)

    def insertWidget(self, index: int, widget: QtWidgets.QWidget) -> None:  # noqa: N802
        self.addChildWidget(widget)
        index = len(self._items) if index < 0 else min(index, len(self._items))
        self._items.insert(index, QtWidgets.QWidgetItem(widget))
        self.invalidate()

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):  # noqa: N802
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int):  # noqa: N802
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self) -> QtCore.Qt.Orientation:  # noqa: N802
        return QtCore.Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self._place(QtCore.QRect(0, 0, width, 0), move=False)

    def setGeometry(self, rect: QtCore.QRect) -> None:  # noqa: N802
        super().setGeometry(rect)
        self._place(rect, move=True)

    def sizeHint(self) -> QtCore.QSize:  # noqa: N802
        """One row of everything shown (the widest it needs)."""
        shown = [i for i in self._items if not i.isEmpty()]
        width = sum(i.sizeHint().width() for i in shown) + self._h * max(len(shown) - 1, 0)
        height = max((i.sizeHint().height() for i in shown), default=0)
        m = self.contentsMargins()
        return QtCore.QSize(width + m.left() + m.right(), height + m.top() + m.bottom())

    def minimumSize(self) -> QtCore.QSize:  # noqa: N802
        size = QtCore.QSize()
        for item in self._items:
            if not item.isEmpty():
                size = size.expandedTo(item.minimumSize())
        m = self.contentsMargins()
        return size + QtCore.QSize(m.left() + m.right(), m.top() + m.bottom())

    def _place(self, rect: QtCore.QRect, move: bool) -> int:
        m = self.contentsMargins()
        r = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        x, y, row_height = r.x(), r.y(), 0
        for item in self._items:
            if item.isEmpty():  # a hidden group takes no place
                continue
            hint = item.sizeHint()
            if x > r.x() and x + hint.width() > r.right() + 1:
                x, y, row_height = r.x(), y + row_height + self._v, 0
            if move:
                item.setGeometry(QtCore.QRect(QtCore.QPoint(x, y), hint))
            x += hint.width() + self._h
            row_height = max(row_height, hint.height())
        return y + row_height - rect.y() + m.bottom()


def labelled(widget: QtWidgets.QWidget, label: str) -> QtWidgets.QWidget:
    """``label`` then ``widget``, one group of a :class:`ControlFlow`."""
    group = QtWidgets.QWidget()
    lay = QtWidgets.QHBoxLayout(group)
    lay.setContentsMargins(0, 0, 0, 0)
    lay.setSpacing(6)
    if label:
        lab = QtWidgets.QLabel(label)
        lab.setObjectName("paneLabel")
        lay.addWidget(lab)
    lay.addWidget(widget)
    return group


class ControlFlow(QtWidgets.QWidget):
    """A pane's controls: one labelled group per control, flowing and wrapping."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.flow = FlowLayout(self)
        policy = QtWidgets.QSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred,
                                       QtWidgets.QSizePolicy.Policy.Preferred)
        policy.setHeightForWidth(True)
        self.setSizePolicy(policy)
        # a pane may be narrower than one row of its controls: they wrap instead
        self.setMinimumWidth(1)

    def add(self, widget: QtWidgets.QWidget, label: str = "",
            index: int | None = None) -> QtWidgets.QWidget:
        """Add ``widget`` (with ``label``) at ``index`` (default: the end); returns its
        group, which shows or hides it."""
        group = labelled(widget, label)
        self.flow.insertWidget(-1 if index is None else index, group)
        return group

    def count(self) -> int:
        return self.flow.count()
