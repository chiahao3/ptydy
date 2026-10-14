"""A read-only text view with line numbers, for logs and params files.

:class:`CodeView` is a ``QPlainTextEdit`` with a line-number gutter on the left (the
usual Qt pattern: a child widget painted from the visible blocks), a monospace font and,
optionally, light YAML highlighting (comments muted, keys in the accent colour).
:class:`FindBar` is a search field (Enter: next match, Shift+Enter: previous).
"""

from __future__ import annotations

import re

from PySide6 import QtCore, QtGui, QtWidgets

from .. import theme


class _Gutter(QtWidgets.QWidget):
    def __init__(self, view: CodeView):
        super().__init__(view)
        self.view = view

    def sizeHint(self) -> QtCore.QSize:  # noqa: N802 (Qt naming)
        return QtCore.QSize(self.view.gutter_width(), 0)

    def paintEvent(self, event) -> None:  # noqa: N802
        self.view.paint_gutter(event)


class YamlHighlighter(QtGui.QSyntaxHighlighter):
    KEY = re.compile(r"^(\s*-?\s*)([\w.\-/]+)(\s*:)")
    COMMENT = re.compile(r"(^|\s)#.*$")

    def __init__(self, doc: QtGui.QTextDocument):
        super().__init__(doc)
        self.restyle()

    def restyle(self) -> None:
        t = theme.current()
        self.key_format = QtGui.QTextCharFormat()
        self.key_format.setForeground(QtGui.QColor(t.accent))
        self.comment_format = QtGui.QTextCharFormat()
        self.comment_format.setForeground(QtGui.QColor(t.muted))
        self.comment_format.setFontItalic(True)
        self.rehighlight()

    def highlightBlock(self, text: str) -> None:  # noqa: N802
        m = self.KEY.match(text)
        if m:
            self.setFormat(m.start(2), len(m.group(2)), self.key_format)
        c = self.COMMENT.search(text)
        if c:
            start = c.start() + (1 if text[c.start():c.start() + 1].isspace() else 0)
            self.setFormat(start, len(text) - start, self.comment_format)


class CodeView(QtWidgets.QPlainTextEdit):
    def __init__(self, parent=None, yaml: bool = False):
        super().__init__(parent)
        self.setReadOnly(True)
        self.setLineWrapMode(QtWidgets.QPlainTextEdit.LineWrapMode.NoWrap)
        self.setFont(theme.mono_font())
        self.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
                                     | QtCore.Qt.TextInteractionFlag.TextSelectableByKeyboard)
        self.gutter = _Gutter(self)
        self.blockCountChanged.connect(lambda *_: self._update_margins())
        self.updateRequest.connect(self._update_gutter)
        self.highlighter = YamlHighlighter(self.document()) if yaml else None
        self._update_margins()

    # ------------------------------------------------------------------ gutter
    def gutter_width(self) -> int:
        digits = max(3, len(str(max(1, self.blockCount()))))
        return 12 + self.fontMetrics().horizontalAdvance("9") * digits

    def _update_margins(self) -> None:
        self.setViewportMargins(self.gutter_width(), 0, 0, 0)

    def _update_gutter(self, rect: QtCore.QRect, dy: int) -> None:
        if dy:
            self.gutter.scroll(0, dy)
        else:
            self.gutter.update(0, rect.y(), self.gutter.width(), rect.height())
        if rect.contains(self.viewport().rect()):
            self._update_margins()

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        cr = self.contentsRect()
        self.gutter.setGeometry(QtCore.QRect(cr.left(), cr.top(), self.gutter_width(),
                                             cr.height()))

    def paint_gutter(self, event) -> None:
        t = theme.current()
        p = QtGui.QPainter(self.gutter)
        p.setFont(self.font())  # the text's font: the numbers sit on its lines
        p.fillRect(event.rect(), QtGui.QColor(t.window))
        p.setPen(QtGui.QColor(t.muted))
        current = self.textCursor().blockNumber()
        block = self.firstVisibleBlock()
        top = round(self.blockBoundingGeometry(block).translated(self.contentOffset()).top())
        w = self.gutter.width() - 6
        while block.isValid() and top <= event.rect().bottom():
            bottom = top + round(self.blockBoundingRect(block).height())
            if block.isVisible() and bottom >= event.rect().top():
                n = block.blockNumber()
                p.setPen(QtGui.QColor(t.accent if n == current else t.muted))
                p.drawText(0, top, w, bottom - top,
                           QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter,
                           str(n + 1))
            block = block.next()
            top = bottom
        p.end()

    # ------------------------------------------------------------------ content
    def set_text(self, text: str, keep_position: bool = True) -> None:
        bar = self.verticalScrollBar()
        pos = bar.value()
        self.setPlainText(text)
        if keep_position:
            bar.setValue(min(pos, bar.maximum()))

    def append_lines(self, lines: list[str]) -> None:
        """Add lines at the end; stays at the end if it was there (follows a live log)."""
        if not lines:
            return
        bar = self.verticalScrollBar()
        at_end = bar.value() >= bar.maximum() - 4
        cursor = QtGui.QTextCursor(self.document())
        cursor.movePosition(QtGui.QTextCursor.MoveOperation.End)
        text = "\n".join(lines)
        cursor.insertText(("\n" if not self.document().isEmpty() else "") + text)
        if at_end:
            bar.setValue(bar.maximum())

    def find_text(self, text: str, backward: bool = False) -> bool:
        """Select the next (previous) match, wrapping around; True if found."""
        if not text:
            return False
        flags = QtGui.QTextDocument.FindFlag.FindBackward if backward \
            else QtGui.QTextDocument.FindFlag(0)
        if self.find(text, flags):
            return True
        cursor = self.textCursor()
        cursor.movePosition(QtGui.QTextCursor.MoveOperation.End if backward
                            else QtGui.QTextCursor.MoveOperation.Start)
        self.setTextCursor(cursor)
        return self.find(text, flags)

    def restyle(self) -> None:
        if self.highlighter is not None:
            self.highlighter.restyle()
        self.gutter.update()


class FindBar(QtWidgets.QLineEdit):
    """Find in a :class:`CodeView`: Enter = next, Shift+Enter = previous."""

    def __init__(self, view: CodeView, parent=None):
        super().__init__(parent)
        self.view = view
        self.setPlaceholderText("Find (Enter: next, Shift+Enter: previous)")
        self.setClearButtonEnabled(True)
        self.setMaximumWidth(360)
        self.returnPressed.connect(self._next)
        self.textEdited.connect(lambda text: self.view.find_text(text) if text else None)

    def _next(self) -> None:
        back = bool(QtWidgets.QApplication.keyboardModifiers()
                    & QtCore.Qt.KeyboardModifier.ShiftModifier)
        found = self.view.find_text(self.text(), backward=back)
        self.setProperty("notFound", not found and bool(self.text()))
        self.style().unpolish(self)
        self.style().polish(self)
