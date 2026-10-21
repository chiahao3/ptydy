"""The files panel (as in Velox): a collapsible panel on the left of an app's page with a
card per open file and, under it, a second section the app fills (the inspector: the
runs of the folder opened; the data viewer: a browser of the folder's datasets).

The panel is the frame only (header with *+* and collapse, the *Open* cards, the second
section); the app keeps the cards in step with its open files.
"""

from __future__ import annotations

import html

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from .. import theme
from .image_pane import gray_qimage

_ICONS = {
    "sw_close": '<path d="M4.5 4.5l7 7M11.5 4.5l-7 7" stroke="{c}" stroke-width="1.4" '
                'stroke-linecap="round"/>',
    "sw_add": '<path d="M8 3.5v9M3.5 8h9" stroke="{c}" stroke-width="1.4" '
              'stroke-linecap="round"/>',
    "sw_collapse": '<path d="M9.5 3.5L5 8l4.5 4.5M13 3.5v9" fill="none" stroke="{c}" '
                   'stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>',
}
for _k, _v in _ICONS.items():
    theme.register_icon(_k, _v)

THUMB = 52
THUMB_PX = 160
"""Images are reduced to about this many pixels across before a thumbnail is drawn."""


def icon(name: str, color: str | None = None) -> QtGui.QIcon:
    return QtGui.QIcon(theme.icon_path(name, color or theme.current().text))


def _label(text: str, name: str) -> QtWidgets.QLabel:
    lab = QtWidgets.QLabel(text)
    lab.setObjectName(name)
    return lab


def name_html(segments: list[tuple[str, bool]]) -> str:
    accent = theme.current().accent
    # a zero-width space after each separator lets long names wrap there
    return "".join(f'<b style="color:{accent}">{html.escape(t)}</b>' if d
                   else html.escape(t).replace("_", "_​").replace("/", "/​")
                   for t, d in segments)


def thumbnail(img: np.ndarray, cmap: str = "gray") -> QtGui.QPixmap:
    """A real 2D image as a ``THUMB`` px pixmap (reduced first: cheap for any size)."""
    a = np.asarray(img)
    if np.iscomplexobj(a):
        a = np.abs(a)
    if a.ndim == 3:  # an RGB(A) image (e.g. CoM as colour): its brightness
        a = a[..., :3].mean(axis=-1)
    step = max(1, int(np.ceil(max(a.shape) / THUMB_PX)))
    q = gray_qimage(a[::step, ::step], cmap)
    return QtGui.QPixmap.fromImage(q).scaled(
        THUMB, THUMB, QtCore.Qt.AspectRatioMode.KeepAspectRatio,
        QtCore.Qt.TransformationMode.SmoothTransformation)


class FileCard(QtWidgets.QFrame):
    """Thumbnail, name (rich text), a dot and a caption, a close button."""

    clicked = QtCore.Signal()
    close_clicked = QtCore.Signal()

    def __init__(self, close_tip: str = "Close", parent=None):
        super().__init__(parent)
        self.current = False
        self.setObjectName("runCard")
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_Hover, True)
        self.setCursor(QtCore.Qt.CursorShape.PointingHandCursor)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(8, 6, 4, 6)
        lay.setSpacing(8)
        self.thumb = QtWidgets.QLabel()
        self.thumb.setObjectName("runThumb")
        self.thumb.setFixedSize(THUMB, THUMB)
        self.thumb.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self.thumb, 0, QtCore.Qt.AlignmentFlag.AlignTop)
        col = QtWidgets.QVBoxLayout()
        col.setSpacing(2)
        self.name = _label("", "runCardName")
        self.name.setTextFormat(QtCore.Qt.TextFormat.RichText)
        self.name.setWordWrap(True)
        self.name.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,
                                QtWidgets.QSizePolicy.Policy.Preferred)
        cap = QtWidgets.QHBoxLayout()
        cap.setSpacing(5)
        self.dot = QtWidgets.QLabel()
        self.caption = _label("", "paneInfo")
        cap.addWidget(self.dot)
        cap.addWidget(self.caption, 1)
        col.addWidget(self.name)
        col.addLayout(cap)
        col.addStretch(1)
        lay.addLayout(col, 1)
        self.close_button = QtWidgets.QToolButton()
        self.close_button.setObjectName("rowClose")
        self.close_button.setAutoRaise(True)
        self.close_button.setToolTip(close_tip)
        self.close_button.clicked.connect(lambda *_: self.close_clicked.emit())
        lay.addWidget(self.close_button, 0, QtCore.Qt.AlignmentFlag.AlignTop)

    def update_card(self, segments, caption: str, current: bool, tooltip: str = "",
                    thumb: QtGui.QPixmap | None = None, dot: QtGui.QIcon | None = None) -> None:
        self.current = current
        self.setProperty("current", current)
        self.style().unpolish(self)
        self.style().polish(self)
        self.name.setText(name_html(segments))
        self.caption.setText(caption)
        self.dot.setVisible(dot is not None)
        if dot is not None:
            self.dot.setPixmap(dot.pixmap(10, 10))
        self.setToolTip(tooltip)
        if thumb is not None:
            self.thumb.setPixmap(thumb)
        self.close_button.setIcon(icon("sw_close", theme.current().muted))

    def mouseReleaseEvent(self, e: QtGui.QMouseEvent) -> None:
        if e.button() == QtCore.Qt.MouseButton.LeftButton \
                and self.rect().contains(e.position().toPoint()):
            self.clicked.emit()
        super().mouseReleaseEvent(e)


class FilesPanel(QtWidgets.QWidget):
    """Header (FILES, *+* with the app's Open menu, collapse), the *Open* section with
    the cards (:attr:`cards_lay`), and a second section (:meth:`set_section`)."""

    collapsed = QtCore.Signal()

    def __init__(self, open_menu: QtWidgets.QMenu | None = None, add_tip: str = "",
                 section_title: str = "Folder", parent=None):
        super().__init__(parent)
        self.setObjectName("explorer")
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setMinimumWidth(220)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        head = QtWidgets.QWidget()
        head.setObjectName("explorerHead")
        hl = QtWidgets.QHBoxLayout(head)
        hl.setContentsMargins(10, 4, 4, 4)
        hl.setSpacing(2)
        hl.addWidget(_label("FILES", "ribbonCaption"))
        hl.addStretch(1)
        self.add_button = QtWidgets.QToolButton()
        self.add_button.setObjectName("runTabAdd")
        self.add_button.setAutoRaise(True)
        self.add_button.setToolTip(add_tip)
        if open_menu is not None:
            self.add_button.setMenu(open_menu)
            self.add_button.setPopupMode(
                QtWidgets.QToolButton.ToolButtonPopupMode.InstantPopup)
        self.collapse_button = QtWidgets.QToolButton()
        self.collapse_button.setObjectName("runTabAdd")
        self.collapse_button.setAutoRaise(True)
        self.collapse_button.setToolTip("Hide the files panel (View ▸ Files shows it again)")
        self.collapse_button.clicked.connect(lambda *_: self.collapsed.emit())
        hl.addWidget(self.add_button)
        hl.addWidget(self.collapse_button)
        lay.addWidget(head)

        self.split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.split.setChildrenCollapsible(False)
        top = QtWidgets.QWidget()
        tl = QtWidgets.QVBoxLayout(top)
        tl.setContentsMargins(0, 0, 0, 0)
        tl.setSpacing(0)
        self.open_title = _label("Open", "sectionTitle")
        self.open_title.setContentsMargins(10, 0, 10, 4)
        tl.addWidget(self.open_title)
        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setObjectName("explorerScroll")
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QtWidgets.QWidget()
        body.setObjectName("explorerBody")
        self.cards_lay = QtWidgets.QVBoxLayout(body)
        self.cards_lay.setContentsMargins(0, 0, 0, 0)
        self.cards_lay.setSpacing(1)
        self.cards_lay.addStretch(1)
        self.scroll.setWidget(body)
        tl.addWidget(self.scroll, 1)
        self.split.addWidget(top)
        self.folder_box = QtWidgets.QWidget()
        fl = QtWidgets.QVBoxLayout(self.folder_box)
        fl.setContentsMargins(0, 0, 0, 0)
        fl.setSpacing(0)
        self.section_title = _label(section_title, "sectionTitle")
        self.section_title.setContentsMargins(10, 0, 10, 0)
        fl.addWidget(self.section_title, 0)
        self.split.addWidget(self.folder_box)
        self.folder_box.hide()
        lay.addWidget(self.split, 1)

    def set_section(self, widget: QtWidgets.QWidget, name: str = "explorerRuns") -> None:
        """The widget of the second section (under the cards)."""
        self.folder_box.layout().addWidget(widget, 1)
        widget.setObjectName(name)

    def show_folder(self, on: bool) -> None:
        self.folder_box.setVisible(on)
        if on:
            h = max(self.split.height(), 400)
            self.split.setSizes([h // 2, h - h // 2])

    def restyle(self) -> None:
        self.add_button.setIcon(icon("sw_add"))
        self.collapse_button.setIcon(icon("sw_collapse", theme.current().muted))
