"""Widgets shared by ptydy's apps and its task plugins."""

from __future__ import annotations

from PySide6 import QtWidgets


def clear_layout(layout: QtWidgets.QLayout) -> None:
    """Take every item out of ``layout`` and delete its widget. Each widget is hidden
    first: ``deleteLater`` alone leaves it drawn, under and beside its replacements, until
    the event loop deletes it."""
    while layout.count():
        w = layout.takeAt(0).widget()
        if w is not None:
            w.hide()
            w.deleteLater()
