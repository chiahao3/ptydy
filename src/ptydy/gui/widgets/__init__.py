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


def destroy_item(item) -> None:
    """Delete a graphics item taken off its view (and its children, e.g. an ROI's
    handles) now, and its context menu if it has one.

    Left to Python, a pyqtgraph ROI is freed from a reference cycle (its handles, their
    menus, signal connections) by the cyclic garbage collector at some later allocation;
    Qt's destructor then calls the Python ``itemChange`` of a half-collected wrapper and
    the process segfaults (switching datasets with annulus detectors crashed 2 runs in 3
    of ``tools/bench_viewer_tabs.py``). Deleted here, the wrappers that remain in the
    cycle no longer own anything."""
    import shiboken6

    menu = getattr(item, "menu", None)
    if isinstance(menu, QtWidgets.QMenu) and shiboken6.isValid(menu):
        shiboken6.delete(menu)
    if shiboken6.isValid(item):
        shiboken6.delete(item)
