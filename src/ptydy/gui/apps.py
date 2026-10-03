"""Pipeline apps: the pages the main window switches between with the app rail.

An app is a widget (its page) with a :class:`~ptydy.gui.widgets.ribbon.Ribbon` of its own.
The main window shows one app at a time: its page in the centre and its ribbon under the
main menu. The main menu itself holds only ptydy-wide options.

Keyboard shortcuts of an app are ``QAction`` s added to the page (``self.addAction``), so
they work only while the app is on screen.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6 import QtWidgets

from .widgets.ribbon import Ribbon

if TYPE_CHECKING:
    from .main_window import MainWindow


class PipelineApp(QtWidgets.QWidget):
    app_id: str = ""
    title: str = ""
    icon: str = "dataset"
    """Name of a ``theme.icon_path`` icon for the rail (``theme.register_icon`` adds one)."""
    tip: str = ""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.shell: MainWindow | None = None
        """Set by :meth:`MainWindow.add_app`."""
        self.ribbon = Ribbon()

    def activated(self) -> None:
        """The app came on screen."""

    def deactivated(self) -> None:
        """Another app replaced it."""

    def shutdown(self) -> None:
        """The main window is closing."""

    def restyle(self) -> None:
        """The theme changed (redraw anything not covered by the style sheet)."""

    def statusBar(self) -> QtWidgets.QStatusBar:  # noqa: N802 (QMainWindow naming)
        return self.shell.statusBar() if self.shell is not None else QtWidgets.QStatusBar()
