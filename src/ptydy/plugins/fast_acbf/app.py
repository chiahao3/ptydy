"""The fast-acbf pipeline app: the advanced workspace next to the data viewer.

Its page is the dashboard (calibration summary, per-aberration values, orientation,
automated refinement with its history, reconstruction, probe, χ and shift views, depth
stacks). Its ribbon only goes back to the data viewer and shows or hides the dashboard's
settings panel. The everyday controls stay in the viewer's ribbon (:mod:`.ribbon`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PySide6 import QtCore, QtWidgets

from ptydy.gui.apps import PipelineApp

if TYPE_CHECKING:
    from .plugin import FastAcbfPlugin


class FastAcbfApp(PipelineApp):
    app_id = "fast_acbf"
    title = "fast-acbf"
    icon = "acbf"
    tip = "fast-acbf: tcBF / acBF previews, aberrations and refinement"

    def __init__(self, plugin: FastAcbfPlugin):
        super().__init__()
        self.plugin = plugin
        self.lay = QtWidgets.QVBoxLayout(self)
        self.lay.setContentsMargins(0, 0, 0, 0)
        self.placeholder = QtWidgets.QLabel("")
        self.placeholder.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.lay.addWidget(self.placeholder)
        self.page: QtWidgets.QWidget | None = None

        # everything else lives on the page (the dashboard); the ribbon only navigates
        g = self.ribbon.add_group("go", "Go to")
        self.viewer_button = g.add_button(
            "‹ Data viewer", lambda: plugin.host.show_app("viewer"),
            tip="Back to the data viewer (the results are shown there too)")
        self.panel_button = None

    def set_page(self, widget: QtWidgets.QWidget) -> None:
        """Show ``widget`` (the dashboard) as the page; its *Panel* action (show / hide
        the settings panel) gets a chip in the ribbon."""
        self.placeholder.hide()
        self.lay.addWidget(widget)
        self.page = widget
        action = getattr(widget, "panel_action", None)
        if action is not None and self.panel_button is None:
            g = self.ribbon.add_group("view", "View")
            self.panel_button = g.add_button("", action=action)
            self.panel_button.setObjectName("chipButton")

    def activated(self) -> None:
        self.plugin.ensure_dashboard()

    def set_enabled(self, enabled: bool) -> None:
        """Runs are started from the page; nothing in the ribbon depends on them."""

    def set_status(self, message: str) -> None:
        self.ribbon.status.setText(message)
