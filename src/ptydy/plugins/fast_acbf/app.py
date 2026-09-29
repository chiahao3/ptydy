"""The fast-acbf pipeline app: the advanced workspace next to the data viewer.

Its page is the dashboard (calibration summary, per-aberration values, orientation,
automated refinement with its history, reconstruction and probe previews); its ribbon runs
the same reconstructions as the viewer's fast-acbf group and opens the configuration. The
everyday controls stay in the viewer's ribbon (:mod:`.ribbon`).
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
        self.lay.setContentsMargins(8, 8, 8, 8)
        self.placeholder = QtWidgets.QLabel("")
        self.placeholder.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.lay.addWidget(self.placeholder)
        self.page: QtWidgets.QWidget | None = None

        g = self.ribbon.add_group("run", "Run")
        self.buttons = [
            g.add_button("tcBF", lambda: plugin._run_simple_menu("tcBF"),
                         tip="Tilt-corrected bright field with the current settings"),
            g.add_button("acBF", lambda: plugin._run_simple_menu("acBF"),
                         tip="Aberration-corrected bright field (needs calibration)"),
        ]
        g = self.ribbon.add_group("setup", "Setup")
        self.buttons += [
            g.add_button("Orientation…", plugin.launch_simple_menu_orientation),
            g.add_button("Configuration…", plugin.launch_config,
                         tip="Every fast-acbf setting"),
            g.add_button("Calibration…", plugin.launch_calibration),
        ]
        g = self.ribbon.add_group("go", "Go to")
        self.viewer_button = g.add_button(
            "‹ Data viewer", lambda: plugin.host.show_app("viewer"),
            tip="Back to the data viewer (the results are shown there too)")

    def set_page(self, widget: QtWidgets.QWidget) -> None:
        """Show ``widget`` (the dashboard) as the page."""
        self.placeholder.hide()
        self.lay.addWidget(widget)
        self.page = widget

    def activated(self) -> None:
        self.plugin.ensure_dashboard()

    def set_enabled(self, enabled: bool) -> None:
        for b in self.buttons:
            b.setEnabled(enabled)

    def set_status(self, message: str) -> None:
        self.ribbon.status.setText(message)
