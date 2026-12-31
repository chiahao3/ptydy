"""The ptydy main window: a shell that hosts the pipeline apps.

Layout:

- main menu: ptydy-wide options only (File, View with the app list and themes, Help)
- ribbon: under the main menu, the tool strip of the app on screen; it changes with the app
- app rail: on the left, one icon per pipeline app (data viewer, fast-acbf, ...)
- the app's page in the centre, and a shared status bar with a progress bar

The data viewer (:class:`~ptydy.gui.viewer.DataViewer`) is always present and is the host
that plugins attach to (:mod:`ptydy.gui.plugins`); plugins may add apps of their own.
The result inspector (:class:`~ptydy.gui.inspector.ResultInspector`, PtyRAD outputs) is
always present too, after the plugins' apps (it is the last step of the pipeline).

Paths dropped on the window or passed to :meth:`MainWindow.open_path` go to the app that
reads them: PtyRAD model files and output folders to the inspector, datasets to the viewer.
"""

from __future__ import annotations

import traceback

from PySide6 import QtCore, QtGui, QtWidgets

from .. import __version__
from . import theme
from .apps import PipelineApp
from .inspector import ResultInspector, can_open
from .plugins import load_plugins, plugin_name
from .viewer import KEYMAP, DataViewer
from .widgets.rail import AppRail
from .workers import finish_all

CLOSE_WAIT_MS = 5000
"""How long closing the window waits for background work to end."""


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self, settings: QtCore.QSettings | None = None, load_plugins_: bool = True):
        super().__init__()
        self.settings = settings or QtCore.QSettings("ptydy", "ptydy")
        theme.install(theme=theme.get(self.settings.value("theme", theme.DEFAULT)))
        self.setWindowTitle("ptydy")
        self.setAcceptDrops(True)
        self.resize(1500, 800)
        self.apps: dict[str, PipelineApp] = {}
        self.current_app: PipelineApp | None = None
        self.loaded_plugins: list = []
        self.inspector: ResultInspector | None = None

        central = QtWidgets.QWidget()
        lay = QtWidgets.QVBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.ribbon_stack = QtWidgets.QStackedWidget()
        self.ribbon_stack.setSizePolicy(QtWidgets.QSizePolicy.Policy.Preferred,
                                        QtWidgets.QSizePolicy.Policy.Maximum)
        self.app_stack = QtWidgets.QStackedWidget()
        lay.addWidget(self.ribbon_stack)
        lay.addWidget(self.app_stack, 1)
        self.setCentralWidget(central)

        self.rail = AppRail(self)
        self.rail.app_selected.connect(self.show_app)
        self.addToolBar(QtCore.Qt.ToolBarArea.LeftToolBarArea, self.rail)
        self._build_status()
        self._build_menus()

        self.viewer = DataViewer(self, self.settings)
        self.add_app(self.viewer)
        if load_plugins_:
            self.loaded_plugins = load_plugins(self.viewer)
        self.inspector = ResultInspector(self.settings)
        self.add_app(self.inspector)
        self.show_app(self.viewer.app_id)
        self._restore_state()

    # ================================================================== apps
    def add_app(self, app: PipelineApp) -> None:
        taken = app.app_id in self.apps or (  # the inspector comes after the plugins' apps
            app.app_id == ResultInspector.app_id and app is not self.inspector)
        if not app.app_id or taken:
            raise ValueError(f"app_id {app.app_id!r} is empty or used by another app")
        app.shell = self
        self.apps[app.app_id] = app
        self.app_stack.addWidget(app)
        self.ribbon_stack.addWidget(app.ribbon)
        action = self.rail.add_app(app.app_id, app.title, app.icon, app.tip or app.title)
        n = len(self.apps)
        a = self.apps_menu.addAction(app.title)
        a.triggered.connect(lambda *_, i=app.app_id: self.show_app(i))
        if n <= 9:
            a.setShortcut(QtGui.QKeySequence(f"Ctrl+{n}"))
            action.setToolTip(f"{action.toolTip()} (Ctrl+{n})")

    def show_app(self, app_id: str) -> None:
        app = self.apps[app_id]
        if app is self.current_app:
            self.rail.set_current(app_id)
            return
        if self.current_app is not None:
            self.current_app.deactivated()
        self.current_app = app
        self.app_stack.setCurrentWidget(app)
        self.ribbon_stack.setCurrentWidget(app.ribbon)
        self.rail.set_current(app_id)
        app.activated()

    # ================================================================== chrome
    def _build_status(self) -> None:
        sb = self.statusBar()
        self.progress = QtWidgets.QProgressBar()
        self.progress.setMaximumWidth(160)
        self.progress.setMaximumHeight(14)
        self.progress.setTextVisible(False)
        self.progress.hide()
        sb.addPermanentWidget(self.progress)

    def _build_menus(self) -> None:
        mb = self.menuBar()
        # File: the project (dataset, calibration and settings shared by the apps) will
        # be opened and saved here; app-specific commands live in the app's ribbon.
        m = mb.addMenu("&File")
        self._action(m, "&Quit", self.close, "Ctrl+Q")

        m = mb.addMenu("&View")
        self.apps_menu = m.addMenu("&Apps")
        self.ribbon_action = m.addAction("Show &ribbon")
        self.ribbon_action.setCheckable(True)
        self.ribbon_action.setChecked(True)
        self.ribbon_action.setShortcut(QtGui.QKeySequence("Ctrl+F1"))
        self.ribbon_action.toggled.connect(self.ribbon_stack.setVisible)
        m.addSeparator()
        tm = m.addMenu("&Theme")
        group = QtGui.QActionGroup(self)
        for t in theme.THEMES.values():
            a = tm.addAction(t.label or t.name)
            a.setCheckable(True)
            a.setData(t.name)
            a.setChecked(t is theme.current())
            group.addAction(a)
        group.triggered.connect(lambda a: self.set_theme(a.data()))

        m = mb.addMenu("&Help")
        self._action(m, "&Keyboard shortcuts", self.show_keymap)
        self._action(m, "&About ptydy", self.show_about)

    def _action(self, menu: QtWidgets.QMenu, text: str, slot, shortcut: str | None = None
                ) -> QtGui.QAction:
        a = menu.addAction(text)
        a.triggered.connect(lambda *_: slot())
        if shortcut:
            a.setShortcut(QtGui.QKeySequence(shortcut))
        return a

    # ---- drag and drop (PtyRAD outputs go to the inspector, datasets to the viewer)
    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        if paths:
            self.open_paths(paths)

    def open_paths(self, paths: list[str]) -> None:
        """Open each path in the app that reads it, next to what is open there; the app of
        the last one stays on screen."""
        for p in paths:
            self.open_path(p)

    def open_path(self, path: str, **options) -> None:
        """Open ``path`` in the app that reads it: a PtyRAD model file or output folder in
        the result inspector, anything else in the data viewer."""
        if not options and can_open(path):
            self.inspect(path)
            return
        self.show_app(self.viewer.app_id)
        self.viewer.open_path(path, **options)

    def inspect(self, path: str, iteration: int | None = None,
                follow: bool | None = None) -> bool:
        """Show a PtyRAD output in the result inspector (the entry point for a job monitor:
        the folder of a submitted job, followed while it runs)."""
        self.show_app(self.inspector.app_id)
        return self.inspector.open_path(path, iteration=iteration, follow=follow)

    # ================================================================== misc
    def set_theme(self, name: str) -> None:
        t = theme.install(theme=theme.get(name))
        self.settings.setValue("theme", t.name)
        self.rail.restyle()
        for app in self.apps.values():
            app.restyle()

    def show_keymap(self) -> None:
        QtWidgets.QMessageBox.information(self, "Keyboard shortcuts", KEYMAP)

    def show_about(self) -> None:
        QtWidgets.QMessageBox.about(
            self, "About ptydy",
            f"<b>ptydy {__version__}</b><br>A PtyRAD studio.<br><br>Apps: "
            + ", ".join(a.title for a in self.apps.values()) + "<br>Plugins: "
            + (", ".join(plugin_name(p) for p in self.loaded_plugins) or "none"))

    def _restore_state(self) -> None:
        geo = self.settings.value("window/geometry")
        if geo is not None:
            self.restoreGeometry(geo)

    def closeEvent(self, event) -> None:
        self.settings.setValue("window/geometry", self.saveGeometry())
        for plugin in self.loaded_plugins:
            try:
                if hasattr(plugin, "close"):
                    plugin.close()
            except Exception:
                traceback.print_exc()
        for app in self.apps.values():
            try:
                app.shutdown()
            except Exception:
                traceback.print_exc()
        super().closeEvent(event)
        self.hide()  # now: the wait is not to be seen
        # a thread still reading a file while Python shuts down crashes the process
        finish_all(CLOSE_WAIT_MS)
