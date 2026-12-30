"""The result inspector: a pipeline app for PtyRAD outputs (v1 and v2 model files; phaser's too).

Open a model file, a recon folder (the run's output folder) or a folder of runs: by drag
and drop on the window, the ribbon's *Open*, the start page, ``ptydy <path>``, or from
another app (:meth:`ResultInspector.open_path`; a job monitor opens the folder of the job
the user clicked, and the inspector follows it while it runs).

Several runs stay open (:mod:`.session`); opening one more adds it, and switching between
them (Ctrl+Tab / Ctrl+Shift+Tab, :meth:`ResultInspector.switch_to`) keeps the tab, the
views' settings and zoom, and the iteration on screen, so runs compare at a glance.

Page, top to bottom:

- the run header: name, format (PtyRAD v1 / v2), state (running, finished, no progress,
  failed), iteration / planned with a progress bar, loss, time per iteration, time left
  and when the folder last changed
- the tabs: *Overview* (the dashboard: object, probe, loss, facts; each tile opens its
  tab), *Object*, *Probe* (with propagation and the aberration fit), *Positions*,
  *Figures* (saved and redrawn PtyRAD figures), *Metadata*, *Log*; and, when a folder of
  runs was opened, the runs panel on the left
- the iteration bar: step through or play the saved iterations, *Follow latest* while the
  job runs

A running job is polled every couple of seconds (new models, figures and log lines; see
:mod:`ptydy.recon.folder`); models are read in the background and kept in a memory-bounded
cache (:mod:`ptydy.recon.cache`), so going back and forth reads each file once.

Start-up cost: only the start page and the ribbon are built with the window; the tabs
(and their modules) are built when the first run is opened.
"""

from __future__ import annotations

import importlib
import os
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6 import QtCore, QtGui, QtWidgets

from ...recon import folder as fo
from ..apps import PipelineApp
from ..widgets import clear_layout
from ..widgets.ribbon import RibbonGroup
from ..workers import run_async
from .common import Context
from .loader import ModelLoader
from .session import OpenRun, OpenRuns, carry_iteration

if TYPE_CHECKING:
    from ...recon.model import ReconModel

REFRESH_LIVE_MS = 2000
REFRESH_IDLE_MS = 15000
COMPLETE_MS = 300
"""On the object tab, the amplitude is read once the user stays this long on a model."""
RECENT_KEY = "inspector/recent"
FILES_PANEL_KEY = "inspector/files_panel"
"""Whether the files panel is shown (hidden until the user shows it)."""
MAX_RECENT = 8
TABS = ("overview", "object", "probe", "positions", "figures", "metadata", "params", "log")


WARM_UP_MS = 300
"""The run page is built this long after the inspector is shown, before a run is opened."""


def _import_ahead() -> None:
    """In a thread: the modules the first run and its views need (up to a second)."""
    for name in ("h5py", "yaml", "scipy.fft", "scipy.ndimage", "ptydy.recon.model",
                 "ptydy.recon.views", "ptydy.recon.probe"):
        try:
            importlib.import_module(name)
        except Exception:  # whatever needs it reports the problem
            pass


class LazyViews(Mapping):
    """The tabs by key. A tab is built when it is first asked for: all of them take about
    half a second, which the first open would wait for."""

    def __init__(self, classes: dict, on_built):
        self.classes = classes
        self.built: dict = {}
        self._on_built = on_built

    def __getitem__(self, key: str):
        if key not in self.built:
            view = self.built[key] = self.classes[key]()
            self._on_built(key, view)
        return self.built[key]

    def __iter__(self):
        return iter(self.classes)

    def __len__(self) -> int:
        return len(self.classes)


class InspectorEmpty(QtWidgets.QWidget):
    def __init__(self, app: ResultInspector):
        super().__init__()
        self.setObjectName("emptyState")
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground, True)
        outer = QtWidgets.QVBoxLayout(self)
        outer.addStretch(2)
        col = QtWidgets.QVBoxLayout()
        col.setSpacing(10)
        title = QtWidgets.QLabel("Drop a PtyRAD model file or output folder here")
        title.setObjectName("emptyTitle")
        title.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        col.addWidget(title)
        sub = QtWidgets.QLabel("model_iter*.hdf5 of PtyRAD v1 or v2 · a run's folder (follows "
                               "a running job) · a folder of runs · phaser's iter*.h5")
        sub.setObjectName("emptyHint")
        sub.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        col.addWidget(sub)
        row = QtWidgets.QHBoxLayout()
        row.addStretch(1)
        self.open_model = QtWidgets.QPushButton("Open model file…")
        self.open_model.setProperty("primary", True)
        self.open_model.clicked.connect(lambda *_: app.open_model_dialog())
        self.open_folder = QtWidgets.QPushButton("Open folder…")
        self.open_folder.clicked.connect(lambda *_: app.open_folder_dialog())
        for b in (self.open_model, self.open_folder):
            b.setMinimumWidth(150)
            row.addWidget(b)
        row.addStretch(1)
        col.addSpacing(6)
        col.addLayout(row)
        self.message = QtWidgets.QLabel("")
        self.message.setObjectName("emptyHint")
        self.message.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.message.setWordWrap(True)
        col.addWidget(self.message)
        self.recent_title = QtWidgets.QLabel("Recent")
        self.recent_title.setObjectName("emptyHint")
        self.recent_title.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        col.addSpacing(14)
        col.addWidget(self.recent_title)
        self.recent_box = QtWidgets.QVBoxLayout()
        self.recent_box.setSpacing(0)
        col.addLayout(self.recent_box)
        h = QtWidgets.QHBoxLayout()
        h.addStretch(1)
        h.addLayout(col)
        h.addStretch(1)
        outer.addLayout(h)
        outer.addStretch(3)
        self.app = app

    def refresh(self, recent: list[str]) -> None:
        clear_layout(self.recent_box)
        for p in recent[:MAX_RECENT]:
            b = QtWidgets.QToolButton()
            b.setObjectName("recentLink")
            b.setText(Path(p).name or p)
            b.setToolTip(p)
            b.setAutoRaise(True)
            b.clicked.connect(lambda *_, p=p: self.app.open_path(p))
            self.recent_box.addWidget(b, 0, QtCore.Qt.AlignmentFlag.AlignHCenter)
        self.recent_title.setVisible(bool(recent))


class ResultInspector(PipelineApp):
    app_id = "inspector"
    title = "Result inspector"
    icon = "inspector"
    tip = "Result inspector: PtyRAD model files and output folders (v1 and v2), live runs"

    settle_s = 1.0
    """A model file is used once it has not changed for this long (see ReconFolder)."""

    run_opened = QtCore.Signal(str)
    """A run came on screen (opened or switched to)."""
    model_shown = QtCore.Signal(object)
    runs_changed = QtCore.Signal()
    """The open runs, the one on screen or a run's state changed (for a switcher)."""

    def __init__(self, settings: QtCore.QSettings | None = None, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.loader = ModelLoader(parent=self)
        self.loader.loaded.connect(self._loaded)
        self.loader.failed.connect(self._load_failed)
        self.loader.images = self._images_ahead
        self.session = OpenRuns()
        self.current: OpenRun | None = None
        """The run on screen."""
        self.runs_root: Path | None = None
        self._runs_token = 0
        """The newest listing of a folder of runs asked for (older ones are dropped)."""
        self.model: ReconModel | None = None
        self._dirty: set[str] = set()
        self._refresh_count = 0
        self._warm = False
        """What the first run needs was loaded ahead (:meth:`showEvent`)."""

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.pages = QtWidgets.QStackedWidget()
        lay.addWidget(self.pages)
        self.empty = InspectorEmpty(self)
        self.pages.addWidget(self.empty)

        self.main: QtWidgets.QWidget | None = None
        self.views = LazyViews({}, self._view_built)
        """The tabs by key, each built when it is first shown or asked for."""
        self.refresh_timer = QtCore.QTimer(self)
        self.refresh_timer.timeout.connect(self.refresh)
        self.complete_timer = QtCore.QTimer(self)
        self.complete_timer.setSingleShot(True)
        self.complete_timer.setInterval(COMPLETE_MS)
        self.complete_timer.timeout.connect(self._complete_model)
        self.play_timer = QtCore.QTimer(self)
        self.play_timer.timeout.connect(self._tick)
        self._build_ribbon()
        self._build_shortcuts()
        self.empty.refresh(self.recent())
        self._set_enabled(False)

    # ================================================================== the run on screen
    @property
    def open_runs(self) -> list[OpenRun]:
        return list(self.session.items)

    def _run_attr(name: str, default=None):  # noqa: N805 (a property factory)
        def get(self):
            return default if self.current is None else getattr(self.current, name)

        def set_(self, value):
            if self.current is not None:
                setattr(self.current, name, value)

        return property(get, set_, doc=f"The {name} of the run on screen.")

    folder = _run_attr("folder")
    first = _run_attr("first")
    wanted = _run_attr("wanted")
    status = _run_attr("status")
    del _run_attr

    # ================================================================== before the first run
    def showEvent(self, e) -> None:
        super().showEvent(e)
        if not self._warm and not os.environ.get("PTYDY_NO_PRELOAD"):
            self._warm = True
            threading.Thread(target=_import_ahead, name="inspector warm-up", daemon=True).start()
            QtCore.QTimer.singleShot(WARM_UP_MS, self, self._ensure_main)

    # ================================================================== main page
    def _ensure_main(self) -> None:
        """Build the run page (header, tabs, iteration bar) on first use."""
        if self.main is not None:
            return
        from .figures_view import FiguresView
        from .log_view import LogView, RunsPanel
        from .metadata_view import MetadataView
        from .object_view import ObjectView
        from .overview import OverviewView
        from .params_view import ParamsView
        from .positions_view import PositionsView
        from .probe_view import ProbeView
        from .timeline import Timeline
        from .widgets import RunHeader

        self.main = QtWidgets.QWidget()
        ml = QtWidgets.QVBoxLayout(self.main)
        ml.setContentsMargins(0, 0, 0, 0)
        ml.setSpacing(0)
        from .switcher import RunSwitcher

        self.switcher = RunSwitcher(self)
        ml.addWidget(self.switcher)
        self.header = RunHeader()
        self.header.set_compact()
        ml.addWidget(self.header)
        from .explorer import ExplorerPanel

        self.split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.split.setChildrenCollapsible(False)
        self.runs = RunsPanel()
        self.runs.run_selected.connect(lambda p: self.open_run(p))
        self.runs.hide()
        self.explorer = ExplorerPanel(self)
        self.explorer.set_folder_panel(self.runs)
        self.explorer.collapsed.connect(lambda: self.files_action.setChecked(False))
        self.explorer.setVisible(self.files_action.isChecked())
        self.split.addWidget(self.explorer)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.setObjectName("analysisTabs")
        self.tabs.setDocumentMode(True)
        self.views = LazyViews({"overview": OverviewView, "object": ObjectView,
                                "probe": ProbeView, "positions": PositionsView,
                                "figures": FiguresView, "metadata": MetadataView,
                                "params": ParamsView, "log": LogView}, self._view_built)
        for key in TABS:
            page = QtWidgets.QWidget()
            QtWidgets.QVBoxLayout(page).setContentsMargins(0, 0, 0, 0)
            self.tabs.addTab(page, self.views.classes[key].title)
        self.tabs.currentChanged.connect(self._tab_changed)
        self.views["overview"].open_tab.connect(self.show_tab)
        self.views["overview"].iteration_clicked.connect(self.show_iteration)
        self.split.addWidget(self.tabs)
        self.split.setStretchFactor(1, 1)
        self.split.setSizes([280, 1200])
        ml.addWidget(self.split, 1)
        self.timeline = Timeline()
        self.timeline.index_requested.connect(self._index_requested)
        self.timeline.play_toggled.connect(self._play_toggled)
        self.timeline.follow_toggled.connect(self._follow_toggled)
        ml.addWidget(self.timeline)
        self.pages.addWidget(self.main)
        self.files_action.toggled.connect(self.explorer.setVisible)

    def _view_built(self, key: str, view: QtWidgets.QWidget) -> None:
        self.tabs.widget(TABS.index(key)).layout().addWidget(view)
        view.show()  # now, not with the next event: views look at what is visible
        view.set_controls_visible(self.controls_action.isChecked())
        if self.model is None and self.folder is not None:
            # a run without a saved model (just started, or it failed) still has these
            if key == "params":
                view.show_model(None, self.context())
            elif key == "log":
                view.update_log(self.folder)
            elif key == "figures":
                view.refresh_list(self.context())

    # ================================================================== ribbon
    def _build_ribbon(self) -> None:
        g: RibbonGroup = self.ribbon.add_group("open", "Open")
        g.add_button("Model file…", self.open_model_dialog,
                     tip="Open a PtyRAD model_iter*.hdf5 (v1 or v2) (Ctrl+O)")
        g.add_button("Folder…", self.open_folder_dialog,
                     tip="Open a run's output folder, or a folder of runs (Ctrl+Shift+O)")
        self.recent_menu = QtWidgets.QMenu(self)
        self.recent_menu.aboutToShow.connect(self._fill_recent_menu)
        g.add_button("Recent", menu=self.recent_menu, tip="Recently opened runs")
        self.open_menu = QtWidgets.QMenu(self)
        """Open… entries for a switcher's "+" button."""
        self.open_menu.addAction("Model file…", lambda: self.open_model_dialog())
        self.open_menu.addAction("Folder…", lambda: self.open_folder_dialog())
        self.open_menu.addMenu(self.recent_menu).setText("Recent")
        g = self.ribbon.add_group("run", "Run")
        self.refresh_button = g.add_button("Refresh", self.refresh,
                                           tip="Look for new models, figures and log lines (F5)")
        close_menu = QtWidgets.QMenu(self)
        close_menu.addAction("Close all runs", lambda: self.close_all())
        self.close_button = g.add_button("Close", lambda: self.close_run(), menu=close_menu,
                                         tip="Close the run on screen (Ctrl+W)")
        g = self.ribbon.add_group("tools", "Tools")
        self.fit_button = g.add_button("Fit aberrations", self.fit_aberrations,
                                       tip="Fit χ to the probe on screen")
        self.propagate_button = g.add_button("Propagate probe", self.propagate_probe,
                                             tip="The probe through z, in an orthogonal view")
        g = self.ribbon.add_group("view", "View")
        self.controls_action = QtGui.QAction("Controls", self)
        self.controls_action.setCheckable(True)
        self.controls_action.setChecked(True)
        self.controls_action.setToolTip("Show the controls under the images")
        self.controls_action.toggled.connect(self._controls_toggled)
        b = g.add_button("", action=self.controls_action)
        b.setObjectName("chipButton")
        self.files_action = QtGui.QAction("Files", self)
        self.files_action.setCheckable(True)
        self.files_action.setChecked(bool(self.settings is not None and self.settings.value(
            FILES_PANEL_KEY, False, type=bool)))
        self.files_action.setToolTip("The files panel: the runs open (with thumbnails), and "
                                     "the runs of the folder opened")
        self.files_action.toggled.connect(
            lambda on: self.settings is not None and self.settings.setValue(FILES_PANEL_KEY, on))
        b = g.add_button("", action=self.files_action)
        b.setObjectName("chipButton")
        self.runs_action = QtGui.QAction("Runs", self)
        self.runs_action.setCheckable(True)
        self.runs_action.setToolTip("The runs in the folder that was opened")
        self.runs_button = g.add_button("", action=self.runs_action)
        self.runs_button.setObjectName("chipButton")
        self.runs_button.hide()

    def _build_shortcuts(self) -> None:
        def add(keys, slot):
            a = QtGui.QAction(self)
            a.setShortcut(QtGui.QKeySequence(keys))
            a.setShortcutContext(QtCore.Qt.ShortcutContext.WidgetWithChildrenShortcut)
            a.triggered.connect(lambda *_: slot())
            self.addAction(a)
            return a

        add("Ctrl+O", self.open_model_dialog)
        add("Ctrl+Shift+O", self.open_folder_dialog)
        add("F5", self.refresh)
        add("Ctrl+W", self.close_run)
        add("Ctrl+Tab", lambda: self.cycle_run(1))
        add("Ctrl+Shift+Tab", lambda: self.cycle_run(-1))
        add("Left", lambda: self.main is not None and self.timeline.step(-1))
        add("Right", lambda: self.main is not None and self.timeline.step(1))
        add("Home", lambda: self._index_requested(0))
        add("End", lambda: self._index_requested(len(self.iterations) - 1))
        add("Space", lambda: self.main is not None
            and self.timeline.set_playing(not self.timeline.playing))

    def _set_enabled(self, on: bool) -> None:
        for b in (self.refresh_button, self.close_button, self.fit_button,
                  self.propagate_button):
            b.setEnabled(on)

    # ================================================================== opening
    def open_model_dialog(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open a PtyRAD model file", self._last_dir(),
            "PtyRAD or phaser model (*.hdf5 *.h5);;All files (*)")
        if path:
            self.open_path(path)

    def open_folder_dialog(self) -> None:
        path = QtWidgets.QFileDialog.getExistingDirectory(
            self, "Open a PtyRAD output folder (one run, or a folder of runs)", self._last_dir())
        if path:
            self.open_path(path)

    def open_path(self, path, iteration: int | None = None, follow: bool | None = None) -> bool:
        """Open a model file, a recon folder or a folder of runs, next to the runs open
        already (a run open already comes on screen). ``iteration``: show that saved
        iteration (default: the latest, or the file's); ``follow``: follow new models
        (default: while the job is running)."""
        p = Path(path).expanduser()
        kind = fo.classify(p)
        if kind is None:
            self._message(f"{p.name}: not a PtyRAD (or phaser) model file or output folder")
            return False
        self._ensure_main()
        if kind == "runs":
            self._open_runs_folder(p, iteration, follow)
            return True
        if kind == "model":
            parts = fo.split_iter(p)
            if parts is not None and fo.is_recon_folder(p.parent):
                rf = fo.ReconFolder(p.parent, settle_s=0)  # just to find the file's iteration
                if p in rf.models.values():
                    it = next(i for i, q in rf.models.items() if q == p)
                    return self.open_run(p.parent, it if iteration is None else iteration,
                                         follow)
            return self._open_single(p)
        return self.open_run(p, iteration, follow)

    def _open_runs_folder(self, root: Path, iteration: int | None,
                          follow: bool | None) -> None:
        """List the runs under ``root`` in the background (each run's state takes reading
        its log or model: seconds for a study on a cluster disk) and then open the newest,
        unless another run came on screen meanwhile."""
        self.runs_root = root
        self._remember(root)
        self.runs.set_scanning(root)
        self._show_runs_panel(True)
        if self.current is None:  # the runs panel (on the run page) shows the progress
            self.pages.setCurrentWidget(self.main)
            self._message(f"Looking for runs in {root.name}…")
        self._runs_token += 1
        token, before = self._runs_token, self.current
        run_async(fo.find_runs, root,
                  on_done=lambda runs: self._runs_found(root, runs, token, before, iteration,
                                                        follow),
                  on_error=lambda tb: self._runs_failed(root, token, tb))

    def _runs_found(self, root: Path, runs: list, token: int, before, iteration: int | None,
                    follow: bool | None) -> None:
        if token != self._runs_token or self.runs_root != root:
            return  # closed, or another folder opened since
        self.runs.set_runs(root, runs, current=self.current.path if self.current else None)
        if not runs:
            self._nothing_listed(f"No PtyRAD runs left in {root}")
        elif self.current is before:  # nothing else opened while the list came in
            self.open_run(runs[0].path, iteration, follow, remember=False)

    def _runs_failed(self, root: Path, token: int, tb: str) -> None:
        if token == self._runs_token and self.runs_root == root:
            self.runs.root_label.setText(f"Could not list the runs in {root.name}")
            self._nothing_listed(f"Could not list the runs in {root}: "
                                 f"{tb.strip().splitlines()[-1]}")

    def _nothing_listed(self, text: str) -> None:
        """No run came of a folder's listing: back to the start page if none is open."""
        if self.current is None:
            self.pages.setCurrentWidget(self.empty)
            self.empty.refresh(self.recent())
        self._message(text)

    def _open_single(self, path: Path) -> bool:
        self._ensure_main()
        self._remember(path)
        run = self.session.find(path)
        if run is not None:
            self.switch_to(run)
            return True
        run = self.session.add(OpenRun(path, single={0: path}))
        self._activate(run, 0)
        return True

    def open_run(self, path, iteration: int | None = None, follow: bool | None = None,
                 remember: bool = True) -> bool:
        p = Path(path)
        self._ensure_main()
        if remember:
            self._remember(p)
        run = self.session.find(p)
        if run is not None:
            self.switch_to(run, iteration, follow)
            return True
        run = OpenRun(p, folder=fo.ReconFolder(p, settle_s=self.settle_s))
        run.status = run.folder.status()
        run.following = run.status.state == fo.RUNNING if follow is None else follow
        its = run.iterations
        self.session.add(run)
        self._activate(run, iteration if iteration in its else (its[-1] if its else None))
        if self.settle_s > 0:  # files written just now: look again once they have settled
            QtCore.QTimer.singleShot(int(1000 * self.settle_s) + 200, self, self.refresh)
        return True

    def switch_to(self, run: OpenRun, iteration: int | None = None,
                  follow: bool | None = None) -> None:
        """Show another open run, on the same tab with the same settings. The iteration
        carries over (:func:`.session.carry_iteration`) unless ``iteration`` is given or
        the run follows a live job."""
        if run not in self.session.items:
            return
        if run is self.current and iteration is None and follow is None:
            return
        if run.folder is not None and run is not self.current:
            run.folder.refresh()  # it was not polled while in the background
            run.status = run.folder.status()
        if follow is not None:
            run.following = follow
        its = run.iterations
        if iteration in its:
            target = iteration
        elif run.following and its:
            target = its[-1]
        else:
            cur = self.current
            target = carry_iteration(its, cur.iterations if cur else [], self.wanted)
        self._activate(run, target)

    def cycle_run(self, step: int = 1) -> None:
        """The next (``step`` = 1) or previous (-1) open run."""
        if self.current is not None and len(self.session) > 1:
            self.switch_to(self.session.step(self.current, step))

    def _activate(self, run: OpenRun, target: int | None) -> None:
        """Put ``run`` on screen at iteration ``target``. The views are only cleared when
        that model still has to be read; otherwise they redraw from the cache, keeping
        their settings and zoom."""
        prev = self.current
        if prev is not None and prev is not run:
            prev.following = self.timeline.following
            prev.first = None  # the cache holds it; an inactive run pins no arrays
        self.play_timer.stop()
        self.timeline.set_playing(False)
        self.current = run
        its = run.iterations
        if its:
            first = run.model_path(its[0])
            run.first = self.loader.cached(first) if run.folder is not None else None
        if target is None or self.loader.cached(run.model_path(target),
                                                self._arrays()) is None:
            self._clear_views()
        live = run.status is not None and run.status.state == fo.RUNNING
        self.header.set_run(run.path.name, str(run.path), run.format_label)
        self.timeline.set_iterations(its)
        self.timeline.set_live(live)
        self.timeline.set_following(run.following)
        if run.folder is not None:
            self.refresh_timer.start(REFRESH_LIVE_MS if live else REFRESH_IDLE_MS)
        else:
            self.refresh_timer.stop()
        self._enter()
        self.header.set_status(run.status)
        if run.folder is not None:
            self._update_side_views()
        if target is not None:
            self.show_iteration(target)
        else:
            self.wanted = None
            self.views["overview"].show_pending(self.context(), run.status.iteration)
            if "params" in self.views.built:
                self.views["params"].show_model(None, self.context())
            self.statusBar().showMessage("No model saved yet; waiting for the first one…", 5000)
        if self.runs_root is not None:
            self.runs.set_runs(self.runs_root, self.runs.runs, current=run.path)
        self.runs_changed.emit()
        self.run_opened.emit(str(run.path))

    def _enter(self) -> None:
        self._ensure_main()
        self.pages.setCurrentWidget(self.main)
        self._set_enabled(True)
        self.ribbon.status.setText(self.header.path.text())

    def _clear_views(self) -> None:
        self.play_timer.stop()
        self.timeline.set_playing(False)
        self.model = None
        for v in self.views.built.values():
            v.clear()

    def close_run(self, run: OpenRun | None = None) -> None:
        """Close ``run`` (default: the one on screen); the next one comes on screen."""
        run = run or self.current
        if self.main is None or run is None or run not in self.session.items:
            return
        following = self.session.remove(run)
        for p in run.model_paths():
            self.loader.cache.discard(p)
        run.first = None
        if run is not self.current:
            self.runs_changed.emit()
            return
        if following is None:
            self.close_all()
            return
        self.current = None
        if following.folder is not None:
            following.folder.refresh()
            following.status = following.folder.status()
        its = following.iterations
        target = (its[-1] if following.following and its
                  else carry_iteration(its, run.iterations, run.wanted))
        self._activate(following, target)

    def close_all(self) -> None:
        if self.main is None:
            return
        self._clear_views()
        self.session.items.clear()
        self.current = None
        self.runs_root = None
        self._show_runs_panel(False)
        self.refresh_timer.stop()
        self.loader.cache.clear()
        self.timeline.set_iterations([])
        self.header.set_status(None)
        self.pages.setCurrentWidget(self.empty)
        self.empty.refresh(self.recent())
        self.ribbon.status.setText("")
        self._set_enabled(False)
        self.runs_changed.emit()

    def _message(self, text: str) -> None:
        self.empty.message.setText(text)
        self.statusBar().showMessage(text, 8000)

    def _show_runs_panel(self, on: bool) -> None:
        """The folder's runs are a section of the files panel (no Runs chip), which shows
        itself for them: the list is the point of opening a folder of runs."""
        self.runs_action.setChecked(on)
        if self.main is not None:
            self.runs.setVisible(on)
            self.explorer.show_folder(on)
            if on:
                self.files_action.setChecked(True)

    # ================================================================== iterations
    @property
    def iterations(self) -> list[int]:
        return [] if self.current is None else self.current.iterations

    def path_of(self, iteration: int) -> Path:
        return self.current.model_path(iteration)

    def show_iteration(self, iteration: int) -> None:
        """Show the model saved at ``iteration`` (read in the background if needed)."""
        if iteration not in self.iterations:
            return
        self.wanted = iteration
        self.timeline.set_index(self.iterations.index(iteration))
        m = self.loader.request(self.path_of(iteration), self._arrays())
        if m is not None:
            self._display(m, iteration)
        else:
            self.ribbon.status.setText(f"Reading iteration {iteration}…")

    def _arrays(self) -> tuple[str, ...]:
        """The object arrays the views need: the phase (overview, positions), and the
        amplitude once the object tab shows it."""
        ov = self.views.built.get("object")
        return ("phase",) if ov is None else tuple({"phase", *ov.arrays()})

    def _images_ahead(self) -> list[tuple]:
        """The object images the tab on screen will draw (:attr:`.ModelLoader.images`)."""
        key = TABS[self.tabs.currentIndex()]
        if key == "object":
            return self.views["object"].images()
        return {"overview": [("phase", None, "sum", "scan")],
                "positions": [("phase", None, "sum", "full")]}.get(key, [])

    def _index_requested(self, index: int) -> None:
        its = self.iterations
        if 0 <= index < len(its):
            self.show_iteration(its[index])

    def _loaded(self, path: str, model: ReconModel) -> None:
        if self.current is None:
            return
        if self.iterations and Path(path) == self.path_of(self.iterations[0]) \
                and self.folder is not None:
            had = self.first is not None
            self.first = model
            if not had and self.model is not None:
                self._dirty.update({"positions", "figures"})
                self._update_current()
        if self.wanted is not None and self.wanted in self.iterations \
                and Path(path) == self.path_of(self.wanted):
            ov = self.views.built.get("object")
            if model is not self.model or ov is not None and ov.waiting:
                self._display(model, self.wanted)
            return  # else: on screen already, its other array came in
        ctx = self.context()
        if ctx.previous_iteration is not None and Path(path) == self.path_of(ctx.previous_iteration) \
                and self.model is not None and "object" in self.views.built \
                and self.views["object"].change:
            self._dirty.add("object")  # the change since the previous save can be drawn now
            self._update_current()

    def _load_failed(self, path: str, message: str) -> None:
        self.statusBar().showMessage(f"Could not read {message}", 8000)
        self.ribbon.status.setText(self.header.path.text())
        if self.model is None and self.wanted in self.iterations \
                and Path(path) == self.path_of(self.wanted):  # not a prefetch
            self.views["overview"].show_problem(f"Could not read {message}")

    def context(self) -> Context:
        prev_it = prev = None
        its = self.iterations
        if self.wanted in its and its.index(self.wanted) > 0:
            prev_it = its[its.index(self.wanted) - 1]
            prev = self.loader.cached(self.path_of(prev_it), self._arrays())
        return Context(folder=self.folder, first=self.first, iteration=self.wanted,
                       previous=prev, previous_iteration=prev_it,
                       request_previous=lambda it=prev_it: it is not None
                       and self.loader.request_too(self.path_of(it), self._arrays()),
                       request_arrays=self._request_arrays)

    def _request_arrays(self) -> int | None:
        """Read what the views need now of the iteration asked for, which may be a newer one
        than the model on screen (still being read: that read goes on). Its iteration."""
        if self.wanted not in self.iterations:
            return None
        self.loader.request(self.path_of(self.wanted), self._arrays())
        return self.wanted

    def _display(self, model: ReconModel, iteration: int) -> None:
        self.model = model
        fmt = self.current.format_label = model.format_label
        self.header.format_chip.setText(fmt)
        self.header.format_chip.show()
        if self.folder is None:
            self.header.set_status(fo.RunStatus(fo.SAVED, iteration=model.niter,
                                                saved_iteration=model.niter,
                                                planned=model.planned_iterations, loss=model.loss,
                                                seconds_per_iter=model.avg_iter_t),
                                   shown=model.niter)
        else:
            self.header.set_status(self.status, shown=iteration)
        self.ribbon.status.setText(f"{self.path_of(iteration)}")
        self._dirty = set(TABS)
        self._update_current()
        self.model_shown.emit(model)
        self._prefetch_around(iteration)

    def _prefetch_around(self, iteration: int) -> None:
        its = self.iterations
        i = its.index(iteration)
        order = [i + 1, i + 2] if self.timeline.playing else [i + 1, i - 1]
        if self.folder is not None and self.first is None and i > 0:
            # the reference of the positions: nothing of its object is needed
            self.loader.prefetch([self.path_of(its[0])], ())
        self.loader.prefetch([self.path_of(its[j]) for j in order if 0 <= j < len(its)],
                             self._arrays())

    def _complete_model(self) -> None:
        """Have the other object array at hand for the *Amplitude* and *Complex* chips."""
        if self.model is None or self.timeline.playing \
                or TABS[self.tabs.currentIndex()] != "object":
            return
        if self.loader.busy():  # the neighbouring iterations first
            self.complete_timer.start()
        elif self.wanted in self.iterations:
            self.loader.complete(self.path_of(self.wanted))

    def _update_current(self) -> None:
        key = TABS[self.tabs.currentIndex()]
        if key == "object":
            self.complete_timer.start()
        view = self.views[key]  # built now, also when there is no model to show
        if self.model is not None and key in self._dirty:
            self._dirty.discard(key)
            view.show_model(self.model, self.context())
        if key != "overview":
            self.views["overview"].set_current(self.wanted)

    def _tab_changed(self, _index: int) -> None:
        self._update_current()

    def show_tab(self, key: str) -> None:
        self.tabs.setCurrentIndex(TABS.index(key))

    # ================================================================== playing
    def _play_toggled(self, on: bool) -> None:
        if on:
            self.play_timer.start(int(1000 / self.timeline.speed.value()))
            self.timeline.speed.valueChanged.connect(self._speed_changed)
        else:
            self.play_timer.stop()
            try:
                self.timeline.speed.valueChanged.disconnect(self._speed_changed)
            except (RuntimeError, TypeError):
                pass

    def _speed_changed(self, fps: float) -> None:
        self.play_timer.setInterval(int(1000 / fps))

    def _tick(self) -> None:
        if self.wanted is not None and self.model is not None and self.wanted in self.iterations \
                and self.loader.cached(self.path_of(self.wanted)) is None:
            return  # the step on screen is still being read: wait
        if not self.timeline.step(1):
            self.timeline.set_playing(False)

    # ================================================================== live
    def _follow_toggled(self, on: bool) -> None:
        if on and self.iterations:
            self.show_iteration(self.iterations[-1])

    def refresh(self) -> None:
        """Poll the folder: new models (follow the latest), figures, log lines, state."""
        if self.folder is None:
            return
        ch = self.folder.refresh()
        old_state = self.status.state if self.status else None
        self.status = self.folder.status()
        if ch.new_models:
            self.timeline.set_iterations(self.iterations)
            if self.timeline.following or self.model is None:
                self.show_iteration(self.iterations[-1])
        if ch.new_models or old_state != self.status.state:
            self.runs_changed.emit()
        live = self.status.state == fo.RUNNING
        if old_state != self.status.state:
            self.timeline.set_live(live)
            if not live:
                self.timeline.set_following(False)
            self.refresh_timer.setInterval(REFRESH_LIVE_MS if live else REFRESH_IDLE_MS)
            if self.status.state in (fo.FINISHED, fo.FAILED):
                self.statusBar().showMessage(f"{self.folder.path.name}: {self.status.label}"
                                             + (f" ({self.status.message})"
                                                if self.status.message else ""), 10000)
        self.header.set_status(self.status, shown=self.wanted)
        if ch.log or ch.new_models:
            self._update_side_views()
            if self.model is None and not self.iterations:
                self.views["overview"].show_pending(self.context(), self.status.iteration)
        if ch.figures and "figures" in self.views.built:
            self.views["figures"].refresh_list(self.context())
        self._refresh_count += 1
        if self.runs_root is not None and self._refresh_count % 5 == 0:
            run_async(fo.find_runs, self.runs_root,
                      on_done=lambda runs: self.runs.set_runs(self.runs_root, runs,
                                                              self.folder.path)
                      if self.runs_root is not None and self.folder is not None else None)

    def _update_side_views(self) -> None:
        """The loss curve and the log follow the job between saved models."""
        ctx = self.context()
        self.views["overview"].update_loss(ctx, self.model)
        if "log" in self.views.built:
            self.views["log"].update_log(self.folder)

    # ================================================================== tools
    def fit_aberrations(self) -> None:
        if self.model is None:
            return
        self.show_tab("probe")
        pv = self.views["probe"]
        pv.show_aberrations(True)
        pv.aberrations.fit_now()

    def propagate_probe(self) -> None:
        if self.model is None:
            return
        self.show_tab("probe")
        self.views["probe"].set_depth("propagate")

    def _controls_toggled(self, on: bool) -> None:
        for v in self.views.built.values():
            v.set_controls_visible(on)

    # ================================================================== recent
    def recent(self) -> list[str]:
        if self.settings is None:
            return []
        v = self.settings.value(RECENT_KEY, [])
        items = [p for p in ([v] if isinstance(v, str) else v or []) if p]
        there = [p for p in items if Path(p).exists()]  # runs get pruned
        if len(there) != len(items):
            self.settings.setValue(RECENT_KEY, there)
        return there

    def _remember(self, path: Path) -> None:
        if self.settings is None:
            return
        p = str(Path(path).resolve())
        items = [p] + [q for q in self.recent() if q != p]
        self.settings.setValue(RECENT_KEY, items[:MAX_RECENT])

    def _last_dir(self) -> str:
        r = self.recent()
        if not r:
            return ""
        p = Path(r[0])
        return str(p if p.is_dir() else p.parent)

    def _fill_recent_menu(self) -> None:
        self.recent_menu.clear()
        for p in self.recent():
            a = self.recent_menu.addAction(p)
            a.triggered.connect(lambda *_, p=p: self.open_path(p))
        if not self.recent():
            self.recent_menu.addAction("(none)").setEnabled(False)

    # ================================================================== app hooks
    def activated(self) -> None:
        if self.pages.currentWidget() is self.empty:
            self.empty.refresh(self.recent())

    def deactivated(self) -> None:
        if self.main is not None:
            self.timeline.set_playing(False)

    def shutdown(self) -> None:
        self.refresh_timer.stop()
        self.complete_timer.stop()
        self.play_timer.stop()
        self.loader.stop()

    def restyle(self) -> None:
        if self.main is not None:
            self.timeline.restyle()
            self.switcher.restyle()
            self.explorer.restyle()
        for v in self.views.built.values():
            r = getattr(v, "restyle", None)
            if r is not None:
                r()


def can_open(path) -> bool:
    """A path the inspector opens (a PtyRAD model file, a run, a folder of runs)."""
    from ...recon.model import is_model_file

    p = Path(path)
    if p.is_file():
        return is_model_file(p)
    return fo.classify(p) is not None
