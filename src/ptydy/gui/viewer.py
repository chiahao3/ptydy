"""Data viewer: the 4D-STEM browser pipeline app.

Before a dataset is open the page is a single blank panel with the drop hint. With a
dataset it shows the diffraction pane on the left and the virtual image on the right; the
result pane (FFT, EWPC or a task's output) is hidden until asked for and then splits the
virtual-image column. Each pane carries its own controls (detector shape and response,
scan selector, result source, colour, scaling, levels); the ribbon holds the rest (open,
close, info, calibration, view toggles, and the groups that task plugins add).

Data flow:

- the virtual detector on the diffraction pane -> :meth:`update_virtual_image`
  (background thread; newer requests supersede running ones)
- the scan selector on the virtual-image pane -> :meth:`update_diffraction`
- the virtual image -> the result pane (FFT / EWPC) unless a plugin owns it

Plugins talk to the viewer through the methods in the "plugin host API" section only
(see :mod:`ptydy.gui.plugins`).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ..core import detectors as det
from ..core.datacube import DataCube
from ..core.detectors import DetectorMode, DetectorShape
from ..core.imaging import Scaling, ewpc, image_fft
from ..io import NeedsSelection, ScanShapeRequired, file_filter, open_datacube
from . import theme
from .apps import PipelineApp
from .dataset_info import DatasetInfo, summary
from .widgets.image_pane import ImagePane, Segmented
from .widgets.ribbon import RibbonGroup, menu_widget, tool_button
from .widgets.selectors import Selector
from .workers import run_async

if TYPE_CHECKING:
    from .main_window import MainWindow

DETECTOR_SHAPES = (DetectorShape.POINT, DetectorShape.RECTANGLE, DetectorShape.CIRCLE,
                   DetectorShape.ANNULUS)
SCAN_SHAPES = (DetectorShape.POINT, DetectorShape.RECTANGLE)
DETECTOR_MODES = (DetectorMode.INTEGRATING, DetectorMode.MAXIMUM, DetectorMode.COM,
                  DetectorMode.COM_X, DetectorMode.COM_Y, DetectorMode.ICOM)
SCAN_MODES = {DetectorMode.INTEGRATING: "Sum", DetectorMode.MAXIMUM: "Maximum"}
RESULT_SOURCES = ("Virtual image FFT", "Virtual image FFT (complex)", "EWPC", "Plugin")
RESULT_LABELS = {"Virtual image FFT": "FFT", "Virtual image FFT (complex)": "FFT (complex)",
                 "EWPC": "EWPC", "Plugin": "Task"}
MODE_LABELS = {DetectorMode.INTEGRATING: "Sum", DetectorMode.MAXIMUM: "Max",
               DetectorMode.COM: "CoM", DetectorMode.COM_X: "CoM x",
               DetectorMode.COM_Y: "CoM y", DetectorMode.ICOM: "iCoM"}
MODE_TIPS = {DetectorMode.INTEGRATING: "Integrating: sum of the counts inside the detector",
             DetectorMode.MAXIMUM: "Maximum count inside the detector",
             DetectorMode.COM: "Centre of mass, as a colour image (hue = direction)",
             DetectorMode.COM_X: "Centre of mass along x (columns)",
             DetectorMode.COM_Y: "Centre of mass along y (rows)",
             DetectorMode.ICOM: "Integrated centre of mass (phase-like image)"}
LIVE_LIMIT_BYTES = 512 * 2**20
"""Area detectors update while dragging when the dataset is smaller than this."""
MAX_RECENT = 10

KEYMAP = """\
<table cellpadding=3>
<tr><td><b>W A S D</b></td><td>move the virtual detector (diffraction pane)</td></tr>
<tr><td><b>I J K L</b></td><td>move the scan selector (virtual-image pane)</td></tr>
<tr><td><b>Shift</b> + key</td><td>move 5 pixels at a time</td></tr>
<tr><td><b>Ctrl+O</b></td><td>open a dataset</td></tr>
<tr><td><b>Ctrl+Shift+O</b></td><td>open with the flexible loader</td></tr>
<tr><td><b>Ctrl+W</b></td><td>close the dataset</td></tr>
<tr><td><b>Ctrl+K</b></td><td>calibration</td></tr>
<tr><td><b>Ctrl+R</b></td><td>show or hide the result pane</td></tr>
<tr><td><b>Ctrl+1, 2, …</b></td><td>switch between the apps on the rail</td></tr>
</table>
"""


class EmptyState(QtWidgets.QWidget):
    """The page before a dataset is open: the drop hint, open buttons, recent files."""

    def __init__(self, viewer: DataViewer):
        super().__init__()
        self.viewer = viewer
        self.setObjectName("emptyState")
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground, True)
        outer = QtWidgets.QVBoxLayout(self)
        outer.addStretch(2)
        col = QtWidgets.QVBoxLayout()
        col.setSpacing(10)
        hint = QtWidgets.QLabel("Drop a 4D-STEM dataset here")
        hint.setObjectName("emptyTitle")
        hint.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        col.addWidget(hint)
        sub = QtWidgets.QLabel("EMPAD .raw · py4DSTEM / emdfile · HDF5 · MATLAB · Zarr · "
                               "NumPy · DigitalMicrograph · Medipix")
        sub.setObjectName("emptyHint")
        sub.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        col.addWidget(sub)
        buttons = QtWidgets.QHBoxLayout()
        buttons.addStretch(1)
        self.open_button = QtWidgets.QPushButton("Open…")
        self.open_button.setProperty("primary", True)
        self.open_button.clicked.connect(lambda *_: viewer.open_dialog())
        flex = QtWidgets.QPushButton("Flexible loader…")
        flex.clicked.connect(lambda *_: viewer.open_flex_dialog())
        for b in (self.open_button, flex):
            b.setMinimumWidth(130)
            buttons.addWidget(b)
        buttons.addStretch(1)
        col.addSpacing(6)
        col.addLayout(buttons)
        # shown while a file is being opened: what, and how far (the status bar's
        # progress is easy to miss on an empty window)
        self.loading = QtWidgets.QWidget()
        loading = QtWidgets.QVBoxLayout(self.loading)
        loading.setContentsMargins(0, 8, 0, 0)
        self.loading_label = QtWidgets.QLabel()
        self.loading_label.setObjectName("emptyHint")
        self.loading_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self.loading_bar = QtWidgets.QProgressBar()
        self.loading_bar.setMinimumWidth(360)
        self.loading_bar.setFormat("%p %")
        loading.addWidget(self.loading_label)
        loading.addWidget(self.loading_bar)
        self.loading.hide()
        col.addWidget(self.loading)
        self._flex_button = flex
        self.recent_title = QtWidgets.QLabel("Recent")
        self.recent_title.setObjectName("emptyHint")
        self.recent_title.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        col.addSpacing(14)
        col.addWidget(self.recent_title)
        self.recent_box = QtWidgets.QVBoxLayout()
        self.recent_box.setSpacing(0)
        col.addLayout(self.recent_box)
        row = QtWidgets.QHBoxLayout()
        row.addStretch(1)
        row.addLayout(col)
        row.addStretch(1)
        outer.addLayout(row)
        outer.addStretch(3)

    def refresh(self, recent: list[str]) -> None:
        while self.recent_box.count():
            w = self.recent_box.takeAt(0).widget()
            if w is not None:
                w.deleteLater()
        for p in recent[:5]:
            b = QtWidgets.QToolButton()
            b.setObjectName("recentLink")
            b.setText(Path(p).name)
            b.setToolTip(p)
            b.setAutoRaise(True)
            b.clicked.connect(lambda *_, p=p: self.viewer.open_path(p))
            self.recent_box.addWidget(b, 0, QtCore.Qt.AlignmentFlag.AlignHCenter)
        self.recent_title.setVisible(bool(recent))

    def set_loading(self, text: str | None) -> None:
        """Show ``text`` with a busy bar while a file opens (``None`` hides them)."""
        loading = text is not None
        self.loading_label.setText(text or "")
        self.loading_bar.setRange(0, 0)
        self.loading.setVisible(loading)
        for b in (self.open_button, self._flex_button):
            b.setEnabled(not loading)

    def set_loading_progress(self, done: int, total: int) -> None:
        self.loading_bar.setRange(0, total)
        self.loading_bar.setValue(done)


class DataViewer(PipelineApp):
    app_id = "viewer"
    title = "Data viewer"
    icon = "dataset"
    tip = "Data viewer: 4D-STEM browser"

    signal_datacube_changed = QtCore.Signal()
    """A dataset was opened or closed (``datacube`` holds it, or ``None``)."""
    calibration_changed = QtCore.Signal()
    virtual_image_changed = QtCore.Signal()
    diffraction_changed = QtCore.Signal()

    def __init__(self, shell: MainWindow | None = None,
                 settings: QtCore.QSettings | None = None):
        super().__init__()
        self.shell = shell
        self.settings = settings or QtCore.QSettings("ptydy", "ptydy")
        self.datacube: DataCube | None = None
        self.result_source = RESULT_SOURCES[0]
        self._vi_token = 0
        self._vi_busy = False
        self._vi_pending: bool | None = None  # None: nothing queued; else the queued reset
        self._dp_token = 0
        self._load_token = 0
        self._busy = 0  # jobs showing the progress bar (see start_progress)
        self._virtual_from_plugin = False
        """The virtual-image pane shows a task's image (``set_virtual_image``)."""
        self._progress_fallback = QtWidgets.QProgressBar()

        self._build_panes()
        self.empty = EmptyState(self)
        self.stack = QtWidgets.QStackedWidget()
        self.stack.addWidget(self.empty)
        self.stack.addWidget(self.splitter)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.stack)
        self._build_ribbon()
        self._build_shortcuts()
        self._refresh_recent()
        self.set_result_visible(False)

    # ================================================================== layout
    def _build_panes(self) -> None:
        self.diffraction_pane = ImagePane("Diffraction", scaling=Scaling.SQRT)
        self.virtual_pane = ImagePane("Virtual image")
        self.result_pane = ImagePane("Result")
        self.panes = {"diffraction": self.diffraction_pane, "virtual": self.virtual_pane,
                      "result": self.result_pane}
        for key, pane in self.panes.items():
            pane.exportRequested.connect(lambda fmt, k=key: self.export_dialog(k, fmt))
            pane.copyRequested.connect(lambda k=key: self.copy_image(k))
        self.right_split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.right_split.addWidget(self.virtual_pane)
        self.right_split.addWidget(self.result_pane)
        self.splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.splitter.addWidget(self.diffraction_pane)
        self.splitter.addWidget(self.right_split)
        self.splitter.setChildrenCollapsible(False)
        self.right_split.setChildrenCollapsible(False)

        accent = theme.current().accent
        self.detector = Selector(self.diffraction_pane.vb, DETECTOR_SHAPES, color=accent)
        self.detector.shape = DetectorShape.POINT
        self.detector.changed.connect(lambda: self.update_virtual_image())
        self.detector.finished.connect(lambda: self.update_virtual_image())
        self.scan_selector = Selector(self.virtual_pane.vb, SCAN_SHAPES, color="#40c0f0")
        self.scan_selector.changed.connect(lambda: self.update_diffraction())
        self.scan_selector.finished.connect(lambda: self.update_diffraction())

        # pane controls: every choice visible as a segmented row (nothing to open)
        self.detector_shape_buttons = Segmented((s.value, s) for s in DETECTOR_SHAPES)
        self.detector_shape_buttons.setToolTip("Virtual detector shape (drag it on the image)")
        self.detector_shape_buttons.picked.connect(self.set_detector_shape)
        self.detector_mode_buttons = Segmented(
            ((MODE_LABELS[m], m) for m in DETECTOR_MODES), tips=MODE_TIPS)
        self.detector_mode_buttons.picked.connect(self.set_detector_mode)
        self.diffraction_pane.add_control(self.detector_shape_buttons, "Detector")
        self.diffraction_pane.add_control(self.detector_mode_buttons, "Response")

        self.scan_shape_buttons = Segmented((s.value, s) for s in SCAN_SHAPES)
        self.scan_shape_buttons.setToolTip("Scan positions whose patterns are shown")
        self.scan_shape_buttons.picked.connect(self.set_scan_shape)
        self.scan_mode_buttons = Segmented((label, m) for m, label in SCAN_MODES.items())
        self.scan_mode_buttons.setToolTip("How the patterns in a scan rectangle are combined")
        self.scan_mode_buttons.picked.connect(self.set_scan_mode)
        self.virtual_pane.add_control(self.scan_shape_buttons, "Scan")
        self.virtual_pane.add_control(self.scan_mode_buttons, "Patterns")

        self.result_source_buttons = Segmented(
            (RESULT_LABELS[src], src) for src in RESULT_SOURCES)
        self.result_source_buttons.picked.connect(self.set_result_source)
        self._plugin_source_enabled(False)
        self.result_pane.add_control(self.result_source_buttons, "Show")

        self.result_action = QtGui.QAction("Result", self)
        self.result_action.setCheckable(True)
        self.result_action.setShortcut(QtGui.QKeySequence("Ctrl+R"))
        self.result_action.setToolTip("Show the result pane under the virtual image (Ctrl+R)")
        self.result_action.toggled.connect(self.set_result_visible)
        chip = tool_button("", action=self.result_action)
        chip.setObjectName("chipButton")
        self.virtual_pane.add_header_tool(chip)
        self._sync_controls()

    def _plugin_source_enabled(self, on: bool) -> None:
        self.result_source_buttons.set_item_enabled("Plugin", on)

    def _build_ribbon(self) -> None:
        # ---- Dataset: open, close, info, calibration
        g = self.ribbon.add_group("dataset", "Dataset")
        self.open_action = self._action("Open…", self.open_dialog, "Ctrl+O")
        self.flex_action = self._action("Open with flexible loader…", self.open_flex_dialog,
                                        "Ctrl+Shift+O")
        self.raw_action = self._action("Open raw frames…", self.open_raw_dialog)
        self.close_action = self._action("Close", self.close_datacube, "Ctrl+W")
        self.close_all_action = self._action("Close all", self.close_all)
        menu = QtWidgets.QMenu(self)
        menu.addAction(self.open_action)
        menu.addAction(self.flex_action)
        menu.addAction(self.raw_action)
        self.recent_menu = menu.addMenu("Open recent")
        menu.addSeparator()
        mem = menu.addMenu("Load into memory")
        self.memory_group = QtGui.QActionGroup(self)
        for label, value in (("Automatic (if it fits)", "auto"), ("Always", "always"),
                             ("Never (memory-map)", "never")):
            a = mem.addAction(label)
            a.setCheckable(True)
            a.setData(value)
            self.memory_group.addAction(a)
            a.setChecked(value == self.settings.value("load/memory", "auto"))
        self.memory_group.triggered.connect(
            lambda a: self.settings.setValue("load/memory", a.data()))
        binm = menu.addMenu("Bin detector on load")
        self.bin_group = QtGui.QActionGroup(self)
        for f in (1, 2, 4):
            a = binm.addAction("Off" if f == 1 else f"{f} × {f}")
            a.setCheckable(True)
            a.setData(f)
            self.bin_group.addAction(a)
            a.setChecked(f == int(self.settings.value("load/bin", 1)))
        self.bin_group.triggered.connect(lambda a: self.settings.setValue("load/bin", a.data()))
        g.add_button("Open", self.open_dialog, menu=menu,
                     tip="Open a dataset (Ctrl+O); the arrow has the other loaders, recent "
                         "files and load options")
        close_menu = QtWidgets.QMenu(self)
        close_menu.addAction(self.close_all_action)
        self.close_button = g.add_button("", action=self.close_action, menu=close_menu)
        self.close_button.setToolTip("Close the dataset on screen and free its memory "
                                     "(Ctrl+W); the arrow closes all")
        self.dataset_info = DatasetInfo(self)
        info_menu = QtWidgets.QMenu(self)
        menu_widget(info_menu, self.dataset_info)
        info_menu.aboutToShow.connect(self.dataset_info.refresh)
        self.info_button = g.add_button("Info", menu=info_menu,
                                        tip="Shape, memory, calibration and reader notes")
        self.calibration_action = self._action("Calibration…", self.open_calibration, "Ctrl+K")
        self.calibration_button = g.add_button("", action=self.calibration_action)

        # ---- View
        g = self.ribbon.add_group("view", "View")
        b = g.add_button("", action=self.result_action)
        b.setObjectName("chipButton")
        self.controls_action = QtGui.QAction("Controls", self)
        self.controls_action.setCheckable(True)
        self.controls_action.setChecked(True)
        self.controls_action.setToolTip("Show the statistics and display controls under each "
                                        "image (hide them for the largest images)")
        self.controls_action.toggled.connect(self.set_controls_visible)
        b = g.add_button("", action=self.controls_action)
        b.setObjectName("chipButton")
        self._dataset_actions = (self.close_action, self.close_all_action,
                                 self.calibration_action)
        self._update_dataset_actions()

    def _action(self, text: str, slot, shortcut: str | None = None) -> QtGui.QAction:
        """An action whose shortcut works while this app is on screen."""
        a = QtGui.QAction(text, self)
        a.triggered.connect(lambda *_: slot())
        if shortcut:
            a.setShortcut(QtGui.QKeySequence(shortcut))
            a.setToolTip(f"{text.rstrip('…')} ({shortcut})")
        self.addAction(a)
        return a

    def _build_shortcuts(self) -> None:
        self.addAction(self.result_action)
        k = QtCore.Qt.Key
        moves = {k.Key_W: (self.nudge_detector, -1, 0), k.Key_S: (self.nudge_detector, 1, 0),
                 k.Key_A: (self.nudge_detector, 0, -1), k.Key_D: (self.nudge_detector, 0, 1),
                 k.Key_I: (self.nudge_scan, -1, 0), k.Key_K: (self.nudge_scan, 1, 0),
                 k.Key_J: (self.nudge_scan, 0, -1), k.Key_L: (self.nudge_scan, 0, 1)}
        for key, (fn, dr, dc) in moves.items():
            for step, mod in ((1, 0), (5, QtCore.Qt.KeyboardModifier.ShiftModifier.value)):
                a = QtGui.QAction(self)
                a.setShortcut(QtGui.QKeySequence(key.value | mod))
                a.triggered.connect(lambda *_, f=fn, r=dr * step, c=dc * step: f(r, c))
                self.addAction(a)

    def _sync_controls(self) -> None:
        self.detector_shape_buttons.set_current(self.detector.shape)
        self.detector_mode_buttons.set_current(self.detector.mode)
        self.scan_shape_buttons.set_current(self.scan_selector.shape)
        self.scan_mode_buttons.set_current(self.scan_selector.mode)
        self.result_source_buttons.set_current(self.result_source)
        # a scan rectangle is the only case where the pattern response matters
        self.scan_mode_buttons.setEnabled(self.scan_selector.shape is DetectorShape.RECTANGLE)

    def set_result_visible(self, on: bool) -> None:
        self.result_action.blockSignals(True)
        self.result_action.setChecked(on)
        self.result_action.blockSignals(False)
        self.result_pane.setVisible(on)
        if on:
            self.right_split.setSizes([3, 2])
            self.update_result(reset=True)

    @property
    def result_visible(self) -> bool:
        return self.result_action.isChecked()

    def set_controls_visible(self, on: bool) -> None:
        for pane in self.panes.values():
            pane.set_controls_visible(on)

    def _update_dataset_actions(self) -> None:
        for a in self._dataset_actions:
            a.setEnabled(self.datacube is not None)
        self.ribbon.status.setText(summary(self.datacube) if self.datacube else "")
        self.ribbon.status.setToolTip(str(self.datacube.source or "") if self.datacube
                                      else "")

    # ================================================================== loading
    def _memory_option(self) -> bool | None:
        return {"auto": None, "always": True, "never": False}[
            self.settings.value("load/memory", "auto")]

    def open_dialog(self) -> None:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Open 4D-STEM data", self.settings.value("last_dir", ""), file_filter())
        if path:
            self.open_path(path)

    def open_flex_dialog(self, path: str | None = None) -> None:
        from .dialogs.flexloader import FlexLoaderDialog

        if path is None:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Open with the flexible loader", self.settings.value("last_dir", ""),
                "HDF5 / MATLAB / Zarr / NumPy (*.h5 *.hdf5 *.emd *.mat *.py4dstem *.zip "
                "*.npy *.npz);;All files (*)")
            if not path:
                return
        dialog = FlexLoaderDialog(path, parent=self)
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            self.open_path(path, dataset=dialog.dataset_path(), selection=dialog.get_selection())

    def open_raw_dialog(self, path: str | None = None) -> None:
        from .dialogs.raw import RawOptionsDialog

        if path is None:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Open raw frames", self.settings.value("last_dir", ""),
                "Raw binary (*.raw *.bin *.dat);;All files (*)")
            if not path:
                return
        dialog = RawOptionsDialog(path, parent=self)
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            from ..io.formats import RawFramesReader

            self.open_path(path, reader=RawFramesReader(), **dialog.options())

    def open_paths(self, paths) -> None:
        """Open the first dataset of ``paths`` (the viewer shows one dataset at a time)."""
        paths = [str(p) for p in paths]
        if paths:
            self.open_path(paths[0])

    def open_path(self, path: str, **options) -> None:
        path = str(path)
        self.settings.setValue("last_dir", str(Path(path).parent))
        options.setdefault("in_memory", self._memory_option())
        options.setdefault("bin_detector", int(self.settings.value("load/bin", 1)))
        name = Path(path).name
        size = _file_size_text(path)
        self.statusBar().showMessage(f"Opening {name}{size}…")
        self._load_token += 1
        token = self._load_token
        self.start_progress()
        self.empty.set_loading(f"Opening {name}{size}…")
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.BusyCursor)

        def progress(done: int, total: int) -> None:
            if token == self._load_token:
                self.set_progress(done, total)
                self.empty.set_loading_progress(done, total)

        run_async(open_datacube, path,
                  on_done=lambda dc: self._loaded(dc, path, token),
                  on_error=lambda tb: self._load_failed(tb, path, options, token),
                  on_progress=progress, **options)

    def _load_finished(self, token: int) -> bool:
        """Undo :meth:`open_path`'s busy state; False if a newer open superseded this one."""
        self.stop_progress()
        QtWidgets.QApplication.restoreOverrideCursor()
        current = token == self._load_token
        if current:
            self.empty.set_loading(None)
        return current

    def _loaded(self, dc: DataCube, path: str, token: int) -> None:
        if not self._load_finished(token):
            return
        self._add_recent(path)
        self.set_datacube(dc)
        self.statusBar().showMessage(f"Opened {dc.name}", 5000)

    def _load_failed(self, tb: str, path: str, options: dict, token: int) -> None:
        if not self._load_finished(token):
            return
        last = tb.strip().splitlines()[-1]
        if NeedsSelection.__name__ in last:
            self.statusBar().showMessage(last.split(":", 1)[-1].strip(), 8000)
            self.open_flex_dialog(path)
            return
        if ScanShapeRequired.__name__ in last:
            if Path(path).suffix.lower() == ".raw":
                self.open_raw_dialog(path)
            else:
                self._ask_scan_shape(path, options)
            return
        self.statusBar().showMessage(f"Could not open {Path(path).name}", 8000)
        QtWidgets.QMessageBox.critical(self, "Open failed", f"{Path(path).name}\n\n{last}")

    def _ask_scan_shape(self, path: str, options: dict) -> None:
        text, ok = QtWidgets.QInputDialog.getText(
            self, "Scan shape", f"{Path(path).name}: scan rows × cols (e.g. 64x64)")
        if ok and text:
            try:
                rows, cols = (int(v) for v in text.lower().replace("×", "x").split("x"))
            except ValueError:
                return
            self.open_path(path, **{**options, "scan_shape": (rows, cols)})

    @property
    def progress(self) -> QtWidgets.QProgressBar:
        return self.shell.progress if self.shell is not None else self._progress_fallback

    def start_progress(self) -> None:
        """Show the status bar's busy bar (indeterminate until :meth:`set_progress`).

        Loading, virtual images and tasks share the bar: pair every call with one
        :meth:`stop_progress`; the bar hides when the last job stops."""
        self._busy += 1
        self.progress.setRange(0, 0)
        self.progress.show()

    def set_progress(self, done: int, total: int) -> None:
        self.progress.setRange(0, total)
        self.progress.setValue(done)

    def stop_progress(self) -> None:
        self._busy = max(0, self._busy - 1)
        if self._busy:
            self.progress.setRange(0, 0)  # another job is still running
        else:
            self.progress.hide()

    # ---- recent files
    def _recent(self) -> list[str]:
        v = self.settings.value("recent", [])
        return [v] if isinstance(v, str) else list(v or [])

    def _add_recent(self, path: str) -> None:
        items = [path] + [p for p in self._recent() if p != path]
        self.settings.setValue("recent", items[:MAX_RECENT])
        self._refresh_recent()

    def _refresh_recent(self) -> None:
        self.recent_menu.clear()
        for p in self._recent():
            a = self.recent_menu.addAction(p)
            a.triggered.connect(lambda *_, p=p: self.open_path(p))
        self.recent_menu.setEnabled(bool(self._recent()))
        self.empty.refresh(self._recent())

    # ================================================================== dataset
    def set_datacube(self, dc: DataCube) -> None:
        """Show a new dataset (also used by plugins that produce one)."""
        self.datacube = dc
        self.stack.setCurrentWidget(self.splitter)
        self.window().setWindowTitle(f"ptydy — {dc.name}")
        self.detector.live = self.scan_selector.live = dc.nbytes < LIVE_LIMIT_BYTES
        self.detector.set_image_shape(dc.det_shape, reset=True)
        self.scan_selector.set_image_shape(dc.scan_shape, reset=True)
        self._update_dataset_actions()
        self.dataset_info.refresh()
        self.update_diffraction(reset=True)
        self.update_virtual_image(reset=True)
        self.signal_datacube_changed.emit()

    def close_datacube(self) -> None:
        """Forget the dataset (and its memory) and go back to the empty page."""
        if self.datacube is None:
            return
        name = self.datacube.name
        self.datacube = None
        self._vi_token += 1  # results still on their way are dropped
        self._dp_token += 1
        self._vi_pending = None
        self._virtual_from_plugin = False
        for pane in self.panes.values():
            pane.clear()
        if self.result_source == "Plugin":
            self.result_source = RESULT_SOURCES[0]
        self._plugin_source_enabled(False)
        self._sync_controls()
        self.stack.setCurrentWidget(self.empty)
        self.window().setWindowTitle("ptydy")
        self._update_dataset_actions()
        self.dataset_info.refresh()
        self.signal_datacube_changed.emit()
        self.statusBar().showMessage(f"Closed {name}", 5000)

    def close_all(self) -> None:
        self.close_datacube()

    def set_calibration_changed(self) -> None:
        """Call after editing ``datacube.calibration`` (redraws scale bars, notifies)."""
        if self.datacube is None:
            return
        cal = self.datacube.calibration
        self.diffraction_pane.set_image(self.diffraction_pane.raw,
                                        pixel_size=cal.get_Q_pixel_size(),
                                        units=cal.get_Q_pixel_units())
        if not self._virtual_from_plugin:  # a task's image keeps its own pixel size
            self.virtual_pane.set_image(self.virtual_pane.raw,
                                        pixel_size=cal.get_R_pixel_size(),
                                        units=cal.get_R_pixel_units())
        self.update_result()
        self.dataset_info.refresh()
        self.calibration_changed.emit()

    def open_calibration(self) -> None:
        from .dialogs.calibration import CalibrationDialog

        if self.datacube is None:
            QtWidgets.QMessageBox.information(self, "Calibration", "Open a dataset first.")
            return
        dialog = CalibrationDialog(self.datacube, self.get_diffraction_detector(), parent=self)
        if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted:
            dialog.apply()
            self.set_calibration_changed()

    # ================================================================== detectors
    def set_detector_shape(self, shape: DetectorShape | str) -> None:
        if isinstance(shape, str):
            shape = DetectorShape(shape)
        self.detector.set_shape(shape)
        self._sync_controls()

    def set_detector_mode(self, mode: DetectorMode) -> None:
        self.detector.mode = mode
        if mode.is_com:
            self.virtual_pane.set_scaling(Scaling.LINEAR)
        self._sync_controls()
        self.update_virtual_image()

    def set_scan_shape(self, shape: DetectorShape) -> None:
        self.scan_selector.set_shape(shape)
        self._sync_controls()

    def set_scan_mode(self, mode: DetectorMode) -> None:
        self.scan_selector.mode = mode
        self._sync_controls()
        self.update_diffraction()

    def nudge_detector(self, drow: int, dcol: int) -> None:
        if self.datacube is not None:
            self.detector.nudge(drow, dcol)

    def nudge_scan(self, drow: int, dcol: int) -> None:
        if self.datacube is not None:
            self.scan_selector.nudge(drow, dcol)

    # ================================================================== computation
    def update_virtual_image(self, reset: bool = False) -> None:
        """Recompute the virtual image in the background (newest request wins)."""
        if self.datacube is None:
            return
        if self._vi_busy:
            self._vi_pending = bool(self._vi_pending) or reset
            return
        dc = self.datacube
        info = self.detector.info()
        self.virtual_pane.info.setText(det.describe(info))
        cal = dc.calibration
        self._vi_token += 1
        token = self._vi_token
        self._vi_busy = True
        shows_progress = info["shape"] is not DetectorShape.POINT  # a point is instant
        if shows_progress:
            self.start_progress()
        run_async(det.virtual_image, dc.data, info, qr_rotation=cal.get_QR_rotation(),
                  qr_flip=cal.get_QR_flip(),
                  on_done=lambda img: self._virtual_done(img, token, reset, dc,
                                                         shows_progress),
                  on_error=lambda tb: self._virtual_failed(tb, shows_progress),
                  on_progress=self.set_progress if shows_progress else None)

    def _virtual_done(self, img: np.ndarray, token: int, reset: bool, dc: DataCube,
                      shows_progress: bool) -> None:
        self._vi_busy = False
        if shows_progress:
            self.stop_progress()
        if dc is self.datacube and token == self._vi_token:
            cal = dc.calibration
            self._virtual_from_plugin = False
            self.virtual_pane.set_image(img, reset=reset, pixel_size=cal.get_R_pixel_size(),
                                        units=cal.get_R_pixel_units(), title="Virtual image")
            self.virtual_image_changed.emit()
            self.update_result(reset=reset)
        if self._vi_pending is not None:
            pending, self._vi_pending = self._vi_pending, None
            self.update_virtual_image(reset=pending)

    def _virtual_failed(self, tb: str, shows_progress: bool) -> None:
        self._vi_busy = False
        self._vi_pending = None
        if shows_progress:
            self.stop_progress()
        self.statusBar().showMessage("Virtual image failed: " + tb.strip().splitlines()[-1],
                                     8000)
        print(tb)

    def update_diffraction(self, reset: bool = False) -> None:
        if self.datacube is None:
            return
        dc = self.datacube
        info = self.scan_selector.info()
        cal = dc.calibration
        self._dp_token += 1
        token = self._dp_token

        def show(dp):
            if dc is self.datacube and token == self._dp_token:
                self.diffraction_pane.set_image(dp, reset=reset,
                                                pixel_size=cal.get_Q_pixel_size(),
                                                units=cal.get_Q_pixel_units())
                self.diffraction_pane.info.setText(det.describe(info).split(", ", 1)[-1])
                self.diffraction_changed.emit()
                if self.result_source == "EWPC":
                    self.update_result()

        if info["shape"] is DetectorShape.POINT:
            show(det.virtual_diffraction(dc.data, info))
        else:
            run_async(det.virtual_diffraction, dc.data, info, on_done=show,
                      on_error=lambda tb: print(tb))

    def set_result_source(self, source: str) -> None:
        self.result_source = source
        self._sync_controls()
        self.update_result(reset=True)

    def update_result(self, reset: bool = False) -> None:
        """Recompute the result pane (only while it is on screen)."""
        if self.datacube is None or self.result_source == "Plugin" or not self.result_visible:
            return
        cal = self.datacube.calibration
        if self.result_source == "EWPC":
            dp = self.diffraction_pane.raw
            if dp is None:
                return
            n = dp.shape[1]
            self.result_pane.set_image(ewpc(dp), reset=reset, title="EWPC",
                                       pixel_size=1.0 / (cal.get_Q_pixel_size() * n),
                                       units=_inverse(cal.get_Q_pixel_units()))
            return
        vi = self.virtual_pane.raw
        if vi is None:
            return
        complex_out = self.result_source.endswith("(complex)")
        pane = self.virtual_pane  # its own calibration (a task's image may differ from R)
        self.result_pane.set_image(image_fft(vi, complex_output=complex_out), reset=reset,
                                   title=self.result_source,
                                   pixel_size=1.0 / (pane.pixel_size * vi.shape[1]),
                                   units=_inverse(pane.units))

    # ================================================================== plugin host API
    def get_diffraction_detector(self) -> det.DetectorInfo:
        """The virtual detector on the diffraction plane (array coordinates)."""
        return self.detector.info()

    def get_virtual_image_detector(self) -> det.DetectorInfo:
        """The scan-position selection on the virtual image."""
        return self.scan_selector.info()

    def set_virtual_image(self, image, reset: bool = False, pixel_size=None, pixel_units=None,
                          title: str | None = None,
                          rect: tuple[float, float, float, float] | None = None,
                          transform=None) -> None:
        """Show a task's image in the virtual-image pane (until the next virtual image).

        ``pixel_size`` / ``pixel_units`` calibrate the image's own pixels. An image whose
        pixels are not the scan positions is placed over the scan grid, in scan pixels
        (scan pixel ``(row, col)`` spans ``x ∈ [col, col+1]``, ``y ∈ [row, row+1]``):
        ``rect`` = ``(x, y, w, h)``, or ``transform``, a 2 × 3 affine map
        ``(x, y) = M @ (col, row, 1)`` from image pixels to scan pixels. The scan
        selector then still picks the patterns under it and the scale bar follows the
        image's pixel size. Neither: one image pixel per scan position."""
        self._virtual_from_plugin = True
        self.virtual_pane.set_image(image, reset=reset, pixel_size=pixel_size,
                                    units=pixel_units, title=title or "Virtual image",
                                    rect=rect, transform=transform)
        self.virtual_pane.info.setText("")
        self.virtual_image_changed.emit()
        self.update_result(reset=reset)  # FFT of the new image (unless a plugin owns it)

    def set_diffraction_image(self, image, reset: bool = False, pixel_size=None,
                              pixel_units=None) -> None:
        self.diffraction_pane.set_image(image, reset=reset, pixel_size=pixel_size,
                                        units=pixel_units)

    def set_result_image(self, image, reset: bool = False, pixel_size=1.0, pixel_units="",
                         title: str = "") -> None:
        """Show a plugin's image in the result pane (it opens the pane; the image stays
        until the user picks another source)."""
        self.result_source = "Plugin"
        self._plugin_source_enabled(True)
        self._sync_controls()
        if not self.result_visible:
            self.set_result_visible(True)
        self.result_pane.set_image(image, reset=reset, pixel_size=pixel_size,
                                   units=pixel_units or "pixels", title=title or "Result")

    def set_result_scaling(self, mode: Scaling) -> None:
        self.result_pane.set_scaling(mode)

    def add_ribbon_group(self, key: str, group: QtWidgets.QWidget | str) -> RibbonGroup:
        """Add a group of controls to the viewer's ribbon (for task plugins)."""
        return self.ribbon.add_group(key, group)

    def add_app(self, app: PipelineApp) -> None:
        """Add a pipeline app to the rail (e.g. a task's advanced workspace)."""
        if self.shell is not None:
            self.shell.add_app(app)

    def show_app(self, app_id: str) -> None:
        if self.shell is not None:
            self.shell.show_app(app_id)

    def plugin_settings(self, plugin_id: str) -> QtCore.QSettings:
        """The app settings; plugins keep their keys under ``<plugin_id>/``."""
        return self.settings

    # ================================================================== export
    def export_dialog(self, key: str, fmt: str) -> None:
        pane = self.panes[key]
        if pane.raw is None:
            return
        ext = {"tiff": "tif", "png": "png"}[fmt]
        stem = Path(self.datacube.name).stem if self.datacube else "image"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export", os.path.join(self.settings.value("last_dir", ""),
                                         f"{stem}_{key}.{ext}"), f"*.{ext}")
        if path:
            self.export_image(key, path, fmt)

    def export_image(self, key: str, path: str, fmt: str) -> None:
        from .export import save_png, save_tiff

        pane = self.panes[key]
        if fmt == "tiff":
            save_tiff(path, pane.raw, pane.pixel_size, pane.units)
        else:
            save_png(path, pane.displayed())
        self.statusBar().showMessage(f"Saved {path}", 5000)

    def copy_image(self, key: str) -> None:
        from .export import to_qimage

        img = self.panes[key].displayed()
        if img is not None:
            QtWidgets.QApplication.clipboard().setImage(to_qimage(img))
            self.statusBar().showMessage("Copied to clipboard", 3000)

    # ================================================================== misc
    def restyle(self) -> None:
        for pane in self.panes.values():
            pane.restyle()
        self.detector.set_color(theme.current().accent)


def _file_size_text(path: str) -> str:
    """`` (1.1 GB)`` for the status line, or ``""`` if the size is unknown."""
    try:
        size = Path(path).stat().st_size
    except OSError:
        return ""
    return f" ({size / 1e9:.1f} GB)" if size >= 1e8 else ""


def _inverse(units: str) -> str:
    if units == "pixels":
        return "pixels"
    if units.endswith("^-1"):
        return units[:-3]
    if units == "mrad":
        return "mrad^-1"
    return f"{units}^-1"
