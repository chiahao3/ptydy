"""The ptydy main window: a 4D-STEM browser with an activity rail and task plugins.

Layout: three image panes side by side (diffraction | virtual image | result) and, on the
left, the activity rail that shows or hides the panels (Dataset, Detectors, Display, and
one per task plugin such as fast-acbf).

Data flow:

- the virtual detector on the diffraction pane -> :meth:`update_virtual_image`
  (background thread; newer requests supersede running ones)
- the scan selector on the virtual-image pane -> :meth:`update_diffraction`
- the virtual image -> the result pane (FFT / EWPC) unless a plugin owns it

Plugins talk to the window through the methods in the "plugin host API" section only
(see :mod:`ptydy.gui.plugins`).
"""

from __future__ import annotations

import os
import traceback
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from .. import __version__
from ..core import detectors as det
from ..core.datacube import DataCube
from ..core.detectors import DetectorMode, DetectorShape
from ..core.imaging import Scaling, ewpc, image_fft
from ..io import NeedsSelection, ScanShapeRequired, file_filter, open_datacube
from . import theme
from .plugins import load_plugins
from .widgets.chrome import DockTitleBar
from .widgets.image_pane import ImagePane
from .widgets.rail import ActivityRail
from .widgets.selectors import Selector
from .workers import run_async

DETECTOR_SHAPES = (DetectorShape.POINT, DetectorShape.RECTANGLE, DetectorShape.CIRCLE,
                   DetectorShape.ANNULUS)
SCAN_SHAPES = (DetectorShape.POINT, DetectorShape.RECTANGLE)
DETECTOR_MODES = (DetectorMode.INTEGRATING, DetectorMode.MAXIMUM, DetectorMode.COM,
                  DetectorMode.COM_X, DetectorMode.COM_Y, DetectorMode.ICOM)
SCAN_MODES = (DetectorMode.INTEGRATING, DetectorMode.MAXIMUM)
RESULT_SOURCES = ("Virtual image FFT", "Virtual image FFT (complex)", "EWPC", "Plugin")
AUTOSCALE_RANGES = ((0.0, 100.0), (0.1, 99.9), (0.5, 99.5), (1.0, 99.0), (2.0, 98.0),
                    (5.0, 95.0))
LIVE_LIMIT_BYTES = 512 * 2**20
"""Area detectors update while dragging when the dataset is smaller than this."""

KEYMAP = """\
<table cellpadding=3>
<tr><td><b>W A S D</b></td><td>move the virtual detector (diffraction pane)</td></tr>
<tr><td><b>I J K L</b></td><td>move the scan selector (virtual-image pane)</td></tr>
<tr><td><b>Shift</b> + key</td><td>move 5 pixels at a time</td></tr>
<tr><td><b>Ctrl+O</b></td><td>open a dataset</td></tr>
<tr><td><b>Ctrl+Shift+O</b></td><td>open with the flexible loader</td></tr>
<tr><td><b>Ctrl+K</b></td><td>calibration</td></tr>
</table>
"""


class MainWindow(QtWidgets.QMainWindow):
    signal_datacube_changed = QtCore.Signal()
    """A new dataset is loaded (``datacube`` holds it)."""
    calibration_changed = QtCore.Signal()
    virtual_image_changed = QtCore.Signal()
    diffraction_changed = QtCore.Signal()

    def __init__(self, settings: QtCore.QSettings | None = None, load_plugins_: bool = True):
        super().__init__()
        self.settings = settings or QtCore.QSettings("ptydy", "ptydy")
        theme.install(theme=theme.get(self.settings.value("theme", theme.DEFAULT)))
        self.setWindowTitle("ptydy")
        self.setAcceptDrops(True)
        self.resize(1500, 720)
        self.setDockOptions(QtWidgets.QMainWindow.DockOption.AnimatedDocks
                            | QtWidgets.QMainWindow.DockOption.AllowTabbedDocks)

        self.datacube: DataCube | None = None
        self.result_source = RESULT_SOURCES[0]
        self._vi_token = 0
        self._vi_busy = False
        self._vi_pending: bool | None = None  # None: nothing queued; else the queued reset
        self._dp_token = 0
        self.loaded_plugins: list = []
        self._panels: dict[str, QtWidgets.QDockWidget] = {}

        self._build_panes()
        self._build_status()
        self.rail = ActivityRail(self)
        self.addToolBar(QtCore.Qt.ToolBarArea.LeftToolBarArea, self.rail)
        self._build_panels()
        self._build_menus()
        if load_plugins_:
            self.loaded_plugins = load_plugins(self)
        self._restore_state()

    # ================================================================== layout
    def _build_panes(self) -> None:
        self.diffraction_pane = ImagePane("Diffraction")
        self.virtual_pane = ImagePane("Virtual image")
        self.result_pane = ImagePane("Result")
        self.panes = {"diffraction": self.diffraction_pane, "virtual": self.virtual_pane,
                      "result": self.result_pane}
        self.splitter = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        for pane in self.panes.values():
            self.splitter.addWidget(pane)
            pane.cursorMoved.connect(self._show_cursor)
        self.splitter.setChildrenCollapsible(True)
        self.setCentralWidget(self.splitter)

        accent = theme.current().accent
        self.detector = Selector(self.diffraction_pane.vb, DETECTOR_SHAPES, color=accent)
        self.detector.shape = DetectorShape.POINT
        self.detector.changed.connect(lambda: self.update_virtual_image())
        self.detector.finished.connect(lambda: self.update_virtual_image())
        self.scan_selector = Selector(self.virtual_pane.vb, SCAN_SHAPES, color="#40c0f0")
        self.scan_selector.changed.connect(lambda: self.update_diffraction())
        self.scan_selector.finished.connect(lambda: self.update_diffraction())

        self._empty_hint = QtWidgets.QLabel(
            "Drop a 4D-STEM dataset here, or File ▸ Open (Ctrl+O)", self.splitter)
        self._empty_hint.setObjectName("emptyHint")
        self._empty_hint.setAlignment(QtCore.Qt.AlignmentFlag.AlignCenter)
        self._empty_hint.setAttribute(QtCore.Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    def _build_status(self) -> None:
        sb = self.statusBar()
        self.cursor_label = QtWidgets.QLabel("")
        self.cursor_label.setObjectName("cursorReadout")
        self.detector_label = QtWidgets.QLabel("")
        self.progress = QtWidgets.QProgressBar()
        self.progress.setMaximumWidth(160)
        self.progress.setMaximumHeight(14)
        self.progress.setTextVisible(False)
        self.progress.hide()
        sb.addPermanentWidget(self.cursor_label)
        sb.addPermanentWidget(self.detector_label)
        sb.addPermanentWidget(self.progress)

    def _make_dock(self, key: str, title: str, widget: QtWidgets.QWidget,
                   area=QtCore.Qt.DockWidgetArea.LeftDockWidgetArea) -> QtWidgets.QDockWidget:
        dock = QtWidgets.QDockWidget(title, self)
        dock.setObjectName(f"dock_{key}")
        dock.setWidget(widget)
        if theme.current().styled:
            dock.setTitleBarWidget(DockTitleBar(dock))
        self.addDockWidget(area, dock)
        self._panels[key] = dock
        return dock

    def _build_panels(self) -> None:
        from .panels import DatasetPanel, DetectorPanel, DisplayPanel

        self.dataset_panel = DatasetPanel(self)
        self.detector_panel = DetectorPanel(self)
        self.display_panel = DisplayPanel(self)
        d1 = self._make_dock("dataset", "Dataset", self.dataset_panel)
        d2 = self._make_dock("detectors", "Detectors", self.detector_panel)
        d3 = self._make_dock("display", "Display", self.display_panel)
        self.tabifyDockWidget(d1, d2)
        self.tabifyDockWidget(d2, d3)
        d2.raise_()
        self.rail.add_dock("Dataset", "dataset", d1, "Dataset: file, shape, calibration")
        self.rail.add_dock("Detectors", "detector", d2, "Virtual detector and scan selector")
        self.rail.add_dock("Display", "display", d3, "Scaling and autoscale per pane")

    # ================================================================== menus
    def _build_menus(self) -> None:
        mb = self.menuBar()
        # ---- File
        m = mb.addMenu("&File")
        self._action(m, "&Open…", self.open_dialog, "Ctrl+O")
        self._action(m, "Open with &flexible loader…", self.open_flex_dialog, "Ctrl+Shift+O")
        self._action(m, "Open &raw frames…", self.open_raw_dialog)
        self.recent_menu = m.addMenu("Open &recent")
        self._refresh_recent()
        m.addSeparator()
        mem = m.addMenu("Load into &memory")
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
        binm = m.addMenu("&Bin detector on load")
        self.bin_group = QtGui.QActionGroup(self)
        for f in (1, 2, 4):
            a = binm.addAction("Off" if f == 1 else f"{f} × {f}")
            a.setCheckable(True)
            a.setData(f)
            self.bin_group.addAction(a)
            a.setChecked(f == int(self.settings.value("load/bin", 1)))
        self.bin_group.triggered.connect(lambda a: self.settings.setValue("load/bin", a.data()))
        m.addSeparator()
        exp = m.addMenu("&Export")
        for key, label in (("virtual", "Virtual image"), ("diffraction", "Diffraction"),
                           ("result", "Result")):
            sub = exp.addMenu(label)
            self._action(sub, "TIFF (raw values)…", lambda k=key: self.export_dialog(k, "tiff"))
            self._action(sub, "PNG (as displayed)…", lambda k=key: self.export_dialog(k, "png"))
            self._action(sub, "Copy to clipboard", lambda k=key: self.copy_image(k))
        m.addSeparator()
        self._action(m, "&Quit", self.close, "Ctrl+Q")

        # ---- Detector
        m = mb.addMenu("&Detector")
        m.addSection("Diffraction plane")
        self.detector_shape_group = self._radio_group(
            m, [s.value for s in DETECTOR_SHAPES], self.detector.shape.value,
            lambda text: self.set_detector_shape(DetectorShape(text)))
        m.addSection("Response")
        self.detector_mode_group = self._radio_group(
            m, [md.value for md in DETECTOR_MODES], DetectorMode.INTEGRATING.value,
            lambda text: self.set_detector_mode(DetectorMode(text)))
        m.addSection("Scan plane")
        self.scan_shape_group = self._radio_group(
            m, [s.value + " " for s in SCAN_SHAPES], DetectorShape.POINT.value + " ",
            lambda text: self.set_scan_shape(DetectorShape(text.strip())))
        m.addSection("Scan response")
        self.scan_mode_group = self._radio_group(
            m, [md.value + " " for md in SCAN_MODES], DetectorMode.INTEGRATING.value + " ",
            lambda text: self.set_scan_mode(DetectorMode(text.strip())))

        # ---- Result
        m = mb.addMenu("&Result")
        self.result_source_group = self._radio_group(m, list(RESULT_SOURCES), self.result_source,
                                                     self.set_result_source)
        self.result_source_group.actions()[-1].setEnabled(False)

        # ---- View
        m = mb.addMenu("&View")
        for key, label in (("diffraction", "Diffraction"), ("virtual", "Virtual image"),
                           ("result", "Result")):
            a = m.addAction(f"Show {label.lower()} pane")
            a.setCheckable(True)
            a.setChecked(True)
            a.toggled.connect(lambda on, k=key: self.panes[k].setVisible(on))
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

        # ---- Tasks (plugins add their menus here)
        self.tasks_menu = mb.addMenu("&Tasks")
        self._action(self.tasks_menu, "&Calibration…", self.open_calibration, "Ctrl+K")
        self.tasks_menu.addSeparator()

        # ---- Help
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

    def _radio_group(self, menu, labels, checked, on_pick) -> QtGui.QActionGroup:
        group = QtGui.QActionGroup(self)
        for text in labels:
            a = menu.addAction(text)
            a.setCheckable(True)
            a.setChecked(text == checked)
            group.addAction(a)
        group.triggered.connect(lambda a: on_pick(a.text()))
        return group

    @staticmethod
    def _check(group: QtGui.QActionGroup, text: str) -> None:
        for a in group.actions():
            if a.text().strip() == text:
                a.setChecked(True)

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

    def open_raw_dialog(self, path: str | None = None, n_frames: int | None = None) -> None:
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
        """Open the first dataset of ``paths`` (the browser shows one dataset at a time)."""
        paths = [str(p) for p in paths]
        if paths:
            self.open_path(paths[0])

    def open_path(self, path: str, **options) -> None:
        path = str(path)
        self.settings.setValue("last_dir", str(Path(path).parent))
        options.setdefault("in_memory", self._memory_option())
        options.setdefault("bin_detector", int(self.settings.value("load/bin", 1)))
        self.statusBar().showMessage(f"Opening {Path(path).name}…")
        self._start_progress()
        run_async(open_datacube, path,
                  on_done=lambda dc: self._loaded(dc, path),
                  on_error=lambda tb: self._load_failed(tb, path, options),
                  on_progress=self._set_progress, **options)

    def _loaded(self, dc: DataCube, path: str) -> None:
        self._stop_progress()
        self._add_recent(path)
        self.set_datacube(dc)
        self.statusBar().showMessage(f"Opened {dc.name}", 5000)

    def _load_failed(self, tb: str, path: str, options: dict) -> None:
        self._stop_progress()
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

    def _start_progress(self) -> None:
        self.progress.setRange(0, 0)
        self.progress.show()

    def _set_progress(self, i: int, n: int) -> None:
        self.progress.setRange(0, n)
        self.progress.setValue(i)

    def _stop_progress(self) -> None:
        self.progress.hide()

    # ---- recent files
    def _recent(self) -> list[str]:
        v = self.settings.value("recent", [])
        return [v] if isinstance(v, str) else list(v or [])

    def _add_recent(self, path: str) -> None:
        items = [path] + [p for p in self._recent() if p != path]
        self.settings.setValue("recent", items[:10])
        self._refresh_recent()

    def _refresh_recent(self) -> None:
        self.recent_menu.clear()
        for p in self._recent():
            a = self.recent_menu.addAction(p)
            a.triggered.connect(lambda *_, p=p: self.open_path(p))
        self.recent_menu.setEnabled(bool(self._recent()))

    # ---- drag and drop
    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event) -> None:
        paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
        self.open_paths(paths)

    # ================================================================== dataset
    def set_datacube(self, dc: DataCube) -> None:
        """Show a new dataset (also used by plugins that produce one)."""
        self.datacube = dc
        self._empty_hint.hide()
        self.setWindowTitle(f"ptydy — {dc.name}")
        self.detector.live = self.scan_selector.live = dc.nbytes < LIVE_LIMIT_BYTES
        self.detector.set_image_shape(dc.det_shape, reset=True)
        self.scan_selector.set_image_shape(dc.scan_shape, reset=True)
        self.dataset_panel.refresh()
        self.update_diffraction(reset=True)
        self.update_virtual_image(reset=True)
        self.signal_datacube_changed.emit()

    def set_calibration_changed(self) -> None:
        """Call after editing ``datacube.calibration`` (redraws scale bars, notifies)."""
        if self.datacube is None:
            return
        cal = self.datacube.calibration
        self.diffraction_pane.set_image(self.diffraction_pane.raw,
                                        pixel_size=cal.get_Q_pixel_size(),
                                        units=cal.get_Q_pixel_units())
        if self.result_source != "Plugin":
            self.virtual_pane.set_image(self.virtual_pane.raw,
                                        pixel_size=cal.get_R_pixel_size(),
                                        units=cal.get_R_pixel_units())
            self.update_result()
        self.dataset_panel.refresh()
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
    def set_detector_shape(self, shape: DetectorShape) -> None:
        if isinstance(shape, str):
            shape = DetectorShape(shape)
        self._check(self.detector_shape_group, shape.value)
        self.detector.set_shape(shape)
        self.detector_panel.sync()

    def set_detector_mode(self, mode: DetectorMode) -> None:
        self._check(self.detector_mode_group, mode.value)
        self.detector.mode = mode
        if mode.is_com:
            self.virtual_pane.scaling = Scaling.LINEAR
            self.display_panel.sync()
        self.detector_panel.sync()
        self.update_virtual_image()

    def set_scan_shape(self, shape: DetectorShape) -> None:
        self._check(self.scan_shape_group, shape.value)
        self.scan_selector.set_shape(shape)
        self.detector_panel.sync()

    def set_scan_mode(self, mode: DetectorMode) -> None:
        self._check(self.scan_mode_group, mode.value)
        self.scan_selector.mode = mode
        self.detector_panel.sync()
        self.update_diffraction()

    def nudge_detector(self, drow: int, dcol: int) -> None:
        if self.datacube is not None:
            self.detector.nudge(drow, dcol)

    def nudge_scan(self, drow: int, dcol: int) -> None:
        if self.datacube is not None:
            self.scan_selector.nudge(drow, dcol)

    def keyPressEvent(self, event) -> None:
        step = 5 if event.modifiers() & QtCore.Qt.KeyboardModifier.ShiftModifier else 1
        k = QtCore.Qt.Key
        moves = {k.Key_W: (self.nudge_detector, -1, 0), k.Key_S: (self.nudge_detector, 1, 0),
                 k.Key_A: (self.nudge_detector, 0, -1), k.Key_D: (self.nudge_detector, 0, 1),
                 k.Key_I: (self.nudge_scan, -1, 0), k.Key_K: (self.nudge_scan, 1, 0),
                 k.Key_J: (self.nudge_scan, 0, -1), k.Key_L: (self.nudge_scan, 0, 1)}
        if event.key() in moves:
            fn, dr, dc = moves[event.key()]
            fn(dr * step, dc * step)
            return
        super().keyPressEvent(event)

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
        self.detector_label.setText("Detector: " + det.describe(info))
        cal = dc.calibration
        self._vi_token += 1
        token = self._vi_token
        self._vi_busy = True
        if info["shape"] is not DetectorShape.POINT:
            self._start_progress()
        run_async(det.virtual_image, dc.data, info, qr_rotation=cal.get_QR_rotation(),
                  qr_flip=cal.get_QR_flip(),
                  on_done=lambda img: self._virtual_done(img, token, reset, dc),
                  on_error=self._virtual_failed, on_progress=self._set_progress)

    def _virtual_done(self, img: np.ndarray, token: int, reset: bool, dc: DataCube) -> None:
        self._vi_busy = False
        self._stop_progress()
        if dc is self.datacube and token == self._vi_token:
            cal = dc.calibration
            self.virtual_pane.set_image(img, reset=reset, pixel_size=cal.get_R_pixel_size(),
                                        units=cal.get_R_pixel_units(), title="Virtual image")
            self.virtual_image_changed.emit()
            self.update_result()
        if self._vi_pending is not None:
            pending, self._vi_pending = self._vi_pending, None
            self.update_virtual_image(reset=pending)

    def _virtual_failed(self, tb: str) -> None:
        self._vi_busy = False
        self._vi_pending = None
        self._stop_progress()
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
        self._check(self.result_source_group, source)
        self.update_result(reset=True)

    def update_result(self, reset: bool = False) -> None:
        if self.datacube is None or self.result_source == "Plugin":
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
        self.result_pane.set_image(image_fft(vi, complex_output=complex_out), reset=reset,
                                   title=self.result_source,
                                   pixel_size=1.0 / (cal.get_R_pixel_size() * vi.shape[1]),
                                   units=_inverse(cal.get_R_pixel_units()))

    # ================================================================== plugin host API
    def get_diffraction_detector(self) -> det.DetectorInfo:
        """The virtual detector on the diffraction plane (array coordinates)."""
        return self.detector.info()

    def get_virtual_image_detector(self) -> det.DetectorInfo:
        """The scan-position selection on the virtual image."""
        return self.scan_selector.info()

    def set_virtual_image(self, image, reset: bool = False, pixel_size=None, pixel_units=None,
                          title: str | None = None) -> None:
        self.virtual_pane.set_image(image, reset=reset, pixel_size=pixel_size,
                                    units=pixel_units, title=title or "Virtual image")
        self.virtual_image_changed.emit()
        self.update_result(reset=reset)  # FFT of the new image (unless a plugin owns it)

    def set_diffraction_image(self, image, reset: bool = False, pixel_size=None,
                              pixel_units=None) -> None:
        self.diffraction_pane.set_image(image, reset=reset, pixel_size=pixel_size,
                                        units=pixel_units)

    def set_result_image(self, image, reset: bool = False, pixel_size=1.0, pixel_units="",
                         title: str = "") -> None:
        """Show a plugin's image in the result pane (it stays until the user picks another
        source in the Result menu)."""
        self.result_source = "Plugin"
        plugin_action = self.result_source_group.actions()[-1]
        plugin_action.setEnabled(True)
        plugin_action.setChecked(True)
        self.result_pane.set_image(image, reset=reset, pixel_size=pixel_size,
                                   units=pixel_units or "pixels", title=title or "Result")

    def set_result_scaling(self, mode: Scaling) -> None:
        self.result_pane.set_scaling(mode)
        self.display_panel.sync()

    def add_panel(self, key: str, title: str, widget: QtWidgets.QWidget, icon: str = "dataset",
                  tip: str = "") -> QtWidgets.QDockWidget:
        """Add a dockable panel with an icon on the rail (for task plugins)."""
        dock = self._make_dock(key, title, widget)
        others = [d for k, d in self._panels.items() if k != key]
        if others:
            self.tabifyDockWidget(others[-1], dock)
        self.rail.add_dock(title, icon, dock, tip or title)
        return dock

    def show_panel(self, key: str) -> None:
        dock = self._panels[key]
        dock.show()
        dock.raise_()

    def plugin_menu(self, title: str) -> QtWidgets.QMenu:
        return self.tasks_menu.addMenu(title)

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
    def _show_cursor(self, text: str) -> None:
        self.cursor_label.setText(text)

    def set_theme(self, name: str) -> None:
        t = theme.install(theme=theme.get(name))
        self.settings.setValue("theme", t.name)
        for pane in self.panes.values():
            pane.restyle()
        self.rail.restyle()
        self.detector.set_color(t.accent)

    def show_keymap(self) -> None:
        QtWidgets.QMessageBox.information(self, "Keyboard shortcuts", KEYMAP)

    def show_about(self) -> None:
        QtWidgets.QMessageBox.about(
            self, "About ptydy",
            f"<b>ptydy {__version__}</b><br>A PtyRAD studio: 4D-STEM browser with "
            "fast-acbf reconstruction.<br><br>Plugins: "
            + (", ".join(p.display_name for p in self.loaded_plugins) or "none"))

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._empty_hint.setGeometry(self.splitter.rect())

    def _restore_state(self) -> None:
        geo = self.settings.value("window/geometry")
        if geo is not None:
            self.restoreGeometry(geo)
        state = self.settings.value("window/state")
        if state is not None:
            self.restoreState(state)
        self.rail.sync()

    def closeEvent(self, event) -> None:
        self.settings.setValue("window/geometry", self.saveGeometry())
        self.settings.setValue("window/state", self.saveState())
        for plugin in self.loaded_plugins:
            try:
                plugin.close()
            except Exception:
                traceback.print_exc()
        super().closeEvent(event)


def _inverse(units: str) -> str:
    if units == "pixels":
        return "pixels"
    if units.endswith("^-1"):
        return units[:-3]
    if units == "mrad":
        return "mrad^-1"
    return f"{units}^-1"
