"""Data viewer: the 4D-STEM browser pipeline app.

Before a dataset is open the page is a single blank panel with the drop hint. With a
dataset it shows the diffraction pane on the left and the virtual image on the right; the
result pane (FFT, EWPC or a plugin's output) is hidden until asked for and then splits the
virtual-image column. Each pane carries its own controls (detector shape and response,
scan selector, result source, colour, scaling, levels); the ribbon holds the rest (open,
close, info, calibration, view toggles, and the groups that plugins add).

Several datasets stay open (one tab each, :class:`OpenDataset`); switching saves what is
on screen for the one left (selectors, the panes' images, display and zoom, a plugin's
images) and puts back the other's, so nothing is recomputed (:meth:`DataViewer.save_view`,
:meth:`DataViewer.restore_view`). Work finishing for a dataset in the background (a
virtual image, a plugin's image) goes to its saved view. Plugins see the dataset on screen
(``datacube``, ``signal_datacube_changed`` on open, switch and close) and
``dataset_closed`` when one is closed.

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
import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from ..core import detectors as det
from ..core.datacube import DataCube
from ..core.detectors import DetectorMode, DetectorShape
from ..core.imaging import Scaling, ewpc, image_fft
from ..core.units import electron_wavelength, fft_kspace, length_scale
from ..io import (
    ExportOptions,
    NeedsSelection,
    ScanShapeRequired,
    file_filter,
    open_datacube,
    save_datacube,
    store_path,
)
from ..io.base import available_memory, is_memmap
from . import theme
from .apps import PipelineApp
from .dataset_info import DatasetInfo, summary
from .open_items import OpenItems, path_key
from .widgets import clear_layout
from .widgets.doc_tabs import DocumentTabs, TabItem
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
SCAN_MODES = {DetectorMode.INTEGRATING: "Sum", DetectorMode.MEAN: "Mean",
              DetectorMode.MAXIMUM: "Maximum"}
RESULT_SOURCES = ("Virtual image FFT", "Virtual image FFT (complex)", "EWPC", "Plugin")
RESULT_LABELS = {"Virtual image FFT": "FFT", "Virtual image FFT (complex)": "FFT (complex)",
                 "EWPC": "EWPC", "Plugin": "Plugin"}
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
FILES_PANEL_KEY = "viewer/files_panel"
"""Whether the files panel is shown (hidden until the user shows it)."""
EXPORT_SHAPES = (("4D: scan rows × columns × detector", "4d"),
                 ("3D: scan flattened row by row × detector", "3d"))
EXPORT_LEVELS = ((0, "None (fastest; memory-mapped when opened)"), (1, "gzip 1"),
                 (4, "gzip 4"), (9, "gzip 9 (smallest, slowest)"))
EXPORT_FILTER = "HDF5 (*.hdf5 *.h5)"

KEYMAP = """\
<table cellpadding=3>
<tr><td><b>W A S D</b></td><td>move the virtual detector (diffraction pane)</td></tr>
<tr><td><b>I J K L</b></td><td>move the scan selector (virtual-image pane)</td></tr>
<tr><td><b>Shift</b> + key</td><td>move 5 pixels at a time</td></tr>
<tr><td><b>Ctrl+O</b></td><td>open a dataset</td></tr>
<tr><td><b>Ctrl+Shift+O</b></td><td>open with the flexible loader</td></tr>
<tr><td><b>Ctrl+W</b></td><td>close the dataset on screen</td></tr>
<tr><td><b>Ctrl+Tab</b>, <b>Ctrl+Shift+Tab</b></td><td>the next / previous open dataset</td></tr>
<tr><td><b>Ctrl+K</b></td><td>calibration</td></tr>
<tr><td><b>Ctrl+T</b></td><td>transform: crop, sub-sample, bin, flip, reorder axes</td></tr>
<tr><td><b>Ctrl+E</b></td><td>export the dataset (HDF5, with its calibration)</td></tr>
<tr><td><b>Ctrl+R</b></td><td>show or hide the result pane</td></tr>
<tr><td><b>Ctrl+1, 2, …</b></td><td>switch between the apps on the rail</td></tr>
</table>
"""


GENERIC_NAME = re.compile(r"^scan_x\d+_y\d+\.raw$", re.IGNORECASE)
"""EMPAD's file name, the same in every scan's folder: such datasets are named with it."""


@dataclass(eq=False)
class OpenDataset:
    """A dataset open in the viewer (one tab)."""

    datacube: DataCube
    key: str = ""
    """Unique among the open datasets: the file (and the array in it), else the object."""
    path: Path | None = None
    label: str = ""
    """Name in the tabs, unique among the open datasets (see :class:`OpenItems`)."""
    view: dict | None = None
    """What the viewer showed for it (selectors, the panes' images, zoom and display,
    plugin images), saved while another dataset is on screen; ``None`` before it was shown."""
    vi_token: int = 0
    dp_token: int = 0
    """The newest virtual image / diffraction pattern asked for on this dataset."""

    def __post_init__(self):
        dc = self.datacube
        if self.path is None:
            self.path = Path(dc.source) if dc.source else Path(dc.name or "dataset")
        self.path = Path(self.path)
        if not self.key:
            self.key = path_key(self.path) if dc.source else f"memory:{id(dc)}"
        self.label_depth = 2 if GENERIC_NAME.match(self.path.name) else 1
        self.label = self.label or "/".join(self.path.parts[-self.label_depth:])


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
        flex = QtWidgets.QPushButton("Flexible loader")
        flex.setToolTip("Pick an array in a file or a Zarr folder and map its axes")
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
        clear_layout(self.recent_box)
        for p in recent[:5]:
            b = QtWidgets.QToolButton()
            b.setObjectName("recentLink")
            b.setText(Path(p).name)
            b.setToolTip(p)
            b.setAutoRaise(True)
            b.clicked.connect(lambda *_, p=p: self.viewer.open_path(p))
            self.recent_box.addWidget(b, 0, QtCore.Qt.AlignmentFlag.AlignHCenter)
        self.recent_title.setVisible(bool(recent))

    def set_flex_menu(self, menu: QtWidgets.QMenu) -> None:
        """The *Flexible loader* button opens the loader's flyout (a file or a Zarr
        folder)."""
        self._flex_button.setMenu(menu)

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
    """The dataset on screen changed: one was opened, switched to or closed (``datacube``
    holds the one on screen, or ``None``)."""
    datasets_changed = QtCore.Signal()
    """The open datasets, their order or names, or the one on screen changed."""
    dataset_closed = QtCore.Signal(object)
    """A dataset (its :class:`DataCube`) was closed: forget what was kept for it."""
    calibration_changed = QtCore.Signal()
    virtual_image_changed = QtCore.Signal()
    diffraction_changed = QtCore.Signal()

    def __init__(self, shell: MainWindow | None = None,
                 settings: QtCore.QSettings | None = None):
        super().__init__()
        self.shell = shell
        self.settings = settings or QtCore.QSettings("ptydy", "ptydy")
        self.datacube: DataCube | None = None
        """The dataset on screen."""
        self.session: OpenItems[OpenDataset] = OpenItems()
        self.current: OpenDataset | None = None
        self.result_source = RESULT_SOURCES[0]
        self._plugin_result = False
        """The result pane's *Plugin* source is on offer (a plugin sent an image)."""
        self._vi_token = 0
        self._vi_busy = False
        self._vi_pending: bool | None = None  # None: nothing queued; else the queued reset
        self._vi_key: tuple | None = None
        """The virtual image last asked for (:func:`_request_key`): asking again is a no-op."""
        self._dp_token = 0
        self._dp_busy = False
        self._dp_pending: bool | None = None
        self._dp_key: tuple | None = None
        self._load_token = 0
        self._shown_load = 0
        """The newest open that came on screen (an older one finishing later stays behind)."""
        self._loading: dict[int, str] = {}
        """Opens in progress: token -> what the start page says."""
        self._busy = 0  # jobs showing the progress bar (see start_progress)
        self._virtual_from_plugin = False
        """The virtual-image pane shows a plugin's image (``set_virtual_image``)."""
        self.virtual_of: OpenDataset | None = None
        """The dataset whose image is in the virtual-image pane (until a new dataset's
        first image arrives, the previous one's is still drawn)."""
        self._progress_fallback = QtWidgets.QProgressBar()
        self.transform_dialog = None
        """Dataset ▸ Transform, while open (:class:`~.dialogs.transform.TransformDialog`)."""
        self.transform_busy = False
        self._transform_count = 0
        self.export_busy = False
        self._export_providers: dict[str, object] = {}
        """Plugin name -> ``provider(datacube) -> dict | None`` (:meth:`add_export_metadata`)."""
        self.export_metadata_actions: dict[str, QtGui.QAction] = {}

        self._build_panes()
        self.empty = EmptyState(self)
        self.stack = QtWidgets.QStackedWidget()
        self.stack.addWidget(self.empty)
        self.stack.addWidget(self.splitter)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.body = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.body.setChildrenCollapsible(False)
        self.body.addWidget(self.stack)
        lay.addWidget(self.body, 1)
        self._build_ribbon()
        self.empty.set_flex_menu(self.flex_menu)
        self.tabs = DocumentTabs(self.open_menu, "Open another dataset next to these")
        self.tabs.current_requested.connect(lambda k: self.switch_to(self.session.find_key(k)))
        self.tabs.close_requested.connect(lambda k: self.close_dataset(self.session.find_key(k)))
        self.tabs.moved.connect(self.session.move)
        self.tabs.hide()
        lay.insertWidget(0, self.tabs)
        self.datasets_changed.connect(self._refresh_tabs)
        from .viewer_files import DatasetFilesPanel

        self.files = DatasetFilesPanel(self)
        self.files.collapsed.connect(lambda: self.files_action.setChecked(False))
        self.files.setVisible(self.files_action.isChecked())
        self.files_action.toggled.connect(self.files.setVisible)
        self.body.insertWidget(0, self.files)
        self.body.setStretchFactor(1, 1)
        self.body.setSizes([260, 1200])
        self._build_shortcuts()
        self._refresh_recent()
        self.set_result_visible(False)
        self.signal_datacube_changed.connect(self._close_stale_transform)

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

        # the cursor readout adds |k| (Å⁻¹) and the angle (mrad) where they are known
        self.diffraction_pane.kspace = self._diffraction_kspace
        self.result_pane.kspace = self._result_kspace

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
        self._plugin_result = bool(on)
        self.result_source_buttons.set_item_enabled("Plugin", on)

    def _build_ribbon(self) -> None:
        # ---- Dataset: open, close, info, calibration
        g = self.ribbon.add_group("dataset", "Dataset")
        self.open_action = self._action("Open…", self.open_dialog, "Ctrl+O")
        self.flex_action = self._action("File (HDF5, MATLAB, NumPy, Zarr zip)…",
                                        self.open_flex_dialog, "Ctrl+Shift+O")
        self.flex_action.setToolTip("Pick an array in a file and map its axes "
                                    "(Ctrl+Shift+O)")
        self.flex_zarr_action = self._action("Zarr folder…",
                                             lambda: self.open_flex_dialog(folder=True))
        self.flex_zarr_action.setToolTip("Pick an array in a Zarr store saved as a folder "
                                         "(a file dialog cannot choose a folder)")
        self.raw_action = self._action("Open raw frames…", self.open_raw_dialog)
        self.close_action = self._action("Close", self.close_datacube, "Ctrl+W")
        self.close_all_action = self._action("Close all", self.close_all)
        menu = QtWidgets.QMenu(self)
        menu.addAction(self.open_action)
        self.flex_menu = menu.addMenu("Open with flexible loader")
        """The flexible loader's flyout: a file, or a Zarr folder."""
        self.flex_menu.setToolTipsVisible(True)
        self.flex_menu.addAction(self.flex_action)
        self.flex_menu.addAction(self.flex_zarr_action)
        menu.addAction(self.raw_action)
        self.recent_menu = menu.addMenu("Open recent")
        self.open_menu = menu
        """The loaders, recent files and load options (the ribbon's *Open* arrow, the tabs'
        and the files panel's *+*)."""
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
        self.transform_action = self._action("Transform…", self.open_transform, "Ctrl+T")
        self.transform_action.setToolTip("Crop, slice, sub-sample, bin, flip, transpose or "
                                         "reorder the axes of the dataset (Ctrl+T); the "
                                         "original can stay open next to the result")
        self.transform_button = g.add_button("", action=self.transform_action)
        self._build_export_menu()
        self.export_button = g.add_button("", action=self.export_action, menu=self.export_menu)
        self.export_button.setToolTip("Save the dataset as HDF5 with its calibration "
                                      "(Ctrl+E); the arrow has the options")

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
        self.files_action = QtGui.QAction("Files", self)
        self.files_action.setCheckable(True)
        self.files_action.setChecked(bool(self.settings.value(FILES_PANEL_KEY, False,
                                                              type=bool)))
        self.files_action.setToolTip("The files panel: the datasets open (with thumbnails), "
                                     "and a browser of their folder")
        self.files_action.toggled.connect(lambda on: self.settings.setValue(FILES_PANEL_KEY, on))
        b = g.add_button("", action=self.files_action)
        b.setObjectName("chipButton")
        self._dataset_actions = (self.close_action, self.close_all_action,
                                 self.calibration_action, self.transform_action,
                                 self.export_action)
        self._update_dataset_actions()

    def _build_export_menu(self) -> None:
        """Dataset ▸ Export: the action (asks for the file) and its options, kept in the
        settings; plugins add a switch each (:meth:`add_export_metadata`)."""
        self.export_action = self._action("Export…", self.export_dataset_dialog, "Ctrl+E")
        menu = self.export_menu = QtWidgets.QMenu(self)
        menu.setToolTipsVisible(True)
        menu.addAction(self.export_action)
        menu.addSeparator()
        groups = {}
        for title, key, items, default in (
                ("Shape", "export/shape", [(v, label) for label, v in EXPORT_SHAPES], "4d"),
                ("Compression", "export/compression", EXPORT_LEVELS, 0)):
            sub = menu.addMenu(title)
            group = groups[key] = QtGui.QActionGroup(self)
            current = self.settings.value(key, default)
            for value, label in items:
                a = sub.addAction(label)
                a.setCheckable(True)
                a.setData(value)
                group.addAction(a)
                a.setChecked(str(value) == str(current))
            group.triggered.connect(lambda a, k=key: self.settings.setValue(k, a.data()))
        self.export_shape_group = groups["export/shape"]
        self.export_compression_group = groups["export/compression"]
        self.export_key_action = menu.addAction("")
        self.export_key_action.triggered.connect(lambda *_: self.ask_export_key())
        self.export_key_action.setToolTip("Path of the data in the file (PtyRAD's "
                                          "meas_params key)")
        self._show_export_key()
        menu.addSeparator()

    def export_options(self) -> ExportOptions:
        """The options set in the Export menu."""
        try:
            key = ExportOptions(key=self.settings.value("export/key", "/dataset")) \
                .normalized_key()
        except ValueError:
            key = ExportOptions.key
        return ExportOptions(key=key,
                             flatten_scan=self.settings.value("export/shape", "4d") == "3d",
                             compression=int(self.settings.value("export/compression", 0)))

    def ask_export_key(self) -> None:
        text, ok = QtWidgets.QInputDialog.getText(
            self, "Dataset key", "Path of the data in the HDF5 file:",
            text=self.export_options().key)
        if ok:
            self.set_export_key(text)

    def set_export_key(self, key: str) -> None:
        try:
            key = ExportOptions(key=key).normalized_key()
        except ValueError as e:
            QtWidgets.QMessageBox.warning(self, "Dataset key", str(e))
            return
        self.settings.setValue("export/key", key)
        self._show_export_key()

    def _show_export_key(self) -> None:
        self.export_key_action.setText(f"Dataset key: {self.export_options().key}…")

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
        self.cycle_action = self._action("Next dataset", lambda: self.cycle_dataset(1),
                                         "Ctrl+Tab")
        self.cycle_back_action = self._action("Previous dataset",
                                              lambda: self.cycle_dataset(-1), "Ctrl+Shift+Tab")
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
        self.info_button.setEnabled(self.datacube is not None)
        if self.export_busy:  # one export at a time
            self.export_action.setEnabled(False)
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

    def open_flex_dialog(self, path: str | None = None, folder: bool = False) -> None:
        """The flexible loader on ``path``; without one, ask for a file or (``folder``) a
        Zarr folder. A file picked inside a Zarr folder (its ``zarr.json``, ...) opens the
        folder."""
        if path is None:
            last = self.settings.value("last_dir", "")
            if folder:
                path = QtWidgets.QFileDialog.getExistingDirectory(
                    self, "Open a Zarr folder with the flexible loader", last)
            else:
                path, _ = QtWidgets.QFileDialog.getOpenFileName(
                    self, "Open with the flexible loader", last,
                    "HDF5 / MATLAB / Zarr / NumPy (*.h5 *.hdf5 *.emd *.mat *.py4dstem *.zip "
                    "*.npy *.npz zarr.json .zgroup .zarray);;All files (*)")
            if not path:
                return
        self._run_flex_dialog(str(store_path(path)))

    def _run_flex_dialog(self, path: str) -> None:
        from .dialogs.flexloader import FlexLoaderDialog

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
        """Open each of ``paths`` next to the datasets open already."""
        for p in paths:
            self.open_path(str(p))

    @staticmethod
    def dataset_key(path, dataset: str | None = None) -> str:
        """The key of the file ``path`` (and of the array ``dataset`` in it) among the open
        datasets."""
        key = path_key(Path(path))
        return f"{key}::{dataset}" if dataset else key

    def find_dataset(self, path, dataset: str | None = None) -> OpenDataset | None:
        return self.session.find_key(self.dataset_key(path, dataset))

    def open_path(self, path: str, **options) -> None:
        """Open a dataset in a new tab (in the background; it comes on screen when read).
        A file open already comes on screen instead, unless ``options`` say how to read
        it (the loader dialogs), which reads it again in place of the open one."""
        path = str(store_path(path))  # a file inside a Zarr folder opens the folder
        self.settings.setValue("last_dir", str(Path(path).parent))
        key = self.dataset_key(path, options.get("dataset"))
        if not options and self.session.find_key(key) is not None:
            self.switch_to(self.session.find_key(key))
            self.statusBar().showMessage(f"{Path(path).name} is open already", 4000)
            return
        options.setdefault("in_memory", self._memory_option())
        options.setdefault("bin_detector", int(self.settings.value("load/bin", 1)))
        name = Path(path).name
        size = _file_size_text(path)
        self.statusBar().showMessage(f"Opening {name}{size}…")
        self._load_token += 1
        token = self._load_token
        self.start_progress()
        self._loading[token] = f"Opening {name}{size}…"
        self.empty.set_loading(self._loading[token])
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.BusyCursor)

        def progress(done: int, total: int) -> None:
            if token == max(self._loading, default=0):
                self.set_progress(done, total)
                self.empty.set_loading_progress(done, total)

        run_async(open_datacube, path,
                  on_done=lambda dc: self._loaded(dc, path, token, key),
                  on_error=lambda tb: self._load_failed(tb, path, options, token),
                  on_progress=progress, **options)

    def _load_finished(self, token: int) -> None:
        """Undo :meth:`open_path`'s busy state for one open."""
        self.stop_progress()
        QtWidgets.QApplication.restoreOverrideCursor()
        self._loading.pop(token, None)
        self.empty.set_loading(self._loading[max(self._loading)] if self._loading else None)

    def _loaded(self, dc: DataCube, path: str, token: int, key: str = "") -> None:
        self._load_finished(token)
        self._add_recent(path)
        if token > self._shown_load:  # the newest asked for (so far) comes on screen
            self._shown_load = token
            self.set_datacube(dc, key=key, path=path)
            self.statusBar().showMessage(f"Opened {dc.name}", 5000)
        else:
            self._add_dataset(OpenDataset(dc, key=key, path=Path(path)))
            self.datasets_changed.emit()
            self.statusBar().showMessage(f"Opened {dc.name} (in a tab)", 5000)

    def _load_failed(self, tb: str, path: str, options: dict, token: int) -> None:
        self._load_finished(token)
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

        Loading, virtual images and plugins share the bar: pair every call with one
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
        """The recent files that still exist (the others are dropped from the list)."""
        v = self.settings.value("recent", [])
        items = [v] if isinstance(v, str) else list(v or [])
        there = [p for p in items if Path(p).exists()]
        if len(there) != len(items):
            self.settings.setValue("recent", there)
        return there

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
    @property
    def open_datasets(self) -> list[OpenDataset]:
        return list(self.session.items)

    def set_datacube(self, dc: DataCube, key: str = "", path=None) -> None:
        """Show a dataset in a new tab (also used by plugins that produce one); one open
        already comes on screen. A different dataset under the same ``key`` (the same file
        read again) takes the tab of the old one, which is closed."""
        entry = next((d for d in self.session if d.datacube is dc), None)
        if entry is None:
            entry = self._add_dataset(OpenDataset(dc, key=key,
                                                  path=Path(path) if path else None))
        self._show(entry)

    def _add_dataset(self, entry: OpenDataset) -> OpenDataset:
        old = self.session.find_key(entry.key)
        if old is None:
            return self.session.add(entry)
        return self._replace_dataset(old, entry)

    def _replace_dataset(self, old: OpenDataset, entry: OpenDataset) -> OpenDataset:
        """``entry`` takes the tab of ``old``, which is closed."""
        items = self.session.items
        items[items.index(old)] = entry
        self.session.labels()
        old.view = None
        if old is self.current:
            self.current = None  # nothing to save: the tab now holds the new data
        self.dataset_closed.emit(old.datacube)
        return entry

    def switch_to(self, entry: OpenDataset | DataCube) -> None:
        """Show another open dataset as it was left (nothing is recomputed)."""
        if isinstance(entry, DataCube):
            entry = next((d for d in self.session if d.datacube is entry), None)
        if entry is None or entry not in self.session.items or entry is self.current:
            return
        self._show(entry)

    def cycle_dataset(self, step: int = 1) -> None:
        """The next (``step`` = 1) or previous (-1) open dataset."""
        if self.current is not None and len(self.session) > 1:
            self._show(self.session.step(self.current, step))

    def _show(self, entry: OpenDataset) -> None:
        prev = self.current
        if prev is not None and prev is not entry and prev in self.session.items:
            prev.view = self.save_view()
            if self._vi_pending is not None:  # a request queued on prev: redo it there
                prev.view["virtual_stale"] = True
        self._vi_pending = None
        self._vi_key = self._dp_key = None
        self.current = entry
        dc = self.datacube = entry.datacube
        self.stack.setCurrentWidget(self.splitter)
        self.window().setWindowTitle(f"ptydy — {dc.name}")
        self.detector.live = self.scan_selector.live = dc.nbytes < LIVE_LIMIT_BYTES
        if entry.view is None:
            self._show_new()
        else:
            self.restore_view(entry.view)
        self._update_dataset_actions()
        self.dataset_info.refresh()
        self.datasets_changed.emit()
        self.signal_datacube_changed.emit()

    def _show_new(self) -> None:
        """First look at the dataset on screen: point detector and scan point in the
        middle, its virtual image and pattern (the panes keep their display choices)."""
        dc = self.datacube
        self._virtual_from_plugin = False
        if self.result_source == "Plugin":
            self.result_source = RESULT_SOURCES[0]
        self._plugin_source_enabled(False)
        for sel, shape in ((self.detector, dc.det_shape), (self.scan_selector, dc.scan_shape)):
            sel.blockSignals(True)  # the images are asked for below, once
            try:
                sel.set_image_shape(shape, reset=True)
                if sel is self.detector and sel.shape is not DetectorShape.POINT:
                    sel.set_shape(DetectorShape.POINT)  # a stale circle reads as the BF disk
            finally:
                sel.blockSignals(False)
        self._sync_controls()
        self.update_diffraction(reset=True)
        self.update_virtual_image(reset=True)

    def save_view(self) -> dict:
        """What is on screen for the dataset on screen (see :meth:`restore_view`)."""
        def pane(p: ImagePane) -> dict:
            return {"raw": p.raw, "pixel_size": p.pixel_size, "units": p.units,
                    "title": p.title.text(), "transform": p.transform,
                    "display": p.display_state(), "info": p.info.text(),
                    "range": p.vb.viewRange() if p.raw is not None else None}

        return {"detector": self.detector.info(), "scan": self.scan_selector.info(),
                "panes": {k: pane(p) for k, p in self.panes.items()},
                "virtual_from_plugin": self._virtual_from_plugin,
                "result_source": self.result_source, "plugin_result": self._plugin_result,
                "virtual_stale": False, "open_result": False}

    def restore_view(self, view: dict) -> None:
        """Put back a :meth:`save_view` of the dataset on screen: the selectors without
        asking for new images, the panes' images, display and zoom."""
        dc = self.datacube
        for sel, key, shape in ((self.detector, "detector", dc.det_shape),
                                (self.scan_selector, "scan", dc.scan_shape)):
            info = view[key]
            sel.blockSignals(True)
            try:
                sel.image_shape = (int(shape[0]), int(shape[1]))
                sel.mode = info["mode"]
                sel.set_geometry(info)
            finally:
                sel.blockSignals(False)
        self._virtual_from_plugin = view["virtual_from_plugin"]
        self.result_source = view["result_source"]
        self._plugin_source_enabled(view["plugin_result"])
        self._sync_controls()
        for key in ("diffraction", "virtual"):
            self._restore_pane(self.panes[key], view["panes"][key])
        self.virtual_of = self.current
        if view.get("open_result") and not self.result_visible:
            self.set_result_visible(True)  # a plugin sent a result while in the background
        if self.result_source == "Plugin":
            self._restore_pane(self.result_pane, view["panes"]["result"])
        elif self.result_visible:
            saved = view["panes"]["result"]
            self.result_pane.apply_display(saved["display"])
            self.update_result(reset=saved["range"] is None)
            if saved["range"] is not None and self.result_pane.raw is not None:
                self._set_range(self.result_pane, saved["range"])
        if view.get("virtual_stale"):
            self.update_virtual_image()

    def _restore_pane(self, pane: ImagePane, saved: dict) -> None:
        pane.apply_display(saved["display"])
        if saved["raw"] is None:
            pane.clear()
            pane.title.setText(saved["title"])
            return
        pane.set_image(saved["raw"], reset=saved["range"] is None,
                       pixel_size=saved["pixel_size"], units=saved["units"],
                       title=saved["title"], transform=saved["transform"])
        if saved["range"] is not None:
            self._set_range(pane, saved["range"])
        pane.info.setText(saved["info"])

    @staticmethod
    def _set_range(pane: ImagePane, rng) -> None:
        (x0, x1), (y0, y1) = rng
        pane.vb.setRange(xRange=(x0, x1), yRange=(y0, y1), padding=0)

    def _refresh_tabs(self) -> None:
        short = self.session.short_labels()
        self.tabs.set_items(
            [TabItem(d.key, short.get(d, d.label), dataset_tooltip(d)) for d in self.session],
            self.current.key if self.current is not None else None)

    def _entry_of(self, dc: DataCube | None) -> OpenDataset | None:
        return next((d for d in self.session if d.datacube is dc), None)

    def close_datacube(self) -> None:
        """Close the dataset on screen (and free its memory); the next one comes on
        screen, or the empty page after the last."""
        if self.current is not None:
            self.close_dataset(self.current)

    def close_dataset(self, entry: OpenDataset) -> None:
        if entry not in self.session.items:
            return
        following = self.session.remove(entry)
        entry.view = None
        self.dataset_closed.emit(entry.datacube)
        name = entry.datacube.name
        if entry is not self.current:
            self.datasets_changed.emit()
            return
        self.current = None
        if following is None:
            self._show_empty()
        else:
            self._vi_token += 1  # results of the closed dataset still on their way
            self._show(following)
        self.statusBar().showMessage(f"Closed {name}", 5000)

    def close_all(self) -> None:
        if not self.session.items:
            return
        entries, self.session.items = list(self.session.items), []
        for entry in entries:
            entry.view = None
            self.dataset_closed.emit(entry.datacube)
        self.current = None
        self._show_empty()
        self.statusBar().showMessage(f"Closed {len(entries)} dataset"
                                     + ("s" if len(entries) > 1 else ""), 5000)

    def _show_empty(self) -> None:
        """No dataset left: back to the empty page."""
        self.datacube = None
        self._vi_token += 1  # results still on their way are dropped
        self._dp_token += 1
        self._vi_pending = None
        self._vi_key = self._dp_key = None
        self._virtual_from_plugin = False
        self.virtual_of = None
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
        self.datasets_changed.emit()
        self.signal_datacube_changed.emit()

    def set_calibration_changed(self) -> None:
        """Call after editing ``datacube.calibration`` (redraws scale bars, notifies)."""
        if self.datacube is None:
            return
        cal = self.datacube.calibration
        self.diffraction_pane.set_image(self.diffraction_pane.raw,
                                        pixel_size=cal.get_Q_pixel_size(),
                                        units=cal.get_Q_pixel_units())
        if not self._virtual_from_plugin:  # a plugin's image keeps its own pixel size
            self.virtual_pane.set_image(self.virtual_pane.raw,
                                        pixel_size=cal.get_R_pixel_size(),
                                        units=cal.get_R_pixel_units())
            if self.detector.mode is DetectorMode.ICOM:  # integrated in the scan frame
                self.update_virtual_image()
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

    # ================================================================== transform
    def open_transform(self) -> None:
        """Dataset ▸ Transform for the dataset on screen (a dialog next to the panes)."""
        from .dialogs.transform import TransformDialog

        if self.datacube is None:
            QtWidgets.QMessageBox.information(self, "Transform", "Open a dataset first.")
            return
        d = self.transform_dialog
        if d is not None and d.datacube is not self.datacube:
            d.close()
            d = None
        if d is None:
            d = self.transform_dialog = TransformDialog(self)
        d.show()
        d.raise_()

    def shutdown(self) -> None:
        if self.transform_dialog is not None:
            self.transform_dialog.close()

    def _close_stale_transform(self) -> None:
        d = self.transform_dialog
        if d is not None and d.datacube is not self.datacube:
            d.close()

    def apply_transform(self, t, keep_original: bool = True) -> None:
        """Transform the dataset on screen (:mod:`ptydy.core.transform`) in the background.
        The result opens in a new tab next to the original (``keep_original``) or takes
        the original's tab (closing it)."""
        from ..core.transform import apply, result_dtype

        entry = self.current
        if entry is None or self.transform_busy:
            return
        dc = entry.datacube
        nbytes = int(np.prod(t.output_shape(dc.shape))) * result_dtype(dc.data.dtype, t).itemsize
        avail = available_memory()
        if avail is not None and nbytes > 0.8 * avail:
            answer = QtWidgets.QMessageBox.question(
                self, "Transform",
                f"The result needs {nbytes / 1e9:.2f} GB and {avail / 1e9:.2f} GB of memory "
                "is available. Go on?")
            if answer != QtWidgets.QMessageBox.StandardButton.Yes:
                return
        self.transform_busy = True
        self.start_progress()
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.BusyCursor)
        self.statusBar().showMessage(f"Transforming {dc.name}…")
        run_async(apply, dc, t,
                  on_done=lambda out: self._transformed(out, entry, keep_original),
                  on_error=self._transform_failed, on_progress=self.set_progress)

    def _transform_finished(self) -> None:
        self.transform_busy = False
        self.stop_progress()
        QtWidgets.QApplication.restoreOverrideCursor()

    def _transformed(self, dc: DataCube, source: OpenDataset, keep_original: bool) -> None:
        self._transform_finished()
        if source not in self.session.items:  # closed meanwhile
            self.statusBar().showMessage("Transform dropped: its dataset was closed", 5000)
            return
        if self.transform_dialog is not None:
            self.transform_dialog.close()
        self._transform_count += 1
        key = f"transform:{self._transform_count}:{source.key}"
        if keep_original:
            dc.name = f"{source.datacube.name} · T{self._transform_count}"
            path = source.path.with_name(f"{source.path.name} · T{self._transform_count}")
            entry = OpenDataset(dc, key=key, path=path)
            entry.label_depth = source.label_depth
            self.session.add(entry)
        else:
            # a key of its own: opening the file again reads it afresh
            entry = OpenDataset(dc, key=key, path=source.path)
            entry.label_depth = source.label_depth
            self._replace_dataset(source, entry)
        self._show(entry)
        self.statusBar().showMessage(f"Transformed {source.datacube.name}"
                                     + (" (the original is still open)" if keep_original
                                        else ""), 5000)

    def _transform_failed(self, tb: str) -> None:
        self._transform_finished()
        last = tb.strip().splitlines()[-1]
        self.statusBar().showMessage("Transform failed", 8000)
        QtWidgets.QMessageBox.critical(self, "Transform failed", last)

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
        dc = self.datacube
        info = self.detector.info()
        cal = dc.calibration
        key = _request_key(dc, info, cal.get_QR_rotation(), cal.get_QR_flip())
        if key == self._vi_key and not reset and not self._virtual_from_plugin:
            return  # on screen or on its way (a drag's release, a nudge's two signals)
        if self._vi_busy:
            self._vi_pending = bool(self._vi_pending) or reset
            return
        self._vi_key = key
        self.virtual_pane.info.setText(det.describe(info))
        self._vi_token += 1
        token = self.current.vi_token = self._vi_token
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
        cal = dc.calibration
        if dc is self.datacube and token == self._vi_token:
            self._virtual_from_plugin = False
            self.virtual_of = self.current
            self.virtual_pane.set_image(img, reset=reset, pixel_size=cal.get_R_pixel_size(),
                                        units=cal.get_R_pixel_units(), title="Virtual image")
            self.virtual_image_changed.emit()
            self.update_result(reset=reset)
        else:  # its dataset went to the background meanwhile: keep it there
            entry = self._entry_of(dc)
            if entry is not None and entry.view is not None and token == entry.vi_token:
                entry.view["panes"]["virtual"].update(
                    raw=img, pixel_size=cal.get_R_pixel_size(), units=cal.get_R_pixel_units(),
                    title="Virtual image", transform=None)
                entry.view["virtual_from_plugin"] = False
        self._run_pending_virtual()

    def _run_pending_virtual(self) -> None:
        if self._vi_pending is not None:
            pending, self._vi_pending = self._vi_pending, None
            self.update_virtual_image(reset=pending)

    def _virtual_failed(self, tb: str, shows_progress: bool) -> None:
        self._vi_busy = False
        self._vi_key = None  # asking again tries again
        if shows_progress:
            self.stop_progress()
        self.statusBar().showMessage("Virtual image failed: " + tb.strip().splitlines()[-1],
                                     8000)
        print(tb)
        self._run_pending_virtual()  # e.g. the first image of a dataset switched to

    def update_diffraction(self, reset: bool = False) -> None:
        """The pattern(s) under the scan selector: a point at once, a rectangle in the
        background (newest request wins, as :meth:`update_virtual_image`)."""
        if self.datacube is None:
            return
        dc = self.datacube
        info = self.scan_selector.info()
        key = _request_key(dc, info)
        if key == self._dp_key and not reset:
            return
        if self._dp_busy and info["shape"] is not DetectorShape.POINT:
            self._dp_pending = bool(self._dp_pending) or reset
            return
        self._dp_key = key
        cal = dc.calibration
        self._dp_token += 1
        token = self.current.dp_token = self._dp_token

        def show(dp):
            text = det.describe(info).split(", ", 1)[-1]
            if dc is self.datacube and token == self._dp_token:
                self.diffraction_pane.set_image(dp, reset=reset,
                                                pixel_size=cal.get_Q_pixel_size(),
                                                units=cal.get_Q_pixel_units())
                self.diffraction_pane.info.setText(text)
                self.diffraction_changed.emit()
                if self.result_source == "EWPC":
                    self.update_result()
                return
            entry = self._entry_of(dc)  # in the background meanwhile: keep it there
            if entry is not None and entry.view is not None and token == entry.dp_token:
                entry.view["panes"]["diffraction"].update(raw=dp, info=text)

        if info["shape"] is DetectorShape.POINT:
            show(det.virtual_diffraction(dc.data, info))
            return
        self._dp_busy = True

        def done(dp):
            self._dp_busy = False
            show(dp)
            self._run_pending_diffraction()

        def failed(tb: str) -> None:
            self._dp_busy = False
            self._dp_key = None
            self.statusBar().showMessage(
                "Diffraction pattern failed: " + tb.strip().splitlines()[-1], 8000)
            print(tb)
            self._run_pending_diffraction()

        run_async(det.virtual_diffraction, dc.data, info, on_done=done, on_error=failed)

    def _run_pending_diffraction(self) -> None:
        if self._dp_pending is not None:
            pending, self._dp_pending = self._dp_pending, None
            self.update_diffraction(reset=pending)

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
            cepstrum = ewpc(dp)  # square: one step
            self.result_pane.set_image(cepstrum, reset=reset, title="EWPC",
                                       pixel_size=1.0 / (cal.get_Q_pixel_size()
                                                         * cepstrum.shape[1]),
                                       units=_inverse(cal.get_Q_pixel_units()))
            return
        vi = self.virtual_pane.raw
        if vi is None:
            return
        complex_out = self.result_source.endswith("(complex)")
        pane = self.virtual_pane  # its own calibration (a plugin's image may differ from R)
        fft = image_fft(vi, complex_output=complex_out)  # square: one k step
        self.result_pane.set_image(fft, reset=reset, title=self.result_source,
                                   pixel_size=1.0 / (pane.pixel_size * fft.shape[1]),
                                   units=_inverse(pane.units))

    def _diffraction_kspace(self):
        """The calibrated detector's k space, for the pattern on screen (a plugin's image of
        another size has none)."""
        dc, raw = self.datacube, self.diffraction_pane.raw
        if dc is None or raw is None or tuple(raw.shape[:2]) != tuple(dc.det_shape):
            return None
        return dc.calibration.q_space(dc.det_shape)

    def _result_kspace(self):
        """The k space of the virtual image's FFT (its pixel size in a length unit)."""
        dc, raw = self.datacube, self.result_pane.raw
        if dc is None or raw is None or not self.result_source.startswith("Virtual image FFT"):
            return None
        scale = length_scale(self.virtual_pane.units)
        if scale is None:
            return None
        kv = dc.calibration.voltage_kv
        return fft_kspace(raw.shape[1], self.virtual_pane.pixel_size * scale,
                          electron_wavelength(kv) if kv else None)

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
                          transform=None, datacube: DataCube | None = None) -> None:
        """Show a plugin's image in the virtual-image pane (until the next virtual image).

        ``pixel_size`` / ``pixel_units`` calibrate the image's own pixels. An image whose
        pixels are not the scan positions is placed over the scan grid, in scan pixels
        (scan pixel ``(row, col)`` spans ``x ∈ [col, col+1]``, ``y ∈ [row, row+1]``):
        ``rect`` = ``(x, y, w, h)``, or ``transform``, a 2 × 3 affine map
        ``(x, y) = M @ (col, row, 1)`` from image pixels to scan pixels. The scan
        selector then still picks the patterns under it and the scale bar follows the
        image's pixel size. Neither: one image pixel per scan position.

        ``datacube``: the dataset the image belongs to, when it may no longer be the one
        on screen (a plugin that finished after a switch); it is shown when that dataset
        comes back. Nothing happens if it was closed."""
        if datacube is not None and datacube is not self.datacube:
            saved = self._background_view(datacube)
            if saved is not None:
                saved["panes"]["virtual"].update(
                    raw=np.asarray(image), pixel_size=_or(pixel_size, 1.0),
                    units=pixel_units or "pixels", title=title or "Virtual image",
                    transform=_placement(image, rect, transform), info="",
                    **({"range": None} if reset else {}))
                saved["virtual_from_plugin"] = True
                saved["virtual_stale"] = False
            return
        self._virtual_from_plugin = True
        self.virtual_of = self.current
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
                         title: str = "", datacube: DataCube | None = None) -> None:
        """Show a plugin's image in the result pane (it opens the pane; the image stays
        until the user picks another source). ``datacube`` as in :meth:`set_virtual_image`."""
        if datacube is not None and datacube is not self.datacube:
            saved = self._background_view(datacube)
            if saved is not None:
                saved["panes"]["result"].update(
                    raw=np.asarray(image), pixel_size=float(pixel_size),
                    units=pixel_units or "pixels", title=title or "Result", transform=None,
                    **({"range": None} if reset else {}))
                saved.update(result_source="Plugin", plugin_result=True, open_result=True)
            return
        self.result_source = "Plugin"
        self._plugin_source_enabled(True)
        self._sync_controls()
        if not self.result_visible:
            self.set_result_visible(True)
        self.result_pane.set_image(image, reset=reset, pixel_size=pixel_size,
                                   units=pixel_units or "pixels", title=title or "Result")

    def _background_view(self, dc: DataCube) -> dict | None:
        """The saved view of ``dc`` (open, not on screen), for a plugin's late image."""
        entry = self._entry_of(dc)
        return None if entry is None else entry.view

    def set_result_scaling(self, mode: Scaling) -> None:
        self.result_pane.set_scaling(mode)

    def add_ribbon_group(self, key: str, group: QtWidgets.QWidget | str) -> RibbonGroup:
        """Add a group of controls to the viewer's ribbon (for plugins)."""
        return self.ribbon.add_group(key, group)

    def add_app(self, app: PipelineApp) -> None:
        """Add a pipeline app to the rail (e.g. a plugin's advanced workspace)."""
        if self.shell is not None:
            self.shell.add_app(app)

    def show_app(self, app_id: str) -> None:
        if self.shell is not None:
            self.shell.show_app(app_id)

    def plugin_settings(self, plugin_id: str) -> QtCore.QSettings:
        """The app settings; plugins keep their keys under ``<plugin_id>/``."""
        return self.settings

    def add_export_metadata(self, name: str, label: str, provider) -> QtGui.QAction:
        """Let a plugin save what it found with an exported dataset: ``provider(datacube)``
        returns a dict (nested dicts, numbers, strings, booleans, lists; ``None`` values
        are left out), written to the file's ``/ptydy/<name>`` group, or ``None`` when it
        has nothing for that dataset. A dataset read back from the file has it in
        ``datacube.metadata["export"][name]``. The Export menu gets a switch, ``label``,
        on by default."""
        a = QtGui.QAction(f"Include {label}", self)
        a.setCheckable(True)
        key = f"export/include/{name}"
        a.setChecked(self.settings.value(key, True, type=bool))
        a.toggled.connect(lambda on: self.settings.setValue(key, on))
        self.export_menu.addAction(a)
        self.export_metadata_actions[name] = a
        self._export_providers[name] = provider
        return a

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
        try:
            if fmt == "tiff":
                save_tiff(path, pane.raw, pane.pixel_size, pane.units)
            else:
                save_png(path, pane.displayed())
        except Exception as e:
            self.statusBar().showMessage("Export failed", 8000)
            QtWidgets.QMessageBox.critical(self, "Export failed", f"{Path(path).name}\n\n{e}")
            return
        self.statusBar().showMessage(f"Saved {path}", 5000)

    def export_dataset_dialog(self) -> None:
        """Dataset ▸ Export: ask where, then :meth:`export_dataset`."""
        dc = self.datacube
        if dc is None or self.export_busy:
            return
        folder = self.settings.value("export/last_dir", "") or (
            str(Path(dc.source).parent) if dc.source else self.settings.value("last_dir", ""))
        path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self, "Export dataset", os.path.join(folder, f"{export_stem(dc)}.hdf5"),
            EXPORT_FILTER)
        if not path:
            return
        path = Path(path)
        if path.suffix.lower() not in (".hdf5", ".h5"):
            path = path.with_name(path.name + ".hdf5")
            if path.exists() and QtWidgets.QMessageBox.question(
                    self, "Export", f"{path.name} exists. Replace it?") \
                    != QtWidgets.QMessageBox.StandardButton.Yes:
                return
        self.export_dataset(path)

    def export_dataset(self, path, options: ExportOptions | None = None) -> None:
        """Save the dataset on screen to ``path`` (in the background; see
        :func:`ptydy.io.save_datacube`), with what the plugins switched on in the Export
        menu add."""
        dc = self.datacube
        if dc is None or self.export_busy:
            return
        path = Path(path)
        target = path_key(path)
        if any(d.datacube.source and path_key(Path(d.datacube.source)) == target
               for d in self.session):
            QtWidgets.QMessageBox.warning(
                self, "Export", f"{path.name} is open in ptydy. Choose another file.")
            return
        options = options or self.export_options()
        extra = {}
        for name, provider in self._export_providers.items():
            if not self.export_metadata_actions[name].isChecked():
                continue
            try:
                values = provider(dc)
            except Exception:
                import traceback

                traceback.print_exc()
                self.statusBar().showMessage(f"Export: {name} metadata left out (error)", 5000)
                continue
            if values:
                extra[name] = values
        self.export_busy = True
        self._update_dataset_actions()
        self.start_progress()
        self.statusBar().showMessage(f"Exporting {dc.name} to {path.name}…")
        self.settings.setValue("export/last_dir", str(path.parent))
        run_async(save_datacube, dc, path, options, extra=extra,
                  on_done=lambda out: self._exported(out, dc),
                  on_error=lambda tb: self._export_failed(tb, path),
                  on_progress=self.set_progress)

    def _export_finished(self) -> None:
        self.export_busy = False
        self.stop_progress()
        self._update_dataset_actions()

    def _exported(self, path: Path, dc: DataCube) -> None:
        self._export_finished()
        size = Path(path).stat().st_size
        self.statusBar().showMessage(f"Exported {dc.name} to {path} ({size / 1e9:.2f} GB)",
                                     8000)

    def _export_failed(self, tb: str, path: Path) -> None:
        self._export_finished()
        last = tb.strip().splitlines()[-1]
        self.statusBar().showMessage("Export failed", 8000)
        QtWidgets.QMessageBox.critical(self, "Export failed", f"{path.name}\n\n{last}")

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
        self.tabs.restyle()
        self.files.restyle()
        self.detector.set_color(theme.current().accent)


def export_stem(dc: DataCube) -> str:
    """File name (without suffix) for exporting ``dc``: its name without the file's
    suffix, an array's path or tab tags joined with ``_`` (``scan_x128_y128.raw · T2`` ->
    ``scan_x128_y128_T2``, ``run.h5:/data/dp`` -> ``run_dp``)."""
    base, *tags = (dc.name or "").split(" · ")
    base, _, array = base.partition(":")
    parts = [Path(base).stem] if base else []
    if array.strip("/"):
        parts.append(array.strip("/").split("/")[-1])
    parts += [t.strip() for t in tags if t.strip()]
    stem = re.sub(r"[^\w.+-]+", "_", "_".join(parts)).strip("_")
    return stem or "dataset"


def _request_key(dc: DataCube, info: det.DetectorInfo, *extra) -> tuple:
    """What an image computed from ``dc`` under selection ``info`` depends on."""
    return (id(dc), info["shape"], info["mode"], tuple(sorted(info["geometry"].items())),
            *extra)


def _file_size_text(path: str) -> str:
    """`` (1.1 GB)`` for the status line, or ``""`` if the size is unknown."""
    try:
        size = Path(path).stat().st_size
    except OSError:
        return ""
    return f" ({size / 1e9:.1f} GB)" if size >= 1e8 else ""


def dataset_tooltip(d: OpenDataset) -> str:
    dc = d.datacube
    kind = "memory-mapped" if is_memmap(dc.data) else "in memory"
    return f"{d.path}\n{summary(dc)} · {kind}"


def _or(value, default):
    return default if value is None else float(value)


def _placement(image, rect, transform) -> np.ndarray | None:
    """The 2 × 3 placement :meth:`ImagePane.set_image` makes of ``rect`` / ``transform``."""
    if transform is not None:
        return np.asarray(transform, dtype=np.float64).reshape(2, 3)
    if rect is not None:
        x, y, w, h = (float(v) for v in rect)
        rows, cols = np.asarray(image).shape[:2]
        return np.array([[w / cols, 0.0, x], [0.0, h / rows, y]])
    return None


def _inverse(units: str) -> str:
    if units == "pixels":
        return "pixels"
    if units.endswith("^-1"):
        return units[:-3]
    if units == "mrad":
        return "mrad^-1"
    return f"{units}^-1"
