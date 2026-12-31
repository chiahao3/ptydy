"""GUI tests: drive the same slots the widgets use (no modal dialogs, offscreen)."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["PTYDY_NO_PLUGINS"] = "1"

pytest.importorskip("pytestqt")
from PySide6 import QtCore  # noqa: E402

from ptydy.core import detectors as det  # noqa: E402
from ptydy.core.detectors import DetectorMode, DetectorShape  # noqa: E402
from ptydy.core.imaging import Scaling  # noqa: E402
from ptydy.gui.workers import wait_all  # noqa: E402


@pytest.fixture
def shell(qtbot, tmp_path):
    import pyqtgraph as pg

    from ptydy.gui.main_window import MainWindow

    pg.setConfigOptions(imageAxisOrder="row-major")
    settings = QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.Format.IniFormat)
    w = MainWindow(settings=settings, load_plugins_=False)
    qtbot.addWidget(w)
    w.show()
    return w


@pytest.fixture
def win(shell):
    """The data viewer app (the plugin host)."""
    return shell.viewer


def settle(qtbot, win):
    for _ in range(200):
        wait_all(10000)
        qtbot.wait(5)
        if not (win._vi_busy or win._dp_busy) and win._vi_pending is None \
                and win._dp_pending is None:
            return
    raise AssertionError("virtual image never settled")


@pytest.fixture
def loaded(win, disk, qtbot):
    dc, truth = disk
    win.set_datacube(dc)
    settle(qtbot, win)
    return win, dc, truth


def test_load_shows_point_images(loaded):
    win, dc, _ = loaded
    info = win.get_diffraction_detector()
    assert info["shape"] is DetectorShape.POINT
    r, c = info["geometry"]["row"], info["geometry"]["col"]
    np.testing.assert_array_equal(win.virtual_pane.raw, dc.data[:, :, r, c])
    s = win.get_virtual_image_detector()["geometry"]
    np.testing.assert_array_equal(win.diffraction_pane.raw, dc.data[s["row"], s["col"]])
    assert win.result_pane.isHidden() and win.result_pane.raw is None  # not computed
    assert "synthetic" in win.dataset_info.name.text()
    assert win.stack.currentWidget() is win.splitter


def test_circle_detector_matches_core(loaded, qtbot):
    win, dc, _ = loaded
    win.set_detector_shape(DetectorShape.CIRCLE)
    settle(qtbot, win)
    info = win.get_diffraction_detector()
    np.testing.assert_allclose(win.virtual_pane.raw, det.virtual_image(dc.data, info))
    assert win.detector_shape_buttons.current() is DetectorShape.CIRCLE


def test_shape_switch_keeps_centre_and_radius(loaded, qtbot):
    win, _, _ = loaded
    win.set_detector_shape(DetectorShape.CIRCLE)
    win.detector.set_geometry(det.circle(10, 12, 5))
    settle(qtbot, win)
    win.set_detector_shape(DetectorShape.ANNULUS)
    g = win.get_diffraction_detector()["geometry"]
    assert (g["row"], g["col"]) == pytest.approx((10, 12), abs=1e-6)
    assert g["R_outer"] == pytest.approx(5, abs=1e-6) and g["R_inner"] < g["R_outer"]
    settle(qtbot, win)  # the annulus' image: not after the window is gone


def test_com_mode_forces_linear_scaling(loaded, qtbot):
    win, _, _ = loaded
    win.virtual_pane.set_scaling(Scaling.LOG)
    win.set_detector_shape(DetectorShape.CIRCLE)
    win.set_detector_mode(DetectorMode.COM_X)
    settle(qtbot, win)
    assert win.virtual_pane.scaling is Scaling.LINEAR
    win.set_detector_mode(DetectorMode.COM)
    settle(qtbot, win)
    assert np.iscomplexobj(win.virtual_pane.raw)


def test_nudge_moves_selections(loaded, qtbot):
    win, dc, _ = loaded
    before = win.get_diffraction_detector()["geometry"]
    win.nudge_detector(2, -1)
    settle(qtbot, win)
    after = win.get_diffraction_detector()["geometry"]
    assert (after["row"], after["col"]) == (before["row"] + 2, before["col"] - 1)
    s0 = win.get_virtual_image_detector()["geometry"]
    win.nudge_scan(-1, 3)
    s1 = win.get_virtual_image_detector()["geometry"]
    assert (s1["row"], s1["col"]) == (s0["row"] - 1, s0["col"] + 3)
    np.testing.assert_array_equal(win.diffraction_pane.raw, dc.data[s1["row"], s1["col"]])


def _count(monkeypatch, name: str) -> list:
    """Calls of ``ptydy.core.detectors.<name>`` from now on (the viewer's computations)."""
    calls = []
    real = getattr(det, name)
    monkeypatch.setattr(det, name, lambda *a, **k: calls.append(a[1]) or real(*a, **k))
    return calls


def test_a_selection_is_computed_once(loaded, qtbot, monkeypatch):
    """A drag ends with ``finished`` on the geometry its last ``changed`` computed, and a
    nudge emits both: the same image was computed twice."""
    win, dc, _ = loaded
    vi, dp = _count(monkeypatch, "virtual_image"), _count(monkeypatch, "virtual_diffraction")
    win.nudge_detector(1, 0)
    settle(qtbot, win)
    win.nudge_scan(0, 1)
    settle(qtbot, win)
    assert len(vi) == 1 and len(dp) == 1
    win.detector.finished.emit()  # a click on the detector without a move
    win.scan_selector.finished.emit()
    settle(qtbot, win)
    assert len(vi) == 1 and len(dp) == 1
    win.set_detector_mode(DetectorMode.COM)  # another response: a new image
    settle(qtbot, win)
    assert len(vi) == 2
    win.set_virtual_image(np.ones(dc.scan_shape))  # a plugin's image is on screen:
    win.detector.finished.emit()  # a click on the detector brings back the virtual image
    settle(qtbot, win)
    assert len(vi) == 3 and win.virtual_pane.title.text() == "Virtual image"


def test_a_failed_image_runs_the_request_queued_behind_it(loaded, qtbot, monkeypatch):
    win, dc, _ = loaded
    real, calls = det.virtual_image, []

    def first_fails(*a, **k):
        calls.append(a[1])
        if len(calls) == 1:
            raise RuntimeError("disk hiccup")
        return real(*a, **k)

    monkeypatch.setattr(det, "virtual_image", first_fails)
    win.nudge_detector(1, 0)  # starts the job that fails
    win.nudge_detector(0, 1)  # queued behind it
    settle(qtbot, win)
    assert len(calls) == 2
    np.testing.assert_allclose(win.virtual_pane.raw, real(dc.data, win.detector.info()))


def test_icom_follows_the_rotation(loaded, qtbot, monkeypatch):
    win, dc, _ = loaded
    win.set_detector_shape(DetectorShape.CIRCLE)
    win.set_detector_mode(DetectorMode.ICOM)
    settle(qtbot, win)
    vi = _count(monkeypatch, "virtual_image")
    dc.calibration.set_QR_rotation(0.3)
    win.set_calibration_changed()
    settle(qtbot, win)
    assert len(vi) == 1
    np.testing.assert_allclose(
        win.virtual_pane.raw, det.virtual_image(dc.data, win.detector.info(), qr_rotation=0.3))


def test_set_image_none_clears_the_pane(loaded):
    win, _, _ = loaded
    pane = win.virtual_pane
    assert pane.image_item.image is not None
    pane.set_image(None)
    assert pane.raw is None and pane.image_item.image is None
    assert pane.stats_label.text() == "" and not pane.scale_bar.isVisible()


def test_a_failed_image_export_is_reported(loaded, tmp_path, monkeypatch):
    from PySide6 import QtWidgets

    win, _, _ = loaded
    shown = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical",
                        lambda *a, **k: shown.append(a[2]))
    for fmt in ("tiff", "png"):
        win.export_image("virtual", str(tmp_path / "missing" / f"x.{fmt}"), fmt)
    assert len(shown) == 2 and all("x." in m for m in shown)


def test_replaced_selections_are_destroyed_at_once(loaded):
    """Removed ROIs (with their handles and the handles' menus) were left to the cyclic
    garbage collector; freed at some later allocation, Qt's destructor called the Python
    itemChange of a half-collected wrapper and the app segfaulted (switching datasets with
    annulus detectors, tools/bench_viewer_tabs.py 2 runs in 3)."""
    import shiboken6

    win, _, _ = loaded
    win.set_detector_shape(DetectorShape.ANNULUS)
    old = list(win.detector._items)
    handles = [h for item in old for h in item.getHandles()]
    win.detector.set_geometry(det.annulus(10, 12, 3, 6))
    assert old and handles
    assert not any(shiboken6.isValid(i) for i in old + handles)
    assert all(shiboken6.isValid(i) for i in win.detector._items)


def test_keyboard_nudge(loaded, qtbot):
    win, _, _ = loaded
    g0 = win.get_diffraction_detector()["geometry"]
    qtbot.keyClick(win, QtCore.Qt.Key.Key_D, QtCore.Qt.KeyboardModifier.ShiftModifier)
    settle(qtbot, win)
    g1 = win.get_diffraction_detector()["geometry"]
    assert g1["col"] == g0["col"] + 5


def test_scan_rectangle_sums_patterns(loaded, qtbot):
    win, dc, _ = loaded
    win.set_scan_shape(DetectorShape.RECTANGLE)
    settle(qtbot, win)
    info = win.get_virtual_image_detector()
    rs, cs = det.clip_rectangle(info["geometry"], dc.scan_shape)
    np.testing.assert_allclose(win.diffraction_pane.raw,
                               dc.data[rs, cs].astype(np.float64).sum(axis=(0, 1)))


def test_result_sources_and_plugin_image(loaded, qtbot):
    win, _, _ = loaded
    win.set_result_visible(True)
    win.set_result_source("EWPC")
    assert win.result_pane.title.text() == "EWPC"
    win.set_result_image(np.ones((5, 5)), title="from plugin")
    assert win.result_source == "Plugin" and win.result_pane.title.text() == "from plugin"
    win.set_detector_shape(DetectorShape.CIRCLE)  # a new virtual image must not overwrite it
    settle(qtbot, win)
    assert win.result_pane.title.text() == "from plugin"
    win.set_result_source("Virtual image FFT")
    assert win.result_pane.raw.shape == (max(win.virtual_pane.raw.shape),) * 2  # one k step


def test_calibration_dialog_from_circle(loaded, qtbot):
    from ptydy.gui.dialogs.calibration import CalibrationDialog

    win, dc, _ = loaded
    win.detector.set_geometry(det.circle(15, 17, 8))
    dialog = CalibrationDialog(dc, win.get_diffraction_detector())  # not applied
    qtbot.addWidget(dialog)
    dialog.known.setValue(24.0)  # the circle radius is 24 mrad
    dialog._from_circle()
    v = dialog.values()
    assert v["Q_pixel_size"] == pytest.approx(3.0) and v["Q_pixel_units"] == "mrad"


def test_calibration_apply_updates_scale_bars(win, qtbot):
    from ptydy.gui.dialogs.calibration import CalibrationDialog
    from ptydy.testing import disk_datacube

    dc, _ = disk_datacube()
    win.set_datacube(dc)
    settle(qtbot, win)
    dialog = CalibrationDialog(dc)
    qtbot.addWidget(dialog)
    dialog.r_size.setValue(0.25)
    dialog.voltage.setValue(200)
    dialog.rotation.setValue(90)
    dialog.apply()
    win.set_calibration_changed()
    assert dc.calibration.get_R_pixel_size() == pytest.approx(0.25)
    assert dc.calibration["voltage"] == pytest.approx(200e3)
    assert dc.calibration.get_QR_rotation() == pytest.approx(np.pi / 2)
    assert win.virtual_pane.pixel_size == pytest.approx(0.25)
    assert "200 kV" in win.dataset_info.fields["Voltage"].text()


def test_calibration_dialog_keeps_what_it_does_not_change(qtbot):
    """OK without edits changes nothing: units the dialog does not list (RosettaSciIO's
    "um") stay, and values keep their precision (the spin boxes show 5 decimals)."""
    from ptydy.core.datacube import Calibration, DataCube
    from ptydy.gui.dialogs.calibration import CalibrationDialog

    cal = Calibration(R_pixel_size=1.234567e-4, R_pixel_units="um",
                      Q_pixel_size=0.0123456789, Q_pixel_units="A^-1",
                      QR_rotation=0.123456789, voltage=300e3)
    dc = DataCube(np.zeros((4, 5, 6, 6), np.float32), calibration=cal)
    before = cal.to_dict()
    dialog = CalibrationDialog(dc)
    qtbot.addWidget(dialog)
    assert dialog.r_units.currentData() == "um"
    dialog.apply()
    assert cal.to_dict() == before
    dialog = CalibrationDialog(dc)
    qtbot.addWidget(dialog)
    dialog.q_size.setValue(0.02)  # one edit: only that field changes
    dialog.apply()
    assert cal.get_Q_pixel_size() == pytest.approx(0.02)
    assert {k: v for k, v in cal.to_dict().items() if k != "Q_pixel_size"} == \
        {k: v for k, v in before.items() if k != "Q_pixel_size"}


def test_open_file_async_and_needs_selection(win, qtbot, tmp_path, monkeypatch):
    import h5py

    data = np.random.default_rng(0).random((4, 5, 8, 6)).astype(np.float32)
    ok = tmp_path / "ok.npy"
    np.save(ok, data)
    win.open_path(str(ok))
    qtbot.waitUntil(lambda: win.datacube is not None, timeout=10000)
    settle(qtbot, win)
    np.testing.assert_array_equal(win.datacube.data, data)

    amb = tmp_path / "amb.h5"
    with h5py.File(amb, "w") as f:
        f["a"], f["b"] = data, data
    opened = []
    monkeypatch.setattr(win, "open_flex_dialog", lambda path=None: opened.append(path))
    win.open_path(str(amb))
    qtbot.waitUntil(lambda: bool(opened), timeout=10000)
    assert opened == [str(amb)]


def _zarr_group(path, data):
    zarr = pytest.importorskip("zarr")
    root = zarr.open_group(str(path), mode="w")
    root.create_array("frames", data=data)
    root.create_array("other", data=data)  # two 4D arrays: needs the flexible loader
    return path


def test_flexible_loader_flyout_has_file_and_zarr_folder(win, tmp_path, monkeypatch):
    """Open ▸ Open with flexible loader is a flyout: a file (HDF5, MATLAB, NumPy, Zarr
    zip) or a Zarr folder, which a file dialog cannot pick."""
    from PySide6 import QtWidgets

    data = np.zeros((2, 3, 4, 5), np.float32)
    store = _zarr_group(tmp_path / "plain", data)  # a store without the .zarr suffix
    titles = [a.text() for a in win.flex_menu.actions()]
    assert win.flex_action in win.flex_menu.actions()
    assert win.flex_zarr_action in win.flex_menu.actions()
    assert any("Zarr folder" in t for t in titles)
    assert win.flex_menu.menuAction() in win.open_menu.actions()
    assert win.empty._flex_button.menu() is win.flex_menu
    opened = []
    monkeypatch.setattr(win, "_run_flex_dialog", lambda path: opened.append(path))
    monkeypatch.setattr(QtWidgets.QFileDialog, "getExistingDirectory",
                        staticmethod(lambda *a, **k: str(store)))
    win.flex_zarr_action.trigger()
    # a file picked inside a store (the file dialog's only way in) opens the store
    monkeypatch.setattr(QtWidgets.QFileDialog, "getOpenFileName",
                        staticmethod(lambda *a, **k: (str(store / "frames" / "zarr.json"), "")))
    win.flex_action.trigger()
    assert opened == [str(store), str(store)]


def test_flexloader_dialog_reads_a_zarr_folder(qtbot, tmp_path):
    from ptydy.gui.dialogs.flexloader import FlexLoaderDialog

    data = np.random.default_rng(3).random((2, 3, 4, 5)).astype(np.float32)
    store = _zarr_group(tmp_path / "plain", data)
    dialog = FlexLoaderDialog(str(store / "zarr.json"))
    qtbot.addWidget(dialog)
    assert dialog.filepath == str(store)
    assert dialog.dataset_path() in ("/frames", "/other")
    assert dialog.load_button.isEnabled()
    dialog.reject()


def test_dropping_a_zarr_folder_opens_it(shell, qtbot, tmp_path, monkeypatch):
    """A Zarr folder dropped on the window (with or without .zarr, or a file in it) opens
    in the data viewer; one with several 4D arrays goes to the flexible loader."""
    from PySide6 import QtCore as QC
    from PySide6 import QtGui

    zarr = pytest.importorskip("zarr")
    win = shell.viewer
    data = np.random.default_rng(4).random((2, 3, 4, 5)).astype(np.float32)
    single = tmp_path / "single"
    zarr.save_array(str(single), data)
    ambiguous = _zarr_group(tmp_path / "amb.zarr", data)

    def drop(path):
        mime = QC.QMimeData()
        mime.setUrls([QC.QUrl.fromLocalFile(str(path))])
        event = QtGui.QDropEvent(QC.QPointF(5, 5), QC.Qt.DropAction.CopyAction, mime,
                                 QC.Qt.MouseButton.LeftButton,
                                 QC.Qt.KeyboardModifier.NoModifier)
        shell.dropEvent(event)

    drop(single / "zarr.json")
    qtbot.waitUntil(lambda: win.datacube is not None, timeout=10000)
    settle(qtbot, win)
    np.testing.assert_array_equal(np.asarray(win.datacube.data), data)
    assert win.datacube.name == "single"
    assert win.find_dataset(single) is not None
    opened = []
    monkeypatch.setattr(win, "open_flex_dialog", lambda path=None: opened.append(path))
    drop(ambiguous)
    qtbot.waitUntil(lambda: bool(opened), timeout=10000)
    assert opened == [str(ambiguous)]


def test_files_panel_opens_a_zarr_folder_without_suffix(win, tmp_path):
    zarr = pytest.importorskip("zarr")
    from ptydy.gui.viewer_files import FolderBrowser

    store = tmp_path / "plain"
    zarr.save_array(str(store), np.zeros((2, 3, 4, 5), np.float32))
    (tmp_path / "sub").mkdir()
    browser = FolderBrowser()
    asked = []
    browser.open_requested.connect(asked.append)
    browser.set_root(tmp_path)
    browser._activated(browser.model.index(str(store)))
    browser._activated(browser.model.index(str(tmp_path / "sub")))  # a plain folder
    assert asked == [str(store)]


def test_opening_shows_progress_and_the_newest_open_is_on_screen(win, qtbot, tmp_path):
    from PySide6 import QtWidgets

    first, second = tmp_path / "first.npy", tmp_path / "second.npy"
    np.save(first, np.zeros((4, 5, 8, 6), np.float32))
    np.save(second, np.ones((3, 3, 8, 6), np.float32))
    win.open_path(str(first))
    win.open_path(str(second))  # before the first one is shown
    # the start page says what is being opened; the cursor shows the window is busy
    assert win.empty.loading.isVisibleTo(win.empty)
    assert "second.npy" in win.empty.loading_label.text()
    assert not win.empty.open_button.isEnabled()
    assert QtWidgets.QApplication.overrideCursor() is not None
    qtbot.waitUntil(lambda: win.datacube is not None, timeout=10000)
    settle(qtbot, win)
    wait_all(10000)
    qtbot.wait(20)
    qtbot.waitUntil(lambda: len(win.open_datasets) == 2, timeout=10000)
    assert win.datacube.name == "second.npy"  # the older one opened in a tab behind it
    assert QtWidgets.QApplication.overrideCursor() is None
    assert not win.empty.loading.isVisibleTo(win.empty) and win.empty.open_button.isEnabled()
    assert win.progress.isHidden() and win._busy == 0


def test_progress_bar_stays_while_another_job_runs(win):
    win.start_progress()  # e.g. a plugin
    win.start_progress()  # e.g. a virtual image
    win.stop_progress()
    assert not win.progress.isHidden()
    win.stop_progress()
    assert win.progress.isHidden()


def test_flexloader_dialog_maps_flattened_scan(qtbot, tmp_path):
    import h5py

    from ptydy.gui.dialogs.flexloader import FlexLoaderDialog
    from ptydy.io import open_datacube
    from ptydy.io.selection import ROLE_FLATTENED_SCAN

    data = np.random.default_rng(1).random((12, 8, 6)).astype(np.float32)
    p = tmp_path / "flat.h5"
    with h5py.File(p, "w") as f:
        f["group/frames"] = data
    dialog = FlexLoaderDialog(str(p))
    qtbot.addWidget(dialog)
    assert dialog.dataset_path() == "/group/frames"  # auto-selected
    assert dialog.role_boxes[0].currentText() == ROLE_FLATTENED_SCAN
    dialog.scan_y_boxes[0].setValue(3)
    dialog.scan_x_boxes[0].setValue(4)
    assert dialog.load_button.isEnabled()
    dialog._update_preview()
    dc = open_datacube(p, dataset=dialog.dataset_path(), selection=dialog.get_selection())
    np.testing.assert_array_equal(dc.data, data.reshape(3, 4, 8, 6))
    dialog.reject()


def test_flexloader_preview_reads_in_the_background(qtbot, tmp_path, monkeypatch):
    """The axial bright field reads every scan position (the whole file when it is
    compressed): the preview read on the GUI thread. It now reads in a worker; a preview
    for a mapping changed since is dropped."""
    import threading

    import h5py

    from ptydy.gui.dialogs import flexloader
    from ptydy.gui.workers import wait_all

    data = np.random.default_rng(2).random((4, 5, 8, 6)).astype(np.float32)
    p = tmp_path / "cube.h5"
    with h5py.File(p, "w") as f:
        f.create_dataset("cube", data=data, compression="gzip")
    threads, real = [], flexloader.load_preview_arrays
    monkeypatch.setattr(flexloader, "load_preview_arrays",
                        lambda *a: threads.append(threading.current_thread()) or real(*a))
    dialog = flexloader.FlexLoaderDialog(str(p))
    qtbot.addWidget(dialog)
    dialog._update_preview()
    assert not dialog.preview_button.isEnabled()  # one preview at a time
    qtbot.waitUntil(lambda: dialog.preview_button.isEnabled(), timeout=10000)
    assert threads and threading.main_thread() not in threads
    np.testing.assert_allclose(dialog.axial_bf_preview.getImageItem().image,
                               data[:, :, 4, 3])
    assert "scan center" in dialog.preview_status.text()
    dialog._update_preview()
    dialog.index_boxes[0].setValue(1)  # the mapping changes while it reads
    dialog.role_boxes[0].setCurrentText(flexloader.ROLE_FIXED)
    wait_all(10000)
    qtbot.wait(20)
    assert dialog.axial_bf_preview.getImageItem().image is None  # the old one dropped
    dialog.reject()


def test_recent_files_that_are_gone_are_dropped(win, tmp_path):
    kept = tmp_path / "kept.npy"
    np.save(kept, np.zeros((2, 2, 4, 4), np.float32))
    win.settings.setValue("recent", [str(tmp_path / "deleted.raw"), str(kept)])
    win._refresh_recent()
    assert [a.text() for a in win.recent_menu.actions()] == [str(kept)]
    assert win.settings.value("recent") == [str(kept)]


def test_raw_dialog_checks_layout(qtbot, tmp_path):
    from ptydy.gui.dialogs.raw import RawOptionsDialog

    p = tmp_path / "scan_x3_y2.raw"
    np.zeros((6, 10, 8), np.float32).tofile(p)  # 8x8 frames + 2-row footer
    dialog = RawOptionsDialog(str(p))
    qtbot.addWidget(dialog)
    dialog.det_rows.setValue(8)
    dialog.det_cols.setValue(8)
    dialog.gap.setValue(64)
    dialog._suggest_scan()
    assert dialog._check()
    assert dialog.options()["scan_shape"] == (2, 3)
    dialog.gap.setValue(0)
    assert not dialog._check()


def test_export_tiff_and_png(loaded, tmp_path):
    import tifffile

    win, _, _ = loaded
    win.export_image("virtual", str(tmp_path / "v.tif"), "tiff")
    np.testing.assert_allclose(tifffile.imread(tmp_path / "v.tif"), win.virtual_pane.raw,
                               rtol=1e-6)
    win.export_image("diffraction", str(tmp_path / "d.png"), "png")
    assert (tmp_path / "d.png").stat().st_size > 0


# ---------------------------------------------------------------------- shell and layout
def test_shell_menu_rail_and_empty_page(shell):
    viewer = shell.viewer
    assert [a.text().replace("&", "") for a in shell.menuBar().actions()] == \
        ["File", "View", "Help"]  # the main menu holds ptydy-wide options only
    assert list(shell.rail.actions_by_id) == ["viewer", "inspector"]
    assert shell.ribbon_stack.currentWidget() is viewer.ribbon
    assert viewer.stack.currentWidget() is viewer.empty  # one blank page before loading
    assert not viewer.close_action.isEnabled() and not viewer.calibration_action.isEnabled()


def test_ribbon_has_one_dataset_group(win):
    """Open, Close, Info, Calibration, Transform and Export are one *Dataset* group (no
    *Data*)."""
    from PySide6 import QtWidgets

    assert list(win.ribbon.groups)[:2] == ["dataset", "view"]
    group = win.ribbon.groups["dataset"]
    texts = [b.text() for b in group.findChildren(QtWidgets.QToolButton)]
    assert texts == ["Open", "Close", "Info", "Calibration", "Transform", "Export"]
    assert win.close_action.text() == "Close"
    assert win.close_button.menu() is not None  # Close all


def test_switching_apps_swaps_page_and_ribbon(shell):
    from ptydy.gui.apps import PipelineApp

    class Other(PipelineApp):
        app_id, title = "other", "Other"

    other = Other()
    shell.add_app(other)
    assert list(shell.rail.actions_by_id) == ["viewer", "inspector", "other"]
    shell.show_app("other")
    assert shell.app_stack.currentWidget() is other
    assert shell.ribbon_stack.currentWidget() is other.ribbon
    assert shell.rail.actions_by_id["other"].isChecked()
    shell.rail.actions_by_id["viewer"].trigger()
    assert shell.current_app is shell.viewer


def test_display_defaults(win):
    from ptydy.gui.widgets.image_pane import ImagePane

    assert win.diffraction_pane.scaling is Scaling.SQRT
    assert win.virtual_pane.scaling is Scaling.LINEAR
    assert all(p.cmap == "gray" for p in win.panes.values())
    assert win.result_pane.isHidden() and not win.result_action.isChecked()
    # the result pane shares the right column with the virtual image (split vertically)
    assert win.result_pane.parent() is win.right_split
    assert win.right_split.orientation() == QtCore.Qt.Orientation.Vertical
    assert all(isinstance(p, ImagePane) for p in win.panes.values())


def test_result_pane_toggle_computes_fft(loaded):
    win, _, _ = loaded
    win.result_action.trigger()
    assert win.result_visible and not win.result_pane.isHidden()
    assert win.result_pane.raw.shape == (max(win.virtual_pane.raw.shape),) * 2  # one k step
    win.result_action.trigger()
    assert win.result_pane.isHidden()


def test_plugin_result_opens_result_pane(loaded):
    win, _, _ = loaded
    win.set_result_image(np.ones((5, 5)), title="tcBF")
    assert win.result_visible and win.result_pane.title.text() == "tcBF"
    assert win.result_source_buttons.current() == "Plugin"
    assert win.result_pane.scaling is Scaling.LINEAR


def test_pane_controls(loaded):
    win, _, _ = loaded
    pane = win.diffraction_pane
    pane.scale_buttons.buttons[Scaling.LOG].click()
    assert pane.scaling is Scaling.LOG and pane.scale_buttons.current() is Scaling.LOG
    pane.set_colormap("viridis")
    assert pane.displayed().shape == pane.raw.shape + (3,)  # coloured PNG / clipboard
    pane.auto_button.setChecked(False)
    assert pane.autoscale is False
    assert "Mean" in pane.stats_label.text()
    win.controls_action.trigger()
    assert all(p.footer.isHidden() for p in win.panes.values())
    win.controls_action.trigger()
    assert not win.virtual_pane.footer.isHidden()


def test_detector_controls_in_panes(loaded, qtbot):
    win, _, _ = loaded
    win.detector_mode_buttons.buttons[DetectorMode.MAXIMUM].click()
    assert win.detector.mode is DetectorMode.MAXIMUM
    assert win.detector_mode_buttons.current() is DetectorMode.MAXIMUM
    assert not win.scan_mode_buttons.isEnabled()  # only matters for a scan rectangle
    win.scan_shape_buttons.buttons[DetectorShape.RECTANGLE].click()
    assert win.scan_selector.shape is DetectorShape.RECTANGLE
    assert win.scan_mode_buttons.isEnabled()
    settle(qtbot, win)


def test_scan_rectangle_mean_pattern(loaded, qtbot):
    """Patterns ▸ Mean: the mean of the patterns in the scan rectangle (Sum / its count)."""
    win, dc, _ = loaded
    assert DetectorMode.MEAN in win.scan_mode_buttons.buttons
    win.scan_shape_buttons.buttons[DetectorShape.RECTANGLE].click()
    settle(qtbot, win)
    win.scan_mode_buttons.buttons[DetectorMode.MEAN].click()
    assert win.scan_selector.mode is DetectorMode.MEAN
    assert win.scan_mode_buttons.current() is DetectorMode.MEAN
    settle(qtbot, win)
    info = win.get_virtual_image_detector()
    assert info.mode is DetectorMode.MEAN
    rs, cs = det.clip_rectangle(info.geometry, dc.data.shape[:2])
    np.testing.assert_allclose(win.diffraction_pane.raw,
                               dc.data[rs, cs].astype(np.float64).mean(axis=(0, 1)))


def test_close_dataset(loaded, qtbot):
    win, _, _ = loaded
    events = []
    win.signal_datacube_changed.connect(lambda: events.append(win.datacube))
    win.set_result_image(np.ones((5, 5)))
    win.set_detector_shape(DetectorShape.CIRCLE)  # a virtual image may still be running
    win.close_action.trigger()
    settle(qtbot, win)
    assert win.datacube is None and events == [None]
    assert win.stack.currentWidget() is win.empty
    assert all(p.raw is None for p in win.panes.values())  # late results were dropped
    assert win.result_source == "Virtual image FFT"
    assert not win.close_action.isEnabled()
    assert win.ribbon.status.text() == ""
    assert win.dataset_info.name.text() == "No dataset"


def test_open_after_close_and_recent_on_empty_page(win, qtbot, tmp_path):
    data = np.random.default_rng(2).random((4, 5, 8, 6)).astype(np.float32)
    p = tmp_path / "cube.npy"
    np.save(p, data)
    win.open_path(str(p))
    qtbot.waitUntil(lambda: win.datacube is not None, timeout=10000)
    settle(qtbot, win)
    win.close_datacube()
    links = [win.empty.recent_box.itemAt(i).widget().text()
             for i in range(win.empty.recent_box.count())]
    assert links == ["cube.npy"]
    win.open_path(str(p))
    qtbot.waitUntil(lambda: win.datacube is not None, timeout=10000)
    settle(qtbot, win)
    assert win.stack.currentWidget() is win.splitter


def test_positions_are_labelled_y_x(loaded, qtbot):
    win, _, _ = loaded
    assert win.diffraction_pane.info.text().startswith("point [y, x] = [")
    pane = win.virtual_pane
    pos = pane.vb.mapViewToScene(QtCore.QPointF(5.5, 3.5))  # x = col 5, y = row 3
    pane._mouse_moved(pos)
    assert pane.readout.text().startswith("[y, x] = [3, 5]")


def test_placed_task_image_keeps_the_scan_grid(loaded, qtbot):
    """A plugin's image with another pixel size, placed over the scan grid: selections,
    scale bar and cursor stay in scan pixels; calibration changes keep it; the next
    virtual image replaces it."""
    win, dc, _ = loaded
    rows, cols = dc.scan_shape
    cal = dc.calibration
    cal.set_R_pixel_size(0.5)
    cal.set_R_pixel_units("A")
    win.set_calibration_changed()
    pane = win.virtual_pane
    img = np.random.default_rng(0).random((4 * rows + 6, 4 * cols + 6))
    rect = (-0.75, -0.75, (4 * cols + 6) / 4, (4 * rows + 6) / 4)  # 0.125 Å pixels
    win.set_virtual_image(img, reset=True, pixel_size=0.125, pixel_units="A",
                          title="plugin", rect=rect)
    br = pane.image_item.mapRectToView(pane.image_item.boundingRect())
    assert (br.x(), br.y(), br.width(), br.height()) == pytest.approx(rect)
    assert pane.view_pixel_size() == pytest.approx(0.5)  # Å per scan pixel
    assert pane.scale_bar.pixel_size == pytest.approx(0.5)
    # the cursor gives the scan position and the image value there
    # (inside an image pixel: x = 5.5 is on the boundary of two, and rounding picks one)
    pane._mouse_moved(pane.vb.mapViewToScene(QtCore.QPointF(5.6, 3.6)))
    r, c = int((3.6 + 0.75) * 4), int((5.6 + 0.75) * 4)
    assert pane.readout.text() == f"scan [y, x] = [3, 5]   {img[r, c]:.5g}"
    # the scan selector still picks scan positions
    win.scan_selector.set_geometry(det.point(3, 5))
    np.testing.assert_array_equal(win.diffraction_pane.raw, dc.data[3, 5])
    # a calibration change keeps the plugin's image and its pixel size
    cal.set_R_pixel_size(0.4)
    win.set_calibration_changed()
    assert pane.raw is img and pane.pixel_size == pytest.approx(0.125)
    assert pane.transform is not None
    # the FFT in the result pane uses the image's own pixels
    win.set_result_visible(True)
    n = img.shape[1]
    assert win.result_pane.pixel_size == pytest.approx(1 / (0.125 * n))
    # the next virtual image is on the scan grid again
    win.set_detector_shape(DetectorShape.CIRCLE)
    settle(qtbot, win)
    assert pane.transform is None and pane.raw.shape == dc.scan_shape
    br = pane.image_item.mapRectToView(pane.image_item.boundingRect())
    assert (br.x(), br.y(), br.width(), br.height()) == pytest.approx((0, 0, cols, rows))
    assert pane.pixel_size == pytest.approx(0.4)


def test_affine_placement_maps_cursor_and_scale(loaded):
    """A sheared, rotated placement (a position-corrected image in the scan frame)."""
    win, dc, _ = loaded
    pane = win.virtual_pane
    img = np.arange(40 * 50, dtype=float).reshape(40, 50)
    ang = np.radians(3.0)
    m = 0.25 * np.array([[np.cos(ang), -np.sin(ang) + 0.05], [np.sin(ang), np.cos(ang)]])
    transform = np.c_[m, [2.0, 1.0]]
    win.set_virtual_image(img, reset=True, pixel_size=0.1, pixel_units="A", transform=transform)
    assert pane.view_pixel_size() == pytest.approx(0.1 / np.sqrt(np.linalg.det(m)))
    row, col = 17, 23
    x, y = transform @ [col + 0.5, row + 0.5, 1]
    pane._mouse_moved(pane.vb.mapViewToScene(QtCore.QPointF(x, y)))
    assert pane.readout.text() == f"scan [y, x] = [{int(y)}, {int(x)}]   {img[row, col]:.5g}"
    corner = pane.image_item.mapToView(QtCore.QPointF(50, 40))
    assert (corner.x(), corner.y()) == pytest.approx(tuple(transform @ [50, 40, 1]))


def test_fft_ignores_missing_pixels():
    from ptydy.core.imaging import image_fft

    img = np.random.default_rng(0).random((32, 32))
    holed = img.copy()
    holed[:3] = np.nan
    out = image_fft(holed)
    assert np.isfinite(out).all()


def test_footer_rows_need_no_dropdowns(win):
    """Detector, response, scan, patterns, result source and scaling are button rows."""
    from ptydy.gui.widgets.image_pane import Segmented

    for seg in (win.detector_shape_buttons, win.detector_mode_buttons,
                win.scan_shape_buttons, win.scan_mode_buttons, win.result_source_buttons,
                win.diffraction_pane.scale_buttons):
        assert isinstance(seg, Segmented)
    assert len(win.detector_mode_buttons.buttons) == 6
    assert not win.result_source_buttons.buttons["Plugin"].isEnabled()


@pytest.fixture
def pane(qtbot):
    import pyqtgraph as pg

    from ptydy.gui.widgets.image_pane import COLORMAPS, CYCLIC, ImagePane

    pg.setConfigOptions(imageAxisOrder="row-major")
    p = ImagePane("test", colormaps=(*COLORMAPS, CYCLIC))
    qtbot.addWidget(p)
    p.resize(500, 500)
    p.show()
    return p


def test_pane_footer_and_width_do_not_jump(pane, qtbot):
    rng = np.random.default_rng(0)
    pane.set_image(rng.random((32, 32)), reset=True)
    qtbot.wait(10)
    height, readout = pane.footer.height(), pane.readout.width()
    pane.set_image(rng.random((32, 32)) * np.exp(1j * rng.random((32, 32))), reset=True)
    qtbot.wait(10)
    assert not pane.hist.isVisible()
    assert pane.footer.height() == height  # the hidden histogram keeps its space
    pane.readout.setText("[y, x] = [1234, 1234]   1.234e-05∠-179°")
    assert pane.readout.width() == readout


def test_cyclic_colormap_wraps_phase(pane):
    from ptydy.gui.widgets.image_pane import CYCLIC

    chi = np.linspace(-10, 10, 64).reshape(8, 8)
    pane.set_image(chi, reset=True)
    pane.set_colormap(CYCLIC)
    assert pane.image_item.getLevels() == pytest.approx((0, 2 * np.pi))
    np.testing.assert_allclose(pane.image_item.image, np.mod(chi, 2 * np.pi))
    assert not pane.scale_buttons.isEnabled()
    pane.set_colormap("gray")  # back to plain values and percentile levels
    assert pane.image_item.image.min() < 0 and pane.scale_buttons.isEnabled()


def test_scaling_clips_negative_values(pane):
    """Log / Sqrt clip negative values (e.g. a background-subtracted diffraction pattern)
    instead of falling back to linear: the chosen scaling is drawn and stays offered."""
    from ptydy.core.imaging import Scaling, log_floor

    rng = np.random.default_rng(1)
    pane.set_image(rng.random((16, 16)), reset=True)
    pane.set_scaling(Scaling.SQRT)
    signed = rng.random((16, 16)) - 0.5
    pane.set_image(signed)
    assert pane.effective_scaling() is Scaling.SQRT
    assert pane.scale_buttons.current() is Scaling.SQRT
    assert pane.scale_buttons.buttons[Scaling.LOG].isEnabled()
    np.testing.assert_allclose(pane.image_item.image, np.sqrt(np.maximum(signed, 0)))
    assert "clip" in pane.scale_buttons.toolTip()
    pane.set_scaling(Scaling.LOG)
    np.testing.assert_allclose(pane.image_item.image,
                               np.log10(np.maximum(signed, log_floor(signed))))
    assert np.all(np.isfinite(pane.image_item.getLevels()))
    pane.set_image(rng.random((16, 16)))  # nothing to clip: no note
    assert "clip" not in pane.scale_buttons.toolTip()


def test_scaling_buttons_show_the_scaling_drawn(pane):
    """A linear-only quantity (a probe phase), a wrapped colour map or a complex image is
    drawn linearly and the buttons say so; the choice comes back afterwards."""
    from ptydy.core.imaging import Scaling
    from ptydy.gui.widgets.image_pane import CYCLIC

    rng = np.random.default_rng(1)
    pane.set_image(rng.random((16, 16)), reset=True)
    pane.set_scaling(Scaling.SQRT)
    assert pane.effective_scaling() is Scaling.SQRT
    state = pane.display_state()
    assert state["linear_only"] is False
    pane.apply_display({**state, "linear_only": True})
    phase = rng.random((16, 16)) * 6 - 3
    pane.set_image(phase)
    assert pane.effective_scaling() is Scaling.LINEAR
    assert pane.scale_buttons.current() is Scaling.LINEAR
    assert not pane.scale_buttons.buttons[Scaling.SQRT].isEnabled()
    np.testing.assert_allclose(pane.image_item.image, phase)  # drawn linearly
    assert pane.display_state()["linear_only"] is True
    pane.set_colormap(CYCLIC)
    assert pane.scale_buttons.current() is Scaling.LINEAR
    pane.set_colormap("gray")
    pane.apply_display(state)  # no longer linear-only: the choice comes back
    pane.set_image(rng.random((16, 16)))
    assert pane.scaling is Scaling.SQRT and pane.scale_buttons.current() is Scaling.SQRT
    assert pane.scale_buttons.buttons[Scaling.SQRT].isEnabled()
    pane.set_image(rng.random((16, 16)) + 1j * rng.random((16, 16)))
    assert pane.effective_scaling() is Scaling.LINEAR


def test_display_state_round_trip(pane):
    from ptydy.core.imaging import Scaling

    pane.set_image(np.arange(64.0).reshape(8, 8), reset=True)
    pane.set_scaling(Scaling.LOG)
    pane.set_colormap("inferno")
    pane.set_fixed_levels(1.0, 1.5)
    state = pane.display_state()
    pane.apply_display({"scaling": Scaling.LINEAR, "cmap": "gray", "autoscale": True})
    assert pane.scaling is Scaling.LINEAR and pane.cmap == "gray" and pane.autoscale
    pane.apply_display(state)
    pane.set_image(np.arange(64.0).reshape(8, 8))
    assert pane.scaling is Scaling.LOG and pane.cmap == "inferno" and not pane.autoscale
    assert pane.image_item.getLevels() == pytest.approx((1.0, 1.5))


def test_colorbar_and_readout_only_footer(pane):
    pane.set_footer_mode("readout")
    pane.enable_colorbar("rad", ticks=[(-1.0, "-1"), (0.0, "0"), (1.0, "1")])
    pane.set_image(np.linspace(-1, 1, 64).reshape(8, 8), reset=True)
    pane.set_fixed_levels(-1.0, 1.0)
    assert pane.colorbar.levels() == pytest.approx((-1.0, 1.0))
    assert pane.footer.isVisible() and pane.readout.isVisible()
    assert not pane.hist.isVisible() and not pane.auto_button.isVisible()
    assert not pane.side.isVisible()  # the colour bar shows the levels: no empty column
    pane.value_units = "rad"
    pane.show_value_at(2, 3)
    assert pane.readout.text().endswith("rad") and "[2, 3]" in pane.readout.text()


def test_level_stack_gives_one_range_for_all_slices(pane):
    stack = np.stack([np.full((16, 16), 10.0 * i) + np.arange(256).reshape(16, 16) / 256
                      for i in range(5)])
    pane.set_level_stack(stack)
    pane.set_image(stack[0], reset=True)
    first = pane.image_item.getLevels()
    pane.set_image(stack[4])
    assert pane.image_item.getLevels() == pytest.approx(first)
    assert pane.autoscale  # Auto stays on; the percentiles come from the stack
    pane.set_level_stack(None)
    assert pane.image_item.getLevels()[0] > 39  # per image again


def test_gray_2pi_and_complex_stack_levels(pane):
    from ptydy.gui.widgets.image_pane import GRAY_2PI

    pane.set_image(np.linspace(-10, 10, 64).reshape(8, 8), reset=True)
    pane.set_colormap(GRAY_2PI)
    assert pane.image_item.getLevels() == pytest.approx((0, 2 * np.pi))
    assert pane.displayed().ndim == 2  # gray
    rng = np.random.default_rng(1)
    stack = rng.random((3, 8, 8)) * np.exp(1j * rng.random((3, 8, 8)))
    stack[2] *= 10
    pane.set_level_stack(stack)
    pane.set_image(stack[0])
    dim = pane.image_item.image.max()
    pane.set_level_stack(None)
    pane.set_image(stack[0])
    assert dim < 0.5 < pane.image_item.image.max()  # one magnitude range for the stack


def test_real_image_ignores_a_complex_level_stack(pane):
    """A complex level stack set while a real image is still shown (the caller swaps the
    image next) must not be cast to real for that image's levels."""
    from ptydy.core.imaging import percentile_levels, stack_levels

    real = np.arange(64, dtype=float).reshape(8, 8)
    pane.set_image(real, reset=True)
    stack = np.exp(1j * np.linspace(0, 3, 3 * 64)).reshape(3, 8, 8) * 100
    pane.set_level_stack(stack)  # would raise ComplexWarning (an error in the suite)
    assert pane.image_item.getLevels() == pytest.approx(
        percentile_levels(real, *pane.percentiles))
    with pytest.raises(TypeError):
        stack_levels(stack)


def test_window_build_does_not_import_matplotlib():
    """pyqtgraph's histogram menu imported matplotlib.pyplot (seconds at start-up); the
    "Others" maps are still listed when that submenu opens."""
    import subprocess
    import sys

    code = ("import sys; from PySide6 import QtWidgets; app = QtWidgets.QApplication([]);"
            "from ptydy.gui.main_window import MainWindow; MainWindow(load_plugins_=False);"
            "assert 'matplotlib.pyplot' not in sys.modules, 'pyplot imported';"
            "from pyqtgraph.widgets.ColorMapMenu import find_mpl_leftovers as f;"
            "import importlib.util as u;"
            "names = list(f());"
            "assert not u.find_spec('matplotlib') or (names and all(isinstance(n, str) for n in names))")
    env = {**os.environ, "QT_QPA_PLATFORM": "offscreen"}
    run = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert run.returncode == 0, run.stderr[-2000:]


def test_segmented_hidden_items_keep_the_rounded_ends(qtbot):
    from ptydy.gui.widgets.image_pane import Segmented

    seg = Segmented([("A", "a"), ("B", "b"), ("C", "c")])
    qtbot.addWidget(seg)
    seg.set_item_visible("a", False)
    assert seg.buttons["a"].isHidden()
    assert seg.buttons["b"].property("first") and not seg.buttons["b"].property("last")
    assert seg.buttons["c"].property("last")
    seg.set_item_visible("a", True)
    assert seg.buttons["a"].property("first") and not seg.buttons["b"].property("first")


def test_histogram_beside_the_image_on_a_numbered_axis(pane, qtbot):
    """py4DGUI's histogram: beside the image (full height), its axis numbered in the
    values drawn. The controls stay together at the bottom, a row each."""
    pane.resize(600, 500)
    pane.show()
    pane.set_image(np.random.default_rng(0).random((32, 32)) * 100, reset=True)
    qtbot.wait(10)
    view, hist = pane.view.geometry(), pane.hist.geometry()
    assert pane.hist.parentWidget() is pane.side and pane.side.x() >= view.right()
    assert hist.height() > 0.6 * view.height()
    assert pane.hist.item.axis.isVisible()
    assert pane.footer.isAncestorOf(pane.scale_buttons)  # the display row: at the bottom
    assert not pane.side.isAncestorOf(pane.cmap_combo)
    pane.set_scaling(Scaling.LOG)
    assert "log" in pane.hist.item.axis.labelText
    pane.set_scaling(Scaling.LINEAR)
    assert pane.hist.item.axis.labelText == ""
    pane.set_controls_visible(False)  # the controls go, not the levels
    assert pane.hist.isVisible() and not pane.footer.isVisible()


def test_footer_rows_do_not_wrap(pane, qtbot):
    """A row per control, the display row last, at any width: the controls do not move."""
    from PySide6 import QtWidgets

    a = pane.add_control(QtWidgets.QPushButton("A control"), "First")
    b = pane.add_control(QtWidgets.QPushButton("Another"), "Second")
    pane.show()
    pane.resize(1400, 500)
    qtbot.wait(10)
    rows = [pane._rows[a], pane._rows[b], pane._rows[pane.display_box]]
    assert rows[0].y() < rows[1].y() < rows[2].y()  # in order, the display row last
    height = pane.footer.height()
    pane.resize(pane.minimumSizeHint().width(), 500)
    qtbot.wait(10)
    assert pane.footer.height() == height and rows[0].y() < rows[1].y() < rows[2].y()


# ---------------------------------------------------------------------- k-space readout
def test_diffraction_readout_shows_k_and_mrad(loaded):
    """A calibrated detector: the cursor readout adds |k| in Å⁻¹ and the angle in mrad,
    from k = 0 at the detector centre unless the calibration sets the centre."""
    win, dc, _ = loaded
    pane = win.diffraction_pane
    saved = dc.calibration  # the session's dataset: put back afterwards
    cal = dc.calibration = saved.copy()  # 0.02 Å⁻¹ per pixel, 300 kV (disk_datacube)
    try:
        _check_diffraction_readout(win, dc, pane, cal)
    finally:
        dc.calibration = saved


def _check_diffraction_readout(win, dc, pane, cal):
    from ptydy.core.units import electron_wavelength

    r0, c0 = dc.det_shape[0] // 2, dc.det_shape[1] // 2
    pane.show_value_at(r0 + 3, c0 + 4)
    lam = electron_wavelength(300.0)
    assert "|k| 0.1 Å⁻¹" in pane.k_readout.text()
    assert "d 10 Å" in pane.k_readout.text()  # d = 1 / |k|
    assert f"{0.1 * lam * 1e3:.4g} mrad" in pane.k_readout.text()
    cal.set_Q_origin(r0 + 3, c0 + 4)
    win.set_calibration_changed()
    pane.show_value_at(r0 + 3, c0 + 4)
    assert "|k| 0 Å⁻¹" in pane.k_readout.text()
    cal["voltage"] = None  # no wavelength: Å⁻¹ only
    pane.show_value_at(r0, c0 + 4)
    assert "Å⁻¹" in pane.k_readout.text() and "mrad" not in pane.k_readout.text()
    cal.set_Q_pixel_size(1.0)
    cal.set_Q_pixel_units("pixels")  # uncalibrated: nothing added
    pane.show_value_at(r0, c0 + 4)
    assert "Å⁻¹" not in pane.k_readout.text() and "mrad" not in pane.k_readout.text()
    assert "[y, x]" in pane.readout.text() and pane.k_readout.text() == ""


def test_virtual_image_fft_readout_shows_k(loaded, qtbot):
    win, dc, _ = loaded
    win.set_result_visible(True)
    settle(qtbot, win)
    pane = win.result_pane
    n = pane.raw.shape[1]
    pane.show_value_at(n // 2, n // 2 + 5)
    dk = 1 / (n * dc.calibration.get_R_pixel_size())  # 0.5 Å scan step
    assert f"|k| {5 * dk:.4g} Å⁻¹" in pane.k_readout.text() and "mrad" in pane.k_readout.text()
    win.set_result_source("EWPC")
    pane.show_value_at(1, 1)
    assert "Å⁻¹" not in pane.k_readout.text()


def test_calibration_dialog_sets_the_centre_from_the_circle(win, disk):
    from ptydy.core.datacube import DataCube
    from ptydy.gui.dialogs.calibration import CalibrationDialog

    session_dc, _ = disk
    dc = DataCube(session_dc.data, session_dc.calibration.copy())  # not the session's
    circle = det.circle(14.25, 17.5, 6.0)
    dialog = CalibrationDialog(dc, circle)
    assert dialog.origin_row.value() == dc.det_shape[0] // 2  # unset: the detector centre
    assert not dialog.origin_row.isEnabled()
    dialog.from_circle_centre.click()
    assert dialog.origin_auto.isChecked() is False
    assert (dialog.origin_row.value(), dialog.origin_col.value()) == (14.25, 17.5)
    dialog.apply()
    assert dc.calibration.get_Q_origin() == (14.25, 17.5)
    dialog = CalibrationDialog(dc, None)  # shows the calibrated centre; back to automatic
    assert (dialog.origin_row.value(), dialog.origin_col.value()) == (14.25, 17.5)
    assert not dialog.from_circle_centre.isEnabled()
    dialog.origin_auto.setChecked(True)
    dialog.apply()
    assert dc.calibration.get_Q_origin() is None


def test_the_image_gets_the_whole_colour_map(qtbot):
    """The histogram's gradient bar has a few stops (a tick item each), the image all 256
    colours, also after the bar is resized; the bar's own menu still works."""
    from ptydy.gui.widgets.image_pane import GRADIENT_STOPS, ImagePane, colormap

    p = ImagePane("x", cmap="inferno")
    qtbot.addWidget(p)
    p.resize(500, 400)
    p.show()
    p.set_image(np.random.default_rng(0).random((32, 32)), reset=True)
    qtbot.wait(20)
    bar = p.hist.item.gradient
    assert len(bar.ticks) == GRADIENT_STOPS
    want = colormap("inferno").getLookupTable(0.0, 1.0, 512, alpha=False)
    for size in ((500, 400), (700, 600)):
        p.resize(*size)
        qtbot.wait(20)
        np.testing.assert_allclose(p.image_item.lut(p.image_item.image), want, atol=1)
    bar.loadPreset("grey")  # as from the bar's menu
    lut = p.image_item.lut
    assert lut is None or np.ptp(np.asarray(lut(p.image_item.image))[256, :3]) == 0
    p.set_colormap("inferno")
    np.testing.assert_allclose(p.image_item.lut(p.image_item.image), want, atol=1)
