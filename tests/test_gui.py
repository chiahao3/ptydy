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
def win(qtbot, tmp_path):
    import pyqtgraph as pg

    from ptydy.gui.main_window import MainWindow

    pg.setConfigOptions(imageAxisOrder="row-major")
    settings = QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.Format.IniFormat)
    w = MainWindow(settings=settings, load_plugins_=False)
    qtbot.addWidget(w)
    w.show()
    return w


def settle(qtbot, win):
    for _ in range(200):
        wait_all(10000)
        qtbot.wait(5)
        if not win._vi_busy and win._vi_pending is None:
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
    assert win.result_pane.raw is not None  # FFT of the virtual image
    assert "synthetic" in win.dataset_panel.name.text()


def test_circle_detector_matches_core(loaded, qtbot):
    win, dc, _ = loaded
    win.set_detector_shape(DetectorShape.CIRCLE)
    settle(qtbot, win)
    info = win.get_diffraction_detector()
    np.testing.assert_allclose(win.virtual_pane.raw, det.virtual_image(dc.data, info))
    assert win.detector_panel.shape_buttons["Circle"].isChecked()


def test_shape_switch_keeps_centre_and_radius(loaded, qtbot):
    win, _, _ = loaded
    win.set_detector_shape(DetectorShape.CIRCLE)
    win.detector.set_geometry(det.circle(10, 12, 5))
    settle(qtbot, win)
    win.set_detector_shape(DetectorShape.ANNULUS)
    g = win.get_diffraction_detector()["geometry"]
    assert (g["row"], g["col"]) == pytest.approx((10, 12), abs=1e-6)
    assert g["R_outer"] == pytest.approx(5, abs=1e-6) and g["R_inner"] < g["R_outer"]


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
    win.set_result_source("EWPC")
    assert win.result_pane.title.text() == "EWPC"
    win.set_result_image(np.ones((5, 5)), title="from plugin")
    assert win.result_source == "Plugin" and win.result_pane.title.text() == "from plugin"
    win.set_detector_shape(DetectorShape.CIRCLE)  # a new virtual image must not overwrite it
    settle(qtbot, win)
    assert win.result_pane.title.text() == "from plugin"
    win.set_result_source("Virtual image FFT")
    assert win.result_pane.raw.shape == win.virtual_pane.raw.shape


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
    assert "200 kV" in win.dataset_panel.fields["Voltage"].text()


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
