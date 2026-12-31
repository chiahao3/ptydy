"""Dataset ▸ Export in the data viewer: the split button (click: choose the file; arrow:
the options), the export in the background, and what plugins add to the file."""
# ruff: noqa: F811  (the viewer fixtures are imported from test_gui)

import math
import os

import h5py
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["PTYDY_NO_PLUGINS"] = "1"

pytest.importorskip("pytestqt")
from PySide6 import QtWidgets  # noqa: E402

from ptydy.core.datacube import Calibration, DataCube  # noqa: E402
from ptydy.gui.workers import wait_all  # noqa: E402
from test_gui import settle, shell, win  # noqa: E402, F401


def cube(name="scan_x14_y12.raw") -> DataCube:
    data = np.random.default_rng(0).random((12, 14, 10, 10)).astype(np.float32)
    return DataCube(data, name=name, calibration=Calibration(
        R_pixel_size=0.5, R_pixel_units="A", Q_pixel_size=0.1, Q_pixel_units="A^-1",
        QR_rotation=math.radians(30.0), QR_flip=True, voltage=200e3))


@pytest.fixture
def one(win, qtbot):
    dc = cube()
    win.set_datacube(dc)
    settle(qtbot, win)
    return dc


def finish(qtbot, win):
    for _ in range(200):
        wait_all(10000)
        qtbot.wait(5)
        if not win.export_busy:
            return
    raise AssertionError("export never finished")


def test_split_button_in_the_dataset_group_follows_the_dataset(win, qtbot):
    b = win.export_button
    assert b.defaultAction() is win.export_action and b.menu() is win.export_menu
    assert b.popupMode() is QtWidgets.QToolButton.ToolButtonPopupMode.MenuButtonPopup
    assert b.parent() is win.ribbon.groups["dataset"]
    assert win.export_action in win._dataset_actions
    assert not win.export_action.isEnabled()
    win.set_datacube(cube())
    settle(qtbot, win)
    assert win.export_action.isEnabled()


def test_the_button_asks_for_the_file_then_exports(win, one, qtbot, tmp_path, monkeypatch):
    asked = {}

    def ask(parent, title, start, filters):
        asked.update(title=title, start=start, filters=filters)
        return str(tmp_path / "out"), filters.split(";;")[0]

    monkeypatch.setattr(QtWidgets.QFileDialog, "getSaveFileName", ask)
    win.export_action.trigger()
    finish(qtbot, win)
    assert asked["start"].endswith("scan_x14_y12.hdf5") and "*.hdf5" in asked["filters"]
    path = tmp_path / "out.hdf5"  # the suffix is added
    with h5py.File(path, "r") as f:
        assert f["/dataset"].shape == (12, 14, 10, 10)
    assert "Exported" in win.statusBar().currentMessage()
    assert win.settings.value("export/last_dir") == str(tmp_path)


def test_default_name_of_a_transformed_or_hdf5_dataset(win):
    from ptydy.gui.viewer import export_stem

    assert export_stem(DataCube(np.zeros((1, 1, 2, 2)), name="scan_x128_y128.raw · T2")) \
        == "scan_x128_y128_T2"
    assert export_stem(DataCube(np.zeros((1, 1, 2, 2)), name="run.h5:/data/dp")) == "run_dp"
    assert export_stem(DataCube(np.zeros((1, 1, 2, 2)), name="")) == "dataset"


def test_options_in_the_menu_are_kept(win, one, qtbot, tmp_path):
    assert win.export_options().key == "/dataset"
    assert win.export_options().flatten_scan is False
    assert win.export_options().compression == 0
    shape = {a.data(): a for a in win.export_shape_group.actions()}
    shape["3d"].trigger()
    level = {a.data(): a for a in win.export_compression_group.actions()}
    level[4].trigger()
    win.set_export_key("data/dp")
    opts = win.export_options()
    assert (opts.key, opts.flatten_scan, opts.compression) == ("/data/dp", True, 4)
    assert win.settings.value("export/shape") == "3d"
    assert "/data/dp" in win.export_key_action.text()
    win.export_dataset(tmp_path / "o.h5")
    finish(qtbot, win)
    with h5py.File(tmp_path / "o.h5", "r") as f:
        d = f["/data/dp"]
        assert d.shape == (168, 10, 10) and d.compression_opts == 4


def test_a_bad_key_is_refused_in_the_menu(win, monkeypatch):
    warned = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a: warned.append(a))
    win.set_export_key("/ptydy/x")
    assert warned and win.export_options().key == "/dataset"


def test_export_reopens_with_its_calibration(win, one, qtbot, tmp_path):
    win.export_dataset(tmp_path / "a.h5")
    finish(qtbot, win)
    win.open_path(str(tmp_path / "a.h5"))
    for _ in range(200):
        wait_all(10000)
        qtbot.wait(5)
        if len(win.open_datasets) == 2:
            break
    settle(qtbot, win)
    back = win.datacube
    assert back is not one and back.name == "a.h5"
    np.testing.assert_array_equal(back.data, one.data)
    cal = back.calibration
    assert cal.get_QR_rotation() == pytest.approx(math.radians(30.0)) and cal.get_QR_flip()
    assert cal["voltage"] == pytest.approx(200e3)
    assert back.notes[0].startswith("ptydy export of scan_x14_y12.raw")


def test_the_file_of_an_open_dataset_is_not_overwritten(win, qtbot, tmp_path, monkeypatch):
    src = tmp_path / "src.npy"
    np.save(src, np.zeros((3, 4, 5, 5), np.float32))
    win.open_path(str(src))
    for _ in range(200):
        wait_all(10000)
        qtbot.wait(5)
        if win.datacube is not None:
            break
    settle(qtbot, win)
    shown = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "warning", lambda *a: shown.append(a))
    win.export_dataset(src)
    assert shown and not win.export_busy
    assert np.load(src).shape == (3, 4, 5, 5)


def test_one_export_at_a_time(win, one, qtbot, tmp_path):
    win.export_dataset(tmp_path / "1.h5")
    assert win.export_busy and not win.export_action.isEnabled()
    win.export_dataset(tmp_path / "2.h5")  # ignored while the first runs
    finish(qtbot, win)
    assert win.export_action.isEnabled()
    assert (tmp_path / "1.h5").exists() and not (tmp_path / "2.h5").exists()


def test_a_failed_export_says_why(win, one, qtbot, tmp_path, monkeypatch):
    shown = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "critical", lambda *a: shown.append(a))
    win.export_dataset(tmp_path / "missing" / "x.h5")
    finish(qtbot, win)
    assert shown and "failed" in win.statusBar().currentMessage()
    assert win.export_action.isEnabled()


def test_tasks_add_their_metadata_with_a_menu_switch(win, one, qtbot, tmp_path):
    calls = []

    def provider(dc):
        calls.append(dc)
        return {"aberrations": {"C10": -50.0}, "mode": "tcBF"}

    win.add_export_metadata("fast_acbf", "fast-acbf aberrations and orientation", provider)
    win.add_export_metadata("nothing", "A plugin with nothing to say", lambda dc: None)

    def broken(dc):
        raise RuntimeError("bug")

    win.add_export_metadata("broken", "A broken plugin", broken)
    switch = win.export_metadata_actions["fast_acbf"]
    assert switch.isCheckable() and switch.isChecked()
    assert switch in win.export_menu.actions()
    win.export_dataset(tmp_path / "t.h5")
    finish(qtbot, win)
    assert calls == [one]
    with h5py.File(tmp_path / "t.h5", "r") as f:
        assert f["/ptydy/fast_acbf/aberrations"].attrs["C10"] == -50.0
        assert "nothing" not in f["/ptydy"] and "broken" not in f["/ptydy"]
    switch.setChecked(False)
    assert win.settings.value("export/include/fast_acbf") in (False, "false")
    win.export_dataset(tmp_path / "u.h5")
    finish(qtbot, win)
    with h5py.File(tmp_path / "u.h5", "r") as f:
        assert "fast_acbf" not in f["/ptydy"]
