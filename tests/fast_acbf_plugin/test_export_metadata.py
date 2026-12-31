"""fast-acbf's aberrations and orientation saved with an exported dataset (Dataset ▸
Export) and found again when the file is opened."""

import math
import os

import h5py
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("pytestqt")
pytest.importorskip("torch")
pytest.importorskip("fast_acbf")

from .test_host_integration import _plugin, shell  # noqa: E402, F401
from .test_multi_dataset import _finish  # noqa: E402


def _wait(qtbot, until):
    from ptydy.gui.workers import wait_all

    for _ in range(400):
        wait_all(10000)
        qtbot.wait(5)
        if until():
            return
    raise AssertionError("timed out")


@pytest.fixture
def viewer(shell, qtbot):  # noqa: F811
    from ptydy.testing import disk_datacube

    v = shell.viewer
    dc = disk_datacube()[0]
    dc.calibration.set_R_pixel_size(0.5)
    dc.calibration.set_R_pixel_units("A")
    dc.calibration.set_Q_pixel_size(0.02)
    dc.calibration.set_Q_pixel_units("A^-1")
    dc.calibration["voltage"] = 300e3
    v.set_datacube(dc)
    _wait(qtbot, lambda: not v._vi_busy)
    return v


def test_nothing_to_save_before_a_run(shell, viewer):  # noqa: F811
    plugin = _plugin(shell)
    assert "fast_acbf" in viewer.export_metadata_actions
    assert plugin.export_metadata(viewer.datacube) is None
    assert plugin.export_metadata(object()) is None  # a dataset it never saw


def test_a_run_is_saved_and_comes_back_when_the_file_opens(shell, viewer, qtbot, tmp_path):  # noqa: F811
    plugin = _plugin(shell)
    cfg = plugin.config = plugin.config.resolved_for(viewer)  # as a run does
    cfg.aberrations.update({"C12a": 4.5, "C12b": -1.25})
    cfg.flipud, cfg.fliplr, cfg.transpose, cfg.rotation_deg = True, False, True, -3.5
    cfg.max_alpha_mrad = 21.4
    _finish(plugin, -120.0)
    saved = plugin.export_metadata(viewer.datacube)
    assert saved["aberrations"] == {"C10": -120.0, "C12a": 4.5, "C12b": -1.25}
    assert saved["orientation"] == {"flipud": True, "fliplr": False, "transpose": True,
                                    "rotation_deg": -3.5}
    assert saved["aberration_units"] == "A" and saved["max_order"] == cfg.max_order
    assert saved["convergence_semiangle_mrad"] == pytest.approx(21.4)  # calibrated

    viewer.export_dataset(tmp_path / "acbf.h5")
    _wait(qtbot, lambda: not viewer.export_busy)
    with h5py.File(tmp_path / "acbf.h5", "r") as f:
        assert f["/ptydy/fast_acbf/aberrations"].attrs["C10"] == -120.0
        assert f["/ptydy/ptyrad"].attrs["probe_conv_angle"] == pytest.approx(21.4)
        # the run wrote its orientation into the calibration, which is saved too
        rotation = f["/ptydy/calibration"].attrs["QR_rotation"]
        assert math.degrees(rotation) % 360 == pytest.approx((-3.5 + 90) % 360)

    viewer.open_path(str(tmp_path / "acbf.h5"))
    _wait(qtbot, lambda: len(viewer.open_datasets) == 2 and not viewer._vi_busy)
    back = viewer.datacube
    assert back.name == "acbf.h5"
    assert plugin.config.aberrations["C10"] == -120.0
    assert plugin.config.aberrations["C12a"] == 4.5
    assert plugin.ribbon.c10_spin.value() == -120.0
    assert plugin.job_state.solver is None and plugin.history == []  # nothing ran on it
    resolved = plugin.config.resolved_for(viewer)  # the orientation, from the calibration
    assert (resolved.flipud, resolved.fliplr, resolved.transpose) == (True, False, True)
    assert resolved.rotation_deg == pytest.approx(-3.5)


def test_uncalibrated_bf_disk_is_not_a_convergence_angle(shell, qtbot):  # noqa: F811
    from ptydy.core.datacube import Calibration
    from ptydy.testing import disk_datacube

    v = shell.viewer
    dc = disk_datacube()[0]
    dc.calibration = Calibration()  # in pixels (the disk's own calibration is real)
    v.set_datacube(dc)
    _wait(qtbot, lambda: not v._vi_busy)
    plugin = _plugin(shell)
    plugin.config.max_alpha_mrad = 3.0
    _finish(plugin, -10.0)
    saved = plugin.export_metadata(v.datacube)
    assert saved["aberrations"]["C10"] == -10.0
    assert "convergence_semiangle_mrad" not in saved


def test_the_menu_switch_leaves_it_out(shell, viewer, qtbot, tmp_path):  # noqa: F811
    _finish(_plugin(shell), -5.0)
    viewer.export_metadata_actions["fast_acbf"].setChecked(False)
    viewer.export_dataset(tmp_path / "plain.h5")
    _wait(qtbot, lambda: not viewer.export_busy)
    with h5py.File(tmp_path / "plain.h5", "r") as f:
        assert "fast_acbf" not in f["/ptydy"]
        np.testing.assert_array_equal(f["/dataset"][0, 0], viewer.datacube.data[0, 0])
