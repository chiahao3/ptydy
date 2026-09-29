"""The fast-acbf task inside the real ptydy window: ribbon group, app, dataset changes."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("pytestqt")
pytest.importorskip("torch")
pytest.importorskip("fast_acbf")


@pytest.fixture
def shell(qtbot, tmp_path, monkeypatch):
    import pyqtgraph as pg
    from PySide6 import QtCore

    from ptydy.gui.main_window import MainWindow

    monkeypatch.delenv("PTYDY_NO_PLUGINS", raising=False)
    pg.setConfigOptions(imageAxisOrder="row-major")
    settings = QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.Format.IniFormat)
    w = MainWindow(settings=settings)
    qtbot.addWidget(w)
    w.show()
    return w


def _plugin(shell):
    return next(p for p in shell.loaded_plugins if p.plugin_id == "ptydy.fast_acbf")


def test_controls_in_viewer_ribbon_and_advanced_app_on_rail(shell):
    plugin = _plugin(shell)
    assert list(shell.rail.actions_by_id) == ["viewer", "fast_acbf"]
    assert shell.viewer.ribbon.groups["fast_acbf"] is plugin.ribbon
    assert [a.text().replace("&", "") for a in shell.menuBar().actions()] == \
        ["File", "View", "Help"]  # nothing added to the main menu
    assert plugin.dashboard is None  # built on first use

    plugin.ribbon.advanced_button.click()
    assert shell.current_app is plugin.app
    assert plugin.app.page is plugin.dashboard is not None
    assert shell.ribbon_stack.currentWidget() is plugin.app.ribbon

    plugin.app.viewer_button.click()
    assert shell.current_app is shell.viewer


def test_rail_switch_builds_the_dashboard(shell):
    plugin = _plugin(shell)
    shell.rail.actions_by_id["fast_acbf"].trigger()
    assert plugin.dashboard is not None and plugin.app.page is plugin.dashboard


def test_open_and_close_dataset_reset_the_task(shell, qtbot):
    from ptydy.core.detectors import DetectorShape
    from ptydy.gui.workers import wait_all
    from ptydy.testing import disk_datacube

    plugin = _plugin(shell)
    viewer = shell.viewer
    viewer.set_datacube(disk_datacube()[0])
    viewer.set_detector_shape(DetectorShape.CIRCLE)
    plugin.ribbon.set_result("tcBF", -30.0, "cpu")
    plugin.job_state.solver = object()
    viewer.close_datacube()
    wait_all(10000)
    qtbot.wait(10)
    assert plugin.job_state.solver is None
    assert plugin.ribbon.c10_spin.value() == 0.0 and plugin.ribbon.result_label.text() == ""
    assert viewer.detector.shape is DetectorShape.POINT
    assert "closed" in shell.statusBar().currentMessage().lower()


def test_dashboard_opened_after_a_run_shows_that_result(shell):
    import numpy as np

    plugin = _plugin(shell)
    plugin._last_result = {"image": np.ones((4, 4)), "probe": None, "command": "manual",
                           "config": plugin.config}  # as left by a ribbon run
    plugin.ribbon.advanced_button.click()
    assert plugin.dashboard.table.rowCount() == 1
