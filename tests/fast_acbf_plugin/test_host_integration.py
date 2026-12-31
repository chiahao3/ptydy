"""The fast-acbf plugin inside the real ptydy window: ribbon group, app, dataset changes."""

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
    assert list(shell.rail.actions_by_id)[:2] == ["viewer", "fast_acbf"]  # + any installed plugins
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


def test_opening_a_dataset_does_not_import_torch(shell, monkeypatch):
    """The reset on a new dataset runs on the GUI thread; a first `import torch` there froze
    the window for seconds (the warm-up imports it in a background thread instead)."""
    import builtins
    import threading

    from ptydy.testing import disk_datacube

    imported, real_import = [], builtins.__import__

    def spy(name, *args, **kwargs):  # an `import torch` statement, even if already loaded
        if name.split(".")[0] == "torch" and threading.current_thread() is threading.main_thread():
            imported.append(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", spy)
    shell.viewer.set_datacube(disk_datacube()[0])
    shell.viewer.close_datacube()
    monkeypatch.undo()
    assert imported == []


def test_dashboard_opened_after_a_run_shows_that_result(shell):
    import numpy as np

    plugin = _plugin(shell)
    plugin._last_result = {"image": np.ones((4, 4)), "probe": None, "command": "manual",
                           "config": plugin.config}  # as left by a ribbon run
    plugin.ribbon.advanced_button.click()
    assert plugin.dashboard.table.rowCount() == 1


def test_dashboard_draws_arrays_like_the_viewer(shell):
    """Row 2, col 30 of a 20 x 40 image must be drawn at y = 2, x = 30 in both apps."""
    import numpy as np

    plugin = _plugin(shell)
    img = np.zeros((20, 40))
    img[2, 30] = 1.0
    probe = np.zeros((16, 24))  # the worker sends |probe|
    probe[3, 20] = 1.0
    dash = plugin.ensure_dashboard()
    dash.set_result({"image": img, "probe": probe, "command": "manual",
                     "config": plugin.config})
    shell.viewer.virtual_pane.set_image(img)
    for item in (dash.recon_pane.image_item, shell.viewer.virtual_pane.image_item):
        assert item.image.shape == (20, 40)
        assert np.unravel_index(np.argmax(item.image), item.image.shape) == (2, 30)
    shown = dash.side_pane.image_item.image
    assert shown.shape == (16, 24)
    assert np.unravel_index(np.argmax(np.abs(shown)), shown.shape) == (3, 20)


def test_dashboard_says_which_frame_the_probe_is_in(shell):
    import numpy as np

    plugin = _plugin(shell)
    dash = plugin.ensure_dashboard()
    dash.set_result({"image": np.zeros((4, 4)), "probe": np.ones((4, 4)),
                     "command": "manual", "config": plugin.config})
    assert dash.side_pane.title.text() == f"Probe |ψ| ({plugin.config.output_frame} frame)"


def test_app_ribbon_only_navigates_and_toggles_the_panel(shell):
    plugin = _plugin(shell)
    plugin.launch_dashboard()
    assert list(plugin.app.ribbon.groups) == ["go", "view"]
    assert plugin.app.panel_button.text() == "Pipeline"
    plugin.app.panel_button.click()
    assert not plugin.dashboard.left_panel.isVisible()
    plugin.app.panel_button.click()
    assert plugin.dashboard.left_panel.isVisible()
    assert plugin.app.controls_button.text() == "Controls"  # like the data viewer's
    plugin.app.controls_button.click()
    assert not plugin.dashboard.recon_pane.footer.isVisible()
    plugin.app.controls_button.click()
    assert plugin.dashboard.recon_pane.footer.isVisible()


def test_history_outlives_the_dashboard_and_restores(shell):
    from ptydy.plugins.fast_acbf.solver_job import PreviewJob

    plugin = _plugin(shell)
    first = plugin.config.copy()
    first.aberrations = {"C10": -42.0}
    first.rotation_deg = 7.0
    plugin.history = [{"command": "refine_defocus", "label": None, "config": first,
                       "metric_text": "0.5"},
                      {"command": "manual", "label": None, "config": plugin.config.copy(),
                       "metric_text": "0.4"}]  # e.g. runs from the viewer's ribbon
    dash = plugin.ensure_dashboard()
    assert dash.table.rowCount() == 2 and dash.table.item(0, 0).text() == "Refine Defocus"
    runs = []
    plugin._run = runs.append
    dash.restore_row(0)
    assert plugin.config.aberrations == {"C10": -42.0} and plugin.config.rotation_deg == 7.0
    assert isinstance(runs[-1], PreviewJob) and plugin._pending_label == "Restored #1"
    assert plugin.ribbon.c10_spin.value() == -42.0


def test_mean_pattern_is_computed_off_the_gui_thread(shell, qtbot, monkeypatch):
    """Without a circle detector the BF disk comes from the mean pattern: a worker thread
    computes it, and the dashboard is built when it is ready."""
    import threading

    from ptydy.testing import disk_datacube

    plugin = _plugin(shell)
    dc = disk_datacube()[0]
    shell.viewer.set_datacube(dc)
    threads, mean = [], dc.mean_diffraction

    def recording(*args, **kwargs):
        if not dc.has_mean_diffraction:  # computed here, not read from the cache
            threads.append(threading.current_thread())
        return mean(*args, **kwargs)

    monkeypatch.setattr(dc, "mean_diffraction", recording)
    assert plugin.ensure_dashboard() is None
    assert "Averaging" in plugin.app.placeholder.text()
    assert not plugin.ribbon.tcbf_button.isEnabled()  # no run before the average
    qtbot.waitUntil(lambda: plugin.dashboard is not None, timeout=10000)
    assert len(threads) == 1 and threads[0] is not threading.main_thread()
    assert plugin.ribbon.tcbf_button.isEnabled()
    assert plugin.ensure_dashboard() is plugin.dashboard  # cached from now on


def test_controls_come_back_after_a_dataset_change_during_a_run(shell):
    from ptydy.testing import disk_datacube

    plugin = _plugin(shell)
    generation = plugin._dataset_generation
    plugin._set_actions_enabled(False)  # as while a run is going on
    shell.viewer.set_datacube(disk_datacube()[0])
    plugin._job_runner_finished(generation)  # the old run ends after the change
    assert plugin.ribbon.tcbf_button.isEnabled()


def test_torch_and_fast_acbf_warm_up_in_the_background(shell, qtbot, monkeypatch):
    import threading

    from ptydy.plugins.fast_acbf import plugin as plugin_module
    from ptydy.testing import disk_datacube

    calls = []
    monkeypatch.delenv("PTYDY_NO_PRELOAD")
    monkeypatch.setattr(plugin_module, "warm_up",
                        lambda cuda: calls.append((cuda, threading.current_thread())))
    plugin = _plugin(shell)
    qtbot.waitUntil(lambda: len(calls) == 1, timeout=plugin_module.WARM_UP_DELAY_MS + 5000)
    shell.viewer.set_datacube(disk_datacube()[0])  # a run is likely: the CUDA context too
    qtbot.waitUntil(lambda: len(calls) == 2, timeout=5000)
    shell.viewer.set_datacube(disk_datacube()[0])
    qtbot.wait(50)
    assert [cuda for cuda, _ in calls] == [False, plugin.config.device in ("auto", "cuda")]
    assert all(t is not threading.main_thread() for _, t in calls)


def test_results_are_kept_without_the_solver(shell):
    """Only job_state holds the solver; a solver kept in a stored result would keep its
    dataset in GPU memory after the next rebuild."""
    import numpy as np

    from ptydy.testing import disk_datacube

    plugin = _plugin(shell)
    shell.viewer.set_datacube(disk_datacube()[0])
    shell.viewer.set_detector_shape("Circle")  # the BF disk: no mean pattern to wait for
    dash = plugin.ensure_dashboard()
    solver = type("Solver", (), {"ab_state": type("S", (), {
        "get_physical": staticmethod(lambda key: -12.0)})()})()
    plugin._job_finished({"image": np.ones((4, 4)), "probe": np.ones((2, 2)),
                          "command": "manual", "config": plugin.config, "solver": solver,
                          "signature": ("s",), "mode": "tcBF", "device": "cpu"},
                         plugin._dataset_generation)
    assert plugin.job_state.solver is solver
    assert "solver" not in plugin._last_result
    assert dash.result is not None and "solver" not in dash.result
    assert plugin.ribbon.c10_spin.value() == -12.0


def test_dataset_controls_wait_for_a_dataset(shell, qtbot):
    """Without a dataset, tcBF / acBF / C10 and their menus only answered with a warning
    box; they are disabled until one is open. The options and the app stay available."""
    from ptydy.gui.workers import wait_all
    from ptydy.testing import disk_datacube

    group = _plugin(shell).ribbon
    needs = (group.tcbf_button, group.acbf_button, group.c10_spin,
             group.orientation_action, group.calibration_action)
    assert not any(w.isEnabled() for w in needs)
    assert group.options_button.isEnabled() and group.advanced_button.isEnabled()
    assert not shell.viewer.info_button.isEnabled()
    shell.viewer.set_datacube(disk_datacube()[0])
    assert all(w.isEnabled() for w in needs) and shell.viewer.info_button.isEnabled()
    shell.viewer.close_datacube()
    wait_all(10000)
    qtbot.wait(10)
    assert not any(w.isEnabled() for w in needs) and not shell.viewer.info_button.isEnabled()


def test_a_refused_run_leaves_the_settings_alone(shell, monkeypatch):
    """The defocus searches set the mode and search method, then asked _run, which
    refused while a job was running: the settings had changed for nothing."""
    from types import SimpleNamespace

    from PySide6.QtWidgets import QMessageBox

    from ptydy.testing import disk_datacube

    plugin = _plugin(shell)
    shell.viewer.set_datacube(disk_datacube()[0])
    told = []
    monkeypatch.setattr(QMessageBox, "information", lambda *a, **k: told.append(a[2]))
    plugin.config.mode, plugin.config.defocus_method = "acBF", "golden"
    plugin.runner = SimpleNamespace(isRunning=lambda: True)
    for run in (plugin._run_simple_menu_coarse_defocus, plugin._run_simple_menu_refine_defocus,
                lambda: plugin._run_simple_menu("tcBF")):
        run()
    assert (plugin.config.mode, plugin.config.defocus_method) == ("acBF", "golden")
    assert told == ["A fast-acbf job is already running."] * 3
    plugin.runner = None
