"""fast-acbf with several datasets open in the viewer: each keeps its settings, results,
history and solver, so switching back and forth rebuilds nothing; the dataset switch
lives in the data viewer only (the fast-acbf app shows the dataset on screen there)."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("pytestqt")
pytest.importorskip("torch")
pytest.importorskip("fast_acbf")

from .test_host_integration import _plugin, shell  # noqa: E402, F401


def _solver(c10: float):
    return type("Solver", (), {"ab_state": type("S", (), {
        "get_physical": staticmethod(lambda key: c10)})()})()


def _finish(plugin, c10: float, state=None, **extra):
    """A finished run as the worker sends it (no GPU needed)."""
    cfg = plugin.config.copy() if state is None else state.config.copy()
    cfg.aberrations["C10"] = c10
    plugin._job_finished({"image": np.full((4, 4), c10), "probe": np.ones((2, 2)),
                          "command": "manual", "config": cfg, "solver": _solver(c10),
                          "signature": ("s", c10), "mode": "tcBF", "device": "cpu",
                          "metric_text": "1", **extra},
                         plugin._dataset_generation, state)


@pytest.fixture
def two(shell, qtbot):  # noqa: F811
    from ptydy.gui.workers import wait_all
    from ptydy.testing import disk_datacube

    viewer = shell.viewer
    a, b = disk_datacube()[0], disk_datacube(scan_shape=(20, 22))[0]
    for dc in (a, b):
        viewer.set_datacube(dc)
        wait_all(10000)
        qtbot.wait(5)
    return a, b


def test_each_dataset_keeps_its_settings_results_and_solver(shell, two):  # noqa: F811
    a, b = two
    plugin = _plugin(shell)
    viewer = shell.viewer
    viewer.switch_to(a)
    _finish(plugin, -30.0)
    plugin.ribbon.upscale_spin.setValue(2.0)
    solver_a = plugin.job_state.solver
    assert plugin.ribbon.c10_spin.value() == -30.0 and len(plugin.history) == 1

    viewer.switch_to(b)
    assert plugin.job_state.solver is None and plugin.history == []
    assert plugin.config.aberrations.get("C10", 0.0) == 0.0
    assert plugin.ribbon.c10_spin.value() == 0.0 and plugin.ribbon.result_label.text() == ""
    assert plugin.ribbon.upscale_spin.value() == 1.0
    _finish(plugin, 12.0)

    viewer.switch_to(a)
    assert plugin.job_state.solver is solver_a  # no rebuild on coming back
    assert plugin.config.aberrations["C10"] == -30.0 and plugin.config.upscale == 2.0
    assert len(plugin.history) == 1 and plugin._last_result["image"][0, 0] == -30.0
    assert plugin.ribbon.c10_spin.value() == -30.0
    assert plugin.ribbon.upscale_spin.value() == 2.0
    assert plugin.ribbon.result_label.text() == "tcBF on cpu"
    np.testing.assert_array_equal(viewer.virtual_pane.raw, np.full((4, 4), -30.0))


def test_a_run_finishing_after_a_switch_goes_to_its_dataset(shell, two):  # noqa: F811
    a, b = two
    plugin = _plugin(shell)
    viewer = shell.viewer
    viewer.switch_to(a)
    state_a = plugin.state
    viewer.switch_to(b)  # the run on a is still going
    vi_b = viewer.virtual_pane.raw.copy()
    _finish(plugin, -7.0, state=state_a)
    np.testing.assert_array_equal(viewer.virtual_pane.raw, vi_b)  # b untouched
    assert plugin.history == [] and plugin.job_state.solver is None
    assert plugin.ribbon.c10_spin.value() == 0.0
    viewer.switch_to(a)
    assert plugin.job_state.solver is not None and len(plugin.history) == 1
    assert plugin.ribbon.c10_spin.value() == -7.0
    np.testing.assert_array_equal(viewer.virtual_pane.raw, np.full((4, 4), -7.0))


def test_closing_a_dataset_frees_its_solver(shell, two, monkeypatch):  # noqa: F811
    from ptydy.plugins.fast_acbf import plugin as plugin_module

    a, b = two
    plugin = _plugin(shell)
    viewer = shell.viewer
    viewer.switch_to(a)
    _finish(plugin, -3.0)
    state_a = plugin.state
    freed = []
    monkeypatch.setattr(plugin_module, "free_device_memory", lambda: freed.append(1))
    viewer.close_dataset(viewer.open_datasets[1])  # b, in the background: nothing to free
    assert freed == []
    viewer.close_datacube()  # a
    assert state_a.job_state.solver is None and freed == [1]
    assert plugin.job_state.solver is None and plugin.history == []


def test_a_run_finishing_for_a_closed_dataset_is_dropped(shell, two):  # noqa: F811
    a, b = two
    plugin = _plugin(shell)
    viewer = shell.viewer
    state_b = plugin.state
    viewer.close_dataset(viewer.open_datasets[1])  # b, while its run goes on
    _finish(plugin, 5.0, state=state_b)
    assert state_b.job_state.solver is None and state_b.history == []
    assert plugin.history == []


def test_background_solvers_are_kept_within_a_budget(shell, two, monkeypatch):  # noqa: F811
    from ptydy.plugins.fast_acbf import plugin as plugin_module
    from ptydy.testing import disk_datacube

    a, b = two
    plugin = _plugin(shell)
    viewer = shell.viewer
    c = disk_datacube(scan_shape=(18, 18))[0]
    viewer.set_datacube(c)
    for dc in (a, b, c):
        viewer.switch_to(dc)
        _finish(plugin, 1.0)
    # room for one background solver: a (used longest ago) gives its solver up
    monkeypatch.setattr(plugin_module, "solver_cache_bytes",
                        lambda: plugin_module.solver_bytes(a))
    viewer.switch_to(b)
    sa, sb, sc = (plugin._state_of(dc) for dc in (a, b, c))
    assert sa.job_state.solver is None and sc.job_state.solver is not None
    assert sb.job_state.solver is not None  # on screen: always kept
    assert len(sa.history) == 1  # settings and results stay
    viewer.switch_to(a)
    assert plugin.config.aberrations["C10"] == 1.0


def test_dashboard_shows_the_dataset_on_screen(shell, two):  # noqa: F811
    a, b = two
    plugin = _plugin(shell)
    viewer = shell.viewer
    viewer.switch_to(a)
    viewer.set_detector_shape("Circle")  # the BF disk: no mean pattern to wait for
    _finish(plugin, -30.0)
    _finish(plugin, -20.0)
    plugin.launch_dashboard()
    dash = plugin.dashboard
    assert dash.table.rowCount() == 2
    shell.show_app("viewer")
    viewer.switch_to(b)
    viewer.set_detector_shape("Circle")
    shell.show_app(plugin.app.app_id)  # the app follows the viewer's dataset
    assert dash.table.rowCount() == 0 and dash.result is None
    shell.show_app("viewer")
    viewer.switch_to(a)
    shell.show_app(plugin.app.app_id)
    assert dash.table.rowCount() == 2
    np.testing.assert_array_equal(dash.result["image"], np.full((4, 4), -20.0))
    assert dash.config.aberrations["C10"] == -20.0


def test_no_dataset_switcher_in_the_fast_acbf_app(shell):  # noqa: F811
    from ptydy.gui.widgets.doc_tabs import DocumentTabs

    plugin = _plugin(shell)
    plugin.launch_dashboard()
    assert not plugin.app.findChildren(DocumentTabs)
    assert list(plugin.app.ribbon.groups) == ["go", "view"]


def test_a_switch_while_a_run_goes_on_keeps_the_controls_off(shell, two):  # noqa: F811
    a, b = two
    plugin = _plugin(shell)
    plugin._set_actions_enabled(False)  # as while a run is going on
    plugin.runner = type("R", (), {"isRunning": staticmethod(lambda: True)})()
    shell.viewer.switch_to(a)
    assert not plugin.ribbon.tcbf_button.isEnabled()
    plugin.runner = None


def test_a_closed_dataset_and_its_solver_are_freed_after_a_real_run(shell, qtbot):  # noqa: F811
    """A finished runner (a child of the plugin) held its job state and data for good;
    a closed dataset and its solver must be gone."""
    import gc
    import weakref

    from ptydy.testing import disk_datacube

    plugin = _plugin(shell)
    viewer = shell.viewer
    dc = disk_datacube()[0]
    viewer.set_datacube(dc)
    viewer.set_detector_shape("Circle")
    plugin.config.device = "cpu"
    plugin._run_simple_menu("tcBF")
    qtbot.waitUntil(lambda: not plugin.busy and plugin._last_result is not None,
                    timeout=120000)
    qtbot.wait(20)
    refs = [weakref.ref(dc), weakref.ref(plugin.job_state.solver)]
    del dc
    viewer.close_all()
    qtbot.wait(20)  # deleteLater of the runner and the workers' signals
    gc.collect()
    assert [r() for r in refs] == [None, None]
