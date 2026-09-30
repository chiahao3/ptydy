"""The fast-acbf dashboard's views: side views, depth stack, ortho, history, panel."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("pytestqt")

from ptydy.plugins.fast_acbf.config import FastAcbfConfig  # noqa: E402
from ptydy.plugins.fast_acbf.dialogs import FastAcbfDashboard  # noqa: E402
from ptydy.plugins.fast_acbf.solver_job import DepthStackJob  # noqa: E402


def _result(cfg, command="manual", **extra):
    rng = np.random.default_rng(0)
    probe = (rng.random((16, 16)) + 1j * rng.random((16, 16))).astype(np.complex64)
    chi = np.full((8, 8), np.nan, np.float32)
    chi[2:6, 2:6] = 1.5
    rows, cols = np.nonzero(np.isfinite(chi))
    return {"image": rng.random((12, 20)), "probe_complex": probe, "probe": np.abs(probe),
            "probe_pixel_size": 0.3, "chi": chi, "chi_pixel_size": 0.05,
            "shifts_yx": rng.normal(size=(len(rows), 2)), "bf_rows": rows, "bf_cols": cols,
            "command": command, "config": cfg, "metric_text": "1", "mode": cfg.mode, **extra}


def _stack_result(cfg, n=5):
    rng = np.random.default_rng(1)
    return {**_result(cfg, "depth_stack"), "stack": rng.random((n, 12, 20)).astype(np.float32),
            "stack_c10": 50.0 + 20.0 * (np.arange(n) - n // 2),
            "probe_stack": (rng.random((n, 16, 16)) + 0j).astype(np.complex64),
            "stack_step": 20.0}


@pytest.fixture
def dash(qtbot):
    d = FastAcbfDashboard(FastAcbfConfig(scan_step_angstrom=1.0, upscale=1.0))
    qtbot.addWidget(d)
    d.show()
    return d


def test_history_is_read_only_and_double_click_asks_to_restore(dash):
    from PySide6.QtWidgets import QAbstractItemView

    cfg = dash.config.copy()
    cfg.aberrations = {"C10": -30.0, "C12a": 4.0}
    cfg.rotation_deg = 12.0
    dash.set_result(_result(cfg))
    dash.set_result(_result(dash.config.copy()))
    assert dash.table.editTriggers() == QAbstractItemView.EditTrigger.NoEditTriggers
    asked = []
    dash.restore_requested.connect(lambda row, state: asked.append((row, state)))
    dash.table.cellDoubleClicked.emit(0, 2)
    assert asked == [(0, {"aberrations": {"C10": -30.0, "C12a": 4.0}, "rotation_deg": 12.0,
                          "flipud": False, "fliplr": False, "transpose": False})]


def test_side_views(dash):
    res = _result(dash.config)
    dash.set_result(res)
    assert dash.side_stack.currentWidget() is dash.side_pane
    np.testing.assert_allclose(dash.side_pane.raw, np.abs(res["probe_complex"]))
    assert dash.side_pane.pixel_size == 0.3
    dash.side_buttons.buttons["probe_int"].click()
    np.testing.assert_allclose(dash.side_pane.raw, np.abs(res["probe_complex"]) ** 2,
                               rtol=1e-6)
    dash.side_buttons.buttons["probe_complex"].click()
    assert np.iscomplexobj(dash.side_pane.raw)
    dash.side_buttons.buttons["chi"].click()
    assert dash.side_pane.raw.shape == (8, 8)  # cropped to the disk (4 px) + 2 px margin
    assert np.isnan(dash.side_pane.raw[0, 0]) and dash.side_pane.units == "A^-1"
    dash.side_buttons.buttons["shifts"].click()
    assert dash.side_stack.currentWidget() is dash.quiver
    assert len(dash.quiver.segments) == 2 * len(res["bf_rows"])  # 16 pixels, all drawn


def test_depth_stack_cache_slices_and_ortho(dash):
    runs = []
    dash.run_requested.connect(runs.append)
    dash.set_result(_result(dash.config))
    dash.slices_spin.setValue(5)
    dash.depth_buttons.buttons["3D"].click()  # no stack yet: asks for one
    assert isinstance(runs[-1], DepthStackJob) and runs[-1].n_slices == 5
    stack = _stack_result(dash.config)
    dash.set_result(stack)  # the worker's answer
    assert dash.depth_mode == "3D" and dash.stack_is_current()
    assert dash.slice_slider.maximum() == 4 and dash.slice_spin.value() == 2
    assert "cached" in dash.stack_label.text()
    np.testing.assert_array_equal(dash.recon_pane.raw, stack["stack"][2])
    levels = dash.recon_pane.image_item.getLevels()
    dash.slice_slider.setValue(4)
    np.testing.assert_array_equal(dash.recon_pane.raw, stack["stack"][4])
    np.testing.assert_allclose(dash.recon_pane.image_item.getLevels(), levels)  # one range
    np.testing.assert_allclose(dash.side_pane.raw, np.abs(stack["probe_stack"][4]))
    assert "Δ +40.0 Å" in dash.slice_label.text()
    assert dash.table.rowCount() == 1  # a stack is not a history step

    dash.ortho_btn.setChecked(True)
    assert dash.recon_stack.currentWidget() is dash.recon_ortho
    assert dash.side_stack.currentWidget() is dash.side_ortho
    assert dash.recon_ortho.img_xz.image.shape == (5, 20)  # z by x
    assert dash.recon_ortho.img_yz.image.shape == (12, 5)  # y by z
    dash.slice_spin.setValue(1)
    assert dash.recon_ortho.z == 1 and dash.side_ortho.z == 1

    n_runs = len(runs)
    dash.depth_buttons.buttons["2D"].click()
    dash.depth_buttons.buttons["3D"].click()  # cached: no new run
    assert len(runs) == n_runs
    dash.slices_spin.setValue(7)  # a different request: the cache is out of date
    assert not dash.stack_is_current() and "earlier" in dash.stack_label.text()


def test_rotated_detector_frame_output_ignores_the_fill(dash):
    from scipy import ndimage

    img = 100 + np.random.default_rng(2).normal(0, 1, (48, 48))
    rotated = ndimage.rotate(img, 30, reshape=False, order=1, cval=0.0)
    dash.set_result({**_result(dash.config), "image": rotated})
    lo, hi = dash.recon_pane.image_item.getLevels()
    assert dash.recon_pane.valid is not None and 90 < lo < hi < 110


def test_panel_flap_and_shortcut_action(dash):
    assert dash.left_panel.isVisible()
    dash.flap.click()
    assert not dash.left_panel.isVisible() and not dash.panel_action.isChecked()
    assert dash.flap.text() == "›"
    dash.panel_action.trigger()
    assert dash.left_panel.isVisible()


def test_new_dataset_clears_stack_and_history(dash):
    dash.set_result(_result(dash.config))
    dash.set_result(_stack_result(dash.config))
    dash.reset_for_new_dataset(FastAcbfConfig())
    assert dash.stack is None and dash.history == [] and dash.depth_mode == "2D"
    assert not dash.slice_row.isVisible()


def test_stack_levels_ignore_a_degenerate_slice():
    from ptydy.plugins.fast_acbf.dialogs.views import stack_levels

    stack = 0.97 + 0.02 * np.random.default_rng(4).random((21, 32, 32))
    stack[8, :, :] = 0.0
    stack[8, ::2, ::2] = 1.0  # zero-insert upscaling at C10 = 0: 3/4 of the slice empty
    lo, hi = stack_levels(stack)
    assert 0.96 < lo < hi < 1.0


def test_ortho_sections_are_drawn_where_their_axes_say(qtbot):
    from ptydy.plugins.fast_acbf.dialogs.views import OrthoView

    v = OrthoView()
    qtbot.addWidget(v)
    v.set_stack(np.random.default_rng(5).random((21, 64, 48)), step=1.0, pixel_size=1.0)
    xz = v.img_xz.mapRectToParent(v.img_xz.boundingRect())
    yz = v.img_yz.mapRectToParent(v.img_yz.boundingRect())
    assert (xz.width(), xz.height()) == pytest.approx((48, 21 * v.z_height))
    assert (yz.width(), yz.height()) == pytest.approx((21 * v.z_height, 64))
    assert v.caption.text() == "depth to scale"  # 21 slices, 1 px apart: fits as is
