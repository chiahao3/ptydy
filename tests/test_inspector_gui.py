"""The result inspector app, driven the way the user drives it (offscreen)."""

import os
import time
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["PTYDY_NO_PLUGINS"] = "1"

pytest.importorskip("pytestqt")
from PySide6 import QtCore  # noqa: E402

from ptydy.gui.workers import wait_all  # noqa: E402
from ptydy.recon import folder as fo  # noqa: E402
from ptydy.recon import views  # noqa: E402
from ptydy.recon.synthetic import log_line, write_recon_folder, write_v2_model  # noqa: E402

RUNS = Path(os.environ.get("PTYDY_TEST_RUNS", "no-test-runs"))
"""Real PtyRAD output folders for the ``data`` tests, which skip without them."""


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
def ins(shell):
    shell.inspector.settle_s = 0  # the synthetic files are complete when written
    shell.show_app("inspector")
    return shell.inspector


def settle(qtbot, ins, timeout=20.0):
    """Until nothing is being read or computed."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        wait_all(10000)
        qtbot.wait(10)
        if not ins.loader.busy() and QtCore.QThreadPool.globalInstance().activeThreadCount() == 0:
            qtbot.wait(10)
            return
    raise AssertionError("inspector never settled")


@pytest.fixture(params=["v1", "v2"])
def run(request, tmp_path):
    return write_recon_folder(tmp_path / f"run_{request.param}", version=request.param)


def test_timeline_buttons_are_drawn_icons(ins, run, qtbot):
    ins.open_path(run)
    settle(qtbot, ins)
    tl = ins.timeline
    for b in (tl.first_button, tl.prev_button, tl.play_button, tl.next_button, tl.last_button):
        assert not b.icon().isNull()
        assert b.toolButtonStyle() != QtCore.Qt.ToolButtonStyle.ToolButtonTextOnly  # icon drawn
        assert not any(ord(c) > 0x2000 for c in b.text())  # no emoji / symbol glyphs
    key = tl.play_button.icon().cacheKey()
    tl.set_playing(True)
    assert tl.play_button.icon().cacheKey() != key  # pause icon
    tl.set_playing(False)


def test_start_page_and_rail(shell, ins):
    assert "inspector" in shell.rail.actions_by_id
    shell.show_app("inspector")
    assert ins.pages.currentWidget() is ins.empty
    assert ins.main is None  # built on first use (start-up cost)


def test_open_folder_shows_latest_iteration_on_the_dashboard(shell, ins, run, qtbot):
    assert shell.inspect(str(run))
    settle(qtbot, ins)
    assert shell.current_app is ins and ins.pages.currentWidget() is ins.main
    assert ins.iterations == [5, 10, 15, 20]
    assert ins.model is not None and ins.model.niter == 20
    assert ins.timeline.iteration == 20
    ov = ins.views["overview"]
    assert ov.object_pane.raw is not None and ov.probe_pane.raw is not None
    assert len(ov.loss.iterations) == 20  # the log's per-iteration losses
    assert ov.facts.topLevelItemCount() > 5
    assert ins.header.state_chip.text().endswith("Finished")
    assert "PtyRAD" in ins.header.format_chip.text()
    assert ins.header.iteration.value.text() == "20 / 20"


def test_step_and_play_through_iterations(ins, run, qtbot):
    ins.open_path(run)
    settle(qtbot, ins)
    before = ins.views["overview"].object_pane.raw.copy()
    ins.timeline.step(-1)
    settle(qtbot, ins)
    assert ins.model.niter == 15
    assert not np.array_equal(before, ins.views["overview"].object_pane.raw)
    ins.timeline.speed.setValue(30)
    ins.timeline._go(0)
    settle(qtbot, ins)
    ins.timeline.set_playing(True)
    qtbot.waitUntil(lambda: not ins.timeline.playing, timeout=10000)
    settle(qtbot, ins)
    assert ins.model.niter == 20  # played to the end and stopped
    assert ins.loader.reads == 4  # each file read once
    assert ins.loader.params_shared >= 2  # later files reuse the run's params


def test_object_tab_controls(ins, run, qtbot):
    ins.open_path(run)
    settle(qtbot, ins)
    ins.show_tab("object")
    ov = ins.views["object"]
    m = ins.model
    y0, y1, x0, x1 = m.scan_bbox()
    assert ov.pane.raw.shape == (y1 - y0 + 1, x1 - x0 + 1)
    np.testing.assert_allclose(ov.pane.raw, m.obj_phase[0, :, y0:y1 + 1, x0:x1 + 1].sum(0),
                               rtol=1e-5)
    ov.set_fov("full")
    assert ov.pane.raw.shape == m.obj_phase.shape[2:]
    ov.set_quantity("amplitude")
    settle(qtbot, ins)  # read when it is first asked for
    assert ov.depth == "mean"  # PtyRAD's obja_zmean
    np.testing.assert_allclose(ov.pane.raw, m.obj_amp[0].mean(0), rtol=1e-5)
    ov.set_slice(2)
    assert ov.depth == "slice"
    np.testing.assert_array_equal(ov.pane.raw, m.obj_amp[0, 2])
    ov.set_quantity("complex")
    assert np.iscomplexobj(ov.pane.raw)
    ov.set_depth("ortho")
    assert ov.stack.currentWidget() is ov.ortho
    assert ov.ortho.stack.shape == m.obj_amp.shape[1:]
    ov.set_depth("sum")
    ov.set_quantity("phase")
    ov.set_fft(True)
    assert ov.pane.raw.shape == m.obj_phase.shape[2:] and ov.pane.units == "A^-1"


def test_object_depth_chips_follow_the_quantity(ins, run, qtbot):
    """Phase: depth sum or mean; amplitude: depth mean (the default) or product
    (PtyRAD's obja_zmean / obja_zprod); complex: the product of the transmissions. Each
    quantity keeps its own projection."""
    ins.open_path(run)
    settle(qtbot, ins)
    ins.show_tab("object")
    ov = ins.views["object"]
    m = ins.model
    chips = ov.depth_buttons[0]
    shown = lambda: [d for d, b in chips.buttons.items() if not b.isHidden()]  # noqa: E731
    assert ov.depth == "sum" and shown() == ["sum", "mean", "slice", "ortho"]
    ov.set_fov("full")
    ov.set_depth("mean")
    np.testing.assert_allclose(ov.pane.raw, m.obj_phase[0].mean(0), rtol=1e-5)
    ov.set_depth("sum")
    ov.set_quantity("amplitude")  # starts at its depth mean
    settle(qtbot, ins)  # read when it is first asked for
    assert ov.depth == "mean" and shown() == ["mean", "prod", "slice", "ortho"]
    np.testing.assert_allclose(ov.pane.raw, m.obj_amp[0].mean(0), rtol=1e-5)
    assert "mean of" in ov.pane.info.text()
    ov.set_quantity("phase")  # back to the phase's sum
    assert ov.depth == "sum"
    ov.set_quantity("amplitude")
    ov.set_depth("prod")
    ov.set_quantity("phase")
    assert ov.depth == "sum"
    ov.set_quantity("amplitude")  # the amplitude's projection is remembered
    assert ov.depth == "prod"
    ov.set_depth("mean")
    ov.set_quantity("complex")
    assert ov.depth == "prod" and shown() == ["prod", "slice", "ortho"]
    ov.set_depth("sum")  # any projection asked for: the quantity's own
    assert ov.depth == "prod"
    ov.set_quantity("amplitude")
    ov.set_change(True)
    settle(qtbot, ins)
    from ptydy.recon.model import open_model

    prev = open_model(ins.path_of(15))
    for how in ("mean", "prod"):
        ov.set_depth(how)
        expect = (getattr(ins.model.obj_amp[0], how)(0) - getattr(prev.obj_amp[0], how)(0))
        np.testing.assert_allclose(ov.pane.raw, expect, rtol=1e-4, atol=1e-6)


def test_object_change_since_the_previous_save(ins, run, qtbot):
    from ptydy.recon.model import open_model

    ins.open_path(run)
    settle(qtbot, ins)
    ins.show_tab("object")
    ov = ins.views["object"]
    ov.set_change(True)
    settle(qtbot, ins)  # the previous model is read if it is not cached yet
    now, prev = ins.model, open_model(ins.path_of(15))
    y0, y1, x0, x1 = now.scan_bbox()
    expect = (now.obj_phase - prev.obj_phase)[0, :, y0:y1 + 1, x0:x1 + 1].sum(0)
    np.testing.assert_allclose(ov.pane.raw, expect, rtol=1e-4, atol=1e-6)
    assert "since iter 15" in ov.pane.info.text()
    ins.show_iteration(5)  # the first save has nothing before it
    settle(qtbot, ins)
    assert "first saved" in ov.pane.info.text()


def test_probe_tab_spaces_modes_and_propagation(ins, run, qtbot):
    ins.open_path(run)
    settle(qtbot, ins)
    ins.show_tab("probe")
    pv = ins.views["probe"]
    m = ins.model
    np.testing.assert_allclose(pv.pane.raw, np.abs(m.probe[0]), rtol=1e-6)
    pv.set_space("fourier")
    assert pv.pane.units == "mrad"
    _, (y0, y1) = pv.pane.vb.viewRange()  # aspect-locked wide pane: y is the tight axis
    assert y1 - y0 < 0.9 * m.probe_shape[0]  # zoomed to the aperture
    pv.set_quantity("phase")
    assert np.isnan(pv.pane.raw).any()  # outside the aperture
    pv.set_mode(None)  # incoherent sum: amplitude only
    assert pv.quantity == "amplitude"
    assert pv.quantity_buttons.buttons["phase"].isEnabled()  # still clickable on Σ all
    pv.set_quantity("phase")  # -> the strongest mode's phase
    assert pv.mode == int(np.argmax((np.abs(m.probe) ** 2).sum((1, 2))))
    assert pv.strip.buttons[pv.mode].isChecked() and "strongest" in pv.pane.info.text()
    pv.set_mode(1)
    pv.set_space("real")
    pv.set_quantity("complex")
    np.testing.assert_allclose(pv.pane.raw, m.probe[1], rtol=1e-6)
    assert len(pv.strip.buttons) == m.n_pmodes + 1
    pv.set_mode(0)
    pv.set_depth("propagate")
    settle(qtbot, ins)
    assert pv.ortho.stack is not None and pv.ortho.stack.shape[1:] == m.probe_shape
    # the synthetic probe has C10 = +50 Å: focus 50 Å before the entrance plane
    assert pv.focus_z == pytest.approx(-50.0, abs=0.6 * abs(pv.prop_z[1] - pv.prop_z[0]) + 3)


def test_object_slice_slider(ins, run, qtbot):
    ins.open_path(run)
    settle(qtbot, ins)
    ins.show_tab("object")
    ov = ins.views["object"]
    m = ins.model
    nz = m.n_slices
    pane_slider, ortho_slider = ov.slice_sliders
    assert not ov.pane.control_row_visible(pane_slider)  # depth sum: no slice
    ov.set_depth("slice")
    assert ov.pane.control_row_visible(pane_slider)
    assert pane_slider.slider.maximum() == nz - 1
    pane_slider.slider.setValue(nz - 1)
    assert ov.slice == nz - 1
    y0, y1, x0, x1 = m.scan_bbox()
    np.testing.assert_allclose(ov.pane.raw, m.obj_phase[0, nz - 1, y0:y1 + 1, x0:x1 + 1],
                               rtol=1e-6)
    assert "Å" in pane_slider.label.text()  # where the slice is in z
    ov.set_depth("ortho")
    assert ov.ortho.control_row_visible(ortho_slider)
    assert ortho_slider.slider.value() == nz - 1
    ortho_slider.slider.setValue(1)
    assert ov.ortho.z == 1
    ov.ortho.z_changed.emit(0)  # a dragged handle moves the slider
    ov.ortho.z = 0
    assert ortho_slider.slider.value() == 0 and pane_slider.slider.value() == 0


def test_probe_propagation_slider_and_markers(ins, run, qtbot):
    ins.open_path(run)
    settle(qtbot, ins)
    ins.show_tab("probe")
    pv = ins.views["probe"]
    pv.set_depth("propagate")
    settle(qtbot, ins)
    z = pv.prop_z
    s = pv.z_slider
    assert s.slider.maximum() == len(z) - 1
    assert s.slider.value() == int(np.argmin(abs(z - pv.focus_z)))  # opens at the focus
    s.slider.setValue(3)
    assert pv.ortho.z == 3 and f"{z[3]:.4g}" in s.label.text()
    labels = {line.label.format for line in pv.z_lines if getattr(line, "label", None)}
    assert {"entrance", "exit", "focus"} <= labels
    assert "entrance" in pv.marker_legend.text()
    assert any(line.isVisible() for line in pv.z_lines)
    pv.markers.setChecked(False)
    assert not any(line.isVisible() for line in pv.z_lines)
    assert not any(r.isVisible() for r in pv.sample_regions)
    pv.markers.setChecked(True)
    assert any(r.isVisible() for r in pv.sample_regions)


def test_probe_propagation_runs_once_in_the_background(ins, run, qtbot, monkeypatch):
    """The planes, their focus and the levels come from one job, not the GUI thread, and are
    kept with the model."""
    import threading

    from ptydy.core.imaging import stack_levels
    from ptydy.gui.inspector import probe_view
    from ptydy.recon import probe as pr

    threads = []

    def spy(real):
        return lambda *a, **k: threads.append(threading.current_thread()) or real(*a, **k)

    monkeypatch.setattr(pr, "through_focus", spy(pr.through_focus))
    monkeypatch.setattr(probe_view, "stack_levels", spy(stack_levels))
    ins.open_path(run)
    settle(qtbot, ins)
    ins.show_tab("probe")
    pv = ins.views["probe"]
    pv.set_depth("propagate")
    settle(qtbot, ins)
    assert len(threads) == 2 and threading.main_thread() not in threads
    z = pv.prop_z
    assert (pv.prop.z0.value(), pv.prop.z1.value()) == pytest.approx((z[0], z[-1]), abs=0.06)
    np.testing.assert_allclose(pv.ortho.levels, stack_levels(pv.ortho.stack), rtol=1e-6)
    stack, last = pv.ortho.stack, ins.wanted
    pv.set_mode(1)
    settle(qtbot, ins)
    assert len(threads) == 4 and pv.ortho.stack is not stack
    pv.set_mode(0)  # the same model and mode again: kept
    assert pv.ortho.stack is stack or np.array_equal(pv.ortho.stack, stack)
    ins.show_iteration(ins.iterations[0])
    settle(qtbot, ins)
    assert len(threads) == 6
    ins.show_iteration(last)
    settle(qtbot, ins)
    assert len(threads) == 6 and np.array_equal(pv.ortho.stack, stack)
    pv.prop.steps.setValue(21)  # edited by hand: these planes, no automatic range
    settle(qtbot, ins)
    assert not pv.prop.auto.isChecked() and len(pv.prop_z) == 21 and len(threads) == 8
    for n in (22, 23, 24, 25):  # every range tried is a stack: only the last ones stay
        pv.prop.steps.setValue(n)
        settle(qtbot, ins)
    kept = [k[2] for k in ins.model.derived if k[0] == "propagation"]
    assert kept == [22, 23, 24, 25]


def test_probe_display_follows_the_quantity(ins, run, qtbot):
    from ptydy.core.imaging import Scaling
    from ptydy.gui.widgets.image_pane import CYCLIC, GRAY_2PI

    ins.open_path(run)
    settle(qtbot, ins)
    ins.show_tab("probe")
    pv = ins.views["probe"]
    pane = pv.pane
    pane.set_scaling(Scaling.SQRT)
    pane.set_fixed_levels(0.0, 0.1)  # the user's amplitude range
    pv.set_quantity("phase")
    assert pane.cmap == CYCLIC and pane.autoscale  # the phase's own display
    assert pane.scale_buttons.current() is Scaling.LINEAR
    assert pane.effective_scaling() is Scaling.LINEAR
    pv.set_space("fourier")
    assert pane.cmap == GRAY_2PI
    pv.set_space("real")
    pv.set_quantity("amplitude")
    assert pane.scaling is Scaling.SQRT and not pane.autoscale  # what the user had
    assert pane.image_item.getLevels() == pytest.approx((0.0, 0.1))
    pv.set_quantity("intensity")
    assert pane.scaling is Scaling.LINEAR and pane.autoscale  # intensity's default


def test_object_display_follows_the_quantity(ins, run, qtbot):
    from ptydy.core.imaging import Scaling

    ins.open_path(run)
    settle(qtbot, ins)
    ins.show_tab("object")
    ov = ins.views["object"]
    ov.set_quantity("amplitude")
    ov.pane.set_scaling(Scaling.LOG)
    ov.set_quantity("phase")
    assert ov.pane.scaling is Scaling.LINEAR
    ov.set_quantity("amplitude")
    assert ov.pane.scaling is Scaling.LOG


def test_only_the_probe_phase_is_linear_only(ins, run, qtbot):
    """Log / Sqrt clip negative values everywhere, except on a probe phase (an angle)."""
    from ptydy.core.imaging import Scaling

    ins.open_path(run)
    settle(qtbot, ins)
    ins.show_tab("probe")
    pv = ins.views["probe"]
    pv.set_quantity("phase")
    pv.pane.set_colormap("gray")  # not wrapped: still linear only
    assert pv.pane.effective_scaling() is Scaling.LINEAR
    assert not pv.pane.scale_buttons.buttons[Scaling.SQRT].isEnabled()
    pv.set_quantity("amplitude")
    assert pv.pane.scale_buttons.buttons[Scaling.SQRT].isEnabled()
    ins.show_tab("object")
    ov = ins.views["object"]
    ov.set_quantity("phase")
    ov.pane.set_scaling(Scaling.SQRT)  # a signed object phase can be square-rooted
    assert ov.pane.effective_scaling() is Scaling.SQRT


def test_residual_range_holds_on_a_new_fit(ins, run, qtbot):
    """The first residual map, and that of every later fit, is drawn on the range chosen."""
    ins.open_path(run)
    settle(qtbot, ins)
    ins.fit_aberrations()
    settle(qtbot, ins)
    panel = ins.views["probe"].aberrations
    assert panel.map == "residual"
    levels = panel.fit_pane.image_item.getLevels
    np.testing.assert_allclose(levels(), (-np.pi / 4, np.pi / 4))
    panel.set_residual_range(0.1)
    first = panel.result
    panel.fit_now()
    settle(qtbot, ins)
    assert panel.result is not first
    np.testing.assert_allclose(levels(), (-0.1, 0.1))


def test_aberration_maps_saved_probe_chi_and_residual(ins, run, qtbot):
    ins.open_path(run)
    settle(qtbot, ins)
    ins.fit_aberrations()
    settle(qtbot, ins)
    panel = ins.views["probe"].aberrations
    fit = panel.result
    crop = panel.crop
    # the saved probe's phase is always shown
    np.testing.assert_allclose(panel.probe_pane.raw, fit.measured[crop], equal_nan=True)
    assert panel.probe_pane.colorbar is not None and panel.probe_pane.footer.isVisible()
    assert panel.fit_pane.colorbar is not None
    panel.set_map("chi")
    chi = np.where(fit.support, fit.chi, np.nan)[crop]
    np.testing.assert_allclose(panel.fit_pane.raw, chi, equal_nan=True)
    assert panel.fit_pane.colorbar.levels() == pytest.approx((0, 2 * np.pi))
    panel.set_map("residual")
    np.testing.assert_allclose(panel.fit_pane.raw, fit.residual[crop], equal_nan=True)
    lo, hi = panel.fit_pane.colorbar.levels()
    assert lo == pytest.approx(-hi) and hi == pytest.approx(np.pi / 4)  # fixed, symmetric
    panel.set_residual_range(np.pi)
    assert panel.fit_pane.colorbar.levels() == pytest.approx((-np.pi, np.pi))
    assert panel.fit_pane.value_units == "rad"
    text = panel.verdict.text()
    assert "Maréchal" in text and f"{fit.phase_rms:.3f}" in text


def test_aberration_fit_from_the_ribbon(ins, run, qtbot):
    ins.open_path(run)
    settle(qtbot, ins)
    ins.fit_aberrations()
    settle(qtbot, ins)
    panel = ins.views["probe"].aberrations
    assert panel.isVisible() and panel.result is not None
    c = panel.result.coefficients
    # the synthetic probe: C10 = 50, C12a = 8, C12b = -5 Å (make_stem_probe convention)
    assert c["C10"] == pytest.approx(50.0, abs=0.5)
    assert c["C12a"] == pytest.approx(8.0, abs=0.5) and c["C12b"] == pytest.approx(-5.0, abs=0.5)
    assert panel.table.rowCount() == len(c)
    panel.copy_yaml()
    from PySide6 import QtWidgets

    assert "C10: 50" in QtWidgets.QApplication.clipboard().text()


def _table_names(panel):
    t = panel.table
    return [t.item(r, 0).text() for r in range(t.rowCount())]


def test_aberration_tilt_and_global_phase_shown_on_request(ins, run, qtbot):
    """The fit always removes the tilt and global phase; the box only shows them (in the
    table, and added back to both maps)."""
    ins.open_path(run)
    settle(qtbot, ins)
    ins.fit_aberrations()
    settle(qtbot, ins)
    panel = ins.views["probe"].aberrations
    fit, crop, box = panel.result, panel.crop, panel.tilt_box
    assert not box.isChecked()
    tip = box.toolTip().lower()
    assert "always remove" in tip and "display only" in tip
    assert _table_names(panel) == list(fit.coefficients)
    yaml = fit.as_ptyrad_yaml()
    box.setChecked(True)
    assert panel.result is fit  # no refit
    assert _table_names(panel) == [*fit.coefficients, "C01a", "C01b", "φ0 (rad)"]
    np.testing.assert_allclose(panel.probe_pane.raw, fit.saved_phase(tilt=True)[crop],
                               equal_nan=True)
    assert "as saved" in panel.probe_pane.info.text()
    panel.set_map("chi")
    np.testing.assert_allclose(panel.fit_pane.raw, fit.fitted_phase(tilt=True)[crop],
                               equal_nan=True)
    assert "tilt" in panel.fit_pane.title.text()
    panel.set_map("residual")
    np.testing.assert_allclose(panel.fit_pane.raw, fit.residual[crop], equal_nan=True)
    panel.copy_yaml()
    from PySide6 import QtWidgets

    assert QtWidgets.QApplication.clipboard().text() == yaml  # never the tilt
    box.setChecked(False)
    assert _table_names(panel) == list(fit.coefficients)
    np.testing.assert_allclose(panel.probe_pane.raw, fit.saved_phase()[crop], equal_nan=True)
    assert "removed" in panel.probe_pane.info.text()
    panel.set_map("chi")
    np.testing.assert_allclose(panel.fit_pane.raw, fit.fitted_phase()[crop], equal_nan=True)


def test_aberration_track_tab_signed_cartesian(ins, run, qtbot):
    """Track over iterations is its own tab: signed Cartesian coefficients up to *Show
    order* (2 by default), fitted at the Fit tab's order (so they match the table)."""
    ins.open_path(run)
    settle(qtbot, ins)
    ins.fit_aberrations()
    settle(qtbot, ins)
    panel = ins.views["probe"].aberrations
    tabs = panel.tabs
    assert [tabs.tabText(i) for i in range(tabs.count())] == ["Fit", "Track"]
    assert tabs.currentIndex() == 0 and not panel.track_plot.isVisible()
    assert panel.track_order.value() == 2
    tabs.setCurrentIndex(1)  # opening the tab tracks
    settle(qtbot, ins)
    assert panel.track_plot.isVisible()
    assert sorted(panel.track_result) == ins.iterations
    assert panel.track_fit_order == panel.order.value() == 3
    # the synthetic probe: C10 = 50, C12a = 8, C12b = -5 Å; signed, not magnitudes
    for v in panel.track_result.values():
        assert v["C10"] == pytest.approx(50.0, abs=1)
        assert v["C12b"] == pytest.approx(-5.0, abs=1)
    assert list(panel.track_curves) == ["C10", "C12a", "C12b", "C21a", "C21b", "C23a",
                                        "C23b"]
    _, ys = panel.track_curves["C12b"].getData()
    assert np.all(ys < 0)
    result = panel.track_result
    panel.track_order.setValue(1)  # fewer terms: no refit
    settle(qtbot, ins)
    assert panel.track_result is result
    assert list(panel.track_curves) == ["C10", "C12a", "C12b"]
    panel.track_order.setValue(4)  # above the fitted order: refit at 4
    settle(qtbot, ins)
    assert panel.track_fit_order == 4
    assert "C41a" in panel.track_curves and "C45b" in panel.track_curves


def test_v2_parametric_probe_shows_ptyrad_coefficients(ins, tmp_path, qtbot):
    d = tmp_path / "ab"
    write_recon_folder(d, version="v2", iterations=(5, 10), probe_type="parametric")
    ins.open_path(d)
    settle(qtbot, ins)
    ins.fit_aberrations()
    settle(qtbot, ins)
    t = ins.views["probe"].aberrations.table
    headers = [t.horizontalHeaderItem(i).text() for i in range(t.columnCount())]
    assert headers[-1] == "PtyRAD (Å)"
    row = next(r for r in range(t.rowCount()) if t.item(r, 0).text() == "C10")
    assert float(t.item(row, len(headers) - 1).text()) == pytest.approx(50.0)


def test_positions_tab(ins, run, qtbot):
    ins.open_path(run)
    settle(qtbot, ins)
    ins.show_tab("positions")
    pv = ins.views["positions"]
    settle(qtbot, ins)
    assert pv.result is not None and pv.result["rms"] is not None  # v2 initial / v1 first model
    assert "RMS" in pv.stats.text()
    x, y = pv.dots.getData()
    pos = ins.model.probe_positions(used_only=True) + 0.5
    np.testing.assert_allclose(np.sort(x), np.sort(pos[:, 1]))  # all 36: under the limit
    assert len(x) == 36 and pv.dots.isVisible()
    pv.most.setValue(9)  # 6 x 6 raster: every 2nd row and column
    x, y = pv.dots.getData()
    assert len(x) == 9 and "every 2nd" in pv.stats.text()
    # coloured by scan order (as PtyRAD's scan-position figure): every kept dot its own
    assert len({p.brush().color().name() for p in pv.dots.points()}) == 9
    # the scan arrow (PtyRAD's): from the first position to the 10th, with the dots
    x0, y0, x1, y1 = pv.arrow_ends
    assert (y0, x0) == pytest.approx(tuple(pos[0])) and (y1, x1) == pytest.approx(tuple(pos[9]))
    assert pv.arrow.isVisible() and pv.arrow_head.isVisible()
    # the head (screen-sized) sits at the 10th position and points away from the first
    vb = pv.plot.getViewBox()
    tip = vb.mapViewToScene(QtCore.QPointF(x1, y1))
    base = vb.mapViewToScene(QtCore.QPointF(x0, y0))
    head = pv.arrow_head.mapToScene(pv.arrow_head.boundingRect().center())
    dist = lambda a, b: np.hypot(a.x() - b.x(), a.y() - b.y())  # noqa: E731
    assert dist(pv.arrow_head.scenePos(), tip) < 1e-6
    assert dist(head, base) < dist(tip, base)
    pv.show_dots.setChecked(False)
    assert not pv.dots.isVisible() and not pv.arrow.isVisible() and not pv.arrow_head.isVisible()
    pv.show_dots.setChecked(True)
    assert pv.dots.isVisible() and pv.arrow.isVisible()


def test_positions_reference_units_and_range(ins, run, qtbot):
    """Reference positions on demand; axes in px or Å; one view range for the whole run
    (PtyRAD's: the reference positions ± 10 px), kept while stepping through iterations."""
    ins.open_path(run)
    settle(qtbot, ins)
    ins.show_tab("positions")
    pv = ins.views["positions"]
    settle(qtbot, ins)
    m = ins.model
    assert not pv.show_ref.isChecked() and not pv.ref.isVisible()
    colours = lambda item: {p.brush().color().name() for p in item.points()}  # noqa: E731
    assert len(colours(pv.dots)) == 36  # alone: scan order (viridis)
    pv.show_ref.setChecked(True)
    x, y = pv.ref.getData()
    ref = pv.result["reference_positions"] + 0.5
    assert pv.ref.isVisible() and len(x) == 36
    np.testing.assert_allclose(np.sort(x), np.sort(ref[:, 1]))
    # with the reference: PtyRAD's colours, initial C0 and optimised C1
    assert colours(pv.ref) == {"#1f77b4"} and colours(pv.dots) == {"#ff7f0e"}
    pv.show_dots.setChecked(False)  # the reference alone stays C0
    assert colours(pv.ref) == {"#1f77b4"} and not pv.dots.isVisible()
    pv.show_dots.setChecked(True)
    pv.show_ref.setChecked(False)
    assert not pv.ref.isVisible() and len(colours(pv.dots)) == 36

    assert pv.units == "px" and "px" in pv.plot.getAxis("bottom").labelText
    pv.unit_buttons.picked.emit("A")
    assert "Å" in pv.plot.getAxis("bottom").labelText
    assert pv.plot.getAxis("left").scale == pytest.approx(m.dx)
    assert "Å" in pv.stats.text()
    pv.unit_buttons.picked.emit("px")
    assert pv.plot.getAxis("bottom").scale == 1.0 and "Å" not in pv.stats.text()

    vb = pv.plot.getViewBox()
    (x0, x1), (y0, y1) = vb.viewRange()
    lo, hi = ref.min(0) - 10, ref.max(0) + 10
    assert x0 <= lo[1] + 1e-6 and x1 >= hi[1] - 1e-6 and y0 <= lo[0] + 1e-6 and y1 >= hi[0] - 1e-6
    assert min(x1 - x0, y1 - y0) < m.object_shape[-1]  # the scan, not the whole canvas
    before = [v for axis in vb.viewRange() for v in axis]
    ins.timeline.step(-1)
    settle(qtbot, ins)
    assert pv.model.niter != m.niter
    assert [v for axis in vb.viewRange() for v in axis] == pytest.approx(before)
    pv.range_buttons.picked.emit("object")
    (x0, x1), (y0, y1) = vb.viewRange()
    assert x1 - x0 >= m.object_shape[-1] - 1 and y1 - y0 >= m.object_shape[-2] - 1


def test_figures_tab_saved_and_drawn(ins, run, qtbot):
    ins.open_path(run)
    settle(qtbot, ins)
    ins.show_tab("figures")
    fv = ins.views["figures"]
    assert fv.saved_root.childCount() == 3
    assert fv.select("saved", "summary_loss")
    assert fv.shown[2].endswith("summary_loss_iter0020.png")
    ins.timeline.step(-1)
    settle(qtbot, ins)
    assert fv.shown[2].endswith("summary_loss_iter0015.png")  # follows the iteration bar
    assert fv.select("saved", "summary_pos_grouping")  # drawn once: no iteration
    if fv.drawn_root.childCount():
        assert fv.select("drawn", "loss")
        qtbot.waitUntil(lambda: fv.shown is not None, timeout=20000)
        assert fv.image.image.shape[2] == 4


def test_metadata_tab_filter_and_raw_listing(ins, run, qtbot):
    ins.open_path(run)
    settle(qtbot, ins)
    ins.show_tab("metadata")
    mv = ins.views["metadata"]
    assert mv.apply_filter("NITER" if "v1" in str(run) else "niter") >= 1
    mv.raw_root.setExpanded(True)
    assert mv.raw_root.childCount() > 3
    assert mv.apply_filter("crop_pos") >= 1  # the raw listing (and v1: model_attributes)
    assert mv.apply_filter("") == 0


def test_log_tab_whole_log_with_line_numbers(ins, tmp_path, qtbot):
    run = write_recon_folder(tmp_path / "long", version="v2", iterations=(5,))
    log = next(run.glob("*_ptyrad_log.txt"))
    head = ["2026-10-13 01:18:27,140 - Selected GPU device: cuda:0 (NVIDIA RTX 5000 Ada Generation)"]
    log.write_text("\n".join(head + [log_line(i, 0.5) for i in range(1, 1501)]) + "\n")
    ins.open_path(run)
    settle(qtbot, ins)
    ins.show_tab("log")
    lv = ins.views["log"]
    assert lv.text.blockCount() >= 1501  # the whole log, not its end
    assert lv.text.toPlainText().splitlines()[0].startswith("2026-10-13 01:18:27,140")
    assert lv.text.gutter_width() > 0  # line numbers
    assert lv.find("Iter: 1000,") and lv.text.textCursor().blockNumber() == 1000
    facts = ins.views["overview"].facts
    rows = {facts.topLevelItem(i).text(0): facts.topLevelItem(i).text(1)
            for i in range(facts.topLevelItemCount())}
    assert rows["Device"] == "NVIDIA RTX 5000 Ada Generation (cuda:0)"


def test_params_tab_shows_the_file_and_the_saved_params(ins, run, qtbot):
    ins.open_path(run)
    settle(qtbot, ins)
    ins.show_tab("params")
    pv = ins.views["params"]
    assert pv.source == "file" and "# demo params" in pv.text.toPlainText()
    assert pv.text.gutter_width() > 0
    pv.set_source("model")
    text = pv.text.toPlainText()
    assert ("NITER" in text) if "v1" in str(run) else ("niter" in text)


def test_live_run_follows_new_models_and_log(ins, tmp_path, qtbot):
    run = write_recon_folder(tmp_path / "live", version="v2", iterations=(5,), finished=False)
    ins.open_path(run)
    settle(qtbot, ins)
    assert ins.status.state == fo.RUNNING
    assert ins.timeline.follow_button.isVisible() and ins.timeline.following
    ins.folder.settle_s = 0
    write_v2_model(run / "model_iter0010.hdf5", iteration=10)
    log = next(run.glob("*_ptyrad_log.txt"))
    with open(log, "a") as f:
        f.write("\n".join(log_line(i, 0.35) for i in range(6, 11)) + "\n")
    ins.refresh()
    settle(qtbot, ins)
    assert ins.iterations == [5, 10] and ins.model.niter == 10
    assert ins.header.iteration.value.text() == "10 / 20"
    assert len(ins.views["overview"].loss.iterations) == 10
    # looking back stops following
    ins.timeline.step(-1)
    settle(qtbot, ins)
    assert not ins.timeline.following and ins.model.niter == 5
    write_v2_model(run / "model_iter0015.hdf5", iteration=15)
    ins.refresh()
    settle(qtbot, ins)
    assert ins.iterations == [5, 10, 15] and ins.model.niter == 5
    with open(log, "a") as f:
        f.write("2026 - ### The PtyRADSolver is finished in 9 sec ###\n")
    ins.refresh()
    assert ins.status.state == fo.FINISHED and not ins.timeline.follow_button.isVisible()


def test_run_whose_model_cannot_be_read_says_why(ins, tmp_path, qtbot):
    import h5py

    old = write_recon_folder(tmp_path / "old", version="v2", iterations=(5, 10))
    for p in old.glob("model_iter*.hdf5"):
        with h5py.File(p, "w") as f:
            f["dp"] = np.zeros(4)
    ins.open_path(old)
    settle(qtbot, ins)
    ov = ins.views["overview"]
    assert ins.model is None
    assert ov.problem.isVisible() and "is not a PtyRAD model file" in ov.problem.text()
    assert "NotAPtyradModel" not in ov.problem.text()
    ins.refresh()
    assert ov.problem.isVisible()  # stays while the folder is polled
    ins.open_path(write_recon_folder(tmp_path / "new", version="v2", iterations=(5,)))
    settle(qtbot, ins)
    assert ins.model is not None and not ov.problem.isVisible()


def test_folder_of_runs(ins, tmp_path, qtbot):
    write_recon_folder(tmp_path / "out" / "a", version="v1", iterations=(5,))
    write_recon_folder(tmp_path / "out" / "b", version="v2", iterations=(5, 10))
    ins.open_path(tmp_path / "out")
    settle(qtbot, ins)
    assert ins.runs.isVisible() and ins.runs.tree.topLevelItemCount() == 2
    target = next(r.path for r in ins.runs.runs if r.path.name == "a")
    ins.runs.run_selected.emit(str(target))
    settle(qtbot, ins)
    assert ins.folder.path == target and ins.model.format == "ptyrad-v1"
    assert ins.runs.isVisible()


def test_a_folder_of_runs_is_listed_in_the_background(ins, tmp_path, qtbot, monkeypatch):
    """find_runs builds every run's state (10.8 s for 62 runs on the cluster disk): it ran
    on the GUI thread. Now the panel says it is looking, the window stays usable, and the
    newest run opens when the list is in, unless the user opened another run meanwhile."""
    import threading

    write_recon_folder(tmp_path / "out" / "a", version="v1", iterations=(5,))
    newest = write_recon_folder(tmp_path / "out" / "b", version="v2", iterations=(5, 10))
    os.utime(newest / "model_iter0010.hdf5")  # the newest file
    lone = write_v2_model(tmp_path / "lone.hdf5")
    gate, threads, real = threading.Event(), [], fo.find_runs

    def slow(*a, **k):
        threads.append(threading.current_thread())
        gate.wait(10)
        return real(*a, **k)

    monkeypatch.setattr(fo, "find_runs", slow)
    try:
        assert ins.open_path(tmp_path / "out")  # returns while the folder is listed
        assert ins.runs.isVisible() and "Looking" in ins.runs.root_label.text()
    finally:
        gate.set()
    settle(qtbot, ins)
    assert threading.main_thread() not in threads
    assert ins.runs.tree.topLevelItemCount() == 2 and ins.current.path == newest

    gate.clear()
    ins.close_all()
    ins.open_path(tmp_path / "out")
    ins.open_path(lone)  # the user opens something else while the list comes in
    gate.set()
    settle(qtbot, ins)
    assert ins.current.path == lone and ins.runs.tree.topLevelItemCount() == 2

    gate.clear()
    ins.close_all()
    ins.open_path(tmp_path / "out")
    ins.close_all()  # closed before the list came in: it is dropped
    gate.set()
    settle(qtbot, ins)
    assert ins.current is None and ins.pages.currentWidget() is ins.empty


def test_single_model_file_and_routing(shell, ins, tmp_path, qtbot):
    lone = write_v2_model(tmp_path / "result.hdf5")  # no iteration in the name
    shell.open_path(str(lone))
    settle(qtbot, ins)
    assert shell.current_app is ins and ins.model is not None and ins.folder is None
    run = write_recon_folder(tmp_path / "r", version="v1")
    shell.open_paths([str(run / "model_iter0010.hdf5")])  # a dropped file: its folder, that iteration
    settle(qtbot, ins)
    assert ins.folder is not None and ins.model.niter == 10 and ins.iterations == [5, 10, 15, 20]
    assert str(Path(run).resolve()) in ins.recent()[0] or str(run) in ins.recent()[0]


def test_dataset_still_goes_to_the_viewer(shell, ins, tmp_path):
    p = tmp_path / "data.npy"
    np.save(p, np.zeros((4, 4, 8, 8), np.float32))
    shell.open_paths([str(p)])
    assert shell.current_app is shell.viewer


@pytest.mark.parametrize("dataset_first", [True, False])
def test_a_mixed_drop_opens_each_file_in_its_app(shell, ins, tmp_path, qtbot, dataset_first):
    """Datasets and PtyRAD outputs dropped together: each goes to the app that reads it
    (the first path used to decide for all: the others were dropped or failed)."""
    data = tmp_path / "data.npy"
    np.save(data, np.zeros((4, 4, 8, 8), np.float32))
    run = write_recon_folder(tmp_path / "r", version="v2")
    paths = [str(data), str(run)] if dataset_first else [str(run), str(data)]
    shell.open_paths(paths)
    qtbot.waitUntil(lambda: shell.viewer.datacube is not None, timeout=10000)
    settle(qtbot, ins)
    assert len(ins.open_runs) == 1 and len(shell.viewer.open_datasets) == 1
    # the app of the last kind of file opened is on screen
    assert shell.current_app is (ins if dataset_first else shell.viewer)


def test_recent_runs_that_are_gone_are_dropped(ins, run, tmp_path):
    from ptydy.gui.inspector.app import RECENT_KEY

    ins.settings.setValue(RECENT_KEY, [str(tmp_path / "pruned_run"), str(run)])
    assert ins.recent() == [str(run)]
    assert ins.settings.value(RECENT_KEY) == [str(run)]


def test_not_ptyrad_is_reported(ins, tmp_path):
    p = tmp_path / "x.txt"
    p.write_text("hi")
    assert not ins.open_path(p)
    assert "not a PtyRAD" in ins.empty.message.text()


def test_close_run(ins, run, qtbot):
    ins.open_path(run)
    settle(qtbot, ins)
    ins.close_run()
    assert ins.pages.currentWidget() is ins.empty and ins.model is None
    assert ins.empty.recent_box.count() >= 1


@pytest.mark.data
@pytest.mark.parametrize("pattern", ["v1/*", "v2/*"])
def test_real_runs(ins, qtbot, pattern):
    hits = sorted(RUNS.glob(pattern))
    if not hits:
        pytest.skip(f"no run at PTYDY_TEST_RUNS/{pattern}")
    ins.open_path(hits[0])
    settle(qtbot, ins, timeout=60)
    # every saved model is listed (a pruned run may keep only its last one)
    saved = list(hits[0].glob("model_iter*.h*5"))
    assert ins.model is not None and len(ins.iterations) == len(saved) >= 1
    for tab in ("object", "probe", "positions", "figures", "metadata", "log"):
        ins.show_tab(tab)
        settle(qtbot, ins, timeout=60)
    ins.fit_aberrations()
    settle(qtbot, ins, timeout=60)
    assert ins.views["probe"].aberrations.result is not None


def test_aberration_track_follows_the_run(ins, tmp_path, qtbot):
    """With the Track tab open, opening another run tracks that run's iterations."""
    a = write_recon_folder(tmp_path / "a", iterations=(5, 10))
    b = write_recon_folder(tmp_path / "b", iterations=(3, 6, 9))
    ins.open_path(a)
    settle(qtbot, ins)
    ins.fit_aberrations()
    settle(qtbot, ins)
    panel = ins.views["probe"].aberrations
    panel.tabs.setCurrentIndex(1)
    settle(qtbot, ins)
    assert sorted(panel.track_result) == [5, 10]
    ins.open_path(b)
    settle(qtbot, ins)
    assert sorted(panel.track_result) == [3, 6, 9]


# ---------------------------------------------------------------------- object FFT k space
def _object_fft(ins, run, qtbot):
    ins.open_path(run)
    settle(qtbot, ins)
    ins.show_tab("object")
    ov = ins.views["object"]
    ov.set_fft(True)
    return ov, ins.model


def test_object_fft_readout_shows_k_and_mrad(ins, run, qtbot):
    from ptydy.core.units import electron_wavelength

    ov, m = _object_fft(ins, run, qtbot)
    n = ov.pane.raw.shape[1]
    ov.pane.show_value_at(n // 2 + 3, n // 2 + 4)  # 5 pixels from zero frequency
    k = 5 / (n * m.dx)
    text = ov.pane.k_readout.text()
    assert ov.pane.k_readout.isVisibleTo(ov.pane)  # its own line, under the readout
    assert "Å⁻¹" not in ov.pane.readout.text()
    assert f"|k| {k:.4g} Å⁻¹" in text
    assert f"d {1 / k:.4g} Å" in text  # d = 1 / |k|
    assert f"{k * electron_wavelength(m.kv) * 1e3:.4g} mrad" in text
    ov.set_fft(False)  # the image itself: no k
    ov.pane.show_value_at(3, 4)
    assert "Å⁻¹" not in ov.pane.k_readout.text()
    assert not ov.pane.k_readout.isVisibleTo(ov.pane)  # no k space: no second line


def test_object_fft_alpha_rings(ins, run, qtbot):
    """α and 2α rings on the object FFT, each toggled; the Rings row is there only while
    the FFT is shown, and the rings sit at k = α / λ and 2α / λ from zero frequency."""
    from ptydy.core.units import electron_wavelength

    ins.open_path(run)
    settle(qtbot, ins)
    ins.show_tab("object")
    ov = ins.views["object"]
    m = ins.model
    assert not ov.pane.control_row_visible(ov.rings_row)  # the image: no rings row
    ov.set_fft(True)
    assert ov.pane.control_row_visible(ov.rings_row)
    alpha, two = ov.ring_buttons["alpha"], ov.ring_buttons["2alpha"]
    assert alpha.isEnabled() and two.isEnabled()
    assert not alpha.isChecked() and not two.isChecked()  # off until asked for
    assert not any(e.isVisible() for e, _ in ov.ring_items.values())
    alpha.setChecked(True)
    ellipse, label = ov.ring_items["alpha"]
    assert ellipse.isVisible() and label.isVisible()
    assert not ov.ring_items["2alpha"][0].isVisible()
    n = ov.pane.raw.shape[1]
    r = m.conv_angle * 1e-3 / electron_wavelength(m.kv) * (n * m.dx)  # k_α / dk, pixels
    rect = ellipse.rect()
    assert rect.width() / 2 == pytest.approx(r, rel=1e-6)
    # centred on zero frequency: pixel n // 2, whose centre is n // 2 + 0.5 in the view
    assert rect.center().x() == pytest.approx(n // 2 + 0.5)
    assert rect.center().y() == pytest.approx(n // 2 + 0.5)
    two.setChecked(True)
    assert ov.ring_items["2alpha"][0].rect().width() == pytest.approx(2 * rect.width())
    # the rings stay with the FFT through other changes, and go with it
    ov.set_quantity("amplitude")
    assert ellipse.isVisible()
    ov.set_fft(False)
    assert not ov.pane.control_row_visible(ov.rings_row)
    assert not any(e.isVisible() for e, _ in ov.ring_items.values())
    ov.set_fft(True)
    assert ellipse.isVisible() and alpha.isChecked()  # the choice is kept
    ov.set_depth("ortho")  # no FFT in the ortho view
    assert not any(e.isVisible() for e, _ in ov.ring_items.values())
    ov.set_depth("sum")
    ov.set_fft(True)
    # without the convergence angle there is nothing to draw
    m.conv_angle = None
    ov.show_model(m, ov.ctx)
    assert not alpha.isEnabled() and not two.isEnabled()
    assert not any(e.isVisible() for e, _ in ov.ring_items.values())
    assert "convergence" in alpha.toolTip().lower()


def test_the_amplitude_is_read_when_asked_for(ins, run, qtbot):
    """Stepping through the overview reads the phase alone (half of a model file); the
    amplitude chip reads the rest, and the steps after it read both."""
    ins.open_path(run)
    settle(qtbot, ins)
    m = ins.model
    assert m.has(["phase"]) and not m.has(["amp"])
    ins.show_tab("object")
    ov = ins.views["object"]
    ov.set_quantity("amplitude")
    assert ov.pane.raw is None and "reading the amplitude" in ov.pane.info.text()
    settle(qtbot, ins)
    assert ins.model is m and m.loaded  # the same model, completed
    np.testing.assert_allclose(ov.pane.raw, views.object_image(m, "amplitude", None, "mean"))
    ins.show_iteration(10)
    settle(qtbot, ins)
    assert ins.model.niter == 10 and ins.model.loaded and ov.pane.raw is not None


def test_the_amplitude_follows_once_the_object_tab_rests(ins, run, qtbot):
    ins.complete_timer.setInterval(1)
    ins.open_path(run)
    settle(qtbot, ins)
    shown = []
    ins.show_tab("object")
    ins.model_shown.connect(shown.append)
    qtbot.waitUntil(lambda: ins.model.loaded, timeout=5000)
    settle(qtbot, ins)
    assert shown == []  # nothing on screen changed: not drawn again
    ins.views["object"].set_quantity("amplitude")
    assert ins.views["object"].pane.raw is not None  # at once


def test_tabs_are_built_when_first_shown(ins, run, qtbot):
    ins.open_path(run)
    settle(qtbot, ins)
    assert set(ins.views.built) == {"overview"}
    ins.controls_action.setChecked(False)
    ins.show_tab("probe")
    assert set(ins.views.built) == {"overview", "probe"}
    assert ins.views["probe"].pane.raw is not None and ins.views["probe"].isVisible()
    assert not ins.views["probe"].pane.footer.isVisible()  # the ribbon's choice holds


def test_params_and_log_of_a_run_without_a_saved_model(ins, tmp_path, qtbot):
    """A run that just started, or failed before its first save: its parameters and its log
    are there, whichever tab is opened first."""
    run = write_recon_folder(tmp_path / "early", version="v2")
    for f in run.glob("model_iter*.hdf5"):
        f.unlink()
    ins.open_path(run)
    settle(qtbot, ins)
    assert ins.model is None and ins.folder is not None
    for key in ("log", "params", "figures", "object"):
        ins.show_tab(key)
        settle(qtbot, ins)
        assert ins.views.built[key].isVisible()
    assert ins.views["log"].text.toPlainText().strip()
    assert ins.views["params"].text.toPlainText().strip()


def test_ortho_levels_follow_the_iteration_and_the_display(ins, run, qtbot):
    """The kept levels are those of the stack on screen: another iteration, quantity or
    percentiles take their own."""
    from ptydy.core.imaging import stack_levels

    ins.open_path(run)
    settle(qtbot, ins)
    ins.show_tab("object")
    ov = ins.views["object"]
    ov.set_depth("ortho")
    seen = set()
    for it in ins.iterations[-1:0:-1]:
        ins.show_iteration(it)
        settle(qtbot, ins)
        for q in ("phase", "amplitude"):
            ov.set_quantity(q)
            ov.set_depth("ortho")
            settle(qtbot, ins)
            np.testing.assert_allclose(ov.ortho.levels, stack_levels(ov.ortho.stack), rtol=1e-6)
            seen.add(ov.ortho.levels)
    assert len(seen) > 2


def test_the_run_page_is_built_before_the_first_run(shell, run, qtbot, monkeypatch):
    """Shown empty, the inspector gets ready in the background and stays on its start page."""
    from ptydy.gui.inspector import app

    monkeypatch.delenv("PTYDY_NO_PRELOAD")
    monkeypatch.setattr(app, "WARM_UP_MS", 1)
    ins = shell.inspector
    ins.settle_s = 0
    shell.show_app("inspector")
    qtbot.waitUntil(lambda: ins.main is not None)
    assert ins.pages.currentWidget() is ins.empty
    ins.open_path(run)
    settle(qtbot, ins)
    assert ins.model is not None and ins.pages.currentWidget() is ins.main


def test_a_chip_clicked_while_an_iteration_is_read_keeps_that_read(ins, run, qtbot):
    """The object tab still shows the previous model then: its amplitude is not what to read."""
    ins.open_path(run)
    settle(qtbot, ins)
    ins.show_tab("object")
    ins.complete_timer.stop()
    first, last = ins.iterations[0], ins.iterations[-1]
    ins.show_iteration(last)
    settle(qtbot, ins)
    ins.loader.cache.clear()
    old = ins.model
    has = old.has
    old.has = lambda arrays: "amp" not in arrays and has(arrays)  # not read yet
    ins.show_iteration(first)
    path = str(ins.path_of(first))
    read = ins.loader._in_flight[path]
    ov = ins.views["object"]
    ov.set_quantity("amplitude")
    assert ins.loader._in_flight.get(path) is read and not read.cancel.is_set()
    assert f"iteration {first}" in ov.pane.info.text()
    ins.show_tab("overview")  # nothing asks again
    settle(qtbot, ins)
    assert ins.model is not old and ins.model.niter == first
    ins.show_tab("object")
    settle(qtbot, ins)
    assert ov.quantity == "amplitude" and ov.pane.raw is not None
