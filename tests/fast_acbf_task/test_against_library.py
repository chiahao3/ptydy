"""ptydy's fast-acbf task must reproduce a direct fast-acbf run on real data.

Uses the tBL-WSe2 dataset of fast-acbf's demo notebook (``fast-acbf/data/Figure 4``,
Zenodo 15283332) with the notebook's settings. The ptydy path reads the file with
ptydy's reader and routes the orientation through the dataset calibration (py4DSTEM QR
convention) before the task resolves it back into fast-acbf flags.
"""

import os
import time
from pathlib import Path

import numpy as np
import pytest

RAW = Path(__file__).resolve().parents[3] / "fast-acbf" / "data" / "Figure 4" / "scan_x128_y128.raw"


@pytest.mark.data
@pytest.mark.gpu
def test_task_matches_direct_fast_acbf(qtbot, tmp_path):
    torch = pytest.importorskip("torch")
    if not RAW.exists():
        pytest.skip(f"test data not found: {RAW}")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    ptyrad_image = pytest.importorskip("ptyrad.utils.image_proc")
    from fast_acbf import BFSolver
    from ptyrad.optics.constants import get_wavelength_ang
    from PySide6 import QtCore

    from ptydy.gui.main_window import MainWindow
    from ptydy.io import open_datacube
    from ptydy.plugins.fast_acbf.calibration import sync_config_to_datacube_calibration
    from ptydy.plugins.fast_acbf.config import FastAcbfConfig
    from ptydy.plugins.fast_acbf.solver_job import PreviewJob

    kv, max_alpha, step, c10 = 80, 25.0, 0.43, 80.0
    flags = {"flipud": True, "fliplr": False, "transpose": False, "rotation_deg": 0.0}

    dc = open_datacube(RAW, in_memory=True)
    data = np.asarray(dc.data, dtype=np.float32)
    mean_dp = data.mean(axis=(0, 1))
    wl = get_wavelength_ang(kv=kv)
    dk = max_alpha * 1e-3 / wl / ptyrad_image.guess_radius_of_bright_field_disk(mean_dp, 0.5)
    solver = BFSolver(dataset=data / mean_dp.max(), max_alpha=max_alpha - 0.3,
                      scan_step_size=step, dk=dk, wavelength=wl, max_order=2,
                      aberrations={"C10": c10}, coord_transform=flags, device="cuda")
    reference = {m: solver.get_reconstructed_image(mode=m).detach().cpu().numpy()
                 for m in ("tcBF", "acBF")}
    del solver
    torch.cuda.empty_cache()

    os.environ.pop("PTYDY_NO_PLUGINS", None)
    settings = QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.Format.IniFormat)
    win = MainWindow(settings=settings)
    qtbot.addWidget(win)
    viewer = win.viewer
    viewer.set_datacube(dc)
    cal = dc.calibration
    cal.set_R_pixel_size(step)
    cal.set_R_pixel_units("A")
    cal.set_Q_pixel_size(dk)
    cal.set_Q_pixel_units("A^-1")
    cal["voltage"] = kv * 1000
    # writes the orientation *and* the config's scan step / dk into the calibration
    sync_config_to_datacube_calibration(dc, FastAcbfConfig(**flags, scan_step_angstrom=step,
                                                           dk_inv_angstrom=dk,
                                                           use_calibration=True))
    viewer.set_calibration_changed()
    plugin = next(p for p in win.loaded_plugins if p.plugin_id == "ptydy.fast_acbf")

    for mode in ("tcBF", "acBF"):
        cfg = plugin._resolved_config()
        assert (cfg.flipud, cfg.fliplr, cfg.transpose) == (True, False, False)
        cfg.mode, cfg.max_alpha_mrad, cfg.use_detector_alpha = mode, max_alpha - 0.3, False
        cfg.aberrations, cfg.max_order = {"C10": c10}, 2
        plugin.config = cfg
        got = {}
        original = plugin._job_finished

        def capture(result, gen=None, _orig=original, _got=got):
            _got["image"] = np.asarray(result["image"])
            _orig(result, gen)

        plugin._job_finished = capture
        plugin._run(PreviewJob())
        t0 = time.time()
        while plugin.runner is not None and plugin.runner.isRunning() and time.time() - t0 < 300:
            qtbot.wait(20)
        qtbot.wait(50)
        plugin._job_finished = original
        np.testing.assert_allclose(got["image"], reference[mode], rtol=1e-4,
                                   atol=1e-6 * np.abs(reference[mode]).max())


@pytest.mark.data
@pytest.mark.gpu
def test_depth_stack_and_detector_frame_on_real_data(qtbot, tmp_path):
    """The stack's middle slice and probe equal the 2D result at the same C10, and a
    rotated detector-frame reconstruction has its fill left out of the display range."""
    torch = pytest.importorskip("torch")
    if not RAW.exists():
        pytest.skip(f"test data not found: {RAW}")
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from PySide6 import QtCore

    from ptydy.gui.main_window import MainWindow
    from ptydy.io import open_datacube
    from ptydy.plugins.fast_acbf.solver_job import DepthStackJob, PreviewJob

    os.environ.pop("PTYDY_NO_PLUGINS", None)
    settings = QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.Format.IniFormat)
    win = MainWindow(settings=settings)
    qtbot.addWidget(win)
    dc = open_datacube(RAW, in_memory=True)
    win.viewer.set_datacube(dc)
    cal = dc.calibration
    cal.set_R_pixel_size(0.43)
    cal.set_R_pixel_units("A")
    cal.set_Q_pixel_size(0.0239)
    cal.set_Q_pixel_units("A^-1")
    cal["voltage"] = 80e3
    win.viewer.set_calibration_changed()
    plugin = next(p for p in win.loaded_plugins if p.plugin_id == "ptydy.fast_acbf")
    plugin.ensure_dashboard()  # built once the mean pattern (BF disk) is computed
    qtbot.waitUntil(lambda: plugin.dashboard is not None, timeout=60000)
    dash = plugin.dashboard
    results = []
    plugin.runner_results = results
    original = plugin._job_finished

    def capture(result, gen=None):
        results.append(result)
        original(result, gen)

    plugin._job_finished = capture

    def run(job):
        plugin._run(job)
        t0 = time.time()
        while plugin.runner is not None and plugin.runner.isRunning() and time.time() - t0 < 300:
            qtbot.wait(20)
        qtbot.wait(50)
        assert results, "the job did not finish"
        return results[-1]

    cfg = plugin._resolved_config()
    cfg.mode, cfg.flipud, cfg.aberrations, cfg.max_order = "tcBF", True, {"C10": 80.0}, 2
    cfg.use_calibration = False  # keep these settings (else re-read from the dataset)
    plugin.config = cfg
    flat = run(PreviewJob())
    stack = run(DepthStackJob(n_slices=5, step=20.0))
    np.testing.assert_allclose(stack["stack_c10"], [40, 60, 80, 100, 120], atol=1e-3)
    np.testing.assert_allclose(stack["stack"][2], flat["image"], rtol=1e-4,
                               atol=1e-5 * np.abs(flat["image"]).max())
    np.testing.assert_allclose(stack["probe_stack"][2], flat["probe_complex"], atol=1e-6)
    np.testing.assert_allclose(stack["chi_stack"][2], flat["chi"], atol=1e-4)
    np.testing.assert_allclose(stack["shifts_stack"][2], flat["shifts_yx"], atol=1e-4)
    # χ changes with C10 (defocus), so do the shifts: longer away from focus
    assert not np.allclose(stack["chi_stack"][0], stack["chi_stack"][4], equal_nan=True)
    lengths = np.hypot(*np.moveaxis(stack["shifts_stack"], -1, 0)).max(axis=1)
    assert lengths[4] > lengths[2]
    assert dash.depth_mode == "3D" and dash.stack_is_current()
    assert len(dash.history) == 1  # the stack added no history row

    cfg = plugin.config.copy()
    cfg.output_frame, cfg.rotation_deg = "detector", 20.0
    plugin.config = cfg
    dash.set_depth_mode("2D")
    rotated = run(PreviewJob())
    assert rotated["config"].rotation_deg == 20.0 and rotated["config"].output_frame == "detector"
    assert rotated["image"].shape == flat["image"].shape
    assert dash.recon_pane.valid is not None and not dash.recon_pane.valid[0, 0]
