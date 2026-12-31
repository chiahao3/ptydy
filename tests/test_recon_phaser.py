"""phaser state files (``ptydy.recon.phaser``)."""

from __future__ import annotations

import os

import h5py
import numpy as np
import pytest

from ptydy.recon import folder as fo
from ptydy.recon import h5, views
from ptydy.recon.model import PHASER, is_model_file, open_model
from ptydy.recon.synthetic import write_phaser_model


@pytest.fixture
def win(qtbot, tmp_path):
    """A main window with its own settings: not the user's, nor their recent files."""
    from PySide6 import QtCore

    from ptydy.gui.main_window import MainWindow

    settings = QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.Format.IniFormat)
    w = MainWindow(settings=settings, load_plugins_=False)
    qtbot.addWidget(w)
    return w


@pytest.fixture
def run(tmp_path):
    d = tmp_path / "mos2"
    d.mkdir()
    for it in (5, 10):
        p = d / f"iter{it:03}.h5"
        write_phaser_model(p, it)
        os.utime(p, (1e9 + it, 1e9 + it))  # not being written
    return d


def test_reads_the_state(tmp_path):
    p = tmp_path / "iter010.h5"
    d = write_phaser_model(p, 10)
    m = open_model(p)
    assert (m.format, m.schema, m.format_label, m.niter) == (PHASER, "0.2", "phaser", 10)
    np.testing.assert_allclose(m.obj_phase, d["phase"], atol=1e-5)
    np.testing.assert_allclose(m.obj_amp, d["amp"], atol=1e-5)
    np.testing.assert_array_equal(m.probe, d["probe"])
    np.testing.assert_allclose([m.dx, m.lambd, m.slice_thickness], [d["dx"], d["lam"], 2.0])
    assert m.kv == pytest.approx(80, abs=0.01)
    assert m.conv_angle == pytest.approx(24.9, rel=0.05)
    assert (m.n_scan_slow, m.n_scan_fast) == (6, 6)
    np.testing.assert_allclose(m.history["loss_iters"][:, 1], d["loss"])
    assert m.avg_iter_t == pytest.approx(1.5)


def test_positions_are_ptyrads_split(tmp_path):
    """In object pixels, with the integer window fixed by the initial positions."""
    p = tmp_path / "iter010.h5"
    d = write_phaser_model(p, 10)
    m = open_model(p, arrays=False)
    np.testing.assert_array_equal(m.crop_pos, d["crop_pos"])
    np.testing.assert_allclose(m.pos_shifts, d["shifts"], atol=1e-5)
    np.testing.assert_allclose(m.init_pos_shifts, d["init"], atol=1e-5)
    st = views.position_stats(m)
    assert st["reference"] == "initial positions" and st["rms"] > 0


def test_lazy_arrays(tmp_path):
    p = tmp_path / "iter010.h5"
    d = write_phaser_model(p, 10)
    m = open_model(p, arrays=False)
    assert m.object_shape == d["phase"].shape and not m.loaded
    m.load(["phase"])
    assert m.has(["phase"]) and not m.has(["amp"])
    np.testing.assert_allclose(m.obj_phase, d["phase"], atol=1e-5)


def test_single_slice_without_thickness(tmp_path):
    p = tmp_path / "iter010.h5"
    write_phaser_model(p, 10, n_slices=1)
    m = open_model(p)
    assert m.n_slices == 1 and m.slice_thickness is None
    assert views.object_image(m, "phase", None, "sum", "scan").ndim == 2


def test_version_0_1(tmp_path):
    p = tmp_path / "iter010.h5"
    d = write_phaser_model(p, 10, version="0.1")
    m = open_model(p)
    np.testing.assert_allclose(m.crop_pos + m.pos_shifts, d["crop_pos"] + d["shifts"], atol=1e-4)
    assert m.init_pos_shifts is None  # that version does not have them
    np.testing.assert_allclose(m.history["loss_iters"][:, 1], d["loss"])


def test_positions_that_are_not_finite_are_left_out(tmp_path):
    p = tmp_path / "iter010.h5"
    write_phaser_model(p, 10)
    with h5py.File(p, "r+") as f:
        f["scan/data"][0, 0] = np.nan
    m = open_model(p, arrays=False)
    assert len(m.used_indices()) == 35
    assert np.isfinite(m.probe_positions(used_only=True)).all()


def test_newer_version_is_flagged(tmp_path):
    p = tmp_path / "iter010.h5"
    write_phaser_model(p, 10, version="0.3")
    assert any("0.3 is newer" in w for w in open_model(p, arrays=False).warnings)


def test_metadata_has_no_position_index(tmp_path):
    """An empty dataset reads as ``None``; the raster index of every position stays out."""
    p = tmp_path / "iter010.h5"
    write_phaser_model(p, 10)
    m = open_model(p, arrays=False)
    assert m.components["scan"]["meta"] == {"type": "raster"}
    assert m.components["object"]["region_min"] is None
    with h5py.File(p) as f:
        assert "object/region_min" in {n.path for n in h5.walk(f)}


PLAN = "# my plan\nname: mos2\nengines:\n  - {type: conventional, niter: 10}\n"


def test_saved_plan(tmp_path):
    """The text the ``post_init`` hook saved, as written; a pointer to it in the metadata."""
    p = tmp_path / "iter010.h5"
    write_phaser_model(p, 10, plan=PLAN)
    m = open_model(p, arrays=False)
    assert m.params_text == PLAN
    assert m.components["probe"]["meta"] == {"plan_yaml": "4 lines (see Params)"}


@pytest.mark.parametrize("meta", [None, "{}", "not json", "[1]", '{"plan_yaml": 3}',
                                  '{"plan_yaml": ""}'])
def test_no_saved_plan(tmp_path, meta):
    p = tmp_path / "iter010.h5"
    write_phaser_model(p, 10)
    if meta is not None:
        with h5py.File(p, "r+") as f:
            f["probe/meta"] = meta
    assert "no saved plan" in open_model(p, arrays=False).params_text


def test_params_tab_shows_the_saved_plan(win, qtbot, tmp_path):
    d = tmp_path / "mos2"
    d.mkdir()
    write_phaser_model(d / "iter010.h5", 10, plan=PLAN)
    os.utime(d / "iter010.h5", (1e9, 1e9))
    win.open_path(str(d))
    ins = win.inspector
    qtbot.waitUntil(lambda: ins.model is not None and not ins.loader.busy(), timeout=20000)
    ins.show_tab("params")
    view = ins.views["params"]
    qtbot.waitUntil(lambda: view.text.toPlainText() == PLAN, timeout=20000)
    assert "saved in iter010.h5" in view.path.text()


def test_other_h5_files_are_not_states(tmp_path):
    p = tmp_path / "other_iter1.h5"
    with h5py.File(p, "w") as f:
        f["type"], f["data"] = "phaser_plan", np.zeros(3)
    assert not is_model_file(p)


def test_folder(run):
    assert fo.classify(run) == "run" and fo.classify(run / "iter005.h5") == "model"
    rf = fo.ReconFolder(run, settle_s=0)
    assert rf.iterations == [5, 10]
    assert rf.status().state == fo.SAVED and rf.status().loss is not None
    (run / "finished").touch()
    assert rf.status().state == fo.FINISHED


@pytest.mark.parametrize("target", ["folder", "file"])
def test_every_tab(win, qtbot, run, target):
    win.open_path(str(run if target == "folder" else run / "iter005.h5"))
    ins = win.inspector
    qtbot.waitUntil(lambda: ins.model is not None and not ins.loader.busy(), timeout=20000)
    assert ins.model.format == PHASER
    assert ins.model.niter == (10 if target == "folder" else 5)
    for name in ("overview", "object", "probe", "positions", "figures", "params", "metadata",
                 "log"):
        ins.show_tab(name)
    qtbot.waitUntil(lambda: not ins.loader.busy(), timeout=20000)
