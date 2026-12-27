"""The model files of private PtyRAD v2 development builds (``ptydy.recon.v2_private``:
frozen, to be removed). Delete this file with that module; the writer of their layout is
here so that nothing else depends on it."""

from __future__ import annotations

import json
import os

import h5py
import numpy as np
import pytest
import yaml

from ptydy.recon import v2_private
from ptydy.recon.folder import ReconFolder, classify
from ptydy.recon.model import is_model_file, open_model
from ptydy.recon.synthetic import _demo_arrays, _write, write_v2_model

AB = {"C01a": 1.0, "C10": 50.0, "C12a": 8.0, "C12b": -5.0}

OCTOBER_PARAMS = {  # the names of the first builds
    "experiment": {"kv": 80.0, "conv_angle": 24.9,
                   "scan": {"N_slow": 6, "N_fast": 6, "step_size": 0.43}},
    "data": {"flipT": np.array([1, 0, 0]), "params": {"path": "/data/scan.raw", "key": None}},
    "model": {"object": {"type": "pixel", "n_slices": 3, "slice_thickness": 2.0, "omode": 1},
              "probe": {"type": "aberration", "n_modes": 2,
                        "init": {"aberrations": {"C10": 50.0}}}},
    "recon": {"niter": 20, "save_iters": 5, "batch": {"size": 16}, "grouping": "random",
              "indices": {"mode": "full"}, "output_dir": "output/", "selected_figs": ["all"]},
    "optim": {"optimizer": {"name": "Adam"}, "scheduler": None},
}
NOVEMBER_PARAMS = {  # the names most real files have
    "experiment": {"kv": 80.0, "conv_angle": 24.9,
                   "scan": {"n_slow": 6, "n_fast": 6, "step_size": 0.43}},
    "data": {"flipT": np.array([1, 0, 0]), "file": {"path": "/data/scan.raw", "key": None}},
    "model": {"object": {"type": "pixel", "n_slices": 3, "slice_thickness": 2.0, "n_modes": 1},
              "probe": {"type": "aberration", "n_modes": 2,
                        "init": {"aberrations": {"C10": 50.0}}}},
    "recon": {"niter": 20, "batch": {"size": 16}, "grouping": "random",
              "indices": {"mode": "full"}},
    "output": {"save_every": 5, "dir": "output/", "figures": ["all"]},
    "optim": {"optimizer": {"name": "Adam"}, "scheduler": None},
}


def write_tensors_model(path, iteration=10, parametric=False, params=NOVEMBER_PARAMS):
    """A model file in the "tensors" layout; returns its arrays."""
    d = _demo_arrays(iteration)
    its = np.arange(1, iteration + 1)
    learned = {"lr": 5e-4, "start_iter": 1, "end_iter": None}
    fixed = {"lr": 0.0, "start_iter": None, "end_iter": None}
    probe = {"meta": {"type": "PixelProbe"}, "tensors": {"modes": d["probe"]}, "param_specs": {}}
    if parametric:
        probe = {"meta": {"type": "AberrationProbe", "aberrations": {"0": AB}},
                 "tensors": {"modes": d["probe"], "aberr_o1": np.zeros((1, 3), np.float32),
                             "amp_scale": np.float32(1)},
                 "param_specs": {"aberr_o1": learned}}
    with h5py.File(path, "w") as f:
        f.attrs["provenance_json"] = json.dumps({"probe": [{"action": "Simulated"}]})
        for key, value in {
            "ptyrad_schema": 2, "ptyrad_version": "2.0.0.dev0", "niter": iteration,
            "avg_iter_t": 0.8, "optim_state_dict": None, "ptyrad_git": {"commit": "0" * 40},
            "indices": np.arange(len(d["crop_pos"])),
            "avg_losses": {"loss_single": float(d["loss"][-1])},
            "batch_losses": {"loss_single": np.full(4, d["loss"][-1])},
            "history": {"loss_iters": np.stack([its, d["loss"]], 1),
                        "iter_times": np.full(iteration, 0.8),
                        "lr_iters": {"niter": its, "object.amp": np.full(iteration, 5e-4)},
                        "probe_aberr_iters": {"niter": its, "C10": np.full(iteration, 50.0)}
                        if parametric else {},
                        "warp_rms_iters": {}},
            "model_meta": {"conv_angle": 24.9, "dk": 0.125, "dx": d["dx"], "lambd": d["lam"],
                           "probe_int_sum": np.float32(2), "random_seed": 7,
                           "scan_affine": None},
            "components": {
                "object": {"meta": {"omode_occu": np.ones(1), "type": "PixelObject"},
                           "tensors": {"amp": d["amp"], "phase": d["phase"],
                                       "thickness": np.float32(2),
                                       "tilts": np.zeros((1, 2), np.float32)},
                           "param_specs": {"amp": learned, "phase": learned,
                                           "thickness": fixed}},
                "probe": probe,
                "positions": {"meta": {"n_scan_fast": 6, "n_scan_slow": 6,
                                       "type": "PositionModel"},
                              "tensors": {"crop_pos": d["crop_pos"], "init_shifts": d["init"],
                                          "shifts": d["shifts"]},
                              "param_specs": {"shifts": learned}}},
            "params": params,
        }.items():
            _write(f, key, value)
    return d


def write_unlinked_model(path, **kw):
    write_v2_model(path, **kw)
    with h5py.File(path, "r+") as f:
        del f["components/object/derived/amp"], f["components/object/derived/phase"]


@pytest.mark.parametrize("params", [OCTOBER_PARAMS, NOVEMBER_PARAMS])
def test_tensors_layout_reads_to_the_same_fields(tmp_path, params):
    p = tmp_path / "model_iter0010.hdf5"
    d = write_tensors_model(p, parametric=True, params=params)
    assert is_model_file(p)
    m = open_model(p)
    for got, want in ((m.obj_amp, d["amp"]), (m.obj_phase, d["phase"]), (m.probe, d["probe"]),
                      (m.crop_pos, d["crop_pos"]), (m.pos_shifts, d["shifts"]),
                      (m.init_pos_shifts, d["init"])):
        np.testing.assert_array_equal(got, want)
    assert (m.niter, m.planned_iterations, m.kv, m.conv_angle) == (10, 20, 80.0, 24.9)
    assert (m.dx, m.dk, m.slice_thickness, m.probe_int_sum) == (d["dx"], 0.125, 2.0, 2.0)
    assert (m.n_scan_slow, m.n_scan_fast, m.random_seed) == (6, 6, 7)
    assert m.loss == pytest.approx(d["loss"][-1])
    assert (m.object_type, m.probe_type) == ("pixel", "parametric")
    assert m.aberrations == [AB] and list(m.aberrations[0])[-1] == "C01a"  # the shift last
    assert m.learned_extras == ["probe.aberr_o1"] and "probe.amp_scale" in m.extra_tensors
    assert m.ptyrad_version == "2.0.0.dev0" and m.provenance["lineage"]["probe"]
    assert "probe_aberr_iters" in m.history and "warp_rms_iters" not in m.history
    assert m.warnings == [v2_private.NOTE]


@pytest.mark.parametrize("params", [OCTOBER_PARAMS, NOVEMBER_PARAMS])
def test_settings_are_found_under_the_current_names(tmp_path, params):
    p = tmp_path / "model_iter0010.hdf5"
    write_tensors_model(p, params=params)
    m = open_model(p, arrays=False)
    want = {"save_iters": 5, "batch_size": 16, "data_path": "/data/scan.raw", "n_scan_slow": 6,
            "n_scan_fast": 6, "n_slices": 3, "slice_thickness": 2.0, "pmodes": 2, "omodes": 1,
            "optimizer": "Adam", "output_dir": "output/", "init_aberrations": {"C10": 50.0}}
    assert {k: m.param(k) for k in want} == want
    text = yaml.safe_load(m.params_text)  # the text shows the params as they were saved
    assert text["model"]["probe"]["n_modes"] == 2 and "probe" not in text
    assert text["data"]["flipT"] == [1, 0, 0]


def test_tensors_layout_lazy_and_pixels_only(tmp_path):
    p = tmp_path / "model_iter0010.hdf5"
    d = write_tensors_model(p)
    m = open_model(p, arrays=False)
    assert not m.loaded and m.object_shape == d["phase"].shape
    np.testing.assert_array_equal(m.load().obj_phase, d["phase"])
    with h5py.File(p, "r+") as f:  # the first builds kept the learned real view only
        t = f["components/probe/tensors"]
        del t["modes"]
        t["pixels"] = np.stack([d["probe"].real, d["probe"].imag], -1)
    np.testing.assert_array_equal(open_model(p).probe, d["probe"])


@pytest.mark.parametrize("role", ["optimized", "fixed"])
def test_unlinked_object_arrays_are_found(tmp_path, role):
    linked, p = tmp_path / "model_iter0010.hdf5", tmp_path / "model_iter0020.hdf5"
    write_v2_model(linked, probe_type="parametric")
    write_unlinked_model(p, probe_type="parametric")
    if role == "fixed":
        with h5py.File(p, "r+") as f:
            for k in ("amp", "phase"):
                f.move(f"components/object/optimized/{k}", f"components/object/fixed/{k}")
    m, want = open_model(p), open_model(linked)
    np.testing.assert_array_equal(m.obj_amp, want.obj_amp)
    np.testing.assert_array_equal(m.obj_phase, want.obj_phase)
    np.testing.assert_array_equal(m.probe, want.probe)
    assert m.params_text == want.params_text and m.probe_type == "parametric"
    assert m.warnings == [v2_private.NOTE] and want.warnings == []
    assert not open_model(p, arrays=False).loaded


def test_a_run_of_such_files_in_the_inspector(tmp_path, qtbot):
    pytest.importorskip("PySide6")
    from PySide6 import QtCore

    from ptydy.gui.main_window import MainWindow

    run = tmp_path / "run"
    run.mkdir()
    for it in (5, 10):
        p = run / f"model_iter{it:04d}.hdf5"
        write_tensors_model(p, iteration=it, parametric=True)
        os.utime(p, (p.stat().st_mtime - 60,) * 2)  # not a file still being written
    assert classify(run) == "run" and ReconFolder(run, settle_s=0).planned_iterations() == 20
    win = MainWindow(settings=QtCore.QSettings(str(tmp_path / "s.ini"),
                                               QtCore.QSettings.Format.IniFormat),
                     load_plugins_=False)
    qtbot.addWidget(win)
    win.show()
    win.inspect(run)
    ins = win.inspector
    qtbot.waitUntil(lambda: ins.model is not None and not ins.loader.busy(), timeout=20000)
    for tab in ("object", "probe", "positions", "metadata", "params", "log", "overview"):
        ins.show_tab(tab)
    facts = ins.views["overview"].facts
    rows = [facts.topLevelItem(i).text(1) for i in range(facts.topLevelItemCount())]
    assert v2_private.NOTE in rows and ins.model.niter == 10
    assert ins.iterations == [5, 10]
