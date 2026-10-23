"""Reading PtyRAD model files: the v1 and v2 layouts into one ReconModel."""

import glob
import os
from pathlib import Path

import h5py
import numpy as np
import pytest

from ptydy.recon import h5
from ptydy.recon.model import V1, V2, NotAPtyradModel, is_model_file, open_model, param
from ptydy.recon.synthetic import V1_PARAMS, V2_PARAMS, write_v1_model, write_v2_model

SCRATCH = Path(os.path.expanduser("~/scratch"))


@pytest.fixture(params=["v1", "v2"])
def model_file(request, tmp_path):
    writer = write_v1_model if request.param == "v1" else write_v2_model
    return request.param, writer(tmp_path / "model_iter0010.hdf5", iteration=10)


def test_both_layouts_read_to_the_same_fields(model_file):
    version, path = model_file
    m = open_model(path)
    assert m.format == (V1 if version == "v1" else V2)
    assert m.niter == 10
    assert m.obj_phase.shape == m.obj_amp.shape == (1, 3, m.obj_phase.shape[2],
                                                     m.obj_phase.shape[3])
    assert m.obj_phase.dtype == np.float32
    assert m.probe.shape == (2, 32, 32) and m.probe.dtype == np.complex64
    assert m.crop_pos.shape == (36, 2) and m.pos_shifts.shape == (36, 2)
    assert m.dx == pytest.approx(0.25) and m.lambd == pytest.approx(0.0418, abs=1e-3)
    assert m.slice_thickness == pytest.approx(2.0)
    assert m.kv == 80.0 and m.conv_angle == pytest.approx(24.9)
    assert m.n_scan_slow == m.n_scan_fast == 6
    assert m.history["loss_iters"].shape == (10, 2)
    assert "niter" in m.history["lr_iters"]
    assert m.loss == pytest.approx(m.history["loss_iters"][-1, 1])
    assert m.param("niter") == 20 and m.param("save_iters") == 5
    assert m.param("batch_size") == 16
    assert m.param("data_path") == "/data/scan_x128_y128.raw"
    assert m.param("object_type") == "pixel"
    assert m.provenance == {"probe": [{"action": "Simulated"}]}
    assert m.loaded and m.nbytes > m.obj_phase.nbytes


def test_probe_positions_follow_ptyrad_convention(model_file):
    _, path = model_file
    m = open_model(path)
    pos = m.probe_positions()
    np.testing.assert_allclose(pos, m.crop_pos + np.array([16, 16]) + m.pos_shifts, atol=1e-5)
    no_shift = m.probe_positions(include_shifts=False)
    y0, y1, x0, x1 = m.scan_bbox()
    assert (y0, x0) == tuple(no_shift.min(0).astype(int))
    assert (y1, x1) == tuple(no_shift.max(0).astype(int))


def test_v2_initial_positions_and_v1_none(model_file):
    version, path = model_file
    m = open_model(path)
    if version == "v1":
        assert m.initial_positions() is None
    else:
        np.testing.assert_allclose(m.initial_positions(),
                                   m.crop_pos + 16 + m.init_pos_shifts, atol=1e-5)


def test_v1_affine_positions(tmp_path):
    """PtyRAD 1.x with affine position refinement: the positions are crop_pos +
    probe_pos_offsets (affine + local shifts); the initial ones are pos_ref through the
    scan_affine the run started from, about pos_ref's mean (PtyRAD's probe_pos_init)."""
    path = write_v1_model(tmp_path / "a.hdf5", affine=(1.0, 0.0, 3.0, 0.0))
    with h5py.File(path) as f:
        a = f["model_attributes"]
        crop, off, ref = a["crop_pos"][()], a["probe_pos_offsets"][()], a["pos_ref"][()]
        dev = f["optimizable_tensors/probe_pos_affine"][()]
    m = open_model(path)
    np.testing.assert_allclose(m.probe_positions(), crop + 16 + off, atol=1e-4)
    c, s = np.cos(np.radians(3.0)), np.sin(np.radians(3.0))
    mu = ref.mean(0)
    expect = (ref - mu) @ np.array([[c, s], [-s, c]]) + mu + 16
    np.testing.assert_allclose(m.initial_positions(), expect, atol=1e-4)
    np.testing.assert_allclose(m.pos_affine, np.eye(2) + dev, atol=1e-6)
    np.testing.assert_allclose(m.pos_affine_init, [[c, s], [-s, c]], atol=1e-6)
    # without the affine: the positions are crop_pos + shifts as before, no initial ones
    plain = open_model(write_v1_model(tmp_path / "b.hdf5"))
    assert plain.pos_affine is None and plain.initial_positions() is None


def test_affine_compose_and_decompose():
    from ptydy.recon.affine import compose_affine, decompose_affine

    c, s = np.cos(np.radians(3.0)), np.sin(np.radians(3.0))
    np.testing.assert_allclose(compose_affine(1, 0, 3, 0), [[c, s], [-s, c]])
    for params in ((1.0, 0.0, 3.0, 0.0), (0.98, 0.02, -1.5, 2.0)):
        np.testing.assert_allclose(decompose_affine(compose_affine(*params)), params, atol=1e-6)


def test_lazy_object_arrays(model_file):
    _, path = model_file
    m = open_model(path, arrays=False)
    assert isinstance(m.obj_phase, h5.ArrayInfo) and not m.loaded
    assert m.object_shape[1] == 3 and m.n_slices == 3
    m.load()
    assert m.loaded and isinstance(m.obj_phase, np.ndarray)
    assert np.iscomplexobj(m.object_complex())


def test_v2_aberration_probe_and_extra_tensors(tmp_path):
    m = open_model(write_v2_model(tmp_path / "m.hdf5", probe_type="aberration"))
    assert m.probe_type == "aberration" and m.object_type == "pixel"
    assert len(m.aberrations) == 2 and m.aberrations[0]["C10"] == 50.0
    assert "probe.aberr_o1" in m.extra_tensors
    assert set(m.history["probe_aberr_iters"]) >= {"niter", "C10", "C12a"}
    assert "detector" in m.components and m.components["detector"]["meas_npix"] == 32


def test_summary_rows(model_file):
    _, path = model_file
    rows = dict(open_model(path).summary())
    assert rows["Iteration"] == "10" and rows["Planned iterations"] == "20"
    assert "PtyRAD" in rows["Format"] and "Object" in rows and "Probe" in rows


def test_not_a_model(tmp_path):
    p = tmp_path / "data.hdf5"
    with h5py.File(p, "w") as f:
        f["dp"] = np.zeros((2, 2))
    assert not is_model_file(p)
    with pytest.raises(NotAPtyradModel):
        open_model(p)
    assert not is_model_file(tmp_path / "missing.hdf5")


def test_newer_schema_is_flagged(tmp_path):
    p = write_v2_model(tmp_path / "m.hdf5")
    with h5py.File(p, "r+") as f:
        del f["ptyrad_schema"]
        f["ptyrad_schema"] = 3
    m = open_model(p)
    assert m.format == V2 and m.schema == 3 and m.warnings


def test_decode_conventions():
    assert h5.decode(b"__NONE__") is None
    assert h5.decode(b"[None, None, [68, 188], [68, 188]]") == [None, None, [68, 188],
                                                                 [68, 188]]
    assert h5.decode(b"Adam") == "Adam"
    assert h5.decode(np.array([b"loss", b"forward"], dtype=object)) == ["loss", "forward"]
    assert h5.decode(np.float32(2.0)) == 2.0 and isinstance(h5.decode(np.int64(3)), int)
    assert h5.decode(b"1.0.0") == "1.0.0"


def test_param_vocabulary_on_both_versions():
    assert param(V1_PARAMS, "kv") == 80.0 and param(V2_PARAMS, "kv") == 80.0
    assert param(V1_PARAMS, "niter") == param(V2_PARAMS, "niter") == 20
    assert param(V1_PARAMS, "init_aberrations") == param(V2_PARAMS, "init_aberrations")
    assert param({"other": 1}, "kv", default=-1) == -1


# ---------------------------------------------------------------------- real files
def _first(pattern):
    hits = sorted(glob.glob(str(SCRATCH / pattern)))
    if not hits:
        pytest.skip(f"no file matches ~/scratch/{pattern}")
    return hits[-1]


@pytest.mark.data
@pytest.mark.parametrize("pattern,version", [
    ("ptyrad_validate/PSO/runs/px_g1_c_b32/v1/*/model_iter0200.hdf5", V1),
    ("ptydy_inspector/runs/v1_tBL_small/*/model_iter*.hdf5", V1),
    ("ptyrad_plotting/tBL_WSe2/final/*/model_iter0200.hdf5", V2),
    ("ptyrad_validate/PSO/runs/ab_kriv/v2/*/model_iter0200.hdf5", V2),
    ("ptyrad_validate/PSO/runs/inr_default/v2/*/model_iter0200.hdf5", V2),
    ("ptyrad_reps/tBL_WSe2/runs/kplanes_s2_native8/*/model_iter0030.hdf5", V2),
])
def test_real_files_match_direct_reads(pattern, version):
    path = _first(pattern)
    m = open_model(path)
    assert m.format == version
    with h5py.File(path, "r") as f:
        if version == V1:
            phase = f["optimizable_tensors/objp"][()]
            probe = f["optimizable_tensors/probe"][()]
            crop = f["model_attributes/crop_pos"][()]
            shifts = f["optimizable_tensors/probe_pos_shifts"][()]
            dx = float(f["model_attributes/dx"][()])
        else:
            phase = f["components/object/tensors/phase"][()]
            probe = f["components/probe/tensors/modes"][()]
            crop = f["components/positions/tensors/crop_pos"][()]
            shifts = f["components/positions/tensors/shifts"][()]
            dx = float(f["model_meta/dx"][()])
    np.testing.assert_array_equal(m.obj_phase, phase)
    np.testing.assert_array_equal(m.probe, probe)
    hp, wp = probe.shape[-2:]
    np.testing.assert_allclose(m.probe_positions(), crop + [hp // 2, wp // 2] + shifts)
    assert m.dx == pytest.approx(dx)
    assert m.kv and m.conv_angle and m.param("niter")
    assert m.history["loss_iters"].shape[1] == 2
    assert len(m.summary()) > 8


def test_scan_bbox_uses_the_reconstructed_indices(tmp_path):
    """INDICES_MODE center / sub: only crop_pos[indices] were reconstructed; PtyRAD's *_crop
    outputs take the box of those (save_results: crop_pos[indices] + probe // 2)."""
    used = np.array([7, 8, 13, 14])  # a 2 x 2 block in the 6 x 6 scan
    m = open_model(write_v2_model(tmp_path / "m.hdf5", indices=used))
    np.testing.assert_array_equal(m.used_indices(), used)
    c = m.crop_pos[used] + 16
    assert m.scan_bbox() == (c[:, 0].min(), c[:, 0].max(), c[:, 1].min(), c[:, 1].max())
    assert m.probe_positions(used_only=True).shape == (4, 2)
    assert m.probe_positions().shape == (36, 2)
    m1 = open_model(write_v1_model(tmp_path / "m1.hdf5", indices=used))
    assert m1.scan_bbox() == m.scan_bbox()


def test_shared_params_are_not_read_again(tmp_path, monkeypatch):
    """Every saved model of a run carries the same params (685 small datasets for v2, ~70 %
    of a read): the loader passes the first model's params to the next reads."""
    a = open_model(write_v2_model(tmp_path / "model_iter0005.hdf5", iteration=5))
    from ptydy.recon import model as model_mod

    calls = []
    real = model_mod.h5.read_group
    monkeypatch.setattr(model_mod.h5, "read_group",
                        lambda g, *x, **k: calls.append(g.name) or real(g, *x, **k))
    b = open_model(write_v2_model(tmp_path / "model_iter0010.hdf5", iteration=10),
                   params=a.params)
    assert "/params" not in calls and b.params is a.params
    assert b.kv == 80.0 and b.param("niter") == 20


@pytest.mark.parametrize("ndim", [2, 3])
def test_a_2d_or_3d_object_reads_as_4d_lazily_too(tmp_path, ndim):
    """Older or hand-made v1 files store the object without the mode (and slice) axes;
    the lazy path (``arrays=False`` then ``load``) must give the same (omode, Nz, Ny, Nx)."""
    path = write_v1_model(tmp_path / "model_iter0010.hdf5")
    with h5py.File(path, "r+") as f:
        for name in ("obja", "objp"):
            a = f[f"optimizable_tensors/{name}"][()]
            del f[f"optimizable_tensors/{name}"]
            f[f"optimizable_tensors/{name}"] = a[0, 0] if ndim == 2 else a[0]
    eager = open_model(path)
    lazy = open_model(path, arrays=False)
    assert lazy.object_shape == eager.object_shape and len(eager.object_shape) == 4
    assert (lazy.n_omodes, lazy.n_slices) == (eager.n_omodes, eager.n_slices)
    lazy.load()
    assert lazy.obj_phase.shape == eager.obj_phase.shape
    np.testing.assert_array_equal(lazy.obj_phase, eager.obj_phase)
