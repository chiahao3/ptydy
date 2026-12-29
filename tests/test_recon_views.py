"""Object images and position statistics shown by the inspector (no Qt)."""

import numpy as np
import pytest

from ptydy.recon import views
from ptydy.recon.model import open_model
from ptydy.recon.synthetic import write_v1_model, write_v2_model


@pytest.fixture
def model(tmp_path):
    return open_model(write_v2_model(tmp_path / "m.hdf5", iteration=10))


def test_object_stack_crop_and_modes(model):
    full = views.object_stack(model, "phase", mode=0, fov="full")
    assert full.shape == model.obj_phase.shape[1:]
    np.testing.assert_array_equal(full, model.obj_phase[0])
    crop = views.object_stack(model, "phase", mode=0, fov="scan")
    y0, y1, x0, x1 = model.scan_bbox()
    np.testing.assert_array_equal(crop, model.obj_phase[0, :, y0:y1 + 1, x0:x1 + 1])
    cplx = views.object_stack(model, "complex", mode=None, fov="full")
    np.testing.assert_allclose(cplx, (model.obj_amp * np.exp(1j * model.obj_phase))[0],
                               rtol=1e-5)


def test_weighted_mode_sum():
    class M:  # two object modes with occupancies 3:1
        obj_phase = np.stack([np.ones((2, 4, 4)), 3 * np.ones((2, 4, 4))]).astype(np.float32)
        obj_amp = np.ones_like(obj_phase)
        n_omodes = 2

        def load(self, arrays=None):
            return self

        def occupancies(self):
            return np.array([0.75, 0.25])

        def scan_bbox(self):
            return None

    s = views.object_stack(M(), "phase", mode=None, fov="full")
    np.testing.assert_allclose(s, 1.5)


def test_projection_sums_phase_multiplies_or_averages_amplitude(model):
    ph = views.object_image(model, "phase", mode=0, depth="sum", fov="full")
    np.testing.assert_allclose(ph, model.obj_phase[0].sum(0), rtol=1e-5)
    amp = views.object_image(model, "amplitude", mode=0, depth="prod", fov="full")
    np.testing.assert_allclose(amp, model.obj_amp[0].prod(0), rtol=1e-5)
    mean = views.object_image(model, "amplitude", mode=0, depth="mean", fov="full")
    np.testing.assert_allclose(mean, model.obj_amp[0].mean(0), rtol=1e-5)
    one = views.object_image(model, "phase", mode=0, depth=1, fov="full")
    np.testing.assert_array_equal(one, model.obj_phase[0, 1])
    assert views.PROJECTIONS == {"phase": ("sum", "mean"), "amplitude": ("mean", "prod"),
                                 "complex": ("prod",)}
    pmean = views.object_image(model, "phase", mode=0, depth="mean", fov="full")
    np.testing.assert_allclose(pmean, model.obj_phase[0].mean(0), rtol=1e-5)
    assert [views.default_projection(q) for q in ("phase", "amplitude", "complex")] == \
        ["sum", "mean", "prod"]


def test_position_stats_v2_and_v1(tmp_path):
    m2 = open_model(write_v2_model(tmp_path / "a.hdf5", iteration=10))
    s = views.position_stats(m2)
    d = m2.probe_positions() - m2.initial_positions()
    assert s["reference"] == "initial positions"
    assert s["rms"] == pytest.approx(np.sqrt((d**2).sum(1).mean()), rel=1e-5)
    assert s["max"] == pytest.approx(np.hypot(*d.T).max(), rel=1e-5)
    m1 = open_model(write_v1_model(tmp_path / "b.hdf5", iteration=10))
    first = open_model(write_v1_model(tmp_path / "c.hdf5", iteration=1))
    s1 = views.position_stats(m1, first=first)
    assert s1["reference"] == "iteration 1"
    assert views.position_stats(m1)["reference"] == "none"


def test_saved_iteration_curve(tmp_path):
    from ptydy.recon.folder import ReconFolder
    from ptydy.recon.synthetic import write_recon_folder

    run = write_recon_folder(tmp_path / "r", version="v1")
    rf = ReconFolder(run, settle_s=0)
    it, loss = views.loss_curve(rf, None)
    assert it[0] == 1 and len(it) == 20 and loss.shape == it.shape
    m = open_model(rf.model_path(10))
    it2, loss2 = views.loss_curve(None, m)
    assert len(it2) == 10


def test_position_stats_only_reconstructed_positions(tmp_path):
    used = np.arange(10)
    m = open_model(write_v2_model(tmp_path / "a.hdf5", indices=used))
    s = views.position_stats(m)
    assert len(s["positions"]) == 10 and len(s["displacement"]) == 10


def test_scan_grid_of_the_reconstructed_positions(tmp_path):
    """(slow, fast) index of each position on the raster (6 x 6 here), also for a subset."""
    m = open_model(write_v2_model(tmp_path / "a.hdf5"))
    slow, fast = views.scan_grid(m)
    np.testing.assert_array_equal(slow, np.repeat(np.arange(6), 6))
    np.testing.assert_array_equal(fast, np.tile(np.arange(6), 6))
    sub = open_model(write_v2_model(tmp_path / "b.hdf5", indices=np.array([7, 8, 20])))
    slow, fast = views.scan_grid(sub)
    np.testing.assert_array_equal(slow, [1, 1, 3])
    np.testing.assert_array_equal(fast, [1, 2, 2])
    m.n_scan_fast = 5  # 6 x 5 != 36 positions: no grid
    assert views.scan_grid(m) is None


def test_sample_positions_keeps_a_regular_subgrid():
    slow, fast = np.divmod(np.arange(100 * 100), 100)
    keep, k = views.sample_positions(10000, (slow, fast), most=10000)
    assert k == 1 and keep.all()
    keep, k = views.sample_positions(10000, (slow, fast), most=400)
    assert k == 5 and keep.sum() == 400
    assert set(slow[keep]) == set(range(0, 100, 5)) == set(fast[keep])
    keep, k = views.sample_positions(1000, None, most=100)  # no grid: every k²-th position
    assert k == 4 and np.array_equal(np.flatnonzero(keep), np.arange(0, 1000, 16))


def test_projections_are_kept_with_the_model(model):
    size = model.nbytes
    a = views.object_image(model, "phase", depth="sum")
    assert views.object_image(model, "phase", depth="sum") is a and not a.flags.writeable
    assert model.nbytes == size + a.nbytes  # the cache counts them
    assert views.object_image(model, "phase", depth="mean") is not a


def test_complex_product_from_amplitude_and_phase(model):
    got = views.object_image(model, "complex", depth="prod", fov="full")
    want = (model.obj_amp[0] * np.exp(1j * model.obj_phase[0].astype(float))).prod(0)
    np.testing.assert_allclose(got, want, atol=2e-6)


def test_large_stacks_in_threads_give_the_same(monkeypatch, model):
    kinds = [("phase", "sum"), ("phase", "mean"), ("amplitude", "prod"), ("complex", 1)]
    one = [np.array(views.object_image(model, q, depth=d)) for q, d in kinds]
    monkeypatch.setattr(views, "PARALLEL_FROM", 1)
    model.derived.clear()
    for (q, d), want in zip(kinds, one, strict=True):
        np.testing.assert_array_equal(views.object_image(model, q, depth=d), want)


def test_change_between_two_saves(tmp_path):
    a, b = (open_model(write_v2_model(tmp_path / f"model_iter{i:04d}.hdf5", iteration=i))
            for i in (5, 6))
    for quantity, name in (("phase", "obj_phase"), ("amplitude", "obj_amp")):
        now, before = getattr(b, name)[0], getattr(a, name)[0]
        np.testing.assert_array_equal(
            views.object_change(b, a, quantity, depth="mean", fov="full"),
            (now - before).mean(0))  # the voxels' differences, not of two rounded means
    np.testing.assert_allclose(views.object_change(b, a, "amplitude", depth="prod", fov="full"),
                               b.obj_amp[0].prod(0) - a.obj_amp[0].prod(0))
