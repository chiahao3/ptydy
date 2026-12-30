import numpy as np

from ptydy.plugins.fast_acbf.config import FastAcbfConfig
from ptydy.plugins.fast_acbf.solver_job import (
    AutoTuneJob,
    RefineDefocusJob,
    RefineScanRotationJob,
)
from ptydy.plugins.fast_acbf.worker import FastAcbfJobState, FastAcbfRunner


class _EmptyAberrationState:
    coeffs = {}


class _FakeSolver:
    device = "cpu"
    rotation_deg = 0.0
    coord_transform = {}
    ab_state = _EmptyAberrationState()

    def __init__(self):
        self.refine_all_kwargs = None
        self.probe_frames = []

    def refine_flips(self, **kwargs):
        raise AssertionError("auto_tune should not pre-run refine_flips")

    def refine_scan_rotation(self, **kwargs):
        raise AssertionError("auto_tune should not pre-run refine_scan_rotation")

    def refine_defocus(self, **kwargs):
        raise AssertionError("auto_tune should not pre-run refine_defocus")

    def refine_all_params(self, **kwargs):
        self.refine_all_kwargs = kwargs

    dk = 0.5
    bf_mask = np.array([[0, 1], [1, 1]], dtype=np.float32)

    def get_probe(self, frame="detector", upscale=None):
        self.probe_frames.append((frame, upscale))
        return np.ones((2, 2), dtype=np.complex64)

    def get_chi_surface(self, frame="detector"):
        return np.full((2, 2), 3.0, dtype=np.float32)

    def get_yx_shifts_ang(self, frame="detector"):
        return np.zeros((3, 2), dtype=np.float32)


class _FakeRefinementSolver(_FakeSolver):
    def __init__(self):
        super().__init__()
        self.refine_defocus_kwargs = None
        self.refine_rotation_kwargs = None

    def refine_defocus(self, **kwargs):
        self.refine_defocus_kwargs = kwargs

    def refine_scan_rotation(self, **kwargs):
        self.refine_rotation_kwargs = kwargs


def test_refine_defocus_passes_detailed_search_options():
    solver = _FakeRefinementSolver()
    cfg = FastAcbfConfig(
        focus_sign="none",
        defocus_range_min_angstrom=-15.0,
        defocus_range_max_angstrom=25.0,
        defocus_range_tolerance_factor=10.0,
        pad_width=2,
    )

    RefineDefocusJob().execute(solver, cfg, lambda _msg: None)

    assert solver.refine_defocus_kwargs["search_range"] == (-15.0, 25.0)
    assert solver.refine_defocus_kwargs["search_halfwidth"] is None
    assert solver.refine_defocus_kwargs["defocus_range_tolerance_factor"] == 10.0
    assert solver.refine_defocus_kwargs["method"] == "max"
    assert solver.refine_defocus_kwargs["pad_width"] == 2
    assert "fov" not in solver.refine_defocus_kwargs


def test_refine_scan_rotation_passes_detailed_search_options():
    solver = _FakeRefinementSolver()
    cfg = FastAcbfConfig(fine_rotation_halfwidth_deg=20.0, fine_rotation_points=13)

    RefineScanRotationJob().execute(solver, cfg, lambda _msg: None)

    assert solver.refine_rotation_kwargs["search_range"] is None
    assert solver.refine_rotation_kwargs["search_halfwidth"] == 20.0
    assert solver.refine_rotation_kwargs["num_points"] == 13
    assert solver.refine_rotation_kwargs["method"] == "brent"
    assert "xatol" not in solver.refine_rotation_kwargs
    assert "fov" not in solver.refine_rotation_kwargs


def test_auto_tune_calls_fast_acbf_refine_all_params_directly(monkeypatch):
    solver = _FakeSolver()
    reconstructed_modes = []
    results = []
    runner = FastAcbfRunner(
        job=AutoTuneJob(),
        data=np.zeros((1, 1, 2, 2), dtype=np.float32),
        config=FastAcbfConfig(
            mode="acBF",
            output_frame="scan",
            refinement_mode="tcBF",
            pad_width=2,
            upscale=1.5,
            upscale_method="nearest",
            focus_sign="none",
            defocus_range_min_angstrom=-10.0,
            defocus_range_max_angstrom=20.0,
            defocus_range_tolerance_factor=12.0,
            rotation_points=23,
            fine_rotation_halfwidth_deg=10.0,
            fine_rotation_points=13,
        ),
        state=FastAcbfJobState(),
    )
    monkeypatch.setattr(runner, "_get_solver", lambda: solver)

    def reconstruct(_solver, mode):
        reconstructed_modes.append(mode)
        return np.ones((2, 2), dtype=np.float32)

    monkeypatch.setattr(runner, "_reconstruct", reconstruct)

    failures = []
    runner.failed.connect(failures.append)
    runner.finished_result.connect(results.append)
    runner.run()

    assert failures == []
    assert solver.refine_all_kwargs is not None
    assert "targets" not in solver.refine_all_kwargs
    assert solver.refine_all_kwargs["mode"] == "tcBF"
    assert solver.refine_all_kwargs["pad_width"] == 2
    assert "fov" not in solver.refine_all_kwargs
    assert solver.refine_all_kwargs["upscale"] == 1.5
    assert solver.refine_all_kwargs["upscale_method"] == "nearest"
    assert solver.refine_all_kwargs["defocus_range"] == (-10.0, 20.0)
    assert solver.refine_all_kwargs["defocus_range_tolerance_factor"] == 12.0
    assert solver.refine_all_kwargs["rotation_num_points"] == 23
    assert solver.refine_all_kwargs["fine_rotation_halfwidth"] == 10.0
    assert solver.refine_all_kwargs["fine_rotation_xatol"] == 0.1
    assert "fine_rotation_num_points" not in solver.refine_all_kwargs
    assert solver.probe_frames == [("scan", 1.5)]
    assert reconstructed_modes == ["acBF"]
    assert results[0]["mode"] == "acBF"


def test_optics_diagnostics_pixel_sizes_and_chi_mask():
    from ptydy.plugins.fast_acbf.worker import optics_diagnostics

    d = optics_diagnostics(_FakeSolver(), "scan", 1.0)
    assert d["probe_complex"].dtype == np.complex64
    assert d["probe_pixel_size"] == 1.0  # 1 / (2 px * 0.5 1/A)
    assert np.isnan(d["chi"][0, 0]) and d["chi"][1, 1] == 3.0  # NaN outside the BF disk
    assert list(zip(d["bf_rows"], d["bf_cols"], strict=True)) == [(0, 1), (1, 0), (1, 1)]


class _PreparableSolver:
    """Records what the runner does to a cached solver."""

    def __init__(self):
        self.prepared = []
        self.ab_state = _EmptyAberrationState()

    def set_flips(self, *flags):
        pass

    def set_rotation_deg(self, value):
        pass

    def clear_basis_cache(self):
        pass

    def prepare_vbf(self, **kwargs):
        self.prepared.append(kwargs)


def test_upscale_change_reuses_the_cached_solver(monkeypatch):
    """Upscale, its method and the padding re-grid the cached solver (prepare_vbf); only
    settings in the signature rebuild it, and only a build converts the data."""
    from ptydy.plugins.fast_acbf import worker as worker_module

    built = []
    state = FastAcbfJobState()

    def build(cfg, data, device):
        assert state.solver is None  # the previous solver is let go before a rebuild
        built.append(data.dtype)
        return _PreparableSolver()

    monkeypatch.setattr(worker_module, "build_solver", build)
    calibrated = dict(max_alpha_mrad=20.0, scan_step_angstrom=1.0, dk_inv_angstrom=0.01,
                      wavelength_angstrom=0.025, device="cpu")
    data = np.zeros((2, 2, 4, 4), dtype=np.uint16)

    def solver_for(**settings):
        runner = FastAcbfRunner(job=AutoTuneJob(), data=data, state=state,
                                config=FastAcbfConfig(**calibrated, **settings))
        return runner._get_solver()

    first = solver_for(upscale=1.0)
    again = solver_for(upscale=2.0, upscale_method="zero_insert", pad_width=3)
    assert again is first and built == [np.float32]
    assert first.prepared[-1] == {"upscale": 2.0, "upscale_method": "zero_insert",
                                  "pad_width": 3}
    assert solver_for(upscale=2.0, max_order=3) is not first and len(built) == 2
