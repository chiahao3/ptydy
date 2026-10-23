"""Small PtyRAD model files and recon folders in the v1 and v2 layouts, for tests and demos.

The layouts copy real files (PtyRAD 1.0.0 and the v2 rewrite at schema 2, October 2026):
same group and dataset names, dtypes and encodings (``"__NONE__"`` for ``None``, bytes
strings, lists with ``None`` stored as their ``repr``). The content is synthetic: a
smooth phase object and a probe made from known aberrations (:func:`stem_probe`, the same
construction as PtyRAD's ``make_stem_probe``).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import h5py
import numpy as np

from .h5 import NONE

V1_PARAMS = {
    "init_params": {
        "probe_kv": 80.0, "probe_conv_angle": 24.9, "probe_illum_type": "electron",
        "probe_aberrations": {"C10": 50.0}, "probe_pmode_max": 2, "meas_Npix": 32,
        "pos_N_scan_slow": 6, "pos_N_scan_fast": 6, "pos_scan_step_size": 0.43,
        "obj_Nlayer": 3, "obj_slice_thickness": 2.0, "obj_omode_max": 1,
        "meas_flipT": [1, 0, 0], "meas_crop": [None, None, [2, 30], [2, 30]],
        "meas_params": {"path": "/data/scan_x128_y128.raw", "key": None},
        "random_seed": None,
    },
    "recon_params": {"NITER": 20, "SAVE_ITERS": 5, "BATCH_SIZE": {"size": 16,
                                                                   "grad_accumulation": 1},
                     "GROUP_MODE": "random", "INDICES_MODE": {"mode": "full"},
                     "output_dir": "output/", "selected_figs": ["loss", "forward"]},
    "model_params": {"optimizer_params": {"name": "Adam", "load_state": None},
                     "detector_blur_std": None},
    "params_path": "params/demo.yaml",
}

V2_PARAMS = {
    "experiment": {"kv": 80.0, "conv_angle": 24.9, "illum_type": "electron", "meas_Npix": 32,
                   "scan": {"N_slow": 6, "N_fast": 6, "step_size": 0.43, "N_scans": 36}},
    "data": {"flipT": [1, 0, 0], "params": {"path": "/data/scan_x128_y128.raw", "key": None},
             "crop": None},
    "model": {"object": {"type": "pixel", "n_slices": 3, "slice_thickness": 2.0, "omode": 1,
                         "warp": None},
              "probe": {"type": "pixel", "n_modes": 2, "max_order": 3,
                        "init": {"aberrations": {"C10": 50.0}}}},
    "recon": {"niter": 20, "save_iters": 5, "batch": {"size": 16, "grad_accumulation": 1},
              "grouping": "random", "indices": {"mode": "full"}, "output_dir": "output/",
              "selected_figs": ["all"]},
    "optim": {"optimizer": {"name": "Adam", "load_state": None}, "scheduler": None},
    "params_path": "params/demo.yaml",
}


def wavelength(kv: float) -> float:
    """Relativistic electron wavelength in Å."""
    v = kv * 1e3
    return 12.2643 / np.sqrt(v * (1 + 0.978476e-6 * v))


def stem_probe(n: int, dx: float, kv: float, conv_angle: float,
               aberrations: dict[str, float]) -> np.ndarray:
    """A STEM probe (beam centred, ``sum |psi|^2 = 1``) the way PtyRAD builds it:
    ``psi_k = aperture * exp(-1j chi)`` on ``fftshift(fftfreq(n, dx))``, then
    ``fftshift(ifft2(ifftshift(psi_k)))``. ``aberrations`` in Krivanek Cartesian names
    (``C10``, ``C12a``, ...; Å)."""
    from .aberrations import chi_surface

    lam = wavelength(kv)
    k = np.fft.fftshift(np.fft.fftfreq(n, dx))
    ky, kx = np.meshgrid(k, k, indexing="ij")
    chi = chi_surface(aberrations, kx, ky, lam)
    mask = np.hypot(kx, ky) <= conv_angle / 1e3 / lam
    psi = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(mask * np.exp(-1j * chi))))
    return (psi / np.sqrt((np.abs(psi) ** 2).sum())).astype(np.complex64)


def _demo_arrays(iteration: int, n_probe: int = 32, n_slices: int = 3, n_scan: int = 6,
                 pmodes: int = 2, seed: int = 0, aberrations: dict | None = None):
    rng = np.random.default_rng(seed)
    dx = 0.25
    step = 2
    ny = nx = n_probe + step * (n_scan - 1) + 8
    yy, xx = np.mgrid[:ny, :nx]
    progress = 1 - np.exp(-iteration / 8)
    phase = np.zeros((1, n_slices, ny, nx), np.float32)
    for z in range(n_slices):
        phase[0, z] = progress * (0.6 + 0.1 * z) * (np.cos(2 * np.pi * yy / 7.0)
                                                   * np.cos(2 * np.pi * xx / 9.0) + 1) / 2
    amp = (1 - 0.05 * phase).astype(np.float32)
    ab = {"C10": 50.0, "C12a": 8.0, "C12b": -5.0} if aberrations is None else aberrations
    p0 = stem_probe(n_probe, dx, 80.0, 24.9, ab)
    modes = [p0]
    for m in range(1, pmodes):
        modes.append((np.roll(p0, m, axis=-1) * 0.3 ** m).astype(np.complex64))
    probe = np.stack(modes).astype(np.complex64)
    ys, xs = np.mgrid[:n_scan, :n_scan]
    crop_pos = np.stack([4 + step * ys.ravel(), 4 + step * xs.ravel()], 1).astype(np.int32)
    init = rng.uniform(-0.3, 0.3, crop_pos.shape).astype(np.float32)
    shifts = (init + progress * 0.2 * rng.standard_normal(crop_pos.shape)).astype(np.float32)
    loss = 0.5 * np.exp(-np.arange(1, iteration + 1) / 6) + 0.3
    return dict(dx=dx, phase=phase, amp=amp, probe=probe, crop_pos=crop_pos, init=init,
                shifts=shifts, loss=loss, lam=wavelength(80.0))


def _write(group: h5py.Group, key: str, value) -> None:
    """One value in PtyRAD's encoding."""
    if isinstance(value, dict):
        sub = group.create_group(key)
        for k, v in value.items():
            _write(sub, k, v)
        return
    if value is None:
        group.create_dataset(key, data=NONE, dtype=h5py.string_dtype())
    elif isinstance(value, str):
        group.create_dataset(key, data=value, dtype=h5py.string_dtype())
    elif isinstance(value, (list, tuple)):
        if any(v is None or isinstance(v, (list, tuple, dict)) for v in value) and not \
                _rectangular(value):
            group.create_dataset(key, data=repr(list(value)), dtype=h5py.string_dtype())
        elif value and all(isinstance(v, str) for v in value):
            group.create_dataset(key, data=np.array(value, dtype=object),
                                 dtype=h5py.string_dtype())
        else:
            group.create_dataset(key, data=np.asarray(value))
    else:
        group.create_dataset(key, data=value)


def _rectangular(value) -> bool:
    try:
        a = np.asarray(value)
    except ValueError:
        return False
    return a.dtype.kind in "biuf"


def write_v1_model(path: str | os.PathLike, iteration: int = 10, indices=None,
                   affine: tuple | None = None, **kw) -> Path:
    """A PtyRAD 1.x ``model_iter*.hdf5``; ``indices``: the positions reconstructed
    (``INDICES_MODE``; default all). ``affine``: the ``scan_affine`` (scale, asymmetry,
    rotation, shear) of a run with affine position refinement (``pos_ref``,
    ``probe_pos_affine``, ``probe_pos_offsets``; the refined affine has moved off it)."""
    d = _demo_arrays(iteration, **kw)
    pos_attrs, pos_opt = {}, {}
    if affine is not None:
        from .affine import compose_affine

        rng = np.random.default_rng(1)
        ref = (d["crop_pos"] + rng.uniform(-0.4, 0.4, d["crop_pos"].shape)).astype(np.float32)
        mu = ref.mean(0)
        a_opt = compose_affine(*affine) + np.array([[0.01, -0.03], [0.02, -0.01]])
        offsets = (ref - mu) @ a_opt + mu + d["shifts"] - d["crop_pos"]
        pos_attrs = {"pos_ref": ref, "probe_pos_offsets": offsets.astype(np.float32),
                     "scan_affine": np.asarray(affine, np.float64)}
        pos_opt = {"probe_pos_affine": (a_opt - np.eye(2)).astype(np.float32)}
    n = len(d["loss"])
    path = Path(path)
    with h5py.File(path, "w") as f:
        f.attrs["provenance_json"] = json.dumps({"probe": [{"action": "Simulated"}]})
        _write(f, "ptyrad_version", "1.0.0")
        _write(f, "niter", iteration)
        _write(f, "avg_iter_t", 1.25)
        _write(f, "random_seed", 42)
        _write(f, "optim_state_dict", None)
        _write(f, "scheduler_state_dict", None)
        _write(f, "output_path", str(path.parent))
        f.create_dataset("indices", data=np.arange(len(d["crop_pos"])) if indices is None
                         else np.asarray(indices, np.int64))
        f.create_dataset("loss_iters", data=np.stack([np.arange(1, n + 1), d["loss"]], 1))
        f.create_dataset("iter_times", data=np.full(n, 1.25))
        f.create_dataset("dz_iters", data=np.stack([np.arange(1, n + 1), np.full(n, 2.0)], 1))
        _write(f, "lr_iters", {"niter": np.arange(1, n + 1), "obja": np.full(n, 5e-4),
                               "objp": np.full(n, 5e-4), "probe": np.full(n, 1e-4),
                               "probe_pos_shifts": np.full(n, 5e-4)})
        _write(f, "avg_tilt_iters", {"niter": np.arange(1, n + 1), "tilt_x": np.zeros(n),
                                     "tilt_y": np.zeros(n)})
        _write(f, "convergence_iters", {"probe": np.array([[iteration, 0.5]]),
                                        "objp_fg": np.array([[iteration, 0.3]])})
        _write(f, "avg_losses", {"loss_single": float(d["loss"][-1]), "loss_sparse": 0.001})
        _write(f, "batch_losses", {"loss_single": np.full(4, d["loss"][-1])})
        _write(f, "optimizable_tensors", {
            "obja": d["amp"], "objp": d["phase"], "probe": d["probe"],
            "probe_pos_shifts": d["shifts"], "obj_tilts": np.zeros((1, 2), np.float32),
            "slice_thickness": np.float32(2.0), **pos_opt})
        _write(f, "model_attributes", {
            "crop_pos": d["crop_pos"], "N_scan_slow": np.int32(6), "N_scan_fast": np.int32(6),
            "dx": np.float32(d["dx"]), "dk": np.float32(1 / (d["dx"] * 32)),
            "lambd": np.float32(d["lam"]), "omode_occu": np.ones(1, np.float32),
            "slice_thickness": np.float32(2.0), "meas_Npix": 32, "simu_Npix": 32,
            "simu_match_mode": None, "scan_affine": None, "probe_int_sum": np.float32(1.0),
            "detector_blur_std": None, "tilt_obj": False,
            "lr_params": {"obja": 5e-4, "objp": 5e-4, "probe": 1e-4}, **pos_attrs})
        _write(f, "params", V1_PARAMS)
    return path


def write_v2_model(path: str | os.PathLike, iteration: int = 10,
                   probe_type: str = "pixel", indices=None, **kw) -> Path:
    """A PtyRAD v2 (schema 2) ``model_iter*.hdf5``; ``probe_type="aberration"`` adds
    the per-mode aberration coefficients and their history."""
    ab = {"C10": 50.0, "C12a": 8.0, "C12b": -5.0}
    d = _demo_arrays(iteration, aberrations=ab, **kw)
    n = len(d["loss"])
    path = Path(path)
    probe_meta = {"dx": d["dx"], "lambd": d["lam"], "n_modes": len(d["probe"]),
                  "shape": np.array(d["probe"].shape[-2:]),
                  "type": "AberrationProbe" if probe_type == "aberration" else "PixelProbe"}
    probe_tensors = {"modes": d["probe"]}
    history = {"loss_iters": np.stack([np.arange(1, n + 1), d["loss"]], 1),
               "iter_times": np.full(n, 0.8),
               "dz_iters": np.stack([np.arange(1, n + 1), np.full(n, 2.0)], 1),
               "lr_iters": {"niter": np.arange(1, n + 1), "object.amp": np.full(n, 5e-4),
                            "object.phase": np.full(n, 5e-4), "probe.pixels": np.full(n, 1e-4),
                            "positions.shifts": np.full(n, 5e-4)},
               "avg_tilt_iters": {"niter": np.arange(1, n + 1), "tilt_x": np.zeros(n),
                                  "tilt_y": np.zeros(n)},
               "convergence_iters": {"probe": np.array([[iteration, 0.5]])},
               "probe_aberr_iters": {}, "warp_rms_iters": {}}
    if probe_type == "aberration":
        probe_meta["aberrations"] = {str(i): dict(ab) for i in range(len(d["probe"]))}
        probe_meta["strategy"] = "multi_aberration"
        probe_tensors["aberr_o1"] = np.zeros((len(d["probe"]), 3), np.float32)
        history["probe_aberr_iters"] = {"niter": np.arange(1, n + 1),
                                        **{k: np.full(n, v) for k, v in ab.items()}}
        history["lr_iters"]["probe.aberr_o1"] = np.full(n, 1e-2)
    with h5py.File(path, "w") as f:
        f.attrs["provenance_json"] = json.dumps({"probe": [{"action": "Simulated"}]})
        _write(f, "ptyrad_schema", 2)
        _write(f, "ptyrad_version", "1.0.0")
        _write(f, "niter", iteration)
        _write(f, "avg_iter_t", 0.8)
        _write(f, "optim_state_dict", None)
        _write(f, "scheduler_state_dict", None)
        _write(f, "output_path", str(path.parent))
        f.create_dataset("indices", data=np.arange(len(d["crop_pos"])) if indices is None
                         else np.asarray(indices, np.int64))
        _write(f, "avg_losses", {"loss_single": float(d["loss"][-1]), "loss_sparse": 0.001})
        _write(f, "batch_losses", {"loss_single": np.full(4, d["loss"][-1])})
        _write(f, "history", history)
        _write(f, "model_meta", {"conv_angle": 24.9, "dk": 1 / (d["dx"] * 32), "dx": d["dx"],
                                 "lambd": d["lam"], "length_unit": "Ang",
                                 "probe_int_sum": np.float32(1.0), "random_seed": None,
                                 "scan_affine": None})
        _write(f, "components", {
            "object": {"meta": {"dx": d["dx"], "lambd": d["lam"], "n_slices": d["phase"].shape[1],
                                "omode_occu": np.ones(1), "shape": np.array(d["phase"].shape),
                                "type": "PixelObject", "window": np.array([32, 32])},
                       "tensors": {"amp": d["amp"], "phase": d["phase"],
                                   "thickness": np.float32(2.0),
                                   "tilts": np.zeros((1, 2), np.float32)},
                       "param_specs": {"phase": {"lr": 5e-4, "start_iter": 1, "end_iter": None}}},
            "probe": {"meta": probe_meta, "tensors": probe_tensors, "param_specs": {}},
            "positions": {"meta": {"n_scan_fast": 6, "n_scan_slow": 6, "type": "PositionModel"},
                          "tensors": {"crop_pos": d["crop_pos"], "init_shifts": d["init"],
                                      "shifts": d["shifts"]},
                          "param_specs": {}},
            "detector": {"meta": {"meas_npix": 32, "simu_npix": 32, "blur_std": None,
                                  "type": "DetectorModel"},
                         "tensors": {"blur_std": np.float32(0.0)}, "param_specs": {}},
        })
        _write(f, "params", V2_PARAMS)
    return path


def write_recon_folder(folder: str | os.PathLike, version: str = "v2",
                       iterations=(5, 10, 15, 20), figures: bool = True,
                       log: bool = True, finished: bool = True, **kw) -> Path:
    """A PtyRAD output folder: ``model_iterNNNN.hdf5`` per saved iteration, summary
    PNGs (tiny placeholders), the params YAML and a log in PtyRAD's format."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    writer = write_v1_model if version == "v1" else write_v2_model
    for it in iterations:
        writer(folder / f"model_iter{it:04d}.hdf5", iteration=it, **kw)
        if figures:
            for name in ("summary_loss", "summary_probe_modes_real_amp"):
                write_png(folder / f"{name}_iter{it:04d}.png", value=it)
    if figures:
        write_png(folder / "summary_pos_grouping.png", value=1)
    (folder / "demo.yaml").write_text(
        "# demo params\nrecon_params:\n  NITER: 20\n  SAVE_ITERS: 5\n" if version == "v1"
        else "# demo params\nrecon:\n  niter: 20\n  save_iters: 5\n")
    if log:
        lines = [log_line(i, 0.5 * np.exp(-i / 6) + 0.3) for i in range(1, max(iterations) + 1)]
        if finished:
            lines.append("2026-10-13 01:28:42,580 - ### The PtyRADSolver is finished in "
                         "61.2 sec, or 1 min 1.2 sec ###")
        (folder / "20261013_011829_ptyrad_log.txt").write_text("\n".join(lines) + "\n")
    return folder


def log_line(iteration: int, loss: float, seconds: float = 1.25,
             stamp: str = "2026-10-13 01:18:35,105") -> str:
    """One iteration line of a PtyRAD log."""
    return (f"{stamp} - Iter: {iteration}, Total Loss: {loss:.4f}, loss_single: "
            f"{loss - 0.001:.4f}, loss_poissn: 0.0000, loss_pacbed: 0.0000, loss_sparse: "
            f"0.0010, loss_simlar: 0.0000, in {seconds:.3f} sec")


def write_png(path: str | os.PathLike, value: int = 0, size: tuple[int, int] = (24, 32)) -> Path:
    """A tiny valid PNG (gray level ``value``), standing in for a summary figure."""
    import struct
    import zlib

    h, w = size
    raw = b"".join(b"\x00" + bytes([value % 256]) * w for _ in range(h))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + tag + data + struct.pack(
            ">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
    path = Path(path)
    path.write_bytes(png)
    return path
