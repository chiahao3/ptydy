"""Small PtyRAD model files and recon folders in the v1 and v2 layouts, for tests and demos.

The layouts copy real files (PtyRAD 1.0.0 and :data:`~.model.V2_CHECKED`): same group and
dataset names, dtypes and encodings (v1: ``"__NONE__"`` for ``None``, lists with ``None``
stored as their ``repr``; v2: strings as they are, nothing for ``None``, soft links and
units). The content is synthetic: a smooth phase object and a probe made from known aberrations (:func:`stem_probe`, the same
construction as PtyRAD's ``make_stem_probe``).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import h5py
import numpy as np

from .h5 import NONE
from .model import V2_CHECKED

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
    "schema": 2,
    "experiment": {"kv": 80.0, "conv_angle": 24.9,
                   "scan": {"n_scans": 36, "n_slow": 6, "n_fast": 6, "step_size": 0.43},
                   "calibration": {"mode": "fitRBF", "value": None}},
    "data": {"source": "file", "file": {"path": "/data/scan_x128_y128.raw", "key": None},
             "flipT": [1, 0, 0], "crop": None},
    "probe": {"type": "pixel", "n_modes": 2, "init": {"aberrations": {"C10": 50.0}},
              "optimize": {"pixels": {"lr": 1e-4}}, "constraints": {}},
    "object": {"type": "pixel", "n_modes": 1, "n_slices": 3, "slice_thickness": 2.0,
               "warp": None, "optimize": {"amp": {"lr": 5e-4}, "phase": {"lr": 5e-4}}},
    "positions": {"init": {"scan_affine": None, "rand_std": 0.15},
                  "optimize": {"shifts": {"lr": 5e-4}}},
    "detector": {"blur_std": None},
    "loss": {"single": {"weight": 1.0, "dp_pow": 0.5},
             "sparse_phase": {"weight": 0.1, "ln_order": 1}},
    "recon": {"niter": 20, "batch_size": 16, "grouping": "random", "seed": 42,
              "indices": {"mode": "full"}, "optimizer": {"name": "Adam", "configs": {}}},
    "output": {"dir": "output/", "save_every": 5, "save": ["model"], "figures": ["all"]},
    "compute": {"backend": "torch"},
    "resume": None,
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


def write_v1_model(path: str | os.PathLike, iteration: int = 10, indices=None, **kw) -> Path:
    """A PtyRAD 1.x ``model_iter*.hdf5``; ``indices``: the positions reconstructed
    (``INDICES_MODE``; default all)."""
    d = _demo_arrays(iteration, **kw)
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
            "slice_thickness": np.float32(2.0)})
        _write(f, "model_attributes", {
            "crop_pos": d["crop_pos"], "N_scan_slow": np.int32(6), "N_scan_fast": np.int32(6),
            "dx": np.float32(d["dx"]), "dk": np.float32(1 / (d["dx"] * 32)),
            "lambd": np.float32(d["lam"]), "omode_occu": np.ones(1, np.float32),
            "slice_thickness": np.float32(2.0), "meas_Npix": 32, "simu_Npix": 32,
            "simu_match_mode": None, "scan_affine": None, "probe_int_sum": np.float32(1.0),
            "detector_blur_std": None, "tilt_obj": False,
            "lr_params": {"obja": 5e-4, "objp": 5e-4, "probe": 1e-4}})
        _write(f, "params", V1_PARAMS)
    return path


def _write_v2(f: h5py.File, path: str, value, units: str | None = None,
              axes: str | None = None, **attrs) -> None:
    """One dataset the way PtyRAD v2 writes it: nothing for ``None``, attributes for what
    the array is (``units``, ``axes``) and how it was learned (``lr``, ...)."""
    if value is None:
        return
    if isinstance(value, list) and all(isinstance(v, str) for v in value):
        value = np.array(value, dtype=h5py.string_dtype())
    f[path] = value
    for key, v in {"units": units, "axes": axes, **attrs}.items():
        if v is not None:
            f[path].attrs[key] = v


def write_v2_model(path: str | os.PathLike, iteration: int = 10, probe_type: str = "pixel",
                   indices=None, params: dict | None = None, **kw) -> Path:
    """A PtyRAD v2 (:data:`~.model.V2_CHECKED`) ``model_iter*.hdf5``.
    ``probe_type="parametric"`` adds the aberration coefficients of each base wave and
    their history. ``params``: top-level sections to replace in :data:`V2_PARAMS` (e.g.
    ``resume``)."""
    import yaml

    ab = {"C01a": 0.0, "C01b": 0.0, "C10": 50.0, "C12a": 8.0, "C12b": -5.0}
    d = _demo_arrays(iteration, aberrations={k: v for k, v in ab.items() if k > "C01b"}, **kw)
    parametric = probe_type == "parametric"
    settings = {**V2_PARAMS, **(params or {})}
    if parametric:
        settings["probe"] = {**V2_PARAMS["probe"], "type": "parametric"}
    resume = settings["resume"] or {}
    start = "fresh"
    if resume:
        start = (f"exact continuation of {resume['from']} (iterations N+1..N+niter)"
                 if resume["mode"] == "exact" else
                 f"warm start of probe, object from {resume['from']} (iterations 1..niter, "
                 "fresh schedules)")
    n = len(d["loss"])
    its = np.arange(1, n + 1)
    n_modes = len(d["probe"])
    learned = {"start_iter": 1}
    path = Path(path)
    with h5py.File(path, "w") as f:
        def put(*args, **attrs):
            _write_v2(f, *args, **attrs)

        put("ptyrad_schema", 2)
        for key, v in {"ptyrad_version": V2_CHECKED, "python": "3.12.3", "torch": "2.13.0",
                       "cuda": "13.0", "host": "demo", "gpu": "cpu", "command": "ptyrad run",
                       "started": "2026-12-26T11:00:00+00:00",
                       "finished": "2026-12-26T11:01:00+00:00",
                       "lineage": json.dumps({"probe": [{"action": "Simulated"}]}),
                       "git/commit": "0" * 40, "git/dirty": False,
                       "data/file/path": "/data/scan_x128_y128.raw"}.items():
            put(f"provenance/{key}", v)
        text = yaml.safe_dump(settings, sort_keys=False)
        put("params/original", "# demo params\n" + text)
        put("params/resolved", text)
        put("params/active", "Loss         single (weight 1.0, dp_pow 0.5)")
        put("calibration/dx", d["dx"], "Ang")
        put("calibration/dk", 1 / (d["dx"] * 32), "1/Ang")
        put("calibration/wavelength", d["lam"], "Ang")
        put("calibration/conv_angle", 24.9, "mrad")
        put("calibration/length_unit", "Ang")
        put("run/niter", iteration)
        put("run/seed", 42)
        put("run/indices", np.arange(len(d["crop_pos"])) if indices is None
            else np.asarray(indices, np.int64), "index")
        put("run/iter_time", 0.8, "s")
        for key, v in {"compiled": False, "multi_gpu_mode": "single", "n_ranks": 1,
                       "micro_batch": 16, "parts_per_update": 1, "resumable": False,
                       "start": start, "iteration_frame":
                       "continued" if resume.get("mode") == "exact" else "from 1"}.items():
            put(f"run/{key}", v)

        c = "components/object"
        for name in ("amp", "phase"):
            put(f"{c}/optimized/{name}", d[name], "rad" if name == "phase" else "dimensionless",
                "mode,z,y,x", lr=5e-4, **learned)
            f.require_group(f"{c}/derived")[name] = h5py.SoftLink(f"/{c}/optimized/{name}")
        put(f"{c}/fixed/thickness", np.float32(2.0), "Ang")
        put(f"{c}/fixed/tilts", np.zeros((1, 2), np.float32), "mrad", "position,yx")
        for key, v in {"type": "PixelObject", "n_slices": d["phase"].shape[1],
                       "omode_occu": np.ones(1), "shape": np.array(d["phase"].shape),
                       "window": np.array([32, 32])}.items():
            put(f"{c}/config/{key}", v)

        c = "components/probe"
        put(f"{c}/derived/modes", d["probe"], "sqrt_intensity", "mode,y,x")
        put(f"{c}/fixed/int_sum", 1.0, "intensity")
        put(f"{c}/config/type", "ParametricProbe" if parametric else "PixelProbe")
        put(f"{c}/config/n_modes", n_modes)
        put(f"{c}/config/shape", np.array(d["probe"].shape[-2:]))
        if parametric:
            put(f"{c}/config/strategy", "multi")
            put(f"{c}/config/terms/1", ["10a", "12a", "12b"])
            put(f"{c}/optimized/aberr_o1", np.zeros((n_modes, 3), np.float32), "internal",
                "dim0,dim1", lr=1e-2, **learned)
            put(f"{c}/optimized/aperture_radius", np.array([24.9], np.float32), "mrad",
                lr=2e-3, **learned)
            for i in range(n_modes):
                for k, v in ab.items():
                    put(f"{c}/derived/aberrations/{i}/{k}", v, "Ang")
        else:
            put(f"{c}/optimized/pixels",
                d["probe"].view(np.float32).reshape(*d["probe"].shape, 2), "internal",
                "mode,y,x,complex", lr=1e-4, derived=f"/{c}/derived/modes", **learned)

        c = "components/positions"
        put(f"{c}/fixed/crop_pos", d["crop_pos"], "pixel", "position,yx")
        put(f"{c}/fixed/init_shifts", d["init"], "pixel", "position,yx")
        put(f"{c}/optimized/shifts", d["shifts"], "pixel", "position,yx", lr=5e-4, **learned)
        put(f"{c}/derived/positions", d["crop_pos"].astype(np.float32) + d["shifts"], "pixel",
            "position,yx")
        for key, v in {"type": "PositionModel", "n_scan_slow": 6, "n_scan_fast": 6}.items():
            put(f"{c}/config/{key}", v)

        c = "components/detector"
        put(f"{c}/fixed/blur_std", np.float32(0.0), "pixel")
        for key, v in {"type": "DetectorModel", "meas_npix": 32, "simu_npix": 32}.items():
            put(f"{c}/config/{key}", v)

        history = {
            "loss": {"total": d["loss"], "single": d["loss"] - 0.001,
                     "sparse_phase": np.full(n, 0.001)},
            "time": {"seconds": np.full(n, 0.8)},
            "dz": {"value": np.full(n, 2.0)},
            "tilt": {"tilt_y": np.zeros(n), "tilt_x": np.zeros(n)},
            "lr": {"object.amp": np.full(n, 5e-4), "object.phase": np.full(n, 5e-4),
                   "positions.shifts": np.full(n, 5e-4),
                   "probe.aberr_o1" if parametric else "probe.pixels": np.full(n, 1e-4)},
        }
        if parametric:
            history["aberrations"] = {k: np.full(n, v) for k, v in ab.items()}
        for group, series in history.items():
            put(f"history/{group}/iter", its)
            for key, v in series.items():
                put(f"history/{group}/{key}", v)
        for key, v in {"probe": 0.5, "objp_fg": 0.3}.items():
            put(f"history/convergence/{key}/iter", np.array([iteration]))
            put(f"history/convergence/{key}/value", np.array([v]))
        put("history/batch_loss/single", np.full(4, d["loss"][-1]))
        put("history/batch_loss/sparse_phase", np.full(4, 0.001))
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
        else "# demo params\nschema: 2\nrecon:\n  niter: 20\noutput:\n  save_every: 5\n")
    if log:
        lines = [log_line(i, 0.5 * np.exp(-i / 6) + 0.3) for i in range(1, max(iterations) + 1)]
        if finished:
            lines.append("2026-10-13 01:28:42,580 - ### The PtyRADSolver is finished in "
                         "61.2 sec, or 1 min 1.2 sec ###")
        (folder / "20261013_011829_ptyrad_log.txt").write_text("\n".join(lines) + "\n")
    return folder


def log_line(iteration: int, loss: float, seconds: float | str = 1.25,
             stamp: str = "2026-10-13 01:18:35,105") -> str:
    """One iteration line of a PtyRAD log (``seconds``: a number, or the text PtyRAD
    writes from one minute on, e.g. ``"1 min 2.500 sec"``)."""
    took = seconds if isinstance(seconds, str) else f"{seconds:.3f} sec"
    return (f"{stamp} - Iter: {iteration}, Total Loss: {loss:.4f}, loss_single: "
            f"{loss - 0.001:.4f}, loss_poissn: 0.0000, loss_pacbed: 0.0000, loss_sparse: "
            f"0.0010, loss_simlar: 0.0000, in {took}")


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


def write_phaser_model(path: str | os.PathLike, iteration: int = 10, version: str = "0.2",
                       plan: str | None = None, **demo) -> dict:
    """A phaser state file (:mod:`.phaser`) with the arrays of :func:`_demo_arrays`, on
    phaser's axes: object pixels at ``corner + i * sampling`` Å, positions in Å. ``plan`` is
    the text the ``post_init`` hook saves. Returns the arrays."""
    d = _demo_arrays(iteration, **demo)
    n = d["probe"].shape[-1]
    n_scan = int(np.sqrt(len(d["crop_pos"])))
    dx, corner = d["dx"], np.array([-7.0, -9.0])
    text = h5py.string_dtype()

    def angstrom(shifts):  # the inverse of ObjectSampling._pos_to_object_idx
        yx = (d["crop_pos"] + shifts.astype(float) + (n - 1) / 2) * dx + corner
        return yx.reshape(n_scan, n_scan, 2)

    its = np.arange(1, iteration + 1)
    with h5py.File(path, "w") as f:
        f.create_dataset("type", data="phaser_state", dtype=text)
        f.create_dataset("version", data=version, dtype=text)
        f["wavelength"] = float(d["lam"])
        f["probe/data"] = d["probe"]
        f["probe/sampling"], f["probe/extent"] = [dx, dx], [n * dx, n * dx]
        obj = (d["amp"] * np.exp(1j * d["phase"]))[0].astype(np.complex64)
        f["object/data"] = obj
        f["object/thicknesses"] = np.full(len(obj), 2.0, np.float32) if len(obj) > 1 \
            else np.zeros(0, np.float32)
        f["object/sampling"], f["object/corner"] = [dx, dx], corner
        f["object/region_min"] = f["object/region_max"] = h5py.Empty(np.float64)
        for k, v in {"engine_num": 1, "engine_iter": iteration, "total_iter": iteration}.items():
            f[f"iter/{k}"] = np.uint64(v)
        if version == "0.1":
            f["scan"] = angstrom(d["shifts"])
            f["progress/iters"], f["progress/detector_errors"] = its, d["loss"]
            return d
        f["scan/data"], f["scan/initial"] = angstrom(d["shifts"]), angstrom(d["init"])
        rows, cols = np.indices((n_scan, n_scan)).tolist()
        f.create_dataset("scan/meta", dtype=text, data=json.dumps(
            {"type": "raster", "raster_rows": rows, "raster_cols": cols}))
        if plan is not None:
            f.create_dataset("probe/meta", dtype=text, data=json.dumps({"plan_yaml": plan}))
        f["progress/total_loss/iters"], f["progress/total_loss/values"] = its, d["loss"]
        f["progress/time/iters"] = np.arange(iteration + 1)
        f["progress/time/values"] = 3.0 + 1.5 * np.arange(iteration + 1)
    return d
