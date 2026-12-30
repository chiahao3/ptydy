"""PtyRAD model files (``model_iter*.hdf5``) as one normalised :class:`ReconModel`.

Two layouts are read, told apart by what the file holds, not by its version string:

- **PtyRAD v1** (1.x, ``ptyrad_schema`` absent): ``optimizable_tensors/{obja, objp,
  probe, probe_pos_shifts, obj_tilts, slice_thickness}``, ``model_attributes/{crop_pos,
  dx, dk, lambd, N_scan_slow, ...}``, histories at the top level (``loss_iters``,
  ``lr_iters/``, ...), ``params/`` = the validated v1 params (``init_params``,
  ``recon_params``, ...).
- **PtyRAD v2** (``ptyrad_schema = 2`` with a ``provenance/`` group; checked against
  :data:`V2_CHECKED`): ``components/<name>/{optimized, fixed, derived, config}`` for
  ``object``, ``probe``, ``positions``, ``detector`` (what was learned, what was not,
  the physical arrays, the settings); ``calibration/``; ``run/``; one group per history
  under ``history/``; ``params/{original, resolved, active}`` = texts, ``resolved`` the
  full params as YAML. ``derived/`` always holds the object's ``amp`` / ``phase`` and the
  probe's complex ``modes``, so one reader covers every probe type; the other tensors
  (aberrations in internal units, warp fields, ...) are listed in
  :attr:`ReconModel.extra_tensors` without being read. A newer schema is read with the
  v2 reader and flagged in :attr:`ReconModel.warnings`.

  The private v2 development builds of October and November 2026 wrote other layouts under
  the same schema number: :mod:`.v2_private` (frozen, to be removed) reads those.

The state files of **phaser**, another ptychography code, are read too, by :mod:`.phaser`.

Conventions kept from PtyRAD (``ptyrad.analysis.extract``): arrays are ``[y, x]`` with
rows down; the object is ``(omode, Nz, Ny, Nx)`` and the complex object is
``amp * exp(1j * phase)``; probe modes are ``(pmode, Ny, Nx)`` with the beam centred;
``crop_pos`` is the *top-left* corner of each probe window, so probe centres are
``crop_pos + (Ny // 2, Nx // 2) + shifts`` in object pixels.

The reader is plain h5py / numpy: ptydy does not need PtyRAD installed to read either
layout.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from . import h5, phaser, v2_private

V1 = "ptyrad-v1"
V2 = "ptyrad-v2"
PHASER = "phaser"
FORMAT_LABELS = {V1: "PtyRAD v1", V2: "PtyRAD v2", PHASER: "phaser"}
KNOWN_V2_SCHEMA = 2
V2_CHECKED = "2.0.0.dev13"
"""The PtyRAD v2 tag this reader was last checked against, with files it wrote."""


OBJECT_ARRAYS = ("phase", "amp")
"""The two large arrays of a model, each read when something needs it."""


class NotAPtyradModel(ValueError):
    """The file is not a model file ptydy reads (PtyRAD's or phaser's)."""


# ---------------------------------------------------------------------- parameters
PARAMS: dict[str, tuple[str | None, str | None]] = {
    # canonical name: (v1 dotted path, v2 dotted path) in the saved params
    "kv": ("init_params.probe_kv", "experiment.kv"),
    "conv_angle": ("init_params.probe_conv_angle", "experiment.conv_angle"),
    "illum_type": ("init_params.probe_illum_type", None),
    "niter": ("recon_params.NITER", "recon.niter"),
    "save_iters": ("recon_params.SAVE_ITERS", "output.save_every"),
    "batch_size": ("recon_params.BATCH_SIZE.size", "recon.batch_size"),
    "grouping": ("recon_params.GROUP_MODE", "recon.grouping"),
    "indices_mode": ("recon_params.INDICES_MODE.mode", "recon.indices.mode"),
    "data_path": ("init_params.meas_params.path", "data.file.path"),
    "data_key": ("init_params.meas_params.key", "data.file.key"),
    "meas_npix": ("init_params.meas_Npix", None),
    "flipT": ("init_params.meas_flipT", "data.flipT"),
    "scan_step": ("init_params.pos_scan_step_size", "experiment.scan.step_size"),
    "n_scan_slow": ("init_params.pos_N_scan_slow", "experiment.scan.n_slow"),
    "n_scan_fast": ("init_params.pos_N_scan_fast", "experiment.scan.n_fast"),
    "init_aberrations": ("init_params.probe_aberrations", "probe.init.aberrations"),
    "n_slices": ("init_params.obj_Nlayer", "object.n_slices"),
    "slice_thickness": ("init_params.obj_slice_thickness", "object.slice_thickness"),
    "pmodes": ("init_params.probe_pmode_max", "probe.n_modes"),
    "omodes": ("init_params.obj_omode_max", "object.n_modes"),
    "object_type": (None, "object.type"),
    "probe_type": (None, "probe.type"),
    "optimizer": ("model_params.optimizer_params.name", "recon.optimizer.name"),
    "output_dir": ("recon_params.output_dir", "output.dir"),
    "selected_figs": ("recon_params.selected_figs", "output.figures"),
    "params_path": ("params_path", None),
}
"""One vocabulary for the settings both versions have, mapped to where each keeps them."""

PARAM_DEFAULTS = {"object_type": "pixel", "probe_type": "pixel"}
"""What v1 has without saying (it has one object and one probe type)."""


def params_version(params: dict | None) -> str | None:
    """``V1`` / ``V2`` for a params dict (a saved ``params`` group or a params YAML)."""
    if not isinstance(params, dict):
        return None
    if "init_params" in params or "recon_params" in params:
        return V1
    if any(k in params for k in ("experiment", "recon", "data", "probe", "object")):
        return V2
    return None


def param(params: dict | None, name: str, fmt: str | None = None, default: Any = None) -> Any:
    """Canonical setting ``name`` (a key of :data:`PARAMS`) from a params dict of
    either version."""
    fmt = fmt or params_version(params)
    if fmt not in (V1, V2):
        return default
    path = PARAMS[name][0 if fmt == V1 else 1]
    value = h5.nested(params, path) if path else None
    if value is None:
        value = PARAM_DEFAULTS.get(name, default)
    return value


_ITER_IN_NAME = re.compile(r"iter(\d+)\.(?:hdf5|h5)$", re.IGNORECASE)


def planned_iterations(params: dict | None, first: int | None = None) -> int | None:
    """The iteration a run with these params ends at. ``niter``, except for a v2 exact
    continuation (``resume.mode: exact``), which counts on from the saved run: there it is
    ``niter`` *more* iterations. ``first``: the first iteration the run did (its log),
    else the start is read from the name of the file it continues (``None`` if neither
    says)."""
    n = _int(param(params, "niter"))
    if n is None or h5.nested(params, "resume.mode") != "exact":
        return n
    if first is not None:
        return first - 1 + n
    found = _ITER_IN_NAME.search(str(h5.nested(params, "resume.from", "")))
    return int(found.group(1)) + n if found else None


# ---------------------------------------------------------------------- the model
@dataclass
class ReconModel:
    path: str
    format: str
    """``V1``, ``V2`` or ``PHASER``."""
    schema: int | str
    """PtyRAD's schema number, or the version of a phaser state file (``"0.2"``)."""
    ptyrad_version: str | None = None
    niter: int | None = None
    """The iteration this model was saved at."""

    # optimisable tensors
    obj_amp: np.ndarray | h5.ArrayInfo | None = None
    """``(omode, Nz, Ny, Nx)`` float32 (an :class:`~.h5.ArrayInfo` until loaded)."""
    obj_phase: np.ndarray | h5.ArrayInfo | None = None
    probe: np.ndarray | None = None
    """``(pmode, Ny, Nx)`` complex64, beam centred."""
    crop_pos: np.ndarray | None = None
    """``(N, 2)`` int, top-left ``[y, x]`` of each probe window in object pixels."""
    pos_shifts: np.ndarray | None = None
    """``(N, 2)`` float32 sub-pixel shifts (refined)."""
    init_pos_shifts: np.ndarray | None = None
    """``(N, 2)`` initial shifts (v2 only)."""
    obj_tilts: np.ndarray | None = None
    """``(1 or N, 2)`` crystal tilts ``(ty, tx)`` in mrad."""
    omode_occu: np.ndarray | None = None
    indices: np.ndarray | None = None

    # calibration (lengths in Å, as PtyRAD)
    dx: float | None = None
    dk: float | None = None
    lambd: float | None = None
    slice_thickness: float | None = None
    conv_angle: float | None = None
    """mrad."""
    kv: float | None = None
    n_scan_slow: int | None = None
    n_scan_fast: int | None = None
    scan_affine: Any = None
    probe_int_sum: float | None = None

    object_type: str = "pixel"
    probe_type: str = "pixel"

    # histories and losses
    history: dict = field(default_factory=dict)
    """``loss_iters`` ``(n, 2)`` (iteration, loss), ``iter_times``, ``dz_iters``,
    ``lr_iters`` / ``avg_tilt_iters`` / ``convergence_iters`` / ``probe_aberr_iters`` /
    ``warp_rms_iters`` (dicts), whichever the file has; v2 also ``loss_terms`` (each
    active term per iteration) and any other group under its own name."""
    batch_losses: dict = field(default_factory=dict)
    avg_losses: dict = field(default_factory=dict)
    avg_iter_t: float | None = None
    random_seed: Any = None

    aberrations: list[dict] = field(default_factory=list)
    """Per base wave, the aberration coefficients PtyRAD optimised (v2 parametric probes
    with an aberration phase: Krivanek Cartesian names such as ``C10``, ``C12a``, in Å;
    one entry when every mode derives from the same wave)."""
    params: dict = field(default_factory=dict)
    params_text: str | None = None
    """v2: the resolved params as saved (YAML)."""
    active: str | None = None
    """v2: PtyRAD's summary of what was switched on in the run."""
    run: dict = field(default_factory=dict)
    """v2: the ``run/`` group (how it started, seed, compiled, GPUs, ...)."""
    provenance: dict | None = None
    """v1: the init history of probe, object and positions; v2: the ``provenance/`` group
    (version, git, host, data, ...) with that history under ``lineage``."""
    components: dict = field(default_factory=dict)
    """v2: ``{name: {config, optimized, fixed, derived}}`` as in the file, large arrays as
    :class:`~.h5.ArrayInfo`; v1: ``{"model_attributes": ...}``."""
    extra_tensors: dict[str, h5.ArrayInfo] = field(default_factory=dict)
    """Saved tensors the inspector does not interpret (listed, not read)."""
    warnings: list[str] = field(default_factory=list)
    derived: dict = field(default_factory=dict, repr=False, compare=False)
    """Images computed from this model, kept with it (:func:`.views.object_image`,
    :func:`.probe.model_waves`); see :meth:`keep`."""

    @property
    def learned_extras(self) -> list[str]:
        """The names in :attr:`extra_tensors` that the run optimised."""
        def learned(name: str) -> bool:
            component, tensor = name.split(".", 1)
            return tensor in self.components.get(component, {}).get("optimized", {})

        return sorted(filter(learned, self.extra_tensors))

    # ------------------------------------------------------------------ basics
    @property
    def format_label(self) -> str:
        return FORMAT_LABELS.get(self.format, self.format)

    @property
    def name(self) -> str:
        return Path(self.path).name

    @property
    def loaded(self) -> bool:
        """The object arrays are in memory."""
        return self.has(OBJECT_ARRAYS)

    def has(self, arrays) -> bool:
        """These of the object arrays (``"phase"``, ``"amp"``) are in memory, or the file
        has none."""
        return not any(isinstance(getattr(self, f"obj_{a}"), h5.ArrayInfo) for a in arrays)

    def keep(self, key, compute) -> np.ndarray:
        """``compute()``, once per ``key``: the array is kept (read-only) with the model."""
        a = self.derived.get(key)
        if a is None:
            a = np.asarray(compute()).view()
            a.flags.writeable = False
            self.derived[key] = a
        return a

    @property
    def object_shape(self) -> tuple[int, ...]:
        """``(omode, Nz, Ny, Nx)``, read or not (see :func:`_as_4d`)."""
        a = self.obj_phase if self.obj_phase is not None else self.obj_amp
        if a is None:
            return ()
        return (1,) * (4 - len(a.shape)) + tuple(a.shape)

    @property
    def probe_shape(self) -> tuple[int, int]:
        return tuple(self.probe.shape[-2:]) if self.probe is not None else (0, 0)

    @property
    def n_omodes(self) -> int:
        s = self.object_shape
        return int(s[0]) if s else 0

    @property
    def n_slices(self) -> int:
        s = self.object_shape
        return int(s[1]) if len(s) > 1 else 0

    @property
    def n_pmodes(self) -> int:
        return int(self.probe.shape[0]) if self.probe is not None else 0

    @property
    def nbytes(self) -> int:
        n = 0
        for a in (self.obj_amp, self.obj_phase, self.probe, self.crop_pos, self.pos_shifts,
                  self.init_pos_shifts):
            if isinstance(a, np.ndarray):
                n += a.nbytes
        return n + sum(a.nbytes for a in list(self.derived.values()))

    def param(self, name: str, default: Any = None) -> Any:
        return param(self.params, name, self.format, default)

    @property
    def planned_iterations(self) -> int | None:
        """The iteration the run ends at (see :func:`planned_iterations`)."""
        return planned_iterations(self.params)

    @property
    def started_from(self) -> str | None:
        """What a resumed v2 run started from, in PtyRAD's words (``None``: fresh)."""
        start = self.run.get("start")
        return start if start and start != "fresh" else None

    @property
    def device(self) -> str | None:
        """The device the run used, where the file says so (v2)."""
        gpu = (self.provenance or {}).get("gpu") if self.format == V2 else None
        return "CPU" if gpu == "cpu" else gpu

    @property
    def loss(self) -> float | None:
        """Total loss at the last iteration in the file."""
        li = self.history.get("loss_iters")
        if li is None or len(li) == 0:
            return None
        return float(np.asarray(li)[-1, 1])

    # ------------------------------------------------------------------ object
    def load(self, arrays=None, cancel=None) -> ReconModel:
        """Read the object arrays left on disk (``open_model(arrays=False)``): both, or
        only those named (``"phase"``, ``"amp"``). Setting the event ``cancel`` stops the
        read (:class:`~.h5.Cancelled`)."""
        for name in OBJECT_ARRAYS if arrays is None else arrays:
            v = getattr(self, f"obj_{name}")
            if isinstance(v, h5.ArrayInfo):
                a = h5.read_array(self.path, v.path, cancel)
                if np.iscomplexobj(a):  # phaser: one complex array
                    a = np.angle(a) if name == "phase" else np.abs(a)
                setattr(self, f"obj_{name}", _as_4d(np.asarray(a, dtype=np.float32)))
        return self

    def object_complex(self) -> np.ndarray:
        self.load()
        return (self.obj_amp * np.exp(1j * self.obj_phase)).astype(np.complex64)

    def occupancies(self) -> np.ndarray:
        n = max(self.n_omodes, 1)
        occ = np.ones(n) / n if self.omode_occu is None else np.asarray(self.omode_occu, float)
        if occ.shape != (n,):
            occ = np.ones(n) / n
        return occ / occ.sum()

    # ------------------------------------------------------------------ positions
    def used_indices(self) -> np.ndarray | None:
        """The positions PtyRAD reconstructed (``indices``: all of them, or the subset of
        ``INDICES_MODE`` ``center`` / ``sub``); ``None`` if not saved or invalid."""
        if self.indices is None or self.crop_pos is None:
            return None
        idx = np.asarray(self.indices).ravel()
        if idx.dtype.kind not in "iu" or not len(idx) or idx.min() < 0 \
                or idx.max() >= len(self.crop_pos):
            return None
        return idx

    def _select(self, a: np.ndarray, used_only: bool) -> np.ndarray:
        idx = self.used_indices() if used_only else None
        return a if idx is None or len(idx) == len(a) and np.array_equal(idx, np.arange(len(a))) \
            else a[idx]

    def probe_positions(self, include_shifts: bool = True,
                        used_only: bool = False) -> np.ndarray | None:
        """Probe centres ``(N, 2)`` ``[y, x]`` in object pixels (PtyRAD's convention);
        ``used_only``: only the reconstructed positions (:meth:`used_indices`)."""
        if self.crop_pos is None:
            return None
        ny, nx = self.probe_shape
        pos = self.crop_pos.astype(np.float32) + np.array([ny // 2, nx // 2], np.float32)
        if include_shifts and self.pos_shifts is not None \
                and self.pos_shifts.shape == pos.shape:
            pos = pos + self.pos_shifts.astype(np.float32)
        return self._select(pos, used_only)

    def initial_positions(self, used_only: bool = False) -> np.ndarray | None:
        """Probe centres before refinement: v2 stores the initial shifts; v1 does not
        (``None``)."""
        if self.crop_pos is None or self.init_pos_shifts is None:
            return None
        ny, nx = self.probe_shape
        pos = self.crop_pos.astype(np.float32) + np.array([ny // 2, nx // 2], np.float32)
        if self.init_pos_shifts.shape == pos.shape:
            pos = pos + self.init_pos_shifts.astype(np.float32)
        return self._select(pos, used_only)

    def scan_bbox(self) -> tuple[int, int, int, int] | None:
        """Inclusive ``(y_min, y_max, x_min, x_max)`` of the integer centres of the
        reconstructed positions: the crop of PtyRAD's ``*_crop`` outputs
        (``save_results``: ``crop_pos[indices] + probe_shape // 2``)."""
        if self.crop_pos is None:
            return None
        c = self.probe_positions(include_shifts=False, used_only=True).astype(np.int64)
        return int(c[:, 0].min()), int(c[:, 0].max()), int(c[:, 1].min()), int(c[:, 1].max())

    # ------------------------------------------------------------------ summary
    def summary(self) -> list[tuple[str, str]]:
        """Label / value rows that describe the run at a glance."""
        rows: list[tuple[str, str]] = []

        def add(label, value, fmt="{}"):
            if value is not None and value != "":
                rows.append((label, fmt.format(value)))

        add("File", self.name)
        add("Format", f"{self.format_label} (schema {self.schema})")
        add("PtyRAD version", self.ptyrad_version)
        add("Iteration", self.niter)
        add("Planned iterations", self.planned_iterations)
        add("Started from", self.started_from)
        add("Loss", self.loss, "{:.6g}")
        add("Time per iteration", self.avg_iter_t, "{:.3g} s")
        s = self.object_shape
        if s:
            add("Object", f"{self.object_type}; {s[0]} mode(s) × {s[1]} slice(s) × "
                          f"{s[2]} × {s[3]} px")
        add("Object pixel", self.dx, "{:.4g} Å")
        if self.n_slices > 1 or self.slice_thickness:
            add("Slice thickness", self.slice_thickness, "{:.4g} Å")
            if self.slice_thickness and self.n_slices:
                add("Total thickness", self.slice_thickness * self.n_slices, "{:.4g} Å")
        if self.probe is not None:
            ny, nx = self.probe_shape
            add("Probe", f"{self.probe_type}; {self.n_pmodes} mode(s), {ny} × {nx} px")
        add("Beam energy", self.kv, "{:g} kV")
        add("Convergence angle", self.conv_angle, "{:g} mrad")
        add("Wavelength", self.lambd, "{:.4g} Å")
        if self.n_scan_slow and self.n_scan_fast:
            add("Scan", f"{self.n_scan_slow} × {self.n_scan_fast}")
        add("Scan step", self.param("scan_step"), "{:g} Å")
        add("Batch size", self.param("batch_size"))
        add("Data", self.param("data_path"))
        add("Device", self.device)
        add("Also learned", ", ".join(self.learned_extras))
        for w in self.warnings:
            rows.append(("Note", w))
        return rows


# ---------------------------------------------------------------------- reading
def detect_format(f: h5py.File) -> tuple[str, int | str] | None:
    """``(format, schema)`` of an open file, or ``None`` if it is not a model that can be
    read."""
    if v2_private.applies(f):  # v2_private
        return V2, KNOWN_V2_SCHEMA  # v2_private
    if "ptyrad_schema" in f and "components/object/derived/amp" in f:
        try:
            schema = int(h5.read_dataset(f["ptyrad_schema"]))
        except (TypeError, ValueError):
            schema = KNOWN_V2_SCHEMA
        if schema >= 2:
            return V2, schema
    if "optimizable_tensors" in f:
        return V1, 1
    if phaser.applies(f):
        return PHASER, phaser.version(f)
    return None


def is_model_file(path: str | os.PathLike) -> bool:
    """A readable HDF5 file in one of the model layouts."""
    p = Path(path)
    if not p.is_file() or p.suffix.lower() not in (".hdf5", ".h5"):
        return False
    try:
        with h5py.File(p, "r") as f:
            return detect_format(f) is not None
    except (OSError, ValueError):
        return False


def open_model(path: str | os.PathLike, arrays: bool = True,
               params: dict | None = None) -> ReconModel:
    """Read a model file of any layout (PtyRAD v1, v2 or phaser). ``arrays=False`` leaves the object
    arrays on disk (:meth:`ReconModel.load` reads them) for a quick look at the rest.
    ``params``: the run's params from another model of the same run, used instead of
    reading the ``params`` group again (identical in every save of a run, and most of the
    read time: hundreds of small datasets)."""
    path = str(path)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    with h5py.File(path, "r") as f:
        found = detect_format(f)
        if found is None:
            raise NotAPtyradModel(f"{path} is not a PtyRAD model file (neither the v1 "
                                  "'optimizable_tensors' nor the v2 'components' layout) "
                                  "or a phaser state")
        fmt, schema = found
        m = ReconModel(path=path, format=fmt, schema=schema)
        if fmt == V1:
            _read_v1(f, m, arrays, params)
        elif fmt == PHASER:
            phaser.read(f, m)
        elif v2_private.applies(f):  # v2_private
            v2_private.read(f, m, arrays)  # v2_private
        else:
            _read_v2(f, m, arrays, params)
            if schema > KNOWN_V2_SCHEMA:
                m.warnings.append(f"schema {schema} is newer than the {KNOWN_V2_SCHEMA} "
                                  "this inspector knows; some parts may be missing")
    if fmt == PHASER:  # it saves no params
        return m.load() if arrays else m
    m.kv = _float(m.param("kv"))
    if m.conv_angle is None:
        m.conv_angle = _float(m.param("conv_angle"))
    return m


def _read_v1(f: h5py.File, m: ReconModel, arrays: bool, params: dict | None) -> None:
    m.ptyrad_version = h5.get(f, "ptyrad_version")
    m.niter = _int(h5.get(f, "niter"))
    if params is not None:
        m.params = params
    else:
        m.params = h5.read_group(f["params"]) if "params" in f else {}
    m.provenance = _provenance(f)
    m.batch_losses = h5.get(f, "batch_losses", {}) or {}
    m.avg_losses = h5.get(f, "avg_losses", {}) or {}
    m.avg_iter_t = _float(h5.get(f, "avg_iter_t"))
    m.indices = _array(f, "indices")
    opt, attrs = "optimizable_tensors", "model_attributes"
    m.obj_amp = _object_array(f, f"{opt}/obja", arrays)
    m.obj_phase = _object_array(f, f"{opt}/objp", arrays)
    m.probe = _probe(f, f"{opt}/probe")
    m.pos_shifts = _array(f, f"{opt}/probe_pos_shifts", np.float32)
    m.obj_tilts = _array(f, f"{opt}/obj_tilts", np.float32)
    m.crop_pos = _array(f, f"{attrs}/crop_pos")
    m.omode_occu = _array(f, f"{attrs}/omode_occu", np.float64)
    m.dx = _float(h5.get(f, f"{attrs}/dx"))
    m.dk = _float(h5.get(f, f"{attrs}/dk"))
    m.lambd = _float(h5.get(f, f"{attrs}/lambd"))
    dz = h5.get(f, f"{opt}/slice_thickness")
    m.slice_thickness = _float(dz if dz is not None else h5.get(f, f"{attrs}/slice_thickness"))
    m.n_scan_slow = _int(h5.get(f, f"{attrs}/N_scan_slow"))
    m.n_scan_fast = _int(h5.get(f, f"{attrs}/N_scan_fast"))
    m.scan_affine = h5.get(f, f"{attrs}/scan_affine")
    m.probe_int_sum = _float(h5.get(f, f"{attrs}/probe_int_sum"))
    m.random_seed = h5.get(f, "random_seed")
    m.history = _history(f)
    if attrs in f:
        m.components = {"model_attributes": h5.read_group(f[attrs])}


def _read_v2(f: h5py.File, m: ReconModel, arrays: bool, params: dict | None) -> None:
    def get(path: str, default: Any = None) -> Any:
        return h5.get(f, path, default, literals=False)

    def tensor(component: str, name: str) -> str:
        """Path of a tensor, which is in ``optimized/`` if the run learned it, else in
        ``fixed/``."""
        path = f"components/{component}/optimized/{name}"
        return path if path in f else f"components/{component}/fixed/{name}"

    m.params_text = get("params/resolved")
    m.active = get("params/active")
    m.params = params if params is not None else _parse_params(m)
    m.provenance = get("provenance") or None
    if m.provenance is not None:
        m.ptyrad_version = m.provenance.get("ptyrad_version")
        m.provenance["lineage"] = _json(m.provenance.get("lineage"))
    if "run" in f:
        m.run = h5.read_group(f["run"], literals=False)
    m.niter = _int(m.run.get("niter"))
    m.random_seed = m.run.get("seed")
    m.avg_iter_t = _float(m.run.get("iter_time"))
    m.indices = _array(f, "run/indices")

    obj, prb = "components/object/derived", "components/probe/derived"
    m.obj_amp = _object_array(f, f"{obj}/amp", arrays)
    m.obj_phase = _object_array(f, f"{obj}/phase", arrays)
    m.obj_tilts = _array(f, tensor("object", "tilts"), np.float32)
    m.slice_thickness = _float(get(tensor("object", "thickness")))
    m.probe = _probe(f, f"{prb}/modes")
    m.probe_int_sum = _float(get("components/probe/fixed/int_sum"))
    waves = get(f"{prb}/aberrations", {})
    m.aberrations = [_shift_last(waves[k]) for k in sorted(waves, key=_mode_key)]
    m.crop_pos = _array(f, tensor("positions", "crop_pos"))
    m.pos_shifts = _array(f, tensor("positions", "shifts"), np.float32)
    m.init_pos_shifts = _array(f, tensor("positions", "init_shifts"), np.float32)

    m.components = {name: h5.read_group(f[f"components/{name}"], literals=False)
                    for name in f["components"]}
    config = {name: c.get("config", {}) for name, c in m.components.items()}
    om, pm, posm = (config.get(k, {}) for k in ("object", "probe", "positions"))
    m.omode_occu = _array(f, "components/object/config/omode_occu", np.float64)
    m.object_type = _type_name(om.get("type"), "Object") or m.param("object_type")
    m.probe_type = _type_name(pm.get("type"), "Probe") or m.param("probe_type")
    m.n_scan_slow = _int(posm.get("n_scan_slow"))
    m.n_scan_fast = _int(posm.get("n_scan_fast"))
    m.scan_affine = h5.nested(m.params, "positions.init.scan_affine")

    m.dx = _float(get("calibration/dx"))
    m.dk = _float(get("calibration/dk"))
    m.lambd = _float(get("calibration/wavelength"))
    m.conv_angle = _float(get("calibration/conv_angle"))

    if "history" in f:
        m.history, m.batch_losses, m.avg_losses = _history_v2(
            h5.read_arrays(f["history"], literals=False))

    for name in f["components"]:
        for role in ("optimized", "fixed"):
            for key, ds in f.get(f"components/{name}/{role}", {}).items():
                if f"{name}.{key}" not in READ_TENSORS and isinstance(ds, h5py.Dataset):
                    m.extra_tensors[f"{name}.{key}"] = h5.ArrayInfo(
                        ds.name, tuple(ds.shape), str(ds.dtype))


READ_TENSORS = {"object.amp", "object.phase", "object.tilts", "object.thickness",
                "probe.pixels", "probe.int_sum",  # pixels: derived/modes as a real view
                "positions.crop_pos", "positions.shifts", "positions.init_shifts"}
"""The v2 tensors that have a field in :class:`ReconModel`."""


def _parse_params(m: ReconModel) -> dict:
    """The resolved params (YAML) of a v2 model."""
    if not m.params_text:
        return {}
    import yaml

    try:  # the C parser, where PyYAML has it, is several times faster
        d = yaml.load(m.params_text, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))
    except yaml.YAMLError as e:
        m.warnings.append(f"the saved params could not be read: {str(e).splitlines()[0]}")
        return {}
    return d if isinstance(d, dict) else {}


def _shift_last(wave: dict) -> dict[str, float]:
    """The coefficients of a wave as floats, its image shift (C01a / C01b) at the end."""
    c = {k: float(v) for k, v in wave.items() if _is_number(v)}
    return dict(sorted(c.items(), key=lambda kv: kv[0].startswith("C01")))


HISTORY_ARRAYS = ("loss_iters", "iter_times", "dz_iters")
HISTORY_GROUPS = ("lr_iters", "avg_tilt_iters", "convergence_iters")


def _history(f: h5py.File) -> dict:
    """v1: the histories at the top level of the file."""
    out: dict = {}
    for key in HISTORY_ARRAYS:
        a = _array(f, key, np.float64)
        if a is not None:
            out[key] = a
    for key in HISTORY_GROUPS:
        g = f.get(key)
        if isinstance(g, h5py.Group) and len(g):
            d = {}
            for k, ds in g.items():
                if isinstance(ds, h5py.Dataset):
                    v = h5.read_dataset(ds)
                    d[k] = np.asarray(v, dtype=float) if _numeric(v) else v
            out[key] = d
    return out


def _history_v2(groups: dict) -> tuple[dict, dict, dict]:
    """``(history, batch_losses, avg_losses)`` of a v2 ``history/`` group under the names
    v1 uses. Each v2 history is a group of series with their iterations (``iter``)."""
    def pairs(g: dict, name: str) -> np.ndarray:
        return np.stack([np.asarray(g["iter"], float), np.asarray(g[name], float)], 1)

    def table(g: dict) -> dict:
        return {"niter": np.asarray(g["iter"]),
                **{k: np.asarray(v, float) for k, v in g.items() if k != "iter"}}

    tables = {"lr": "lr_iters", "tilt": "avg_tilt_iters", "aberrations": "probe_aberr_iters",
              "warp_rms": "warp_rms_iters"}
    out: dict = {}
    batch: dict = {}
    average: dict = {}
    for name, g in groups.items():
        if not isinstance(g, dict) or not g:
            continue
        if name == "batch_loss":
            batch = {f"loss_{k}": v for k, v in g.items()}
        elif "iter" not in g:  # one group per quantity: convergence, constraint
            series = {q if s == "value" else f"{q}.{s}": pairs(sub, s)
                      for q, sub in g.items() if isinstance(sub, dict) and "iter" in sub
                      for s in sub if s != "iter"}
            out["convergence_iters" if name == "convergence" else name] = series
        elif name == "loss":
            out["loss_iters"] = pairs(g, "total")
            terms = table({k: v for k, v in g.items() if k != "total"})
            out["loss_terms"] = terms
            average = {f"loss_{k}": float(v[-1]) for k, v in terms.items()
                       if k != "niter" and len(v)}
        elif name == "time":
            out["iter_times"] = np.asarray(g["seconds"], float)
        elif name == "dz":
            out["dz_iters"] = pairs(g, "value")
        else:
            out[tables.get(name, name)] = table(g)
    return out, batch, average


# ---------------------------------------------------------------------- helpers
def _provenance(f: h5py.File) -> dict | None:
    return _json(f.attrs.get("provenance_json"))


def _json(raw) -> Any:
    """Parsed JSON text (``None`` if there is none or it cannot be parsed)."""
    if isinstance(raw, bytes):
        raw = raw.decode("utf-8", "replace")
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return None


def _array(f: h5py.File, path: str, dtype=None) -> np.ndarray | None:
    ds = f.get(path)
    if not isinstance(ds, h5py.Dataset) or ds.dtype.kind in "OSU":
        return None
    a = ds[()]
    return np.asarray(a, dtype=dtype) if dtype is not None else np.asarray(a)


def _object_array(f: h5py.File, path: str, read: bool):
    ds = f.get(path)
    if not isinstance(ds, h5py.Dataset):
        return None
    if not read:
        return h5.ArrayInfo(path, tuple(ds.shape), str(ds.dtype))
    return _as_4d(np.asarray(ds[()], dtype=np.float32))


def _as_4d(a: np.ndarray) -> np.ndarray:
    """``(omode, Nz, Ny, Nx)``: ``(Ny, Nx)`` or ``(Nz, Ny, Nx)`` from older or hand-made
    files get the missing leading axes."""
    while a.ndim < 4:
        a = a[None]
    return a


def _probe(f: h5py.File, path: str) -> np.ndarray | None:
    ds = f.get(path)
    if not isinstance(ds, h5py.Dataset):
        return None
    a = ds[()]
    if not np.iscomplexobj(a) and a.ndim >= 3 and a.shape[-1] == 2:  # real view of complex
        a = np.ascontiguousarray(a, dtype=np.float32).view(np.complex64)[..., 0]
    a = np.asarray(a, dtype=np.complex64)
    if a.ndim == 2:
        a = a[None]
    return a


def _type_name(t: Any, suffix: str) -> str | None:
    """``"PixelObject"`` -> ``"pixel"``, ``"ParametricProbe"`` -> ``"parametric"``."""
    if not isinstance(t, str) or not t:
        return None
    name = t[: -len(suffix)] if t.endswith(suffix) and len(t) > len(suffix) else t
    return name.lower()


def _mode_key(k: str):
    return (0, int(k)) if str(k).isdigit() else (1, str(k))


def _is_number(v) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)


def _numeric(v) -> bool:
    try:
        a = np.asarray(v)
    except Exception:
        return False
    return a.dtype.kind in "biuf"


def _float(v) -> float | None:
    try:
        return None if v is None else float(np.asarray(v).ravel()[0])
    except (TypeError, ValueError, IndexError):
        return None


def _int(v) -> int | None:
    f = _float(v)
    return None if f is None else int(round(f))
