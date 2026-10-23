"""PtyRAD model files (``model_iter*.hdf5``) as one normalised :class:`ReconModel`.

Two layouts are read, told apart by what the file holds, not by its version string (the
v2 rewrite still writes ``ptyrad_version = "1.0.0"``):

- **PtyRAD v1** (1.x, ``ptyrad_schema`` absent): ``optimizable_tensors/{obja, objp,
  probe, probe_pos_shifts, obj_tilts, slice_thickness}``, ``model_attributes/{crop_pos,
  dx, dk, lambd, N_scan_slow, ...}``, histories at the top level (``loss_iters``,
  ``lr_iters/``, ...), ``params/`` = the validated v1 params (``init_params``,
  ``recon_params``, ...).
- **PtyRAD v2** (``ptyrad_schema = 2``, still changing): ``components/<name>/{meta,
  tensors, param_specs}`` for ``object``, ``probe``, ``positions``, ``detector``;
  ``model_meta/``; histories under ``history/``; ``params/`` = the v2 params
  (``experiment``, ``data``, ``model``, ``recon``, ...). Every object type (pixel, INR,
  k-planes, Gaussians) saves its rendered ``amp`` / ``phase``, and every probe type its
  complex ``modes``, so one reader covers them; the other tensors (hash tables, warp
  fields, ...) are listed in :attr:`ReconModel.extra_tensors` without being read.
  A newer schema is read with the v2 reader and flagged in :attr:`ReconModel.warnings`.

Conventions kept from PtyRAD (``ptyrad.analysis.extract``): arrays are ``[y, x]`` with
rows down; the object is ``(omode, Nz, Ny, Nx)`` and the complex object is
``amp * exp(1j * phase)``; probe modes are ``(pmode, Ny, Nx)`` with the beam centred;
``crop_pos`` is the *top-left* corner of each probe window, so probe centres are
``crop_pos + (Ny // 2, Nx // 2) + shifts`` in object pixels. A PtyRAD 1.x run with affine
position refinement (``optimizable_tensors/probe_pos_affine``, ``model_attributes/{pos_ref,
probe_pos_offsets}``) moves its positions by a global affine as well: they are
``crop_pos + probe_pos_offsets`` (+ the half probe), and they started at ``pos_ref``
through the ``scan_affine`` about its mean (PtyRAD's ``probe_pos_init``).

The reader is plain h5py / numpy: ptydy does not need PtyRAD installed to read either
layout.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np

from . import h5

V1 = "ptyrad-v1"
V2 = "ptyrad-v2"
FORMAT_LABELS = {V1: "PtyRAD v1", V2: "PtyRAD v2"}
KNOWN_V2_SCHEMA = 2


class NotAPtyradModel(ValueError):
    """The file is not a PtyRAD model file."""


# ---------------------------------------------------------------------- parameters
PARAMS: dict[str, tuple[str | None, str | None]] = {
    # canonical name: (v1 dotted path, v2 dotted path) in the saved params
    "kv": ("init_params.probe_kv", "experiment.kv"),
    "conv_angle": ("init_params.probe_conv_angle", "experiment.conv_angle"),
    "illum_type": ("init_params.probe_illum_type", "experiment.illum_type"),
    "niter": ("recon_params.NITER", "recon.niter"),
    "save_iters": ("recon_params.SAVE_ITERS", "recon.save_iters"),
    "batch_size": ("recon_params.BATCH_SIZE.size", "recon.batch.size"),
    "grouping": ("recon_params.GROUP_MODE", "recon.grouping"),
    "indices_mode": ("recon_params.INDICES_MODE.mode", "recon.indices.mode"),
    "data_path": ("init_params.meas_params.path", "data.params.path"),
    "data_key": ("init_params.meas_params.key", "data.params.key"),
    "meas_npix": ("init_params.meas_Npix", "experiment.meas_Npix"),
    "flipT": ("init_params.meas_flipT", "data.flipT"),
    "scan_step": ("init_params.pos_scan_step_size", "experiment.scan.step_size"),
    "n_scan_slow": ("init_params.pos_N_scan_slow", "experiment.scan.N_slow"),
    "n_scan_fast": ("init_params.pos_N_scan_fast", "experiment.scan.N_fast"),
    "init_aberrations": ("init_params.probe_aberrations", "model.probe.init.aberrations"),
    "n_slices": ("init_params.obj_Nlayer", "model.object.n_slices"),
    "slice_thickness": ("init_params.obj_slice_thickness", "model.object.slice_thickness"),
    "pmodes": ("init_params.probe_pmode_max", "model.probe.n_modes"),
    "omodes": ("init_params.obj_omode_max", "model.object.omode"),
    "object_type": (None, "model.object.type"),
    "probe_type": (None, "model.probe.type"),
    "optimizer": ("model_params.optimizer_params.name", "optim.optimizer.name"),
    "output_dir": ("recon_params.output_dir", "recon.output_dir"),
    "selected_figs": ("recon_params.selected_figs", "recon.selected_figs"),
    "params_path": ("params_path", "params_path"),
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
    if any(k in params for k in ("experiment", "recon", "data", "model")):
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


# ---------------------------------------------------------------------- the model
@dataclass
class ReconModel:
    path: str
    format: str
    """``V1`` or ``V2``."""
    schema: int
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
    """``(N, 2)`` initial shifts (v2; v1 with affine refinement: on top of the affine)."""
    pos_offsets: np.ndarray | None = None
    """``(N, 2)`` v1 with affine position refinement: the whole displacement from
    ``crop_pos`` (affine and local shifts), so the positions are ``crop_pos + pos_offsets``."""
    pos_ref: np.ndarray | None = None
    """``(N, 2)`` v1 with affine position refinement: the grid the affine acts on."""
    pos_affine: np.ndarray | None = None
    """``(2, 2)`` v1 with affine position refinement: the refined ``I + probe_pos_affine``."""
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
    ``warp_rms_iters`` (dicts), whichever the file has."""
    batch_losses: dict = field(default_factory=dict)
    avg_losses: dict = field(default_factory=dict)
    avg_iter_t: float | None = None
    random_seed: Any = None

    aberrations: list[dict] = field(default_factory=list)
    """Per probe mode, the aberration coefficients PtyRAD optimised (v2 aberration
    probes: Krivanek Cartesian names such as ``C10``, ``C12a``, in Å)."""
    params: dict = field(default_factory=dict)
    provenance: dict | None = None
    components: dict = field(default_factory=dict)
    """v2: ``{name: meta dict}`` of each component; v1: ``{"model_attributes": ...}``."""
    extra_tensors: dict[str, h5.ArrayInfo] = field(default_factory=dict)
    """Saved tensors the inspector does not interpret (listed, not read)."""
    warnings: list[str] = field(default_factory=list)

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
        return isinstance(self.obj_amp, np.ndarray) and isinstance(self.obj_phase, np.ndarray)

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
                  self.init_pos_shifts, self.pos_offsets, self.pos_ref):
            if isinstance(a, np.ndarray):
                n += a.nbytes
        return n

    def param(self, name: str, default: Any = None) -> Any:
        return param(self.params, name, self.format, default)

    @property
    def loss(self) -> float | None:
        """Total loss at the last iteration in the file."""
        li = self.history.get("loss_iters")
        if li is None or len(li) == 0:
            return None
        return float(np.asarray(li)[-1, 1])

    # ------------------------------------------------------------------ object
    def load(self) -> ReconModel:
        """Read the object arrays if they were left on disk (``open_model(arrays=False)``)."""
        if self.loaded:
            return self
        with h5py.File(self.path, "r") as f:
            for attr in ("obj_amp", "obj_phase"):
                v = getattr(self, attr)
                if isinstance(v, h5.ArrayInfo):
                    setattr(self, attr, _as_4d(np.asarray(f[v.path][()], dtype=np.float32)))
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
        if include_shifts:
            if self.pos_offsets is not None and self.pos_offsets.shape == pos.shape:
                pos = pos + self.pos_offsets.astype(np.float32)  # affine and local shifts
            elif self.pos_shifts is not None and self.pos_shifts.shape == pos.shape:
                pos = pos + self.pos_shifts.astype(np.float32)
        return self._select(pos, used_only)

    @property
    def pos_affine_init(self) -> np.ndarray | None:
        """The affine the refinement started from (``scan_affine``; the identity if none)
        of a v1 run with affine position refinement, else ``None``."""
        if self.pos_ref is None:
            return None
        from .affine import compose_affine

        a = np.asarray(self.scan_affine if self.scan_affine is not None else (), dtype=object)
        if a.shape != (4,) or not all(_is_number(v) for v in a):
            return np.eye(2)
        return compose_affine(*(float(v) for v in a))

    def initial_positions(self, used_only: bool = False) -> np.ndarray | None:
        """Probe centres before refinement: v2 stores the initial shifts; a v1 run with
        affine refinement starts at ``pos_ref`` through the ``scan_affine`` about its
        mean; other v1 runs keep nothing (``None``)."""
        if self.crop_pos is None:
            return None
        ny, nx = self.probe_shape
        half = np.array([ny // 2, nx // 2], np.float64)
        if self.pos_ref is not None and self.pos_ref.shape == self.crop_pos.shape:
            ref = self.pos_ref.astype(np.float64)
            mu = ref.mean(0)
            pos = (ref - mu) @ self.pos_affine_init + mu + half
            if self.init_pos_shifts is not None and self.init_pos_shifts.shape == pos.shape:
                pos = pos + self.init_pos_shifts
            return self._select(pos.astype(np.float32), used_only)
        if self.init_pos_shifts is None:
            return None
        pos = self.crop_pos.astype(np.float32) + half.astype(np.float32)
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
        total = self.param("niter")
        if total is not None:
            add("Planned iterations", total)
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
        if self.extra_tensors:
            add("Other tensors", ", ".join(sorted(self.extra_tensors)))
        for w in self.warnings:
            rows.append(("Note", w))
        return rows


# ---------------------------------------------------------------------- reading
def detect_format(f: h5py.File) -> tuple[str, int] | None:
    """``(format, schema)`` of an open file, or ``None`` if it is not a PtyRAD model."""
    if "components" in f and "ptyrad_schema" in f:
        try:
            schema = int(h5.read_dataset(f["ptyrad_schema"]))
        except (TypeError, ValueError):
            schema = KNOWN_V2_SCHEMA
        if schema >= 2:
            return V2, schema
    if "optimizable_tensors" in f:
        return V1, 1
    return None


def is_model_file(path: str | os.PathLike) -> bool:
    """A readable HDF5 file in one of the PtyRAD model layouts."""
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
    """Read a PtyRAD model file of either layout. ``arrays=False`` leaves the object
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
                                  "'optimizable_tensors' nor the v2 'components' layout)")
        fmt, schema = found
        m = ReconModel(path=path, format=fmt, schema=schema)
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
        if fmt == V1:
            _read_v1(f, m, arrays)
        else:
            _read_v2(f, m, arrays)
            if schema > KNOWN_V2_SCHEMA:
                m.warnings.append(f"schema {schema} is newer than the {KNOWN_V2_SCHEMA} "
                                  "this inspector knows; some parts may be missing")
    m.kv = _float(m.param("kv"))
    if m.conv_angle is None:
        m.conv_angle = _float(m.param("conv_angle"))
    return m


def _read_v1(f: h5py.File, m: ReconModel, arrays: bool) -> None:
    opt, attrs = "optimizable_tensors", "model_attributes"
    m.obj_amp = _object_array(f, f"{opt}/obja", arrays)
    m.obj_phase = _object_array(f, f"{opt}/objp", arrays)
    m.probe = _probe(f, f"{opt}/probe")
    m.pos_shifts = _array(f, f"{opt}/probe_pos_shifts", np.float32)
    m.obj_tilts = _array(f, f"{opt}/obj_tilts", np.float32)
    m.crop_pos = _array(f, f"{attrs}/crop_pos")
    # affine position refinement (PtyRAD 1.x, probe_pos_affine)
    m.pos_offsets = _array(f, f"{attrs}/probe_pos_offsets", np.float32)
    m.pos_ref = _array(f, f"{attrs}/pos_ref", np.float32)
    m.init_pos_shifts = _array(f, f"{attrs}/probe_pos_shifts_init", np.float32)
    dev = _array(f, f"{opt}/probe_pos_affine", np.float64)
    m.pos_affine = np.eye(2) + dev if dev is not None and dev.shape == (2, 2) else None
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
    m.history = _history(f, "")
    if attrs in f:
        m.components = {"model_attributes": h5.read_group(f[attrs])}


def _read_v2(f: h5py.File, m: ReconModel, arrays: bool) -> None:
    c = "components"
    meta = {name: h5.read_group(f[f"{c}/{name}/meta"]) for name in f[c]
            if f"{c}/{name}/meta" in f}
    m.components = meta
    t = f"{c}/object/tensors"
    m.obj_amp = _object_array(f, f"{t}/amp", arrays)
    m.obj_phase = _object_array(f, f"{t}/phase", arrays)
    m.obj_tilts = _array(f, f"{t}/tilts", np.float32)
    m.slice_thickness = _float(h5.get(f, f"{t}/thickness"))
    p = f"{c}/probe/tensors"
    m.probe = _probe(f, f"{p}/modes")
    if m.probe is None:
        m.probe = _probe(f, f"{p}/pixels")  # (pmode, Ny, Nx, 2) real view
    q = f"{c}/positions/tensors"
    m.crop_pos = _array(f, f"{q}/crop_pos")
    m.pos_shifts = _array(f, f"{q}/shifts", np.float32)
    m.init_pos_shifts = _array(f, f"{q}/init_shifts", np.float32)

    om, pm, posm = meta.get("object", {}), meta.get("probe", {}), meta.get("positions", {})
    m.omode_occu = None if om.get("omode_occu") is None else np.asarray(om["omode_occu"], float)
    m.object_type = _type_name(om.get("type"), "Object") or m.param("object_type")
    m.probe_type = _type_name(pm.get("type"), "Probe") or m.param("probe_type")
    m.n_scan_slow = _int(posm.get("n_scan_slow"))
    m.n_scan_fast = _int(posm.get("n_scan_fast"))
    ab = pm.get("aberrations")
    if isinstance(ab, dict):
        m.aberrations = [{k: float(v) for k, v in ab[k_].items() if _is_number(v)}
                         for k_ in sorted(ab, key=_mode_key)]

    mm = h5.get(f, "model_meta", {}) or {}
    m.dx = _float(mm.get("dx", om.get("dx")))
    m.dk = _float(mm.get("dk"))
    m.lambd = _float(mm.get("lambd", om.get("lambd")))
    m.conv_angle = _float(mm.get("conv_angle", pm.get("conv_angle")))
    m.scan_affine = mm.get("scan_affine")
    m.probe_int_sum = _float(mm.get("probe_int_sum"))
    m.random_seed = mm.get("random_seed")
    m.history = _history(f, "history/")

    used = {f"{t}/amp", f"{t}/phase", f"{t}/tilts", f"{t}/thickness", f"{p}/modes",
            f"{q}/crop_pos", f"{q}/shifts", f"{q}/init_shifts"}
    for name in f[c]:
        group = f.get(f"{c}/{name}/tensors")
        if group is None:
            continue
        for key, ds in group.items():
            full = f"{c}/{name}/tensors/{key}"
            if isinstance(ds, h5py.Dataset) and full not in used:
                m.extra_tensors[f"{name}.{key}"] = h5.ArrayInfo(full, tuple(ds.shape),
                                                                str(ds.dtype))


HISTORY_ARRAYS = ("loss_iters", "iter_times", "dz_iters")
HISTORY_GROUPS = ("lr_iters", "avg_tilt_iters", "convergence_iters", "probe_aberr_iters",
                  "warp_rms_iters")


def _history(f: h5py.File, prefix: str) -> dict:
    out: dict = {}
    for key in HISTORY_ARRAYS:
        a = _array(f, prefix + key, np.float64)
        if a is not None:
            out[key] = a
    for key in HISTORY_GROUPS:
        g = f.get(prefix + key)
        if isinstance(g, h5py.Group) and len(g):
            d = {}
            for k, ds in g.items():
                if isinstance(ds, h5py.Dataset):
                    v = h5.read_dataset(ds)
                    d[k] = np.asarray(v, dtype=float) if _numeric(v) else v
            out[key] = d
    return out


# ---------------------------------------------------------------------- helpers
def _provenance(f: h5py.File) -> dict | None:
    raw = f.attrs.get("provenance_json")
    if raw is None:
        return None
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
    """``"PixelObject"`` -> ``"pixel"``, ``"AberrationProbe"`` -> ``"aberration"``."""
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
