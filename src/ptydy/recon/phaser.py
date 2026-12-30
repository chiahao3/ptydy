"""Model files of phaser (https://github.com/hexane360/phaser): simple support.

phaser writes its reconstruction state as ``iter<N>.h5`` (``phaser.utils.io.hdf5_write_state``;
checked against :data:`CHECKED`)::

    type = "phaser_state", version = "0.2", wavelength (Å)
    probe/   data (mode, y, x) complex, sampling, extent
    object/  data (z, y, x) complex, thicknesses, sampling, corner, region_min, region_max
    scan/    data, initial, tilt: (..., 2) as (y, x)     (version 0.1: scan, tilt at the top)
    iter/    engine_num, engine_iter, total_iter
    progress/<name>/{iters, values}                      (0.1: iters, detector_errors)

:func:`read` fills the same :class:`~.model.ReconModel` as PtyRAD's readers, so the rest of
ptydy has no branch for these files. What differs from PtyRAD:

- **Object:** one complex array; its amplitude and phase are computed when it is read. The
  phase of a slice is therefore wrapped to ±π.
- **Positions** are in Å on the object's own axes, where ``corner`` is the centre of the first
  pixel. A probe window starts at ``(pos - corner) / sampling - (n - 1) / 2`` pixels
  (``ObjectSampling._pos_to_object_idx``); its rounded initial value is ``crop_pos`` and the
  rest is the shift, as PtyRAD splits them.
- **Not in the file:** the convergence angle (measured from the probe's aperture here), the
  planned iterations, and the plan (settings), unless the run's ``post_init`` hook put its
  text in ``probe/meta`` as :data:`PLAN_KEY` (``notes/INSTRUCTION.md``).
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import h5py
import numpy as np

from . import h5
from .probe import convergence_angle

if TYPE_CHECKING:
    from .model import ReconModel

CHECKED = "develop c9d14eb (2026-11-19)"
"""The phaser version this reader was last checked against, with files it wrote."""
KNOWN_VERSION = (0, 2)

PLAN_KEY = "plan_yaml"
"""The plan's YAML text in a group's ``meta``: our convention, not phaser's."""
NO_PLAN = ("# This phaser state file has no saved plan (the settings).\n"
           "# phaser saves it only with a post_init hook: see notes/INSTRUCTION.md.\n"
           "# A copy of the plan's YAML in the output folder is shown here too.\n")

LOSS = "total_loss"
CLOCKS = ("time", "utc")
"""The series in ``progress/`` that are times, not losses."""


def applies(f: h5py.File) -> bool:
    """The open file is a phaser state with an object."""
    kind = f.get("type")
    return isinstance(kind, h5py.Dataset) and kind.shape == () \
        and h5.read_dataset(kind, literals=False) == "phaser_state" and "object/data" in f


def version(f: h5py.File) -> str:
    return str(h5.get(f, "version", "?", literals=False))


def read(f: h5py.File, m: ReconModel) -> None:
    """Fill ``m`` from the open file; the object arrays are left on disk."""
    if _newer(version(f)):
        m.warnings.append(f"phaser state version {version(f)} is newer than the "
                          f"{'.'.join(map(str, KNOWN_VERSION))} this inspector knows; "
                          "some parts may be missing")
    obj = f["object/data"]
    m.obj_amp = m.obj_phase = h5.ArrayInfo("object/data", tuple(obj.shape), str(obj.dtype))
    if "probe/data" in f:
        probe = np.asarray(f["probe/data"][()], np.complex64)
        m.probe = probe[None] if probe.ndim == 2 else probe
    m.lambd = _number(h5.get(f, "wavelength"))
    m.kv = _kv(m.lambd)
    m.run = {k: int(v) for k, v in h5.get(f, "iter", {}).items()}
    m.niter = m.run.get("total_iter")

    sampling = np.broadcast_to(np.asarray(h5.get(f, "object/sampling"), float), (2,))
    m.dx = float(sampling[1])
    if not np.isclose(sampling[0], sampling[1], rtol=1e-3):
        m.warnings.append(f"the pixels are not square ({sampling[0]:.4g} × {sampling[1]:.4g} Å, "
                          "y × x); lengths use the x size")
    if m.probe is not None:
        m.dk = 1 / (m.probe.shape[-1] * m.dx)
        if m.lambd:
            # half the maximum: higher modes spread a little past the aperture
            m.conv_angle = round(convergence_angle(m.probe, m.dx, m.lambd, 0.5), 1)
            m.warnings.append("phaser does not save the convergence angle: it is measured from "
                              "the probe's aperture, to about 4 %")
    dz = np.atleast_1d(h5.get(f, "object/thicknesses", np.zeros(0)))
    if len(dz):
        m.slice_thickness = float(dz.mean())
        if np.ptp(dz) > 1e-3 * abs(dz.mean()):
            m.warnings.append(f"the slices differ in thickness ({dz.min():.4g} to "
                              f"{dz.max():.4g} Å); depths use the mean")
    _read_scan(f, m, sampling)
    _read_progress(h5.get(f, "progress", {}), m)
    m.components = {k: _group(f[k]) for k in ("object", "probe", "scan")
                    if isinstance(f.get(k), h5py.Group)}
    m.params_text = _take_plan(m.components) or NO_PLAN


def _read_scan(f: h5py.File, m: ReconModel, sampling: np.ndarray) -> None:
    old = isinstance(f.get("scan"), h5py.Dataset)  # version 0.1
    names = ("scan", "tilt", "initial") if old else ("scan/data", "scan/tilt", "scan/initial")
    pos, tilt, init = (f.get(n) for n in names)
    if pos is None or m.probe is None or "object/corner" not in f:
        return
    shape = pos.shape[:-1]
    if len(shape) == 2:
        m.n_scan_slow, m.n_scan_fast = map(int, shape)
    offset = (np.asarray(m.probe_shape) - 1) / 2
    corner = np.asarray(f["object/corner"][()], float)

    def window(ds) -> np.ndarray:
        return (np.asarray(ds[()], float).reshape(-1, 2) - corner) / sampling - offset

    now = window(pos)
    first = now if init is None else window(init)
    ok = np.isfinite(now).all(1) & np.isfinite(first).all(1)
    m.indices = np.flatnonzero(ok)
    m.crop_pos = np.rint(np.where(ok[:, None], first, 0)).astype(np.int32)
    m.pos_shifts = (now - m.crop_pos).astype(np.float32)
    if init is not None:
        m.init_pos_shifts = (first - m.crop_pos).astype(np.float32)
    if isinstance(tilt, h5py.Dataset) and tilt.shape == pos.shape:
        m.obj_tilts = np.asarray(tilt[()], np.float32).reshape(-1, 2)


def _read_progress(groups: dict, m: ReconModel) -> None:
    if "detector_errors" in groups:  # version 0.1
        groups = {LOSS: {"iters": groups.get("iters"), "values": groups["detector_errors"]}}
    series = {k: np.stack([np.asarray(g["iters"], float), np.asarray(g["values"], float)], 1)
              for k, g in groups.items() if isinstance(g, dict) and {"iters", "values"} <= set(g)}
    if LOSS in series:
        m.history["loss_iters"] = series.pop(LOSS)
    clock = next((series[k] for k in CLOCKS if k in series), None)
    if clock is not None:
        clock = clock[clock[:, 0] >= 0]
        if len(clock) > 1:
            steps = np.diff(clock[:, 1]) / np.maximum(np.diff(clock[:, 0]), 1)
            m.history["iter_times"] = steps
            m.avg_iter_t = float(np.median(steps))
    if series:
        m.history["progress"] = series


def _group(g: h5py.Group) -> dict:
    """A group for the metadata tree; ``meta`` (JSON text) parsed, without the raster index
    of every position."""
    out = h5.read_group(g, literals=False)
    try:
        meta = json.loads(out["meta"])
    except (KeyError, TypeError, ValueError):
        return out
    if isinstance(meta, dict):
        out["meta"] = {k: v for k, v in meta.items() if k not in ("raster_rows", "raster_cols")}
    return out


def _take_plan(components: dict) -> str | None:
    """The saved plan's text; the metadata tree keeps a pointer to the params tab instead."""
    plan = None
    for name in ("probe", "object", "scan"):
        meta = components.get(name, {}).get("meta")
        text = meta.get(PLAN_KEY) if isinstance(meta, dict) else None
        if isinstance(text, str) and text.strip():
            plan = plan or text
            meta[PLAN_KEY] = f"{len(text.splitlines())} lines (see Params)"
    return plan


def _newer(text: str) -> bool:
    try:
        return tuple(map(int, text.split("."))) > KNOWN_VERSION
    except ValueError:
        return True


def _number(v: Any) -> float | None:
    return float(v) if isinstance(v, (int, float)) else None


def _kv(wavelength: float | None) -> float | None:
    """Beam energy of a relativistic electron wavelength in Å."""
    if not wavelength:
        return None
    rest = 510.99895  # keV
    hc = 12.398419843  # keV Å
    return round(float(np.hypot(hc / wavelength, rest) - rest), 3)
