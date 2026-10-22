"""Saving a dataset: the ptydy HDF5 layout, read back by :class:`~.formats.PtydyReader`
(data, calibration and metadata) and loaded by PtyRAD as it is (``meas_params`` with the
file and its ``key``).

Layout (``ptydy_format_version`` 1)::

    /                    attrs: ptydy_format = "ptydy-dataset", ptydy_format_version,
                         ptydy_version, created, dataset = "<key>"
    /<key>               the data (default /dataset): (scan_row, scan_col, det_row,
                         det_col), or (scan, det_row, det_col) with the scan flattened
                         row by row; attrs: axes, scan_shape
    /ptydy/calibration   attrs: the Calibration (py4DSTEM names and units: R_pixel_size,
                         R_pixel_units, Q_pixel_size, Q_pixel_units, QR_rotation in rad,
                         QR_flip, voltage in V, convergence_semiangle_mrad, ...)
    /ptydy/source        attrs: the dataset it was saved from (name, path, format), its
                         reader notes, and the reader metadata as JSON
    /ptydy/ptyrad        what the dataset says about PtyRAD params (1.x names, see
                         :func:`ptyrad_hints`)
    /ptydy/<task>        what a task added (``extra``), e.g. fast_acbf

Values are plain attributes (numbers, strings, booleans, lists) and nested dicts are
groups, so any HDF5 tool can read them. Readers ignore what they do not know, so groups and
attributes can be added without a new version; the version changes only when a field
changes meaning.

Uncompressed data are stored contiguously, so ptydy memory-maps them again; compressed data
(gzip with the shuffle filter, both standard HDF5) are chunked one diffraction pattern per
chunk, the unit PtyRAD reads in its random batches.
"""

from __future__ import annotations

import datetime
import json
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ..core.datacube import DataCube

FORMAT = "ptydy-dataset"
FORMAT_VERSION = 1
META_GROUP = "ptydy"
"""Root group of the metadata; the data cannot be stored under it."""
RESERVED_GROUPS = ("calibration", "source", "ptyrad")
"""Groups under :data:`META_GROUP` written by ptydy itself (tasks use other names)."""
SUFFIXES = (".hdf5", ".h5")
BLOCK_BYTES = 64 * 2**20
"""The data are copied this much at a time (whole scan rows)."""
AXES_4D = ("scan_row", "scan_col", "det_row", "det_col")
AXES_3D = ("scan", "det_row", "det_col")
DROPPED_NOTES = ("Memory-mapped",)
"""Reader notes about how the data were loaded, not about the data (not saved)."""

Progress = Callable[[int, int], None]


@dataclass
class ExportOptions:
    key: str = "/dataset"
    """Path of the data in the file."""
    flatten_scan: bool = False
    """Store ``(scan, det_row, det_col)`` (scan flattened row by row) instead of 4D."""
    compression: int = 0
    """gzip level 1–9 (with the shuffle filter); 0 stores the data uncompressed."""

    def normalized_key(self) -> str:
        """``key`` as an absolute HDF5 path; ``ValueError`` if it cannot hold the data."""
        key = "/" + str(self.key).strip().strip("/")
        parts = key[1:].split("/")
        if key == "/" or any(not p or p in (".", "..") for p in parts):
            raise ValueError(f"Not a dataset path: {self.key!r}")
        if parts[0] == META_GROUP:
            raise ValueError(f"/{META_GROUP} holds the metadata; choose another key")
        return key


def save_datacube(dc: DataCube, path: str | os.PathLike, options: ExportOptions | None = None,
                  *, extra: Mapping[str, Mapping[str, Any]] | None = None,
                  progress: Progress | None = None) -> Path:
    """Write ``dc`` to ``path`` (HDF5, see the module docstring) and return the path.

    ``extra``: ``{name: dict}`` groups added under ``/ptydy`` (a task's results).
    ``progress(done, total)`` counts the scan rows written. The file is written next to
    ``path`` and renamed when complete, so a failed export leaves an existing file as it
    was."""
    import h5py

    from .. import __version__

    options = options or ExportOptions()
    path = Path(path)
    if path.suffix.lower() not in SUFFIXES:
        raise ValueError(f"Datasets are saved as HDF5 ({', '.join(SUFFIXES)}), "
                         f"not {path.suffix or 'a file without a suffix'}")
    key = options.normalized_key()
    level = int(options.compression)
    if not 0 <= level <= 9:
        raise ValueError(f"gzip level must be 0–9, not {level}")
    extra = dict(extra or {})
    for name in extra:
        if not name or "/" in name or name in RESERVED_GROUPS:
            raise ValueError(f"Not a task metadata group name: {name!r}")

    rows, cols, *det = dc.shape
    shape = (rows * cols, *det) if options.flatten_scan else dc.shape
    tmp = path.with_name(path.name + ".part")
    try:
        with h5py.File(tmp, "w") as f:
            f.attrs.update({"ptydy_format": FORMAT, "ptydy_format_version": FORMAT_VERSION,
                            "ptydy_version": __version__, "dataset": key,
                            "created": _now()})
            kwargs = {}
            if level:
                kwargs = {"chunks": chunk_shape(shape), "compression": "gzip",
                          "compression_opts": level, "shuffle": True}
            dset = f.create_dataset(key, shape=shape, dtype=dc.data.dtype, **kwargs)
            dset.attrs["axes"] = list(AXES_3D if options.flatten_scan else AXES_4D)
            dset.attrs["scan_shape"] = np.array([rows, cols], dtype=np.int64)
            _copy(dc.data, dset, options.flatten_scan, progress)
            meta = f.create_group(META_GROUP)
            _write_tree(meta.create_group("calibration"), dc.calibration.to_dict())
            _write_tree(meta.create_group("source"), _source(dc))
            # a task's estimate (e.g. fast-acbf's bright-field disk), if the calibration
            # has none
            conv = next((g["convergence_semiangle_mrad"] for g in extra.values()
                         if g.get("convergence_semiangle_mrad") is not None), None)
            _write_tree(meta.create_group("ptyrad"), ptyrad_hints(dc, options, conv))
            for name, values in extra.items():
                _write_tree(meta.create_group(name), values)
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return path


def chunk_shape(shape: tuple[int, ...]) -> tuple[int, ...]:
    """Chunks of compressed data: one diffraction pattern (``tools/bench_export.py``)."""
    return (1,) * (len(shape) - 2) + tuple(shape[-2:])


def _now() -> str:
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def _copy(data: np.ndarray, dset, flatten: bool, progress: Progress | None) -> None:
    """``data`` into ``dset`` in blocks of whole scan rows (a memory map is read once)."""
    rows, cols = data.shape[:2]
    row_bytes = int(np.prod(data.shape[1:])) * data.dtype.itemsize
    step = int(max(1, min(rows, BLOCK_BYTES // max(row_bytes, 1))))
    for r0 in range(0, rows, step):
        r1 = min(r0 + step, rows)
        block = np.asarray(data[r0:r1])
        if flatten:
            dset[r0 * cols : r1 * cols] = block.reshape(-1, *block.shape[2:])
        else:
            dset[r0:r1] = block
        if progress is not None:
            progress(r1, rows)


def _source(dc: DataCube) -> dict[str, Any]:
    meta = dict(dc.metadata)
    return {"name": dc.name, "path": str(dc.source) if dc.source else None,
            "format": meta.get("format"),
            "notes": [n for n in dc.notes if not n.startswith(DROPPED_NOTES)],
            "metadata": json.dumps(meta, default=_json_default)}


def _json_default(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return value.tolist() if value.size <= 10_000 else f"<array {value.shape}>"
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


# ---------------------------------------------------------------------- PtyRAD
def ptyrad_hints(dc: DataCube, options: ExportOptions,
                 conv_angle_mrad: float | None = None) -> dict[str, Any]:
    """PtyRAD 1.x params (``init_params``; PtyRAD 2 reads them too) that this dataset and
    its calibration determine. What is unknown is left out (e.g. the step size of an
    uncalibrated scan, ``meas_Npix`` of a non-square detector). The convergence angle is
    the calibration's ``convergence_semiangle_mrad``, else ``conv_angle_mrad``.

    The orientation (``meas_flipT``, the scan rotation) and the aberrations are not
    translated here: fast-acbf's are saved as they are, in its own group."""
    rows, cols, ky, kx = dc.shape
    cal = dc.calibration
    hints: dict[str, Any] = {"meas_source": "file",
                             "meas_params": {"key": options.normalized_key()},
                             "pos_N_scan_slow": rows, "pos_N_scan_fast": cols,
                             "pos_N_scans": rows * cols}
    if not options.flatten_scan:
        hints["meas_reshape"] = [rows * cols, ky, kx]
    if ky == kx:
        hints["meas_Npix"] = ky
    if cal.r_is_calibrated():
        step = _angstrom(cal.get_R_pixel_size(), cal.get_R_pixel_units())
        if step is not None:
            hints["pos_scan_step_size"] = step
    if cal.q_is_calibrated():
        q, units = cal.get_Q_pixel_size(), cal.get_Q_pixel_units().strip().lower()
        if units == "mrad":
            hints["meas_calibration"] = {"mode": "da", "value": q}
        elif units in ("a^-1", "1/a", "å^-1"):
            hints["meas_calibration"] = {"mode": "dk", "value": q}
        elif units in ("nm^-1", "1/nm"):
            hints["meas_calibration"] = {"mode": "dk", "value": q / 10.0}
    if cal.voltage_kv:
        hints["probe_kv"] = cal.voltage_kv
    conv = cal.get("convergence_semiangle_mrad")
    conv = conv_angle_mrad if conv is None else conv
    if conv is not None and float(conv) > 0:
        hints["probe_conv_angle"] = float(conv)
    return hints


def _angstrom(value: float, units: str) -> float | None:
    scale = {"a": 1.0, "å": 1.0, "nm": 10.0, "pm": 0.01}.get(units.strip().lower())
    return None if scale is None else float(value) * scale


# ---------------------------------------------------------------------- attribute trees
def _write_tree(group, values: Mapping[str, Any]) -> None:
    """Nested dicts as groups, everything else as attributes (``None`` is left out)."""
    for name, value in values.items():
        if value is None:
            continue
        if isinstance(value, Mapping):
            _write_tree(group.create_group(str(name)), value)
        else:
            group.attrs[str(name)] = _attr(value)


def _attr(value: Any) -> Any:
    import h5py

    if isinstance(value, (bool, np.bool_)):
        return np.bool_(value)
    if isinstance(value, (str, int, float, np.number, np.ndarray)):
        return value
    if isinstance(value, (list, tuple)):
        if value and all(isinstance(v, str) for v in value):
            return np.array(value, dtype=h5py.string_dtype())
        if not value:
            return np.array([], dtype=h5py.string_dtype())
        return np.asarray(value)
    return str(value)


def read_tree(group) -> dict[str, Any]:
    """The inverse of :func:`_write_tree`, with plain Python values."""
    import h5py

    out: dict[str, Any] = {k: _plain(v) for k, v in group.attrs.items()}
    for name, item in group.items():
        if isinstance(item, h5py.Group):
            out[name] = read_tree(item)
    return out


def _plain(value: Any) -> Any:
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    if isinstance(value, np.ndarray):
        if value.dtype.kind in "SO":
            return [_plain(v) for v in value.tolist()]
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value
