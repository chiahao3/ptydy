"""Built-in readers: EMPAD raw, ptydy's own HDF5, py4DSTEM/emdfile HDF5, generic HDF5 / MATLAB / Zarr, NumPy,
and anything RosettaSciIO reads (DigitalMicrograph, Medipix ``.mib``, ...), when installed.

Every reader returns a :class:`~ptydy.core.datacube.DataCube` in the order
``(scan_row, scan_col, det_row, det_col)`` and lists what it assumed in ``DataCube.notes``.
"""

from __future__ import annotations

import importlib
import importlib.util
import re
from pathlib import Path
from typing import Any

import numpy as np

from ..core.datacube import Calibration, DataCube
from .base import (
    NeedsSelection,
    Progress,
    ReadError,
    ReadOptions,
    ScanShapeRequired,
    finish_array,
    square_scan,
)
from .selection import (
    ROLE_DETECTOR_X,
    ROLE_DETECTOR_Y,
    ROLE_FIXED,
    ROLE_FLATTENED_SCAN,
    DimensionSelection,
    default_roles,
    default_scan_shape,
    load_datacube_array,
    validate_selection,
)

HDF5_SUFFIXES = (".h5", ".hdf5", ".hdf", ".emd", ".py4dstem", ".mat", ".nxs")


# ---------------------------------------------------------------------- helpers
def scan_shape_from_name(name: str) -> tuple[int, int] | None:
    """``(rows, cols)`` from an ``..._x<cols>_y<rows>...`` file name (EMPAD, abTEM, PtyRAD)."""
    matches = re.findall(r"x(\d+)_y(\d+)", name)
    if not matches:
        return None
    cols, rows = (int(v) for v in matches[-1])
    return rows, cols


def resolve_scan_shape(path: Path, n_frames: int, options: ReadOptions,
                       notes: list[str]) -> tuple[int, int]:
    """Scan shape for ``n_frames`` stacked frames: option > file name > square."""
    if options.scan_shape is not None:
        rows, cols = (int(v) for v in options.scan_shape)
        if rows * cols != n_frames:
            raise ReadError(f"Scan shape {rows}×{cols} does not match {n_frames} frames")
        return rows, cols
    named = scan_shape_from_name(path.name)
    if named is not None and named[0] * named[1] == n_frames:
        notes.append(f"Scan shape {named[0]} rows × {named[1]} cols taken from the file name")
        return named
    square = square_scan(n_frames)
    if square is not None:
        notes.append(f"Scan shape not recorded; assumed square {square[0]}×{square[1]}")
        return square
    raise ScanShapeRequired(path, n_frames)


def _plain(value: Any) -> Any:
    """HDF5 scalars and strings as plain Python values."""
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    if isinstance(value, np.ndarray):
        if value.shape == ():
            return _plain(value[()])
        if value.dtype.kind in "SO":
            return [_plain(v) for v in value.tolist()]
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def h5_memmap(dset) -> np.ndarray | None:
    """A read-only memory map of a contiguous, uncompressed HDF5 dataset (else ``None``)."""
    try:
        if dset.chunks is not None or dset.compression is not None:
            return None
        if dset.dtype.kind not in "iuf" or dset.external:
            return None
        offset = dset.id.get_offset()
        if offset is None:
            return None
        return np.memmap(dset.file.filename, dtype=dset.dtype, mode="r", offset=offset,
                         shape=dset.shape, order="C")
    except Exception:
        return None


def is_identity_selection(selection: DimensionSelection, ndim: int) -> bool:
    return ndim == 4 and tuple(selection.roles) == tuple(default_roles(4))


def normalize_units(units: str | None, reciprocal: bool) -> str:
    """RosettaSciIO / HyperSpy unit strings -> ptydy calibration units."""
    u = (units or "").strip()
    if not u or u in {"<undefined>", "px", "pixel", "pixels"}:
        return "pixels"
    table = {"Å": "A", "angstrom": "A", "1/Å": "A^-1", "1/A": "A^-1", "Å^-1": "A^-1",
             "1/nm": "nm^-1", "nm^-1": "nm^-1", "µm": "um", "μm": "um"}
    return table.get(u, u)


def _bin_q(cal: Calibration, factor: int) -> None:
    """The detector pixel of data binned ``factor`` × ``factor`` while loading (a rescaled
    size: the calibration state stays)."""
    calibrated = cal["Q_calibrated"]
    cal.set_Q_pixel_size(cal.get_Q_pixel_size() * factor)
    cal["Q_calibrated"] = calibrated


def _fast_acbf_placeholders(cal: Calibration) -> bool:
    """1 Å and 1 Å⁻¹ exactly: the placeholders 0.4.0's fast-acbf synced into uncalibrated
    datasets (a real 1 Å⁻¹ detector pixel is implausible)."""
    return (cal.get_R_pixel_units(), cal.get_R_pixel_size(), cal.get_Q_pixel_units(),
            cal.get_Q_pixel_size()) == ("A", 1.0, "A^-1", 1.0)


# ---------------------------------------------------------------------- EMPAD / raw frames
class RawFramesReader:
    """Stacked binary frames with an optional per-frame footer (EMPAD by default).

    EMPAD writes 128 × 128 float32 frames followed by two extra rows (1024 bytes). Other
    layouts are read with ``det_shape``, ``dtype``, ``offset`` (header bytes) and ``gap``
    (bytes after each frame) in ``ReadOptions.extra``. The data are memory-mapped in place.
    """

    name = "EMPAD / raw frames"
    suffixes = (".raw",)

    def can_read(self, path: Path) -> bool:
        return path.suffix.lower() in self.suffixes and path.is_file()

    def read(self, path: Path, options: ReadOptions, progress: Progress | None = None) -> DataCube:
        extra = options.extra
        det_shape = tuple(int(v) for v in extra.get("det_shape", (128, 128)))
        dtype = np.dtype(extra.get("dtype", "<f4"))
        offset = int(extra.get("offset", 0))
        size = path.stat().st_size - offset
        frame_bytes = det_shape[0] * det_shape[1] * dtype.itemsize
        gap = extra.get("gap")
        if gap is None:  # EMPAD footer, else no gap
            gap = next((g for g in (2 * det_shape[1] * dtype.itemsize, 0)
                        if size % (frame_bytes + g) == 0), None)
            if gap is None:
                raise ReadError(
                    f"{path.name}: {size} bytes is not a whole number of "
                    f"{det_shape[0]}×{det_shape[1]} {dtype} frames (with or without the "
                    "EMPAD 2-row footer). Set det_shape / dtype / offset / gap.")
        gap = int(gap)
        n_frames, rest = divmod(size, frame_bytes + gap)
        if rest:
            raise ReadError(f"{path.name}: file size does not match the frame layout "
                            f"({rest} bytes left over)")
        notes: list[str] = []
        rows, cols = resolve_scan_shape(path, n_frames, options, notes)
        record = np.dtype([("frame", dtype, det_shape), ("gap", np.uint8, (gap,))]) if gap \
            else np.dtype([("frame", dtype, det_shape)])
        mm = np.memmap(path, dtype=record, mode="r", offset=offset, shape=(n_frames,))
        frames = mm["frame"].reshape(rows, cols, *det_shape)
        if gap:
            notes.insert(0, f"Raw frames {det_shape[0]}×{det_shape[1]} {dtype.name} with a "
                            f"{gap}-byte footer per frame (EMPAD layout)")
        data = finish_array(frames, options, progress, notes)
        return DataCube(data, Calibration(), name=path.name, notes=notes,
                        metadata={"format": "raw", "gap": gap, "offset": offset})


# ---------------------------------------------------------------------- NumPy
class NumpyReader:
    name = "NumPy"
    suffixes = (".npy", ".npz")

    def can_read(self, path: Path) -> bool:
        return path.suffix.lower() in self.suffixes and path.is_file()

    def read(self, path: Path, options: ReadOptions, progress: Progress | None = None) -> DataCube:
        notes: list[str] = []
        if path.suffix.lower() == ".npy":
            array = np.load(path, mmap_mode="r")
            key = None
        else:
            from .hierarchy import npz_headers

            keys = [k for k, (shape, _) in npz_headers(path).items() if len(shape) in (3, 4)]
            # the flexible loader names arrays as paths ("/key")
            key = options.dataset.lstrip("/") if options.dataset else \
                (keys[0] if len(keys) == 1 else None)
            if key is None:
                raise NeedsSelection(path, f"{path.name} holds several arrays", keys)
            with np.load(path) as npz:
                array = npz[key]
        array = _to_4d(path, array, options, notes)
        data = finish_array(array, options, progress, notes)
        name = path.name if key is None else f"{path.name}:{key}"
        return DataCube(data, Calibration(), name=name, notes=notes)


def _to_4d(path: Path, array: np.ndarray, options: ReadOptions, notes: list[str]) -> np.ndarray:
    if options.selection is not None:
        if is_identity_selection(options.selection, array.ndim):
            return array
        return load_datacube_array(array, options.selection)
    if array.ndim == 4:
        return array
    if array.ndim == 3:
        rows, cols = resolve_scan_shape(path, array.shape[0], options, notes)
        return array.reshape(rows, cols, *array.shape[1:])
    raise NeedsSelection(path, f"{path.name}: {array.ndim}D array; map its axes to 4D")


# ---------------------------------------------------------------------- HDF5 family
def _h5py():
    import h5py

    return h5py


def _is_hdf5(path: Path) -> bool:
    try:
        return path.is_file() and _h5py().is_hdf5(str(path))
    except Exception:
        return False


class EmdfileReader:
    """py4DSTEM / emdfile HDF5 (``datacube_root/datacube/data`` + stored calibration)."""

    name = "py4DSTEM / emdfile HDF5"
    suffixes = (".h5", ".hdf5", ".emd", ".py4dstem")

    def can_read(self, path: Path) -> bool:
        if path.suffix.lower() not in self.suffixes or not _is_hdf5(path):
            return False
        with _h5py().File(path, "r") as f:
            return bool(self._datacubes(f))

    @staticmethod
    def _datacubes(f) -> list[str]:
        """Paths of 4D ``data`` arrays in emdfile ``array`` groups (or py4DSTEM 0.13)."""
        h5py = _h5py()
        found: list[str] = []

        def visit(name, obj):
            if isinstance(obj, h5py.Group) and "data" in obj:
                d = obj["data"]
                is_emd = obj.attrs.get("emd_group_type") in ("array", b"array") or \
                    "4DSTEM_experiment" in name or obj.attrs.get("python_class") in \
                    ("DataCube", b"DataCube")
                if is_emd and isinstance(d, h5py.Dataset) and d.ndim == 4:
                    found.append(f"{name}/data")

        if f.attrs.get("emd_group_type") is None and "4DSTEM_experiment" not in f:
            return found
        f.visititems(visit)
        return found

    def read(self, path: Path, options: ReadOptions, progress: Progress | None = None) -> DataCube:
        h5py = _h5py()
        notes: list[str] = []
        with h5py.File(path, "r") as f:
            cubes = self._datacubes(f)
            key = options.dataset or cubes[0]
            if len(cubes) > 1 and options.dataset is None:
                notes.append(f"File holds {len(cubes)} datacubes; opened {key}")
            dset = f[key]
            cal = self._calibration(f, key)
            meta = {"format": "emdfile", "dataset": key,
                    "authoring_program": _plain(f.attrs.get("authoring_program"))}
            array = h5_memmap(dset)
            data = finish_array(dset if array is None else array, options, progress, notes)
        if options.bin_detector > 1:
            _bin_q(cal, options.bin_detector)
        return DataCube(data, cal, name=path.name, notes=notes, metadata=meta)

    @staticmethod
    def _calibration(f, data_path: str) -> Calibration:
        """``metadatabundle/calibration`` of the datacube's tree root."""
        h5py = _h5py()
        parts = data_path.split("/")
        for depth in range(len(parts) - 1, -1, -1):
            group_path = "/".join(parts[:depth] + ["metadatabundle", "calibration"])
            group = f.get(group_path)
            if isinstance(group, h5py.Group):
                values = {}
                for k, v in group.items():
                    if isinstance(v, h5py.Dataset) and not k.startswith("_"):
                        values[k] = _plain(v[()])
                return Calibration(**values)
        return Calibration()


class PtydyReader:
    """Datasets saved by ptydy (:mod:`.writers`): the data, the calibration, and the
    metadata (reader notes, what plugins added) under ``metadata["export"]``."""

    name = "ptydy HDF5"
    suffixes = (".h5", ".hdf5")

    def can_read(self, path: Path) -> bool:
        from .writers import FORMAT

        if path.suffix.lower() not in HDF5_SUFFIXES or not _is_hdf5(path):
            return False
        with _h5py().File(path, "r") as f:
            return _plain(f.attrs.get("ptydy_format")) == FORMAT

    def read(self, path: Path, options: ReadOptions, progress: Progress | None = None) -> DataCube:
        import json

        from .writers import META_GROUP, read_tree

        if options.selection is not None:  # the flexible loader: as any HDF5 file
            return HDF5Reader().read(path, options, progress)
        h5py = _h5py()
        with h5py.File(path, "r") as f:
            key = options.dataset or _plain(f.attrs["dataset"])
            dset = f[key]
            scan_shape = tuple(int(n) for n in dset.attrs["scan_shape"])
            saved = read_tree(f[META_GROUP]) if META_GROUP in f else {}
            created = _plain(f.attrs.get("created", ""))
            version = _plain(f.attrs.get("ptydy_version", ""))
            notes: list[str] = []
            array = h5_memmap(dset)
            if array is not None and dset.ndim == 3:
                array = array.reshape(*scan_shape, *dset.shape[1:])
            elif array is None and dset.ndim == 3:
                array = _ScanRows(dset, scan_shape)
            data = finish_array(dset if array is None else array, options, progress, notes)
        values = saved.pop("calibration", {})
        cal = Calibration(**values)
        if "R_calibrated" not in values and _fast_acbf_placeholders(cal):
            cal["R_calibrated"] = cal["Q_calibrated"] = False
            notes.append("Its calibration (1 Å scan step, 1 Å⁻¹ detector pixel) is what "
                         "ptydy 0.4.0's fast-acbf wrote into uncalibrated datasets: read as "
                         "uncalibrated")
        if options.bin_detector > 1:
            _bin_q(cal, options.bin_detector)
        source = saved.get("source", {})
        try:
            meta = json.loads(source.get("metadata") or "{}")
        except ValueError:
            meta = {}
        meta.update({"format": "ptydy", "dataset": key, "export": saved})
        header = (f"ptydy export of {source.get('name') or 'a dataset'}"
                  + (f", saved {created}" if created else "")
                  + (f" by ptydy {version}" if version else ""))
        notes = [header, *source.get("notes", []), *notes]
        return DataCube(data, cal, name=path.name, notes=notes, metadata=meta)


class _ScanRows:
    """A 3D ``(scan, ky, kx)`` HDF5 dataset seen as 4D, sliced by scan rows (what
    :func:`~.base.finish_array` needs)."""

    def __init__(self, dset, scan_shape: tuple[int, int]):
        self.dset = dset
        self.cols = int(scan_shape[1])
        self.shape = (*scan_shape, *dset.shape[1:])
        self.dtype = dset.dtype
        self.chunks = None

    def __getitem__(self, rows: slice) -> np.ndarray:
        r0, r1, _ = rows.indices(self.shape[0])
        block = self.dset[r0 * self.cols : r1 * self.cols]
        return block.reshape(r1 - r0, self.cols, *self.shape[2:])


class HDF5Reader:
    """Any HDF5 (incl. MATLAB v7.3 ``.mat``): the unique 4D array, or a selected one."""

    name = "HDF5 / MATLAB"
    suffixes = HDF5_SUFFIXES

    def can_read(self, path: Path) -> bool:
        return path.suffix.lower() in self.suffixes and _is_hdf5(path)

    def read(self, path: Path, options: ReadOptions, progress: Progress | None = None) -> DataCube:
        from .hierarchy import HDF5Source

        source = HDF5Source(str(path))
        try:
            return read_from_source(source, path, options, progress,
                                    mat=path.suffix.lower() == ".mat")
        finally:
            source.close()


class ZarrReader:
    name = "Zarr"
    suffixes = (".zarr",)

    def can_read(self, path: Path) -> bool:
        sfx = [s.lower() for s in path.suffixes]
        if path.is_dir():  # a store need not be named .zarr
            from .hierarchy import zarr_store_root

            return path.suffix.lower() == ".zarr" or zarr_store_root(path) == path
        return sfx[-2:] == [".zarr", ".zip"]

    def read(self, path: Path, options: ReadOptions, progress: Progress | None = None) -> DataCube:
        from .hierarchy import ZarrSource

        source = ZarrSource(str(path))
        try:
            return read_from_source(source, path, options, progress)
        finally:
            source.close()


def array_nodes(root) -> list:
    out = []
    stack = [root]
    while stack:
        node = stack.pop()
        if node.is_array:
            out.append(node)
        stack.extend(reversed(node.children))
    return out


def read_from_source(source, path: Path, options: ReadOptions, progress: Progress | None = None,
                     mat: bool = False) -> DataCube:
    """Read one array of a :class:`~ptydy.io.hierarchy.DataSource` as a datacube.

    Without ``options.dataset`` the single 4D array is used; anything else raises
    :class:`NeedsSelection` (the GUI then opens the flexible loader).
    """
    root = source.scan()
    arrays = array_nodes(root)
    notes: list[str] = []
    key = options.dataset
    if key is None:
        four_d = [n for n in arrays if n.shape and len(n.shape) == 4]
        if len(four_d) != 1:
            candidates = [f"{n.path} {n.shape}" for n in arrays if n.shape and len(n.shape) >= 3]
            what = "no 4D array" if not four_d else f"{len(four_d)} 4D arrays"
            raise NeedsSelection(path, f"{path.name} has {what}; choose the array and "
                                       "map its axes", candidates)
        key = four_d[0].path
    array = source.get_array(key)
    shape = tuple(int(n) for n in array.shape)
    selection = options.selection
    if selection is None:
        if len(shape) == 3 and options.scan_shape is not None:
            selection = DimensionSelection(
                (ROLE_FLATTENED_SCAN, ROLE_DETECTOR_Y, ROLE_DETECTOR_X), (0, 0, 0),
                (tuple(options.scan_shape), None, None))
        else:
            selection = DimensionSelection(tuple(default_roles(len(shape))),
                                           tuple(0 for _ in shape))
    validate_selection(shape, selection)

    if is_identity_selection(selection, len(shape)):
        mm = h5_memmap(array) if hasattr(array, "id") else None
        data = finish_array(array if mm is None else mm, options, progress, notes)
    else:
        mapped = load_datacube_array(array, selection)
        data = finish_array(mapped, ReadOptions(in_memory=True,
                                                bin_detector=options.bin_detector),
                            progress, notes)
        used = [f"axis {i}: {r}" for i, r in enumerate(selection.roles) if r != ROLE_FIXED]
        notes.append("Axes mapped as " + ", ".join(used))
    if mat:
        notes.append("MATLAB v7.3 stores arrays column-major: axes appear in reverse order "
                     "compared with MATLAB")
    meta = {"format": source.backend, "dataset": key}
    name = path.name if key.strip("/") == "" else f"{path.name}:{key}"  # the root: the store
    return DataCube(data, Calibration(), name=name, notes=notes, metadata=meta)


# ---------------------------------------------------------------------- RosettaSciIO
RSCIIO_PLUGINS: dict[str, str] = {
    ".dm3": "digitalmicrograph",
    ".dm4": "digitalmicrograph",
    ".mib": "quantumdetector",
    ".blo": "blockfile",
    ".hspy": "hspy",
}
"""File suffix -> ``rsciio`` plugin module. Extend this table to open more formats."""


class RsciioReader:
    """Formats read by RosettaSciIO (a default dependency; skipped when missing)."""

    name = "RosettaSciIO"

    @property
    def suffixes(self) -> tuple[str, ...]:
        return tuple(RSCIIO_PLUGINS) if self.available() else ()

    @staticmethod
    def available() -> bool:
        return importlib.util.find_spec("rsciio") is not None

    def can_read(self, path: Path) -> bool:
        return path.suffix.lower() in RSCIIO_PLUGINS and self.available()

    def read(self, path: Path, options: ReadOptions, progress: Progress | None = None) -> DataCube:
        module = importlib.import_module(f"rsciio.{RSCIIO_PLUGINS[path.suffix.lower()]}")
        signals = module.file_reader(str(path), lazy=True)
        cubes = [s for s in signals if len(s["data"].shape) in (3, 4)]
        if not cubes:
            raise ReadError(f"{path.name}: no 3D or 4D dataset")
        sig = max(cubes, key=lambda s: int(np.prod(s["data"].shape)))
        notes: list[str] = []
        axes = sorted(sig["axes"], key=lambda a: a.get("index_in_array", 0))
        data = sig["data"]
        if data.ndim == 3:
            rows, cols = resolve_scan_shape(path, int(data.shape[0]), options, notes)
            data = data.reshape(rows, cols, *data.shape[1:])
        arr = finish_array(data, ReadOptions(in_memory=True, bin_detector=options.bin_detector),
                           progress, notes)
        nav = [a for a in axes if a.get("navigate", False)]
        det_axes = [a for a in axes if not a.get("navigate", False)]
        cal = Calibration()
        if nav:
            cal.set_R_pixel_size(float(nav[-1].get("scale", 1.0)))
            cal.set_R_pixel_units(normalize_units(nav[-1].get("units"), False))
        if det_axes:
            cal.set_Q_pixel_size(float(det_axes[-1].get("scale", 1.0)) * options.bin_detector)
            cal.set_Q_pixel_units(normalize_units(det_axes[-1].get("units"), True))
        beam = (sig.get("metadata") or {}).get("Acquisition_instrument", {}).get("TEM", {})
        if beam.get("beam_energy"):
            cal["voltage"] = float(beam["beam_energy"]) * 1000.0
        notes.append(f"Read with RosettaSciIO ({module.__name__})")
        return DataCube(arr, cal, name=path.name, notes=notes,
                        metadata={"format": "rsciio", "original_metadata":
                                  sig.get("original_metadata", {})})


# default registration order: specific formats before generic ones
BUILTIN_READERS = (PtydyReader(), EmdfileReader(), HDF5Reader(), ZarrReader(), RawFramesReader(),
                   NumpyReader(), RsciioReader())

__all__ = [
    "BUILTIN_READERS", "EmdfileReader", "HDF5Reader", "NumpyReader", "PtydyReader",
    "RawFramesReader",
    "RsciioReader", "RSCIIO_PLUGINS", "ZarrReader", "default_scan_shape", "read_from_source",
    "scan_shape_from_name",
]
