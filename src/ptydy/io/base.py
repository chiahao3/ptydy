"""Reader interface, registry and the load-into-memory policy shared by all formats.

A reader turns a path into a :class:`~ptydy.core.datacube.DataCube`. Readers are tried in
registration order: the first whose ``can_read`` accepts the path reads it. New formats
(including a RosettaSciIO-backed one) are added with :func:`register_reader`.

Memory policy: a reader returns a memory map when the file layout allows it (raw
binaries, ``.npy``, contiguous HDF5 datasets), and :func:`finish_array` then either keeps
the map (``in_memory=False``) or copies it into RAM. ``in_memory=None`` (the default)
copies when the data use less than half of the available memory.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from ..core.datacube import DataCube
from .selection import DimensionSelection

Progress = Callable[[int, int], None]


class ReadError(Exception):
    """The file could not be read as a 4D datacube."""


class NeedsSelection(ReadError):
    """The file holds arrays, but which one (and how its axes map) is ambiguous.

    The GUI answers this by opening the flexible loader on ``path``; scripts pass
    ``dataset=`` and ``selection=`` (or ``scan_shape=``) to :func:`open_datacube`.
    """

    def __init__(self, path: Path, message: str, candidates: list[str] | None = None):
        super().__init__(message)
        self.path = Path(path)
        self.candidates = candidates or []


class ScanShapeRequired(ReadError):
    """A file of stacked frames whose scan shape could not be inferred."""

    def __init__(self, path: Path, n_frames: int, message: str = ""):
        super().__init__(message or f"{Path(path).name}: {n_frames} frames, scan shape unknown")
        self.path = Path(path)
        self.n_frames = n_frames


@dataclass
class ReadOptions:
    in_memory: bool | None = None
    """True: copy into RAM; False: keep a memory map when possible; None: decide by size."""
    bin_detector: int = 1
    """Sum ``n × n`` detector pixels while loading (forces a copy into RAM when > 1)."""
    scan_shape: tuple[int, int] | None = None
    """(rows, cols) for files that store a flat list of frames."""
    dataset: str | None = None
    """Path of the array inside an HDF5 file or Zarr store."""
    selection: DimensionSelection | None = None
    """Axis mapping for ``dataset`` (see :mod:`ptydy.io.selection`)."""
    extra: dict[str, Any] = field(default_factory=dict)
    """Reader-specific options (e.g. raw ``dtype``, ``det_shape``, ``offset``, ``gap``)."""


class Reader(Protocol):
    name: str
    """Short format name shown to the user."""
    suffixes: tuple[str, ...]
    """Lower-case file suffixes for the open dialog (``".raw"``, ...)."""

    def can_read(self, path: Path) -> bool: ...

    def read(self, path: Path, options: ReadOptions,
             progress: Progress | None = None) -> DataCube: ...


_READERS: list[Reader] = []


def register_reader(reader: Reader, first: bool = False) -> None:
    """Add a reader; ``first=True`` lets it claim files before the built-in readers."""
    if first:
        _READERS.insert(0, reader)
    else:
        _READERS.append(reader)


def readers() -> list[Reader]:
    return list(_READERS)


def find_reader(path: str | os.PathLike) -> Reader:
    p = Path(path)
    for reader in _READERS:
        try:
            if reader.can_read(p):
                return reader
        except Exception:  # a sniffing bug must not hide the other readers
            continue
    raise ReadError(f"No reader for {p.name}. Supported: {', '.join(sorted(supported_suffixes()))}")


def supported_suffixes() -> set[str]:
    return {s for r in _READERS for s in r.suffixes}


def file_filter() -> str:
    """Filter string for ``QFileDialog``."""
    pattern = " ".join(f"*{s}" for s in sorted(supported_suffixes()))
    # a Zarr folder cannot be picked in a file dialog: its metadata file opens it
    return f"4D-STEM data ({pattern} zarr.json .zgroup .zarray);;All files (*)"


def open_datacube(path: str | os.PathLike, *, reader: Reader | None = None,
                  progress: Progress | None = None, **options: Any) -> DataCube:
    """Read a 4D-STEM dataset. Keyword options are those of :class:`ReadOptions`.

    A file inside a Zarr folder store (its ``zarr.json``, ...) reads the store."""
    from .hierarchy import store_path

    p = store_path(path)
    if not p.exists():
        raise FileNotFoundError(p)
    extra = {k: options.pop(k) for k in list(options) if k not in ReadOptions.__dataclass_fields__}
    opts = ReadOptions(**options)
    opts.extra.update(extra)
    dc = (reader or find_reader(p)).read(p, opts, progress)
    if not dc.name:
        dc.name = p.name
    dc.source = dc.source or p
    return dc


# ---------------------------------------------------------------------- memory policy
def available_memory() -> int | None:
    """Available physical memory in bytes, or ``None`` if it cannot be determined."""
    return _physical_memory()[1]


def total_memory() -> int | None:
    """Physical memory in bytes, or ``None`` if it cannot be determined."""
    return _physical_memory()[0]


def _physical_memory() -> tuple[int | None, int | None]:
    """(total, available) physical memory in bytes (``None`` where unknown)."""
    try:
        import psutil  # optional

        vm = psutil.virtual_memory()
        return int(vm.total), int(vm.available)
    except Exception:
        pass
    if sys.platform.startswith("linux"):
        try:
            found = {}
            with open("/proc/meminfo") as f:
                for line in f:
                    key = line.split(":", 1)[0]
                    if key in ("MemTotal", "MemAvailable"):
                        found[key] = int(line.split()[1]) * 1024
            return found.get("MemTotal"), found.get("MemAvailable")
        except OSError:
            return None, None
    if sys.platform == "win32":
        try:
            import ctypes

            class _Status(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong),
                            ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]

            st = _Status()
            st.dwLength = ctypes.sizeof(_Status)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
            return int(st.ullTotalPhys), int(st.ullAvailPhys)
        except Exception:
            return None, None
    if sys.platform == "darwin":
        try:
            total = int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
            return total, total // 2
        except (ValueError, OSError):
            return None, None
    return None, None


def should_load(nbytes: int, in_memory: bool | None) -> bool:
    if in_memory is not None:
        return in_memory
    avail = available_memory()
    return avail is None or nbytes < 0.5 * avail


def bin_frames(block: np.ndarray, factor: int) -> np.ndarray:
    """Sum ``factor × factor`` detector pixels (the last two axes); drops the remainder."""
    if factor <= 1:
        return block
    *lead, nr, nc = block.shape
    nr2, nc2 = nr // factor, nc // factor
    cropped = block[..., : nr2 * factor, : nc2 * factor]
    return cropped.reshape(*lead, nr2, factor, nc2, factor).sum(axis=(-3, -1))


def finish_array(array: Any, options: ReadOptions, progress: Progress | None = None,
                 notes: list[str] | None = None) -> np.ndarray:
    """Apply the memory policy and detector binning to a 4D array-like.

    ``array`` may be an ``ndarray``, a ``numpy.memmap`` or anything sliceable along the
    first axis (``h5py.Dataset``, Zarr or dask array). Non-numpy sources are always copied.
    """
    factor = max(1, int(options.bin_detector))
    if factor == 1 and _owns_memory(array) and array.flags.c_contiguous:
        return array  # in RAM already (a reader built it): a copy would only double it
    lazy_ok = isinstance(array, np.ndarray)
    shape = tuple(int(n) for n in array.shape)
    itemsize = np.dtype(array.dtype).itemsize
    nbytes = int(np.prod(shape)) * itemsize

    if lazy_ok and factor == 1 and not should_load(nbytes, options.in_memory):
        if notes is not None and is_memmap(array):
            notes.append(f"Memory-mapped ({nbytes / 1e9:.1f} GB): data are read from disk "
                         "as needed")
        return array

    out_dtype = np.dtype(array.dtype)
    if factor > 1 and out_dtype.kind in "iub":
        out_dtype = np.dtype(np.float32)
    out_shape = shape[:2] + (shape[2] // factor, shape[3] // factor)
    out = np.empty(out_shape, dtype=out_dtype)
    row_bytes = int(np.prod(shape[1:])) * itemsize
    step = max(1, min(shape[0], (64 * 2**20) // max(row_bytes, 1)))
    chunks = None if isinstance(array, np.ndarray) else getattr(array, "chunks", None)
    if chunks:  # HDF5 / Zarr: whole chunks per read, so each is decompressed once
        # dask (RosettaSciIO) gives the sizes of all chunks along an axis, not one size
        rows = max(chunks[0]) if isinstance(chunks[0], tuple) else int(chunks[0])
        step = max(rows, step // rows * rows)
    for r0 in range(0, shape[0], step):
        block = np.asarray(array[r0 : r0 + step])
        out[r0 : r0 + step] = bin_frames(block, factor)
        if progress is not None:
            progress(min(r0 + step, shape[0]), shape[0])
    if notes is not None and factor > 1:
        notes.append(f"Detector binned {factor}×{factor} while loading")
    return out


def _owns_memory(array: Any) -> bool:
    """An in-memory ndarray that is all of its buffer (not a memory map, nor a view of a
    larger array that a copy would let go)."""
    if not isinstance(array, np.ndarray):
        return False
    base = array
    while isinstance(base.base, np.ndarray):
        base = base.base
    return base.base is None and not isinstance(base, np.memmap) \
        and base.nbytes == array.nbytes


def is_memmap(array: Any) -> bool:
    """True if ``array`` (or any array it is a view of) is backed by a memory map."""
    a = array
    while a is not None:
        if isinstance(a, np.memmap):
            return True
        a = getattr(a, "base", None)
        if a is not None and not isinstance(a, np.ndarray):
            return type(a).__name__ == "mmap"
    return False


def square_scan(n_frames: int) -> tuple[int, int] | None:
    """``(n, n)`` if ``n_frames`` is a perfect square."""
    n = int(round(np.sqrt(n_frames)))
    return (n, n) if n * n == n_frames else None
