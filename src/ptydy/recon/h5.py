"""Reading the HDF5 encoding PtyRAD uses for its model files.

PtyRAD writes nested dicts as groups and leaves as datasets. PtyRAD 1.x adds a few
conventions (``ptyrad.io.hierarchy.handle_hdf5_types``):

- ``None`` is the string ``"__NONE__"``
- strings are variable-length bytes; a list of strings is a 1-D object array
- values that HDF5 cannot hold (lists with ``None`` in them, ...) are their ``repr``,
  read back with ``ast.literal_eval``
- 0-d datasets are Python scalars

PtyRAD v2 stores strings as they are and leaves out what is absent, so its files are read
with ``literals=False``: ``"13.2"``, ``"None"`` or a JSON text stay strings.

:func:`decode` applies them to one value and :func:`read_group` to a whole group, leaving
large arrays as :class:`ArrayInfo` placeholders so a metadata tree costs nothing to read.
:func:`walk` lists every node of a file for the metadata browser.
"""

from __future__ import annotations

import ast
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import h5py
import numpy as np

NONE = "__NONE__"
INLINE_LIMIT = 64
"""Arrays with at most this many elements are read into a metadata tree; larger ones
become :class:`ArrayInfo`."""


@dataclass(frozen=True)
class ArrayInfo:
    """A dataset that was not read: where it is and what it holds."""

    path: str
    shape: tuple[int, ...]
    dtype: str

    @property
    def nbytes(self) -> int:
        return int(np.prod(self.shape, dtype=np.int64)) * np.dtype(self.dtype).itemsize

    def __str__(self) -> str:
        return f"{self.dtype} array {' × '.join(map(str, self.shape)) or 'scalar'}"


def decode(x: Any, literals: bool = True) -> Any:
    """One HDF5 value as the Python value PtyRAD saved; ``literals=False`` (v2) keeps
    strings as written instead of parsing the 1.x conventions."""
    if isinstance(x, h5py.Empty):  # phaser's None
        return None
    if isinstance(x, np.ndarray) and x.ndim == 0:
        x = x[()]
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, bytes):
        try:
            x = x.decode("utf-8")
        except UnicodeDecodeError:
            return x
    if isinstance(x, str) and not literals:
        return x
    if isinstance(x, str):
        if x == NONE:
            return None
        s = x.strip()
        # only containers and literals; a plain word ("Adam") stays a string
        if s[:1] in "[({" or s in ("True", "False", "None"):
            try:
                return ast.literal_eval(s)
            except (ValueError, SyntaxError, MemoryError, RecursionError):
                return x
        return x
    if isinstance(x, np.ndarray) and x.dtype.kind in "OSU" and x.ndim == 1:
        return [decode(v, literals) for v in x]
    if isinstance(x, np.ndarray) and x.dtype.names == ("real", "imag"):  # MATLAB complex
        return x.view(np.complex128)
    return x


def read_dataset(ds: h5py.Dataset, literals: bool = True) -> Any:
    return decode(ds[()], literals)


class Cancelled(Exception):
    """A read was given up (:func:`read_array`)."""


READ_BLOCK = 4 * 2**20
READ_THREADS = 4


def read_array(path: str, name: str, cancel: threading.Event | None = None) -> np.ndarray:
    """The whole dataset ``name`` of the file ``path``, for large arrays.

    h5py reads one dataset at a time in the whole process (a global lock), in one call that
    cannot be stopped. An array stored in one piece (how PtyRAD writes them) is read
    straight from the file instead, in blocks from a few threads: files load side by side,
    a network mount is used at its full rate, and setting ``cancel`` stops the read
    (:class:`Cancelled`). Any other storage (chunks, compression) goes through h5py, one
    index of the first axis longer than 1 at a time."""
    with h5py.File(path, "r") as f:
        ds = f[name]
        shape, dtype = ds.shape, ds.dtype
        offset = ds.id.get_offset() if _in_one_piece(f, ds) else None
        if offset is None:
            return _read_slices(ds, cancel)
    out = np.empty(shape, dtype)
    buffer = memoryview(out).cast("B")

    def read_blocks(start: int, stop: int) -> None:
        with open(path, "rb", buffering=0) as raw:
            raw.seek(offset + start)
            while start < stop:
                _check(cancel)
                n = raw.readinto(buffer[start:min(start + READ_BLOCK, stop)])
                if not n:
                    raise OSError(f"{path} ends inside {name}")
                start += n

    n_blocks = -(-out.nbytes // READ_BLOCK)
    if n_blocks <= 1:
        read_blocks(0, out.nbytes)
        return out
    parts = min(READ_THREADS, n_blocks)
    edges = [min(-(-n_blocks * i // parts) * READ_BLOCK, out.nbytes) for i in range(parts + 1)]
    with ThreadPoolExecutor(parts) as pool:
        list(pool.map(read_blocks, edges[:-1], edges[1:]))
    return out


def _in_one_piece(f: h5py.File, ds: h5py.Dataset) -> bool:
    return (ds.size > 0 and ds.chunks is None and not ds.external and not ds.is_virtual
            and ds.dtype.kind in "iufc" and f.userblock_size == 0
            # not reached through a link to another file, where its offset belongs to
            and h5py.h5o.get_info(ds.id).fileno == h5py.h5o.get_info(f.id).fileno)


def _read_slices(ds: h5py.Dataset, cancel: threading.Event | None) -> np.ndarray:
    if ds.ndim < 3 or ds.size == 0:
        _check(cancel)
        return ds[()]
    out = np.empty(ds.shape, ds.dtype)
    axis = next((i for i, n in enumerate(ds.shape[:-2]) if n > 1), 0)
    for i in range(ds.shape[axis]):
        _check(cancel)
        at = (slice(None),) * axis + (i,)
        out[at] = ds[at]
    return out


def _check(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise Cancelled


def read_group(group: h5py.Group, inline_limit: int | None = INLINE_LIMIT,
               literals: bool = True) -> dict:
    """A group as a nested dict; datasets with more than ``inline_limit`` elements are
    :class:`ArrayInfo` (``inline_limit=None`` reads everything)."""
    out: dict = {}
    for key, node in group.items():
        if isinstance(node, h5py.Group):
            out[key] = read_group(node, inline_limit, literals)
        elif inline_limit is not None and (node.size or 0) > inline_limit:
            out[key] = ArrayInfo(node.name, tuple(node.shape), str(node.dtype))
        else:
            out[key] = read_dataset(node, literals)
    return out


def read_arrays(group: h5py.Group, literals: bool = True) -> dict:
    """A group of (small, e.g. history) datasets as a dict of decoded values, recursively."""
    return read_group(group, None, literals)


def get(f: h5py.File | h5py.Group, path: str, default: Any = None,
        literals: bool = True) -> Any:
    """Decoded value at ``path`` (``default`` if absent); a group comes back as a dict of
    its decoded datasets."""
    node = f.get(path)
    if node is None:
        return default
    if isinstance(node, h5py.Group):
        return read_arrays(node, literals)
    return read_dataset(node, literals)


def nested(d: dict | None, dotted: str, default: Any = None) -> Any:
    """``d["a"]["b"]`` for ``dotted = "a.b"``; ``default`` if any level is missing or None."""
    for part in dotted.split("."):
        if not isinstance(d, dict) or d.get(part) is None:
            return default
        d = d[part]
    return d


@dataclass(frozen=True)
class Node:
    """One entry of a file listing (:func:`walk`)."""

    path: str
    is_group: bool
    shape: tuple[int, ...] = ()
    dtype: str = ""
    value: Any = None
    """The decoded value of a small dataset (``None`` for groups and large arrays)."""


def walk(f: h5py.File, inline_limit: int = INLINE_LIMIT) -> list[Node]:
    """Every group and dataset in ``f`` (sorted by path), with small values decoded.
    Soft links are listed too (``visititems`` skips them): PtyRAD v2 links an object's
    ``derived/amp`` to the tensor that holds it."""
    nodes: list[Node] = []

    def visit(group: h5py.Group, prefix: str) -> None:
        for key in group:
            node = group.get(key)
            name = prefix + key
            if isinstance(node, h5py.Group):
                nodes.append(Node(name, True))
                if not isinstance(group.get(key, getlink=True), h5py.SoftLink):
                    visit(node, name + "/")  # a linked group is listed where it is
            elif isinstance(node, h5py.Dataset):
                small = (node.size or 0) <= inline_limit  # None: empty (a null dataspace)
                nodes.append(Node(name, False, tuple(node.shape or ()), str(node.dtype),
                                  read_dataset(node) if small else None))

    visit(f, "")
    nodes.sort(key=lambda n: n.path)
    return nodes
