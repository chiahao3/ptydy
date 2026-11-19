"""Browse arrays inside HDF5 files and Zarr stores (a tree of groups and arrays).

Ported from py4D-browser-flexloader (same author); lint fixes and ``NumpySource`` (for
``.npy`` / ``.npz``) added. MATLAB v7.3 ``.mat`` files are HDF5 and open as such.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np


@dataclass
class DataNode:
    path: str
    name: str
    kind: str
    backend: str
    shape: tuple[int, ...] | None = None
    dtype: str | None = None
    chunks: tuple[int, ...] | None = None
    attrs: dict[str, str] = field(default_factory=dict)
    children: list[DataNode] = field(default_factory=list)

    @property
    def is_array(self) -> bool:
        return self.kind == "array"


class DataSource:
    backend = "unknown"

    def __init__(self, filepath: str):
        self.filepath = filepath
        self._arrays: dict[str, Any] = {}

    def scan(self) -> DataNode:
        raise NotImplementedError

    def get_array(self, path: str):
        return self._arrays[path]

    def close(self) -> None:
        pass


ZARR_METADATA = ("zarr.json", ".zgroup", ".zarray", ".zattrs", ".zmetadata")
"""Files that mark a folder as a Zarr group or array (v3; v2)."""


def _is_zarr_node(folder: Path) -> bool:
    return any((folder / name).is_file() for name in ZARR_METADATA[:3])


def zarr_store_root(path) -> Path | None:
    """The top folder of the Zarr store ``path`` is or is in, else ``None``.

    ``path`` is a store folder (with or without the ``.zarr`` suffix), a group or array
    folder inside one, or one of their metadata files (``zarr.json``, ``.zgroup``, ...),
    which is what a file dialog hands back for a store. The store's top is the highest
    folder in the unbroken chain of Zarr groups / arrays above it. Other files (an
    ``.h5`` in a plain folder, a chunk file) give ``None``.
    """
    p = Path(path).expanduser()
    if p.is_file():
        if p.name not in ZARR_METADATA:
            return None
        p = p.parent
    if not p.is_dir() or not _is_zarr_node(p):
        return None
    while p.parent != p and _is_zarr_node(p.parent):
        p = p.parent
    return p


def store_path(path) -> Path:
    """``path``, or the top of the Zarr store it is in (:func:`zarr_store_root`)."""
    return zarr_store_root(path) or Path(path).expanduser()


def open_source(filepath: str) -> DataSource:
    filepath = str(store_path(filepath))
    path = Path(filepath)
    suffixes = [suffix.lower() for suffix in path.suffixes]
    if path.is_dir() or ".zarr" in suffixes or suffixes[-2:] == [".zarr", ".zip"]:
        return ZarrSource(filepath)
    if suffixes and suffixes[-1] in (".npy", ".npz"):
        return NumpySource(filepath)
    return HDF5Source(filepath)


def npz_headers(path) -> dict[str, tuple[tuple[int, ...], np.dtype]]:
    """``{key: (shape, dtype)}`` of the arrays in an ``.npz``, from their headers: no
    array is read (``np.load(...)[key]`` decompresses one whole)."""
    import zipfile

    from numpy.lib import format as npy_format

    out = {}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if not name.endswith(".npy"):
                continue
            with z.open(name) as f:
                version = npy_format.read_magic(f)
                read = (npy_format.read_array_header_1_0 if version == (1, 0)
                        else npy_format.read_array_header_2_0)
                shape, _, dtype = read(f)
            out[name[: -len(".npy")]] = (tuple(int(n) for n in shape), np.dtype(dtype))
    return out


class NumpySource(DataSource):
    """A ``.npy`` file (one array, memory-mapped) or ``.npz`` archive (one array per key,
    listed from the headers and read when asked for)."""

    backend = "NumPy"

    def scan(self) -> DataNode:
        self._arrays.clear()
        path = Path(self.filepath)
        root = DataNode(path="/", name=path.name, kind="group", backend=self.backend)
        if path.suffix.lower() == ".npy":
            arr = np.load(path, mmap_mode="r")
            self._arrays["/" + path.stem] = arr
            headers = {path.stem: (arr.shape, arr.dtype)}
        else:
            headers = npz_headers(path)
        for key, (shape, dtype) in headers.items():
            root.children.append(DataNode(path=f"/{key}", name=key, kind="array",
                                          backend=self.backend,
                                          shape=tuple(int(n) for n in shape),
                                          dtype=str(dtype)))
        return root

    def get_array(self, path: str):
        if path not in self._arrays:  # an .npz array: read now (once)
            with np.load(self.filepath) as npz:
                self._arrays[path] = npz[path.lstrip("/")]
        return self._arrays[path]


class HDF5Source(DataSource):
    backend = "HDF5"

    def __init__(self, filepath: str):
        super().__init__(filepath)
        self._file = h5py.File(filepath, "r")
        self._root: DataNode | None = None

    def scan(self) -> DataNode:
        self._arrays.clear()
        self._root = self._scan_group(self._file, "/")
        return self._root

    def close(self) -> None:
        self._file.close()

    def _scan_group(self, group: h5py.Group, path: str) -> DataNode:
        node = DataNode(
            path=path,
            name="/" if path == "/" else path.rsplit("/", 1)[-1],
            kind="group",
            backend=self.backend,
            attrs=_stringify_attrs(group.attrs),
        )
        for name in group.keys():
            child = group[name]
            child_path = f"/{name}" if path == "/" else f"{path}/{name}"
            if isinstance(child, h5py.Dataset):
                self._arrays[child_path] = child
                node.children.append(
                    DataNode(
                        path=child_path,
                        name=name,
                        kind="array",
                        backend=self.backend,
                        shape=tuple(int(size) for size in child.shape),
                        dtype=str(child.dtype),
                        chunks=tuple(child.chunks) if child.chunks is not None else None,
                        attrs=_stringify_attrs(child.attrs),
                    )
                )
            elif isinstance(child, h5py.Group):
                node.children.append(self._scan_group(child, child_path))
        return node


class ZarrSource(DataSource):
    backend = "Zarr"

    def __init__(self, filepath: str):
        super().__init__(filepath)
        try:
            import zarr
        except ImportError as exc:
            raise ImportError("The flexloader Zarr backend requires zarr.") from exc

        self._zarr = zarr
        self._store = None
        suffixes = [suffix.lower() for suffix in Path(filepath).suffixes]
        if suffixes[-2:] == [".zarr", ".zip"] or suffixes[-1:] == [".zip"]:
            try:
                self._store = zarr.storage.ZipStore(filepath, mode="r")
                self._root = zarr.open(store=self._store, mode="r")
            except Exception:
                self._store = None
                self._root = zarr.open(filepath, mode="r")
        else:
            self._root = zarr.open(filepath, mode="r")
        self._root_node: DataNode | None = None

    def scan(self) -> DataNode:
        self._arrays.clear()
        if _is_zarr_array(self._root):
            self._root_node = self._scan_array(self._root, "/")
        else:
            self._root_node = self._scan_group(self._root, "/")
        return self._root_node

    def close(self) -> None:
        if self._store is not None:
            close = getattr(self._store, "close", None)
            if close is not None:
                close()

    def _scan_group(self, group, path: str) -> DataNode:
        node = DataNode(
            path=path,
            name="/" if path == "/" else path.rsplit("/", 1)[-1],
            kind="group",
            backend=self.backend,
            attrs=_stringify_attrs(getattr(group, "attrs", {})),
        )
        for name, child in _iter_zarr_children(group):
            child_path = f"/{name}" if path == "/" else f"{path}/{name}"
            if _is_zarr_array(child):
                self._arrays[child_path] = child
                chunks = getattr(child, "chunks", None)
                node.children.append(
                    DataNode(
                        path=child_path,
                        name=name,
                        kind="array",
                        backend=self.backend,
                        shape=tuple(int(size) for size in child.shape),
                        dtype=str(child.dtype),
                        chunks=tuple(chunks) if chunks is not None else None,
                        attrs=_stringify_attrs(getattr(child, "attrs", {})),
                    )
                )
            else:
                node.children.append(self._scan_group(child, child_path))
        return node

    def _scan_array(self, array, path: str) -> DataNode:
        self._arrays[path] = array
        chunks = getattr(array, "chunks", None)
        return DataNode(
            path=path,
            name=Path(self.filepath).name if path == "/" else path.rsplit("/", 1)[-1],
            kind="array",
            backend=self.backend,
            shape=tuple(int(size) for size in array.shape),
            dtype=str(array.dtype),
            chunks=tuple(chunks) if chunks is not None else None,
            attrs=_stringify_attrs(getattr(array, "attrs", {})),
        )


def _iter_zarr_children(group) -> Iterable[tuple[str, Any]]:
    try:
        yield from group.items()
        return
    except Exception:
        pass

    try:
        for name in group.keys():
            yield name, group[name]
    except Exception:
        return


def _is_zarr_array(obj) -> bool:
    return hasattr(obj, "shape") and hasattr(obj, "dtype") and not hasattr(obj, "keys")


def _stringify_attrs(attrs) -> dict[str, str]:
    out: dict[str, str] = {}
    try:
        items = attrs.items()
    except Exception:
        return out

    for key, value in items:
        text = repr(_to_plain_value(value))
        if len(text) > 300:
            text = text[:297] + "..."
        out[str(key)] = text
    return out


def _to_plain_value(value):
    if hasattr(value, "tolist"):
        return value.tolist()
    if isinstance(value, bytes):
        return value.decode(errors="replace")
    return value
