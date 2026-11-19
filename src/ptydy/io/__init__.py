"""Reading 4D-STEM datasets.

``open_datacube(path, **options)`` picks a reader by file type (see :mod:`.formats`);
``save_datacube(datacube, path, ExportOptions(...))`` writes ptydy's HDF5 (see
:mod:`.writers`), which ``open_datacube`` reads back with its calibration.
Add formats with ``register_reader``; RosettaSciIO-backed suffixes are listed in
``formats.RSCIIO_PLUGINS``.
"""

from .base import (
    NeedsSelection,
    ReadError,
    ReadOptions,
    ScanShapeRequired,
    file_filter,
    find_reader,
    open_datacube,
    readers,
    register_reader,
    supported_suffixes,
)
from .formats import BUILTIN_READERS
from .hierarchy import store_path, zarr_store_root
from .writers import ExportOptions, save_datacube

for _reader in BUILTIN_READERS:
    register_reader(_reader)

__all__ = [
    "ExportOptions", "NeedsSelection", "ReadError", "ReadOptions", "ScanShapeRequired",
    "file_filter", "find_reader", "open_datacube", "readers", "register_reader", "save_datacube",
    "store_path", "supported_suffixes", "zarr_store_root",
]
