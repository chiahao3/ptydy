"""Reading 4D-STEM datasets.

``open_datacube(path, **options)`` picks a reader by file type (see :mod:`.formats`).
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

for _reader in BUILTIN_READERS:
    register_reader(_reader)

__all__ = [
    "NeedsSelection", "ReadError", "ReadOptions", "ScanShapeRequired", "file_filter",
    "find_reader", "open_datacube", "readers", "register_reader", "supported_suffixes",
]
