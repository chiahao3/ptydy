"""Dataset export: size and speed of ptydy's HDF5 layouts, written and read back.

    python tools/bench_export.py ~/scratch/data/PSO/<...>_x128_y128.raw [--out ~/scratch/ptydy_export]

For each layout (uncompressed; gzip 1 / 4 / 9 with shuffle and one pattern per chunk;
gzip 4 with one scan row per chunk; gzip 4 without shuffle), on the dataset as it is and
as counted electrons (``uint16``, ``round(data / --counts)``):

- ``write``: :func:`ptydy.io.save_datacube` from the dataset in memory;
- ``open``: :func:`ptydy.io.open_datacube` into memory (what the viewer does);
- ``batches``: 20 batches of 256 random scan positions read the way PtyRAD 2's lazy
  ``HDF5Source`` reads them (sorted, one fancy-indexed read per scan row);
- ``seq``: the whole file in order, 64 patterns at a time (PtyRAD's streaming passes).

The file's pages are dropped from the page cache (``posix_fadvise DONTNEED``) before each
read, so reads come from the disk (put ``--out`` on the disk you care about).
"""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import h5py
import numpy as np

import ptydy.io.writers as writers
from ptydy.core.datacube import DataCube
from ptydy.io import ExportOptions, open_datacube, save_datacube

LAYOUTS = {
    "none": (0, "pattern", True),
    "gzip 1": (1, "pattern", True),
    "gzip 4": (4, "pattern", True),
    "gzip 9": (9, "pattern", True),
    "gzip 4, row chunks": (4, "row", True),
    "gzip 4, no shuffle": (4, "pattern", False),
}


def drop_cache(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def write(dc: DataCube, path: Path, level: int, chunks: str, shuffle: bool) -> float:
    orig_chunks, orig_create = writers.chunk_shape, h5py.Group.create_dataset
    if chunks == "row":
        writers.chunk_shape = lambda shape: (1, shape[1], *shape[2:])
    if not shuffle:
        def create(self, *a, **k):
            k.pop("shuffle", None)
            return orig_create(self, *a, **k)
        h5py.Group.create_dataset = create
    try:
        t = time.perf_counter()
        save_datacube(dc, path, ExportOptions(compression=level))
        return time.perf_counter() - t
    finally:
        writers.chunk_shape, h5py.Group.create_dataset = orig_chunks, orig_create


def batches(path: Path, rng: np.random.Generator, n: int = 20, size: int = 256) -> float:
    drop_cache(path)
    t = time.perf_counter()
    with h5py.File(path, "r") as f:
        d = f["/dataset"]
        rows, cols = d.shape[:2]
        for _ in range(n):
            idx = np.sort(rng.choice(rows * cols, size, replace=False))
            r, c = np.unravel_index(idx, (rows, cols))
            for row in np.unique(r):
                np.asarray(d[row, c[r == row]], dtype=np.float32)
    return time.perf_counter() - t


def sequential(path: Path, chunk: int = 64) -> float:
    drop_cache(path)
    t = time.perf_counter()
    with h5py.File(path, "r") as f:
        d = f["/dataset"]
        rows, cols = d.shape[:2]
        for s in range(0, rows * cols, chunk):
            idx = np.arange(s, min(s + chunk, rows * cols))
            r, c = np.unravel_index(idx, (rows, cols))
            for row in np.unique(r):
                np.asarray(d[row, c[r == row]], dtype=np.float32)
    return time.perf_counter() - t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset")
    ap.add_argument("--out", default=os.path.expanduser("~/scratch/ptydy_export"))
    ap.add_argument("--counts", type=float, default=580.0, help="detector counts per electron")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    src = open_datacube(args.dataset, in_memory=True)
    electrons = DataCube(np.clip(np.round(src.data / args.counts), 0, 65535).astype(np.uint16),
                         src.calibration.copy(), name="electrons")
    print(f"{src.name}: {src.shape} {src.data.dtype}, {src.nbytes / 1e9:.2f} GB")
    print(f"{'data':10} {'layout':20} {'size GB':>8} {'ratio':>6} {'write s':>8} "
          f"{'open s':>7} {'batches s':>9} {'seq s':>6}")
    for label, dc in (("float32", src), ("uint16 e-", electrons)):
        for name, (level, chunks, shuffle) in LAYOUTS.items():
            path = out / f"bench_{label.split()[0]}_{name.replace(' ', '').replace(',', '_')}.h5"
            tw = write(dc, path, level, chunks, shuffle)
            size = path.stat().st_size
            drop_cache(path)
            t = time.perf_counter()
            back = open_datacube(path, in_memory=True)
            to = time.perf_counter() - t
            assert np.array_equal(back.data[::17, ::13], dc.data[::17, ::13])
            del back
            tb = batches(path, np.random.default_rng(0))
            ts = sequential(path)
            print(f"{label:10} {name:20} {size / 1e9:8.3f} {dc.nbytes / size:6.2f} {tw:8.2f} "
                  f"{to:7.2f} {tb:9.2f} {ts:6.2f}", flush=True)
            path.unlink()


if __name__ == "__main__":
    main()
