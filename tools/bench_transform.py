"""Dataset transforms: time and peak memory of ptydy.core.transform against two references.

    python tools/bench_transform.py ~/scratch/ptydy_transform/scan_x128_y128.raw [--reps 3]

For each case, on the dataset in memory and memory-mapped:

- ``ptydy``: :func:`ptydy.core.transform.apply_to_array` (views, one blocked copy);
- ``numpy``: ``np.ascontiguousarray`` of the same view, binned with a reshape-sum;
- ``py4d-plugin``: what py4D-browser-transform does (copy the datacube, slice and
  ``.copy()``, bin, then flips/permutations in place as views).

Peak memory is the largest increase of the process' resident set during the call
(sampled every 2 ms), minus the result's size: the temporary memory a method needs.
``virtual image`` times a circle detector on the result: what a strided view (the plugin's
flips and permutations) defers to every image computed afterwards.
"""

from __future__ import annotations

import argparse
import os
import threading
import time

import numpy as np
import psutil

from ptydy.core import detectors as det
from ptydy.core.transform import AxisCrop, Flips, Transform, apply_to_array, lazy_view
from ptydy.io import open_datacube

CASES = {
    "flip det ↔ + transpose scan": Transform(scan=Flips(transpose=True), det=Flips(lr=True)),
    "crop centre half (all axes)": Transform(crop=(AxisCrop(32, 96), AxisCrop(32, 96),
                                                   AxisCrop(32, 96), AxisCrop(32, 96))),
    "sub-sample scan ::2": Transform(crop=(AxisCrop(step=2), AxisCrop(step=2), AxisCrop(),
                                           AxisCrop())),
    "bin detector 2": Transform(crop=(AxisCrop(), AxisCrop(), AxisCrop(bin=2),
                                      AxisCrop(bin=2))),
    "transpose detector": Transform(det=Flips(transpose=True)),
    "swap scan/detector": Transform(permutation=(2, 3, 0, 1)),
    "everything": Transform(crop=(AxisCrop(0, 120, 2), AxisCrop(0, 120, 2),
                                  AxisCrop(16, 112, 1, 2), AxisCrop(16, 112, 1, 2)),
                            scan=Flips(ud=True), det=Flips(transpose=True),
                            permutation=(1, 0, 2, 3)),
}


def numpy_ref(data, t):
    view, bins = lazy_view(data, t)
    a = np.ascontiguousarray(view)
    if any(b > 1 for b in bins):
        shape = []
        for n, b in zip(a.shape, bins, strict=True):
            shape += [n // b, b]
        a = a.reshape(shape).sum(axis=(1, 3, 5, 7))
    return a


def py4d_plugin_ref(data, t):
    """py4D-browser-transform's datacube_ops + flips/permutation, re-stated."""
    copied = np.array(data)  # copy_datacube
    slices = tuple(slice(*c.resolved(n)) if c.bin == 1 else
                   slice(*slice(c.start, c.stop, c.step).indices(n))
                   for c, n in zip(t.crop, data.shape, strict=True))
    out = copied[slices].copy()
    del copied
    for axis, c in enumerate(t.crop):
        if c.bin > 1:
            n = out.shape[axis] - out.shape[axis] % c.bin
            out = out[tuple(slice(0, n) if i == axis else slice(None) for i in range(4))]
            shape = list(out.shape)
            shape[axis:axis + 1] = [n // c.bin, c.bin]
            out = out.reshape(shape).sum(axis=axis + 1)
    if t.scan.ud:
        out = np.flip(out, 0)
    if t.scan.lr:
        out = np.flip(out, 1)
    if t.scan.transpose:
        out = out.transpose(1, 0, 2, 3)
    if t.det.ud:
        out = np.flip(out, 2)
    if t.det.lr:
        out = np.flip(out, 3)
    if t.det.transpose:
        out = out.transpose(0, 1, 3, 2)
    return np.transpose(out, t.permutation)  # a view: later reads are strided


def measure(fn, *args):
    proc = psutil.Process(os.getpid())
    base = proc.memory_info().rss
    peak = [base]
    done = threading.Event()

    def sample():
        while not done.is_set():
            peak[0] = max(peak[0], proc.memory_info().rss)
            time.sleep(0.002)

    th = threading.Thread(target=sample)
    th.start()
    t0 = time.perf_counter()
    out = fn(*args)
    dt = time.perf_counter() - t0
    done.set()
    th.join()
    peak[0] = max(peak[0], proc.memory_info().rss)
    extra = peak[0] - base - out.nbytes
    return out, dt, max(extra, 0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()
    methods = {"ptydy": apply_to_array, "numpy": numpy_ref, "py4d-plugin": py4d_plugin_ref}
    print(f"| data | case | method | time (s, best of {args.reps}) | temp. memory (MB) "
          "| virtual image (s) | max rel. diff |")
    print("|---|---|---|---|---|---|---|")
    for memory in (True, False):
        dc = open_datacube(args.path, in_memory=memory)
        label = "memmap" if isinstance(dc.data, np.memmap) else "in memory"
        for case, t in CASES.items():
            ref = None
            for name, fn in methods.items():
                best_t, best_m = np.inf, np.inf
                for _ in range(args.reps):
                    out, dt, extra = measure(fn, dc.data, t)
                    best_t, best_m = min(best_t, dt), min(best_m, extra)
                    if ref is None:
                        ref = out
                        diff = "–"
                    else:
                        a, b = np.asarray(out, np.float64), np.asarray(ref, np.float64)
                        err = np.abs(a - b).max() / max(np.abs(b).max(), 1e-30)
                        diff = f"{err:.1e}" if a.shape == b.shape else "SHAPE"
                    if _ == args.reps - 1:
                        n = out.shape[2:]
                        circle = det.circle((n[0] - 1) / 2, (n[1] - 1) / 2, min(n) / 4)
                        t0 = time.perf_counter()
                        det.virtual_image(out, circle)
                        vi = time.perf_counter() - t0
                    del out
                print(f"| {label} | {case} | {name} | {best_t:.3f} | {best_m / 1e6:.0f} "
                      f"| {vi:.3f} | {diff} |", flush=True)
        del dc


if __name__ == "__main__":
    main()
