"""What the inspector draws, computed from a ReconModel (no Qt; tested on its own).

Object images follow PtyRAD's summary figures: object modes are averaged with their
occupancies; a depth projection is the *sum* of the phase and the *product* of the
amplitude over the slices (what the beam sees in projection); the default field of view
is the scanned area (the probe-centre bounding box, as PtyRAD's ``*_crop`` outputs).
"""

from __future__ import annotations

import os

import numpy as np

from ..core.imaging import Scaling, stack_levels
from .model import ReconModel

QUANTITIES = ("phase", "amplitude", "complex")


ARRAYS = {"phase": ("phase",), "amplitude": ("amp",), "complex": ("phase", "amp")}
"""The object arrays each quantity is computed from (:meth:`.model.ReconModel.load`)."""


def object_stack(m: ReconModel, quantity: str = "phase", mode: int | None = None,
                 fov: str = "scan", z: int | None = None) -> np.ndarray:
    """``(Nz, Ny, Nx)`` of one object mode (``mode=None``: occupancy-weighted over the
    modes); ``fov`` ``"scan"`` (scanned area) or ``"full"`` (the whole object canvas);
    ``z``: only that slice (``(1, Ny, Nx)``)."""
    if quantity not in QUANTITIES:
        raise ValueError(f"unknown object quantity {quantity!r}")
    m.load(ARRAYS[quantity])
    at = (slice(None) if z is None else slice(z, z + 1), *_field(m, fov))

    def modes(a: np.ndarray) -> np.ndarray:
        """The modes to sum, cropped first (less to compute)."""
        return a[(slice(None) if weighted else 0 if mode is None else int(mode), *at)]

    weighted = mode is None and m.n_omodes > 1
    if quantity == "phase":
        stack = modes(m.obj_phase)
    elif quantity == "amplitude":
        stack = modes(m.obj_amp)
    else:
        stack = _parallel(_transmission, modes(m.obj_amp), modes(m.obj_phase))
    if weighted:
        stack = (stack * m.occupancies()[:, None, None, None]).sum(0)
    return np.asarray(stack, dtype=np.complex64 if np.iscomplexobj(stack) else np.float32)


def _field(m: ReconModel, fov: str) -> tuple[slice, slice]:
    if fov not in ("scan", "full"):
        raise ValueError(f"unknown field of view {fov!r}")
    box = m.scan_bbox() if fov == "scan" else None
    if box is None:
        return slice(None), slice(None)
    y0, y1, x0, x1 = box
    ny, nx = m.object_shape[-2:]
    return slice(max(y0, 0), min(y1 + 1, ny)), slice(max(x0, 0), min(x1 + 1, nx))


def _transmission(amp: np.ndarray, phase: np.ndarray) -> np.ndarray:
    out = np.empty(phase.shape, np.complex64)
    out.real = np.cos(phase)
    out.imag = np.sin(phase)
    out *= amp
    return out


PARALLEL_FROM = 4_000_000
"""Pixels from which :func:`_parallel` uses threads."""


def _parallel(fn, *arrays: np.ndarray, join: int = -2) -> np.ndarray:
    """``fn(*arrays)`` for a ``fn`` that treats every row (axis -2) on its own: large
    stacks are split by rows over a few threads (numpy lets them run side by side)."""
    if arrays[0].size < PARALLEL_FROM:
        return fn(*arrays)
    from concurrent.futures import ThreadPoolExecutor

    n = min(4, os.cpu_count() or 1)
    edges = np.linspace(0, arrays[0].shape[-2], n + 1).astype(int)
    with ThreadPoolExecutor(n) as pool:
        parts = pool.map(lambda i: fn(*(a[..., edges[i]:edges[i + 1], :] for a in arrays)),
                         range(n))
        return np.concatenate(list(parts), axis=join)


PROJECTIONS = {"phase": ("sum", "mean"), "amplitude": ("mean", "prod"), "complex": ("prod",)}
"""Depth projections that make sense per quantity, the first being the default. Phase
adds over the slices (its mean: the sum over the slice count) and transmissions
multiply; PtyRAD saves the amplitude both ways (obja_zmean, obja_zprod)."""


def default_projection(quantity: str) -> str:
    return PROJECTIONS[quantity][0]


def project(stack: np.ndarray, how: str) -> np.ndarray:
    """Depth projection of a slice stack: ``"sum"``, ``"mean"`` or ``"prod"``."""
    match how:
        case "sum":
            return _parallel(lambda a: a.sum(0), stack)
        case "mean":
            return _parallel(lambda a: a.mean(0), stack)
        case "prod":
            return _parallel(lambda a: a.prod(0), stack)
    raise ValueError(f"Unknown depth projection {how!r}")


def object_image(m: ReconModel, quantity: str = "phase", mode: int | None = None,
                 depth: str | int = "sum", fov: str = "scan") -> np.ndarray:
    """One 2D object image: a projection (``depth`` = ``"sum"``, ``"mean"`` or
    ``"prod"``) or slice ``depth``. A projection is computed once and kept with the model
    (read-only)."""
    if depth not in ("sum", "mean", "prod"):
        z = int(np.clip(int(depth), 0, max(m.n_slices, 1) - 1))
        return object_stack(m, quantity, mode, fov, z)[0]
    return m.keep(("object", quantity, mode, depth, fov),
                  lambda: _projection(m, quantity, mode, depth, fov))


def object_levels(m: ReconModel, quantity: str, mode: int | None, fov: str,
                  scaling: Scaling, percentiles: tuple[float, float]) -> tuple[float, float]:
    """The display range over every slice (:func:`~ptydy.core.imaging.stack_levels`) of the
    phase or amplitude, computed once and kept with the model."""
    lo, hi = m.keep(("levels", quantity, mode, fov, scaling, percentiles),
                    lambda: stack_levels(object_stack(m, quantity, mode, fov), *percentiles,
                                         scaling=scaling))
    return float(lo), float(hi)


def prepare(m: ReconModel, quantity: str, mode: int | None, depth: str | int, fov: str,
            *display) -> None:
    """Compute ahead what a view will ask for: an :func:`object_image`, or with ``depth``
    ``"ortho"`` the :func:`object_levels` (``display``: scaling, percentiles)."""
    if depth == "ortho":
        object_levels(m, quantity, mode, fov, *display)
    else:
        object_image(m, quantity, mode, depth, fov)


def object_change(m: ReconModel, before: ReconModel, quantity: str = "phase",
                  mode: int | None = None, depth: str | int = "sum",
                  fov: str = "scan") -> np.ndarray:
    """:func:`object_image` of ``m`` minus that of ``before``. A sum or mean is taken of
    the voxels' differences (a small change would drown in the rounding of two sums); a
    product does not split that way: both are projected, then subtracted."""
    if depth not in ("sum", "mean"):
        return (object_image(m, quantity, mode, depth, fov)
                - object_image(before, quantity, mode, depth, fov))
    now, then = (object_stack(x, quantity, mode, fov) for x in (m, before))
    if now.shape != then.shape:
        raise ValueError(f"the objects differ in shape: {now.shape}, {then.shape}")

    def total(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """``(a - b).sum(0)`` slice by slice, without a third stack in memory."""
        out, change = np.zeros(a.shape[1:], a.dtype), np.empty(a.shape[1:], a.dtype)
        for x, y in zip(a, b, strict=True):
            np.subtract(x, y, out=change)
            out += change
        return out

    change = _parallel(total, now, then)
    return change / np.float32(len(now)) if depth == "mean" else change


def _projection(m: ReconModel, quantity: str, mode: int | None, depth: str,
                fov: str) -> np.ndarray:
    if quantity == "complex" and depth == "prod" and (mode is not None or m.n_omodes <= 1):
        # a product of transmissions: the amplitudes multiply and the phases add, without
        # a complex exponential for every voxel
        return _transmission(object_image(m, "amplitude", mode, "prod", fov),
                             object_image(m, "phase", mode, "sum", fov))
    return project(object_stack(m, quantity, mode, fov), depth)


def position_stats(m: ReconModel, first: ReconModel | None = None) -> dict:
    """How far the reconstructed positions moved: from the initial positions (v2 stores
    them), else from the first saved model's (``first``), else nothing to compare with."""
    pos = m.probe_positions(used_only=True)
    ref, label = m.initial_positions(used_only=True), "initial positions"
    if ref is None and first is not None:
        ref = first.probe_positions(used_only=True)
        label = f"iteration {first.niter}"
    out = {"positions": pos, "reference_positions": None, "reference": "none",
           "displacement": None, "rms": None, "max": None, "mean": None}
    if pos is None or ref is None or ref.shape != pos.shape:
        return out
    d = pos - ref
    r = np.hypot(d[:, 0], d[:, 1])
    out.update(reference_positions=ref, reference=label, displacement=d,
               rms=float(np.sqrt((r**2).mean())), max=float(r.max()),
               mean=tuple(float(v) for v in d.mean(0)))
    return out


def scan_grid(m: ReconModel) -> tuple[np.ndarray, np.ndarray] | None:
    """``(slow, fast)`` raster index of each reconstructed position (the order of
    :meth:`~.model.ReconModel.probe_positions` with ``used_only``); ``None`` if the
    file's scan size (``N_scan_slow`` x ``N_scan_fast``) does not match its positions."""
    ns, nf = m.n_scan_slow, m.n_scan_fast
    if m.crop_pos is None or not ns or not nf or ns * nf != len(m.crop_pos):
        return None
    idx = m.used_indices()
    if idx is None:
        idx = np.arange(len(m.crop_pos))
    return np.divmod(idx, nf)


def sample_positions(n: int, grid: tuple[np.ndarray, np.ndarray] | None,
                     most: int) -> tuple[np.ndarray, int]:
    """Which of ``n`` positions to draw to keep at most about ``most`` of them, and the
    step ``k``: every k-th row and column of the raster (``grid`` from :func:`scan_grid`),
    so the pattern keeps its shape; without a grid, every k²-th position."""
    k = max(1, int(np.ceil(np.sqrt(n / max(most, 1)))))
    if grid is None:
        return np.arange(n) % (k * k) == 0, k
    slow, fast = grid
    return (slow % k == 0) & (fast % k == 0), k


def loss_curve(folder, model: ReconModel | None) -> tuple[np.ndarray, np.ndarray]:
    """(iterations, total loss) over the whole run so far: the log's lines (live, every
    iteration) when the folder has a log, else the model's ``loss_iters``."""
    if folder is not None and folder.log.iterations:
        return (np.asarray(folder.log.iterations, dtype=float),
                np.asarray(folder.log.losses, dtype=float))
    if model is not None and model.history.get("loss_iters") is not None:
        li = np.asarray(model.history["loss_iters"], dtype=float)
        if li.ndim == 2 and len(li):
            return li[:, 0], li[:, 1]
    return np.zeros(0), np.zeros(0)
