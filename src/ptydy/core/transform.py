"""Dataset transforms: crop / slice / sub-sample / bin, flips and transposes, axis permutation.

A :class:`Transform` describes everything in terms of the dataset as it is now (axes
``(scan_row, scan_col, det_row, det_col)``) and is applied in a fixed order:

1. per axis: ``start:stop:step`` (crop, slice, sub-sample), then ``bin`` (sum of ``bin``
   neighbours; a remainder that does not fill a bin is dropped);
2. per space (scan, detector): flip rows (up/down), flip columns (left/right), transpose;
3. the axis permutation (``np.transpose(data, permutation)``).

Steps 1–3 without binning are numpy views; :func:`apply_to_array` copies only the result,
in blocks along its first axis (a memory-mapped source is read only where it is needed).

The calibration follows (:func:`transform_calibration`): pixel sizes scale with
``step × bin`` when both axes of a space change by the same factor, and the detector
orientation (``QR_rotation``, ``QR_flip``) is carried through flips and transposes
exactly, in the convention of :func:`ptydy.core.detectors.rotate_com`
(``v_scan = R(rotation) · F · v_det`` in ``(x = col, y = row)``, ``F`` the transpose when
``QR_flip``).
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field, replace

import numpy as np

from .datacube import Calibration, DataCube, Progress

AXIS_NAMES = ("scan rows", "scan columns", "detector rows", "detector columns")
IDENTITY = (0, 1, 2, 3)
_T = np.array([[0.0, 1.0], [1.0, 0.0]])
"""Transpose (swap x and y)."""


# ---------------------------------------------------------------------- slice text
def parse_slice(text: str, n: int) -> tuple[int, int, int]:
    """``"2:8"``, ``"::2"``, ``"5"`` (one index), ``":"`` ... on an axis of length ``n``,
    as ``(start, stop, step)`` within ``[0, n]``."""
    text = text.strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1].strip()
    if text in ("", ":"):
        return 0, n, 1
    try:
        if ":" not in text:
            i = int(text)
            if not -n <= i < n:
                raise ValueError(f"index {i} is outside 0…{n - 1}")
            i %= n
            return i, i + 1, 1
        parts = text.split(":")
        if len(parts) > 3:
            raise ValueError
        values = [None if p.strip() == "" else int(p) for p in parts] + [None] * (3 - len(parts))
    except ValueError as e:
        raise ValueError(f"not a slice: {text!r} {e}".strip()) from None
    if values[2] is not None and values[2] <= 0:
        raise ValueError("the step must be positive")
    start, stop, step = slice(*values).indices(n)
    if stop <= start:
        raise ValueError(f"{text!r} selects nothing")
    return start, stop, step


def slice_text(start: int, stop: int, step: int, n: int) -> str:
    """The shortest text for ``start:stop:step`` on an axis of length ``n``."""
    if len(range(start, min(stop, n), step)) == 1:
        return str(start)
    s = "" if start == 0 else str(start)
    e = "" if stop >= n else str(stop)
    st = "" if step == 1 else f":{step}"
    return f"{s}:{e}{st}" if (s or e or st) else ":"


# ---------------------------------------------------------------------- description
@dataclass(frozen=True)
class AxisCrop:
    """``start:stop:step`` then ``bin`` on one axis (``stop=None``: to the end)."""

    start: int = 0
    stop: int | None = None
    step: int = 1
    bin: int = 1

    def resolved(self, n: int) -> tuple[int, int, int]:
        """``(start, stop, step)`` within ``[0, n]``, ``stop`` trimmed so that the number
        of samples is a multiple of ``bin``."""
        start, stop, step = slice(self.start, self.stop, self.step).indices(n)
        count = len(range(start, stop, step))
        usable = count - count % max(self.bin, 1)
        return start, start + usable * step if usable else start, step

    def length(self, n: int) -> int:
        start, stop, step = self.resolved(n)
        return len(range(start, stop, step)) // max(self.bin, 1)

    def is_identity(self, n: int) -> bool:
        return self.resolved(n) == (0, n, 1) and self.bin == 1


@dataclass(frozen=True)
class Flips:
    """Flips and transpose of one space (scan or detector), applied in that order."""

    ud: bool = False
    """Reverse the rows (up/down)."""
    lr: bool = False
    """Reverse the columns (left/right)."""
    transpose: bool = False

    def any(self) -> bool:
        return self.ud or self.lr or self.transpose

    def matrix(self) -> np.ndarray:
        """What the flips do to a vector ``(x = col, y = row)`` in this space."""
        m = np.eye(2)
        if self.ud:
            m = np.diag([1.0, -1.0]) @ m
        if self.lr:
            m = np.diag([-1.0, 1.0]) @ m
        if self.transpose:
            m = _T @ m
        return m

    def text(self) -> str:
        return ", ".join(n for n, on in (("flip ↕", self.ud), ("flip ↔", self.lr),
                                         ("transpose", self.transpose)) if on)


def _default_crop() -> tuple[AxisCrop, ...]:
    return (AxisCrop(),) * 4


@dataclass(frozen=True)
class Transform:
    crop: tuple[AxisCrop, AxisCrop, AxisCrop, AxisCrop] = field(default_factory=_default_crop)
    scan: Flips = Flips()
    det: Flips = Flips()
    permutation: tuple[int, int, int, int] = IDENTITY

    # ------------------------------------------------------------------ checks
    def validate(self, shape) -> None:
        if sorted(self.permutation) != [0, 1, 2, 3]:
            raise ValueError(f"{tuple(self.permutation)} is not an order of the axes 0–3")
        for name, crop, n in zip(AXIS_NAMES, self.crop, shape, strict=True):
            if crop.step < 1 or crop.bin < 1:
                raise ValueError(f"{name}: the step and bin must be at least 1")
            start, stop, step = slice(crop.start, crop.stop, crop.step).indices(n)
            count = len(range(start, stop, step))
            if count == 0:
                raise ValueError(f"{name}: the range selects nothing")
            if crop.bin > count:
                raise ValueError(f"{name}: bin {crop.bin} is more than the {count} "
                                 "samples selected")

    def is_identity(self, shape=None) -> bool:
        if shape is None:
            crops = all(c == AxisCrop() for c in self.crop)
        else:
            crops = all(c.is_identity(n) for c, n in zip(self.crop, shape, strict=True))
        return (crops and not self.scan.any() and not self.det.any()
                and tuple(self.permutation) == IDENTITY)

    def output_shape(self, shape) -> tuple[int, int, int, int]:
        self.validate(shape)
        lengths = [c.length(n) for c, n in zip(self.crop, shape, strict=True)]
        if self.scan.transpose:
            lengths[0], lengths[1] = lengths[1], lengths[0]
        if self.det.transpose:
            lengths[2], lengths[3] = lengths[3], lengths[2]
        return tuple(lengths[p] for p in self.permutation)  # type: ignore[return-value]

    def describe(self, shape) -> str:
        parts = []
        for name, crop, n in zip(AXIS_NAMES, self.crop, shape, strict=True):
            start, stop, step = slice(crop.start, crop.stop, crop.step).indices(n)
            bits = []
            if (start, stop, step) != (0, n, 1):
                bits.append(slice_text(start, stop, step, n))
            if crop.bin > 1:
                bits.append(f"bin {crop.bin}")
            if bits:
                parts.append(f"{name} {' '.join(bits)}")
        for name, flips in (("scan", self.scan), ("detector", self.det)):
            if flips.any():
                parts.append(f"{name} {flips.text()}")
        if tuple(self.permutation) != IDENTITY:
            parts.append(f"axes → {tuple(self.permutation)}")
        return "; ".join(parts) or "no change"

    # ------------------------------------------------------------------ records
    def to_dict(self) -> dict:
        return {"crop": [[c.start, c.stop, c.step, c.bin] for c in self.crop],
                "scan": [self.scan.ud, self.scan.lr, self.scan.transpose],
                "det": [self.det.ud, self.det.lr, self.det.transpose],
                "permutation": list(self.permutation)}

    @classmethod
    def from_dict(cls, d: dict) -> Transform:
        return cls(crop=tuple(AxisCrop(*c) for c in d["crop"]),  # type: ignore[arg-type]
                   scan=Flips(*d["scan"]), det=Flips(*d["det"]),
                   permutation=tuple(d["permutation"]))  # type: ignore[arg-type]


# ---------------------------------------------------------------------- array
def lazy_view(data: np.ndarray, t: Transform) -> tuple[np.ndarray, tuple[int, ...]]:
    """Steps 1–3 without binning, as a view of ``data``; the bin factors along the
    view's axes (the view's lengths are multiples of them)."""
    t.validate(data.shape)
    view = data[tuple(slice(*c.resolved(n))
                      for c, n in zip(t.crop, data.shape, strict=True))]
    bins = [c.bin for c in t.crop]
    for flips, (a, b) in ((t.scan, (0, 1)), (t.det, (2, 3))):
        index = [slice(None)] * 4
        if flips.ud:
            index[a] = slice(None, None, -1)
        if flips.lr:
            index[b] = slice(None, None, -1)
        view = view[tuple(index)]
        if flips.transpose:
            view = view.swapaxes(a, b)
            bins[a], bins[b] = bins[b], bins[a]
    p = tuple(t.permutation)
    return np.transpose(view, p), tuple(bins[i] for i in p)


def result_dtype(dtype, t: Transform) -> np.dtype:
    """The type of the transformed data: binned integers widen to (at least) 32 bits."""
    return _binned_dtype(np.dtype(dtype), any(c.bin > 1 for c in t.crop))


def _binned_dtype(dtype: np.dtype, binned: bool) -> np.dtype:
    if not binned:
        return dtype
    if dtype.kind in "ub":
        return np.promote_types(dtype, np.uint32)
    if dtype.kind == "i":
        return np.promote_types(dtype, np.int32)
    return dtype


def _bin(block: np.ndarray, bins: tuple[int, ...], dtype: np.dtype) -> np.ndarray:
    """Sum of ``bins`` neighbours along each axis (the lengths are multiples of them):
    one strided slice added per neighbour, 2.8× faster than a reshape-sum for 2 × 2."""
    for axis, b in enumerate(bins):
        if b == 1:
            continue
        lead = (slice(None),) * axis
        acc = block[(*lead, slice(0, None, b))].astype(dtype, copy=True)
        for j in range(1, b):
            acc += block[(*lead, slice(j, None, b))]
        block = acc
    return block


TILE_STRIDE = 4096
"""Bytes: when the result's last axis steps further than this through the source (scan
and detector swapped), the copy goes in 4D tiles instead of rows (3.9× faster on a
128⁴ float32 dataset, see tools/bench_transform.py)."""
TILE = (32, 16)
"""Tile length along axes that are near (≤ ``TILE_STRIDE``) / far in the source."""


def apply_to_array(data: np.ndarray, t: Transform, progress: Progress | None = None,
                   chunk_bytes: int = 64 * 2**20) -> np.ndarray:
    """The transformed data as a new C-contiguous in-memory array (never a view)."""
    view, bins = lazy_view(data, t)
    out_shape = tuple(n // b for n, b in zip(view.shape, bins, strict=True))
    dtype = _binned_dtype(data.dtype, any(b > 1 for b in bins))
    out = np.empty(out_shape, dtype)
    if abs(view.strides[-1]) * bins[-1] > TILE_STRIDE:
        _copy_tiles(view, bins, out, progress)
        return out
    in_row = int(np.prod(view.shape[1:])) * data.dtype.itemsize * bins[0]
    out_row = int(np.prod(out_shape[1:])) * dtype.itemsize
    rows = max(1, chunk_bytes // max(in_row, out_row, 1))
    n = out_shape[0]
    for a in range(0, n, rows):
        b = min(a + rows, n)
        out[a:b] = _bin(np.asarray(view[a * bins[0] : b * bins[0]]), bins, dtype)
        if progress is not None:
            progress(b, n)
    return out


def _copy_tiles(view: np.ndarray, bins: tuple[int, ...], out: np.ndarray,
                progress: Progress | None) -> None:
    near, far = TILE
    tiles = [near if abs(s) * b <= TILE_STRIDE else far
             for s, b in zip(view.strides, bins, strict=True)]
    starts = [range(0, n, tl) for n, tl in zip(out.shape, tiles, strict=True)]
    total = int(np.prod([len(r) for r in starts]))
    for i, corner in enumerate(itertools.product(*starts), 1):
        o = tuple(slice(c, c + tl) for c, tl in zip(corner, tiles, strict=True))
        v = tuple(slice(sl.start * b, min(sl.stop, n) * b)
                  for sl, b, n in zip(o, bins, out.shape, strict=True))
        out[o] = _bin(np.asarray(view[v]), bins, out.dtype)
        if progress is not None and (i % 64 == 0 or i == total):
            progress(i, total)


# ---------------------------------------------------------------------- calibration
def _rotation(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, -s], [s, c]])


def orientation_matrix(rotation: float, flip: bool) -> np.ndarray:
    """Detector-to-scan vector map of ``QR_rotation`` / ``QR_flip`` (see module doc)."""
    return _rotation(rotation) @ (_T if flip else np.eye(2))


def orientation_of(m: np.ndarray) -> tuple[float, bool]:
    """``(rotation, flip)`` with ``orientation_matrix(rotation, flip) == m`` (``m``
    orthogonal); the rotation in ``(-π, π]``."""
    flip = bool(np.linalg.det(m) < 0)
    r = m @ _T if flip else m
    theta = math.atan2(r[1, 0], r[0, 0])
    if theta <= -math.pi:
        theta += 2 * math.pi
    return theta, flip


def _carry_origin(origin: tuple[float, float], t: Transform, shape) -> tuple[float, float]:
    """Where detector pixel ``origin`` (continuous ``(row, col)``) lands after ``t`` on a
    dataset of ``shape`` (detector axes kept as detector axes)."""
    out, lengths = [], []
    for o, crop, n in zip(origin, t.crop[2:], shape[2:], strict=True):
        start, _, step = crop.resolved(n)
        b = max(crop.bin, 1)
        # output pixel j sums samples start + step (j b + i), i < b: centred half a bin in
        out.append(((o - start) / step - (b - 1) / 2) / b)
        lengths.append(crop.length(n))
    (r, c), (nr, nc) = out, lengths
    if t.det.ud:
        r = nr - 1 - r
    if t.det.lr:
        c = nc - 1 - c
    if t.det.transpose:
        r, c = c, r
    if tuple(t.permutation)[2] == 3:  # the permutation swaps the detector axes
        r, c = c, r
    return r, c


def transform_calibration(cal: Calibration, t: Transform,
                          shape=None) -> tuple[Calibration, list[str]]:
    """The calibration of the transformed data and notes on what could not be carried.

    ``shape``: the dataset's, which carrying the diffraction centre (``Q_origin``) through
    a crop, bin or flip of the detector needs; without it such a centre is dropped."""
    new = cal.copy()
    notes: list[str] = []
    origin = cal.get_Q_origin()
    if origin is not None:
        p = tuple(t.permutation)
        det_same = (all(c == AxisCrop() for c in t.crop[2:]) and not t.det.any()
                    and p[2:] == (2, 3))
        if det_same and set(p[:2]) == {0, 1}:
            pass
        elif shape is not None and set(p[:2]) == {0, 1}:
            new.set_Q_origin(*_carry_origin(origin, t, shape))
        else:
            new.set_Q_origin(None)
            notes.append("The diffraction centre (k = 0) could not be carried: it is the "
                         "detector centre again; set it in Calibration.")
    state = {"R": cal.r_is_calibrated(), "Q": cal.q_is_calibrated()}
    """Rescaled or swapped sizes are not a new calibration: the flags are set back below."""
    f = [c.step * c.bin for c in t.crop]
    for space, (a, b), getter, setter in (
            ("scan", (0, 1), new.get_R_pixel_size, new.set_R_pixel_size),
            ("detector", (2, 3), new.get_Q_pixel_size, new.set_Q_pixel_size)):
        if f[a] == f[b]:
            if f[a] != 1:
                setter(getter() * f[a])
        else:
            notes.append(f"The {space} pixels are no longer square (rows ×{f[a]}, columns "
                         f"×{f[b]}): the {space} pixel size was left as it was; set it in "
                         "Calibration.")

    m = (t.scan.matrix() @ orientation_matrix(cal.get_QR_rotation(), cal.get_QR_flip())
         @ t.det.matrix().T)
    p = tuple(t.permutation)
    if set(p[:2]) == {0, 1}:  # each space stays itself, maybe transposed
        s = _T if p[0] == 1 else np.eye(2)
        d = _T if p[2] == 3 else np.eye(2)
        m = s @ m @ d.T
    elif set(p[:2]) == {2, 3}:  # scan and detector swap
        a = _T if p[0] == 3 else np.eye(2)
        b = _T if p[2] == 1 else np.eye(2)
        m = a @ m.T @ b.T
        r = (new.get_R_pixel_size(), new.get_R_pixel_units())
        new.set_R_pixel_size(new.get_Q_pixel_size())
        new.set_R_pixel_units(new.get_Q_pixel_units())
        new.set_Q_pixel_size(r[0])
        new.set_Q_pixel_units(r[1])
        state = {"R": state["Q"], "Q": state["R"]}
        notes.append("Scan and detector axes were swapped, and so were their pixel sizes.")
    else:
        notes.append(f"The axis order {p} mixes scan and detector axes: the calibration was "
                     "left as it was; check it in Calibration.")
        _set_state(new, state)
        return new, notes
    rotation, flip = orientation_of(m)
    new.set_QR_rotation(rotation)
    new.set_QR_flip(flip)
    _set_state(new, state)
    return new, notes


def _set_state(cal: Calibration, state: dict[str, bool]) -> None:
    for space, calibrated in state.items():
        cal[f"{space}_calibrated"] = calibrated


# ---------------------------------------------------------------------- datacube
def apply(dc: DataCube, t: Transform, progress: Progress | None = None) -> DataCube:
    """A new :class:`DataCube` with the transformed data (``dc`` is not changed)."""
    data = apply_to_array(dc.data, t, progress)
    cal, notes = transform_calibration(dc.calibration, t, dc.shape)
    metadata = dict(dc.metadata)
    metadata["transforms"] = list(dc.metadata.get("transforms", [])) + [t.to_dict()]
    out = replace(dc, data=data, calibration=cal, metadata=metadata,
                  notes=list(dc.notes) + [f"Transformed: {t.describe(dc.shape)}"] + notes)
    return out
