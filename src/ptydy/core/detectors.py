"""Virtual detectors: selections on the diffraction or scan plane and the images they make.

Coordinates are array indices: ``row`` is the first axis of a 2D image (down on screen)
and ``col`` the second (right on screen). Pixel ``(row, col)`` covers
``[row - 0.5, row + 0.5] × [col - 0.5, col + 0.5]`` around its centre.

Two families of calculations:

- :func:`virtual_image`: a detector on the diffraction plane gives one value per scan
  position (bright field, annular dark field, centre of mass, ...).
- :func:`virtual_diffraction`: a selection on the scan plane gives one diffraction
  pattern (a single position, or the sum / mean / maximum over a rectangle).

Both stream the scan in row chunks, so they work on ``numpy.memmap`` data larger than RAM,
and report progress through an optional ``progress(done, total)`` callback.

Centre of mass follows the screen convention of the viewer: ``CoM X`` is the shift along
detector columns (horizontal), ``CoM Y`` along detector rows (vertical), and the complex
``CoM`` image is ``CoM X + 1j * CoM Y``. (py4DSTEM calls the first array axis "x"; this
module does not.)
"""

from __future__ import annotations

import enum
from collections.abc import Callable
from typing import Any

import numpy as np

Progress = Callable[[int, int], None]


class DetectorShape(enum.Enum):
    POINT = "Point"
    RECTANGLE = "Rectangle"
    CIRCLE = "Circle"
    ANNULUS = "Annulus"


class DetectorMode(enum.Enum):
    INTEGRATING = "Integrating"
    MAXIMUM = "Maximum"
    MEAN = "Mean"
    COM = "CoM"
    COM_X = "CoM X"
    COM_Y = "CoM Y"
    ICOM = "iCoM"

    @property
    def is_com(self) -> bool:
        return self in (DetectorMode.COM, DetectorMode.COM_X, DetectorMode.COM_Y,
                        DetectorMode.ICOM)


class DetectorInfo(dict):
    """A detector selection, as a dict so plugins can read it without importing classes.

    Keys:

    - ``shape``: :class:`DetectorShape`
    - ``mode``: :class:`DetectorMode`
    - ``geometry``: ``{"row", "col"}`` for a point; ``{"row0", "row1", "col0", "col1"}``
      (half-open) for a rectangle; ``{"row", "col", "R"}`` for a circle;
      ``{"row", "col", "R_inner", "R_outer"}`` for an annulus. Circles and annuli also
      carry ``"x"`` (= col) and ``"y"`` (= row).
    """

    @property
    def shape(self) -> DetectorShape:
        return self["shape"]

    @property
    def mode(self) -> DetectorMode:
        return self["mode"]

    @property
    def geometry(self) -> dict[str, Any]:
        return self["geometry"]


# ---------------------------------------------------------------------- constructors
def point(row: float, col: float, mode: DetectorMode = DetectorMode.INTEGRATING) -> DetectorInfo:
    return DetectorInfo(shape=DetectorShape.POINT, mode=mode,
                        geometry={"row": int(round(row)), "col": int(round(col))})


def rectangle(row0: float, row1: float, col0: float, col1: float,
              mode: DetectorMode = DetectorMode.INTEGRATING) -> DetectorInfo:
    """Half-open index ranges ``[row0, row1) × [col0, col1)``."""
    return DetectorInfo(shape=DetectorShape.RECTANGLE, mode=mode,
                        geometry={"row0": int(row0), "row1": int(row1),
                                  "col0": int(col0), "col1": int(col1)})


def circle(row: float, col: float, radius: float,
           mode: DetectorMode = DetectorMode.INTEGRATING) -> DetectorInfo:
    return DetectorInfo(shape=DetectorShape.CIRCLE, mode=mode,
                        geometry={"row": float(row), "col": float(col), "R": float(radius),
                                  "y": float(row), "x": float(col)})


def annulus(row: float, col: float, r_inner: float, r_outer: float,
            mode: DetectorMode = DetectorMode.INTEGRATING) -> DetectorInfo:
    r_inner, r_outer = sorted((float(r_inner), float(r_outer)))
    return DetectorInfo(shape=DetectorShape.ANNULUS, mode=mode,
                        geometry={"row": float(row), "col": float(col),
                                  "R_inner": r_inner, "R_outer": r_outer,
                                  "y": float(row), "x": float(col)})


# ---------------------------------------------------------------------- masks
def clip_rectangle(geometry: dict[str, Any], shape: tuple[int, int]) -> tuple[slice, slice]:
    """Row and column slices of a rectangle, clipped to ``shape`` (at least one pixel)."""
    nr, nc = shape
    r0 = int(np.clip(geometry["row0"], 0, nr - 1))
    c0 = int(np.clip(geometry["col0"], 0, nc - 1))
    r1 = int(np.clip(geometry["row1"], r0 + 1, nr))
    c1 = int(np.clip(geometry["col1"], c0 + 1, nc))
    return slice(r0, r1), slice(c0, c1)


def clip_point(geometry: dict[str, Any], shape: tuple[int, int]) -> tuple[int, int]:
    return (int(np.clip(geometry["row"], 0, shape[0] - 1)),
            int(np.clip(geometry["col"], 0, shape[1] - 1)))


def detector_mask(info: DetectorInfo, shape: tuple[int, int]) -> np.ndarray:
    """Boolean mask of the detector on an image of ``shape``.

    A pixel is inside a circle when its centre is within the radius (annulus: between the
    radii, inner edge excluded).
    """
    mask = np.zeros(shape, dtype=bool)
    g = info["geometry"]
    match info["shape"]:
        case DetectorShape.POINT:
            mask[clip_point(g, shape)] = True
        case DetectorShape.RECTANGLE:
            mask[clip_rectangle(g, shape)] = True
        case DetectorShape.CIRCLE | DetectorShape.ANNULUS:
            rr, cc = np.ogrid[: shape[0], : shape[1]]
            d2 = (rr - g["row"]) ** 2 + (cc - g["col"]) ** 2
            if info["shape"] is DetectorShape.CIRCLE:
                mask = d2 <= g["R"] ** 2
            else:
                mask = (d2 > g["R_inner"] ** 2) & (d2 <= g["R_outer"] ** 2)
        case _:
            raise ValueError(f"Unknown detector shape {info['shape']!r}")
    return mask


def describe(info: DetectorInfo) -> str:
    """One-line description, e.g. for the status bar."""
    g = info["geometry"]
    match info["shape"]:
        case DetectorShape.POINT:
            where = f"point [y, x] = [{g['row']}, {g['col']}]"
        case DetectorShape.RECTANGLE:
            where = f"y {g['row0']}:{g['row1']}, x {g['col0']}:{g['col1']}"
        case DetectorShape.CIRCLE:
            where = f"circle at [y, x] = [{g['row']:.1f}, {g['col']:.1f}], R {g['R']:.1f}"
        case DetectorShape.ANNULUS:
            where = (f"annulus at [y, x] = [{g['row']:.1f}, {g['col']:.1f}], "
                     f"R {g['R_inner']:.1f}–{g['R_outer']:.1f}")
        case _:
            where = "?"
    return f"{info['mode'].value}, {where}"


# ---------------------------------------------------------------------- virtual images
def _chunk_rows(n_rows: int, row_bytes: int, target_bytes: int = 64 * 2**20) -> int:
    return int(max(1, min(n_rows, target_bytes // max(row_bytes, 1))))


def virtual_image(data: np.ndarray, info: DetectorInfo, progress: Progress | None = None,
                  qr_rotation: float = 0.0, qr_flip: bool = False) -> np.ndarray:
    """Image made by a detector on the diffraction plane.

    Returns a real ``(scan_rows, scan_cols)`` float64 image, or a complex one for
    :attr:`DetectorMode.COM`. ``qr_rotation`` (rad) and ``qr_flip`` rotate the centre of
    mass into the scan frame before iCoM integration; they do not affect other modes.
    """
    mode: DetectorMode = info["mode"]
    if mode is DetectorMode.MEAN:  # a scan-plane response only (virtual_diffraction)
        raise ValueError("Virtual images do not take the Mean response")
    det_shape = data.shape[2:]
    g = info["geometry"]

    if info["shape"] is DetectorShape.POINT:
        r, c = clip_point(g, det_shape)
        return np.asarray(data[:, :, r, c], dtype=np.float64)

    if info["shape"] is DetectorShape.RECTANGLE and not mode.is_com:
        rs, cs = clip_rectangle(g, det_shape)
        if mode is DetectorMode.INTEGRATING:
            return _map_rows(data, lambda b: b[:, :, rs, cs].sum(axis=(2, 3), dtype=np.float64),
                             progress)
        return _map_rows(data, lambda b: b[:, :, rs, cs].max(axis=(2, 3)).astype(np.float64),
                         progress)

    mask = detector_mask(info, det_shape)
    if not mask.any():
        return np.zeros(data.shape[:2])

    if mode is DetectorMode.MAXIMUM:
        rows = np.flatnonzero(mask.any(axis=1))
        cols = np.flatnonzero(mask.any(axis=0))
        rs, cs = slice(rows[0], rows[-1] + 1), slice(cols[0], cols[-1] + 1)
        sub = mask[rs, cs]

        def block_max(b):
            v = np.asarray(b[:, :, rs, cs])
            if v.dtype.kind != "f":  # integers cannot hold -inf
                v = v.astype(np.float64)
            return np.where(sub, v, -np.inf).max(axis=(2, 3)).astype(np.float64)

        return _map_rows(data, block_max, progress)

    if mode is DetectorMode.INTEGRATING:
        weights = mask.astype(np.float64).reshape(-1, 1)
        return _map_rows(data, lambda b: _project(b, weights)[..., 0], progress)

    # centre of mass: total, row-weighted and column-weighted sums in one pass
    rr, cc = np.indices(det_shape, dtype=np.float64)
    weights = np.stack([mask, mask * rr, mask * cc], axis=-1).reshape(-1, 3)
    sums = _map_rows(data, lambda b: _project(b, weights), progress)
    total = sums[..., 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        com_y = np.where(total != 0, sums[..., 1] / total, np.nan)
        com_x = np.where(total != 0, sums[..., 2] / total, np.nan)
    com_y -= np.nanmean(com_y)
    com_x -= np.nanmean(com_x)
    com_y = np.nan_to_num(com_y)
    com_x = np.nan_to_num(com_x)

    match mode:
        case DetectorMode.COM:
            return com_x + 1j * com_y
        case DetectorMode.COM_X:
            return com_x
        case DetectorMode.COM_Y:
            return com_y
        case DetectorMode.ICOM:
            gx, gy = rotate_com(com_x, com_y, qr_rotation, qr_flip)
            return integrate_gradient(gx, gy)
    raise ValueError(f"Unsupported detector mode {mode!r}")


def _project(block: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """``block[i, j, :, :] · weights[:, k]`` for a chunk of scan rows."""
    n, m = block.shape[:2]
    flat = np.asarray(block).reshape(n * m, -1)
    return (flat @ weights.astype(flat.dtype if flat.dtype.kind == "f" else np.float64,
                                  copy=False)).reshape(n, m, -1).astype(np.float64)


def _map_rows(data: np.ndarray, fn: Callable[[np.ndarray], np.ndarray],
              progress: Progress | None) -> np.ndarray:
    n_rows = data.shape[0]
    step = _chunk_rows(n_rows, int(np.prod(data.shape[1:])) * data.dtype.itemsize)
    parts = []
    for r0 in range(0, n_rows, step):
        parts.append(fn(data[r0 : r0 + step]))
        if progress is not None:
            progress(min(r0 + step, n_rows), n_rows)
    return np.concatenate(parts, axis=0)


def rotate_com(com_x: np.ndarray, com_y: np.ndarray, rotation: float = 0.0,
               flip: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Centre-of-mass vectors from the detector frame into the scan frame.

    ``flip`` transposes the detector (swaps x and y) first; ``rotation`` (rad) then applies
    the standard rotation matrix in ``(x = col, y = row)`` coordinates. Because rows point
    down on screen, a positive angle turns the vectors *clockwise* as displayed
    (``+x`` goes to ``+y``, i.e. right to down).

    Whether this matches py4DSTEM's ``QR_rotation`` sign has not been checked against
    py4DSTEM itself; iCoM only needs the rotation that makes the field curl-free.
    """
    if flip:
        com_x, com_y = com_y, com_x
    if rotation:
        c, s = np.cos(rotation), np.sin(rotation)
        com_x, com_y = c * com_x - s * com_y, s * com_x + c * com_y
    return com_x, com_y


def integrate_gradient(gx: np.ndarray, gy: np.ndarray) -> np.ndarray:
    """Least-squares potential ``φ`` with ``∇φ ≈ (gx, gy)`` by Fourier integration.

    ``gx`` is the derivative along columns and ``gy`` along rows, in units of φ per scan
    pixel. The mean of φ is set to zero. The result is periodic: edges with a large net
    gradient wrap around, as with any FFT integration.
    """
    ny, nx = gx.shape
    ky = np.fft.fftfreq(ny)[:, None]
    kx = np.fft.fftfreq(nx)[None, :]
    k2 = kx**2 + ky**2
    k2[0, 0] = 1.0
    phi_k = (kx * np.fft.fft2(gx) + ky * np.fft.fft2(gy)) / (2j * np.pi * k2)
    phi_k[0, 0] = 0.0
    return np.real(np.fft.ifft2(phi_k))


# ---------------------------------------------------------------------- virtual diffraction
def virtual_diffraction(data: np.ndarray, info: DetectorInfo) -> np.ndarray:
    """Diffraction pattern from a selection on the scan plane (point or rectangle).

    Rectangles use ``info["mode"]``: :attr:`DetectorMode.INTEGRATING` sums the patterns,
    :attr:`DetectorMode.MEAN` averages them (the sum over the number of positions in the
    rectangle) and :attr:`DetectorMode.MAXIMUM` takes their pixel-wise maximum.
    """
    scan_shape = data.shape[:2]
    g = info["geometry"]
    if info["shape"] is DetectorShape.POINT:
        r, c = clip_point(g, scan_shape)
        return np.asarray(data[r, c], dtype=np.float64)
    if info["shape"] is DetectorShape.RECTANGLE:
        rs, cs = clip_rectangle(g, scan_shape)
        block = data[rs, cs]  # no float64 copy: a whole-scan rectangle would double the data
        if info["mode"] is DetectorMode.MAXIMUM:
            return np.asarray(block.max(axis=(0, 1)), dtype=np.float64)
        total = block.sum(axis=(0, 1), dtype=np.float64)
        if info["mode"] is DetectorMode.MEAN:
            total /= max(block.shape[0] * block.shape[1], 1)
        return total
    raise ValueError(f"Scan-plane selections are points or rectangles, not {info['shape']}")
