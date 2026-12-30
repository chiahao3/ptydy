"""Display helpers for 2D images: intensity scaling, autoscale levels, FFTs and complex colour."""

from __future__ import annotations

import enum
from concurrent.futures import ThreadPoolExecutor

import numpy as np

LOG_DECADES = 6
"""Log scaling clips at this many decades below the maximum (the log of zero or negative
counts is undefined; an absolute floor flattened images of small values)."""


class Scaling(enum.Enum):
    LINEAR = "Linear"
    LOG = "Log"
    SQRT = "Square root"


def log_floor(image: np.ndarray) -> float:
    """The smallest value Log scaling keeps: :data:`LOG_DECADES` below the largest finite
    value (1 when nothing is positive)."""
    a = np.asarray(image)
    finite = a[np.isfinite(a)]
    peak = float(finite.max()) if finite.size else 0.0
    return peak * 10.0 ** -LOG_DECADES if peak > 0 else 1.0


def scale(image: np.ndarray, mode: Scaling, floor: float | None = None) -> np.ndarray:
    """Intensity scaling applied before display (never to the data itself). Log clips at
    ``floor`` (default :func:`log_floor` of the image; a stack passes its own)."""
    image = np.asarray(image, dtype=np.float64)
    match mode:
        case Scaling.LINEAR:
            return image
        case Scaling.LOG:
            return np.log10(np.maximum(image, log_floor(image) if floor is None else floor))
        case Scaling.SQRT:
            return np.sqrt(np.maximum(image, 0.0))
    raise ValueError(f"Unknown scaling {mode!r}")


def percentile_levels(image: np.ndarray, low: float = 0.1,
                      high: float = 99.9) -> tuple[float, float]:
    """Display levels at the given percentiles of the finite values (never equal)."""
    finite = _finite(np.asarray(image))
    if finite.size == 0:
        return 0.0, 1.0
    lo, hi = (float(v) for v in _percentiles(finite, (low, high)))
    if hi <= lo:
        hi = lo + (abs(lo) * 1e-6 or 1.0)
    return lo, hi


LARGE = 4_000_000
"""Values from which :func:`_percentiles` brackets the percentiles first."""


def _percentiles(a: np.ndarray, q: tuple[float, float]) -> list[float]:
    """``np.percentile(a, q)`` of finite values. Of a large array (a slice stack) only the
    values near each percentile are sorted, between two bounds taken from a sample: the
    same result, several times faster."""
    a = a.ravel()
    if a.size < LARGE:
        return list(np.percentile(a, q))
    sample = np.sort(a[:: a.size // 100_000])
    parts = np.array_split(a, 4)

    def bracket(lo, hi) -> tuple[np.ndarray, int]:
        """The values from ``lo`` to ``hi``, sorted, and how many are below ``lo``."""
        found = pool.map(lambda x: (x[(x >= lo) & (x <= hi)], np.count_nonzero(x < lo)), parts)
        near, below = zip(*found, strict=True)
        return np.sort(np.concatenate(near)), int(sum(below))

    pool = ThreadPoolExecutor(len(parts))  # numpy lets them run side by side
    out = []
    for p in q:
        at = p / 100 * (a.size - 1)
        k = int(at)
        i = p / 100 * (sample.size - 1)
        lo = sample[int(i - 0.005 * sample.size)] if i > 0.005 * sample.size else -np.inf
        up = int(i + 0.005 * sample.size) + 1
        hi = sample[up] if up < sample.size else np.inf
        near, below = bracket(lo, hi)
        k -= below
        if not (0 <= k and k + 1 < near.size or k == near.size - 1 and hi == np.inf):
            out.append(float(np.percentile(a, p)))  # an unlucky sample
            continue
        x, y = float(near[k]), float(near[min(k + 1, near.size - 1)])
        out.append(x + (y - x) * (at - int(at)))
    pool.shutdown()
    return out


def _finite(a: np.ndarray) -> np.ndarray:
    """The finite values of ``a`` (``a`` itself when all are: no copy)."""
    ok = np.isfinite(a)
    return a if ok.all() else a[ok]


def hann2d(shape: tuple[int, int]) -> np.ndarray:
    return np.hanning(shape[0])[:, None] * np.hanning(shape[1])[None, :]


def image_fft(image: np.ndarray, complex_output: bool = False) -> np.ndarray:
    """Windowed (Hann) FFT of a real-space image, zero frequency in the centre.

    Returns ``sqrt(|F|)`` for display, or the complex transform with
    ``complex_output=True``. Complex input images use their magnitude; pixels without
    data (NaN, e.g. outside a stitched image's support) count as the mean.

    The windowed image is zero-padded to a square of its longer side ``N`` first, so the
    result is ``N × N`` with one k step, ``1 / (N dx)``, on both axes: the k steps of a
    non-square image differ (``1 / (Ny dx)`` and ``1 / (Nx dx)``), and drawn with square
    pixels its FFT would be stretched. The window already takes the edges to zero, so the
    padding adds no edge.
    """
    img = np.asarray(image)
    img = np.abs(img) if np.iscomplexobj(img) else img.astype(np.float64)
    finite = np.isfinite(img)
    mean = img[finite].mean() if finite.any() else 0.0
    windowed = _square((np.where(finite, img, mean) - mean) * hann2d(img.shape))
    if complex_output:
        return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(windowed)))
    return np.sqrt(np.abs(np.fft.fftshift(np.fft.fft2(windowed))))


def ewpc(pattern: np.ndarray) -> np.ndarray:
    """Exit-wave power cepstrum of a diffraction pattern: ``|FFT(log DP)|``.

    Padfield et al., Ultramicroscopy 218, 112994 (2020). Values below the 0.1th percentile
    of the positive counts are clipped before the log. A non-square pattern (a cropped
    detector) is padded to a square with the mean of its log, as :func:`image_fft` pads,
    so the cepstrum has one step on both axes.
    """
    dp = np.maximum(np.asarray(pattern, dtype=np.float64), 0.0)
    positive = dp[dp > 0]
    floor = max(1e-10, float(np.percentile(positive, 0.1))) if positive.size else 1e-10
    log_dp = np.log(np.maximum(dp, floor))
    return np.abs(np.fft.fftshift(np.fft.fft2(_square(log_dp, fill=float(log_dp.mean())))))


def _square(a: np.ndarray, fill: float = 0.0) -> np.ndarray:
    """``a`` centred in a square of its longer side, the rest ``fill``: the FFT of the
    result has one step, ``1 / (N d)``, on both axes."""
    n = max(a.shape)
    if a.shape == (n, n):
        return a
    (ny, nx), out = a.shape, np.full((n, n), fill, dtype=a.dtype)
    out[(n - ny) // 2:(n - ny) // 2 + ny, (n - nx) // 2:(n - nx) // 2 + nx] = a
    return out


def complex_to_rgb(z: np.ndarray, low: float = 1.0, high: float = 99.0,
                   levels: tuple[float, float] | None = None) -> np.ndarray:
    """Colour image of a complex array: hue = phase, brightness = magnitude.

    Magnitudes are scaled between their ``low`` and ``high`` percentiles, or between
    ``levels`` (e.g. one range for a whole stack). Returns ``(..., 3)`` float RGB in
    ``[0, 1]``.
    """
    z = np.asarray(z)
    mag = np.abs(z)
    lo, hi = levels if levels is not None else percentile_levels(mag, low, high)
    hi = hi if hi > lo else lo + 1.0
    v = np.clip((mag - lo) / (hi - lo), 0.0, 1.0)
    h = (np.angle(z) + np.pi) / (2 * np.pi)  # 0..1
    return _hsv_to_rgb(h, np.ones_like(v), v)


def _hsv_to_rgb(h: np.ndarray, s: np.ndarray, v: np.ndarray) -> np.ndarray:
    i = np.floor(h * 6.0).astype(int) % 6
    f = h * 6.0 - np.floor(h * 6.0)
    p, q, t = v * (1 - s), v * (1 - f * s), v * (1 - (1 - f) * s)
    choices = [
        (v, t, p), (q, v, p), (p, v, t), (p, q, v), (t, p, v), (v, p, q),
    ]
    rgb = np.zeros(h.shape + (3,))
    for k, (r, g, b) in enumerate(choices):
        sel = i == k
        rgb[sel, 0], rgb[sel, 1], rgb[sel, 2] = r[sel], g[sel], b[sel]
    return rgb


def image_stats(image: np.ndarray) -> dict[str, float]:
    """Min, max, mean, sum and standard deviation of the finite values."""
    a = np.asarray(image)
    a = np.abs(a) if np.iscomplexobj(a) else a
    finite = _finite(a)
    if finite.size == 0:
        return {k: float("nan") for k in ("min", "max", "mean", "sum", "std")}
    return {"min": float(finite.min()), "max": float(finite.max()),
            "mean": float(finite.mean()), "sum": float(finite.sum()),
            "std": float(finite.std())}


def fill_mask(image: np.ndarray, rim: int = 2, min_fraction: float = 0.002) -> np.ndarray | None:
    """Pixels that hold data, or ``None`` when the image has no fill region.

    Images rotated or padded after reconstruction (e.g. fast-acbf's detector-frame
    output) carry a constant fill (exact zeros) connected to the image border, and a rim
    of values interpolated between fill and data. Both would dominate percentile display
    levels. Returns ``False`` on that border-connected zero region grown by ``rim``
    pixels, ``True`` elsewhere. Zeros inside the image (e.g. counts of a counting
    detector) are kept; a fill smaller than ``min_fraction`` of the image is ignored.
    """
    a = np.asarray(image)
    if a.ndim != 2 or a.size == 0:
        return None
    zero = a == 0
    if zero.sum() < min_fraction * a.size:
        return None
    from scipy import ndimage  # half a second the first time, and few images get here

    labels, n = ndimage.label(zero)
    if n == 0:
        return None
    on_border = np.zeros(n + 1, dtype=bool)
    for edge in (labels[0], labels[-1], labels[:, 0], labels[:, -1]):
        on_border[edge] = True
    on_border[0] = False
    fill = on_border[labels]
    if fill.sum() < min_fraction * a.size:
        return None
    for _ in range(rim):  # grown by one pixel up, down, left and right
        grown = fill.copy()
        grown[1:] |= fill[:-1]
        grown[:-1] |= fill[1:]
        grown[:, 1:] |= fill[:, :-1]
        grown[:, :-1] |= fill[:, 1:]
        fill = grown
    valid = ~fill
    return valid if valid.any() else None


def stack_levels(stack: np.ndarray, low: float = 0.5, high: float = 99.5,
                 scaling: Scaling = Scaling.LINEAR,
                 max_zero_fraction: float = 0.1) -> tuple[float, float]:
    """One display range for every slice of a stack (in ``scaling`` units): the
    ``low`` / ``high`` percentiles of the data pixels of all slices together
    (:func:`fill_mask`, found on each unscaled slice), so no slice is clipped more than
    the percentiles say.

    Slices whose data pixels are more than ``max_zero_fraction`` exact zeros are left
    out (e.g. a tcBF slice at C10 ≈ 0 with zero-insert upscaling, where no shifts fill
    the inserted pixels), unless every slice is like that.

    The stack must be real (for a complex stack take the percentiles of its magnitude).
    """
    if np.iscomplexobj(stack):
        raise TypeError("stack_levels needs a real stack; pass np.abs(stack) for a "
                        "magnitude range")
    stack = np.asarray(stack)
    floor = log_floor(stack) if scaling is Scaling.LOG else None  # one for every slice

    def data(s: np.ndarray) -> tuple[bool, np.ndarray]:
        valid = fill_mask(s)
        raw = s if valid is None else s[valid]
        values = (raw if scaling is Scaling.LINEAR else scale(raw, scaling, floor)).ravel()
        return np.count_nonzero(raw == 0) > max_zero_fraction * raw.size, values

    if stack.size < LARGE:
        slices = [data(s) for s in stack]
    else:
        with ThreadPoolExecutor(4) as pool:
            slices = list(pool.map(data, stack))
    pooled = np.concatenate([v for zeros, v in slices if not zeros] or [v for _, v in slices])
    return percentile_levels(pooled, low, high)
