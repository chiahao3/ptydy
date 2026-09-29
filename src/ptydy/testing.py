"""Synthetic 4D-STEM data with known ground truth, for tests and demos."""

from __future__ import annotations

import numpy as np

from .core.datacube import Calibration, DataCube


def phase_object(scan_shape: tuple[int, int] = (24, 28), amplitude: float = 3.0) -> np.ndarray:
    """A smooth, periodic phase map (a few Gaussian bumps), zero mean."""
    ny, nx = scan_shape
    rr, cc = np.mgrid[:ny, :nx]
    phi = np.zeros(scan_shape)
    for (r0, c0, s, a) in [(0.3, 0.3, 0.12, 1.0), (0.7, 0.6, 0.1, -0.8), (0.4, 0.8, 0.08, 0.6)]:
        dr = (rr / ny - r0 + 0.5) % 1.0 - 0.5  # periodic distance
        dc = (cc / nx - c0 + 0.5) % 1.0 - 0.5
        phi += a * np.exp(-(dr**2 + dc**2) / (2 * s**2))
    phi *= amplitude * min(ny, nx) / 20.0
    return phi - phi.mean()


def gradient(phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Periodic central differences: ``(d/dcol, d/drow)`` per pixel."""
    gx = (np.roll(phi, -1, axis=1) - np.roll(phi, 1, axis=1)) / 2
    gy = (np.roll(phi, -1, axis=0) - np.roll(phi, 1, axis=0)) / 2
    return gx, gy


def disk_datacube(scan_shape: tuple[int, int] = (24, 28), det_shape: tuple[int, int] = (32, 36),
                  radius: float = 6.0, phi: np.ndarray | None = None,
                  dtype=np.float32) -> tuple[DataCube, dict]:
    """Bright-field disk whose centre is shifted by the gradient of ``phi``.

    Returns the datacube and the ground truth: ``phi``, the per-position disk shifts
    ``shift_x`` / ``shift_y`` (pixels), the unshifted ``center`` (row, col) and ``radius``.
    The disk edge is anti-aliased (sub-pixel shifts change the centre of mass linearly).
    """
    phi = phase_object(scan_shape) if phi is None else phi
    gx, gy = gradient(phi)
    center = ((det_shape[0] - 1) / 2, (det_shape[1] - 1) / 2)
    rr, cc = np.indices(det_shape, dtype=np.float64)
    data = np.empty(scan_shape + det_shape, dtype=dtype)
    for i in range(scan_shape[0]):
        for j in range(scan_shape[1]):
            d = np.hypot(rr - (center[0] + gy[i, j]), cc - (center[1] + gx[i, j]))
            data[i, j] = np.clip(radius + 0.5 - d, 0.0, 1.0) * 100.0 + 1.0
    cal = Calibration(R_pixel_size=0.5, R_pixel_units="A", Q_pixel_size=0.02,
                      Q_pixel_units="A^-1", voltage=300e3)
    truth = {"phi": phi, "shift_x": gx, "shift_y": gy, "center": center, "radius": radius}
    return DataCube(data, cal, name="synthetic disk"), truth
