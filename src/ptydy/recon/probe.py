"""Probe views and vacuum propagation for the inspector (numpy, no PtyRAD import).

Propagation follows PtyRAD's angular-spectrum convention (``ObjectModel.propagators``,
``plotting.model.propagate_probe_amplitude`` in v2): ``psi(z) = ifft2(H fft2(psi))`` with
``H = exp(i z (k_z - k))`` and ``k_z = sqrt(k^2 - k_x^2 - k_y^2)``; positive z goes down the
beam (into the sample). With ``C10 = -defocus`` a probe of coefficient C10 is focused at
``z = -C10`` (the plane z has ``C10 + z``).

The focus is the maximum of the L4 sharpness ``sum |psi|^4`` of the incoherent probe along z
(PtyRAD v2's ``find_focus``).
"""

from __future__ import annotations

import os

import numpy as np

from .aberrations import mode_powers, to_fourier

__all__ = ["mode_powers", "to_fourier", "fourier", "incoherent_amplitude", "propagate",
           "find_focus", "default_z_range", "view", "aperture_support"]

fourier = to_fourier


def incoherent_amplitude(modes: np.ndarray) -> np.ndarray:
    """``sqrt(sum_m |psi_m|^2)``."""
    return np.sqrt((np.abs(np.asarray(modes)) ** 2).sum(0))


def _kz(shape: tuple[int, int], dx: float, lambd: float) -> np.ndarray:
    fy = np.fft.fftfreq(shape[0])
    fx = np.fft.fftfreq(shape[1])
    ky, kx = np.meshgrid(2 * np.pi * fy / dx, 2 * np.pi * fx / dx, indexing="ij")
    k = 2 * np.pi / lambd
    return np.sqrt(np.maximum(k * k - kx * kx - ky * ky, 0.0)) - k


def propagate(modes: np.ndarray, dx: float, lambd: float, z, chunk: int = 16,
              progress=None) -> np.ndarray:
    """Incoherent amplitude ``(Nz, Ny, Nx)`` float32 of ``modes`` (``(P, Ny, Nx)``,
    centred) propagated to each ``z`` (Å; negative = up the beam)."""
    from scipy import fft  # on several cores, unlike numpy's

    modes = np.asarray(modes, dtype=np.complex64)
    if modes.ndim == 2:
        modes = modes[None]
    z = np.atleast_1d(np.asarray(z, dtype=np.float64))
    kz = _kz(modes.shape[-2:], dx, lambd).astype(np.float32)
    F = np.fft.fft2(np.fft.ifftshift(modes, axes=(-2, -1)))
    out = np.empty((len(z), *modes.shape[-2:]), np.float32)
    for i in range(0, len(z), chunk):
        zz = z[i:i + chunk].astype(np.float32)[:, None, None]
        H = np.exp(1j * zz * kz).astype(np.complex64)
        psi = fft.ifft2(H[:, None] * F[None], workers=min(4, os.cpu_count() or 1),
                        overwrite_x=True)
        out[i:i + chunk] = np.sqrt((np.abs(psi) ** 2).sum(1))
        if progress is not None:
            progress(min(i + chunk, len(z)), len(z))
    return np.fft.fftshift(out, axes=(-2, -1))


def find_focus(modes: np.ndarray, dx: float, lambd: float, z, refine: int = 41) -> float:
    """z (Å) of the L4-sharpness maximum over the grid ``z``, refined between its
    neighbours."""
    z = np.asarray(z, dtype=float)
    l4 = (propagate(modes, dx, lambd, z).astype(np.float64) ** 4).sum((-2, -1))
    i = int(np.argmax(l4))
    zf = np.linspace(z[max(i - 1, 0)], z[min(i + 1, len(z) - 1)], refine)
    l4 = (propagate(modes, dx, lambd, zf).astype(np.float64) ** 4).sum((-2, -1))
    return float(zf[int(np.argmax(l4))])


def aperture_support(k_amp: np.ndarray, threshold: float = 0.25) -> np.ndarray:
    """Pixels of the aperture: ``|psi_k|`` above ``threshold`` of its maximum."""
    return k_amp > threshold * k_amp.max()


def convergence_angle(modes: np.ndarray, dx: float, lambd: float) -> float:
    """Aperture radius (mrad) from the area of the incoherent k-space support."""
    k = incoherent_amplitude(to_fourier(np.asarray(modes)))
    n = aperture_support(k).sum()
    dky, dkx = 1 / (k.shape[0] * dx), 1 / (k.shape[1] * dx)
    return float(np.sqrt(n * dkx * dky / np.pi) * lambd * 1e3)


def default_z_range(modes: np.ndarray, dx: float, lambd: float, thickness: float = 0.0,
                    alpha_mrad: float | None = None) -> tuple[float, float]:
    """A z range (Å) that shows the probe through the sample and its focus: the focus
    is searched over ``±max(2 T, 4 DOF)`` around the sample (``T`` its thickness,
    ``DOF = lambda / alpha^2``), and the range spans the sample and the focus with a
    margin (as PtyRAD v2's probe-propagation figure)."""
    alpha = (alpha_mrad if alpha_mrad else convergence_angle(modes, dx, lambd)) / 1e3
    dof = lambd / alpha**2 if alpha > 0 else 10 * max(thickness, 1.0)
    span = max(2 * thickness, 4 * dof)
    zf = find_focus(modes, dx, lambd, np.linspace(-span, thickness + span, 121))
    lo, hi = min(0.0, zf), max(thickness, zf)
    m = max(0.5 * dof, 0.05 * (hi - lo))
    return lo - m, hi + m


def view(modes: np.ndarray, space: str = "real", quantity: str = "amplitude",
         mode: int | None = 0, k_threshold: float = 0.05) -> np.ndarray:
    """One probe image: ``space`` ``"real"`` / ``"fourier"``; ``quantity``
    ``"amplitude"``, ``"intensity"``, ``"phase"``, ``"real"``, ``"imag"`` or
    ``"complex"``; ``mode`` an index, or ``None`` for the incoherent sum (amplitude and
    intensity only). The Fourier phase is shown as PtyRAD shows it, ``-arg psi_k`` (so it
    reads as χ modulo 2π, since ``psi_k = A exp(-1j chi)``), and is NaN outside the aperture
    (where it is noise)."""
    modes = np.asarray(modes)
    if modes.ndim == 2:
        modes = modes[None]
    waves = to_fourier(modes) if space == "fourier" else modes
    if mode is None:
        if quantity in ("amplitude", "intensity"):
            inten = (np.abs(waves) ** 2).sum(0)
            return inten if quantity == "intensity" else np.sqrt(inten)
        mode = int(np.argmax(mode_powers(modes)))
    w = waves[int(mode)]
    if quantity == "amplitude":
        return np.abs(w)
    if quantity == "intensity":
        return np.abs(w) ** 2
    if quantity == "real":
        return w.real
    if quantity == "imag":
        return w.imag
    if quantity == "complex":
        return w
    if quantity == "phase":
        if space == "fourier":
            return np.where(np.abs(w) > k_threshold * np.abs(w).max(), -np.angle(w), np.nan)
        return np.angle(w)
    raise ValueError(f"unknown probe quantity {quantity!r}")
