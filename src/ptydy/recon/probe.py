"""Probe views and vacuum propagation for the inspector (numpy, no PtyRAD import).

Propagation follows PtyRAD's angular-spectrum convention (``ObjectModel.propagators``,
``plotting.model.propagate_probe_amplitude`` in v2): ``psi(z) = ifft2(H fft2(psi))`` with
``H = exp(i z (k_z - k))`` and ``k_z = sqrt(k^2 - k_x^2 - k_y^2)``; positive z goes down the
beam (into the sample). With ``C10 = -defocus`` a probe of coefficient C10 is focused at
``z = -C10`` (the plane z has ``C10 + z``).

The focus is the maximum of the L4 sharpness ``sum |psi|^4`` of the incoherent probe along z
(PtyRAD's ``probe_mask_r`` constraint and v2's ``find_focus``), taken from the planes that are
drawn: no search of its own (:func:`through_focus`).
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np

from .aberrations import mode_powers, to_fourier

__all__ = ["mode_powers", "to_fourier", "fourier", "incoherent_amplitude", "propagate",
           "sharpness", "through_focus", "ThroughFocus", "find_focus",
           "default_z_range", "view", "aperture_support"]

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


def propagate(modes: np.ndarray, dx: float, lambd: float, z) -> np.ndarray:
    """Incoherent amplitude ``(Nz, Ny, Nx)`` float32 of ``modes`` (``(P, Ny, Nx)``,
    centred) propagated to each ``z`` (Å; negative = up the beam); a few planes at a time,
    in threads."""
    from scipy import fft

    modes = np.asarray(modes, dtype=np.complex64)
    if modes.ndim == 2:
        modes = modes[None]
    z = np.atleast_1d(np.asarray(z, dtype=np.float32))
    kz = _kz(modes.shape[-2:], dx, lambd).astype(np.float32)
    F = fft.fft2(np.fft.ifftshift(modes, axes=(-2, -1)))
    out = np.empty((len(z), *modes.shape[-2:]), np.float32)

    def plane(i: int) -> None:
        phase = z[i] * kz
        H = np.empty(kz.shape, np.complex64)
        np.cos(phase, out=H.real)
        np.sin(phase, out=H.imag)
        psi = fft.ifft2(F * H, overwrite_x=True)
        power = (psi.real**2 + psi.imag**2).sum(0)
        out[i] = np.fft.fftshift(np.sqrt(power, out=power))

    with ThreadPoolExecutor(min(4, os.cpu_count() or 1)) as pool:
        list(pool.map(plane, range(len(z))))
    return out


def sharpness(amplitude: np.ndarray) -> np.ndarray:
    """L4 sharpness ``sum |psi|^4`` of each plane of an amplitude stack."""
    return np.array([np.square(np.square(a, dtype=np.float64)).sum() for a in amplitude])


@dataclass
class ThroughFocus:
    """A probe propagated over a z range."""

    z: np.ndarray
    amplitude: np.ndarray
    focus: float
    """z (Å) of the sharpest plane, refined between its neighbours."""
    levels: dict = field(default_factory=dict)
    """Display ranges over the stack, ``{(scaling, percentiles): (low, high)}``."""

    @property
    def nbytes(self) -> int:
        return self.amplitude.nbytes


def through_focus(modes: np.ndarray, dx: float, lambd: float, z=None, n: int = 81,
                  thickness: float = 0.0, alpha_mrad: float | None = None) -> ThroughFocus:
    """The probe on the planes ``z`` and its focus, the sharpest of them. Without ``z``:
    ``n`` planes over :func:`default_z_range`; if the sharpest is the first or last one,
    the range doubles towards it (the focus is further out), up to ``max(2 T, 4 DOF)`` from
    the sample, and is then cut back to a margin beyond the focus."""
    if z is not None:
        z = np.atleast_1d(np.asarray(z, dtype=float))
        amp = propagate(modes, dx, lambd, z)
        return ThroughFocus(z, amp, _peak(z, sharpness(amp)))
    dof = _depth_of_focus(modes, dx, lambd, thickness, alpha_mrad)
    first = lo, hi = default_z_range(modes, dx, lambd, thickness, alpha_mrad)
    margin = -lo
    most = max(2 * thickness, 4 * dof)
    while True:
        z = np.linspace(lo, hi, n)
        amp = propagate(modes, dx, lambd, z)
        sharp = sharpness(amp)
        i = int(np.argmax(sharp))
        if i == 0 and lo > -most:
            lo = max(lo - (hi - lo), -most)
        elif i == n - 1 and hi < thickness + most:
            hi = min(hi + (hi - lo), thickness + most)
        else:
            break
    focus = _peak(z, sharp)
    cut = max(lo, min(first[0], focus - margin)), min(hi, max(first[1], focus + margin))
    if cut != (lo, hi):  # it grew past the focus: the planes closer together
        z = np.linspace(*cut, n)
        amp = propagate(modes, dx, lambd, z)
        focus = _peak(z, sharpness(amp))
    return ThroughFocus(z, amp, focus)


def _peak(z: np.ndarray, sharp: np.ndarray) -> float:
    """z of the maximum of ``sharp`` on an even grid: the top of the parabola through the
    largest value and its neighbours."""
    i = int(np.argmax(sharp))
    if not 0 < i < len(z) - 1:
        return float(z[i])
    a, b, c = sharp[i - 1:i + 2]
    curve = a - 2 * b + c
    return float(z[i] + (0.5 * (a - c) / curve if curve < 0 else 0.0) * (z[i + 1] - z[i]))


def find_focus(modes: np.ndarray, dx: float, lambd: float, z, refine: int = 41) -> float:
    """z (Å) of the L4-sharpness maximum over the grid ``z``, refined between its
    neighbours."""
    z = np.asarray(z, dtype=float)
    l4 = sharpness(propagate(modes, dx, lambd, z))
    i = int(np.argmax(l4))
    zf = np.linspace(z[max(i - 1, 0)], z[min(i + 1, len(z) - 1)], refine)
    l4 = sharpness(propagate(modes, dx, lambd, zf))
    return float(zf[int(np.argmax(l4))])


def aperture_support(k_amp: np.ndarray, threshold: float = 0.25) -> np.ndarray:
    """Pixels of the aperture: ``|psi_k|`` above ``threshold`` of its maximum."""
    return k_amp > threshold * k_amp.max()


def convergence_angle(modes: np.ndarray, dx: float, lambd: float,
                      threshold: float = 0.25) -> float:
    """Aperture radius (mrad) from the area of the incoherent k-space support
    (``threshold``: see :func:`aperture_support`)."""
    k = incoherent_amplitude(to_fourier(np.asarray(modes)))
    n = aperture_support(k, threshold).sum()
    dky, dkx = 1 / (k.shape[0] * dx), 1 / (k.shape[1] * dx)
    return float(np.sqrt(n * dkx * dky / np.pi) * lambd * 1e3)


def _depth_of_focus(modes, dx, lambd, thickness, alpha_mrad) -> float:
    """``lambda / alpha^2`` (Å)."""
    alpha = (alpha_mrad if alpha_mrad else convergence_angle(modes, dx, lambd)) / 1e3
    return lambd / alpha**2 if alpha > 0 else 10 * max(thickness, 1.0)


def default_z_range(modes: np.ndarray, dx: float, lambd: float, thickness: float = 0.0,
                    alpha_mrad: float | None = None) -> tuple[float, float]:
    """The z range (Å) to look at first: the sample and a margin on both sides, a quarter of
    its thickness ``T`` or 4 depths of focus (``DOF = lambda / alpha^2``). Wide enough for
    the main focus of a defocused probe on a thin sample, which can have a weaker one near
    the sample."""
    dof = _depth_of_focus(modes, dx, lambd, thickness, alpha_mrad)
    margin = max(0.25 * thickness, 4 * dof)
    return -margin, thickness + margin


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
