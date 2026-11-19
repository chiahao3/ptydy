"""Calibration units in Å, PtyRAD's and fast-acbf's length unit.

Readers keep the units a file states (``"A"``, ``"nm"``, ``"um"`` from RosettaSciIO's
``µm``, ...); whatever converts them to Å goes through these tables, so a unit is known
everywhere or nowhere.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

LENGTH_IN_ANGSTROM = {
    "a": 1.0, "å": 1.0, "angstrom": 1.0, "angstroms": 1.0,
    "nm": 10.0, "nanometer": 10.0, "nanometers": 10.0,
    "um": 1e4, "µm": 1e4, "μm": 1e4, "micron": 1e4, "microns": 1e4,
    "pm": 0.01,
}
"""Å per unit (keys lower case; ``µ`` and ``μ`` are the micro sign and the Greek mu)."""


def length_scale(units: str | None) -> float | None:
    """Å per one ``units`` (``"nm"`` -> 10), or ``None`` for pixels, angles and anything
    unknown."""
    return LENGTH_IN_ANGSTROM.get(str(units or "").strip().lower())


def reciprocal_scale(units: str | None) -> float | None:
    """Å⁻¹ per one ``units`` of reciprocal length (``"nm^-1"``, ``"1/nm"`` or ``"nm⁻¹"``
    -> 0.1), or ``None`` if it is not one."""
    u = str(units or "").strip().lower().replace(" ", "")
    for prefix, suffix in (("1/", ""), ("", "^-1"), ("", "⁻¹")):
        if u.startswith(prefix) and u.endswith(suffix) and len(u) > len(prefix + suffix):
            scale = length_scale(u[len(prefix):len(u) - len(suffix)])
            if scale is not None:
                return 1.0 / scale
    return None


# ---------------------------------------------------------------------- reciprocal space
def electron_wavelength(kv: float) -> float:
    """Relativistic electron wavelength in Å at ``kv`` kilovolts."""
    v = float(kv) * 1e3
    if v <= 0:
        raise ValueError("The accelerating voltage must be positive")
    h, m0, e, c = 6.62607015e-34, 9.1093837015e-31, 1.602176634e-19, 299792458.0
    return float(h / math.sqrt(2 * m0 * e * v * (1 + e * v / (2 * m0 * c * c))) * 1e10)


@dataclass(frozen=True)
class KSpace:
    """Where an image's pixels sit in reciprocal space, for the cursor readout: |k|, the
    spacing d = 1 / |k| and the scattering angle.

    ``origin``: image pixel ``(row, col)`` of k = 0 (continuous). ``dk``: Å⁻¹ per pixel,
    ``dtheta``: mrad per pixel; either may be unknown (``None``). The angle is the
    small-angle θ = λ |k| (py4DSTEM's and PtyRAD's conversion between dk and mrad).
    Pixels are square.
    """

    origin: tuple[float, float]
    dk: float | None = None
    dtheta: float | None = None

    @classmethod
    def of(cls, origin, dk: float | None = None, mrad: float | None = None,
           wavelength: float | None = None) -> KSpace:
        """From a step in Å⁻¹ (``dk``) or in mrad (``mrad``) per pixel; the wavelength
        (Å) gives the other one."""
        if dk is None and mrad is not None and wavelength:
            dk = mrad * 1e-3 / wavelength
        elif mrad is None and dk is not None and wavelength:
            mrad = dk * wavelength * 1e3
        return cls((float(origin[0]), float(origin[1])), dk, mrad)

    def at(self, row: float, col: float) -> tuple[float | None, float | None]:
        """``(|k| in Å⁻¹, θ in mrad)`` at image pixel ``(row, col)``."""
        r = math.hypot(row - self.origin[0], col - self.origin[1])
        return (None if self.dk is None else r * self.dk,
                None if self.dtheta is None else r * self.dtheta)

    def d(self, row: float, col: float) -> float | None:
        """The spacing ``1 / |k|`` in Å at ``(row, col)`` (``None`` at k = 0 or without a
        step in Å⁻¹)."""
        k, _ = self.at(row, col)
        return 1.0 / k if k else None

    def text(self, row: float, col: float) -> str:
        """``|k| … Å⁻¹ · d … Å · … mrad``, as much of it as is known."""
        k, theta = self.at(row, col)
        parts = []
        if k is not None:
            parts.append(f"|k| {k:.4g} Å⁻¹")
        if k:
            parts.append(f"d {1.0 / k:.4g} Å")
        if theta is not None:
            parts.append(f"{theta:.4g} mrad")
        return " · ".join(parts)

    def radius_px(self, mrad: float) -> float | None:
        """Pixels from k = 0 to the angle ``mrad`` (``None`` without an angular step)."""
        return None if not self.dtheta else mrad / self.dtheta


def fft_kspace(n: int, dx: float | None, wavelength: float | None = None) -> KSpace | None:
    """The k space of an ``n × n`` FFT (zero frequency at ``n // 2``, fftshift) of an image
    with pixel ``dx`` Å; ``None`` without a pixel size."""
    if not dx:
        return None
    return KSpace.of((n // 2, n // 2), dk=1.0 / (n * dx), wavelength=wavelength)
