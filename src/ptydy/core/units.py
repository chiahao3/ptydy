"""Calibration units in Å, PtyRAD's and fast-acbf's length unit.

Readers keep the units a file states (``"A"``, ``"nm"``, ``"um"`` from RosettaSciIO's
``µm``, ...); whatever converts them to Å goes through these tables, so a unit is known
everywhere or nowhere.
"""

from __future__ import annotations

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
