"""A scale bar that picks a round length from the pixel size and the visible width.

``CalibratedScaleBar(pixel_size, units)`` is anchored to a ``ViewBox``; set
``pixel_size`` / ``units`` and call ``updateBar()`` (the same interface as py4DGUI's
scale bar, so the fast-acbf dialogs work unchanged). Pixel units hide the bar.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg

NICE_STEPS = (1, 2, 5)


def nice_length(target: float) -> float:
    """The largest 1/2/5 × 10^n not above ``target`` (> 0)."""
    if target <= 0 or not np.isfinite(target):
        return 1.0
    exp = np.floor(np.log10(target))
    for step in reversed(NICE_STEPS):
        v = step * 10**exp
        if v <= target:
            return float(v)
    return float(10**exp)


def format_units(units: str) -> str:
    """ASCII calibration units as display text (``A^-1`` -> ``Å⁻¹``)."""
    table = {"A": "Å", "A^-1": "Å⁻¹", "nm^-1": "nm⁻¹", "um": "µm", "pixels": "px"}
    return table.get(units, units.replace("^-1", "⁻¹").replace("A", "Å"))


class CalibratedScaleBar(pg.ScaleBar):
    def __init__(self, pixel_size: float = 1.0, units: str = "pixels", width: int = 5,
                 fraction: float = 0.25):
        super().__init__(size=10, width=width, suffix="")
        self.pixel_size = float(pixel_size)
        self.units = str(units)
        self.fraction = fraction
        self._vb = None

    def setParentItem(self, parent) -> None:  # noqa: N802 (Qt naming)
        super().setParentItem(parent)
        vb = parent if isinstance(parent, pg.ViewBox) else None
        if vb is not None and vb is not self._vb:
            self._vb = vb
            vb.sigRangeChanged.connect(lambda *_: self.updateBar())

    def updateBar(self) -> None:  # noqa: N802
        vb = self._vb or self.parentItem()
        if vb is None or not isinstance(vb, pg.ViewBox):
            return super().updateBar()
        if self.units in ("", "pixels", "px") or not self.pixel_size > 0:
            self.hide()
            return
        (x0, x1), _ = vb.viewRange()
        length = nice_length(self.fraction * max(x1 - x0, 1.0) * self.pixel_size)
        self.size = length / self.pixel_size
        self.text.setText(f"{length:g} {format_units(self.units)}")
        self.show()
        super().updateBar()
