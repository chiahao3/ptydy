"""4D-STEM dataset container and its calibration.

A :class:`DataCube` holds a 4D array indexed ``(scan_row, scan_col, det_row, det_col)``
(the same order py4DSTEM and fast-acbf use) plus a :class:`Calibration`. The array may be
an in-memory ``ndarray`` or a ``numpy.memmap``; nothing here copies it.

:class:`Calibration` keeps py4DSTEM's accessor names (``get_R_pixel_size``,
``set_QR_rotation``, ``calibration["voltage"]``, ...) so code written against py4DSTEM
calibrations, such as the fast-acbf integration, works unchanged. Units follow py4DSTEM:
voltage in V, ``QR_rotation`` in radians.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

PIXEL_UNITS = "pixels"

_DEFAULTS: dict[str, Any] = {
    "R_pixel_size": 1.0,
    "R_pixel_units": PIXEL_UNITS,
    "Q_pixel_size": 1.0,
    "Q_pixel_units": PIXEL_UNITS,
    "QR_rotation": 0.0,
    "QR_flip": False,
}


class Calibration:
    """Pixel sizes, units, scan/detector orientation and beam parameters.

    Known keys (all optional except the pixel sizes and units):

    - ``R_pixel_size`` / ``R_pixel_units``: scan step (``"A"``, ``"nm"`` or ``"pixels"``)
    - ``Q_pixel_size`` / ``Q_pixel_units``: detector pixel (``"A^-1"``, ``"mrad"``, ...)
    - ``QR_rotation`` (rad) and ``QR_flip`` (transpose): detector vs scan orientation
    - ``voltage`` (V) and ``convergence_semiangle_mrad``

    Other keys are kept as-is (``calibration["anything"] = value``).
    """

    def __init__(self, **values: Any):
        self._values: dict[str, Any] = dict(_DEFAULTS)
        self._values.update(values)

    # ------------------------------------------------------------------ dict access
    def __getitem__(self, key: str) -> Any:
        return self._values[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._values[key] = value

    def __contains__(self, key: str) -> bool:
        return key in self._values

    def get(self, key: str, default: Any = None) -> Any:
        return self._values.get(key, default)

    def keys(self):
        return self._values.keys()

    def to_dict(self) -> dict[str, Any]:
        return dict(self._values)

    def copy(self) -> Calibration:
        return Calibration(**self._values)

    def __repr__(self) -> str:
        items = ", ".join(f"{k}={v!r}" for k, v in self._values.items())
        return f"Calibration({items})"

    # ------------------------------------------------------------------ py4DSTEM-style accessors
    def get_R_pixel_size(self) -> float:
        return float(self._values["R_pixel_size"])

    def set_R_pixel_size(self, value: float) -> None:
        self._values["R_pixel_size"] = float(value)

    def get_R_pixel_units(self) -> str:
        return str(self._values["R_pixel_units"])

    def set_R_pixel_units(self, value: str) -> None:
        self._values["R_pixel_units"] = str(value)

    def get_Q_pixel_size(self) -> float:
        return float(self._values["Q_pixel_size"])

    def set_Q_pixel_size(self, value: float) -> None:
        self._values["Q_pixel_size"] = float(value)

    def get_Q_pixel_units(self) -> str:
        return str(self._values["Q_pixel_units"])

    def set_Q_pixel_units(self, value: str) -> None:
        self._values["Q_pixel_units"] = str(value)

    def get_QR_rotation(self) -> float:
        """Rotation of the detector relative to the scan, in radians."""
        return float(self._values["QR_rotation"])

    def set_QR_rotation(self, value: float) -> None:
        self._values["QR_rotation"] = float(value)

    def get_QR_flip(self) -> bool:
        return bool(self._values["QR_flip"])

    def set_QR_flip(self, value: bool) -> None:
        self._values["QR_flip"] = bool(value)

    # ------------------------------------------------------------------ convenience
    @property
    def voltage_kv(self) -> float | None:
        v = self._values.get("voltage")
        return None if v is None else float(v) / 1000.0

    def r_is_calibrated(self) -> bool:
        return not _uncalibrated(self._values["R_pixel_units"], self._values["R_pixel_size"])

    def q_is_calibrated(self) -> bool:
        return not _uncalibrated(self._values["Q_pixel_units"], self._values["Q_pixel_size"])


def _uncalibrated(units: Any, size: Any) -> bool:
    if str(units or "").strip().lower() in {"", "pixels", "pixel", "px"}:
        return True
    try:
        return float(size) == 1.0
    except (TypeError, ValueError):
        return True


@dataclass
class DataCube:
    """A 4D-STEM dataset: ``data[scan_row, scan_col, det_row, det_col]``."""

    data: np.ndarray
    calibration: Calibration = field(default_factory=Calibration)
    name: str = ""
    source: Path | None = None
    """File the data came from (``None`` for in-memory data)."""
    metadata: dict[str, Any] = field(default_factory=dict)
    """Reader-specific metadata (original tags, acquisition settings, ...)."""
    notes: list[str] = field(default_factory=list)
    """Things the reader assumed or repaired, shown to the user."""

    def __post_init__(self) -> None:
        if self.data.ndim != 4:
            raise ValueError(f"A DataCube needs a 4D array, got shape {self.data.shape}")
        self._mean_dp: np.ndarray | None = None
        self._max_dp: np.ndarray | None = None

    # ------------------------------------------------------------------ shape
    @property
    def shape(self) -> tuple[int, int, int, int]:
        return tuple(int(n) for n in self.data.shape)  # type: ignore[return-value]

    @property
    def scan_shape(self) -> tuple[int, int]:
        return self.shape[0], self.shape[1]

    @property
    def det_shape(self) -> tuple[int, int]:
        return self.shape[2], self.shape[3]

    # py4DSTEM names (R_Nx = first scan axis), for code written against py4DSTEM
    @property
    def R_Nx(self) -> int:
        return self.shape[0]

    @property
    def R_Ny(self) -> int:
        return self.shape[1]

    @property
    def Q_Nx(self) -> int:
        return self.shape[2]

    @property
    def Q_Ny(self) -> int:
        return self.shape[3]

    @property
    def nbytes(self) -> int:
        return int(self.data.nbytes)

    # ------------------------------------------------------------------ summaries
    def mean_diffraction(self) -> np.ndarray:
        """Position-averaged diffraction pattern (cached)."""
        if self._mean_dp is None:
            self._mean_dp = _reduce_scan(self.data, np.add) / float(np.prod(self.scan_shape))
        return self._mean_dp

    def max_diffraction(self) -> np.ndarray:
        """Maximum over all scan positions (cached)."""
        if self._max_dp is None:
            self._max_dp = _reduce_scan(self.data, np.maximum)
        return self._max_dp

    def summary(self) -> str:
        cal = self.calibration
        lines = [
            f"{self.name or 'DataCube'}: scan {self.scan_shape[0]}×{self.scan_shape[1]}, "
            f"detector {self.det_shape[0]}×{self.det_shape[1]}, {self.data.dtype}, "
            f"{self.nbytes / 1e9:.2f} GB",
            f"scan step {cal.get_R_pixel_size():g} {cal.get_R_pixel_units()}, "
            f"detector pixel {cal.get_Q_pixel_size():g} {cal.get_Q_pixel_units()}",
        ]
        if cal.voltage_kv is not None:
            lines.append(f"{cal.voltage_kv:g} kV")
        return "\n".join(lines)


def _reduce_scan(data: np.ndarray, op, rows_per_chunk: int = 8) -> np.ndarray:
    """Reduce over both scan axes in row chunks (keeps memmaps from loading at once)."""
    out: np.ndarray | None = None
    for r0 in range(0, data.shape[0], rows_per_chunk):
        block = np.asarray(data[r0 : r0 + rows_per_chunk], dtype=np.float64)
        part = block.sum(axis=(0, 1)) if op is np.add else block.max(axis=(0, 1))
        out = part if out is None else op(out, part)
    assert out is not None
    return out
