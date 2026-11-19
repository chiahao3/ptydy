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

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

PIXEL_UNITS = "pixels"

Progress = Callable[[int, int], None]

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
    - ``Q_origin_row`` / ``Q_origin_col``: the detector pixel of k = 0 (the unscattered
      beam), continuous; unset, the detector centre ``(N // 2)`` as in an FFT
    - ``R_calibrated`` / ``Q_calibrated``: whether the space is calibrated. Setting a
      pixel size or units sets it (length units: calibrated, pixels: not); a file without
      it (py4DSTEM, older exports) is judged by its units. A size of exactly 1 is a value
      like any other (a real 1 Å step), no longer a sign of "uncalibrated".

    Other keys are kept as-is (``calibration["anything"] = value``).
    """

    def __init__(self, **values: Any):
        self._values: dict[str, Any] = dict(_DEFAULTS)
        self._values.update(values)
        for space in ("R", "Q"):
            self._values.setdefault(f"{space}_calibrated", not _pixel_units(
                self._values[f"{space}_pixel_units"]))

    # ------------------------------------------------------------------ dict access
    def __getitem__(self, key: str) -> Any:
        return self._values[key]

    def __setitem__(self, key: str, value: Any) -> None:
        self._values[key] = value
        if key in _AXIS_KEYS:  # a new size or units: the space's state follows its units
            space = key[0]
            self._values[f"{space}_calibrated"] = not _pixel_units(
                self._values[f"{space}_pixel_units"])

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
        self["R_pixel_size"] = float(value)

    def get_R_pixel_units(self) -> str:
        return str(self._values["R_pixel_units"])

    def set_R_pixel_units(self, value: str) -> None:
        self["R_pixel_units"] = str(value)

    def get_Q_pixel_size(self) -> float:
        return float(self._values["Q_pixel_size"])

    def set_Q_pixel_size(self, value: float) -> None:
        self["Q_pixel_size"] = float(value)

    def get_Q_pixel_units(self) -> str:
        return str(self._values["Q_pixel_units"])

    def set_Q_pixel_units(self, value: str) -> None:
        self["Q_pixel_units"] = str(value)

    def get_QR_rotation(self) -> float:
        """Rotation of the detector relative to the scan, in radians."""
        return float(self._values["QR_rotation"])

    def set_QR_rotation(self, value: float) -> None:
        self._values["QR_rotation"] = float(value)

    def get_QR_flip(self) -> bool:
        return bool(self._values["QR_flip"])

    def set_QR_flip(self, value: bool) -> None:
        self._values["QR_flip"] = bool(value)

    def get_Q_origin(self) -> tuple[float, float] | None:
        """Detector pixel ``(row, col)`` of k = 0, if calibrated."""
        r, c = self._values.get("Q_origin_row"), self._values.get("Q_origin_col")
        return None if r is None or c is None else (float(r), float(c))

    def set_Q_origin(self, row: float | None, col: float | None = None) -> None:
        """Set the detector pixel of k = 0 (``None``: the detector centre)."""
        if row is None or col is None:
            self._values.pop("Q_origin_row", None)
            self._values.pop("Q_origin_col", None)
        else:
            self._values["Q_origin_row"] = float(row)
            self._values["Q_origin_col"] = float(col)

    def q_origin(self, det_shape) -> tuple[float, float]:
        """k = 0 on a detector of ``det_shape``: calibrated, else its centre (N // 2)."""
        return self.get_Q_origin() or (det_shape[0] // 2, det_shape[1] // 2)

    def q_space(self, det_shape):
        """The detector's :class:`~ptydy.core.units.KSpace` (Å⁻¹ and mrad per pixel from
        the pixel size and, for the other one, the voltage), or ``None`` while the
        detector is not calibrated in a reciprocal length or an angle."""
        from .units import KSpace, electron_wavelength, reciprocal_scale

        if not self.q_is_calibrated():
            return None
        size, units = self.get_Q_pixel_size(), self.get_Q_pixel_units()
        lam = electron_wavelength(self.voltage_kv) if self.voltage_kv else None
        origin = self.q_origin(det_shape)
        if str(units).strip().lower() == "mrad":
            return KSpace.of(origin, mrad=size, wavelength=lam)
        scale = reciprocal_scale(units)
        if scale is None:
            return None
        return KSpace.of(origin, dk=size * scale, wavelength=lam)

    # ------------------------------------------------------------------ convenience
    @property
    def voltage_kv(self) -> float | None:
        v = self._values.get("voltage")
        return None if v is None else float(v) / 1000.0

    def r_is_calibrated(self) -> bool:
        """The scan step is a calibration (see ``R_calibrated``), never in pixels."""
        return bool(self._values["R_calibrated"]) and not _pixel_units(
            self._values["R_pixel_units"])

    def q_is_calibrated(self) -> bool:
        return bool(self._values["Q_calibrated"]) and not _pixel_units(
            self._values["Q_pixel_units"])


_AXIS_KEYS = ("R_pixel_size", "R_pixel_units", "Q_pixel_size", "Q_pixel_units")


def _pixel_units(units: Any) -> bool:
    return str(units or "").strip().lower() in {"", "pixels", "pixel", "px"}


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
    def mean_diffraction(self, progress: Progress | None = None) -> np.ndarray:
        """Position-averaged diffraction pattern (cached).

        Reads the whole dataset the first time; ``progress(done, total)`` reports the scan
        rows read. Call it from a worker thread when the data may be large
        (:attr:`has_mean_diffraction` tells whether it is already cached)."""
        if self._mean_dp is None:
            self._mean_dp = (_reduce_scan(self.data, np.add, progress)
                             / float(np.prod(self.scan_shape)))
        return self._mean_dp

    @property
    def has_mean_diffraction(self) -> bool:
        """True once :meth:`mean_diffraction` is cached (calling it is then free)."""
        return self._mean_dp is not None

    def max_diffraction(self, progress: Progress | None = None) -> np.ndarray:
        """Maximum over all scan positions (cached)."""
        if self._max_dp is None:
            self._max_dp = _reduce_scan(self.data, np.maximum, progress)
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


def _reduce_scan(data: np.ndarray, op, progress: Progress | None = None,
                 chunk_bytes: int = 32 * 2**20) -> np.ndarray:
    """Sum (``np.add``) or maximum (``np.maximum``) over both scan axes, as float64.

    Streams ~``chunk_bytes`` of scan rows at a time (a memmap is never loaded at once).
    Sums accumulate in float64 and maxima are taken in the data's own type, so no
    float64 copy of a chunk is made (3–7× faster than converting first)."""
    n_rows = data.shape[0]
    row_bytes = int(np.prod(data.shape[1:])) * data.dtype.itemsize
    step = int(max(1, min(n_rows, chunk_bytes // max(row_bytes, 1))))
    out: np.ndarray | None = None
    for r0 in range(0, n_rows, step):
        block = data[r0 : r0 + step]
        if op is np.add:
            part = block.sum(axis=(0, 1), dtype=np.float64)
        else:
            part = block.max(axis=(0, 1)).astype(np.float64)
        out = part if out is None else op(out, part)
        if progress is not None:
            progress(min(r0 + step, n_rows), n_rows)
    assert out is not None
    return out
