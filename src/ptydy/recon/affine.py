"""PtyRAD's scan affine: (scale, asymmetry, rotation, shear) and its 2 x 2 matrix.

The convention of ``ptyrad.utils.affine`` (from PtychoShelves' compose_affine_matrix):
``A = scale · diag(1 + asym/2, 1 - asym/2) · [[cos r, sin r], [-sin r, cos r]] ·
[[1, 0], [tan s, 1]]``, angles in degrees, applied to ``[y, x]`` row vectors
(``pos @ A``) about the positions' mean.
"""

from __future__ import annotations

import numpy as np


def compose_affine(scale: float, asymmetry: float, rotation: float,
                   shear: float) -> np.ndarray:
    r, s = np.radians(rotation), np.radians(shear)
    return (np.array([[scale, 0.0], [0.0, scale]])
            @ np.array([[1 + asymmetry / 2, 0.0], [0.0, 1 - asymmetry / 2]])
            @ np.array([[np.cos(r), np.sin(r)], [-np.sin(r), np.cos(r)]])
            @ np.array([[1.0, 0.0], [np.tan(s), 1.0]]))


def decompose_affine(a: np.ndarray) -> tuple[float, float, float, float]:
    """``(scale, asymmetry, rotation, shear)`` of a 2 x 2 matrix (a least-squares fit
    from the identity, as PtyRAD's decompose_affine_matrix)."""
    from scipy.optimize import least_squares

    a = np.asarray(a, dtype=np.float64)
    fit = least_squares(lambda x: (compose_affine(*x) - a).ravel(), [1.0, 0.0, 0.0, 0.0],
                        xtol=1e-12, ftol=1e-12, gtol=1e-12)
    return tuple(float(v) for v in fit.x)
