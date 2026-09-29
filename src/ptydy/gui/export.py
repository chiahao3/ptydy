"""Saving images shown in the panes: raw values (TIFF) or as displayed (PNG / clipboard)."""

from __future__ import annotations

import numpy as np
from PySide6 import QtGui


def save_tiff(path: str, image: np.ndarray, pixel_size: float = 1.0,
              units: str = "pixels") -> None:
    """Raw values as float32 TIFF (complex images: two pages, real then imaginary)."""
    import tifffile

    img = np.asarray(image)
    meta = {"pixel_size": float(pixel_size), "units": str(units)}
    if np.iscomplexobj(img):
        tifffile.imwrite(path, np.stack([img.real, img.imag]).astype(np.float32),
                         metadata=meta)
    else:
        tifffile.imwrite(path, img.astype(np.float32), metadata=meta)


def to_uint8(image: np.ndarray) -> np.ndarray:
    """``[0, 1]`` floats (grey or RGB) as 8-bit."""
    return (np.clip(np.nan_to_num(image), 0, 1) * 255 + 0.5).astype(np.uint8)


def to_qimage(image: np.ndarray) -> QtGui.QImage:
    a = np.ascontiguousarray(to_uint8(image))
    if a.ndim == 2:
        h, w = a.shape
        q = QtGui.QImage(a.data, w, h, w, QtGui.QImage.Format.Format_Grayscale8)
    else:
        h, w, _ = a.shape
        q = QtGui.QImage(a.data, w, h, 3 * w, QtGui.QImage.Format.Format_RGB888)
    return q.copy()  # detach from the numpy buffer


def save_png(path: str, displayed: np.ndarray) -> None:
    if not to_qimage(displayed).save(path):
        raise OSError(f"Could not write {path}")
