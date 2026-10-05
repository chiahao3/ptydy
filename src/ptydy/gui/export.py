"""Saving images shown in the panes: raw values (TIFF, one image or a stack) or as
displayed (PNG / clipboard)."""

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


def save_tiff_stack(path: str, stack: np.ndarray, pixel_size: float = 1.0,
                    units: str = "pixels", step: float | None = None,
                    z_values=None, z_name: str = "z") -> None:
    """A ``(slices, rows, cols)`` stack as one multi-page float32 TIFF, a page per slice
    (complex: real and imaginary page of each slice, ``(slices, 2, rows, cols)``).
    The slice spacing ``step`` and each slice's ``z_values`` (both in the unit of z, e.g.
    C10 in Å) go into the metadata, the values under ``z_name``."""
    import tifffile

    st = np.asarray(stack)
    if st.ndim != 3:
        raise ValueError(f"Expected a (slices, rows, cols) stack, got shape {st.shape}")
    meta = {"pixel_size": float(pixel_size), "units": str(units)}
    if step is not None:
        meta["slice_step"] = float(step)
    if z_values is not None:
        meta[z_name] = [float(v) for v in np.asarray(z_values).ravel()]
    if np.iscomplexobj(st):
        data, meta["axes"] = np.stack([st.real, st.imag], axis=1), "ZCYX"
    else:
        data, meta["axes"] = st, "ZYX"
    tifffile.imwrite(path, data.astype(np.float32), metadata=meta)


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
