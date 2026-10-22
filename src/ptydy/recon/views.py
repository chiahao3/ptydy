"""What the inspector draws, computed from a ReconModel (no Qt; tested on its own).

Object images follow PtyRAD's summary figures: object modes are averaged with their
occupancies; a depth projection is the *sum* of the phase and the *product* of the
amplitude over the slices (what the beam sees in projection); the default field of view
is the scanned area (the probe-centre bounding box, as PtyRAD's ``*_crop`` outputs).
"""

from __future__ import annotations

import numpy as np

from .model import ReconModel

QUANTITIES = ("phase", "amplitude", "complex")


def object_stack(m: ReconModel, quantity: str = "phase", mode: int | None = None,
                 fov: str = "scan") -> np.ndarray:
    """``(Nz, Ny, Nx)`` of one object mode (``mode=None``: occupancy-weighted over the
    modes); ``fov`` ``"scan"`` (scanned area) or ``"full"`` (the whole object canvas)."""
    m.load()
    if quantity not in QUANTITIES:
        raise ValueError(f"unknown object quantity {quantity!r}")
    if mode is None and m.n_omodes > 1:
        w = m.occupancies()[:, None, None, None]
        if quantity == "phase":
            stack = (m.obj_phase * w).sum(0)
        elif quantity == "amplitude":
            stack = (m.obj_amp * w).sum(0)
        else:
            stack = (m.obj_amp * np.exp(1j * m.obj_phase) * w).sum(0)
    else:
        i = 0 if mode is None else int(mode)
        if quantity == "phase":
            stack = m.obj_phase[i]
        elif quantity == "amplitude":
            stack = m.obj_amp[i]
        else:
            stack = m.obj_amp[i] * np.exp(1j * m.obj_phase[i])
    if fov == "scan":
        box = m.scan_bbox()
        if box is not None:
            y0, y1, x0, x1 = box
            ny, nx = stack.shape[-2:]
            stack = stack[:, max(y0, 0):min(y1 + 1, ny), max(x0, 0):min(x1 + 1, nx)]
    elif fov != "full":
        raise ValueError(f"unknown field of view {fov!r}")
    if np.iscomplexobj(stack):
        return np.asarray(stack, dtype=np.complex64)
    return np.asarray(stack, dtype=np.float32)


PROJECTIONS = {"phase": ("sum",), "amplitude": ("mean", "prod"), "complex": ("prod",)}
"""Depth projections that make sense per quantity (the first is the default, except the
amplitude's, whose default is the product: what the beam sees). Phase adds over the
slices and transmissions multiply; PtyRAD saves the amplitude both ways (obja_zmean,
obja_zprod)."""


def default_projection(quantity: str) -> str:
    return "prod" if quantity == "amplitude" else PROJECTIONS[quantity][0]


def project(stack: np.ndarray, how: str) -> np.ndarray:
    """Depth projection of a slice stack: ``"sum"``, ``"mean"`` or ``"prod"``."""
    match how:
        case "sum":
            return stack.sum(0)
        case "mean":
            return stack.mean(0)
        case "prod":
            return stack.prod(0)
    raise ValueError(f"Unknown depth projection {how!r}")


def object_image(m: ReconModel, quantity: str = "phase", mode: int | None = None,
                 depth: str | int = "sum", fov: str = "scan") -> np.ndarray:
    """One 2D object image: a projection (``depth`` = ``"sum"``, ``"mean"`` or
    ``"prod"``) or slice ``depth``."""
    stack = object_stack(m, quantity, mode, fov)
    if depth in ("sum", "mean", "prod"):
        return project(stack, depth)
    return stack[int(np.clip(int(depth), 0, len(stack) - 1))]


def position_stats(m: ReconModel, first: ReconModel | None = None) -> dict:
    """How far the reconstructed positions moved: from the initial positions (v2 stores
    them), else from the first saved model's (``first``), else nothing to compare with."""
    pos = m.probe_positions(used_only=True)
    ref, label = m.initial_positions(used_only=True), "initial positions"
    if ref is None and first is not None:
        ref = first.probe_positions(used_only=True)
        label = f"iteration {first.niter}"
    out = {"positions": pos, "reference_positions": None, "reference": "none",
           "displacement": None, "rms": None, "max": None, "mean": None}
    if pos is None or ref is None or ref.shape != pos.shape:
        return out
    d = pos - ref
    r = np.hypot(d[:, 0], d[:, 1])
    out.update(reference_positions=ref, reference=label, displacement=d,
               rms=float(np.sqrt((r**2).mean())), max=float(r.max()),
               mean=tuple(float(v) for v in d.mean(0)))
    return out


def loss_curve(folder, model: ReconModel | None) -> tuple[np.ndarray, np.ndarray]:
    """(iterations, total loss) over the whole run so far: the log's lines (live, every
    iteration) when the folder has a log, else the model's ``loss_iters``."""
    if folder is not None and folder.log.iterations:
        return (np.asarray(folder.log.iterations, dtype=float),
                np.asarray(folder.log.losses, dtype=float))
    if model is not None and model.history.get("loss_iters") is not None:
        li = np.asarray(model.history["loss_iters"], dtype=float)
        if li.ndim == 2 and len(li):
            return li[:, 0], li[:, 1]
    return np.zeros(0), np.zeros(0)
