"""PtyRAD's summary figures, drawn by PtyRAD's own plotting functions from a ReconModel.

The functions in ``ptyrad.plotting`` (``plot_loss_curves``, ``plot_probe_modes``,
``plot_scan_positions``, ``plot_convergence_dashboard``, ...) take plain arrays and
dicts, the same in PtyRAD 1.x and v2, so they can draw a model of either layout as long
as some PtyRAD is installed (``import ptyrad.plotting`` imports matplotlib, not torch).
Figures that v2 draws from a live torch model (probe propagation, object overview) are
not reproduced; the figures PtyRAD saved in the recon folder cover them.

Drawing uses matplotlib's Agg backend (no window) under a lock, so it can run in a
worker thread; :func:`draw_image` returns the figure as an RGBA array.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .model import ReconModel

_LOCK = threading.Lock()


@dataclass(frozen=True)
class FigureSpec:
    key: str
    label: str
    function: str
    """Name in ``ptyrad.plotting``."""
    needs: Callable[[ReconModel], bool]
    kwargs: Callable[[ReconModel, ReconModel | None], dict]


def _lists(d: dict) -> dict:
    """History dicts as lists (PtyRAD keeps them as lists; some plotters test truthiness)."""
    return {k: (np.asarray(v).tolist() if isinstance(v, np.ndarray) else v) for k, v in d.items()}


def _hist(m: ReconModel, key: str):
    return m.history.get(key)


def _has(*keys):
    def check(m: ReconModel) -> bool:
        for k in keys:
            v = m.history.get(k)
            if v is None or len(v) == 0:
                return False
            if isinstance(v, dict) and len(np.atleast_1d(v.get("niter", next(iter(v.values()))))) == 0:
                return False
        return True
    return check


def _probe_kwargs(space: str, kind: str):
    def kw(m: ReconModel, first: ReconModel | None) -> dict:
        init = first.probe if first is not None and first.probe is not None \
            and first.probe.shape == m.probe.shape else None
        return dict(init_probe=init, opt_probe=m.probe, amp_or_phase=kind,
                    real_or_fourier=space, dpi=100)
    return kw


def _pos_kwargs(m: ReconModel, first: ReconModel | None) -> dict:
    init = m.initial_positions()
    if init is None and first is not None and first.crop_pos is not None \
            and first.crop_pos.shape == m.crop_pos.shape:
        init = first.probe_positions()
    return dict(pos=m.probe_positions(), init_pos=init, dot_scale=1)


def _tilt_kwargs(m: ReconModel, first: ReconModel | None) -> dict:
    return dict(pos=m.probe_positions(), tilts=np.asarray(m.obj_tilts))


def _convergence_kwargs(m: ReconModel, first: ReconModel | None) -> dict:
    h = m.history
    return dict(loss_iters=np.asarray(h["loss_iters"]).tolist(),
                lr_iters=_lists(h.get("lr_iters") or {}),
                dz_iters=np.asarray(h["dz_iters"]).tolist() if "dz_iters" in h else None,
                avg_tilt_iters=_lists(h.get("avg_tilt_iters") or {}),
                convergence_iters=_lists(h.get("convergence_iters") or {}))


SPECS: dict[str, FigureSpec] = {s.key: s for s in [
    FigureSpec("loss", "Loss curve", "plot_loss_curves", _has("loss_iters"),
               lambda m, f: dict(loss_iters=np.asarray(m.history["loss_iters"]).tolist(),
                                 last_n_iters=10)),
    FigureSpec("convergence", "Convergence dashboard", "plot_convergence_dashboard",
               _has("loss_iters"), _convergence_kwargs),
    FigureSpec("learning_rates", "Learning rates", "plot_learning_rates_schedule",
               _has("lr_iters"), lambda m, f: dict(lr_iters=_lists(m.history["lr_iters"]))),
    FigureSpec("slice_thickness", "Slice thickness", "plot_slice_thickness", _has("dz_iters"),
               lambda m, f: dict(dz_iters=np.asarray(m.history["dz_iters"]).tolist(),
                                 last_n_iters=10)),
    FigureSpec("probe_r_amp", "Probe modes: real-space amplitude", "plot_probe_modes",
               lambda m: m.probe is not None, _probe_kwargs("real", "amplitude")),
    FigureSpec("probe_k_amp", "Probe modes: Fourier amplitude", "plot_probe_modes",
               lambda m: m.probe is not None, _probe_kwargs("fourier", "amplitude")),
    FigureSpec("probe_k_phase", "Probe modes: Fourier phase", "plot_probe_modes",
               lambda m: m.probe is not None, _probe_kwargs("fourier", "phase")),
    FigureSpec("pos", "Scan positions", "plot_scan_positions",
               lambda m: m.crop_pos is not None, _pos_kwargs),
    FigureSpec("tilt", "Object tilts", "plot_obj_tilts",
               lambda m: m.crop_pos is not None and m.obj_tilts is not None, _tilt_kwargs),
    FigureSpec("tilt_avg", "Average object tilt", "plot_obj_tilts_avg", _has("avg_tilt_iters"),
               lambda m, f: dict(avg_tilt_iters=_lists(m.history["avg_tilt_iters"]),
                                 last_n_iters=10)),
    FigureSpec("aberrations", "Probe aberrations (v2 aberration probe)",
               "plot_aberration_trajectories", _has("probe_aberr_iters"),
               lambda m, f: dict(probe_aberr_iters=_lists(m.history["probe_aberr_iters"]))),
]}


def plotting_module():
    """``ptyrad.plotting`` or ``None`` (PtyRAD not installed)."""
    try:
        import matplotlib

        matplotlib.use("Agg", force=False)
        import ptyrad.plotting as plotting
    except Exception:
        return None
    return plotting


def has_function(name: str) -> bool:
    mod = plotting_module()
    if mod is None:
        return False
    if hasattr(mod, name):
        return True
    basic = getattr(mod, "basic", None)
    return basic is not None and hasattr(basic, name)


def _function(name: str):
    mod = plotting_module()
    if mod is None:
        raise RuntimeError("PtyRAD is not installed: `pip install ptyrad` to draw its figures")
    fn = getattr(mod, name, None) or getattr(getattr(mod, "basic", None), name, None)
    if fn is None:
        raise KeyError(f"this PtyRAD has no plotting function {name}")
    return fn


def available(model: ReconModel) -> list[tuple[str, str]]:
    """``(key, label)`` of the figures that can be drawn for ``model`` with the installed
    PtyRAD (empty without PtyRAD)."""
    if plotting_module() is None:
        return []
    return [(s.key, s.label) for s in SPECS.values() if has_function(s.function) and s.needs(model)]


def draw(key: str, model: ReconModel, first: ReconModel | None = None):
    """The matplotlib figure PtyRAD draws for ``key``; ``first`` (the first saved model)
    gives the initial probe / positions row where PtyRAD shows one."""
    spec = SPECS[key]
    fn = _function(spec.function)
    model.load()
    with _LOCK:
        import matplotlib.pyplot as plt

        plt.ioff()
        out = fn(**spec.kwargs(model, first), show_fig=False, pass_fig=True)
    fig = out[0] if isinstance(out, tuple) else out
    if fig is None:
        raise ValueError(f"PtyRAD drew nothing for {key} (no data)")
    return fig


def close(fig) -> None:
    import matplotlib.pyplot as plt

    with _LOCK:
        plt.close(fig)


def to_image(fig, dpi: int | None = None) -> np.ndarray:
    """``(H, W, 4)`` uint8 RGBA of a matplotlib figure (closes it)."""
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    with _LOCK:
        if dpi is not None:
            fig.set_dpi(dpi)
        canvas = FigureCanvasAgg(fig)
        canvas.draw()
        img = np.asarray(canvas.buffer_rgba()).copy()
        import matplotlib.pyplot as plt

        plt.close(fig)
    return img


def draw_image(key: str, model: ReconModel, first: ReconModel | None = None,
               dpi: int = 90) -> np.ndarray:
    return to_image(draw(key, model, first), dpi=dpi)
