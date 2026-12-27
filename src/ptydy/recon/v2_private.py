"""FROZEN, TO BE REMOVED: model files of the private PtyRAD v2 development builds.

Before its layout settled, PtyRAD v2 wrote two other layouts (October and November 2026).
Those builds were only ever used privately. This module turns their files into the same
:class:`~.model.ReconModel` as every other reader, in the names of the current v2 layout, so
that nothing else in ptydy knows about them. It is not a place to grow: no new layouts, no
new features. A change of the *current* v2 layout belongs in ``model.py``.

The two layouts (both ``ptyrad_schema = 2``):

- **tensors** (October to mid November, version ``2.0.0.dev0`` or ``1.0.0``):
  ``components/<name>/{tensors, meta, param_specs}``, ``model_meta/``, the histories under
  their v1 names in ``history/``, ``params/`` as nested groups in the v1 encoding;
- **unlinked** (mid to late November, ``2.0.0.dev0``): the current layout, but a pixel object
  has its ``amp`` / ``phase`` in ``optimized/`` or ``fixed/`` only, without the link in
  ``derived/``.

To remove the support (planned for 2027):

1. delete this file and ``tests/test_recon_v2_private.py``;
2. in ``model.py`` delete the four lines marked ``# v2_private`` (two in ``detect_format``,
   two in ``open_model``), the import and the paragraph of its docstring; such a file is
   then "not a PtyRAD model file";
3. delete their row in the compatibility matrix and decision 18 in
   ``notes/dev/result_inspector.md``, and their sentence in ``notes/INSTRUCTION.md``.
"""

from __future__ import annotations

import copy
from typing import Any

import h5py
import numpy as np

from . import h5
from . import model as _model

NOTE = "written by a private PtyRAD 2 development build; support for these files will be removed"

TYPE_NAMES = {"aberration": "parametric"}
"""Component types that were renamed since."""

RENAMED = {
    # current dotted path: where the builds kept it, once model.* is at the top level
    "recon.batch_size": ("recon.batch.size",),
    "recon.optimizer.name": ("optim.optimizer.name",),
    "output.save_every": ("recon.save_iters",),
    "output.dir": ("recon.output_dir",),
    "output.figures": ("recon.selected_figs",),
    "data.file.path": ("data.params.path",),
    "data.file.key": ("data.params.key",),
    "experiment.scan.n_slow": ("experiment.scan.N_slow",),
    "experiment.scan.n_fast": ("experiment.scan.N_fast",),
    "object.n_modes": ("object.omode",),
}


def applies(f: h5py.File) -> bool:
    """The open file is in one of the two layouts."""
    return "ptyrad_schema" in f and (_is_tensors(f) or _is_unlinked(f))


def read(f: h5py.File, m: _model.ReconModel, arrays: bool) -> None:
    """Fill ``m`` from the open file (``arrays``: see :func:`~.model.open_model`)."""
    if _is_tensors(f):
        _read_tensors(f, m, arrays)
    else:
        _model._read_v2(f, m, arrays, None)
        home = _unlinked_object(f)
        m.obj_amp = _model._object_array(f, f"{home}/amp", arrays)
        m.obj_phase = _model._object_array(f, f"{home}/phase", arrays)
    m.params = current_params(m.params)
    m.probe_type = TYPE_NAMES.get(m.probe_type, m.probe_type)
    m.warnings.append(NOTE)


def _is_tensors(f: h5py.File) -> bool:
    return "components/object/tensors" in f


def _unlinked_object(f: h5py.File) -> str | None:
    """The group that holds the object's ``amp`` and ``phase``."""
    for role in ("optimized", "fixed"):
        if f"components/object/{role}/amp" in f:
            return f"components/object/{role}"
    return None


def _is_unlinked(f: h5py.File) -> bool:
    return "provenance" in f and "components/object/derived/amp" not in f \
        and _unlinked_object(f) is not None


def current_params(params: dict) -> dict:
    """The params under the names of the current v2 (added next to the ones they had)."""
    out = copy.deepcopy(params)
    old = out.pop("model", None)  # model.probe, model.object, ... are top-level now
    if isinstance(old, dict):
        out = {**old, **out}
    for path, names in RENAMED.items():
        if h5.nested(out, path) is not None:
            continue
        value = next((v for v in (h5.nested(out, n) for n in names) if v is not None), None)
        if value is not None:
            _put(out, path, value)
    return out


def _put(d: dict, dotted: str, value: Any) -> None:
    *parents, last = dotted.split(".")
    for part in parents:
        if not isinstance(d.get(part), dict):
            d[part] = {}
        d = d[part]
    d[last] = value


# ---------------------------------------------------------------- the "tensors" layout
def _read_tensors(f: h5py.File, m: _model.ReconModel, arrays: bool) -> None:
    saved = h5.read_group(f["params"]) if "params" in f else {}
    m.params = saved
    m.params_text = _as_text(saved)
    m.ptyrad_version = h5.get(f, "ptyrad_version")
    m.niter = _model._int(h5.get(f, "niter"))
    m.avg_iter_t = _model._float(h5.get(f, "avg_iter_t"))
    m.indices = _model._array(f, "indices")
    m.provenance = {"git": h5.get(f, "ptyrad_git"), "lineage": _model._provenance(f)}

    obj, prb, pos = (f"components/{c}/tensors" for c in ("object", "probe", "positions"))
    m.obj_amp = _model._object_array(f, f"{obj}/amp", arrays)
    m.obj_phase = _model._object_array(f, f"{obj}/phase", arrays)
    m.obj_tilts = _model._array(f, f"{obj}/tilts", np.float32)
    m.slice_thickness = _model._float(h5.get(f, f"{obj}/thickness"))
    m.probe = _model._probe(f, f"{prb}/modes" if f"{prb}/modes" in f else f"{prb}/pixels")
    m.crop_pos = _model._array(f, f"{pos}/crop_pos")
    m.pos_shifts = _model._array(f, f"{pos}/shifts", np.float32)
    m.init_pos_shifts = _model._array(f, f"{pos}/init_shifts", np.float32)

    m.components = {name: _component(g) for name, g in f["components"].items()}
    om, pm, posm = (m.components.get(k, {}).get("config", {})
                    for k in ("object", "probe", "positions"))
    m.omode_occu = _model._array(f, "components/object/meta/omode_occu", np.float64)
    m.object_type = _model._type_name(om.get("type"), "Object") or m.object_type
    m.probe_type = _model._type_name(pm.get("type"), "Probe") or m.probe_type
    m.n_scan_slow = _model._int(posm.get("n_scan_slow"))
    m.n_scan_fast = _model._int(posm.get("n_scan_fast"))
    waves = pm.get("aberrations") or {}
    m.aberrations = [_model._shift_last(waves[k]) for k in sorted(waves, key=_model._mode_key)]

    meta = h5.get(f, "model_meta", {}) or {}
    m.dx = _model._float(meta.get("dx"))
    m.dk = _model._float(meta.get("dk"))
    m.lambd = _model._float(meta.get("lambd"))
    m.conv_angle = _model._float(meta.get("conv_angle"))
    m.scan_affine = meta.get("scan_affine")
    m.probe_int_sum = _model._float(meta.get("probe_int_sum"))
    m.random_seed = meta.get("random_seed")

    m.batch_losses = h5.get(f, "batch_losses", {}) or {}
    m.avg_losses = h5.get(f, "avg_losses", {}) or {}
    if "history" in f:
        m.history = _model._history(f["history"])
        for name in ("probe_aberr_iters", "warp_rms_iters"):
            table = h5.get(f, f"history/{name}")
            if table:
                m.history[name] = {k: np.asarray(v) for k, v in table.items()}

    for name, component in m.components.items():
        for role in ("optimized", "fixed"):
            for key in component[role]:
                if f"{name}.{key}" not in _model.READ_TENSORS:
                    ds = f[f"components/{name}/tensors/{key}"]
                    m.extra_tensors[f"{name}.{key}"] = h5.ArrayInfo(
                        ds.name, tuple(ds.shape), str(ds.dtype))


def _component(g: h5py.Group) -> dict:
    """``{config, optimized, fixed, derived}`` of a component, as the current layout has it:
    a tensor was learned if its spec has a learning rate and a first iteration."""
    out: dict = {"config": h5.read_group(g["meta"]) if "meta" in g else {},
                 "optimized": {}, "fixed": {}, "derived": {}}
    specs = h5.read_group(g["param_specs"]) if "param_specs" in g else {}
    tensors = h5.read_group(g["tensors"]) if "tensors" in g else {}
    for key, value in tensors.items():
        spec = specs.get(key) or {}
        learned = bool(spec.get("lr")) and spec.get("start_iter") is not None
        role = "derived" if key == "modes" else "optimized" if learned else "fixed"
        out[role][key] = value
    return out


def _as_text(params: dict) -> str | None:
    """The params as saved, as YAML (the current v2 stores this text itself)."""
    import yaml

    def plain(v: Any) -> Any:
        if isinstance(v, dict):
            return {str(k): plain(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [plain(x) for x in v]
        if isinstance(v, np.ndarray):
            return plain(v.tolist())
        return v if v is None or isinstance(v, (bool, int, float, str)) else str(v)

    return yaml.safe_dump(plain(params), sort_keys=False) if params else None
