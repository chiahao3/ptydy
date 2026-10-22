"""Task plugins: discovery and the contract between a plugin and the data viewer.

A plugin is a class registered under the ``ptydy.plugins`` entry-point group::

    [project.entry-points."ptydy.plugins"]
    my_task = "my_package.plugin:MyTask"

It needs ``plugin_id`` and ``display_name`` attributes and is created as
``MyTask(host=viewer)``, where ``viewer`` is the :class:`~ptydy.gui.viewer.DataViewer`.
A plugin puts its everyday controls in a group of the viewer's ribbon
(``host.add_ribbon_group``) and, if it has a larger workspace, adds a pipeline app of its
own to the rail (``host.add_app``; see :mod:`ptydy.gui.apps`). It does not add to the main
menu, which holds ptydy-wide options only.

Optional attributes and methods:

- ``requires``: import names the plugin needs (e.g. ``("torch", "fast_acbf")``); when one
  is missing the plugin is not loaded and the ribbon shows its name, disabled, with
  ``install_hint`` as the tooltip
- ``post_init()``: called after all plugins are loaded
- ``close()``: called when the window closes

Plugins use only the "plugin host API" of the viewer:
``datacube``, ``signal_datacube_changed`` (also emitted with ``datacube = None`` when the
dataset is closed), ``calibration_changed``, ``get_diffraction_detector()``,
``get_virtual_image_detector()``, ``set_virtual_image()``, ``set_diffraction_image()``,
``set_result_image()``, ``set_result_scaling()``, ``set_detector_shape()``,
``open_calibration()``, ``set_calibration_changed()``, ``add_ribbon_group()``,
``add_app()``, ``show_app()``, ``plugin_settings()``, ``add_export_metadata()`` (save what
the task found with an exported dataset) and ``statusBar()``.

Set ``PTYDY_NO_PLUGINS=1`` to start without plugins.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import os
import traceback
from typing import Any

ENTRY_POINT_GROUP = "ptydy.plugins"
BUILTIN = {"fast_acbf": "ptydy.plugins.fast_acbf:FastAcbfPlugin"}
"""Built-in plugins, used when running from a source tree that was not pip-installed."""


def discover() -> dict[str, str]:
    """``name -> "module:Class"`` for every registered plugin."""
    found = dict(BUILTIN)
    try:
        for ep in importlib.metadata.entry_points(group=ENTRY_POINT_GROUP):
            found[ep.name] = ep.value
    except Exception:
        traceback.print_exc()
    return found


def _import(target: str):
    module, _, attr = target.partition(":")
    return getattr(importlib.import_module(module), attr)


def missing_requirements(cls) -> list[str]:
    return [m for m in getattr(cls, "requires", ()) if importlib.util.find_spec(m) is None]


def load_plugins(host) -> list[Any]:
    if os.environ.get("PTYDY_NO_PLUGINS"):
        return []
    loaded = []
    for name, target in sorted(discover().items()):
        try:
            cls = _import(target)
        except Exception:
            print(f"ptydy: could not import plugin {name} ({target})")
            traceback.print_exc()
            continue
        title = getattr(cls, "display_name", name)
        missing = missing_requirements(cls)
        if missing:
            _add_unavailable(host, name, title,
                             getattr(cls, "install_hint", f"Needs {', '.join(missing)}"))
            continue
        try:
            plugin = cls(host=host)
        except Exception:
            print(f"ptydy: plugin {name} failed to start")
            traceback.print_exc()
            continue
        loaded.append(plugin)
    for plugin in loaded:
        post = getattr(plugin, "post_init", None)
        if post is not None:
            try:
                post()
            except Exception:
                traceback.print_exc()
    return loaded


def _add_unavailable(host, key: str, title: str, hint: str) -> None:
    """A disabled ribbon entry that says how to install a missing plugin."""
    from .widgets.ribbon import RibbonGroup

    group = RibbonGroup(title)
    b = group.add_button("Not installed")
    b.setEnabled(False)
    group.setToolTip(hint)
    host.add_ribbon_group(key, group)
