"""Plugins: how they are found, and the contract between a plugin and ptydy.

An *app* is one entry on the left rail (:class:`~ptydy.gui.apps.PipelineApp`). A *plugin*
is a module or package that adds apps to the rail and / or controls to the data viewer.

ptydy loads every module of the ``ptydy_plugins`` namespace package. A module gets there

- from a pip package that ships ``ptydy_plugins/<name>/`` (or ``ptydy_plugins/<name>.py``)
- from the user's own folder, ``~/.ptydy/ptydy_plugins/`` (``PTYDY_HOME`` replaces
  ``~/.ptydy``); one ``.py`` file is enough

``ptydy_plugins`` itself must not have an ``__init__.py``: it would hide the plugins of all
other packages.

The module defines one of

- ``App``: a :class:`~ptydy.gui.apps.PipelineApp` subclass, created without arguments and
  put on the rail
- ``Plugin``: a class created as ``Plugin(host=viewer)``, where ``viewer`` is the
  :class:`~ptydy.gui.viewer.DataViewer`, for plugins that work on the open dataset. It puts
  its everyday controls in a group of the viewer's ribbon (``host.add_ribbon_group``) and,
  if it has a larger workspace, adds an app (``host.add_app``). It does not add to the main
  menu, which holds ptydy-wide options only.

Optional attributes and methods:

- ``plugin_id``, ``display_name`` (``Plugin``): its identifier and its name for the user
- ``requires`` (both): import names it needs (e.g. ``("torch", "fast_acbf")``); when one is
  missing it is not loaded and the viewer's ribbon shows its name with *Not installed*,
  which opens ``install_hint`` (say there how to install what is missing)
- ``post_init()`` (``Plugin``): called after all plugins are loaded
- ``close()`` (``Plugin``): called when the window closes

A plugin that fails to import or to start is named in the viewer's ribbon, with a button
that shows the error; the others load.

Plugins use only the "plugin host API" of the viewer:
``datacube``, ``signal_datacube_changed`` (also emitted with ``datacube = None`` when the
dataset is closed), ``calibration_changed``, ``get_diffraction_detector()``,
``get_virtual_image_detector()``, ``set_virtual_image()``, ``set_diffraction_image()``,
``set_result_image()``, ``set_result_scaling()``, ``set_detector_shape()``,
``open_calibration()``, ``set_calibration_changed()``, ``add_ribbon_group()``,
``add_app()``, ``show_app()``, ``plugin_settings()``, ``add_export_metadata()`` (save what
the plugin found with an exported dataset) and ``statusBar()``.

Classes registered under the older ``ptydy.plugins`` entry points still load, as ``Plugin``.

Set ``PTYDY_NO_PLUGINS=1`` to start without plugins.
"""

from __future__ import annotations

import importlib
import importlib.metadata
import importlib.util
import os
import pkgutil
import sys
import traceback
from pathlib import Path
from typing import Any

from .apps import PipelineApp

NAMESPACE = "ptydy_plugins"
ENTRY_POINT_GROUP = "ptydy.plugins"
"""The older way to register a plugin; still read."""
BUILTIN = {"fast_acbf": "ptydy.plugins.fast_acbf:FastAcbfPlugin"}


def user_folder() -> Path:
    """The user's own plugins: each module in it is loaded."""
    return Path(os.environ.get("PTYDY_HOME") or Path.home() / ".ptydy") / NAMESPACE


def _namespace_path() -> tuple[list[str], str | None]:
    """The folders of the ``ptydy_plugins`` namespace, and what is wrong with it if
    anything."""
    folder = user_folder()
    if folder.is_dir() and str(folder.parent) not in sys.path:
        sys.path.append(str(folder.parent))
    importlib.invalidate_caches()
    try:
        package = importlib.import_module(NAMESPACE)
    except ModuleNotFoundError as exc:
        if exc.name == NAMESPACE:
            return [], None  # no plugins at all
        raise
    problem = None
    if getattr(package, "__file__", None):
        problem = (f"{package.__file__} hides the plugins of other packages: "
                   f"{NAMESPACE} must not have an __init__.py")
    return list(package.__path__), problem


def discover() -> dict[str, str]:
    """``name -> "module:Class"`` (entry points) or ``"module"`` (the namespace package)
    for every plugin found."""
    found = dict(BUILTIN)
    try:
        for ep in importlib.metadata.entry_points(group=ENTRY_POINT_GROUP):
            found[ep.name] = ep.value
    except Exception:
        traceback.print_exc()
    try:
        path, _ = _namespace_path()
        for m in pkgutil.iter_modules(path):
            found[m.name] = f"{NAMESPACE}.{m.name}"
    except Exception:
        traceback.print_exc()
    return found


def _import(target: str):
    """The ``App`` or ``Plugin`` class of a target of :func:`discover`."""
    module_name, _, attr = target.partition(":")
    module = importlib.import_module(module_name)
    if attr:
        return getattr(module, attr)
    for name in ("Plugin", "App"):
        cls = getattr(module, name, None)
        if cls is not None:
            return cls
    raise AttributeError(f"{module_name} defines neither App nor Plugin")


def missing_requirements(cls) -> list[str]:
    return [m for m in getattr(cls, "requires", ()) if importlib.util.find_spec(m) is None]


def plugin_name(plugin) -> str:
    """The name to show for a loaded ``Plugin`` object: its ``display_name``, else the
    name of its module."""
    return getattr(plugin, "display_name", "") or type(plugin).__module__.split(".")[-1]


def load_plugins(host) -> list[Any]:
    """Load every plugin into ``host`` (the data viewer); returns the ``Plugin`` objects.
    An ``App`` belongs to the main window, which shuts it down."""
    if os.environ.get("PTYDY_NO_PLUGINS"):
        return []
    loaded = []
    for name, target in sorted(discover().items()):
        title = name
        try:
            cls = _import(target)
            title = getattr(cls, "display_name", "") or getattr(cls, "title", "") or name
            missing = missing_requirements(cls)
            if missing:
                _add_unavailable(host, name, title, "Not installed",
                                 getattr(cls, "install_hint", f"Needs {', '.join(missing)}"))
                continue
            if isinstance(cls, type) and issubclass(cls, PipelineApp):
                host.add_app(cls())
            else:
                loaded.append(cls(host=host))
        except Exception as exc:
            print(f"ptydy: plugin {name} ({target}) failed to load", file=sys.stderr)
            traceback.print_exc()
            _add_unavailable(host, name, title, "Failed to load",
                             f"{target}: {type(exc).__name__}: {exc}")
    try:
        _, problem = _namespace_path()
    except Exception:
        problem = None  # already reported by discover()
    if problem:
        print(f"ptydy: {problem}", file=sys.stderr)
        _add_unavailable(host, NAMESPACE, "Plugins", "Some are hidden", problem)
    for plugin in loaded:
        post = getattr(plugin, "post_init", None)
        if post is not None:
            try:
                post()
            except Exception:
                traceback.print_exc()
    return loaded


def _add_unavailable(host, key: str, title: str, label: str, hint: str) -> None:
    """A ribbon entry for a plugin that is not there; its button (and tooltip) says why."""
    from PySide6 import QtCore, QtWidgets

    from .widgets.ribbon import RibbonGroup

    def explain():
        box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Icon.Information, title, hint,
                                    parent=group.window())
        box.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        # selectable, so that a command or an error can be copied
        box.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
                                    | QtCore.Qt.TextInteractionFlag.TextSelectableByKeyboard)
        box.setAttribute(QtCore.Qt.WidgetAttribute.WA_DeleteOnClose)
        box.open()

    group = RibbonGroup(title)
    group.add_button(f"{label}…", explain)
    group.setToolTip(hint)
    host.add_ribbon_group(f"unavailable:{key}", group)
