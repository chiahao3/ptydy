"""fast-acbf plugin: GPU-accelerated tcBF / acBF reconstruction of the open dataset.

Ported from py4D-browser-fast-acbf (same author). ``FastAcbfPlugin`` is registered under
the ``ptydy.plugins`` entry points; importing it does not import torch or fast-acbf
(they are loaded when a reconstruction starts). The Qt-free parts (``config``,
``calibration``, ``live_view.engine``) import without PySide6.
"""

from __future__ import annotations

try:
    from .plugin import FastAcbfPlugin
except ModuleNotFoundError as exc:  # headless use of the Qt-free modules
    if exc.name != "PySide6":
        raise
    __all__: list[str] = []
else:
    __all__ = ["FastAcbfPlugin"]
