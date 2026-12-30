"""The params tab: the params file PtyRAD ran with, with line numbers.

Two sources: the YAML that PtyRAD copied into the output folder (``copy_params``; the
file as written, comments included), and the params saved in the model file (the
validated params, defaults filled in), shown as YAML (v2 saves the YAML itself). The first is the default when the
folder has one.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
from PySide6 import QtWidgets

from ...recon import h5
from ..widgets.code_view import CodeView, FindBar
from ..widgets.image_pane import Segmented
from .common import Context, View, label

if TYPE_CHECKING:
    from ...recon.model import ReconModel


def plain(v):
    """Saved params as plain Python (for a YAML / JSON dump)."""
    if isinstance(v, dict):
        return {str(k): plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [plain(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, h5.ArrayInfo):
        return str(v)
    return v


def as_yaml(params: dict) -> str:
    try:
        import yaml

        return yaml.safe_dump(plain(params), sort_keys=False, default_flow_style=None,
                              width=100, allow_unicode=True)
    except ImportError:
        return json.dumps(plain(params), indent=2)


class ParamsView(View):
    title = "Params"

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        head = QtWidgets.QWidget()
        hl = QtWidgets.QHBoxLayout(head)
        hl.setContentsMargins(8, 4, 8, 4)
        self.source_buttons = Segmented([("Params file", "file"), ("Saved in the model", "model")],
                                        tips={"file": "The YAML PtyRAD copied into the output "
                                                      "folder, as written",
                                              "model": "The params in the model file on screen "
                                                       "(PtyRAD: validated, defaults filled "
                                                       "in; phaser: the plan its hook saved)"})
        self.source_buttons.picked.connect(self.set_source)
        self.path = label("", "paneInfo")
        self.path.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,
                                QtWidgets.QSizePolicy.Policy.Preferred)
        self.text = CodeView(yaml=True)
        self.find_bar = FindBar(self.text)
        hl.addWidget(self.source_buttons)
        hl.addSpacing(10)
        hl.addWidget(self.path, 1)
        hl.addWidget(self.find_bar)
        lay.addWidget(head)
        lay.addWidget(self.text, 1)
        self.source = "file"
        self.model: ReconModel | None = None
        self.ctx = Context()
        self._shown = None

    def show_model(self, model: ReconModel | None, ctx: Context) -> None:
        self.model, self.ctx = model, ctx
        self._render()

    def set_source(self, source: str) -> None:
        self.source = source
        self._render()

    def _render(self) -> None:
        folder = self.ctx.folder
        file = folder.params_path if folder is not None else None
        self.source_buttons.set_item_enabled("file", file is not None)
        self.source_buttons.set_item_enabled("model", self.model is not None)
        source = self.source
        if source == "file" and file is None:
            source = "model"
        if source == "model" and self.model is None:
            source = "file" if file is not None else None
        self.source_buttons.set_current(source)
        if source == "file":
            key = ("file", str(file), file.stat().st_mtime if file.exists() else 0)
            if key != self._shown:
                try:
                    text = file.read_text(errors="replace")
                except OSError as e:
                    text = f"# cannot read {file}: {e}"
                self.text.set_text(text, keep_position=key[:2] == (self._shown or ())[:2])
                self._shown = key
            self.path.setText(str(file))
        elif source == "model":
            key = ("model", self.model.path)
            if key != self._shown:
                self.text.set_text(self.model.params_text or as_yaml(self.model.params),
                                   keep_position=False)
                self._shown = key
            self.path.setText(f"params saved in {self.model.name} ({self.model.format_label})")
        else:
            self.text.clear()
            self._shown = None
            self.path.setText("No params file in this folder")
        self.path.setToolTip(self.path.text())

    def clear(self) -> None:
        self.model = None
        self.ctx = Context()
        self.text.clear()
        self._shown = None
        self.path.setText("")

    def restyle(self) -> None:
        self.text.restyle()
