"""Switching between the open runs, tab design.

One tab per open run between the ribbon and the run header, like documents in an
editor (:class:`~ptydy.gui.widgets.doc_tabs.DocumentTabs`): the tab says what tells the
run apart from the others open (the whole name when it is alone), with a dot in the
colour of its state; its tooltip has the path, format, state and iteration. Tabs close,
move (the order is the open runs' order) and a "+" after them opens more. The run header
under the tabs keeps the path and the numbers.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..widgets.doc_tabs import MAX_TAB_CHARS, DocumentTabs, TabItem  # noqa: F401
from .widgets import run_caption, state_icon

if TYPE_CHECKING:
    from .app import ResultInspector


class RunTabs(DocumentTabs):
    def __init__(self, ins: ResultInspector, parent=None):
        super().__init__(ins.open_menu, "Open another run next to these (model file, folder, "
                         "recent)", parent)
        self.ins = ins
        self.current_requested.connect(self._switch)
        self.close_requested.connect(self._close)
        self.moved.connect(lambda src, dst: self.ins.session.move(src, dst))
        ins.runs_changed.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        """Mirror the open runs (texts, states, the one on screen)."""
        ins = self.ins
        short = ins.session.short_labels()
        self.set_items([TabItem(run.key, short.get(run, run.label),
                                f"{run.path}\n{run_caption(run)}",
                                state_icon(run.status.state if run.status else None))
                        for run in ins.open_runs],
                       ins.current.key if ins.current is not None else None)

    def _run(self, key: str):
        return next((r for r in self.ins.open_runs if r.key == key), None)

    def _switch(self, key: str) -> None:
        run = self._run(key)
        if run is not None and run is not self.ins.current:
            self.ins.switch_to(run)

    def _close(self, key: str) -> None:
        run = self._run(key)
        if run is not None:
            self.ins.close_run(run)

    def restyle(self) -> None:
        super().restyle()
        if hasattr(self, "ins"):
            self.refresh()


RunSwitcher = RunTabs
