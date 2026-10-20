"""The runs open in the inspector: one :class:`OpenRun` per model file or recon folder,
in the order they were opened, one of them on screen.

Each run keeps what is its own (its folder index, the iteration last shown, whether it
follows a live job, its status); everything the user set up on screen (tab, quantities,
colour maps, levels, zoom) belongs to the views and so carries over when switching.
Models live in the loader's cache, not here: a run that is not on screen pins no
arrays (:attr:`OpenRun.first` is dropped when switching away).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from ...recon.folder import ReconFolder, RunStatus
    from ...recon.model import ReconModel


@dataclass(eq=False)
class OpenRun:
    path: Path
    """The recon folder, or the model file when it is not in one."""
    folder: ReconFolder | None = None
    single: dict[int, Path] = field(default_factory=dict)
    """Iteration -> file for a lone model file (no recon folder)."""
    wanted: int | None = None
    """The iteration last shown."""
    following: bool = False
    status: RunStatus | None = None
    first: ReconModel | None = None
    """The first saved model, while the run is on screen."""
    format_label: str = ""
    label: str = ""
    """Name in a switcher, unique among the open runs (see :meth:`OpenRuns.labels`)."""

    def __post_init__(self):
        self.path = Path(self.path)
        self.key = _key(self.path)
        self.label = self.label or self.path.name

    @property
    def iterations(self) -> list[int]:
        if self.folder is not None:
            return self.folder.iterations
        return sorted(self.single)

    def model_path(self, iteration: int) -> Path:
        if self.folder is not None:
            return self.folder.model_path(iteration)
        return self.single[iteration]

    def model_paths(self) -> list[Path]:
        return [self.model_path(i) for i in self.iterations]


class OpenRuns:
    def __init__(self):
        self.items: list[OpenRun] = []

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self):
        return iter(self.items)

    def find(self, path) -> OpenRun | None:
        k = _key(Path(path))
        return next((r for r in self.items if r.key == k), None)

    def add(self, run: OpenRun) -> OpenRun:
        if self.find(run.path) is not None:
            raise ValueError(f"{run.path} is open already")
        self.items.append(run)
        self.labels()
        return run

    def remove(self, run: OpenRun) -> OpenRun | None:
        """Drop ``run``; the one to show instead (the next, else the previous)."""
        i = self.items.index(run)
        self.items.pop(i)
        self.labels()
        if not self.items:
            return None
        return self.items[min(i, len(self.items) - 1)]

    def move(self, src: int, dst: int) -> None:
        self.items.insert(dst, self.items.pop(src))

    def step(self, run: OpenRun, n: int) -> OpenRun:
        i = self.items.index(run)
        return self.items[(i + n) % len(self.items)]

    def labels(self) -> list[str]:
        """The names to show: the folder or file name, with as many parent folders as it
        takes to tell runs of the same name apart (``a/run``, ``b/run``)."""
        depth = {r: 1 for r in self.items}
        for _ in range(8):
            names = {r: "/".join(r.path.parts[-depth[r]:]) for r in self.items}
            clash = [r for r in self.items
                     if sum(names[q] == names[r] for q in self.items) > 1]
            if not clash:
                break
            for r in clash:
                depth[r] = min(depth[r] + 1, len(r.path.parts))
        for r in self.items:
            r.label = "/".join(r.path.parts[-depth[r]:])
        return [r.label for r in self.items]

    def _deep_labels(self) -> dict[OpenRun, str]:
        """Every run's path to the depth of the deepest label, so that runs are compared
        on the same folders."""
        depth = max((len(Path(r.label).parts) for r in self.items), default=1)
        return {r: "/".join(r.path.parts[-depth:]) for r in self.items}

    def _common_tokens(self) -> set[str]:
        if len(self.items) < 2:
            return set()
        return set.intersection(*({t for t in re.split(r"[_/]", s) if t}
                                  for s in self._deep_labels().values()))

    def short_labels(self) -> dict[OpenRun, str]:
        """What tells each run apart: its label without the ``_`` / ``/`` separated
        tokens all open runs share (PtyRAD names its folders after the settings, so runs
        of one study differ in a token or two). The whole label when one run is open,
        or when nothing is left."""
        common = self._common_tokens()
        deep = self._deep_labels()
        out = {}
        for r in self.items:
            rest = [t for t in re.split(r"[_/]", deep[r]) if t and t not in common]
            out[r] = "_".join(rest) if rest else r.label
        return out

    def label_segments(self, run: OpenRun) -> list[tuple[str, bool]]:
        """The run's name, at the depth the runs are compared on (as
        :meth:`short_labels`), cut into ``(text, differs)`` pieces, separators kept,
        ``differs`` True for the tokens not all open runs share (to highlight them)."""
        common = self._common_tokens()
        if not common:
            return [(run.label, False)]
        out: list[tuple[str, bool]] = []
        for piece in re.split(r"([_/])", self._deep_labels()[run]):
            differs = bool(piece) and piece not in "_/" and piece not in common
            if out and out[-1][1] == differs:
                out[-1] = (out[-1][0] + piece, differs)
            elif piece:
                out.append((piece, differs))
        return out


def carry_iteration(new: list[int], old: list[int], old_wanted: int | None) -> int | None:
    """The iteration to show on switching to a run with saved iterations ``new``, from one
    with ``old`` showing ``old_wanted``: the latest if the latest was on screen, else the
    same iteration, else the nearest saved one (the lower on a tie)."""
    if not new:
        return None
    if old_wanted is None or not old or old_wanted == old[-1]:
        return new[-1]
    if old_wanted in new:
        return old_wanted
    return min(new, key=lambda i: (abs(i - old_wanted), i))


def _key(path: Path) -> str:
    try:
        return str(path.resolve())
    except OSError:
        return str(path.absolute())
