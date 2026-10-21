"""The runs open in the inspector: one :class:`OpenRun` per model file or recon folder,
in the order they were opened, one of them on screen.

Each run keeps what is its own (its folder index, the iteration last shown, whether it
follows a live job, its status); everything the user set up on screen (tab, quantities,
colour maps, levels, zoom) belongs to the views and so carries over when switching.
Models live in the loader's cache, not here: a run that is not on screen pins no
arrays (:attr:`OpenRun.first` is dropped when switching away).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from ..open_items import OpenItems, path_key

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


class OpenRuns(OpenItems[OpenRun]):
    def find(self, path) -> OpenRun | None:
        return self.find_key(_key(Path(path)))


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


_key = path_key
