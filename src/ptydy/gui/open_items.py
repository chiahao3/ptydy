"""Files open side by side in an app (runs in the inspector, datasets in the data viewer):
in the order they were opened, each with a name that tells it apart from the others.

Items are any objects with ``path`` (a :class:`~pathlib.Path`), ``key`` (unique among the
open items) and ``label``; an item may set ``label_depth``, the number of path parts its
name starts with (default 1: the file or folder name).
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Generic, TypeVar

T = TypeVar("T")


class OpenItems(Generic[T]):
    def __init__(self):
        self.items: list[T] = []

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self):
        return iter(self.items)

    def find_key(self, key: str) -> T | None:
        return next((r for r in self.items if r.key == key), None)

    def add(self, item: T) -> T:
        if self.find_key(item.key) is not None:
            raise ValueError(f"{item.path} is open already")
        self.items.append(item)
        self.labels()
        return item

    def remove(self, item: T) -> T | None:
        """Drop ``item``; the one to show instead (the next, else the previous)."""
        i = self.items.index(item)
        self.items.pop(i)
        self.labels()
        if not self.items:
            return None
        return self.items[min(i, len(self.items) - 1)]

    def move(self, src: int, dst: int) -> None:
        self.items.insert(dst, self.items.pop(src))

    def step(self, item: T, n: int) -> T:
        i = self.items.index(item)
        return self.items[(i + n) % len(self.items)]

    def labels(self) -> list[str]:
        """The names to show: the folder or file name, with as many parent folders as it
        takes to tell items of the same name apart (``a/run``, ``b/run``)."""
        depth = {r: min(getattr(r, "label_depth", 1), len(r.path.parts)) for r in self.items}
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

    def _deep_labels(self) -> dict[T, str]:
        """Every item's path to the depth of the deepest label, so that items are
        compared on the same folders."""
        depth = max((len(Path(r.label).parts) for r in self.items), default=1)
        return {r: "/".join(r.path.parts[-depth:]) for r in self.items}

    def _common_tokens(self) -> set[str]:
        if len(self.items) < 2:
            return set()
        return set.intersection(*({t for t in re.split(r"[_/]", s) if t}
                                  for s in self._deep_labels().values()))

    def short_labels(self) -> dict[T, str]:
        """What tells each item apart: its label without the ``_`` / ``/`` separated
        tokens all open items share (PtyRAD names its folders after the settings, so runs
        of one study differ in a token or two). The whole label when one item is open,
        or when nothing is left."""
        common = self._common_tokens()
        deep = self._deep_labels()
        out = {}
        for r in self.items:
            rest = [t for t in re.split(r"[_/]", deep[r]) if t and t not in common]
            out[r] = "_".join(rest) if rest else r.label
        return out

    def label_segments(self, item: T) -> list[tuple[str, bool]]:
        """The item's name, at the depth the items are compared on (as
        :meth:`short_labels`), cut into ``(text, differs)`` pieces, separators kept,
        ``differs`` True for the tokens not all open items share (to highlight them)."""
        common = self._common_tokens()
        if not common:
            return [(item.label, False)]
        out: list[tuple[str, bool]] = []
        for piece in re.split(r"([_/])", self._deep_labels()[item]):
            differs = bool(piece) and piece not in "_/" and piece not in common
            if out and out[-1][1] == differs:
                out[-1] = (out[-1][0] + piece, differs)
            elif piece:
                out.append((piece, differs))
        return out


def path_key(path: Path) -> str:
    try:
        return str(Path(path).resolve())
    except OSError:
        return str(Path(path).absolute())
