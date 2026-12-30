"""A memory-bounded cache of read models, so flipping through iterations does not re-read
each file. Entries are keyed by path and modification time (a rewritten file is read
again) and evicted least-recently-used once their arrays exceed the budget; the most
recent entry is always kept, even alone over budget."""

from __future__ import annotations

import os
import threading
from collections import OrderedDict
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .model import ReconModel

ENV_BUDGET = "PTYDY_CACHE_MB"


def default_budget() -> int:
    """A quarter of the physical memory, between 512 MB and 6 GB (``PTYDY_CACHE_MB``
    overrides)."""
    env = os.environ.get(ENV_BUDGET)
    if env:
        try:
            return max(16, int(float(env))) * 2**20
        except ValueError:
            pass
    total = None
    try:
        total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (AttributeError, ValueError, OSError):
        try:
            import psutil

            total = psutil.virtual_memory().total
        except Exception:
            total = None
    if not total:
        return 2 * 2**30
    return int(min(max(total // 4, 512 * 2**20), 6 * 2**30))


def _key(path) -> tuple[str, float]:
    try:
        mtime = os.stat(path).st_mtime
    except OSError:
        mtime = -1.0
    return _resolved(str(path)), mtime


@lru_cache(maxsize=8192)
def _resolved(path: str) -> str:
    """The real path, looked up once: every folder in it is a request on a network mount."""
    return str(Path(path).resolve())


class ModelCache:
    def __init__(self, budget_bytes: int | None = None):
        self.budget = int(budget_bytes if budget_bytes is not None else default_budget())
        self._items: OrderedDict[str, tuple[float, ReconModel]] = OrderedDict()
        self._lock = threading.Lock()

    def __len__(self) -> int:
        return len(self._items)

    @property
    def nbytes(self) -> int:
        with self._lock:
            return sum(m.nbytes for _, m in self._items.values())

    @property
    def largest(self) -> int:
        """Bytes of the largest model held (0 when empty)."""
        with self._lock:
            return max((m.nbytes for _, m in self._items.values()), default=0)

    def get(self, path) -> ReconModel | None:
        name, mtime = _key(path)
        with self._lock:
            item = self._items.get(name)
            if item is None:
                return None
            if item[0] != mtime:
                del self._items[name]
                return None
            self._items.move_to_end(name)
            return item[1]

    def __contains__(self, path) -> bool:
        return self.get(path) is not None

    def put(self, path, model: ReconModel) -> None:
        name, mtime = _key(path)
        with self._lock:
            self._items[name] = (mtime, model)
            self._items.move_to_end(name)
            total = sum(m.nbytes for _, m in self._items.values())
            while total > self.budget and len(self._items) > 1:
                _, (_, old) = self._items.popitem(last=False)
                total -= old.nbytes

    def discard(self, path) -> None:
        """Forget ``path`` (a run that was closed)."""
        name, _ = _key(path)
        with self._lock:
            self._items.pop(name, None)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()
