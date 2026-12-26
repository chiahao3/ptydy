"""Reading model files off the GUI thread, through the model cache.

:meth:`ModelLoader.request` returns a cached model at once, or starts reading it in the
thread pool and emits :attr:`ModelLoader.loaded` when done. A path is read once at a
time however often it is asked for; :meth:`ModelLoader.prefetch` reads a few files ahead
(the next iterations while playing) without crowding out the one on screen.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from PySide6 import QtCore

from ...recon.cache import ModelCache
from ..workers import run_async

if TYPE_CHECKING:
    from ...recon.model import ReconModel

MAX_PREFETCH = 2


class ModelLoader(QtCore.QObject):
    loaded = QtCore.Signal(str, object)
    """``(path, ReconModel)``."""
    failed = QtCore.Signal(str, str)
    """``(path, message)``; e.g. a file still being written (asked again on the next
    refresh)."""

    def __init__(self, cache: ModelCache | None = None, parent=None):
        super().__init__(parent)
        self.cache = cache or ModelCache()
        self._in_flight: set[str] = set()
        self._prefetching: set[str] = set()
        self.reads = 0
        """Files read so far (cache misses), for tests and benchmarks."""
        self._params: dict[tuple[str, str], dict] = {}
        """The params of each run (folder, series stem): read once, then passed to
        ``open_model`` (every save of a run has the same params)."""
        self.params_shared = 0

    def cached(self, path) -> ReconModel | None:
        return self.cache.get(path)

    def busy(self) -> bool:
        return bool(self._in_flight)

    def request(self, path) -> ReconModel | None:
        """The model if cached; otherwise ``None`` and :attr:`loaded` follows."""
        path = str(path)
        m = self.cache.get(path)
        if m is not None:
            return m
        self._prefetching.discard(path)  # now wanted on screen
        self._start(path)
        return None

    def prefetch(self, paths) -> None:
        for p in paths:
            p = str(p)
            if len(self._prefetching) >= MAX_PREFETCH:
                return
            if p in self._in_flight or self.cache.get(p) is not None:
                continue
            self._prefetching.add(p)
            self._start(p)

    def _start(self, path: str) -> None:
        if path in self._in_flight:
            return
        from ...recon.model import open_model

        self._in_flight.add(path)
        params = self._params.get(_run_key(path))
        if params is not None:
            self.params_shared += 1
        run_async(open_model, path, True, params,
                  on_done=lambda m, p=path: self._done(p, m),
                  on_error=lambda msg, p=path: self._failed(p, msg))

    def _done(self, path: str, model: ReconModel) -> None:
        self._in_flight.discard(path)
        self._prefetching.discard(path)
        self.reads += 1
        self._params.setdefault(_run_key(path), model.params)
        self.cache.put(path, model)
        self.loaded.emit(path, model)

    def _failed(self, path: str, message: str) -> None:
        from ...recon.model import NotAPtyradModel

        self._in_flight.discard(path)
        self._prefetching.discard(path)
        last = message.strip().splitlines()[-1] if message.strip() else "unknown error"
        last = last.removeprefix(f"{NotAPtyradModel.__module__}.{NotAPtyradModel.__name__}: ")
        self.failed.emit(path, f"{Path(path).name}: {last}")


def _run_key(path: str) -> tuple[str, str]:
    """(folder, series stem) of a model file: ``model_iter0010.hdf5`` -> ``(dir, "model")``."""
    from ...recon.folder import split_iter

    p = Path(path)
    parts = split_iter(p)
    return str(p.parent), parts[0] if parts else p.stem
