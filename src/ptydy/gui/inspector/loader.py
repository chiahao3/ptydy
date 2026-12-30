"""Reading model files off the GUI thread, through the model cache.

:meth:`ModelLoader.request` returns a cached model at once, or starts reading it in the
thread pool and emits :attr:`ModelLoader.loaded` when done. Only what is on screen is
waited for:

- a request says which object arrays it needs (the phase alone for most views: half the
  file); a cached model without them is completed, not read again
- the newest request wins: a read nobody waits for any more (the iterations a dragged
  slider passed, files read ahead) is stopped, so the network or disk serves the one on
  screen
- :meth:`ModelLoader.prefetch` reads a few files ahead (the neighbouring iterations)
- the images the views will draw (:attr:`ModelLoader.images`) are computed in the same
  background job, so showing the model costs the GUI thread little
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING

from PySide6 import QtCore

from ...recon.cache import ModelCache
from ..workers import run_async

if TYPE_CHECKING:
    from ...recon.model import ReconModel

MAX_PREFETCH = 2
OBJECT_ARRAYS = ("phase", "amp")
"""As :data:`ptydy.recon.model.OBJECT_ARRAYS` (h5py is imported with the first read)."""


class _Read:
    """One file being read."""

    def __init__(self, arrays: set[str], ahead: bool, extra: bool = False):
        self.arrays = arrays
        self.ahead = ahead
        """Read ahead: nothing on screen waits for it."""
        self.extra = extra
        """The rest of a model already shown (:meth:`ModelLoader.complete`)."""
        self.cancel = threading.Event()


class ModelLoader(QtCore.QObject):
    loaded = QtCore.Signal(str, object)
    """``(path, ReconModel)``."""
    failed = QtCore.Signal(str, str)
    """``(path, message)``; e.g. a file still being written (asked again on the next
    refresh)."""

    def __init__(self, cache: ModelCache | None = None, parent=None):
        super().__init__(parent)
        self.cache = ModelCache() if cache is None else cache  # an empty one is falsy
        self._in_flight: dict[str, _Read] = {}
        self.images: Callable[[], list[tuple]] = list
        """Gives the arguments of the :func:`.views.prepare` calls to make in the
        background once a model is read (asked when the read starts)."""
        self.reads = 0
        """Files read so far (cache misses), for tests and benchmarks."""
        self._params: dict[tuple[str, str], dict] = {}
        """The params of each run (folder, series stem): read once, then passed to
        ``open_model`` (every save of a run has the same params)."""
        self.params_shared = 0

    def cached(self, path, arrays=()) -> ReconModel | None:
        """The model if it is in the cache with these object arrays."""
        m = self.cache.get(path)
        return m if m is not None and m.has(arrays) else None

    def busy(self) -> bool:
        return bool(self._in_flight)

    def request(self, path, arrays=("phase",)) -> ReconModel | None:
        """The model if cached with ``arrays``; otherwise ``None`` and :attr:`loaded`
        follows. This one is wanted on screen: a read nobody waits for any more stops, and
        so do those ahead unless they were on the way here (``path`` is one of them)."""
        path = str(path)
        m = self.cached(path, arrays)
        jump = m is None and path not in self._in_flight
        for p, read in list(self._in_flight.items()):
            if p != path and (jump or not read.ahead or read.extra):
                self._stop(p)
        if m is not None:
            return m
        self._start(path, arrays, ahead=False)
        return None

    def request_too(self, path, arrays=("phase",)) -> ReconModel | None:
        """As :meth:`request` for a second model the view on screen waits for (the previous
        save); stops nothing."""
        path = str(path)
        m = self.cached(path, arrays)
        if m is None:
            self._start(path, arrays, ahead=False)
        return m

    def complete(self, path) -> None:
        """Read the object arrays a cached model does not have yet, in case they are asked
        for next; the next :meth:`request` for another model stops it."""
        path = str(path)
        if path not in self._in_flight and self.cached(path, OBJECT_ARRAYS) is None:
            self._start(path, OBJECT_ARRAYS, ahead=True, extra=True)

    def prefetch(self, paths, arrays=("phase",)) -> None:
        """Read ``paths`` ahead, a few at a time, while the cache has room for them next to
        the model on screen (``arrays`` empty: all but the object, always read)."""
        for p in paths:
            p = str(p)
            ahead = sum(r.ahead and bool(r.arrays) for r in self._in_flight.values())
            if arrays and (ahead >= MAX_PREFETCH
                           or (ahead + 2) * self.cache.largest > self.cache.budget):
                return
            if p not in self._in_flight and self.cached(p, arrays) is None:
                self._start(p, arrays, ahead=True)

    def stop(self) -> None:
        """Give up every read (the window closes)."""
        for path in list(self._in_flight):
            self._stop(path)

    def _stop(self, path: str) -> None:
        self._in_flight.pop(path).cancel.set()

    def _start(self, path: str, arrays, ahead: bool, extra: bool = False) -> None:
        read = self._in_flight.get(path)
        if read is not None:
            read.ahead = read.ahead and ahead
            read.arrays.update(arrays)  # _done reads what came too late for the job
            return
        read = self._in_flight[path] = _Read(set(arrays), ahead, extra)
        model = self.cache.get(path)
        params = self._params.get(_run_key(path))
        if model is None and params is not None:
            self.params_shared += 1
        run_async(_read, path, model, params, read, self.images(),
                  on_done=lambda m, new=model is None: self._done(path, read, m, new),
                  on_error=lambda msg: self._failed(path, read, msg))

    def _done(self, path: str, read: _Read, model: ReconModel | None, new: bool) -> None:
        if model is None or self._in_flight.get(path) is not read:
            return  # stopped
        del self._in_flight[path]
        self.reads += new
        self._params.setdefault(_run_key(path), model.params)
        self.cache.put(path, model)
        if not model.has(read.arrays):  # asked for more meanwhile
            self._start(path, read.arrays, read.ahead)
            return
        self.loaded.emit(path, model)

    def _failed(self, path: str, read: _Read, message: str) -> None:
        from ...recon.model import NotAPtyradModel

        if self._in_flight.get(path) is not read:
            return
        del self._in_flight[path]
        last = message.strip().splitlines()[-1] if message.strip() else "unknown error"
        last = last.removeprefix(f"{NotAPtyradModel.__module__}.{NotAPtyradModel.__name__}: ")
        self.failed.emit(path, f"{Path(path).name}: {last}")


def _read(path: str, model: ReconModel | None, params: dict | None, read: _Read,
          images: list[tuple]) -> ReconModel | None:
    """In the thread pool: the model at ``path`` with ``read.arrays`` (``model``: read
    before, without them); ``None`` if the read was stopped."""
    from ...recon import views
    from ...recon.h5 import Cancelled
    from ...recon.model import open_model

    arrays = set(read.arrays)
    try:
        if read.cancel.is_set():
            return None
        if model is None:
            model = open_model(path, arrays=False, params=params)
        model.load(sorted(arrays), read.cancel)
        for args in images:
            if read.cancel.is_set():
                return None
            if arrays.issuperset(views.ARRAYS[args[0]]):
                try:
                    views.prepare(model, *args)
                except Exception:  # the view that draws it reports what is wrong
                    break
    except Cancelled:
        return None
    return model


def _run_key(path: str) -> tuple[str, str]:
    """(folder, series stem) of a model file: ``model_iter0010.hdf5`` -> ``(dir, "model")``."""
    from ...recon.folder import split_iter

    p = Path(path)
    parts = split_iter(p)
    return str(p.parent), parts[0] if parts else p.stem
