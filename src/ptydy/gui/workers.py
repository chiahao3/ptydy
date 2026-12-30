"""Run slow work (file reads, alignment, map computation) off the GUI thread."""

from __future__ import annotations

import traceback
from collections.abc import Callable

from PySide6 import QtCore


class _Signals(QtCore.QObject):
    done = QtCore.Signal(object)
    error = QtCore.Signal(str)
    progress = QtCore.Signal(int, int)


class Worker(QtCore.QRunnable):
    """``fn(*args, progress=cb, **kwargs)`` in the global thread pool.

    If ``fn`` accepts a ``progress`` keyword it receives a ``progress(i, n)`` callback
    that emits :attr:`signals.progress` (pass ``with_progress=True``).
    """

    def __init__(self, fn: Callable, *args, with_progress: bool = False, **kwargs):
        super().__init__()
        self.fn, self.args, self.kwargs = fn, args, kwargs
        self.signals = _Signals()
        self.dropped = False
        """Its callbacks are not called any more (:func:`finish_all`)."""
        if with_progress:
            self.kwargs["progress"] = lambda i, n: self.signals.progress.emit(i, n)

    def run(self) -> None:
        try:
            out = self.fn(*self.args, **self.kwargs)
        except Exception:  # report everything to the GUI
            self.signals.error.emit(traceback.format_exc())
        else:
            self.signals.done.emit(out)


_ACTIVE: set[Worker] = set()


def run_async(
    fn: Callable,
    *args,
    on_done: Callable | None = None,
    on_error: Callable | None = None,
    on_progress: Callable | None = None,
    **kwargs,
) -> Worker:
    """Start ``fn`` in the thread pool; callbacks run on the GUI thread."""
    w = Worker(fn, *args, with_progress=on_progress is not None, **kwargs)
    _ACTIVE.add(w)

    def finish(*_):
        """After the callbacks: let go of the arguments and the callbacks (the signals'
        connections would keep them, e.g. a closed dataset, alive for good)."""
        _ACTIVE.discard(w)
        w.fn, w.args, w.kwargs = None, (), {}
        w.signals.deleteLater()

    def unless_dropped(callback: Callable) -> Callable:
        if isinstance(getattr(callback, "__self__", None), QtCore.QObject):
            return callback  # Qt disconnects a method when its object is deleted
        return lambda *a: None if w.dropped else callback(*a)

    if on_done:
        w.signals.done.connect(unless_dropped(on_done))
    if on_error:
        w.signals.error.connect(unless_dropped(on_error))
    if on_progress:
        w.signals.progress.connect(unless_dropped(on_progress))
    w.signals.done.connect(finish)  # last: slots run in the order they were connected
    w.signals.error.connect(finish)
    w.setAutoDelete(False)
    QtCore.QThreadPool.globalInstance().start(w)
    return w


def finish_all(timeout_ms: int) -> None:
    """The window closes: wait for the workers and drop their results, which would reach
    widgets already deleted."""
    wait_all(timeout_ms)
    for w in _ACTIVE:
        w.dropped = True


def wait_all(timeout_ms: int = 60000) -> bool:
    """Block until all workers finish (used by tests and on exit)."""
    return QtCore.QThreadPool.globalInstance().waitForDone(timeout_ms)
