"""Reading models in the background: what is read, and in which order."""

import threading

import numpy as np
import pytest

pytest.importorskip("PySide6")

from PySide6 import QtCore

from ptydy.gui.inspector.loader import ModelLoader
from ptydy.gui.workers import wait_all
from ptydy.recon import h5
from ptydy.recon.cache import ModelCache
from ptydy.recon.model import open_model
from ptydy.recon.synthetic import write_v2_model


@pytest.fixture
def files(tmp_path):
    return [str(write_v2_model(tmp_path / f"model_iter{i:04d}.hdf5", iteration=i))
            for i in (1, 2, 3, 4, 5)]


@pytest.fixture
def held(monkeypatch):
    """Object reads wait until the event is set, or until they are stopped."""
    go, read = threading.Event(), h5.read_array

    def slow(path, name, cancel=None):
        while not go.wait(0.005):
            if cancel is not None and cancel.is_set():
                raise h5.Cancelled
        return read(path, name, cancel)

    monkeypatch.setattr(h5, "read_array", slow)
    yield go
    go.set()
    wait_all()


def finish(qtbot, loader):
    qtbot.waitUntil(lambda: not loader.busy(), timeout=10000)


def test_a_newer_request_stops_the_older_reads(qtbot, files, held):
    """A slider dragged over five iterations reads the last one, not all five."""
    loader, got = ModelLoader(ModelCache()), []
    loader.loaded.connect(lambda path, m: got.append(path))
    for p in files:
        assert loader.request(p) is None
    held.set()
    finish(qtbot, loader)
    assert wait_all()
    QtCore.QCoreApplication.processEvents()
    assert got == [files[-1]] and loader.reads == 1


def test_a_read_ahead_that_is_asked_for_goes_on(qtbot, files, held):
    loader, got = ModelLoader(ModelCache()), []
    loader.loaded.connect(lambda path, m: got.append(path))
    loader.prefetch(files[1:4])
    reading = dict(loader._in_flight)
    assert list(reading) == files[1:3]  # two at a time
    loader.request(files[1])
    assert loader._in_flight == reading and not reading[files[1]].ahead
    loader.request(files[4])  # somewhere else: neither is of use
    assert list(loader._in_flight) == [files[4]]
    held.set()
    finish(qtbot, loader)
    assert got == [files[4]]


def test_arrays_asked_for_during_the_read_come_with_it(qtbot, files, held):
    loader = ModelLoader(ModelCache())
    loader.request(files[0])
    loader.request(files[0], ("phase", "amp"))
    held.set()
    with qtbot.waitSignal(loader.loaded, timeout=10000) as sig:
        pass
    assert sig.args[1].loaded and loader.reads == 1
    np.testing.assert_array_equal(sig.args[1].obj_amp, open_model(files[0]).obj_amp)


def test_no_read_ahead_without_room_for_it(qtbot, files):
    size = open_model(files[0]).nbytes
    loader = ModelLoader(ModelCache(budget_bytes=int(1.2 * size)))
    loader.request(files[0], ("phase", "amp"))
    finish(qtbot, loader)
    loader.prefetch([files[1]], ("phase", "amp"))  # would push out the model on screen
    assert not loader.busy()
    loader.prefetch([files[1]], ())  # without its object it is small
    assert loader.busy()
    finish(qtbot, loader)


def test_images_are_computed_in_the_background(qtbot, files):
    loader = ModelLoader(ModelCache())
    loader.images = lambda: [("phase", None, "sum", "scan"), ("amplitude", None, "mean", "scan")]
    loader.request(files[0])
    finish(qtbot, loader)
    m = loader.cached(files[0])
    assert list(m.derived) == [("object", "phase", None, "sum", "scan")]  # no amplitude read
    assert not m.has(["amp"])


def test_ortho_levels_are_computed_in_the_background(qtbot, files, monkeypatch):
    from ptydy.core.imaging import Scaling, stack_levels
    from ptydy.recon import views

    loader = ModelLoader()
    display = (Scaling.LINEAR, (0.5, 99.5))
    loader.images = lambda: [("phase", None, "ortho", "scan", *display)]
    with qtbot.waitSignal(loader.loaded) as got:
        loader.request(files[0])
    m = got.args[1]
    want = stack_levels(views.object_stack(m), 0.5, 99.5)
    monkeypatch.setattr(views, "stack_levels", None)  # kept: not computed again
    np.testing.assert_allclose(views.object_levels(m, "phase", None, "scan", *display), want)


def test_closing_the_window_ends_the_reads(qtbot, files, tmp_path, monkeypatch):
    """A thread still reading while Python shuts down crashes the process."""
    from ptydy.gui.main_window import MainWindow
    from ptydy.recon import model as model_module

    ini = QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.Format.IniFormat)
    w = MainWindow(settings=ini, load_plugins_=False)
    qtbot.addWidget(w)
    w.show()
    reading, ended = threading.Event(), []

    def slow(self, arrays=None, cancel=None):
        reading.set()
        ended.append(cancel.wait(10))
        raise h5.Cancelled

    monkeypatch.setattr(model_module.ReconModel, "load", slow)
    w.inspector._ensure_main()
    w.inspector.loader.request(files[0])
    assert reading.wait(5)
    w.close()
    assert ended == [True]
    assert not w.inspector.loader.busy()
    assert QtCore.QThreadPool.globalInstance().activeThreadCount() == 0


def test_results_after_the_window_closed_are_dropped(qtbot):
    """They came in with the next event, when the widgets they are for are deleted."""
    from ptydy.gui.workers import finish_all, run_async

    seen = []
    run_async(lambda: 1, on_done=lambda r: seen.append(r))
    finish_all(5000)
    qtbot.wait(30)
    assert seen == []
    run_async(lambda: 2, on_done=lambda r: seen.append(r))
    wait_all(5000)
    qtbot.wait(30)
    assert seen == [2]
