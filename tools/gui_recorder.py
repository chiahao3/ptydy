"""Record the real GUI as an animated GIF, without a screen.

:class:`Recorder` drives a window on Qt's offscreen platform: it sends mouse and keyboard
events, grabs the window with its menus and dialogs at a fixed rate, and draws the cursor,
the clicks and dropped files on the frames. :func:`record` opens ptydy in a temporary folder,
runs a story ``story(rec, win)`` and encodes the frames with gifski. The stories are in
``record_gif.py``; how to add one is in ``notes/dev/recording_gifs.md``.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from contextlib import contextmanager
from pathlib import Path

FPS = 15
SIZE = (1360, 850)  # the ribbon needs 1340 px once a result is named in it
GIF_WIDTH = 960


class Recorder:
    def __init__(self, win, frames: Path, busy):
        from PySide6 import QtCore, QtWidgets

        self.app = QtWidgets.QApplication.instance()
        self.win, self.frames, self.busy = win, frames, busy
        self.n, self.down, self.grabbed, self.chip = 0, False, None, ""
        self.camera = True
        self.under = None  # the widget the cursor was last over
        self.cursor = QtCore.QPointF(win.width() * 0.62, win.height() * 0.75)
        self.next = time.time()

    # ---------------------------------------------------------------- frames
    @contextmanager
    def off_camera(self):
        """Do the steps in this block without recording them (and faster)."""
        camera, self.camera = self.camera, False
        try:
            yield
        finally:
            self.camera, self.next = camera, time.time()

    def frame(self) -> None:
        from PySide6 import QtCore, QtGui, QtWidgets

        if not self.camera:
            time.sleep(0.02)  # (pyqtgraph ignores mouse moves that come faster than 100 Hz)
            self.app.processEvents()
            return
        while time.time() < self.next:
            self.app.processEvents()
            time.sleep(0.002)
        self.next = max(self.next + 1 / FPS, time.time())
        w = self.win
        img = QtGui.QImage(w.size(), QtGui.QImage.Format.Format_RGB32)
        p = QtGui.QPainter(img)
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        p.drawPixmap(0, 0, w.grab())
        for top in self.app.topLevelWidgets():
            if top is not w and top.isVisible() and isinstance(
                    top, (QtWidgets.QMenu, QtWidgets.QDialog)):
                at = top.pos() - w.pos()
                p.drawPixmap(at, top.grab())
                if isinstance(top, QtWidgets.QDialog):  # (no window frame without a screen)
                    bar = QtCore.QRect(at.x(), at.y() - 26, top.width(), 26)
                    p.fillRect(bar, QtGui.QColor("#3c3c3c"))
                    p.setPen(QtGui.QColor("white"))
                    p.drawText(bar.adjusted(10, 0, 0, 0),
                               QtCore.Qt.AlignmentFlag.AlignVCenter, top.windowTitle())
                    p.setPen(QtGui.QColor("#6a6a6a"))
                    p.setBrush(QtCore.Qt.BrushStyle.NoBrush)
                    p.drawRect(bar.adjusted(0, 0, 0, top.height()))
        p.translate(self.cursor)
        if self.chip:  # a file being dragged in
            f = p.font()
            f.setPixelSize(13)
            p.setFont(f)
            r = QtCore.QRectF(14, 14, p.fontMetrics().horizontalAdvance(self.chip) + 24, 28)
            p.setPen(QtGui.QPen(QtGui.QColor("#f0a020"), 1.5))
            p.setBrush(QtGui.QColor("#303030"))
            p.drawRoundedRect(r, 5, 5)
            p.setPen(QtGui.QColor("white"))
            p.drawText(r, QtCore.Qt.AlignmentFlag.AlignCenter, self.chip)
        if self.down:
            p.setPen(QtCore.Qt.PenStyle.NoPen)
            p.setBrush(QtGui.QColor(255, 200, 40, 130))
            p.drawEllipse(QtCore.QPointF(0, 0), 14, 14)
        p.setPen(QtGui.QPen(QtGui.QColor("black"), 1.2))
        p.setBrush(QtGui.QColor("white"))
        p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(*q) for q in (
            (0, 0), (0, 17), (4, 13.4), (6.7, 19.5), (9.4, 18.3), (6.8, 12.4), (12, 12))]))
        p.end()
        if not img.save(str(self.frames / f"f{self.n:05d}.png")):
            raise OSError("could not save a frame")
        self.n += 1

    def hold(self, seconds: float) -> None:
        for _ in range(round(seconds * FPS)):
            self.frame()

    def wait(self, show: float = 0.6, timeout: float = 300.0) -> None:
        """Record until the window is idle, but no more than ``show`` seconds."""
        t0 = quiet = time.time()
        while time.time() - quiet < 0.25:
            if self.busy():
                quiet = time.time()
            if time.time() - t0 > timeout:
                raise TimeoutError("the window is still busy")
            if time.time() - t0 < show:
                self.frame()
            else:
                self.app.processEvents()
                time.sleep(0.005)
        self.next = time.time()

    # ---------------------------------------------------------------- mouse
    def _send(self, kind, button) -> None:
        from PySide6 import QtCore, QtGui, QtWidgets
        from shiboken6 import isValid

        no, left = QtCore.Qt.MouseButton.NoButton, QtCore.Qt.MouseButton.LeftButton
        g = self.win.pos() + self.cursor.toPoint()
        w = self.grabbed
        if w is None:
            top = self.app.activePopupWidget() or next(
                (d for d in self.app.topLevelWidgets() if isinstance(d, QtWidgets.QDialog)
                 and d.isVisible() and d.geometry().contains(g)), self.win)
            w = top.childAt(top.mapFromGlobal(g)) or top
            if self.under not in (None, w) and isValid(self.under):
                self.app.sendEvent(self.under, QtCore.QEvent(QtCore.QEvent.Type.Leave))
            self.under = w
        ev = QtGui.QMouseEvent(kind, QtCore.QPointF(w.mapFromGlobal(g)), QtCore.QPointF(g),
                               button, left if self.down else no,
                               QtCore.Qt.KeyboardModifier.NoModifier)
        self.app.sendEvent(w, ev)
        if kind == QtCore.QEvent.Type.MouseButtonPress:
            self.grabbed = w

    def move(self, point, seconds: float = 0.45) -> None:
        from PySide6 import QtCore

        a, b = self.cursor, QtCore.QPointF(point)
        steps = max(1, round(seconds * FPS))
        for i in range(1, steps + 1):
            t = i / steps
            self.cursor = a + (b - a) * (t * t * (3 - 2 * t))
            self._send(QtCore.QEvent.Type.MouseMove, QtCore.Qt.MouseButton.NoButton)
            self.frame()

    def press(self) -> None:
        from PySide6 import QtCore

        self.down = True
        self._send(QtCore.QEvent.Type.MouseButtonPress, QtCore.Qt.MouseButton.LeftButton)
        self.frame()
        self.frame()

    def release(self) -> None:
        from PySide6 import QtCore

        self.down = False
        self._send(QtCore.QEvent.Type.MouseButtonRelease, QtCore.Qt.MouseButton.LeftButton)
        self.grabbed = None
        self.frame()

    def click(self, widget, seconds: float = 0.45, at=None) -> None:
        """Click the middle of ``widget``, or ``at`` in its coordinates."""
        at = widget.rect().center() if at is None else at
        self.move(self.win.mapFromGlobal(widget.mapToGlobal(at)), seconds)
        self.press()
        self.release()

    def drag(self, start, *stops, seconds: float = 0.9) -> None:
        self.move(start)
        self.press()
        for stop in stops:
            self.move(stop, seconds)
        self.release()

    def slide(self, slider, *values, seconds: float = 0.8) -> None:
        """Drag the handle of a horizontal ``slider`` through ``values``."""
        from PySide6 import QtCore, QtWidgets

        opt = QtWidgets.QStyleOptionSlider()
        slider.initStyleOption(opt)
        style, control = slider.style(), QtWidgets.QStyle.ComplexControl.CC_Slider
        handle, groove = (style.subControlRect(control, opt, part, slider) for part in (
            QtWidgets.QStyle.SubControl.SC_SliderHandle,
            QtWidgets.QStyle.SubControl.SC_SliderGroove))

        def at(value):
            x = style.sliderPositionFromValue(slider.minimum(), slider.maximum(), value,
                                              groove.width() - handle.width())
            return slider.mapTo(self.win, QtCore.QPoint(
                groove.x() + x + handle.width() // 2, handle.center().y()))

        self.drag(at(slider.value()), *map(at, values), seconds=seconds)

    def scroll(self, text, fraction: float, seconds: float = 1.2) -> None:
        """Scroll a text view to ``fraction`` of its length, as with the wheel."""
        bar = text.verticalScrollBar()
        a, b = bar.value(), fraction * bar.maximum()
        steps = round(seconds * FPS)
        for i in range(1, steps + 1):
            bar.setValue(round(a + (b - a) * i / steps))
            self.frame()

    def menu(self, button, text: str) -> None:
        """Open the menu of a ribbon button's arrow and pick the entry ``text``. (The menu
        is popped up here: Qt's own opening would block in a nested event loop.)"""
        from PySide6 import QtCore

        r = button.rect()
        self.move(button.mapTo(self.win, QtCore.QPoint(r.right() - 6, r.center().y())))
        self.down = True
        self.frame()
        self.down = False
        m = button.menu()
        m.popup(button.mapToGlobal(r.bottomLeft()))
        self.hold(0.3)
        action = next(a for a in m.actions() if a.text() == text)
        self.move(m.pos() - self.win.pos() + m.actionGeometry(action).center(), 0.5)
        m.setActiveAction(action)
        self.hold(0.3)
        self.press()
        self.release()
        if m.isVisible():
            raise RuntimeError(f"the menu entry {text!r} did not take the click")

    def type(self, line, text: str) -> None:
        from PySide6 import QtCore
        from PySide6.QtTest import QTest

        self.click(line)
        line.selectAll()
        self.hold(0.2)
        for c in text:
            QTest.keyClicks(line, c)
            self.hold(0.1)
        QTest.keyClick(line, QtCore.Qt.Key.Key_Return)

    def drop(self, path: Path, target) -> None:
        """Drag ``path`` in from the window's edge and drop it on ``target``."""
        from PySide6 import QtCore, QtGui

        self.chip = path.name
        self.cursor = QtCore.QPointF(self.win.width() - 30, self.win.height() - 60)
        self.move(target, 0.9)
        self.hold(0.2)
        self.chip = ""
        mime = QtCore.QMimeData()
        mime.setUrls([QtCore.QUrl.fromLocalFile(str(path))])
        qt = QtCore.Qt
        self.win.dropEvent(QtGui.QDropEvent(  # (Qt drops the event outside a real drag)
            self.cursor, qt.DropAction.CopyAction, mime, qt.MouseButton.LeftButton,
            qt.KeyboardModifier.NoModifier))


def button(parent, text: str):
    from PySide6 import QtWidgets

    return next(b for b in parent.findChildren(QtWidgets.QAbstractButton) if b.text() == text)


def in_pane(win, pane, row: float, col: float):
    """Window position of an image pixel."""
    return in_box(win, pane.vb, row + 0.5, col + 0.5)


def in_box(win, vb, y: float, x: float):
    """Window position of a point of a pyqtgraph view box."""
    from PySide6 import QtCore

    view = vb.scene().views()[0]
    p = vb.mapViewToScene(QtCore.QPointF(x, y))
    return view.viewport().mapTo(win, view.mapFromScene(p))


def record(story: Callable, out: Path, *, prepare: Callable | None = None,
           quality: int = 78, gifski: str = "gifski", keep_frames: Path | None = None) -> Path:
    """Record ``story(rec, win)`` in a new ptydy window into the GIF ``out``.

    ``prepare(folder)`` runs first and puts the files to open in the temporary folder; what it
    returns is passed on, as ``story(rec, win, files)``. ``keep_frames`` keeps the PNG frames
    in a new folder, to encode them again with other settings."""
    if shutil.which(gifski) is None:
        raise SystemExit("gifski not found (conda install -c conda-forge gifski)")
    out = Path(out)
    # a readable folder name: the inspector shows it (mkdir fails if another run is using it)
    tmp = Path(tempfile.gettempdir()) / "ptydy_demo"
    tmp.mkdir()
    try:
        w, h = SIZE
        # menus and dialogs stay inside the screen, so it has to be as large as the window
        (tmp / "screen.json").write_text(json.dumps({"screens": [
            {"name": "demo", "x": 0, "y": 0, "width": w, "height": h}]}))
        os.environ["QT_QPA_PLATFORM"] = f"offscreen:configfile={tmp / 'screen.json'}"
        files = (prepare(tmp),) if prepare else ()
        frames = Path(keep_frames or tmp / "frames")
        frames.mkdir(parents=True)  # (must be new: old frames would end up in the GIF)

        import pyqtgraph as pg
        from PySide6 import QtCore, QtWidgets

        from ptydy.gui.main_window import MainWindow

        pg.setConfigOptions(imageAxisOrder="row-major", antialias=True)
        app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
        settings = QtCore.QSettings(str(tmp / "settings.ini"),
                                    QtCore.QSettings.Format.IniFormat)
        win = MainWindow(settings=settings)
        win.resize(w, h)
        win.move(0, 0)
        win.show()

        def busy() -> bool:
            return bool(QtCore.QThreadPool.globalInstance().activeThreadCount()
                        or win.viewer._vi_busy or win.progress.isVisible()
                        or win.inspector.loader.busy()
                        or any(getattr(p, "busy", False) for p in win.loaded_plugins))

        rec = Recorder(win, frames, busy)
        story(rec, win, *files)
        encode(frames, out, quality, gifski)
        win.close()
        app.processEvents()
        settings.sync()  # (now, not after the folder is gone)
    finally:
        shutil.rmtree(tmp)
    print(f"{out}: {rec.n / FPS:.1f} s, {out.stat().st_size / 1e6:.1f} MB")
    return out


def encode(frames: Path, out: Path, quality: int = 78, gifski: str = "gifski") -> None:
    """The PNG ``frames`` as the GIF ``out``."""
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run([gifski, "-q", "--fps", str(FPS), "--width", str(GIF_WIDTH),
                    "--quality", str(quality), "--motion-quality", "95",  # (lower: ghosts)
                    "--lossy-quality", "50", "-o", str(out),
                    *map(str, sorted(frames.glob("f*.png")))], check=True)
