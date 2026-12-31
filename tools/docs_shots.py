"""The clips of the documentation: short videos of the real GUI, driven with the mouse.

    python tools/docs_shots.py --data scan_x128_y128.raw --run <PtyRAD output folder>
                               [--only viewer] [--ffmpeg <path>] [--out docs/_static/clips]

``--data`` is the raw file of the public tBL-WSe2 demo dataset and ``--run`` a PtyRAD
reconstruction of it with several saved iterations. Each function in ``CLIPS`` records the
clips of one docs page, in the order of its steps: an MP4 and its last frame as a PNG (the
poster). Run it after a change to the interface and commit the clips that differ.

How it works: the window lives on Qt's offscreen platform, so nothing of a person's screen
is recorded. Mouse events are sent through the window system (as a real mouse's), the window
is grabbed at a fixed rate while the app runs in real time, and the cursor is drawn on the
frames, with a halo while the button is down. Files are opened from the start page's
*Recent* list, so no file dialog shows a person's folders.

The window shows the paths of what is open, so the inputs are linked (or copied) into a
neutral folder, which is removed at the end. Needs an ffmpeg with libx264; the ``acbf``
clips need fast-acbf and PyTorch (a GPU is used if there is one) and are skipped without.
"""

from __future__ import annotations

import argparse
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["QT_SCALE_FACTOR"] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
WINDOW = (1600, 900)
CLIP = (1280, 720)
FPS = 15
HOLD_END = 1.2
"""Seconds the final state of a clip stays."""

# The tBL-WSe2 demo dataset (doi.org/10.5281/zenodo.15273176), as in PtyRAD's params file for it
# (docs/templates/minimal.yaml): 80 kV, 24.9 mrad, 0.429 Å scan step, patterns flipped up-down.
KV, ALPHA_MRAD, SCAN_STEP_A = 80.0, 24.9, 0.429
QR_FLIP, QR_ROTATION_DEG = True, -90.0
"""The up-down flip as ptydy's calibration: transpose, then rotate by -90 degrees."""


# ---------------------------------------------------------------------- inputs
def place(src: Path, dst: Path) -> None:
    """``src`` (a file or a folder) at ``dst``: hard links, or copies on another disk. No
    symbolic links: the app resolves them and would show the real path."""
    def put(a, b):
        try:
            os.link(a, b)
        except OSError:
            shutil.copy2(a, b)

    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, copy_function=put)
    else:
        put(src, dst)


def calibrate(datacube) -> None:
    """The dataset's calibration. The detector pixel follows from the convergence angle and
    the bright-field disk's radius in the mean pattern (at half its height), as PtyRAD and
    fast-acbf calibrate it."""
    from ptydy.core.units import electron_wavelength

    mean = np.asarray(datacube.mean_diffraction())
    disk = mean > 0.5 * np.percentile(mean, 99.5)
    radius = math.sqrt(disk.sum() / math.pi)
    dk = ALPHA_MRAD * 1e-3 / electron_wavelength(KV) / radius
    cal = datacube.calibration
    cal.set_R_pixel_size(SCAN_STEP_A)
    cal.set_R_pixel_units("A")
    cal.set_Q_pixel_size(dk)
    cal.set_Q_pixel_units("A^-1")
    cal["voltage"] = KV * 1e3
    cal["QR_flip"] = QR_FLIP
    cal["QR_rotation"] = math.radians(QR_ROTATION_DEG)
    print(f"calibration: {KV:g} kV, step {SCAN_STEP_A} Å, disk radius {radius:.2f} px = "
          f"{ALPHA_MRAD} mrad -> detector pixel {dk:.5f} Å⁻¹, flipped up-down")


# ---------------------------------------------------------------------- the mouse and the camera
class Studio:
    """The main window on a private settings file, a mouse, and a camera."""

    def __init__(self, out: Path, data: Path, run: Path, settings: Path, ffmpeg: str):
        import pyqtgraph as pg
        from PySide6 import QtCore, QtGui, QtWidgets

        from ptydy.gui.main_window import MainWindow

        self.QtCore, self.QtGui, self.QtWidgets = QtCore, QtGui, QtWidgets
        pg.setConfigOptions(imageAxisOrder="row-major", antialias=True)  # as ptydy.gui.app
        self.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
        self.out, self.data, self.run, self.ffmpeg = out, data, run, ffmpeg
        self.settings = QtCore.QSettings(str(settings), QtCore.QSettings.Format.IniFormat)
        self.settings.setValue("recent", [str(data)])
        self.settings.setValue("inspector/recent", [str(run)])
        self.win = MainWindow(settings=self.settings)
        self.win.resize(*WINDOW)
        self.win.move(0, 0)
        self.win.show()
        if (self.win.width(), self.win.height()) != WINDOW:
            raise RuntimeError(f"the window does not fit {WINDOW}: {self.win.size()}")
        self.cursor = QtCore.QPointF(WINDOW[0] * 0.5, WINDOW[1] * 0.62)
        self.down = False
        self._pressed_window = None
        self._sink = None
        self._last = None
        self._next = 0.0
        self.frames = 0
        self.wait(1.0)

    @property
    def acbf(self):
        return next((p for p in self.win.loaded_plugins if p.plugin_id == "ptydy.fast_acbf"),
                    None)

    # ---- camera
    @contextmanager
    def clip(self, name: str):
        """Record what happens inside, then hold the final state and save the poster."""
        self.idle()
        path = self.out / f"{name}.mp4"
        path.parent.mkdir(parents=True, exist_ok=True)
        w, h = WINDOW
        proc = subprocess.Popen(
            [self.ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgra",
             "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-an",
             "-vf", f"scale={CLIP[0]}:{CLIP[1]}:flags=lanczos:out_color_matrix=bt709"
                    ":out_range=tv,format=yuv420p",
             "-c:v", "libx264", "-preset", "veryslow", "-crf", "28", "-g", str(FPS * 4),
             "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
             "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
        self._sink, self._last = proc.stdin, None
        self.frames, self._next = 0, time.time()
        try:
            self.wait(0.6)
            yield
            self.wait(HOLD_END)
        finally:
            self._sink = None
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError(f"ffmpeg failed on {name}")
        self._last.scaled(*CLIP, self.QtCore.Qt.AspectRatioMode.IgnoreAspectRatio,
                          self.QtCore.Qt.TransformationMode.SmoothTransformation
                          ).save(str(path.with_suffix(".png")))
        print(f"{name}: {self.frames / FPS:.1f} s, {path.stat().st_size / 1024:.0f} KB",
              flush=True)

    def _frame(self) -> None:
        """Let the app run until the next frame is due, then take it (if recording)."""
        while True:
            self.app.processEvents()
            left = self._next - time.time()
            if left <= 0:
                break
            time.sleep(min(left, 0.003))
        missed = int(-left * FPS)  # the app was busy: its window stood still
        self._next += (1 + missed) / FPS
        if self._sink is None:
            return
        for _ in range(missed if self._last is not None else 0):
            self._sink.write(self._last.constBits())
            self.frames += 1
        QtCore, QtGui = self.QtCore, self.QtGui
        img = QtGui.QImage(*WINDOW, QtGui.QImage.Format.Format_RGB32)
        p = QtGui.QPainter(img)
        p.drawPixmap(0, 0, self.win.grab())
        origin = self.win.mapToGlobal(QtCore.QPoint(0, 0))
        for w in self.app.topLevelWidgets():  # menus, dialogs, tool tips
            if w is not self.win and w.isVisible():
                p.drawPixmap(w.mapToGlobal(QtCore.QPoint(0, 0)) - origin, w.grab())
        self._draw_cursor(p)
        p.end()
        self._sink.write(img.constBits())
        self._last = img
        self.frames += 1

    def _draw_cursor(self, p) -> None:
        QtCore, QtGui = self.QtCore, self.QtGui
        p.setRenderHint(QtGui.QPainter.RenderHint.Antialiasing)
        if self.down:
            p.setPen(QtCore.Qt.PenStyle.NoPen)
            p.setBrush(QtGui.QColor(255, 200, 40, 130))
            p.drawEllipse(self.cursor, 15, 15)
        arrow = QtGui.QPolygonF([QtCore.QPointF(1.25 * x, 1.25 * y) for x, y in (
            (0, 0), (0, 17), (4, 13.4), (6.7, 19.5), (9.4, 18.3), (6.8, 12.4), (12, 12))])
        p.translate(self.cursor)
        p.setPen(QtGui.QPen(QtGui.QColor("black"), 1.3))
        p.setBrush(QtGui.QColor("white"))
        p.drawPolygon(arrow)

    def wait(self, seconds: float) -> None:
        for _ in range(max(1, round(seconds * FPS))):
            self._frame()

    def busy(self) -> bool:
        w = self.win
        return bool(self.QtCore.QThreadPool.globalInstance().activeThreadCount()
                    or w.viewer._vi_busy or w.inspector.loader.busy() or w.progress.isVisible()
                    or (self.acbf is not None and self.acbf.busy))

    def idle(self, timeout: float = 300.0) -> None:
        """Let the app finish what it is doing (recorded, in a clip)."""
        t0 = time.time()
        quiet = 0
        while quiet < 4:  # (thumbnails and redraws are on short timers)
            self._frame()
            quiet = 0 if self.busy() else quiet + 1
            if time.time() - t0 > timeout:
                raise TimeoutError("the window is still busy")

    # ---- mouse (positions in window pixels)
    def _send(self, kind: str) -> None:
        from PySide6.QtTest import QTest

        glob = self.win.mapToGlobal(self.cursor.toPoint())
        window = self._pressed_window
        if window is None:
            top = (self.app.activePopupWidget() or self.app.activeModalWidget()
                   or self.win)
            window = top.windowHandle()
        pos = window.mapFromGlobal(glob)
        if kind == "move":
            QTest.mouseMove(window, pos)
            return
        left, none = self.QtCore.Qt.MouseButton.LeftButton, self.QtCore.Qt.KeyboardModifier(0)
        if kind == "press":
            self._pressed_window = window
            QTest.mousePress(window, left, none, pos)
        else:
            self._pressed_window = None
            QTest.mouseRelease(window, left, none, pos)

    def move(self, x: float, y: float, seconds: float | None = None) -> None:
        """Glide to ``(x, y)``, longer ways taking longer."""
        a = self.QtCore.QPointF(self.cursor)
        if seconds is None:
            seconds = 0.3 + math.hypot(x - a.x(), y - a.y()) / 2200
        n = max(1, round(seconds * FPS))
        for i in range(1, n + 1):
            t = i / n
            t = t * t * (3 - 2 * t)
            self.cursor = self.QtCore.QPointF(a.x() + (x - a.x()) * t, a.y() + (y - a.y()) * t)
            self._send("move")
            self._frame()

    def press(self) -> None:
        self.down = True
        self._send("press")
        self.wait(0.14)

    def release(self) -> None:
        self._send("release")
        self.down = False
        self.wait(0.1)

    def click_at(self, x: float, y: float) -> None:
        self.move(x, y)
        self.press()
        self.release()

    def centre(self, widget) -> tuple[float, float]:
        p = widget.mapTo(self.win, widget.rect().center())
        return p.x(), p.y()

    def click(self, widget) -> None:
        if not (widget.isVisible() and widget.isEnabled()):
            raise RuntimeError(f"cannot click {widget} ({widget.objectName()})")
        self.click_at(*self.centre(widget))

    def drag(self, start: tuple[float, float], *stops: tuple[float, float],
             seconds: float = 0.9) -> None:
        self.move(*start)
        self.press()
        for s in stops:
            self.move(*s, seconds=seconds)
        self.release()

    def type(self, text: str) -> None:
        """Replace what is in the focused field (Ctrl+A) and press Enter."""
        from PySide6.QtTest import QTest

        window = self.win.windowHandle()
        QTest.keyClick(window, self.QtCore.Qt.Key.Key_A,
                       self.QtCore.Qt.KeyboardModifier.ControlModifier)
        self.wait(0.3)
        for ch in text:
            QTest.keyClick(window, ch)
            self.wait(0.12)
        QTest.keyClick(window, self.QtCore.Qt.Key.Key_Return)

    # ---- where things are
    def in_view(self, vb, x: float, y: float) -> tuple[float, float]:
        """View coordinates of a pyqtgraph view box -> window pixels."""
        gv = vb.scene().views()[0]
        p = gv.viewport().mapTo(self.win, gv.mapFromScene(
            vb.mapViewToScene(self.QtCore.QPointF(x, y))))
        return p.x(), p.y()

    def pixel(self, pane, row: float, col: float) -> tuple[float, float]:
        """The centre of image pixel ``(row, col)`` of a pane."""
        return self.in_view(pane.vb, col + 0.5, row + 0.5)

    def slider_at(self, slider, value: int) -> tuple[float, float]:
        """Where the handle of a horizontal slider is at ``value``."""
        QtW = self.QtWidgets
        opt = QtW.QStyleOptionSlider()
        slider.initStyleOption(opt)
        opt.sliderPosition = value
        r = slider.style().subControlRect(QtW.QStyle.ComplexControl.CC_Slider, opt,
                                          QtW.QStyle.SubControl.SC_SliderHandle, slider)
        p = slider.mapTo(self.win, r.center())
        return p.x(), p.y()

    def tab_at(self, tabs, key_index: int) -> tuple[float, float]:
        bar = tabs.tabBar()
        p = bar.mapTo(self.win, bar.tabRect(key_index).center())
        return p.x(), p.y()

    def recent(self, page):
        """The first entry of a start page's *Recent* list."""
        return next(b for b in page.findChildren(self.QtWidgets.QToolButton)
                    if b.objectName() == "recentLink" and b.isVisible())


# ---------------------------------------------------------------------- the data viewer
def open_dataset(s: Studio) -> None:
    """Off camera: the dataset open and calibrated, as if freshly opened."""
    from ptydy.core.detectors import DetectorMode, DetectorShape

    v = s.win.viewer
    s.win.show_app("viewer")
    if v.datacube is None:
        v.open_path(str(s.data))
        s.wait(0.5)
        s.idle()
    if v.datacube.calibration.voltage_kv is None:
        calibrate(v.datacube)
        v.set_calibration_changed()
    v.set_result_visible(False)
    v.set_detector_mode(DetectorMode.INTEGRATING)
    v.set_detector_shape(DetectorShape.POINT)
    s.idle()


def clips_viewer(s: Studio) -> None:
    from ptydy.core.detectors import DetectorMode, DetectorShape
    from ptydy.core.imaging import Scaling

    v = s.win.viewer
    s.win.show_app("viewer")
    s.idle()
    with s.clip("viewer/1-open"):
        s.wait(0.6)
        s.click(s.recent(v.empty))
        s.idle()
        s.move(*s.pixel(v.virtual_pane, 84, 84))
        s.wait(0.6)

    open_dataset(s)
    shape, mode = v.detector_shape_buttons.buttons, v.detector_mode_buttons.buttons
    scaling = v.diffraction_pane.scale_buttons.buttons
    with s.clip("viewer/2-scan-point"):
        s.click(scaling[Scaling.LOG])  # shows the weak scattering outside the disk
        s.wait(0.3)
        g = v.scan_selector.info()["geometry"]
        s.drag(s.pixel(v.virtual_pane, g["row"], g["col"]),
               s.pixel(v.virtual_pane, 34, 88), s.pixel(v.virtual_pane, 84, 34), seconds=1.2)

    v.diffraction_pane.set_scaling(Scaling.SQRT)
    with s.clip("viewer/3-detector"):
        pane = v.diffraction_pane
        s.drag(s.pixel(pane, 63, 63), s.pixel(pane, 63, 72), seconds=0.6)  # the point
        s.idle()
        s.drag(s.pixel(pane, 63, 72), s.pixel(pane, 63, 63), seconds=0.4)
        s.click(shape[DetectorShape.CIRCLE])
        s.idle()
        s.wait(0.2)
        s.click(shape[DetectorShape.ANNULUS])
        s.idle()
        for which, radius in (("_roi", 44), ("_inner", 22)):  # its handles are at 45 degrees
            x, y, r = _circle(getattr(v.detector, which))
            d = math.sqrt(0.5)
            s.drag(s.in_view(pane.vb, x + r * d, y + r * d),
                   s.in_view(pane.vb, x + radius * d, y + radius * d), seconds=0.6)
            s.idle()

    annulus = v.detector.info()
    v.set_detector_shape(DetectorShape.POINT)
    with s.clip("viewer/4-response"):
        s.click(shape[DetectorShape.CIRCLE])
        s.idle()
        s.wait(0.6)
        s.click(mode[DetectorMode.COM])
        s.idle()
        s.wait(0.8)
        s.click(mode[DetectorMode.ICOM])
        s.idle()

    v.set_detector_mode(DetectorMode.INTEGRATING)
    v.set_detector_shape(DetectorShape.ANNULUS)
    v.detector.set_geometry(annulus)
    s.idle()
    with s.clip("viewer/5-fft"):
        s.click(v.ribbon.groups["view"].findChildren(s.QtWidgets.QToolButton)[0])
        s.idle()
        s.wait(0.5)
        for spot in brightest_spots(v.result_pane.raw):
            s.move(*s.pixel(v.result_pane, *spot))
            print("  FFT spot", spot, v.result_pane.k_readout.text())
            s.wait(1.2)
    v.set_result_visible(False)


def _circle(roi) -> tuple[float, float, float]:
    (x, y), (w, _) = roi.pos(), roi.size()
    return x + w / 2, y + w / 2, w / 2


def brightest_spots(fft: np.ndarray, n: int = 2, d_max: float = 3.2) -> list[tuple[int, int]]:
    """The strongest spots of the image's FFT at spacings below ``d_max`` Å, in the upper
    half and not next to each other."""
    a = np.array(fft, dtype=float)
    rows, cols = np.indices(a.shape)
    cy, cx = a.shape[0] // 2, a.shape[1] // 2
    a[np.hypot(rows - cy, cols - cx) < a.shape[0] * SCAN_STEP_A / d_max] = 0
    a[cy:] = 0
    out = []
    for _ in range(n):
        r, c = np.unravel_index(int(np.argmax(a)), a.shape)
        out.append((int(r), int(c)))
        a[np.hypot(rows - r, cols - c) < 12] = 0
    return out


# ---------------------------------------------------------------------- fast-acbf
def clips_acbf(s: Studio) -> None:
    if s.acbf is None:
        print("acbf: skipped (fast-acbf is not installed)")
        return
    open_dataset(s)
    v, rib = s.win.viewer, s.acbf.ribbon
    while "fast_acbf" not in sys.modules or s.acbf._warmed_up == 0:
        s.wait(0.2)  # the app loads PyTorch in the background after its start
    with s.clip("acbf/1-tcbf"):
        s.click(rib.tcbf_button)
        s.idle()
        s.wait(0.6)

    found = rib.c10_spin.value()
    with s.clip("acbf/2-c10"):
        for value in (found + 150, found):
            s.click(rib.c10_spin.lineEdit())
            s.type(f"{value:.1f}")
            s.idle()
            s.wait(0.9)

    with s.clip("acbf/3-acbf"):
        s.click(rib.acbf_button)
        s.idle()
        s.wait(0.6)

    with s.clip("acbf/4-dashboard"):
        s.click(rib.advanced_button)
        s.idle()
        dash = s.acbf.dashboard
        s.wait(0.3)
        s.click(dash.ad_btn)
        s.idle()
        s.wait(0.4)
        for key in ("chi", "probe_int"):
            s.click(dash.side_buttons.buttons[key])
            s.wait(1.0)
    s.win.show_app(v.app_id)


# ---------------------------------------------------------------------- the result inspector
def clips_inspector(s: Studio) -> None:
    from ptydy.gui.inspector.app import TABS

    ins = s.win.inspector
    s.win.show_app(ins.app_id)
    s.win.statusBar().clearMessage()
    s.idle()

    def tab(key: str) -> None:
        s.click_at(*s.tab_at(ins.tabs, TABS.index(key)))
        s.idle()

    with s.clip("inspector/1-open"):
        s.wait(0.6)
        s.click(s.recent(ins.empty))
        s.idle()
        s.move(*s.centre(ins.views["overview"].object_pane))
        s.wait(0.8)

    with s.clip("inspector/2-iterations"):
        bar = ins.timeline
        s.click(bar.play_button)
        s.move(*s.centre(ins.views["overview"].loss))
        while bar.playing:
            s.wait(0.1)

    with s.clip("inspector/3-object"):
        tab("object")
        s.wait(0.6)
        obj = ins.views["object"]
        s.click(obj.depth_buttons[0].buttons["slice"])
        s.idle()
        sl = obj.slice_sliders[0].slider
        s.drag(s.slider_at(sl, sl.value()), s.slider_at(sl, sl.maximum()), seconds=1.2)
        s.wait(0.3)
        s.click(obj.depth_buttons[0].buttons["ortho"])
        s.idle()
        s.wait(0.3)
        xz = obj.ortho
        h = xz.handle_xz.pos()
        s.drag(s.in_view(xz.vb_xz, h.x(), h.y()),
               s.in_view(xz.vb_xz, h.x() * 0.7, 0.5 * xz.z_height), seconds=1.2)

    with s.clip("inspector/4-probe"):
        tab("probe")
        probe = ins.views["probe"]
        s.wait(0.3)
        s.click(probe.strip.buttons[1])
        s.idle()
        s.wait(0.6)
        s.click(probe.space_buttons.buttons["fourier"])
        s.idle()
        s.wait(0.7)
        s.click(probe.depth_buttons.buttons["propagate"])
        s.idle()
        s.move(s.cursor.x() + 600, s.cursor.y())  # off the text now under it
        s.wait(0.6)

    probe.set_depth("plane")
    probe.set_space("real")
    probe.set_mode(0)
    s.idle()
    with s.clip("inspector/5-aberrations"):
        s.click(ins.fit_button)
        s.idle()
        fit = probe.aberrations
        s.wait(1.0)
        s.click(fit.map_buttons.buttons["chi"])
        s.wait(1.0)
        s.click(fit.map_buttons.buttons["residual"])
        s.wait(0.4)

    probe.show_aberrations(False)
    with s.clip("inspector/6-positions"):
        tab("positions")
        s.wait(1.0)
        for _ in range(2):  # the initial positions over the refined ones, and off
            s.click(ins.views["positions"].show_ref)
            s.wait(1.0)


CLIPS = {"viewer": clips_viewer, "acbf": clips_acbf, "inspector": clips_inspector}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, required=True,
                    help="scan_x128_y128.raw of the tBL-WSe2 demo dataset")
    ap.add_argument("--run", type=Path, required=True,
                    help="a PtyRAD output folder of that dataset, with several saved iterations")
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "_static" / "clips")
    ap.add_argument("--only", choices=CLIPS, action="append", help="these pages only")
    ap.add_argument("--ffmpeg", default=shutil.which("ffmpeg"), help="ffmpeg with libx264")
    args = ap.parse_args()
    if not args.ffmpeg:
        ap.error("ffmpeg was not found: give its path with --ffmpeg")
    # a fixed folder: the window shows the paths of what is open
    work = Path(tempfile.gettempdir()) / "ptydy-demo"
    work.mkdir()  # (fails if it exists: not ours to overwrite)
    try:
        data, run = work / "tBL_WSe2" / args.data.name, work / "ptyrad" / "tBL_WSe2_demo"
        place(args.data.resolve(), data)
        place(args.run.resolve(), run)
        studio = Studio(args.out.resolve(), data, run, work / "settings.ini", args.ffmpeg)
        for name in args.only or CLIPS:
            CLIPS[name](studio)
        studio.win.close()
        studio.settings.sync()  # (or it is written again after the folder is gone)
    finally:
        shutil.rmtree(work)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
