"""Offscreen GUI smoke test: open datasets, exercise the detectors, save screenshots.

    QT_QPA_PLATFORM=offscreen python tools/gui_smoke.py <file> [<file> ...] --out /tmp/ptydy_smoke

Prints one line per step and any exception; exits non-zero if a step failed.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def wait(app, win, timeout=120.0):
    from PySide6 import QtCore

    t0 = time.time()
    while time.time() - t0 < timeout:
        app.processEvents()
        if QtCore.QThreadPool.globalInstance().activeThreadCount() == 0 and \
                not win._vi_busy and not win.progress.isVisible():
            app.processEvents()
            return True
        time.sleep(0.02)
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", default="/tmp/ptydy_smoke")
    ap.add_argument("--plugins", action="store_true", help="load task plugins")
    args = ap.parse_args()
    if not args.plugins:
        os.environ["PTYDY_NO_PLUGINS"] = "1"

    import pyqtgraph as pg
    from PySide6 import QtCore, QtWidgets

    from ptydy.core.detectors import DetectorMode, DetectorShape
    from ptydy.gui.main_window import MainWindow

    pg.setConfigOptions(imageAxisOrder="row-major")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    settings = QtCore.QSettings(str(out / "settings.ini"), QtCore.QSettings.Format.IniFormat)
    win = MainWindow(settings=settings)
    win.resize(1600, 700)
    win.show()
    failures = 0

    def step(name, fn):
        nonlocal failures
        t0 = time.time()
        try:
            fn()
            ok = wait(app, win)
            print(f"  {'ok ' if ok else 'TIMEOUT'} {name} ({time.time() - t0:.2f}s)")
            failures += not ok
        except Exception:
            failures += 1
            print(f"  FAIL {name}")
            traceback.print_exc()

    for i, p in enumerate(args.paths):
        print(Path(p).name)
        step("open", lambda p=p: win.open_path(p))
        if win.datacube is None:
            failures += 1
            print("  FAIL no datacube")
            continue
        print("   ", win.datacube.summary().replace("\n", " | "))
        win.grab().save(str(out / f"{i}_point.png"))
        step("circle BF", lambda: win.set_detector_shape(DetectorShape.CIRCLE))
        win.grab().save(str(out / f"{i}_circle.png"))
        step("annulus ADF", lambda: win.set_detector_shape(DetectorShape.ANNULUS))
        win.grab().save(str(out / f"{i}_annulus.png"))
        step("iCoM", lambda: (win.set_detector_shape(DetectorShape.CIRCLE),
                              win.set_detector_mode(DetectorMode.ICOM)))
        step("CoM (complex)", lambda: win.set_detector_mode(DetectorMode.COM))
        win.grab().save(str(out / f"{i}_com.png"))
        step("scan rectangle", lambda: (win.set_detector_mode(DetectorMode.INTEGRATING),
                                        win.set_scan_shape(DetectorShape.RECTANGLE)))
        step("EWPC", lambda: win.set_result_source("EWPC"))
        step("nudge", lambda: (win.nudge_detector(2, -3), win.nudge_scan(1, 1)))
        win.grab().save(str(out / f"{i}_rect_ewpc.png"))
        win.set_scan_shape(DetectorShape.POINT)
        win.set_result_source("Virtual image FFT")
    win.close()
    print(f"screenshots in {out}; failures: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
