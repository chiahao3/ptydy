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
                not win.viewer._vi_busy and not win.progress.isVisible():
            app.processEvents()
            return True
        time.sleep(0.02)
    return False


def run_acbf(app, win, out, i, calibration: str) -> int:
    """Run tcBF then acBF through the fast-acbf plugin; returns the number of failures."""
    import math

    from ptydy.core.detectors import DetectorShape

    plugin = next((p for p in win.loaded_plugins if p.plugin_id == "ptydy.fast_acbf"), None)
    if plugin is None:
        print("  FAIL fast-acbf plugin not loaded")
        return 1
    v = win.viewer
    if calibration:
        vals = [float(x) for x in calibration.split(",")]
        cal = v.datacube.calibration
        cal.set_R_pixel_size(vals[0])
        cal.set_R_pixel_units("A")
        cal.set_Q_pixel_size(vals[1])
        cal.set_Q_pixel_units("mrad")
        cal["voltage"] = vals[2] * 1000
        if len(vals) > 3:
            cal.set_QR_rotation(math.radians(vals[3]))
        v.set_calibration_changed()
    v.set_detector_shape(DetectorShape.POINT)  # max alpha from the auto-detected BF disk
    failures = 0
    for mode in ("tcBF", "acBF"):
        errors = []
        orig = plugin._job_failed
        plugin._job_failed = lambda trace, gen=None, errs=errors: errs.append(trace)
        t0 = time.time()
        plugin._run_simple_menu(mode)
        while plugin.busy and time.time() - t0 < 900:
            app.processEvents()
            time.sleep(0.05)
        for _ in range(20):
            app.processEvents()
        plugin._job_failed = orig
        img = v.result_pane.raw if plugin.config.output_target == "result_image" \
            else v.virtual_pane.raw
        ok = not errors and img is not None
        failures += not ok
        print(f"  {'ok ' if ok else 'FAIL'} fast-acbf {mode} ({time.time() - t0:.1f}s) "
              f"ribbon: {plugin.ribbon.result_label.text()}, "
              f"C10 {plugin.ribbon.c10_spin.value():.1f} Å; "
              f"status: {win.statusBar().currentMessage()[:80]}")
        if errors:
            print(errors[0][-1500:])
        win.grab().save(str(out / f"{i}_{mode}.png"))
    plugin.launch_dashboard()
    t0 = time.time()
    while plugin.dashboard is None and time.time() - t0 < 60:
        app.processEvents()
        time.sleep(0.02)
    for _ in range(20):
        app.processEvents()
    win.grab().save(str(out / f"{i}_acbf_app.png"))
    win.show_app("viewer")
    return failures


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", default="/tmp/ptydy_smoke")
    ap.add_argument("--plugins", action="store_true", help="load task plugins")
    ap.add_argument("--acbf", action="store_true",
                    help="also run fast-acbf tcBF and acBF (implies --plugins)")
    ap.add_argument("--calibration", default="",
                    help="scan_step_A,det_pixel_mrad,kV[,rotation_deg] set before --acbf")
    args = ap.parse_args()
    if not (args.plugins or args.acbf):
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

    v = win.viewer
    win.grab().save(str(out / "empty.png"))
    for i, p in enumerate(args.paths):
        print(Path(p).name)
        step("open", lambda p=p: win.open_path(p))
        if v.datacube is None:
            failures += 1
            print("  FAIL no datacube")
            continue
        print("   ", v.datacube.summary().replace("\n", " | "))
        win.grab().save(str(out / f"{i}_point.png"))
        step("circle BF", lambda: v.set_detector_shape(DetectorShape.CIRCLE))
        win.grab().save(str(out / f"{i}_circle.png"))
        step("annulus ADF", lambda: v.set_detector_shape(DetectorShape.ANNULUS))
        win.grab().save(str(out / f"{i}_annulus.png"))
        step("iCoM", lambda: (v.set_detector_shape(DetectorShape.CIRCLE),
                              v.set_detector_mode(DetectorMode.ICOM)))
        step("CoM (complex)", lambda: v.set_detector_mode(DetectorMode.COM))
        win.grab().save(str(out / f"{i}_com.png"))
        step("scan rectangle", lambda: (v.set_detector_mode(DetectorMode.INTEGRATING),
                                        v.set_scan_shape(DetectorShape.RECTANGLE)))
        step("result pane (EWPC)", lambda: (v.set_result_visible(True),
                                            v.set_result_source("EWPC")))
        step("nudge", lambda: (v.nudge_detector(2, -3), v.nudge_scan(1, 1)))
        win.grab().save(str(out / f"{i}_rect_ewpc.png"))
        v.set_scan_shape(DetectorShape.POINT)
        v.set_result_source("Virtual image FFT")
        v.set_result_visible(False)
        if args.acbf:
            failures += run_acbf(app, win, out, i, args.calibration)
        step("close dataset", v.close_datacube)
        if v.datacube is not None or v.stack.currentWidget() is not v.empty:
            failures += 1
            print("  FAIL dataset still open")
        win.grab().save(str(out / f"{i}_closed.png"))
    win.close()
    print(f"screenshots in {out}; failures: {failures}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
