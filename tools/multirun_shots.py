"""Screenshots of the result inspector with several runs open (offscreen), to compare the
run switcher designs.

    QT_QPA_PLATFORM=offscreen python tools/multirun_shots.py --out ~/scratch/ptydy_inspector/shots \
        [run ...] [--size 1600x1000]

Without runs, the PSO / tBL runs under ~/scratch are used. Saves ``<branch>_<step>.png``:
the Overview and the Object tab with the runs open, after switching to another run, and
the switcher's pop-up when it has one (``ins.switcher.popup()`` returns a widget to grab).
"""

from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("PTYDY_NO_PLUGINS", "1")
os.environ.setdefault("PTYDY_NO_PRELOAD", "1")

SCRATCH = Path(os.path.expanduser("~/scratch"))
DEFAULT = ["ptyrad_validate/PSO/runs/px_g1_c_b32/v1/*",
           "ptyrad_validate/PSO/runs/px_g1_c_b32/v2/*",
           "ptyrad_validate/PSO/runs/ab_kriv/v2/*",
           "ptyrad_plotting/tBL_WSe2/final/2026*"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--out", default=str(SCRATCH / "ptydy_inspector" / "shots"))
    ap.add_argument("--size", default="1600x1000")
    ap.add_argument("--files", action="store_true",
                    help="show the files panel (when the branch has one); names end in _files")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = args.runs or [h for p in DEFAULT for h in sorted(glob.glob(str(SCRATCH / p)))[:1]]

    import pyqtgraph as pg
    from PySide6 import QtCore, QtWidgets

    import ptydy
    from ptydy.gui.main_window import MainWindow

    branch = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True,
                            text=True, cwd=Path(ptydy.__file__).parent).stdout.strip()
    tag = branch.split("/")[-1] + ("_files" if args.files else "")
    pg.setConfigOptions(imageAxisOrder="row-major")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    settings = QtCore.QSettings(str(out / "s.ini"), QtCore.QSettings.Format.IniFormat)
    w = MainWindow(settings=settings, load_plugins_=False)
    ww, hh = (int(v) for v in args.size.split("x"))
    w.resize(ww, hh)
    w.show()
    ins = w.inspector
    w.show_app("inspector")

    def settle():
        t0 = time.time()
        while time.time() - t0 < 120:
            app.processEvents()
            if QtCore.QThreadPool.globalInstance().activeThreadCount() == 0 \
                    and not ins.loader.busy():
                for _ in range(20):  # (and timers such as thumbnails, 250 ms)
                    app.processEvents()
                    time.sleep(0.02)
                return
            time.sleep(0.01)

    def shot(name):
        settle()
        p = out / f"{tag}_{name}.png"
        w.grab().save(str(p))
        print(p)

    for r in runs:
        ins.open_path(r)
        settle()
    if args.files and hasattr(ins, "files_action"):
        ins.files_action.setChecked(True)
    shot("overview")
    ins.show_tab("object")
    shot("object")
    ins.cycle_run(1)
    shot("object_switched")
    sw = getattr(ins, "switcher", None)
    popup = getattr(sw, "popup", None)
    if callable(popup):
        widget = popup()
        if widget is not None:
            settle()
            widget.grab().save(str(out / f"{tag}_popup.png"))
            print(out / f"{tag}_popup.png")
            widget.hide()
    w.resize(1280, 800)
    shot("object_1280")
    w.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
