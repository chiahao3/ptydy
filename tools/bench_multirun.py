"""Benchmark of opening several runs in the result inspector and going back and forth
between them (offscreen GUI, real PtyRAD runs under ~/scratch).

    QT_QPA_PLATFORM=offscreen python tools/bench_multirun.py --out ~/scratch/ptydy_inspector/multirun

For each run: the time from ``open_path`` until its model is drawn on the tab on screen
(the first open reads the file), then ``--rounds`` passes over all runs again
(``open_path`` of a run open already: a switch on a branch with several open runs, a
re-open on one without), on the Overview, Object and Probe tabs. The process RSS and the
model cache's size are recorded after each step. Writes ``bench.json``.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("PTYDY_NO_PLUGINS", "1")
os.environ.setdefault("PTYDY_NO_PRELOAD", "1")

SCRATCH = Path(os.path.expanduser("~/scratch"))
RUNS = {
    "PSO v1 pixel": "ptyrad_validate/PSO/runs/px_g1_c_b32/v1/*",
    "PSO v2 pixel": "ptyrad_validate/PSO/runs/px_g1_c_b32/v2/*",
    "PSO v2 aberration": "ptyrad_validate/PSO/runs/ab_kriv/v2/*",
    "tBL v1": "ptydy_inspector/runs/v1_tBL_small/*",
    "tBL v2": "ptyrad_plotting/tBL_WSe2/final/2026*",
}


def rss_mb() -> float:
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(SCRATCH / "ptydy_inspector" / "multirun"))
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--files", action="store_true", help="with the files panel shown")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    import pyqtgraph as pg
    from PySide6 import QtCore, QtWidgets

    from ptydy.gui.main_window import MainWindow
    from ptydy.gui.workers import wait_all

    pg.setConfigOptions(imageAxisOrder="row-major")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    settings = QtCore.QSettings(str(out / "s.ini"), QtCore.QSettings.Format.IniFormat)
    w = MainWindow(settings=settings, load_plugins_=False)
    w.resize(1600, 1000)
    w.show()
    ins = w.inspector
    w.show_app("inspector")

    def settle(timeout=300.0):
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < timeout:
            wait_all(100)
            app.processEvents()
            if not ins.loader.busy() and QtCore.QThreadPool.globalInstance().activeThreadCount() == 0:
                app.processEvents()
                return time.perf_counter() - t0
        raise RuntimeError("never settled")

    runs = {}
    for name, pattern in RUNS.items():
        hits = sorted(glob.glob(str(SCRATCH / pattern)))
        if hits:
            runs[name] = hits[0]
    if len(runs) < 2:
        print("need at least two runs under ~/scratch", file=sys.stderr)
        return 1
    import ptydy

    branch = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True,
                            text=True, cwd=Path(ptydy.__file__).parent).stdout.strip()
    if args.files and hasattr(ins, "files_action"):
        ins.files_action.setChecked(True)
        branch += " (files panel)"
    res = {"branch": branch, "runs": runs, "open": {}, "switch": {}, "memory": []}

    def step(label, fn):
        t0 = time.perf_counter()
        fn()
        settle()
        dt = time.perf_counter() - t0
        res["memory"].append({"step": label, "rss_mb": rss_mb(),
                              "cache_mb": ins.loader.cache.nbytes / 2**20,
                              "cached": len(ins.loader.cache)})
        return dt

    for tab in ("overview", "object", "probe"):
        if ins.main is not None:
            ins.show_tab(tab)
        for name, path in runs.items():
            if tab == "overview":
                res["open"][name] = step(f"open {name}", lambda p=path: ins.open_path(p))
            if ins.main is not None:
                ins.show_tab(tab)
                settle()
        times = []
        for _ in range(args.rounds):
            for name, path in runs.items():
                times.append(step(f"{tab}: to {name}", lambda p=path: ins.open_path(p)))
        res["switch"][tab] = {"median_s": statistics.median(times), "max_s": max(times),
                              "n": len(times), "reads": ins.loader.reads}
    res["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    res["cache_budget_mb"] = ins.loader.cache.budget / 2**20
    res["open_runs"] = len(getattr(ins, "open_runs", [])) or 1
    (out / f"bench_{branch.replace('/', '_').replace(' ', '_')}.json").write_text(json.dumps(res, indent=2))
    print(f"branch {branch}: {len(runs)} runs, cache budget {res['cache_budget_mb']:.0f} MB")
    for name, t in res["open"].items():
        print(f"  first open {name:20s} {t:7.3f} s")
    for tab, r in res["switch"].items():
        print(f"  switch on {tab:9s} median {1000 * r['median_s']:7.1f} ms, max "
              f"{1000 * r['max_s']:7.1f} ms ({r['n']} switches, {r['reads']} files read in all)")
    print(f"  peak RSS {res['peak_rss_mb']:.0f} MB; last cache "
          f"{res['memory'][-1]['cache_mb']:.0f} MB in {res['memory'][-1]['cached']} models")
    w.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
