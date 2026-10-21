"""Benchmark of several datasets open in the data viewer, with fast-acbf (offscreen GUI,
real datasets on local disk, the GPU if there is one).

    QT_QPA_PLATFORM=offscreen python tools/bench_viewer_tabs.py --part multi
    QT_QPA_PLATFORM=offscreen python tools/bench_viewer_tabs.py --part single   # any branch

``--part single`` times the one-dataset paths with APIs that exist before the tabs too
(run it from a worktree of ``dev`` to compare): start-up, opening each dataset until its
virtual image is drawn, an annulus virtual image, the first tcBF and a C10 step.

``--part multi`` opens all datasets side by side and times switching between them
(``switch_to`` until the event queue is empty, i.e. drawn): point and annulus detectors,
the result pane, a tcBF image in the virtual pane, the files panel shown; and counts the
virtual images and solver builds a switch causes (should be none). Then fast-acbf: tcBF
on each dataset, then a C10 step after each switch (the solver of a dataset shown before
is reused) against one after a forced rebuild; host and GPU memory with every solver
kept. Writes ``bench_<part>.json`` in ``--out``.

Datasets: ``--data`` (default ``~/scratch/ptydy_viewer_tabs/data``), one EMPAD file per
sub-folder; a folder called ``*mmap*`` is opened memory-mapped.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("PTYDY_NO_PRELOAD", "1")

DATA = Path(os.path.expanduser("~/scratch/ptydy_viewer_tabs/data"))


def rss_mb() -> float:
    with open("/proc/self/statm") as f:
        return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**20


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=("single", "multi"), default="multi")
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--out", default=str(DATA.parent / "bench"))
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--no-acbf", action="store_true")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(args.data).glob("*/scan_x*_y*.raw"))
    if not files:
        print(f"no datasets under {args.data}", file=sys.stderr)
        return 1

    t_import = time.perf_counter()
    import pyqtgraph as pg
    from PySide6 import QtCore, QtWidgets

    import ptydy
    from ptydy.core import detectors as det
    from ptydy.core.detectors import DetectorShape
    from ptydy.gui.main_window import MainWindow
    from ptydy.gui.workers import wait_all

    pg.setConfigOptions(imageAxisOrder="row-major")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    settings = QtCore.QSettings(str(out / f"s_{args.part}.ini"),
                                QtCore.QSettings.Format.IniFormat)
    settings.clear()
    t0 = time.perf_counter()
    w = MainWindow(settings=settings, load_plugins_=not args.no_acbf)
    w.resize(1600, 1000)
    w.show()
    app.processEvents()
    startup = {"imports_s": t0 - t_import, "window_s": time.perf_counter() - t0}
    v = w.viewer
    plugin = next((p for p in getattr(w, "loaded_plugins", [])
                   if p.plugin_id == "ptydy.fast_acbf"), None)
    branch = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], capture_output=True,
                            text=True, cwd=Path(ptydy.__file__).parent).stdout.strip()

    def idle(timeout=600.0) -> float:
        """Run the event loop until no worker or job is left; the time it took."""
        t = time.perf_counter()
        while time.perf_counter() - t < timeout:
            wait_all(50)
            app.processEvents()
            busy = (v._vi_busy or v._vi_pending is not None
                    or QtCore.QThreadPool.globalInstance().activeThreadCount() > 0
                    or (plugin is not None and plugin.busy))
            if not busy:
                app.processEvents()
                return time.perf_counter() - t
        raise RuntimeError("never idle")

    def open_one(path: Path) -> float:
        v.settings.setValue("load/memory", "never" if "mmap" in path.parent.name else "auto")
        t = time.perf_counter()
        v.open_path(str(path))
        while v.datacube is None or Path(str(v.datacube.source)) != path:
            app.processEvents()
            time.sleep(0.002)
        idle()
        return time.perf_counter() - t

    def run_acbf(fn) -> float:
        t = time.perf_counter()
        fn()
        idle()
        return time.perf_counter() - t

    res = {"branch": branch, "part": args.part, "files": [str(f) for f in files],
           "startup": startup}
    names = [f.parent.name for f in files]

    if args.part == "single":
        res["open_s"], res["annulus_s"], res["tcbf_s"], res["c10_step_s"] = {}, {}, {}, {}
        for f, name in zip(files, names, strict=True):
            res["open_s"][name] = open_one(f)
            t = time.perf_counter()
            v.set_detector_shape(DetectorShape.ANNULUS)
            idle()
            res["annulus_s"][name] = time.perf_counter() - t
            v.set_detector_shape(DetectorShape.POINT)
            idle()
            if plugin is not None:
                res["tcbf_s"][name] = run_acbf(lambda: plugin._run_simple_menu("tcBF"))
                c10 = plugin.config.aberrations.get("C10", 0.0)
                res["c10_step_s"][name] = run_acbf(lambda c=c10: plugin._run_set_c10(c + 10))
        res["rss_mb"] = rss_mb()
        _write(out, res)
        print(json.dumps(res, indent=1))
        return 0

    # ---------------------------------------------------------------- several open
    res["open_s"] = {name: open_one(f) for f, name in zip(files, names, strict=True)}
    res["rss_after_open_mb"] = rss_mb()
    entries = list(v.open_datasets)
    calls = {"virtual_image": 0}
    real_vi = det.virtual_image

    def counting(*a, **k):
        calls["virtual_image"] += 1
        return real_vi(*a, **k)

    det.virtual_image = counting

    def switching(label: str, rounds: int = args.rounds) -> dict:
        times = []
        before = calls["virtual_image"]
        for _ in range(rounds):
            for e in entries:
                t = time.perf_counter()
                v.switch_to(e)
                app.processEvents()  # layout and paint (offscreen backing store)
                app.processEvents()
                times.append(time.perf_counter() - t)
        idle()
        r = {"median_ms": 1e3 * statistics.median(times), "max_ms": 1e3 * max(times),
             "n": len(times), "virtual_images": calls["virtual_image"] - before}
        res.setdefault("switch", {})[label] = r
        print(f"  switch, {label:32s} median {r['median_ms']:6.1f} ms  max "
              f"{r['max_ms']:6.1f} ms  ({r['virtual_images']} virtual images computed)")
        return r

    print(f"branch {branch}: {len(entries)} datasets open")
    switching("point detectors")
    for e in entries:  # each dataset its own annulus (computed once here)
        v.switch_to(e)
        v.set_detector_shape(DetectorShape.ANNULUS)
        idle()
    switching("annulus detectors")
    v.set_result_visible(True)
    idle()
    switching("annulus + result pane (FFT)")
    v.files_action.setChecked(True)
    idle()
    switching("+ files panel")
    v.set_result_visible(False)
    v.files_action.setChecked(False)
    # what a switch would cost if it recomputed the virtual image (the alternative)
    times = []
    for e in entries:
        v.switch_to(e)
        t = time.perf_counter()
        v.update_virtual_image()
        idle()
        times.append(time.perf_counter() - t)
    res["recompute_annulus_ms"] = {n: 1e3 * t for n, t in zip(names, times, strict=True)}
    print("  recomputing the annulus image instead: "
          + ", ".join(f"{n} {1e3 * t:.0f} ms" for n, t in zip(names, times, strict=True)))

    if plugin is not None:
        import torch

        builds = {"n": 0}
        from ptydy.plugins.fast_acbf import worker as wmod

        real_build = wmod.build_solver

        def counting_build(*a, **k):
            builds["n"] += 1
            return real_build(*a, **k)

        wmod.build_solver = counting_build
        cuda = torch.cuda.is_available()
        gpu0 = torch.cuda.memory_allocated() if cuda else 0
        res["tcbf_s"], res["rss_after_tcbf_mb"], res["gpu_after_tcbf_mb"] = {}, {}, {}
        for e, name in zip(entries, names, strict=True):
            v.switch_to(e)
            v.set_detector_shape(DetectorShape.POINT)
            idle()
            res["tcbf_s"][name] = run_acbf(lambda: plugin._run_simple_menu("tcBF"))
            res["rss_after_tcbf_mb"][name] = rss_mb()
            if cuda:
                torch.cuda.synchronize()
                res["gpu_after_tcbf_mb"][name] = (torch.cuda.memory_allocated() - gpu0) / 2**20
            print(f"  tcBF on {name:10s} {res['tcbf_s'][name]:6.2f} s, RSS "
                  f"{res['rss_after_tcbf_mb'][name]:.0f} MB, GPU "
                  f"{res['gpu_after_tcbf_mb'].get(name, 0):.0f} MB")
        res["solvers_kept"] = sum(plugin._state_of(e.datacube).job_state.solver is not None
                                  for e in entries)
        switching("with fast-acbf results (tcBF shown)")
        before = builds["n"]
        steps = []
        for _ in range(2):
            for e in entries:
                v.switch_to(e)
                idle()
                keep = plugin.job_state.solver is not None
                c10 = plugin.config.aberrations.get("C10", 0.0)
                steps.append((e, keep, run_acbf(lambda c=c10: plugin._run_set_c10(c + 5))))
        res["c10_step_after_switch_ms"] = {
            "median": 1e3 * statistics.median(t for _, _, t in steps),
            "max": 1e3 * max(t for _, _, t in steps),
            "solver_builds": builds["n"] - before, "n": len(steps),
            "kept_before_step": sum(k for _, k, _ in steps)}
        rebuild = []
        for e in entries:  # the same step with the solver gone (what a reset costs)
            v.switch_to(e)
            idle()
            plugin._state_of(e.datacube).job_state.signature = ("forced rebuild",)
            c10 = plugin.config.aberrations.get("C10", 0.0)
            rebuild.append(run_acbf(lambda c=c10: plugin._run_set_c10(c + 5)))
        res["c10_step_rebuild_ms"] = {n: 1e3 * t for n, t in zip(names, rebuild, strict=True)}
        print(f"  C10 step after a switch: median "
              f"{res['c10_step_after_switch_ms']['median']:.0f} ms, "
              f"{res['c10_step_after_switch_ms']['solver_builds']} solver builds; with a "
              "rebuild: " + ", ".join(f"{n} {1e3 * t:.0f} ms"
                                       for n, t in zip(names, rebuild, strict=True)))
        res["solver_cache_budget_gb"] = __import__(
            "ptydy.plugins.fast_acbf.plugin", fromlist=["x"]).solver_cache_bytes() / 2**30
        res["rss_end_mb"] = rss_mb()
        if cuda:
            res["gpu_end_mb"] = (torch.cuda.memory_allocated() - gpu0) / 2**20
    det.virtual_image = real_vi
    import gc
    import weakref

    alive = [weakref.ref(x.datacube) for x in entries]
    entries.clear()  # the benchmark's own references to the datasets
    steps = e = None  # noqa: F841

    t = time.perf_counter()
    v.close_all()
    idle()
    res["close_all_s"] = time.perf_counter() - t
    app.processEvents()  # (deleteLater: as the event loop would)
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    gc.collect()
    res["alive_after_close"] = sum(r() is not None for r in alive)
    res["rss_after_close_mb"] = rss_mb()
    print(f"  RSS: {res['rss_after_open_mb']:.0f} MB with the datasets open, "
          f"{res.get('rss_end_mb', 0):.0f} MB with every solver, "
          f"{res['rss_after_close_mb']:.0f} MB after Close all ({1e3 * res['close_all_s']:.0f} ms, "
          f"{res['alive_after_close']} datasets still referenced)")
    _write(out, res)
    w.close()
    return 0


def _write(out: Path, res: dict) -> None:
    name = f"bench_{res['part']}_{res['branch'].replace('/', '_')}.json"
    (out / name).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    sys.exit(main())
