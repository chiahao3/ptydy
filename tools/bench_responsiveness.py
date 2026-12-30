"""How long the result inspector takes to answer a click: opening a run, stepping through
its iterations and switching chips, from the call until the window is painted (offscreen).

    python tools/bench_responsiveness.py [RUN_FOLDER ...] [--out bench.json] [--rounds 3]

Without folders it writes synthetic v2 runs of a realistic size to a temporary folder
(``--slices``, ``--scan``, ``--probe``, ``--saves``). Every number is the median over
``--rounds``; ``gui`` is the longest the event loop was blocked in one go, i.e. how long
the window did not react, ``shown`` the time until the iteration asked for is painted (a
chip that computes in the background, e.g. *Propagate*, is done at ``idle``), ``idle`` the
time until the reads ahead are done too.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("PTYDY_NO_PLUGINS", "1")
os.environ.setdefault("PTYDY_NO_PRELOAD", "1")


def synthetic_runs(root: Path, args) -> list[Path]:
    from ptydy.recon.synthetic import write_recon_folder

    its = tuple(10 * (i + 1) for i in range(args.saves))
    return [write_recon_folder(root / f"run_{name}", "v2", iterations=its, n_probe=args.probe,
                               n_slices=args.slices, n_scan=args.scan, pmodes=6, seed=seed)
            for seed, name in enumerate("ab")]


def evict(folder: Path) -> None:
    """Drop the run's model files from the page cache, so the next read is from the disk
    (or, for a mount, over the network)."""
    if not hasattr(os, "posix_fadvise"):  # Windows, macOS: the "cold" steps may be cached
        return
    for p in folder.glob("model_iter*.hdf5"):
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("runs", nargs="*", type=Path)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--slices", type=int, default=12)
    ap.add_argument("--scan", type=int, default=256)
    ap.add_argument("--probe", type=int, default=256)
    ap.add_argument("--saves", type=int, default=5)
    ap.add_argument("--only", nargs="*", default=("open", "steps", "scrub", "chips", "switch"))
    args = ap.parse_args()

    import pyqtgraph as pg
    from PySide6 import QtCore, QtWidgets

    from ptydy.gui.main_window import MainWindow

    pg.setConfigOptions(imageAxisOrder="row-major", antialias=True)  # as gui/app.py
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    tmp = tempfile.TemporaryDirectory(prefix="ptydy_bench_")
    runs = args.runs or synthetic_runs(Path(tmp.name), args)
    ini = QtCore.QSettings(str(Path(tmp.name) / "s.ini"), QtCore.QSettings.Format.IniFormat)
    w = MainWindow(settings=ini, load_plugins_=False)
    w.resize(1600, 1000)
    w.show()
    w.show_app("inspector")
    app.processEvents()
    ins, pool = w.inspector, QtCore.QThreadPool.globalInstance()
    if not args.runs:
        ins.settle_s = 0  # else files written just now count as still being written
    results: dict[str, dict] = {}

    def settled() -> bool:
        return not ins.loader.busy() and pool.activeThreadCount() == 0

    def on_screen() -> bool:
        return ins.model is not None and ins.wanted is not None \
            and Path(ins.model.path) == ins.path_of(ins.wanted)

    def measure(fn) -> tuple[float, float, float]:
        """(longest block of the event loop, time until the iteration asked for is painted,
        time until idle) of ``fn`` in ms."""
        t0 = time.perf_counter()
        fn()
        app.processEvents()
        blocked = last = time.perf_counter() - t0
        shown = last if on_screen() else None
        quiet = 0
        while quiet < 3:
            t = time.perf_counter()
            app.processEvents()
            dt = time.perf_counter() - t
            if dt > 5e-4 or not settled():
                last, quiet = time.perf_counter() - t0, 0
            else:
                quiet += 1
            if shown is None and on_screen():
                app.processEvents()
                shown = time.perf_counter() - t0
            blocked = max(blocked, dt)
            time.sleep(2e-4)
        return 1e3 * blocked, 1e3 * (last if shown is None else shown), 1e3 * last

    def record(name: str, samples: list[tuple[float, float, float]]) -> None:
        gui, shown, idle = (statistics.median(s[i] for s in samples) for i in range(3))
        results[name] = {"gui_ms": gui, "shown_ms": shown, "idle_ms": idle, "n": len(samples)}
        print(f"  {name:42s} gui {gui:8.1f} ms   shown {shown:8.1f} ms   idle {idle:8.1f} ms",
              flush=True)

    for r in runs:
        evict(r)
    record("open run (first)", [measure(lambda: ins.open_path(runs[0]))])
    if len(runs) > 1:
        record("open second run", [measure(lambda: ins.open_path(runs[1]))])
        ins.open_path(runs[0])
        measure(lambda: None)

    def steps(tab: str) -> None:
        its = ins.iterations
        ins.show_tab(tab)
        measure(lambda: None)
        ins.loader.cache.clear()
        evict(runs[0])
        for name in ("cold", "cached"):
            record(f"step iteration, {tab}, {name}",
                   [measure(lambda i=i: ins.show_iteration(i)) for i in its[::-1]])

    for tab in ("overview", "object", "probe", "positions", "metadata"):
        if "steps" in args.only:
            steps(tab)

    def scrub() -> None:
        """The slider dragged from the last iteration to the first, 30 ms per stop."""
        for i in range(len(ins.iterations) - 1, -1, -1):
            ins.timeline.slider.setValue(i)
            end = time.perf_counter() + 0.03
            while time.perf_counter() < end:
                app.processEvents()
                time.sleep(1e-3)

    if "scrub" in args.only:
        ins.show_tab("object")
        ins.show_iteration(ins.iterations[-1])
        measure(lambda: None)
        ins.loader.cache.clear()
        evict(runs[0])
        t0 = time.perf_counter()
        shown = []
        slot = lambda m: shown.append((m.niter, time.perf_counter() - t0))  # noqa: E731
        ins.model_shown.connect(slot)
        measure(scrub)
        ins.model_shown.disconnect(slot)
        first = next(t for n, t in shown if n == ins.iterations[0])
        results["scrub to the first iteration"] = {"shown_ms": 1e3 * first}
        print(f"  {'drag the slider to the first iteration':42s} shown after {1e3 * first:8.1f} ms")

    def chips(tab: str, sequence) -> None:
        ins.show_tab(tab)
        ins.show_iteration(ins.iterations[-1])
        measure(lambda: None)
        samples: dict[str, list] = {}
        for _ in range(args.rounds):
            for name, fn in sequence:
                samples.setdefault(name, []).append(measure(fn))
        for name, s in samples.items():
            record(f"{tab}: {name}", s)

    ov, pv = ins.views["object"], ins.views["probe"]
    chips("object", [] if "chips" not in args.only else [
        ("Amplitude", lambda: ov.set_quantity("amplitude")),
        ("Depth product", lambda: ov.set_depth("prod")),
        ("Complex", lambda: ov.set_quantity("complex")),
        ("Phase", lambda: ov.set_quantity("phase")),
        ("Depth mean", lambda: ov.set_depth("mean")),
        ("Slice", lambda: ov.set_depth("slice")),
        ("slice slider", lambda: ov.set_slice((ov.slice + 1) % 12 % ov.model.n_slices)),
        ("Ortho", lambda: ov.set_depth("ortho")),
        ("ortho slider", lambda: ov.set_slice((ov.slice + 1) % 12 % ov.model.n_slices)),
        ("Depth sum", lambda: ov.set_depth("sum")),
        ("Full object", lambda: ov.set_fov("full")),
        ("Scanned area", lambda: ov.set_fov("scan")),
        ("FFT", lambda: ov.set_fft(True)),
        ("Image", lambda: ov.set_fft(False)),
        ("Δ previous save", lambda: ov.set_change(True)),
        ("Value", lambda: ov.set_change(False)),
    ])
    chips("probe", [] if "chips" not in args.only else [
        ("Fourier space", lambda: pv.set_space("fourier")),
        ("Phase", lambda: pv.set_quantity("phase")),
        ("Complex", lambda: pv.set_quantity("complex")),
        ("Amplitude", lambda: pv.set_quantity("amplitude")),
        ("Real space", lambda: pv.set_space("real")),
        ("Σ all", lambda: pv.set_mode(None)),
        ("mode 1", lambda: pv.set_mode(1)),
        ("Propagate", lambda: pv.set_depth("propagate")),
        ("One plane", lambda: pv.set_depth("plane")),
    ])
    if len(runs) > 1 and "switch" in args.only:
        for tab in ("overview", "object"):
            ins.show_tab(tab)
            for i in (1, 0):  # both runs in the cache
                measure(lambda i=i: ins.open_path(runs[i]))
            record(f"switch run, {tab}", [measure(lambda i=i: ins.open_path(runs[i % 2]))
                                          for i in range(1, 2 * args.rounds + 1)])
    if args.out:
        args.out.write_text(json.dumps(results, indent=1))
    w.close()
    tmp.cleanup()
    return 0


if __name__ == "__main__":
    sys.exit(main())
