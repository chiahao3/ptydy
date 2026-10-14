"""Offscreen smoke test of the result inspector: open PtyRAD outputs, visit every tab,
save screenshots, time the steps.

    QT_QPA_PLATFORM=offscreen python tools/inspector_smoke.py <run folder | model file> ... \
        --out /tmp/ptydy_inspector_smoke [--size 1600x1000] [--play]

Prints one line per step (with its time) and any exception; exits non-zero if a step
failed.
"""

# ruff: noqa: B023  (step() calls each lambda right away, inside the loop iteration)
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("PTYDY_NO_PRELOAD", "1")


def wait(app, ins, timeout=120.0):
    from PySide6 import QtCore

    t0 = time.time()
    while time.time() - t0 < timeout:
        app.processEvents()
        if QtCore.QThreadPool.globalInstance().activeThreadCount() == 0 \
                and not ins.loader.busy():
            app.processEvents()
            return True
        time.sleep(0.01)
    return False


def watch(app, win, ins, out: Path, seconds: float) -> int:
    """Run the event loop (the app's own refresh timer polls the folder) and print every
    change of state, iteration or saved models."""
    ins.show_tab("overview")
    t0 = time.time()
    last = None
    n_shots = 0
    while time.time() - t0 < seconds:
        app.processEvents()
        time.sleep(0.05)
        st = ins.status
        key = (st.state if st else None, st.iteration if st else None, tuple(ins.iterations),
               ins.model.niter if ins.model else None)
        if key != last:
            stamp = time.strftime("%H:%M:%S")
            eta = f"{st.eta_s:.0f} s" if st and st.eta_s is not None else "-"
            print(f"  {stamp} state={key[0]} iter={key[1]} saved={list(key[2])} "
                  f"shown={key[3]} eta={eta} following={ins.timeline.following}", flush=True)
            if last is not None and key[2] != last[2]:
                wait(app, ins)
                win.grab().save(str(out / f"watch_{n_shots:02d}_saved_{key[2][-1]}.png"))
                n_shots += 1
            last = key
        if st is not None and st.state in ("finished", "failed") and ins.model is not None:
            wait(app, ins)
            win.grab().save(str(out / f"watch_{n_shots:02d}_{st.state}.png"))
            print(f"  run {st.state}; stop watching")
            break
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--out", default="/tmp/ptydy_inspector_smoke")
    ap.add_argument("--size", default="1600x1000")
    ap.add_argument("--play", action="store_true", help="also play through all iterations")
    ap.add_argument("--theme", default=None)
    ap.add_argument("--watch", type=float, default=0.0,
                    help="after the steps, keep the last run open this many seconds (live "
                         "polling as in the app) and report each change, with screenshots")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    w, h = (int(v) for v in args.size.split("x"))

    import pyqtgraph as pg
    from PySide6 import QtCore, QtWidgets

    pg.setConfigOptions(imageAxisOrder="row-major")
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    from ptydy.gui.main_window import MainWindow

    settings = QtCore.QSettings(str(out / "settings.ini"), QtCore.QSettings.Format.IniFormat)
    if args.theme:
        settings.setValue("theme", args.theme)
    win = MainWindow(settings=settings, load_plugins_=False)
    win.resize(w, h)
    win.show()
    app.processEvents()
    ins = win.inspector
    failures = 0

    def step(name, fn, shot=None):
        nonlocal failures
        t0 = time.perf_counter()
        try:
            fn()
            wait(app, ins)
            dt = time.perf_counter() - t0
            print(f"  ok   {name:<34s} {dt:7.3f} s")
        except Exception:
            failures += 1
            print(f"  FAIL {name}")
            traceback.print_exc()
            return
        if shot:
            win.grab().save(str(out / f"{shot}.png"))

    for i, p in enumerate(args.paths):
        tag = f"{i:02d}_{Path(p).name[:40]}"
        print(f"{p}")
        step("open", lambda p=p: win.inspect(p), f"{tag}_overview")
        if ins.model is None:
            print("  (no model shown)")
            continue
        m = ins.model
        print(f"       {m.format_label}, iter {m.niter}, {len(ins.iterations)} saved, object "
              f"{m.object_shape}, probe {m.probe.shape}, state {ins.status.state if ins.status else '-'}")
        ov = ins.views["object"]
        step("object: phase sum", lambda: ins.show_tab("object"), f"{tag}_object")
        if m.n_slices > 1:
            step("object: ortho", lambda: ov.set_depth("ortho"), f"{tag}_object_ortho")
            step("object: amplitude slice", lambda: (ov.set_depth("slice"), ov.set_quantity("amplitude")))
            ov.set_depth("sum")
        step("object: FFT", lambda: (ov.set_quantity("phase"), ov.set_fft(True)), f"{tag}_object_fft")
        ov.set_fft(False)
        pv = ins.views["probe"]
        step("probe: real amplitude", lambda: ins.show_tab("probe"), f"{tag}_probe")
        step("probe: fourier phase", lambda: (pv.set_space("fourier"), pv.set_quantity("phase")),
             f"{tag}_probe_k_phase")
        step("probe: Σ all, then phase", lambda: (pv.set_mode(None), pv.set_quantity("phase")),
             f"{tag}_probe_sum_phase")
        pv.set_quantity("amplitude")
        pv.set_space("real")
        pv.set_mode(0)
        step("probe: propagate", lambda: ins.propagate_probe(), f"{tag}_probe_prop")
        pv.set_depth("plane")
        step("probe: fit aberrations", lambda: ins.fit_aberrations(), f"{tag}_probe_fit")
        fit = pv.aberrations.result
        if fit is not None:
            pol = fit.polar()
            print(f"       fit: C10 {fit.coefficients['C10']:.4g} Å, |C12| {pol['C12'][0]:.4g} Å, "
                  f"phase RMS {fit.phase_rms:.3f} rad, fidelity {fit.fidelity:.4f}"
                  + (f"; PtyRAD focus z = {pv.focus_z:.4g} Å" if pv.focus_z is not None else ""))
        pv.show_aberrations(False)
        step("positions", lambda: ins.show_tab("positions"), f"{tag}_positions")
        step("figures", lambda: ins.show_tab("figures"), f"{tag}_figures")
        fv = ins.views["figures"]
        if fv.drawn_root.childCount():
            step("figures: draw with PtyRAD", lambda: fv.select("drawn", "convergence"),
                 f"{tag}_figures_drawn")
        step("metadata", lambda: ins.show_tab("metadata"), f"{tag}_metadata")
        step("params", lambda: ins.show_tab("params"), f"{tag}_params")
        step("log", lambda: ins.show_tab("log"), f"{tag}_log")
        ins.show_tab("overview")
        if args.play and len(ins.iterations) > 1:
            ins.timeline.speed.setValue(30)

            def play():
                ins.timeline._go(0)
                wait(app, ins)
                ins.timeline.set_playing(True)
                t0 = time.time()
                while ins.timeline.playing and time.time() - t0 < 300:
                    app.processEvents()
                    time.sleep(0.005)

            reads0 = ins.loader.reads
            t0 = time.perf_counter()
            step("play all iterations (overview)", play)
            n = len(ins.iterations)
            import resource

            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            print(f"       {n} iterations in {time.perf_counter() - t0:.2f} s, "
                  f"{ins.loader.reads - reads0} file reads; cache {ins.loader.cache.nbytes / 2**20:.0f} MB "
                  f"of {ins.loader.cache.budget / 2**20:.0f} MB, peak RSS {rss:.0f} MB")
            step("play again (cached)", play)
    if args.watch > 0:
        failures += watch(app, win, ins, out, args.watch)
    win.close()
    print("failures:", failures)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
