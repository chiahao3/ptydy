"""Benchmarks of the result inspector's core (no GUI): reading model files, indexing
folders, the aberration fit and probe propagation; and the fit's accuracy on probes made
by PtyRAD itself.

    python tools/bench_inspector.py --out ~/scratch/ptydy_inspector/bench [--repeats 5]

Cold reads evict the file from the page cache first (``posix_fadvise(DONTNEED)``, no
root needed); warm reads repeat with the file cached. PtyRAD's own loader
(``ptyrad.io.load.load_ptyrad``, from the installed PtyRAD) is timed on the same files
when it is installed. Writes ``bench.json`` and prints a table.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import resource
import statistics
import sys
import time
from pathlib import Path

import numpy as np

SCRATCH = Path(os.path.expanduser("~/scratch"))
FILES = {
    "v1 tBL 4×583² obj, 4×128² probe": "ptydy_inspector/runs/v1_tBL_small/*/model_iter0024.hdf5",
    "v1 PSO 21×639² obj, 4×256² probe": "ptyrad_validate/PSO/runs/px_g1_c_b32/v1/*/model_iter0200.hdf5",
    "v2 tBL 6×583² obj, 6×128² probe": "ptyrad_plotting/tBL_WSe2/final/2026*/model_iter0200.hdf5",
    "v2 PSO aberration probe": "ptyrad_validate/PSO/runs/ab_kriv/v2/*/model_iter0200.hdf5",
    "v2 PSO INR (hash tables)": "ptyrad_validate/PSO/runs/inr_default/v2/*/model_iter0200.hdf5",
    "v2 tBL k-planes + warp fields": "ptyrad_reps/tBL_WSe2/runs/kplanes_s2_native8/*/model_iter0030.hdf5",
}
FOLDERS = {
    "v1 tBL (12 saved, 205 files)": "ptydy_inspector/runs/v1_tBL_small/*",
    "v2 tBL (20 saved, 403 files)": "ptyrad_plotting/tBL_WSe2/final/2026*",
}
RUNS_ROOT = "ptyrad_validate"


def evict(path: str) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def timed(fn, repeats: int, cold_path: str | None = None) -> dict:
    ts = []
    for _ in range(repeats):
        if cold_path:
            evict(cold_path)
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return {"median_s": statistics.median(ts), "min_s": min(ts), "max_s": max(ts), "n": repeats}


def bench_reads(repeats: int) -> list[dict]:
    from ptydy.recon.model import open_model

    try:
        from ptyrad.io.load import load_ptyrad
    except Exception:
        load_ptyrad = None
    rows = []
    for label, pattern in FILES.items():
        hits = sorted(glob.glob(str(SCRATCH / pattern)))
        if not hits:
            continue
        p = hits[-1]
        m = open_model(p)
        row = {"file": label, "path": p, "size_mb": os.path.getsize(p) / 2**20,
               "model_mb": m.nbytes / 2**20, "format": m.format,
               "ptydy_cold": timed(lambda p=p: open_model(p), repeats, p),
               "ptydy_warm": timed(lambda p=p: open_model(p), repeats),
               "ptydy_header_warm": timed(lambda p=p: open_model(p, arrays=False), repeats)}
        if load_ptyrad is not None:
            row["ptyrad_cold"] = timed(lambda p=p: load_ptyrad(p), repeats, p)
            row["ptyrad_warm"] = timed(lambda p=p: load_ptyrad(p), repeats)
        rows.append(row)
        print(f"{label:<38s} {row['size_mb']:7.1f} MB  ptydy cold {row['ptydy_cold']['median_s']:.3f} s "
              f"warm {row['ptydy_warm']['median_s']:.3f} s header {row['ptydy_header_warm']['median_s']:.3f} s"
              + (f"  | PtyRAD load_ptyrad cold {row['ptyrad_cold']['median_s']:.3f} s warm "
                 f"{row['ptyrad_warm']['median_s']:.3f} s" if "ptyrad_cold" in row else ""), flush=True)
    return rows


def bench_folders(repeats: int) -> list[dict]:
    from ptydy.recon import folder as fo

    rows = []
    for label, pattern in FOLDERS.items():
        hits = sorted(glob.glob(str(SCRATCH / pattern)))
        if not hits:
            continue
        d = hits[0]
        n_files = len(os.listdir(d))
        index = timed(lambda d=d: fo.ReconFolder(d).status(), repeats)
        rf = fo.ReconFolder(d)
        refresh = timed(lambda rf=rf: rf.refresh(), repeats)
        rows.append({"folder": label, "files": n_files, "index_s": index, "refresh_s": refresh})
        print(f"{label:<38s} index+status {index['median_s'] * 1e3:.1f} ms, refresh "
              f"{refresh['median_s'] * 1e3:.2f} ms", flush=True)
    root = SCRATCH / RUNS_ROOT
    if root.exists():
        t0 = time.perf_counter()
        runs = fo.find_runs(root, max_depth=6)
        dt = time.perf_counter() - t0
        rows.append({"folder": f"find_runs(~/scratch/{RUNS_ROOT})", "runs": len(runs), "s": dt})
        print(f"find_runs over ~/scratch/{RUNS_ROOT}: {len(runs)} runs in {dt:.2f} s", flush=True)
    return rows


def bench_compute(repeats: int) -> list[dict]:
    from ptydy.recon import aberrations as ab
    from ptydy.recon import probe as pr
    from ptydy.recon.model import open_model

    rows = []
    for label in ("v1 tBL 4×583² obj, 4×128² probe", "v1 PSO 21×639² obj, 4×256² probe"):
        hits = sorted(glob.glob(str(SCRATCH / FILES[label])))
        if not hits:
            continue
        m = open_model(hits[-1])
        fit = timed(lambda m=m: ab.fit_aberrations(m.probe, m.dx, m.lambd, 3), repeats)
        z = np.linspace(-200, 200, 81)
        prop = timed(lambda m=m, z=z: pr.propagate(m.probe, m.dx, m.lambd, z), repeats)
        zr = timed(lambda m=m: pr.default_z_range(m.probe, m.dx, m.lambd,
                                                  m.slice_thickness * m.n_slices), repeats)
        rows.append({"probe": label, "fit_order3": fit, "propagate_81_planes": prop,
                     "auto_z_range": zr})
        print(f"{label:<38s} fit {fit['median_s'] * 1e3:.0f} ms, propagate 81 planes "
              f"{prop['median_s'] * 1e3:.0f} ms, auto z range {zr['median_s'] * 1e3:.0f} ms",
              flush=True)
    return rows


def bench_fit_accuracy() -> list[dict]:
    """Coefficients of probes made by PtyRAD's make_stem_probe, recovered with noise."""
    try:
        from ptyrad.optics.probe import make_stem_probe
    except Exception:
        return []
    from ptydy.recon import aberrations as ab
    from ptydy.recon.synthetic import wavelength

    rng = np.random.default_rng(0)
    cases = [
        ("80 kV 24.9 mrad 128 px dx 0.15", 80, 24.9, 128, 0.15,
         {"C10": 120.0, "C12a": 15.0, "C12b": -22.0, "C21a": 600.0, "C21b": -350.0,
          "C23a": 400.0, "C23b": 250.0, "C30": 2.0e4}),
        ("300 kV 21.4 mrad 256 px dx 0.094", 300, 21.4, 256, 0.0936,
         {"C10": 200.0, "C12a": -30.0, "C12b": 10.0, "C21a": 900.0, "C21b": 300.0,
          "C23a": -500.0, "C23b": 200.0, "C30": 5.0e4}),
    ]
    rows = []
    for label, kv, alpha, n, dx, true in cases:
        p0 = make_stem_probe(kv, alpha, n, dx, dict(true)).astype(np.complex64)
        for noise in (0.0, 0.02, 0.05, 0.1):
            p = p0 + noise * np.abs(p0).max() * (rng.standard_normal(p0.shape)
                                                  + 1j * rng.standard_normal(p0.shape))
            fit = ab.fit_aberrations(p[None], dx, wavelength(kv), max_order=3)
            err = {k: float(fit.coefficients[k] - v) for k, v in true.items()}
            rows.append({"case": label, "noise": noise, "true": true, "error": err,
                         "phase_rms": fit.phase_rms, "fidelity": fit.fidelity})
            print(f"{label:<34s} noise {noise:4.2f}: " + ", ".join(
                f"{k} {e:+.3g}" for k, e in err.items()) + f"  (RMS {fit.phase_rms:.3f} rad)",
                flush=True)
    return rows


def bench_startup(repeats: int) -> dict:
    """Time to import the GUI and build the window, as in `ptydy` (offscreen, no plugins)."""
    import subprocess

    code = r'''
import os, sys, time
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen"); os.environ["PTYDY_NO_PLUGINS"] = "1"
t0 = time.perf_counter()
import pyqtgraph as pg
from PySide6 import QtWidgets, QtCore
from ptydy.gui.main_window import MainWindow
t1 = time.perf_counter()
app = QtWidgets.QApplication(sys.argv[:1])
s = QtCore.QSettings(sys.argv[1], QtCore.QSettings.Format.IniFormat)
w = MainWindow(settings=s, load_plugins_=False); w.show(); app.processEvents()
t2 = time.perf_counter()
print(t1 - t0, t2 - t1)
'''
    out = {"imports_s": [], "window_s": []}
    ini = str(Path(os.environ.get("TMPDIR", "/tmp")) / "ptydy_bench_settings.ini")
    for _ in range(repeats):
        r = subprocess.run([sys.executable, "-I", "-c", code, ini], capture_output=True,
                           text=True, env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
        a, b = (float(v) for v in r.stdout.split()[-2:])
        out["imports_s"].append(a)
        out["window_s"].append(b)
    print(f"start-up: imports {statistics.median(out['imports_s']):.3f} s, window "
          f"{statistics.median(out['window_s']):.3f} s (median of {repeats})", flush=True)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(SCRATCH / "ptydy_inspector/bench"))
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--only", nargs="*", default=None,
                    help="reads folders compute accuracy startup")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    only = set(args.only or ["reads", "folders", "compute", "accuracy", "startup"])
    res = {"python": sys.version.split()[0], "host": os.uname().nodename,
           "date": time.strftime("%Y-%m-%d %H:%M")}
    if "reads" in only:
        res["reads"] = bench_reads(args.repeats)
    if "folders" in only:
        res["folders"] = bench_folders(args.repeats)
    if "compute" in only:
        res["compute"] = bench_compute(args.repeats)
    if "accuracy" in only:
        res["fit_accuracy"] = bench_fit_accuracy()
    if "startup" in only:
        res["startup"] = bench_startup(args.repeats)
    res["max_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    tag = "_".join(sorted(only))
    (out / f"bench_{tag}.json").write_text(json.dumps(res, indent=1, default=str))
    print(f"wrote {out / f'bench_{tag}.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
