"""The screenshots of the documentation, taken from the real GUI on simulated data.

    QT_QPA_PLATFORM=offscreen python tools/docs_shots.py [--only viewer] [--out docs/_static/shots]

Run it after a change to the interface and commit the images that differ, so the docs show
the current release. Each function in ``SHOTS`` takes the screenshots of one docs page, in
the order of its steps. The data are made here from a fixed seed: a 4D-STEM scan of a
MoS2-like monolayer with a few vacancies (80 kV, 25 mrad, 60 Å underfocus, Poisson noise)
and synthetic PtyRAD output folders (``--runs`` takes real ones instead). The ``acbf`` shots need fast-acbf and PyTorch (the CPU
is enough) and are skipped without them.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_SCALE_FACTOR", "1.5")  # sharp on high-density screens
os.environ.setdefault("PTYDY_NO_PRELOAD", "1")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
KV, ALPHA_MRAD, DEFOCUS_A, SCAN_STEP_A = 80.0, 25.0, 60.0, 0.4


# ---------------------------------------------------------------------- data
def demo_dataset(path: Path, n_scan: int = 64, n_det: int = 64, dose: float = 2e4) -> Path:
    """Simulate the scan (one phase-grating slice) and save it as a ptydy HDF5 export."""
    from ptydy.core.datacube import Calibration, DataCube
    from ptydy.io import save_datacube
    from ptydy.recon.synthetic import wavelength

    rng = np.random.default_rng(0)
    lam = wavelength(KV)
    k_max = ALPHA_MRAD / 1e3 / lam
    dk = k_max / 15  # bright-field disk of 15 px radius
    dx = 1 / (n_det * dk)

    # hexagonal lattice: a heavy site and a pair of light atoms per cell, some missing
    size = int(np.ceil(n_scan * SCAN_STEP_A / dx)) + n_det + 2
    yy, xx = np.mgrid[:size, :size] * dx
    phase = np.zeros((size, size))
    a = 3.16
    for i in range(-40, 41):
        for j in range(-40, 41):
            for fy, fx, height in ((0, 0, 0.9), (a / np.sqrt(3), 0, 0.45)):
                y, x = a * np.sqrt(3) / 2 * i + fy + 0.7, a * (j + i / 2) + fx + 0.4
                if not (-2 < y < size * dx + 2 and -2 < x < size * dx + 2):
                    continue
                if height < 0.5 and rng.random() < 0.06:
                    continue  # a vacancy
                phase += height * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / (2 * 0.45**2))
    obj = np.exp(1j * phase)

    k = np.fft.fftfreq(n_det, dx)
    ky, kx = np.meshgrid(k, k, indexing="ij")
    k2 = kx**2 + ky**2
    # C10 = -defocus; psi_k = A exp(-i chi), chi = pi lambda C10 k^2
    psi_k = (k2 <= k_max**2) * np.exp(1j * np.pi * lam * DEFOCUS_A * k2)
    data = np.empty((n_scan, n_scan, n_det, n_det), np.float32)
    for r in range(n_scan):
        for c in range(n_scan):
            y, x = r * SCAN_STEP_A / dx, c * SCAN_STEP_A / dx
            iy, ix = int(y), int(x)
            shift = np.exp(-2j * np.pi * (ky * (y - iy) + kx * (x - ix)) * dx)
            probe = np.fft.fftshift(np.fft.ifft2(psi_k * shift))
            exit_wave = probe * obj[iy:iy + n_det, ix:ix + n_det]
            data[r, c] = np.abs(np.fft.fftshift(np.fft.fft2(exit_wave))) ** 2
    data *= dose / data.sum(axis=(2, 3)).mean()
    data = rng.poisson(data).astype(np.float32)

    cal = Calibration(R_pixel_size=SCAN_STEP_A, R_pixel_units="A", Q_pixel_size=dk,
                      Q_pixel_units="A^-1", voltage=KV * 1e3,
                      convergence_semiangle_mrad=ALPHA_MRAD)
    return save_datacube(DataCube(data, cal, name="demo"), path)


def demo_runs(folder: Path) -> list[Path]:
    from ptydy.recon.synthetic import write_recon_folder

    its = (5, 10, 15, 20)
    return [write_recon_folder(folder / "demo_run_a", iterations=its, n_scan=16),
            write_recon_folder(folder / "demo_run_b", iterations=its, n_scan=16, seed=1,
                               n_slices=5)]


# ---------------------------------------------------------------------- GUI
class Studio:
    """The main window on a private settings file, and a way to photograph it."""

    def __init__(self, out: Path, data: Path, runs: list[Path]):
        import pyqtgraph as pg
        from PySide6 import QtCore, QtWidgets

        from ptydy.gui import theme
        from ptydy.gui.main_window import MainWindow

        pg.setConfigOptions(imageAxisOrder="row-major")
        self.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
        theme.install()
        self.out, self.data, self.runs = out, data, runs
        self.settings = QtCore.QSettings(str(data / "settings.ini"),
                                         QtCore.QSettings.Format.IniFormat)
        self.win = MainWindow(settings=self.settings)
        self.win.resize(1280, 800)
        self.win.show()

    @property
    def acbf(self):
        return next((p for p in getattr(self.win, "loaded_plugins", [])
                     if p.plugin_id == "ptydy.fast_acbf"), None)

    def settle(self, timeout: float = 300.0) -> None:
        """Wait until nothing runs in the background and the window is drawn."""
        from PySide6 import QtCore

        t0 = quiet = time.time()
        while time.time() - quiet < 0.6:  # (thumbnails and redraws are on short timers)
            self.app.processEvents()
            time.sleep(0.01)
            if (QtCore.QThreadPool.globalInstance().activeThreadCount()
                    or self.win.viewer._vi_busy or self.win.inspector.loader.busy()
                    or (self.acbf is not None and self.acbf.busy)):
                quiet = time.time()
            if time.time() - t0 > timeout:
                raise TimeoutError("the window is still busy")

    def shot(self, name: str, widget=None) -> None:
        self.settle()
        path = self.out / f"{name}.png"
        path.parent.mkdir(parents=True, exist_ok=True)
        (widget or self.win).grab().save(str(path))
        print(path.relative_to(self.out), f"{path.stat().st_size / 1024:.0f} KB")


def shots_viewer(s: Studio) -> None:
    from ptydy.core.detectors import DetectorMode, DetectorShape

    v = s.win.viewer
    s.win.show_app("viewer")
    s.shot("viewer/1-start")
    v.open_path(str(s.data / "demo.h5"))
    s.shot("viewer/2-opened")
    v.set_detector_shape(DetectorShape.ANNULUS)
    s.shot("viewer/3-annulus")
    v.set_detector_shape(DetectorShape.CIRCLE)
    v.set_detector_mode(DetectorMode.ICOM)
    s.shot("viewer/4-icom")
    v.set_detector_mode(DetectorMode.INTEGRATING)
    v.set_result_visible(True)
    s.shot("viewer/5-result-fft")
    v.set_result_visible(False)
    v.set_detector_shape(DetectorShape.POINT)


def shots_acbf(s: Studio) -> None:
    if s.acbf is None:
        print("acbf: skipped (fast-acbf is not installed)")
        return
    v = s.win.viewer
    if v.datacube is None:
        v.open_path(str(s.data / "demo.h5"))
        s.settle()
    s.win.show_app("viewer")
    s.acbf._run_simple_menu("tcBF")
    s.shot("acbf/1-tcbf")
    s.acbf._run_simple_menu("acBF")
    s.shot("acbf/2-acbf")
    s.acbf.launch_dashboard()
    s.shot("acbf/3-dashboard")


def shots_inspector(s: Studio) -> None:
    ins = s.win.inspector
    s.win.show_app(ins.app_id)
    s.win.statusBar().clearMessage()
    s.shot("inspector/1-start")
    for run in s.runs:
        ins.open_path(str(run))
        s.settle()
    s.shot("inspector/2-overview")
    ins.show_tab("object")
    s.shot("inspector/3-object")
    ins.show_tab("probe")
    s.shot("inspector/4-probe")
    ins.fit_aberrations()
    s.shot("inspector/5-aberrations")
    ins.show_tab("positions")
    s.shot("inspector/6-positions")


SHOTS = {"viewer": shots_viewer, "acbf": shots_acbf, "inspector": shots_inspector}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=ROOT / "docs" / "_static" / "shots")
    ap.add_argument("--only", choices=SHOTS, action="append", help="these pages only")
    ap.add_argument("--runs", type=Path, nargs="+",
                    help="real PtyRAD output folders for the inspector (their paths show)")
    args = ap.parse_args()
    # a fixed folder: the window shows the path of an open run
    data = Path(tempfile.gettempdir()) / "ptydy-demo"
    data.mkdir()  # (fails if it exists: not ours to overwrite)
    try:
        demo_dataset(data / "demo.h5")
        runs = args.runs or demo_runs(data / "output")
        studio = Studio(args.out.resolve(), data, runs)
        for name in args.only or SHOTS:
            SHOTS[name](studio)
        studio.win.close()
        studio.settings.sync()  # (or it is written again after the folder is gone)
    finally:
        shutil.rmtree(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
