"""The GIFs of ptydy, recorded from the real GUI: the scenes and the stories made of them.

    python tools/record_gif.py STORY --data SCAN --run RUN [--out FILE] [--gifski PATH]
    python tools/record_gif.py --list

A *scene* is a function that shows one feature; a *story* is a list of scenes, and scenes it
only needs to get there run off camera. To show a new feature, write a scene and add a story
(``notes/dev/recording_gifs.md``).

``--data`` is the raw tBL-WSe2 scan of the moiré phason paper (doi.org/10.5281/zenodo.15283331,
"Figure 4.zip"; its calibration is added here), or any dataset ptydy exported. ``--run`` is a
PtyRAD output folder of it with several saved iterations, made with
``tools/demo_ptyrad_params.yaml``. They are copied to a temporary folder with a short name,
which is what the window shows, and the folders in the copied log and params are cut to file
names. The fast-acbf scenes need fast-acbf, and a GPU for a sensible pace.
"""

from __future__ import annotations

import argparse
import re
import shutil
import time
from pathlib import Path
from types import SimpleNamespace

from gui_recorder import FPS, button, in_box, in_pane, record


def tbl_wse2(raw: Path, out: Path) -> Path:
    """The tBL-WSe2 scan of the moiré phason paper as a calibrated ptydy export: 80 kV,
    24.9 mrad, 0.429 Å steps, dk = 0.03978 Å⁻¹ (from its PtyRAD results). The patterns are
    flipped up-down; that is left out, for the orientation search to find."""
    from ptydy.io import open_datacube, save_datacube

    dc = open_datacube(str(raw))
    cal = dc.calibration
    cal.set_R_pixel_size(0.429)
    cal.set_R_pixel_units("A")
    cal.set_Q_pixel_size(0.039778)
    cal.set_Q_pixel_units("A^-1")
    cal["voltage"] = 80e3
    cal["convergence_semiangle_mrad"] = 24.9
    return save_datacube(dc, out)


def copy_run(run: Path, out: Path) -> Path:
    """A copy of a PtyRAD output folder without the folders in its log and params."""
    shutil.copytree(run, out)
    for f in out.iterdir():
        if f.suffix in (".txt", ".yaml", ".yml", ".log"):
            f.write_text(re.sub(r"/(?:home|mnt|scratch|Users)/[^'\"\n]*/", "", f.read_text()))
    return out


# ---------------------------------------------------------------- scenes: scene(rec, win, files)
def plugin(win):
    """The fast-acbf plugin."""
    return next(p for p in win.loaded_plugins if p.plugin_id == "ptydy.fast_acbf")


def show_app(rec, win, app_id: str) -> None:
    rec.click(win.rail.widgetForAction(win.rail.actions_by_id[app_id]))


def show_tab(rec, win, name: str):
    """Click a tab of the result inspector; returns its view."""
    ins = win.inspector
    bar = ins.tabs.tabBar()
    i = next(i for i in range(bar.count()) if bar.tabText(i) == name)
    rec.click(bar, at=bar.tabRect(i).center())
    rec.wait()
    rec.hold(0.2)
    return ins.views[name.lower()]


def open_dataset(rec, win, files) -> None:
    """Drop the dataset on the window."""
    rec.hold(0.4)
    rec.drop(files.dataset, win.rect().center())
    rec.wait(1.0)
    rec.hold(0.5)


def virtual_detectors(rec, win, files) -> None:
    """An annular detector, dragged out of the bright-field disk."""
    v = win.viewer
    rec.click(button(v.detector_shape_buttons, "Annulus"))
    rec.wait()
    pane, d45 = v.diffraction_pane, 0.5**0.5
    for key, radius in (("R_outer", 44), ("R_inner", 17)):  # out of the bright-field disk
        g = v.detector.info()["geometry"]
        a, b = g[key] * d45, radius * d45
        rec.drag(in_pane(win, pane, g["row"] + a, g["col"] + a),
                 in_pane(win, pane, g["row"] + b, g["col"] + b), seconds=0.7)
        rec.wait()
    print("        ", v.detector.info()["geometry"])
    rec.move(in_pane(win, pane, 14, 112), 0.3)  # off the circles, so none stays highlighted
    rec.hold(0.7)


def scan_position(rec, win, files) -> None:
    """Drag the scan position; the diffraction pattern follows."""
    v = win.viewer
    g = v.scan_selector.info()["geometry"]
    rec.move(in_pane(win, v.virtual_pane, g["row"], g["col"]))
    rec.press()
    for row, col in ((40, 88), (88, 96)):
        rec.move(in_pane(win, v.virtual_pane, row, col), 0.7)
    rec.release()
    rec.hold(0.3)


def orientation_search(rec, win, files) -> None:
    """Dataset orientation, with Optimize Orientation."""
    acbf = plugin(win)
    rec.menu(acbf.ribbon.tcbf_button, "Dataset orientation…")
    rec.wait()
    dialog = acbf.simple_menu_orientation_dialog
    rec.hold(0.4)
    # an up-down flip and a left-right one differ by 180 degrees, which tcBF cannot tell from
    # the other sign of the defocus; this scan is overfocused (C10 > 0 in its PtyRAD run)
    combo = dialog.orientation_form.focus_sign_combo
    rec.click(combo)
    combo.hidePopup()
    combo.setCurrentText(next(t for t in map(combo.itemText, range(combo.count()))
                              if t.lower().startswith("over")))
    rec.hold(0.5)
    rec.click(dialog.optimize_btn)
    rec.wait(1.5)
    print("        ", acbf.config.coord_transform(), acbf.config.aberrations)
    rec.hold(1.2)
    rec.click(button(dialog, "OK"))
    rec.wait()


def tcbf(rec, win, files) -> None:
    """A tcBF reconstruction from the ribbon."""
    from PySide6 import QtCore

    acbf = plugin(win)
    rec.click(acbf.ribbon.tcbf_button, at=QtCore.QPoint(
        14, acbf.ribbon.tcbf_button.rect().center().y()))
    rec.wait(1.5)
    print("        ", acbf.config.max_alpha_mrad, acbf.config.aberrations)
    rec.hold(1.2)


def through_defocus(rec, win, files) -> None:
    """The fast-acbf app: a depth stack in the orthogonal view, dragged through defocus."""
    acbf = plugin(win)
    show_app(rec, win, "fast_acbf")
    rec.wait()
    dash = acbf.dashboard
    rec.click(button(dash.depth_buttons, "3D"))
    rec.type(dash.slices_spin.lineEdit(), "21")
    rec.click(dash.compute_btn)
    rec.wait(1.5)
    rec.click(dash.ortho_btn)
    rec.click(acbf.app.panel_button)  # more room for the views
    rec.wait()
    rec.hold(0.5)
    ortho = dash.recon_ortho
    nz, height, x = len(ortho.stack), ortho.z_height, ortho._xy[0]
    zs = [(z + 0.5) * height for z in (ortho.z, 1, nz - 2, ortho.z)]
    points = [in_box(win, ortho.vb_xz, z, x) for z in zs]
    rec.move(points[0])
    rec.press()
    for point, seconds in zip(points[1:], (0.8, 1.6, 0.8), strict=True):
        rec.move(point, seconds)
    rec.release()
    rec.hold(0.6)


def open_result(rec, win, files) -> None:
    """Drop the PtyRAD run on the result inspector and play its iterations."""
    ins = win.inspector
    show_app(rec, win, ins.app_id)
    rec.hold(0.2)
    rec.drop(files.run, win.rect().center())
    rec.wait(1.0)
    rec.hold(1.2)
    ins.timeline.speed.setValue(8)
    rec.click(ins.timeline.play_button)
    t0 = time.time()
    while ins.timeline.play_button.isChecked() and time.time() - t0 < 12:
        rec.frame()
    rec.wait()
    rec.hold(0.4)


def result_object(rec, win, files) -> None:
    """The object: orthogonal view, slices, FFT."""
    obj = show_tab(rec, win, "Object")
    rec.click(button(obj.depth_buttons[0], "Ortho"))
    rec.wait()
    rec.hold(0.5)
    last = obj.slice_sliders[1].slider.maximum()
    rec.slide(obj.slice_sliders[1].slider, last, 0, last // 2)
    rec.hold(0.4)
    rec.click(button(obj.depth_buttons[1], "Depth sum"))
    rec.wait()
    rec.click(button(obj.fft_buttons[0], "FFT"))
    rec.wait()
    rec.hold(1.0)


def result_probe(rec, win, files) -> None:
    """The probe in real and Fourier space."""
    probe = show_tab(rec, win, "Probe")
    rec.hold(0.4)
    rec.click(button(probe.space_buttons, "Fourier space"))
    rec.wait()
    rec.hold(1.0)


def result_files(rec, win, files) -> None:
    """PtyRAD's figures, the params and the log; back to the overview."""
    figures = show_tab(rec, win, "Figures")
    saved = [figures.saved_root.child(i) for i in range(figures.saved_root.childCount())]
    wanted = ("convergence", "obj phase overview", "probe propagation")
    for item in [i for i in saved if i.text(0) in wanted] or saved[:3]:
        rec.click(figures.tree.viewport(), at=figures.tree.visualItemRect(item).center())
        rec.wait()
        rec.hold(0.4)
    rec.scroll(show_tab(rec, win, "Params").text, 1.0, 1.0)
    rec.hold(0.3)
    rec.scroll(show_tab(rec, win, "Log").text, 1.0, 0.8)
    rec.hold(0.6)
    show_tab(rec, win, "Overview")
    rec.hold(1.2)


# ---------------------------------------------------------------- stories
README = [open_dataset, virtual_detectors, scan_position, orientation_search, tcbf,
          through_defocus, open_result, result_object, result_probe, result_files]
STORIES = {  # name: (what it shows, scenes run off camera first, scenes recorded)
    "readme": ("the whole workflow, assets/demo.gif", [], README),
    "detectors": ("virtual detectors and scan position", [open_dataset],
                  [virtual_detectors, scan_position]),
    "tcbf": ("orientation search and tcBF", [open_dataset], [orientation_search, tcbf]),
    "defocus": ("the tcBF stack through defocus", [open_dataset, orientation_search, tcbf],
                [through_defocus]),
    "result": ("a PtyRAD result", [], [open_result, result_object, result_probe,
                                       result_files]),
}


def play(rec, win, files, before, scenes) -> None:
    with rec.off_camera():
        for scene in before:
            scene(rec, win, files)
    for scene in scenes:
        print(f"{rec.n / FPS:5.1f} s  {scene.__name__}", flush=True)
        scene(rec, win, files)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("story", nargs="?", choices=STORIES)
    ap.add_argument("--list", action="store_true", help="the stories")
    ap.add_argument("--data", type=Path, help="the 4D-STEM scan")
    ap.add_argument("--run", type=Path, help="the PtyRAD output folder")
    ap.add_argument("--out", type=Path, help="default: STORY.gif (readme: assets/demo.gif)")
    ap.add_argument("--quality", type=int, default=78)
    ap.add_argument("--gifski", default="gifski")
    ap.add_argument("--keep-frames", type=Path, help="keep the PNG frames in this new folder")
    args = ap.parse_args()
    if args.list or not args.story:
        for name, (what, _, scenes) in STORIES.items():
            print(f"{name:10} {what} ({', '.join(f.__name__ for f in scenes)})")
        return 0
    _, before, scenes = STORIES[args.story]
    if open_dataset in before + scenes and not args.data:
        ap.error(f"{args.story} needs --data")
    if open_result in before + scenes and not args.run:
        ap.error(f"{args.story} needs --run")

    def prepare(folder: Path) -> SimpleNamespace:
        files = SimpleNamespace(dataset=None, run=None)
        if args.data and args.data.suffix == ".raw":
            files.dataset = tbl_wse2(args.data, folder / "tBL_WSe2.h5")
        elif args.data:
            files.dataset = folder / args.data.name
            files.dataset.symlink_to(args.data.resolve())
        if args.run:
            files.run = copy_run(args.run, folder / "tBL_WSe2_ptychography")
        return files

    out = args.out or Path("assets/demo.gif" if args.story == "readme" else f"{args.story}.gif")
    record(lambda rec, win, files: play(rec, win, files, before, scenes), out, prepare=prepare,
           quality=args.quality, gifski=args.gifski, keep_frames=args.keep_frames)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
