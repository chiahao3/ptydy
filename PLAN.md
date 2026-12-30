# Ptydy development plan

Living plan for continuing work across sessions (same conventions as veelsi's PLAN.md).

- **Read §1 first** in a new session.
- Keep §3 (next actions) prioritized.
- This file looks forward. When a chunk of work is committed, append what was done to
  [notes/dev/session_log.md](notes/dev/session_log.md) and `CHANGELOG.md` `[Unreleased]`,
  and remove the finished item here. Lessons that later work needs go to §7.
- Part II (vision, scope, roadmap) is the long-term plan agreed before any code was written.

Related notes:

- [notes/dev/session_log.md](notes/dev/session_log.md): what was done, session by session,
  with the release, branch and test history.
- [notes/INSTRUCTION.md](notes/INSTRUCTION.md): user guide.
- [RELEASING.md](RELEASING.md): release process and the private-repo CI workarounds.
- [CHANGELOG.md](CHANGELOG.md): release notes.
- [notes/dev/health_check.md](notes/dev/health_check.md): the session-12 review (bugs, crash,
  calibration flags, benchmarks, layout).

---

# Part I: working state

## 1. Start here (state on 2026-12-29; last release v0.7.2)

| item | state |
|------|-------|
| version | **`0.7.2`** (tag `v0.7.2`, GitHub release → PyPI); unreleased work in `CHANGELOG.md` `[Unreleased]` |
| branches | `main` = releases; `dev` = integration. Each piece of work on its own branch from `dev`, with a draft PR early; squash merged into `dev` only after the user's ok |
| remote | `origin` = github.com/chiahao3/ptydy (**private**, free plan). SSH push works. PyPI publishing: GitHub release → `publish_pypi.yml` (Trusted Publishing, no environment; see RELEASING.md) |
| env | conda env `ptydy` (Python 3.12, PySide6 6.11, pyqtgraph 0.14, torch 2.14+cu126, torchvision 0.29+cu126, fast-acbf 0.9.1 editable from `../fast-acbf` (reinstall with `pip install -e ../fast-acbf --no-deps` after its version changes, or `importlib.metadata` keeps reporting the old one), ptyrad 1.0.0, scikit-image, zarr, rosettasciio, pytest-qt, ruff); ptydy installed editable with `.[dev]` |
| tests | `pytest` (offscreen Qt), and CI on every PR (no torch / fast-acbf / PtyRAD there). Real-data tests read the folders in `PTYDY_TEST_DATA` and `PTYDY_TEST_RUNS` (README, *Development*) and skip without them: check the skip count. `-m data` / `-m gpu` select the real-data / CUDA tests |
| GUI verification | **offscreen only** (no display in the Claude environment). §2 lists what needs a person |
| performance | `PTYDY_NO_PRELOAD=1` turns off the fast-acbf warm-up (the tests set it). The workspace is on sshfs (~110 MB/s): copy a dataset to local disk before timing loads |

**Release routine (the user's standing preference).** The user decides when to bump, after
reading the hand-off report (patch unless told otherwise; **minor whenever a release adds a
new app**). In one commit `Release X.Y.Z`: bump `__version__` in `src/ptydy/__init__.py`
(with the date comment), move `CHANGELOG.md` `[Unreleased]` to `[X.Y.Z] - date`, update the
version in `README.md`'s status line and in the §1 table, and add the release to the session
log. The commit reaches `dev` like any other work (branch, PR, squash merge). Then
**fast-forward `main` to `dev`** (`git merge --ff-only`; never a merge commit; stop and ask if
it is impossible) and tag that commit `vX.Y.Z` (annotated): the squash makes a new commit, so
tag after the merge. Push `main` and the tag, and publish the GitHub release (→ PyPI, see
RELEASING.md), only when the user asks.

Commands:

```bash
source $(conda info --base)/etc/profile.d/conda.sh && conda activate ptydy
git checkout dev
set -o pipefail; QT_QPA_PLATFORM=offscreen pytest -q -p no:cacheprovider | tail -3
ruff check src tests tools
QT_QPA_PLATFORM=offscreen python tools/gui_smoke.py ../phaser/sample_data/experimental_mos2/scan_x60_y60.raw \
    --out /tmp/ptydy_smoke                    # screenshots + error report (add --acbf for fast-acbf)
QT_QPA_PLATFORM=offscreen python tools/inspector_smoke.py ~/scratch/ptyrad_plotting/tBL_WSe2/final/2026* \
    --out ~/scratch/ptydy_inspector/smoke --play   # result inspector: every tab; --watch 1800 follows a live job
python tools/bench_responsiveness.py [RUN ...]  # inspector: each open, step and chip, in ms
python tools/bench_inspector.py               # reads vs load_ptyrad, folders, fit, propagation, start-up
ptydy ../fast-acbf/data/Figure\ 4/scan_x128_y128.raw   # interactive (needs a display)
```

What exists: a PySide6 shell that hosts **pipeline apps** (rail on the left, one ribbon
per app under a ptydy-only main menu). Three apps so far:

- **Data viewer**: a 4D-STEM browser that replaces py4DGUI without py4DSTEM (blank start
  page; diffraction | virtual image, result pane on demand under the virtual image;
  per-pane controls, statistics and histogram; virtual detectors incl. CoM/iCoM; readers
  for EMPAD raw, py4DSTEM/emdfile, HDF5/MATLAB/Zarr/NumPy and RosettaSciIO formats;
  flexible loader, calibration dialog, export, close). Several datasets open (session
  9): one tab each, switching recomputes nothing, a files panel with a folder browser;
  notes in [notes/dev/data_viewer_tabs.md](notes/dev/data_viewer_tabs.md). Dataset ▸ Transform
  (session 10): crop / slice / sub-sample / bin with draggable boxes and sampling dots,
  flips, transposes, axis order; the original kept in its tab or replaced; calibration
  and orientation carried; notes in
  [notes/dev/data_viewer_transform.md](notes/dev/data_viewer_transform.md).
- **fast-acbf**: tcBF/acBF with the everyday controls in the viewer's ribbon and the
  advanced dashboard as its own app (reconstruction logic from py4D-browser-fast-acbf,
  verified identical to a direct fast-acbf run).
- **Result inspector** (session 7): PtyRAD v1 / v2 outputs, from one model file to a
  live job; dashboard, object / probe / positions / figures / metadata / log tabs,
  aberration fit, propagation, playback through the saved iterations. Notes, decisions,
  compatibility matrix and benchmarks: [notes/dev/result_inspector.md](notes/dev/result_inspector.md).

## 2. Human checklist (for the user to verify)

Things Claude could not verify (no display; offscreen screenshots only) or that need a
scientist's judgement. Remove an item once checked and note the finding in the
session log; anything that fails becomes P0 in §3.

- [ ] **Windows / macOS.** Start, open a file by drag and drop, themes (View ▸ Theme).
- [ ] **fast-acbf Simple Menu on the demo dataset** (`fast-acbf/data/Figure 4`, flipud,
      80 kV, 0.43 Å): the Simple Menu tcBF settles at C10 ≈ −30 Å while the notebook starts
      from +80 Å. Same plugin code as in py4DGUI; worth a look at the search range / metric.
- [ ] **iCoM rotation sign.** `core.detectors.rotate_com` uses the standard rotation matrix
      in (x = col, y = row) with rows pointing down (positive = clockwise on screen). Check
      against py4DSTEM's `QR_rotation` sign on a dataset with a known rotation.
- [ ] **3D stack export (session 6).** In fast-acbf 3D, *Export → TIFF stack* of the
      reconstruction, a probe view and χ: does the file open as a z-stack in Fiji (ψ as
      `(Z, 2, Y, X)`), and are the default names (`tcbf_stack`, `probe_cplx_stack`, …) right?
- [ ] **RosettaSciIO formats.** `.dm4`, `.mib`, `.blo` were not tested on real files.
- [ ] **Speed on the old Windows machine (session 4).** Start-up, opening a ~1 GB file
      (start-page progress, busy cursor), and the first tcBF after waiting ~5 s on the
      start page (the warm-up imports torch meanwhile) and right away. Does the warm-up's
      CPU / memory use at start-up bother anyone browsing only (`PTYDY_NO_PRELOAD=1`)?
- [ ] **Calibration dialog.** "Set pixel from circle" with the BF disk and the known
      convergence angle gives the expected mrad/px.
- [ ] **Aberration fit (session 7).** On a probe whose aberrations you know (a simulated
      dataset, or a corrector readout): C10 / C12 / C21 / C23 / C30 values and signs.
      Checked against `make_stem_probe` only; fit and propagation agree on real runs
      (C10 ≈ −z_focus). Is order 3 / threshold 0.25 / the strongest mode the right default?
- [ ] **Inspector conventions.** Fourier phase as −arg ψ(k); object depth sum = summed
      phase (or its mean), amplitude depth mean (default) or product (obja_zmean / obja_zprod); "scanned area" = PtyRAD's `*_crop` box; v1 position
      refinement measured against the first saved model.

## 3. Next actions (prioritized; each has "done when")

**First: PtyRAD param builder app** (Chia-Hao, 2026-12-27). An app on the rail that exports
a PtyRAD params YAML from what fast-acbf found: flips, rotation, aberrations. It is the
first piece of the PtyRAD plan helper (Part II, task 3).

- *Verified* ([notes/acbf_ptyrad_parity.md](notes/acbf_ptyrad_parity.md),
  [notes/frame_conventions.md](notes/frame_conventions.md)): fast-acbf's flags are
  `meas_flipT`, its detector-frame coefficients go in as they are, and `rotation_deg` is the
  rotation of `pos_scan_affine`, same sign. Pass coefficients, not a probe array (§7).
- *Exists:* an exported dataset carries fast-acbf's coefficients, flags and rotation
  (`/ptydy/fast_acbf`) and the unambiguous params (`/ptydy/ptyrad`, `io.writers.ptyrad_hints`).
- *Watch:* tcBF misreads the magnitudes of odd orders; refine them with acBF.
- *Open:* PtyRAD v1 params, v2 params or both; how it relates to the shared project file (#1).
- *Done when* a PtyRAD run started from the exported YAML builds the same probe as
  `make_stem_probe` from those coefficients.

1. **P1 Shared project file.** The core idea of Part II: one YAML holding the dataset path,
   calibration (incl. what fast-acbf finds: C10, rotation, flips) and later PtyRAD settings.
   *Done when* opening a dataset, calibrating, running tcBF and saving writes a file that
   re-opens to the same state, and a notebook can read it.
2. **P1 Mission control → inspector.** The job monitor app should list submitted jobs
   and open one with `MainWindow.inspect(folder)` (followed while it runs). Decide what a
   job record holds (output folder, host, scheduler id) and whether remote folders (ssh /
   cluster) need a `ReconFolder` over another transport. *Done when* clicking a running
   job shows it in the inspector and it follows to the end.
3. **P1 Viewer follow-ups.** Ribbon overflow on narrow windows (collapse group captions, then
   a » menu); remember each pane's colour map and scaling in QSettings; fill in the pattern
   centre from fast-acbf's BF-disk estimate. *Done when* every ribbon control
   is reachable in a narrow window and a restart keeps the panes' settings.
4. **P2 fast-acbf engine performance (upstream, `../fast-acbf`).** Measured in session 4
   (1 GB demo dataset, 681 of 16 384 detector pixels in the BF disk):
   - `torchvision` costs 0.72 s of the 1.6 s `import fast_acbf` (as much as torch; it
     pulls in sympy, triton, torchvision.models) for `rotate` (solver.py) and
     `gaussian_blur` (metrics.py). Torch-only versions (`affine_grid` + `grid_sample`, a
     separable Gaussian `conv2d`) or a lazy import would remove it.
   - `Dataset4D` keeps a full normalised float32 copy of the 4D data for the solver's
     lifetime, made by `self._array / factor` (0.28 s/GB, peak 2× the data), and needs a
     contiguous float32 array in RAM, so ptydy converts memory maps and integer data
     first (another full copy). Only the BF pixels are used after extraction (~4 %
     here). Suggest: extract the BF pixels straight from any array-like (memmap,
     uint16; chunked over scan rows), normalise the extracted stack, drop the 4D array,
     and re-prepare upscale / padding from the stack (`rebuild_prepared_pipeline`
     re-extracts from the full data today). Also accept a precomputed `norm_factor`
     (ptydy has the mean pattern).
   - The device-mask extractor uploads the whole dataset to the GPU at once (peak VRAM =
     the dataset); chunks over scan rows would cap it.
   - `print` of "Extracted N vBF images" / line-search progress → `logging`.
   *Done when* agreed with the fast-acbf side and the plugin passes data without
   converting it.
5. **P2 fast-acbf upscaled images on the scan grid.** tcBF with upscale > 1 goes to the
   virtual-image pane one pixel per view unit, so the scan selector is in the wrong
   units (the pane's coordinates are the upscaled pixels). Pass
   `transform` / `rect` (the API from session 5); needs fast-acbf's sub-pixel registration
   of the upscaled grid (zero-insert vs Fourier: is sample *i* at upscaled pixel *u·i*?).
   *Done when* a scan point on an upscaled tcBF shows the pattern under it.
6. **P2 Inspector follow-ups (session 7, [notes/dev/result_inspector.md](notes/dev/result_inspector.md)).**
   Apply the learned warp to the object (v2 warp fields); fit modes together or the
   incoherent sum; compare two runs side by side; rebuild v1 initial positions from the
   params; fix the aberration residual map, which ignores the *±π/4* range on the first draw
   after a fit (also in v0.6.0); α / 2α rings on the probe's Fourier view.
   *Done when* each is in or consciously dropped.
7. **P2 Metadata in readers.** Voltage from emdfile metadata (C60 files store
   `SoM2k/high tension`), EMPAD `.xml` scan size, phaser/abTEM sidecar `.json`/`params.txt`.
8. **P2 Other py4DGUI plugins.** dataset-streamer (would enable fast-acbf Live View via
   `register_result_callback`) and sinogram. *Done when* each is a ptydy task or consciously
   dropped.
9. **P3 Wider CI.** Python 3.10 (the oldest that `requires-python` allows) in the matrix; a
   torch job for the fast-acbf tests if the Actions minutes allow.
10. **P3 Display polish.** Histogram colours from the theme, empty-view scale bar in the
   dashboard; icon-only header tools for narrow panes (the χ maps' Fit / Copy / Export
   elide at ~210 px).
11. **P3 emdfile / py4DSTEM exporter,** if someone needs py4DSTEM to read the calibration
   (ptydy exports its own HDF5 layout, [notes/dev/dataset_export.md](notes/dev/dataset_export.md)).

12. **P1 One name for the left-rail apps, and local apps** (Chia-Hao, 2026-12-30; before the
   public announcement). *Proposed, the naming waits for his ok.* Survey: the screen, README and
   `PipelineApp` say "app"; the code that finds them says "plugin" (`ptydy.plugins`,
   `load_plugins`, *Help ▸ About* lists "Apps" and "Plugins"); docstrings, the changelog, this
   plan, `tests/fast_acbf_task` and the result pane's *Task* button say "task".
   - *Words:* an **app** is one entry on the rail; it may also add a group to the data viewer's
     ribbon. **Built-in apps** ship with ptydy, **external apps** come from another package or
     the user's own folder. "Plugin" and "task" go away, except for py4DGUI's plugins.
   - *Structure:* a namespace package `ptydy_apps` (no `__init__.py`). ptydy loads each module
     in it: from pip packages (`ptydy_apps/<name>/`) and from `~/.ptydy/ptydy_apps/`, where a
     single `.py` file is enough. Tried with a wheel, two editable installs and a local file
     together: all were found, and one that fails to import does not stop the others.
   - *Watch:* one package that ships `ptydy_apps/__init__.py` hides every other app; detect it
     (`ptydy_apps.__file__` is set) and name the culprit. External packages on the
     `ptydy.plugins` entry points must keep loading for a release or two.
   - *Done when* the words agree in the interface, docs and code, a one-file example app in the
     user guide shows up on the rail, and a broken app gives a message instead of a crash.
13. **P2 Crystal structure viewer app** (Chia-Hao, 2026-12-30). Opens a structure file such as
   CIF, like VESTA but with more convenient visualization options. *To discuss with him:* which
   options he misses in VESTA; whether it shares code with his `zoner` (crystal model, zone-axis
   tilting); built-in or external (it needs a CIF reader and 3D drawing); whether the structure
   passes on to the simulator. *Done when* the options are agreed and a CIF opens in the app.

## 4. Architecture (as built)

```
src/ptydy/
  core/                pure numpy, no Qt
    datacube.py        DataCube (data[scan_row, scan_col, det_row, det_col], memmap-safe,
                       cached mean/max pattern) and Calibration (py4DSTEM accessor names)
    detectors.py       DetectorInfo (dict), masks, virtual_image (integrating/max/CoM/iCoM,
                       row-chunked matrix products), virtual_diffraction, iCoM integration
    imaging.py         scaling, percentile levels, FFT, EWPC, complex -> RGB, stats
    transform.py       crop / slice / sub-sample / bin, flips, transposes, axis order
    units.py           calibration units in Å (PtyRAD's and fast-acbf's length unit)
  io/                  no Qt
    base.py            Reader protocol, registry, open_datacube, memory policy
                       (finish_array: memmap vs RAM, detector binning), errors
                       (NeedsSelection, ScanShapeRequired)
    formats.py         PtydyReader, EmdfileReader, HDF5Reader, ZarrReader, RawFramesReader (EMPAD),
                       NumpyReader, RsciioReader (+ RSCIIO_PLUGINS table)
    hierarchy.py       HDF5 / Zarr / NumPy tree browsing  (ported from flexloader)
    selection.py       axis-role mapping to 4D           (ported from flexloader)
    writers.py         dataset export: ptydy's HDF5 layout, PtyRAD hints (ptyrad_hints)
  testing.py           synthetic shifted-disk datacube with a known phase
  gui/
    app.py             `ptydy` entry point
    main_window.py     the shell: ptydy-only main menu, ribbon stack, app rail, app
                       pages, status bar + progress, drag and drop, themes
    apps.py            PipelineApp base (page widget + its Ribbon, activated/shutdown)
    viewer.py          DataViewer app: start page, panes, selectors, ribbon, loading,
                       background virtual images, several datasets (OpenDataset, tabs,
                       save / restore view), close, plugin host API, export
    viewer_files.py    the viewer's files panel (dataset cards, folder browser)
    open_items.py      files open side by side: order and names (viewer, inspector)
    dataset_info.py    dataset details (ribbon Info popup) and the ribbon summary line
    plugins.py         entry-point discovery (ptydy.plugins), requires / install_hint
    export.py          TIFF (image or stack) / PNG / clipboard
    theme.py, workers.py                           shared with veelsi
    widgets/rail.py    AppRail (one exclusive icon per app)
    widgets/ribbon.py  Ribbon, RibbonGroup, split buttons, widgets in menus
    widgets/image_pane.py  pane: header tools, histogram beside the image
                       (pg.HistogramLUTWidget, vertical), footer (stats / cursor row,
                       controls), colour maps
    widgets/selectors.py, scalebar.py
    widgets/doc_tabs.py, files_panel.py   tab strip and files panel (viewer, inspector)
    widgets/code_view.py, slice_slider.py   text with line numbers; slider over a stack
    dialogs/           flexloader (ported), raw frames, calibration, transform
  recon/               PtyRAD outputs, no Qt: model.py (v1 / v2 readers ->
                       ReconModel), folder.py (ReconFolder, live status, find_runs), cache.py,
                       views.py, probe.py (propagation), aberrations.py (fit), figures.py
                       (PtyRAD's plotting), synthetic.py, h5.py, v2_private.py (frozen reader of
                       the private v2 builds, to be removed in 2027)
  gui/inspector/       the result inspector app: app.py, session.py (one open run), loader.py,
                       timeline.py, switcher.py + explorer.py (run tabs, files panel),
                       common.py, widgets.py, overview / object / probe / positions /
                       figures / params / metadata / log views
  gui/widgets/ortho.py OrthoView (shared by fast-acbf and the inspector)
  plugins/fast_acbf/   fast-acbf task: plugin.py (jobs, state), ribbon.py (viewer ribbon
                       group), app.py (fast-acbf app hosting the dashboard), dialogs/,
                       solver_job / worker / config / calibration, live_view/ (unused)
tests/                 core, io, viewer (test_gui, test_viewer_*), inspector, recon, plugins,
                       release tools; fast_acbf_task/ (ported + library and PtyRAD checks)
tools/                 gui_smoke.py, inspector_smoke.py (offscreen runs, screenshots),
                       bench_*.py (timings), check_release.py (gate before an upload)
```

## 5. Design decisions (and why)

| decision | rationale |
|----------|-----------|
| One package for now; no `ptydy-core` yet | the split is only worth it once veelsi depends on it; `core/` and `io/` import no Qt, so the split is a move, not a rewrite |
| Array order `(scan_row, scan_col, det_row, det_col)`, row-major display | the same array py4DSTEM and fast-acbf use, so plugins get `datacube.data` unchanged; pyqtgraph row-major needs no transposes |
| `Calibration` keeps py4DSTEM's accessor names and units (V, rad) | the fast-acbf task and users' py4DSTEM files work unchanged |
| Detectors are plain dicts (`DetectorInfo`) | plugins read them without importing ptydy classes (py4DGUI's convention) |
| Virtual images as one matrix product per row chunk | 0.1–0.35 s for 256×256×128×128 after loading; py4DGUI loops per scan pixel |
| Memory maps where the layout allows, RAM when it fits | EMPAD / npy / contiguous HDF5 open instantly; big files still work |
| `NeedsSelection` exception instead of guessing | ambiguous HDF5/MAT files open the flexible loader rather than loading the wrong array |
| Point detector after loading | a stale circle would be read by fast-acbf as the BF-disk radius (the plugin resets to Point for the same reason) |
| Built-in tasks use the same entry points as external ones | one mechanism; missing extras give a disabled ribbon entry with the install command |
| Shell of pipeline apps: rail = apps only, main menu = ptydy-wide only, one ribbon per app | the user's layout (session 2): the rail is reserved for the pipeline (viewer, planner, plan helper, monitor, inspector, simulator); app options must not crowd the main menu; the ribbon changes with the app |
| Viewer controls next to each pane (quantem.widget style), hideable (View ▸ Controls) | in a multi-app studio the viewer is used alongside other steps, so statistics, detector and display settings should be one click away; py4DGUI's "everything hidden" is still one toggle away |
| Result pane hidden by default, splits the virtual-image column | py4DGUI's layout; two panes use the width better than three side by side |
| Diffraction: square-root scaling; all panes gray | user's defaults (session 2) |
| Pane choices as segmented button rows in the footer, only the colour map is a dropdown; the histogram stands beside the image | user: dropdowns in the footer needed scrolling; moving the histogram out of the footer gives the image more height (session 12; notes/dev/health_check.md) |
| Positions labelled [y, x] (= [row, col]) everywhere in the UI | user; matches the array order `(scan_row, scan_col, det_row, det_col)` |
| `ptydy.gui` sets pyqtgraph `imageAxisOrder="row-major"` on import | the dashboard kept py4DGUI's `.T` and showed images transposed; one global, set by the package, keeps every view equal to the arrays |
| Keyboard shortcuts are app-scoped (`QAction` on the app page) | W A S D and Ctrl+O must not fire while another app is on screen; spin boxes still get typed letters (they accept `ShortcutOverride`) |
| Close dataset = `signal_datacube_changed` with `datacube = None` | plugins already reset on that signal; no second signal to forget |
| fast-acbf: everyday controls in the viewer ribbon, dashboard as its own app | handy features immediately available, the advanced workflow one click away (user, session 2); reconstruction code (jobs, config, calibration) unchanged and still guarded by its tests |
| Plugins are `cls(host=viewer)` and add ribbon groups / apps, not menus or docks | follows the shell layout; the viewer is the natural host of data tasks |
| Live View not offered | needs a streaming datacube source (py4DGUI's dataset-streamer); menu entry hidden until then |
| Licence LGPL-3.0 | same as PtyRAD and fast-acbf; the author holds the rights to the ported plugin code (see Part II) |
| From-scratch rewrite: reference py4DGUI / the old plugins for behaviour, never copy code; no need to reproduce their layouts | user, session 2 |
| Task images in the virtual-image pane are *placed* over the scan grid (2 × 3 affine from image pixels to scan pixels) | the scan selector and cursor live in scan pixels; an image with finer pixels (a stitched 0.1 Å image, an upscaled tcBF) drawn one pixel per unit broke them. Placement keeps the selector, diffraction sync and scale bar right without touching the selector code |
| Result inspector reads PtyRAD files itself (h5py), detects v1 / v2 from the groups | v2 is still changing and cannot be installed next to v1; reads equal direct h5py reads and are as fast as `load_ptyrad` (2–4× faster once a run's params are shared). Details and the other session-7 decisions: notes/dev/result_inspector.md |
| ptydy reads PtyRAD v1 and the latest v2 tag (now 2.0.0.dev13); the private v2 builds before it are read by `recon/v2_private.py`, frozen, to be removed in 2027 | user, 2026-12-26: the intermediate v2 versions were private, so their support must stay apart and not grow. notes/dev/result_inspector.md, decisions 17 (a new tag) and 18 (the private builds) |
| The inspector is a built-in app, after the plugins' apps on the rail | it is a pipeline step other apps drive (`MainWindow.inspect`); its tabs are built on first use so start-up stays within a few ms |
| PtyRAD outputs dropped on the window go to the inspector, datasets to the viewer | one drop target for the whole window; `classify()` decides (model file / run / folder of runs) |
| Several datasets in the viewer: one set of panes, a saved view per dataset (selectors, images, display, zoom, task images); the layout (result pane, controls, files) is the window's | a switch is ~15–20 ms and recomputes nothing; plugins keep one `virtual_pane` / `detector`; a dataset comes back as it was left (datasets differ in shape and kind, unlike the inspector's runs) (session 9; notes/dev/data_viewer_tabs.md) |
| fast-acbf state per dataset (`DatasetState`), switched from the viewer only; background solvers within 25 % of RAM, ≤ 4 | the user: toggling datasets must not rebuild; a solver holds a float32 copy of its dataset (measured), so a budget replaces session 4's "one solver at a time" |
| Dataset export: ptydy's own HDF5 (`/dataset` + `/ptydy/{calibration,source,ptyrad,<task>}` as plain attributes), uncompressed and contiguous by default, gzip + shuffle with one pattern per chunk when asked; tasks add groups via `add_export_metadata` | the user: data under `/dataset`, PtyRAD-ready, extendable; PtyRAD 1.x / 2 build identical measurements from it; float32 EMPAD data gain ~1.2× from gzip at ~10× slower reads; per-pattern chunks read random batches 10× faster than per-row (session 11; notes/dev/dataset_export.md) |
| Plugins may live in other packages (entry points `ptydy.plugins`), with their own icons (`theme.register_icon`) | plugins that are not ready to publish, or that depend on unpublished code, are developed and installed separately; ptydy tests must pass with or without them installed |

## 6. Working patterns

- Validate against something independent (another library, a synthetic case with a known
  answer), not only against the code itself.
- Look at real data before choosing defaults.
- Verify the GUI offscreen with screenshots, and test the real user paths (pytest-qt driving
  the same slots a click does).
- Commit per feature with a descriptive body. Prefix subjects with the area (`Core:`, `IO:`,
  `GUI:`, `fast-acbf:`, `Docs:`, `Plan:`).
- Hand off with a report. Reports stay outside the repository: they show unpublished data.
- No collaborators' names or private dataset paths in notes and tests.

## 7. Know-how and gotchas

- **Probe handoff fast-acbf → PtyRAD (pinned by `tests/fast_acbf_task/test_probe_frame.py`).**
  Same χ sign, Cartesian basis and flip order (flipud → fliplr → transpose) in both. Pass
  the **detector-frame coefficients** (`get_aberrations_dict(frame="detector")`, independent
  of the scan rotation) with `meas_flipT` = fast-acbf's flags and let PtyRAD build the
  probe. Do *not* pass `get_probe(...)` arrays as they are: fast-acbf keeps the raw
  detector grid and flips k *values* (mirror about the k = 0 pixel N // 2), PtyRAD flips
  the *array* (mirror about N/2 − ½); for even N they differ by one pixel, and any flip
  changes the array. The dashboard therefore lays the probe and χ out on the output
  frame's grid (`utils.to_output_grid`: `meas_flipT` mirrored about k = 0) before
  showing them; in the detector frame they are then PtyRAD's arrays (pinned by
  `test_dashboard_detector_frame_probe_and_chi_are_ptyrads`; up to 0.5.1 the dashboard
  showed the raw-grid arrays, so with a flip set the probe looked mirrored or
  transposed against PtyRAD's). The scan-frame probe (the dashboard's default output
  frame) is rotated with the scan and is not PtyRAD's. fast-acbf's `rotation_deg` is PtyRAD's
  `pos_scan_affine` rotation, same sign, after the flips (synthetic, pinned by
  `test_rotation_deg_is_ptyrads_scan_affine_rotation`; `notes/frame_conventions.md`). The
  upscaled scan-frame probe was wrong in fast-acbf < 0.9.1 (`get_probe(frame="scan",
  upscale > 1)` was the detector-frame probe); fixed in fast-acbf 0.9.1, which ptydy
  requires from 0.5.4; pinned by
  `test_dashboard_upscaled_scan_frame_probe_is_the_scan_coefficients`.
- **Frames of χ and the vBF shifts in fast-acbf (checked numerically, and pinned by
  `test_shift_axes_on_the_detector_grid_follow_grad_chi`).** In fast-acbf both live on
  the raw detector grid (the dashboard moves χ and the probe to the output frame's grid,
  see above; the shift arrows stay at the raw pixels). `get_chi_surface(frame)` evaluates χ at each pixel's k *after* flipud →
  fliplr → transpose (`F`); in the scan frame it uses the rotated coefficients on the
  same (unrotated) grid, so the scan-frame χ pattern is rotated. `get_yx_shifts_ang`
  gives, per recorded pixel, `s_det = F ∇χ_det / 2π` and `s_scan = R s_det` (R the scan
  rotation, (x, y) column vectors, rows down). So the arrows' *positions* are the raw
  pixels but their *vectors* are in the output frame; `shifts_on_detector_grid` undoes
  `R F`. Note the user's premise ("χ has the orientation, the shifts are before it") is
  half right: χ has it; the shift *vectors* have it too, only their positions do not.
- **One display range for a defocus stack:** the median of per-slice percentile ranges
  looks robust but clips the far-from-focus slices (contrast grows with |ΔC10|, the
  median is a middle slice's). Pool the pixels of all slices instead and drop only the
  degenerate (mostly-zero) slices.
- **`setMinimumWidth` replaces a widget's `minimumSizeHint`,** so a fixed minimum smaller
  than the content lets the layout squeeze buttons (elided "L…r"). Use
  `max(floor, w.minimumSizeHint().width())`, after the style sheet is applied (on show).
- **A hidden widget frees its space** unless its size policy has
  `setRetainSizeWhenHidden(True)` (the pane histogram for complex images).
- **Zero-insert upscaling at C10 ≈ 0** (tcBF): no vBF shifts, so the inserted pixels stay
  empty (e.g. mean 0.24 instead of ~1 at upscale 2). A depth stack crossing C10 = 0 has
  one such slice; stack display levels use the median of per-slice ranges for this reason.
- **`pg.ImageItem.setRect` before the first image** scales against a 1-pixel image (the
  item ends up N× too large). Pass `rect=` with each `setImage`.
- **`use_calibration` re-reads orientation on every run.** A test (or code) that sets
  `plugin.config.rotation_deg` directly must turn `use_calibration` off, or write the
  orientation into the dataset calibration.
- **py4DGUI code is column-major.** It passes `image.T` to pyqtgraph; anything ported from
  it or its plugins must drop the `.T` in ptydy.

- **Test folder names can shadow libraries.** `tests/fast_acbf/` (a package) made
  `import fast_acbf` load the tests; the folder is `tests/fast_acbf_task/`.
- **PySide6 vs PyQt5 in ported code:** `QAction`/`QActionGroup` are in `QtGui`;
  `QSignalSpy` uses `count()` / `at(i)` (no `len()` / indexing); fakes that implement
  `exec_` need `exec`.
- **`QToolButton.setDefaultAction` and a separate `clicked` slot:** a button that mirrors an
  action already triggers it; do not connect `clicked` as well (it would run twice).
- **Hide helper `QWidget`s parented to a page.** A `QWidget` child created before its parent
  is shown would become visible with it (a small ghost widget in the corner); the
  fast-acbf plugin object calls `setVisible(False)`.
- **Style sheets beat `setMinimumHeight`.** The theme's `QPushButton { min-height }` shrank
  the dashboard's primary button; put `min-height` in the widget's own style sheet.
- **`sync_config_to_datacube_calibration` writes scan step and dk too,** not only the
  orientation. Pass the real values in the config you sync.
- **torch + torchvision must come from the same index.** Installing fast-acbf pulled a
  PyPI torchvision that failed with "operator torchvision::nms does not exist" against the
  cu126 torch; reinstall both from `download.pytorch.org/whl/cu126`.
- **fast-acbf demo notebook:** `np.asarray(raw.reshape(...), float32)` is a view, so
  `dataset /= mean_dp.max()` also normalises `raw`.
- **pyqtgraph ImageView with row-major data:** `invertY(True)` on the view box so row 0 is at
  the top; pixel `(row, col)` covers `x ∈ [col, col+1]`.
- **Timing the GUI (session 4).** A `QTimer` ticking every 10 ms plus a watchdog thread
  that samples `sys._current_frames()[main]` when a tick is late finds what blocks the
  GUI thread (`prof_gui*.py` in the session scratchpad; easy to recreate). Imports in a
  worker thread hold the GIL in short slices and barely stall the GUI; long C calls on
  the GUI thread (numpy over a dataset, `import torch`) do.
- **pyqtgraph imports `matplotlib.pyplot`** when a `HistogramLUTWidget` is built (its
  colour-map menu checks `find_mpl_leftovers()`); `ptydy.gui` replaces that check with
  a lazy one. Re-check after pyqtgraph upgrades.
- **Results must not hold the solver.** Result dicts are stored by the plugin and the
  dashboard; a solver in one keeps its dataset (on the GPU) alive. `_job_finished`
  pops it into `job_state`.
- **Solver reuse:** `solver_signature(preparation=False)` + `BFSolver.prepare_vbf` for
  upscale / method / padding (bit-identical to a fresh build; checked on the demo
  dataset). Live View still uses the full signature.
- **QTimer.singleShot with a context object** (`singleShot(ms, self, fn)`): a bare lambda
  outlives a deleted plugin and fired in later tests.
- **Shell:** `set -o pipefail` with `pytest | tail`; `git log | head` then exits 141
  (harmless).
- **QSettings in an .ini returns strings** (`"true"`, `"0.43"`): a plugin reading its
  settings back converts by the field's default type.
- **Tests that list the rail or the ribbon** must allow for external plugins installed in
  the environment (compare the first entries, not the whole list).
- **Time start-up from a checkout on local disk.** The workspace is on sshfs: the same
  code imported from it was 75 ms slower than from `~/scratch` (session 7 first measured
  that as a regression). Compare two `git worktree`s under `~/scratch`.
- **`deleteLater` leaves a widget drawn** until the event loop deletes it: hide it first
  when replacing widgets in place (the inspector's mode thumbnails were drawn twice).
- h5py reads one dataset at a time in the whole process (a global lock, held for the whole
  read): on a mount, the model on screen waited for the ones read ahead. Read large arrays
  with `recon.h5.read_array`.
- A widget added to a visible layout is only visible after the next event: call `show()`
  if code asks `isVisible()` right away (the inspector's lazily built tabs).
- A thread still in h5py or a file read while Python exits crashes the process: work started
  outside `run_async` must be stopped in `shutdown()` (`MainWindow.closeEvent` waits for the
  thread pool only).
- pyqtgraph's gradient bar makes a graphics item per colour stop: never give it a 256-colour
  map (`ImagePane._set_gradient`).
- **Qt setters reject numpy booleans** (`setVisible(np.bool_)`, pyqtgraph `setLogMode`):
  wrap comparisons of numpy values in `bool()`.
- **A word-wrapped `QLabel` in a layout** gets one line's height; give it a minimum
  height (the aberration-fit summary was clipped by the table).
- **PtyRAD figures from saved arrays:** pass histories as lists (v2's
  `plot_aberration_trajectories` tests `not d.get("niter")`, an error for an array).
- **Unicode media symbols (⏮ ⏭ ▶) render as emoji on Windows:** draw icons (SVG via
  `theme.icon_path`) instead. `tool_button()` makes *text-only* buttons: set
  `ToolButtonIconOnly` / `TextBesideIcon` or the icon is not drawn.
- **A finished `run_async` worker kept its callbacks** (its signals' connections) and so
  their arguments: a closed dataset never left memory. The cleanup slot runs last (slots
  run in connection order), drops `fn` / `args` and `deleteLater`s the signals. A
  `QThread` made with `parent=` lives as long as its parent: delete it when it finishes
  (the fast-acbf runners kept data, job state and solver for good).
- **`processEvents()` does not run `deleteLater`**; the event loop (or `qtbot.wait`)
  does. A benchmark that checks what is freed calls
  `QCoreApplication.sendPostedEvents(None, QEvent.DeferredDelete)` first.
- **Do not probe a pixel boundary in tests.** The cursor test used view x = 5.5 on an
  image placed at 0.25 view units per pixel (col 25.0 exactly); a different layout gave
  24.999… and the neighbouring pixel.
- **A test that ends while a worker runs** can see the worker's progress reach the next
  test's deleted window ("QProgressBar already deleted"); settle before the end.
- **Real-data tests take their folders from the environment.** `PTYDY_TEST_DATA`: datasets
  (default: the folder holding the repository; a worktree elsewhere must set it);
  `PTYDY_TEST_RUNS`: PtyRAD run folders sorted into `v1/` and `v2/`. Without them the tests
  skip, so check the skip count. The FeReO4 parity test needs `FeReO4/data.mat` and
  `FeReO4/run/` (links) under `PTYDY_TEST_DATA`, the C60 test `emdfile/C60_120kV.hdf5`.
  `test_real_v2_folder_with_figures` takes the first `v2/` folder with `_pixel_` in its name:
  a finished run that saved both the loss and the probe-propagation figure.
- **PtyRAD's log "in N sec" is compute time,** not the time between iterations; ETAs use
  the line time stamps.

---

# Part II: vision and roadmap

*One desktop program that brings the PtyRAD tools together, from experiment planning to
reading the reconstruction.*

## Why build this

- PtyRAD has a real user base, and industry users keep asking for a GUI, mainly to
  **learn** ptychography.
- A GUI for *running* an iterative reconstruction adds little: runs take minutes to hours,
  and the plan file is what really matters. It can be reproduced, compared and run in
  batches.
- The GUI pays off in the **steps around the reconstruction**, where feedback is instant and
  beginners fail most often: scan rotation or transpose, pixel size, diffraction center,
  defocus and convergence angle, probe overlap.
- The tools already exist (PtyRAD, fast-acbf, quanpty, py4DGUI plugins, veelsi) but are
  scattered. Users have to carry settings between them by hand.

**Name:** *ptydy* is pronounced "tidy" (the p is silent, as in "ptychography"). It keeps the
ptycho workflow tidy by bringing scattered tools into one place, and it also sounds like
"tie-dye", which suggests a colorful logo. Subtitle: *"Ptydy: a PtyRAD studio."* The name
was free on PyPI when checked (2026-09-29) and is now reserved there. Alternatives
considered: PtyLoom, ptyra (too close to `ptyrad`), radon and radix (taken on PyPI).

## Scope: five tasks, one chain

| # | Task | Built on | Passes to the next steps | Status |
|---|------|----------|--------------------------|--------|
| 1 | Experiment planning | quanpty | dose, overlap, sampling, expected success | – |
| 2 | Dataset inspection | 4D-STEM viewer + fast-acbf | scan rotation, defocus/aberrations, diffraction center, calibrations | **built**; its results do not reach the next step yet |
| 3 | PtyRAD plan helper / reconstruction | PtyRAD | a validated PtyRAD settings file; submitted jobs | **next**: the param builder app (§3) |
| 4 | Dataset simulation | quanpty / abTEM | simulated data with known ground truth | – |
| 5 | Output inspector | PtyRAD outputs | comparison with inputs, calibrations and simulation | **built** (v1 / v2 outputs, live jobs) |

**The value comes from passing data along the chain, not from the side rail.**

## Apps

*Built in* (ship with ptydy):

| App | Does | Status |
|---|---|---|
| Data viewer | opens and inspects 4D-STEM datasets | available |
| fast-acbf | tcBF / acBF; needs the `acbf` extra | available |
| Result inspector | PtyRAD v1 / v2 outputs, phaser state files, live jobs | available |
| PtyRAD param builder | writes a PtyRAD params file from fast-acbf's results | designed, not started (§3) |
| Job monitor | lists submitted jobs, opens one in the inspector | planned (§3 #2) |

*External* (own repository, installed separately; proposed split, not yet confirmed):

| App | Does | Built on | Status |
|---|---|---|---|
| PtyRAD | checks a params file with PtyRAD itself, runs or submits it | ptyrad | planned |
| ptysim | simulates datasets with known ground truth | ptysim (abTEM) | planned |
| Experiment planner | dose, overlap, sampling, expected success | quanpty / ptysim | planned; built in or external is open |
| Crystal structure viewer | CIF and similar files | open | idea (§3 #13); built in or external is open |

Proposed rule: an app is built in when it runs on ptydy's own dependencies (fast-acbf is the
exception, as an optional extra), and external when it needs a heavy package (PtyRAD, abTEM,
CuPy) or its own release schedule.

## Design principles

1. **A shared project file comes first.** One plain YAML file holds the dataset path,
   microscope settings, measured calibrations and PtyRAD settings. Every task reads and
   writes it. It must be usable from scripts and notebooks with no GUI.
2. **A thin shell with plugins** found through Python entry points. A task whose package
   isn't installed is shown greyed out, with install instructions. *(Built.)*
3. **Libraries stay GUI-free.** No Qt imports in PtyRAD, fast-acbf or quanpty (nor in
   ptydy's `core/` and `io/`).
4. **Show the generated settings,** so users learn the format and move on to scripts.
5. **Anything the GUI does can be done in a script.**
6. **Run reconstructions somewhere else** (GPU node or Slurm, as in phaser's job server).
7. **Quick preview runs:** a small crop and a few iterations give a rough result in seconds.

## Technology decisions

- **PySide6 + pyqtgraph**, veelsi's layout and look. One Qt binding only.
- **No py4DSTEM.** py4DGUI's functionality is rewritten without it (done in session 1:
  DataCube/Calibration, readers, CoM/iCoM, FFT/EWPC; tcBF comes from fast-acbf).
- **Reuse veelsi** (theme, rail, workers, dock chrome are copied for now).
- **Licensing:**
  - py4DGUI is GPL-3: ptydy's viewer is written from scratch and uses py4DGUI only as a
    reference for behaviour.
  - The fast-acbf plugin and flexloader were GPL-3.0-only py4DGUI plugins; the author
    holds full permission to relicense them into LGPL ptydy (confirmed in session 2).
    ptydy is a from-scratch rewrite: py4DGUI and the old plugins are references for
    behaviour only, their code is not copied and their layouts need not be reproduced.
  - PtyRAD and fast-acbf are LGPL-3.0; ptydy is LGPL-3.0.
  - veelsi still has **no LICENSE file**.

## Roadmap

| Phase | Deliverable | Checkpoint | Status |
|---|---|---|---|
| 0 | Project file schema, plugin API draft, licence decision | schema readable from a notebook | plugin API and licence done; schema open (§3 #1) |
| 1 | `ptydy-core` split out of veelsi | veelsi tests pass | deferred until veelsi is ready to depend on it (§5) |
| 2 | 4D-STEM viewer: loading, virtual detectors, DPC | matches py4DGUI on sample data without py4DSTEM | **done** |
| 3 | fast-acbf as the first real plugin | calibrations flow into the project file | ported and verified; project file open |
| 4 | PtyRAD plan helper + output inspector + remote jobs | raw dataset → reconstruction without editing YAML by hand | output inspector done; plan helper starts with the param builder app (§3), jobs open |
| 5 | Experiment planning + simulation | whole chain end to end | – |

## Risks

- **Maintenance:** one maintainer supporting a desktop app on three operating systems, GPU
  drivers and several changing libraries.
- **Dependency conflicts:** torch, abTEM and Qt in one environment. Keep heavy dependencies
  optional and import them only when needed (the fast-acbf task already does).
- **Out-of-date forms** as the PtyRAD settings change: generate forms from the schema.
- **Scope creep:** leave advanced solver settings as YAML.
- **Users judge by the GUI.**

## Open questions

- Whether the project file is a new format or an extension of the PtyRAD settings file.
- How remote runs work: reuse phaser's job-server design, or a PtyRAD-specific SSH/Slurm one.
- The other `py4D-browser-*` plugins, dataset-streamer and sinogram: port each or drop (§3 #8).
