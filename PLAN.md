# Ptydy development plan

Living plan for continuing work across sessions (same conventions as veelsi's PLAN.md).

- **Read §1 first** in a new session.
- Keep §3 (next actions) prioritized.
- Append to §8 (session log) and `CHANGELOG.md` `[Unreleased]` whenever a chunk of work is
  committed.
- Part II (vision, scope, roadmap) is the long-term plan agreed before any code was written.

Related notes:

- [notes/INSTRUCTION.md](notes/INSTRUCTION.md): user guide.
- [RELEASING.md](RELEASING.md): release process and the private-repo CI workarounds.
- [CHANGELOG.md](CHANGELOG.md): release notes.
- [notes/dev/health_check.md](notes/dev/health_check.md): the session-12 review (bugs, crash,
  calibration flags, benchmarks, layout).

---

# Part I: working state

## 1. Start here (state after the viewer / inspector requests, 2026-11-18; last release v0.6.0)

| item | state |
|------|-------|
| version | **`0.6.0`** (tag `v0.6.0`: *Patterns* Mean, Zarr folders and the flexible loader's flyout, |k| / d / mrad under the cursor with a calibrated pattern centre, α / 2α rings on the object FFT; `main`, `dev` and the tag pushed; GitHub release → PyPI). `0.5.4` = tag `v0.5.4` ( requires fast-acbf ≥ 0.9.1, which fixed the upscaled scan-frame probe; the strict xfail that pinned it is a regression test; `main`, `dev` and the tag pushed; GitHub release → PyPI). `0.5.3` = tag `v0.5.3`, the inspector's aberration fit in Fit / Track tabs — signed Cartesian coefficients per radial order over the iterations, a display-only *Show tilt & φ0*, the residual labelled fitted − saved as drawn, GitHub release → PyPI. `0.5.2` = tag `v0.5.2`, the fast-acbf dashboard's probe and χ laid out on the output frame's grid, so in the detector frame they are PtyRAD's arrays, GitHub release → PyPI. `0.5.1` = tag `v0.5.1`, the inspector's positions tab made readable — the scan pattern thinned, PtyRAD's scan arrow and colours, the reference on demand, px / Å axes, one view range over the iterations — and the phase depth mean, GitHub release → PyPI. `0.5.0` = tag `v0.5.0`, the health check — a dataset-switch segfault, explicit calibration flags, fast-acbf no longer writing placeholder calibration, square FFT / EWPC, background listing of run folders, faster `.npz` and folder checks — and the histogram beside each image, GitHub release → PyPI. `0.4.0` = tag `v0.4.0`, several datasets open in the viewer, dataset transforms, dataset export, the fast-acbf ↔ PtyRAD parity test, GitHub release → PyPI. `0.3.0` = tag `v0.3.0`, several runs open in the inspector, GitHub release → PyPI. `0.2.0` = tag `v0.2.0`, the result inspector, GitHub release → PyPI. `0.1.1` = tag `v0.1.1`, pushed, not released. `0.1.0` = tag `v0.1.0`, pushed, not released. `0.0.4` = tag `v0.0.4`, local only (its commits are on `main` / `dev`). `0.0.3` = tag `v0.0.3`, GitHub release → PyPI. `0.0.2` was only tagged locally, never published; `0.0.1` on PyPI is an empty placeholder (name reservation) |
| branches | `main` = releases; `dev` = integration; `feat/viewer` = session 1; `feat/pipeline-shell` = session 2 (= `v0.0.2`); `feat/acbf-dashboard` = session 3 (fast-acbf dashboard) and `feat/acbf-dashboard-feedback` = the user's two feedback rounds on it. At the end of session 3, `main`, `dev` and `feat/acbf-dashboard` were fast-forwarded to the `v0.0.3` commit and `main`, `dev` and the tag pushed. `perf/load-and-bfsolver` = session 4 (performance), from `feat/acbf-dashboard-feedback`; at its end `main` and `dev` were fast-forwarded to the `v0.0.4` commit (local only). `feat/scan-placement` = session 5 (task images over the scan grid, icons for external plugins), from `dev` (= v0.0.4); `main` and `dev` were then fast-forwarded to it and to the `v0.1.0` release commit, and pushed with the tag. Session 6 (3D stack export) was committed on `dev` directly; `main` and `dev` fast-forwarded to the `v0.1.1` commit and pushed with the tag. **`feat/result-inspector`** = session 7 (result inspector, from `dev` = v0.1.1) and its two feedback rounds; `main` and `dev` fast-forwarded to it and to the `v0.2.0` release commit, and pushed with the tag. **`feat/inspector-multirun`** = session 8 core (from `dev`), with three switcher designs branched from it (`-dropdown`, `-tabs`, `-explorer`; kept for reference, not merged); the chosen **`feat/inspector-multirun-tabs-explorer`** (tabs + files panel hidden by default) was fast-forwarded into `dev` and `main` as `v0.3.0`. **`feat/viewer-tabs`** = session 9 (from `dev` = v0.3.0): several datasets open in the data viewer (tabs, files panel), fast-acbf per dataset, the leak fixes; not merged. **`feat/viewer-transform`** = session 10 (from `dev` = session 9's head): Dataset ▸ Transform; not merged. **`feat/dataset-export`** = session 11 (from `fix/display-negatives-depth-mean`, c074da2): Dataset ▸ Export. At the end of session 11 `dev` and `main` were fast-forwarded to it (sessions 9, 10 and the fixes come with it), the parity test (developed on the local branch `test/acbf-ptyrad-parity`, kept local) was applied on `dev` with the `v0.4.0` release commit, `main` fast-forwarded to `dev`, and `main`, `dev` and the tag pushed. **`cleanup/health-check`** = session 12 (from `dev` = v0.4.0): the review and the user's round-2 answers; **`design/side-histogram`** (from it): the histogram beside each image. `dev` and `main` were fast-forwarded to the `v0.5.0` release commit on top of it and pushed with the tag. **`feat/inspector-positions-scatter`** = session 13 (from `dev` = v0.5.0): the object tab's phase depth mean and the positions tab; `dev` and `main` fast-forwarded to the `v0.5.1` release commit on top of it and pushed with the tag. The fast-acbf probe / χ frame fix was committed on `dev` directly; `main` and `dev` fast-forwarded to the `v0.5.2` release commit and pushed with the tag. **`aberration-fit-display`** (from `dev` = db5c289): the aberration panel rework; `main` and `dev` fast-forwarded to the `v0.5.3` release commit on top of it and pushed with the tag. **`fix/fast-acbf-scan-probe-xfail`** (from `dev` = v0.5.3): the fast-acbf ≥ 0.9.1 requirement; `main` and `dev` fast-forwarded to the `v0.5.4` release commit on top of it and pushed with the tag. **`feat/viewer-mean-zarr-kspace`** (from `dev` = v0.5.4): the four viewer / inspector requests and d = 1/|k|; `main` and `dev` fast-forwarded to the `v0.6.0` release commit on top of it and pushed with the tag |
| remote | `origin` = github.com/chiahao3/ptydy (**private**, free plan). SSH push works. PyPI publishing: GitHub release → `publish_pypi.yml` (Trusted Publishing, no environment; see RELEASING.md) |
| env | conda env `ptydy` (Python 3.12, PySide6 6.11, pyqtgraph 0.14, torch 2.14+cu126, torchvision 0.29+cu126, fast-acbf 0.9.1 editable from `../fast-acbf` (reinstall with `pip install -e ../fast-acbf --no-deps` after its version changes, or `importlib.metadata` keeps reporting the old one), ptyrad 1.0.0, scikit-image, zarr, rosettasciio, pytest-qt, ruff); ptydy installed editable with `.[dev]` |
| tests | 950 at v0.6.0 (941 pass, 9 skipped here; +33: Mean patterns, Zarr folders, the k readout and pattern centre, the α rings), v0.5.4: 917 (915 pass, 2 skipped) in ~220 s with the GPU (v0.5.4: the strict xfail `test_dashboard_upscaled_scan_frame_probe_is_the_scan_coefficients` is a plain regression test, fast-acbf 0.9.1 having fixed it; v0.5.3: +9 for the aberration Fit / Track tabs, the tilt / φ0 display and the residual sign; v0.5.2: +26 for the probe and χ on the output frame's grid, `tests/fast_acbf_task/test_probe_frame.py`; session 13: +4 for the positions tab and the phase depth mean; session 12: +54 for the health check and the layout; the two real-run tests now follow the models saved in `~/scratch`, which were pruned; session 11: +40 for the export, its reader, the menu and fast-acbf's metadata, +15 for the fast-acbf ↔ PtyRAD parity, one of them reading the 3.5 GB FeReO4 file in ~40 s; session 10: +153 for the transforms, 96 of them orientation cases; session 9: +40 for several datasets, the files panel, fast-acbf per dataset and the leaks; session 8: +42 for several runs open and the tabs / files panel; session 7: +102 for `ptydy.recon` and the inspector, +15 in the feedback rounds; before: 395 + 2 in 31 s). Real PtyRAD outputs for the inspector's data tests are read from `~/scratch` (`ptydy_inspector/runs/v1_tBL_small`, `ptyrad_plotting`, `ptyrad_validate`, `ptyrad_reps`); each skips if absent. Real-data tests (`-m data`) read `../phaser/sample_data`, `../emdfile/C60_120kV.hdf5`, `../ptyrad/data/PSO` and `../fast-acbf/data/Figure 4`; each skips if its file is absent. `-m gpu` needs CUDA |
| GUI verification | **offscreen only** (no display in the Claude environment). The human checklist in §2 is open |
| performance | timed in session 4 on this Linux box (§8); `PTYDY_NO_PRELOAD=1` turns off the fast-acbf warm-up (the tests set it). The workspace is on sshfs (~110 MB/s): copy a dataset to local disk before timing loads |

**Release routine (the user's standing preference).** When the user asks to "bump the
version" (patch unless told otherwise; **minor whenever a release adds a new app**), in one commit `Release X.Y.Z`: bump `__version__`
in `src/ptydy/__init__.py` (with the date comment), move `CHANGELOG.md` `[Unreleased]` to
`[X.Y.Z] - date`, update the version in `README.md`'s status line and in this PLAN (§1
table, §8 session log); then tag the commit `vX.Y.Z` (annotated) and **fast-forward
`main` and `dev`** to it (`git branch -f` / `git merge --ff-only`; never a merge commit;
stop and ask if a fast-forward is impossible). Push branches and tags, and publish the
GitHub release (→ PyPI, see RELEASING.md), only when the user asks.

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
scientist's judgement. Note findings in §8; anything that fails becomes P0 in §3.

- [ ] **Interactive feel.** Drag the circle/annulus detector and the scan point on a large
      dataset (C60, 4.3 GB): updates on release, live while dragging under 512 MB
      (`LIVE_LIMIT_BYTES`). Is that the right threshold?
- [ ] **Keyboard.** W A S D / I J K L (+Shift) with focus in the image panes (the main
      window handles the keys; check that a focused widget does not swallow them).
- [ ] **Windows / macOS.** Start, open a file by drag and drop, themes (View ▸ Theme).
- [ ] **fast-acbf Simple Menu on the demo dataset** (`fast-acbf/data/Figure 4`, flipud,
      80 kV, 0.43 Å): the Simple Menu tcBF settles at C10 ≈ −30 Å while the notebook starts
      from +80 Å. Same plugin code as in py4DGUI; worth a look at the search range / metric.
- [ ] **iCoM rotation sign.** `core.detectors.rotate_com` uses the standard rotation matrix
      in (x = col, y = row) with rows pointing down (positive = clockwise on screen). Check
      against py4DSTEM's `QR_rotation` sign on a dataset with a known rotation.
- [ ] **Session 2 layout (needs a display).** Start page, ribbon, per-pane footers and
      the mini histograms at 1080p and on a laptop screen. The ribbon has no overflow
      handling yet: with the fast-acbf group it sets a minimum window width of ~1165 px
      (measured offscreen; the dataset summary on the right is cut, never widens it). Is
      the Auto / range split button discoverable? Colour-map and scaling defaults.
- [ ] **Shortcuts.** Ctrl+O / Ctrl+W / Ctrl+K / Ctrl+R and W A S D work only while the data
      viewer is on screen (app-scoped); Ctrl+1 / Ctrl+2 switch apps.
- [ ] **fast-acbf dashboard (session 3).** Button rows, side views, depth stack speed on a
      large dataset (each slice is a full reconstruction), ortho view readability (depth
      scaled to fit is usually a strong compression).
- [ ] **Dashboard feedback round (session 3).** Ortho handles (15 px circles) easy to
      grab? Arrow defaults (2.5 px shafts, heads 35 % of the arrow, ≤ 400 arrows); χ
      defaults to Gray 2π (user), Cyclic 2π is CET-C2. Stack B/C range = pooled
      0.5–99.5 % of all slices: does it look right on a long defocus series? Is the
      *Axes* toggle's wording clear, and is "Output frame" the right default? Footers now
      share one height (the tallest view's), which leaves some empty space in 2D.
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
- [ ] **Result inspector (session 7), with a display.** Open a few of your v1 and v2 runs
      (and a live one): is the dashboard the right first view, are the tiles the right
      four, is anything crowded at 1080p / on a laptop? Playback speed and the Follow
      latest behaviour on a real job; the runs panel on a big `output/` folder.
- [ ] **Aberration fit (session 7).** On a probe whose aberrations you know (a simulated
      dataset, or a corrector readout): C10 / C12 / C21 / C23 / C30 values and signs.
      Checked against `make_stem_probe` only; fit and propagation agree on real runs
      (C10 ≈ −z_focus). Is order 3 / threshold 0.25 / the strongest mode the right default?
- [ ] **Inspector feedback round 2 (2026-10-19).** Slice sliders (object Slice / Ortho,
      probe Plane): the right place and width? Propagation marks: are the labels
      readable on your runs, is the shaded slab enough or should the object slices be
      drawn (open question in the notes)? Switch amplitude (Sqrt) → phase → amplitude on
      the probe: does each come back as you left it? Aberration drawer: is ±π/4 the
      right default residual range, and does the Maréchal verdict agree with your
      judgement of a good fit?
- [x] **Several runs open (session 8, 2026-10-19): pick a switcher.** Chosen: tabs + the
      files panel, hidden by default (released in 0.3.0).
- [ ] **Several runs open, in use.** With a display: tab widths with long names, the
      files panel's thumbnails, Ctrl+Tab. Does the carried-over iteration / zoom /
      contrast help or surprise? Open questions in
      [notes/dev/result_inspector.md](notes/dev/result_inspector.md).
- [ ] **Several datasets open in the viewer (session 9), with a display.** Tabs with
      EMPAD datasets from a real session (names, widths), Ctrl+Tab, the files panel's
      folder browser on a network drive (it lists in the background), a fast-acbf run
      finishing after a switch. Is keeping the colour map / levels per dataset right, or
      should they carry over as in the inspector? Is the solver budget (25 % of RAM, ≤ 4)
      right on the old Windows machine? Open questions in
      [notes/dev/data_viewer_tabs.md](notes/dev/data_viewer_tabs.md).
- [ ] **Dataset ▸ Transform (session 10), with a display.** Drag the crop boxes and their
      handles on a 1 GB dataset (snapping, staying inside, the dots with ::2 and bin 2);
      the dialog's size next to the panes; *Keep* / *Replace* and reopening after a
      replace. On a dataset whose orientation you know: flip the detector and check that
      iCoM and fast-acbf still look right (fast-acbf: acBF corr 0.964 after a detector
      flip, see open question 1 in
      [notes/dev/data_viewer_transform.md](notes/dev/data_viewer_transform.md)).
- [ ] **Inspector conventions.** Fourier phase as −arg ψ(k); object depth sum = summed
      phase (or its mean), amplitude depth mean (default) or product (obja_zmean / obja_zprod); "scanned area" = PtyRAD's `*_crop` box; v1 position
      refinement measured against the first saved model.
- [ ] **Positions tab (session 13), with a display.** On a 128² and a 256² scan: is
      *Max* 1024 at 6 px readable, is the 16 px arrow head right, does *Range Scan* keep
      the drifting positions in view while you play through the iterations? Open
      questions in [notes/dev/result_inspector.md](notes/dev/result_inspector.md).

## 3. Next actions (prioritized; each has "done when")

0. **P2 fast-acbf engine performance (upstream, `../fast-acbf`).** Measured in session 4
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
0b. **P2 fast-acbf upscaled images on the scan grid.** tcBF with upscale > 1 goes to the
   virtual-image pane one pixel per view unit, so the scan selector is in the wrong
   units (the pane's coordinates are the upscaled pixels). Pass
   `transform` / `rect` (the API from session 5); needs fast-acbf's sub-pixel registration
   of the upscaled grid (zero-insert vs Fourier: is sample *i* at upscaled pixel *u·i*?).
   *Done when* a scan point on an upscaled tcBF shows the pattern under it.
0c. **P1 Mission control → inspector.** The job monitor app should list submitted jobs
   and open one with `MainWindow.inspect(folder)` (followed while it runs). Decide what a
   job record holds (output folder, host, scheduler id) and whether remote folders (ssh /
   cluster) need a `ReconFolder` over another transport. *Done when* clicking a running
   job shows it in the inspector and it follows to the end.
0d. **P2 Inspector follow-ups (session 7, [notes/dev/result_inspector.md](notes/dev/result_inspector.md)).**
   Apply the learned warp to the object (v2 warp fields); fit modes together or the
   incoherent sum; compare two runs side by side; rebuild v1 initial positions from the
   params; time it on a network mount. *Done when* each is in or consciously dropped.
1. **P1 Shared project file.** The core idea of Part II: one YAML holding the dataset path,
   calibration (incl. what fast-acbf finds: C10, rotation, flips) and later PtyRAD settings.
   *Done when* opening a dataset, calibrating, running tcBF and saving writes a file that
   re-opens to the same state, and a notebook can read it.
2. **P1 CI.** `tests.yml` was added on 2026-10-19 (ubuntu-24.04, `.[test,zarr]`, offscreen,
   ruff + pytest). It runs on pushes to main / dev, on PRs, and before every PyPI upload.
   First GitHub run green on 2026-10-19: 174 passed, 23 skipped (optional dependencies and
   lab-only data), 2 min 15 s. **Done.** Next: Python 3.10 in a matrix, a torch job for the
   fast-acbf tests if the minutes allow.
3. **P1 Probe / aberration export for PtyRAD.** Write fast-acbf's detector-frame
   coefficients, flags (as `meas_flipT`), rotation and calibration into the project file
   (see #1), not a probe array (§7). Decide whether the dashboard should always show the
   detector-frame probe. *Done when* a PtyRAD run started from the exported settings
   builds the same probe as `make_stem_probe` from those coefficients. Session 11: an
   exported dataset already carries fast-acbf's coefficients, flags and rotation
   (`/ptydy/fast_acbf`) and the unambiguous PtyRAD params (`/ptydy/ptyrad`); the
   translation into `meas_flipT` / `pos_scan_affine` / `probe_aberrations` is this item.
   **The frame is verified** (session 11, [notes/acbf_ptyrad_parity.md](notes/acbf_ptyrad_parity.md),
   `tests/fast_acbf_task/test_ptyrad_parity.py`): with `meas_flipT` = the flags, the
   detector-frame coefficients go in as they are. Left: write them as params, check the
   sign of `rotation_deg` against `pos_scan_affine`, and refine odd orders with acBF (tcBF
   misreads their magnitudes).
4. **P1 Viewer follow-ups from session 2.** Ribbon overflow on narrow windows (collapse
   group captions, then a » menu); remember per-pane colour map / scaling in QSettings;
   ~~a per-pane collapse of the footer~~ (session 12: the histogram moved beside the
   image and the footers shrank; with the result pane open the virtual image went
   144 → 202 px at 1500 × 800); decide where the remaining side content goes (e.g. a collapsible side sheet in the
   viewer for detector presets and calibration); restyle the dashboard page (its preview
   panes still use `pg.ImageView` with the vertical histogram) with the viewer's
   `ImagePane`. *Done when* the checklist item "Session 2 layout" passes.
5. **P2 Save a datacube.** **Done in session 11** as ptydy's own HDF5 layout (Dataset ▸
   Export; `/dataset` + `/ptydy/...`, PtyRAD reads it as it is), not emdfile, at the user's
   request ([notes/dev/dataset_export.md](notes/dev/dataset_export.md)). Open: an emdfile /
   py4DSTEM exporter if someone needs py4DSTEM to read the calibration.
6. **P2 Other py4DGUI plugins.** dataset-streamer (would enable fast-acbf Live View via
   `register_result_callback`), sinogram, ptyrad (transform: built in, session 10). *Done when* each is a ptydy
   task or consciously dropped.
7. **P2 Metadata in readers.** Voltage from emdfile metadata (C60 files store
   `SoM2k/high tension`), EMPAD `.xml` scan size, phaser/abTEM sidecar `.json`/`params.txt`.
8. **P3 Display polish.** Histogram colours from the theme, empty-view scale bar in the
   dashboard; icon-only header tools for narrow panes (the χ maps' Fit / Copy / Export
   elide at ~210 px).
9. **P3 `ptydy-core` split.** Deferred (see §5): move shell/io/core into `ptydy-core` once
   veelsi is ready to depend on it.

## 4. Architecture (as built, session 2)

```
src/ptydy/
  core/                pure numpy, no Qt
    datacube.py        DataCube (data[scan_row, scan_col, det_row, det_col], memmap-safe,
                       cached mean/max pattern) and Calibration (py4DSTEM accessor names)
    detectors.py       DetectorInfo (dict), masks, virtual_image (integrating/max/CoM/iCoM,
                       row-chunked matrix products), virtual_diffraction, iCoM integration
    imaging.py         scaling, percentile levels, FFT, EWPC, complex -> RGB, stats
  io/                  no Qt
    base.py            Reader protocol, registry, open_datacube, memory policy
                       (finish_array: memmap vs RAM, detector binning), errors
                       (NeedsSelection, ScanShapeRequired)
    formats.py         EmdfileReader, HDF5Reader, ZarrReader, RawFramesReader (EMPAD),
                       NumpyReader, RsciioReader (+ RSCIIO_PLUGINS table)
    hierarchy.py       HDF5 / Zarr / NumPy tree browsing  (ported from flexloader)
    selection.py       axis-role mapping to 4D           (ported from flexloader)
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
    widgets/image_pane.py  pane: header tools, stats/cursor row, footer controls,
                       mini histogram (pg.HistogramLUTWidget, horizontal), colour maps
    widgets/selectors.py, scalebar.py
    widgets/doc_tabs.py, files_panel.py   tab strip and files panel (viewer, inspector)
    dialogs/           flexloader (ported), raw frames, calibration
  recon/               PtyRAD outputs, no Qt (session 7): model.py (v1 / v2 readers ->
                       ReconModel), folder.py (ReconFolder, live status, find_runs), cache.py,
                       views.py, probe.py (propagation), aberrations.py (fit), figures.py
                       (PtyRAD's plotting), synthetic.py, h5.py
  gui/inspector/       the result inspector app (session 7): app.py, loader.py, timeline.py,
                       widgets.py, overview / object / probe / positions / figures /
                       metadata / log views
  gui/widgets/ortho.py OrthoView (shared by fast-acbf and the inspector)
  plugins/fast_acbf/   fast-acbf task: plugin.py (jobs, state), ribbon.py (viewer ribbon
                       group), app.py (fast-acbf app hosting the dashboard), dialogs/,
                       solver_job / worker / config / calibration, live_view/ (unused)
tests/                 test_core, test_io, test_gui, fast_acbf_task/ (ported + library check)
tools/gui_smoke.py     offscreen run on real files, screenshots, --acbf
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
| Pane choices as segmented button rows (footer ~140 px, ~2× the first version); only the colour map is a dropdown | user: dropdowns in the footer needed scrolling; a taller footer shows every choice at once |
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

Same as veelsi (§6 there): validate against something independent, look at real data before
choosing defaults, verify the GUI offscreen with screenshots, test the real user paths
(pytest-qt driving the same slots), commit per feature with a descriptive body, prefix
commit subjects with the area (`Core:`, `IO:`, `GUI:`, `fast-acbf:`, `Docs:`, `Plan:`).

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
- **pyqtgraph horizontal histogram:** `HistogramLUTWidget(orientation="horizontal",
  gradientPosition="bottom")`, hide `item.axis`, `gradient.showTicks(False)`, 56 px high.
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
- **PtyRAD's log "in N sec" is compute time,** not the time between iterations; ETAs use
  the line time stamps.

## 8. Session log

**Session 1 (2026-09-29): py4DGUI replacement and fast-acbf task.**
Branches `dev` and `feat/viewer`. Core (DataCube, Calibration, virtual detectors incl.
iCoM validated on a synthetic shifted disk), IO (EMPAD raw memmap, emdfile with
calibration, HDF5/MAT/Zarr/NumPy with flexible axis mapping, RosettaSciIO hook), GUI on the
veelsi shell (three panes, rail panels, calibration, flexible loader, raw dialog, export,
background virtual images), fast-acbf ported with its tests. Checked offscreen on EMPAD
MoS2, C60 emdfile (4.3 GB) and the fast-acbf demo dataset, where the task's tcBF and acBF
equal a direct `BFSolver` run exactly. Open questions went to §2.

**Session 2 (2026-09-29): pipeline shell and viewer redesign.** Branch
`feat/pipeline-shell` (from `dev`). User feedback on the session-1 layout (three stacked
panes with an empty right half, docks on the rail, app options in the main menu) turned
into: a shell of pipeline apps (rail = apps, main menu = ptydy only, one ribbon per app);
the viewer as the first app with a blank start page, close dataset, per-pane controls
(quantem.widget-like: statistics, cursor value, colour, scaling, Auto + range, mini
histogram), sqrt diffraction by default and py4DGUI's result split; fast-acbf with tcBF /
acBF / C10 in the viewer ribbon and the dashboard as the second app. Checked offscreen
(screenshots of start page, loaded, result split, closed, fast-acbf app) and with
`tools/gui_smoke.py --acbf` on the fast-acbf demo dataset; the GPU library comparison still
matches through the new shell. Layout questions that need a display went to §2.
Follow-up in the same session: footers ~2× taller with button rows instead of dropdowns,
gray by default, [y, x] labels; the dashboard's reconstruction and probe were drawn
transposed (fixed, with a regression test); the fast-acbf → PtyRAD probe frame was
derived and checked numerically against PtyRAD's `make_stem_probe` (§7). Versioned as **0.0.2** (tag `v0.0.2`); `main` and `dev`
fast-forwarded to it.

**Session 3 (2026-09-30): fast-acbf dashboard.** Branch `feat/acbf-dashboard` (from `dev` =
v0.0.2). Read-only history kept by the plugin with double-click restore; detector-frame
fill left out of display levels (`fill_mask`); app ribbon reduced to navigation + panel
toggle; button rows for mode / frame / side view; probe |ψ| / |ψ|² / ψ, χ and shift quiver;
3D depth stacks (reconstruction + probe) cached with slider and ortho view; collapsible
settings panel. Found on the way: the probe scale bar used the scan step (fixed), and a
stack crossing C10 = 0 has an empty zero-insert slice (display made robust; §7). Checked
with a real-data GPU test (stack middle slice and probe = 2D result) and offscreen
screenshots on the fast-acbf demo dataset.
Feedback round (branch `feat/acbf-dashboard-feedback`): 17 items from the user. Flap
removed, *Panel* → *Pipeline*, *Controls* chip in the app ribbon; Ortho View in the slice
row (3D only), shorter slider, more space after Mode; footers of one height (histogram
keeps its space; 3D-only rows hidden) and fixed view widths (fixed-width readout); χ with
a cyclic colour map by default; ∇χ view; arrows with heads and length / width / count
controls; shift vectors in the output frame or on the detector grid (derived and checked
against the solver, §7); the ortho view is an `ImagePane` (controls, stack-wide levels,
scale bar, draggable round handles); one display range per stack by default with a
per-pane *Range* opt-out. Start-up latency noted as §3 #0. Second round: Mode label
width, Gray 2π default for χ, χ / ∇χ / shifts per slice (the worker's stack returns
them) with one arrow scale, *B/C Range* with pooled stack percentiles (the median
clipped contrasty slices), ortho view for |ψ|² and ψ. Released as **0.0.3** (tag `v0.0.3`, GitHub release, PyPI);
`main`, `dev` and `feat/acbf-dashboard` fast-forwarded to it. Offscreen screenshots on the
demo dataset (flipud, 15° rotation, astigmatism).

**Session 4 (2026-10-02): performance.** Branch `perf/load-and-bfsolver` (from
`feat/acbf-dashboard-feedback`). The user's §3 #0: loading should be fast with visible
progress, and anything that builds a `BFSolver` felt slow (seconds on an old Windows
machine). Timed every step on the 1 GB demo dataset (local NVMe copy, RTX 5000 Ada) and
sampled the GUI thread during freezes:

| step | before | after |
|------|--------|-------|
| start-up (imports + window) | ~0.78 s (window 0.42 s: matplotlib) | ~0.52 s (window 0.15 s) |
| open 1 GB into RAM; longest GUI freeze | 1.43 s; 1.1 s (`import torch` in the plugin's reset) | 0.36–0.45 s; < 0.1 s |
| first tcBF after start-up | 2.9–3.4 s; freeze 0.83 s (torch import, mean pattern on the GUI thread) | 0.94 s after the warm-up (3.4 s without); freeze 0.07 s |
| C10 step, memory-mapped data | 0.24 s (full dataset copy per run) | 0.02 s |
| upscale change + preview | 0.48–0.66 s (rebuild) | 0.17 s (`prepare_vbf`) |
| mean / max diffraction | 0.53 / 0.52 s | 0.15 / 0.07 s |
| gzip HDF5 chunked 32 rows deep (0.5 GB) | 3.2 s | 1.7 s |

Also: start-page loading panel and busy cursor, a counted busy bar shared by loading,
virtual images and fast-acbf jobs, newest open wins, one solver in memory at a time,
controls re-enabled after a dataset change during a run, unreferenced helpers removed.
Live View (`live_view/`, ~1 100 lines plus ~1 000 lines of tests and ~300 lines in
`plugin.py`) is still unreachable in ptydy (§5); left in place. Engine-side suggestions
went to §3 #0. Smoke test on the demo dataset gives the same C10 as before the branch.
Released as **0.0.4** (tag `v0.0.4`, local); `main` and `dev` fast-forwarded to it. The
user's release routine is now written down in §1.

**Session 5 (2026-10-02): task images over the scan grid; external plugins.** Branch
`feat/scan-placement` (from `dev` = v0.0.4).
- *Viewer.* `set_virtual_image(..., transform=, rect=)` places an image over the scan
  grid (selector, cursor readout "scan [y, x]", scale bar); a calibration change no
  longer overwrites a task's image; the FFT uses the image's own pixel size and ignores
  NaN.
- *Plugins.* `theme.register_icon` for plugins in other packages; the fast-acbf
  host-integration test tolerates other installed plugins; `tests/test_plugins.py`.

Released as **0.1.0** (tag `v0.1.0`, 2026-10-03); `main` and `dev` fast-forwarded to it and
pushed with the tag (`v0.0.4` stays local). Checked before release: 395 tests with the GPU,
the real datasets and fast-acbf 0.9.0; 390 in a clean PyPI environment (fast-acbf 0.8.0)
and 380 with fast-acbf 0.9.0 without PtyRAD (its probe-frame tests skip); ruff clean.

**Session 6 (2026-10-04): 3D stack export; complex level stacks.** On `dev` (from
v0.1.0), at the user's request.
- *fast-acbf export.* In Depth 3D each image pane's *Export* menu offers *TIFF stack*
  (`ImagePane.stack_export_action`, hidden by default so the data viewer is unchanged;
  greyed out in 2D): every slice of the reconstruction, |ψ|, |ψ|², ψ (`(Z, 2, Y, X)`,
  real and imaginary) or χ (cropped to the disk), one float32 page per slice, with the
  pixel size, slice step and C10 per slice in the metadata
  (`gui.export.save_tiff_stack`, `FastAcbfDashboard.export_stack`). Default file names
  say what was saved: `tcbf` / `acbf` (the mode the image was computed with),
  `probe_amp`, `probe_int`, `probe_cplx`, `chi`, plus `_stack`.
- *Fix.* `set_level_stack` re-renders with the image still shown, so switching to ψ in
  3D (stack B/C range) took the old real image's levels from the complex stack cast to
  real. A real image now ignores a complex level stack, `stack_levels` raises on a
  complex stack, and pytest turns `ComplexWarning` into an error.

Released as **0.1.1** (tag `v0.1.1`, 2026-10-04); `main` and `dev` fast-forwarded to it and
pushed with the tag. Checked before release: 397 tests, ruff clean.

**Session 7 (2026-10-13): result inspector.** Branch `feat/result-inspector` (from `dev` =
v0.1.1), at the user's request; the PtyRAD v2 development rules (branch first, commit as
you go, test-driven, real benchmarks, compatibility matrix, artifact report) were
followed. PtyRAD's source was read only: v1 from GitHub (= PyPI 1.0.0, cloned to
`~/scratch/ptydy_inspector/src`), v2 from `../ptyrad` (branch `v2-probe-test`, not
modified). New: `ptydy.recon` (v1 / v2 model reader, recon folders and live status,
cache, probe propagation, aberration fit, PtyRAD figures, synthetic files) and the result
inspector app; `OrthoView` moved to `gui/widgets`. A small v1 run (CPU, 24 iterations
saved every 2) was made as a fixture (`~/scratch/ptydy_inspector/runs/v1_tBL_small`).
Checked against PtyRAD itself (χ, `make_stem_probe`, propagation = C10 + z, fit recovery),
on real v1 / v2 outputs (pixel, aberration, Gaussian probe, INR, k-planes, Gaussian
objects, warp, region mode, hypertune), and on a live v2 job that the inspector followed
to its first save and end. Smoke runs found and fixed: positions / crop of
`INDICES_MODE` runs, compute-time ETAs, the empty dashboard before the first save,
ghost thumbnails, tiny aberration maps. Benchmarks, matrix and open questions:
[notes/dev/result_inspector.md](notes/dev/result_inspector.md). Tests 395 → 497. Not merged.
First feedback round (same branch): the whole log with line numbers (`CodeView`, find),
a Params tab, the device from the log, Phase on *Σ all* (it was greyed), Fourier views
zoomed to the aperture, drawn transport icons (Unicode symbols showed as emoji on
Windows). Tests 510.
Second feedback round (2026-10-19, same branch): slice sliders in the object's Slice /
Ortho views and over the probe's propagation planes (`SliceSlider`); the sample and the
focus labelled on the propagation sections with a legend and a toggle; one display per
kind of image in the object / probe tabs, and `ImagePane` scaling buttons that show what
is drawn (a signed image is drawn linearly); the aberration drawer always shows the
saved probe's −arg ψ(k) next to the fitted χ or the residual, with colour bars, rad
readouts, a fixed residual range and the residual RMS against the Maréchal limit
(decisions 10 – 11 in the notes). Tests 525; sign check 1–2 % of `set_image`.

Released as **0.2.0** (tag `v0.2.0`, 2026-10-19; minor: a new app); `main` and `dev`
fast-forwarded to it and pushed with the tag. Checked before release: 525 tests, ruff
clean.
GitHub release v0.2.0 published (→ PyPI 0.2.0). Then, on `dev`, the workflow
housekeeping from RELEASING.md: actions v7 (Node 24), `tests.yml` (also a gate before
upload) and `tools/check_release.py` (tag = `__version__`, not on PyPI yet). Tests 528.

**Session 8 (2026-10-19): several runs open in the inspector.** Branch
`feat/inspector-multirun` (from `dev`): open runs side by side in memory, switching keeps
the tab, settings, zoom and iteration (`gui/inspector/session.py`); a fit in flight is
redone when the model changes (fix). Three switcher designs, one branch each from it, for
the user to choose: `-dropdown`, `-tabs`, `-explorer`. The user chose tabs + explorer,
the explorer hidden by default: `feat/inspector-multirun-tabs-explorer`.

Released as **0.3.0** (tag `v0.3.0`, 2026-10-19; minor: several runs open is a new way
of working in the inspector, at the user's request) from
`feat/inspector-multirun-tabs-explorer`; `main` and `dev` fast-forwarded to it and pushed
with the tag; GitHub release published (→ PyPI). Checked before release: 570 tests,
ruff clean. Decisions, benchmarks (switching
20 – 44 ms median, no file read twice) and the compatibility matrix in
[notes/dev/result_inspector.md](notes/dev/result_inspector.md). Tests 528 → 551 (base), +7 – 8
per design. Not merged.

**Session 9 (2026-10-21): several datasets open in the data viewer.** Branch
`feat/viewer-tabs` (from `dev` = v0.3.0), at the user's request (the feature workflow:
branch, commits as we go, tests first, real benchmarks, compatibility matrix, artifact
report). One *Dataset* ribbon group (*Close* ▾ *Close all*); the inspector's tabs, files
panel and labels moved to shared widgets; the viewer keeps several datasets (a saved
view each, nothing recomputed on a switch, late results to their dataset), tabs, a files
panel with a folder browser; fast-acbf keeps settings, results and solver per dataset
(budget for background solvers), switched from the viewer only. Benchmarks on four real
datasets (local NVMe, GPU): switching 13–20 ms median (≤ 24 ms), 0 virtual images and 0
solver builds; a C10 step after a switch 118 ms against 0.37–0.82 s with a rebuild; no
regression on the one-dataset paths (opening is faster: no solver release and no second
virtual image per open). Found and fixed on the way (pre-existing): a closed dataset
was never freed (finished workers' callbacks; fast-acbf runners kept alive); 6.5 GB →
1.4 GB after *Close all*. Tests 570 → 610. Decisions, benchmarks, matrix and open
questions: [notes/dev/data_viewer_tabs.md](notes/dev/data_viewer_tabs.md). Not merged.

**Session 10 (2026-10-21): dataset transforms in the data viewer.** Branch
`feat/viewer-transform` (from `dev` = session 9's head), at the user's request (as
py4D-browser-transform, a memory copy to go back to, interactive cropping; the feature
workflow). `ptydy.core.transform` (crop / slice / sub-sample / bin, flips and transposes
per space, axis order, one fixed order, views copied once in blocks or 4D tiles) and
Dataset ▸ Transform… (Ctrl+T): a dialog with draggable crop boxes on both panes and
sampling dots; the original kept in its tab (default) or replaced. Calibration carried,
including `QR_rotation` / `QR_flip` (exact in ptydy's convention; 96 CoM cases, iCoM,
and fast-acbf on the Figure 4 dataset: corr 1.000 for transposes and scan flips, 0.964 for
detector flips, which is fast-acbf's N/2 grid). Benchmarks on 1 GB: 0.02 – 0.33 s for crops,
sub-sampling, flips and binning, 2.0 s for a scan/detector swap (numpy 7.7 s), 0 MB
temporary memory (py4D-plugin style +1.07 GB); no regression on open / virtual image /
switch. Found and fixed on the way: a new dataset's selectors kept the old centre (off a
smaller image); the closed dialog kept the original alive after *Replace*. Tests 610 →
763. Notes, matrix, open questions:
[notes/dev/data_viewer_transform.md](notes/dev/data_viewer_transform.md). Not merged.

**Session 11 (2026-10-22): dataset export.** Branch `feat/dataset-export` (from
`fix/display-negatives-depth-mean`), at the user's request (an Export split button in
the Dataset group: click asks for the file, the arrow has key, compression, 3D / 4D;
HDF5 with the data under `/dataset`; keep the calibration and fast-acbf's aberrations
and orientation; PtyRAD-ready; reopens in ptydy). `ptydy.io.writers.save_datacube`
(blocked copy into a `.part` file, renamed when complete), `PtydyReader` (memory-maps
uncompressed files again), Dataset ▸ Export (Ctrl+E) with Shape / Compression / Dataset
key / per-task switches kept in the settings, host API `add_export_metadata`, fast-acbf's
provider and restore. Validated on PSO (1.07 GB): PtyRAD 1.0.0 and 2.0-dev build
identical measurements from the 4D, 4D + gzip and 3D exports as from the `.raw`, and
identical 3-iteration losses; PtyRAD 2 reads the 4D file lazily. Tests 763 → 809. Notes,
benchmarks, matrix, open questions: [notes/dev/dataset_export.md](notes/dev/dataset_export.md).
Then, at the user's request, the **fast-acbf ↔ PtyRAD aberration parity** (local branch
`test/acbf-ptyrad-parity`, applied on `dev`): fast-acbf's detector-frame coefficients with
flags = `meas_flipT` are PtyRAD's `probe_aberrations` as they are, checked on the χ (8
flips), on PtyRAD-simulated data and on FeReO4 against the PtyRAD 2 aberration probe (azimuths
within 5–12°; every other flip ≥ 86° off). The earlier fast-acbf values that made PtyRAD's
probe absorb the lattice were a second optimum (start C10 ≥ 323 Å), not another frame.
tcBF misreads odd-order magnitudes (a shift-and-sum model is exact only for quadratic χ);
acBF refinement recovers them much better. Mutation runs show the test catches k → −k, a
wrong flip order and a shift-model-only parity bug.
[notes/acbf_ptyrad_parity.md](notes/acbf_ptyrad_parity.md). Released as **v0.4.0**
(`dev` and `main` fast-forwarded, tag pushed, GitHub release → PyPI).

**Session 12 (2026-10-22 / 23): health check and the side histogram.** Branch
`cleanup/health-check` (from `dev` = v0.4.0), at the user's request (architecture, bugs,
layout, performance; test-first, commit as you go, report). Fixed: a **segfault when
switching datasets** (removed ROIs freed by the cyclic GC mid-construction; now deleted
at once), fast-acbf **writing placeholder calibration** into uncalibrated datasets, µm /
pm scan steps read as Å, the Calibration dialog dropping unknown units and rounding,
`.npz` arrays not opening from the flexible loader (and read whole), stretched FFTs of
non-square images, lost / repeated / stale virtual images, mixed drops, inspector polling
on deleted files, lazy 2D objects; faster `classify` (no model reads), no second copy of
in-memory arrays, the probe's focus search off the GUI thread. Round 2 (the user's
answers): runs folders listed in the background and studies four levels deep, square
EWPC, explicit `R_calibrated` / `Q_calibrated` flags instead of "size 1 = unset", a Log
floor six decades below the maximum, the flexible-loader preview in the background,
Transform's *Replace* text, recent lists without vanished paths; Live View kept on
purpose. Then `design/side-histogram`: the histogram beside each image on a numbered
axis, controls kept at the bottom (the user's choice after a first attempt that also
moved and wrapped the controls). Benchmarks against 0.4.0 from local worktrees: no
regression. Tests 824 → 878. Notes, benchmarks, matrix, open items:
[notes/dev/health_check.md](notes/dev/health_check.md). Released as **v0.5.0** (`dev` and
`main` fast-forwarded, tag pushed, GitHub release → PyPI).

**Session 13 (2026-10-23): positions tab and the phase depth mean.** Branch
`feat/inspector-positions-scatter` (from `dev` = v0.5.0), three rounds of the user's
feedback. Object tab: *Depth mean* for the phase (chips sum, mean, slice, ortho), the
amplitude opens at its mean, each quantity keeps its own projection. Positions tab,
unreadable before on a 128² scan: the positions thinned to every k-th row and column (at
most *Max*), scan-order colours and PtyRAD's scan arrow, the reference on demand in
PtyRAD's C0 / C1, axes in px or Å, and *Range* fixing one view over the iterations
(reference ± 10 px, as PtyRAD). Draws in 14 ms instead of 53 ms (64 shared brushes; one
per dot took 509 ms). A run from PtyRAD's `codex/AD-affine` side branch looked
unrefined (its positions are `crop_pos + probe_pos_offsets`); a reader for it was
written and rolled back at the user's request, since that design is not being adopted:
ptydy follows v1 public `dev` and v2 only. Tests 878 → 882. Notes:
[notes/dev/result_inspector.md](notes/dev/result_inspector.md) (decisions 14 – 16, the session
13 section). Released as **v0.5.1** (`dev` and `main` fast-forwarded, tag pushed, GitHub
release → PyPI).

**After session 13 (2026-10-23): the fast-acbf probe and χ frame.** On `dev`. The
dashboard (and Live View) drew fast-acbf's `get_probe` / `get_chi_surface` on the raw
detector grid, so with any flip set they were mirrored or transposed against PtyRAD's
arrays for the same coefficients (the inspector's fit of a FeReO4 `flipT [1, 0, 1]` run
typed into the aberration panel: χ off by up to π). `utils.to_output_grid` lays them out
like PtyRAD's `meas_flipT`, mirrored about the k = 0 pixel; in the detector frame they
are now PtyRAD's (8 flips, even and odd N, upscaled probe). Coefficients, reconstruction
and shift arrows unchanged. Tests 882 → 908. Released as **v0.5.2** (`dev` and `main`
fast-forwarded, tag pushed, GitHub release → PyPI).

**Aberration panel rework (2026-10-27 – 28, branch `aberration-fit-display`).** A real
run's Fourier probe phase (Probe tab) showed dense stripes instead of χ's rings: the
probe had drifted 4.8 Å off its window centre, a phase ramp of ~13 fringes across the
aperture, which the fit removes (C01) with the global phase φ0. The panel now has Fit
and Track tabs under the shared Order / Mode / Aperture. *Show tilt & φ0* (display only)
lists C01a / C01b / φ0 and adds them back to both maps; `AberrationFit` reports `tilt`,
`global_phase`, `tilt_phase`, `saved_phase(tilt)`, `fitted_phase(tilt)`. Track plots the
signed Cartesian coefficients (|C| on a log axis hid C10 crossing zero, −130 → +140 Å),
one plot per radial order up to *Show order* (2), fitted at max(Order, Show order):
fitting that run at order 2 instead of 3 flips C12b and C23b. The residual label said
saved − fitted; the map is fitted − saved (labels fixed, a test pins it). Fit bit-identical
to before, same speed and memory. Tests 908 → 917. Released as **v0.5.3** (`dev` and
`main` fast-forwarded, tag pushed, GitHub release → PyPI).

**fast-acbf 0.9.1 (2026-10-28, branch `fix/fast-acbf-scan-probe-xfail`).** The strict
xfail `test_dashboard_upscaled_scan_frame_probe_is_the_scan_coefficients` passed: run
against fast-acbf worktrees it fails at 9d7124d~1 and passes at 9d7124d ("Fix
get_probe(frame="scan", upscale > 1)", fast-acbf 0.9.1), so the bug was fixed upstream.
The marker is gone (a regression test now), `acbf` requires `fast-acbf>=0.9.1` (was
`>=0.8`) so the dashboard and Live View get the fix, and the editable fast-acbf was
reinstalled (its metadata still said 0.8.0, which `FastAcbfPlugin` reports). Tests 917:
915 pass, 2 skipped. Released as **v0.5.4** (`dev` and `main` fast-forwarded, tag
pushed, GitHub release → PyPI).

**Viewer / inspector requests (2026-11-18, branch `feat/viewer-mean-zarr-kspace`, from
`dev` = v0.5.4; released as v0.6.0).** Four user requests, one commit each plus a
layout fix: (1) *Patterns* **Mean** for a scan rectangle (`DetectorMode.MEAN`, scan plane
only). (2) Zarr folders: a file dialog cannot pick a folder, so picking a store's
`zarr.json` went to HDF5 (*file signature not found*); `io.zarr_store_root` maps it (or
an inner group / array folder) to the store's top, a store need not be named `.zarr`,
drops and the files panel open it; *Open with flexible loader* is a flyout (*File…* /
*Zarr folder…*, as the py4D-browser plugin). (3) |k| (Å⁻¹), d = 1/|k| (Å, added on request after the
first report) and θ = λ|k| (mrad) on a second readout line (`ImagePane.kspace`; the fixed-width readout clipped `[y, x]` when
they shared it) for the calibrated diffraction pattern, the virtual-image FFT and the
inspector's object FFT. k = 0 on a pattern: new calibration *pattern centre*
(`Q_origin_row/col`), the detector centre N // 2 unless set from the Circle / Annulus
detector; `transform_calibration(cal, t, shape)` carries it (7 cases tested with a bright
pixel), a scan/detector swap resets it, exports keep it. (4) Object FFT *Rings* α / 2α
(k = α/λ, 2α/λ), toggled, the row shown with the FFT only. Timed against a v0.5.4
worktree: no regression (readout 7 µs per mouse move with k). Open: auto-fill the
pattern centre from fast-acbf's BF-disk estimate; rings on the probe's Fourier view. Tests 917 → 950 (941 pass, 9 skipped here: data / GPU). Released as **v0.6.0** (`dev` and `main` fast-forwarded, tag pushed, GitHub release → PyPI). Its report is kept
outside the repository.

**PtyRAD 2.0.0.dev13 model files (2026-12-26, branch `claude/project-thread-qwsdd4`, from
`dev` = v0.6.0; merged as PR 1).** The v2 reader follows dev13's output contract; v1 is read as
before; files of the private v2 builds are read by a separate, frozen module
(`recon/v2_private.py`). New in the inspector for v2:
*Started from*, *Also learned*, the *Run* section, planned iterations of an exact
continuation. Fixed for both versions: log lines of a minute or more. Checked on real runs of
PtyRAD 1.0.0 and dev13 (CPU, simulated data), offscreen. Tests 557 (536 pass, 21 skipped,
without fast-acbf, GPU and `~/scratch`). Notes: result_inspector.md, *Checked on PtyRAD
2.0.0.dev13*. Open: the first residual map after a fit ignores *±π/4* (also in v0.6.0).

**Repository cleanup (2026-12-27, PR 2, from `dev`).** Before ptydy is advertised publicly.
HTML reports leave the repository (they show unpublished data; `notes/reports/` is ignored),
design notes move to `notes/dev/`, collaborators' names and dataset paths leave the notes
and tests. PLAN, the notes' open questions, RELEASING and the benchmark tools stay. The git
history is kept, so the old files stay readable in it.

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
| 2 | Dataset inspection | 4D-STEM viewer + fast-acbf | scan rotation, defocus/aberrations, diffraction center, calibrations | **session 1** |
| 3 | PtyRAD plan helper / reconstruction | PtyRAD | a validated PtyRAD settings file; submitted jobs | – |
| 4 | Dataset simulation | quanpty / abTEM | simulated data with known ground truth | – |
| 5 | Output inspector | PtyRAD outputs | comparison with inputs, calibrations and simulation | **session 7** (v1 / v2 outputs, live jobs) |

**The value comes from passing data along the chain, not from the side rail.**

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
| 1 | `ptydy-core` split out of veelsi | veelsi tests pass | deferred |
| 2 | 4D-STEM viewer: loading, virtual detectors, DPC | matches py4DGUI on sample data without py4DSTEM | **done (session 1)** |
| 3 | fast-acbf as the first real plugin | calibrations flow into the project file | ported and verified; project file open |
| 4 | PtyRAD plan helper + output inspector + remote jobs | raw dataset → reconstruction without editing YAML by hand | output inspector done (session 7); plan helper, jobs open |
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
- The other `py4D-browser-*` plugins: port each or drop (§3 #4).
