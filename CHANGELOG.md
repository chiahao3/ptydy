# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.7.3] - 2026-12-30
### Added
- Plugins are found in the `ptydy_plugins` namespace package: from pip packages, or from the
  user's own folder `~/.ptydy/ptydy_plugins/`, where one `.py` file is enough (user guide,
  *Writing a plugin*). A module defines `App` (an app for the rail) or `Plugin` (works with
  the data viewer). The `ptydy.plugins` entry points still load
- A plugin that fails to load is named in the data viewer's ribbon, with the error as the
  tooltip
- README: a shorter overview with a GIF of the three apps on a tBL-WSe2 scan
- `tools/record_gif.py`: records GIFs of the real GUI without a screen, from reusable scenes
  (the README's and one per feature); how to add one is in `notes/dev/recording_gifs.md`
- Documentation site (`docs/`, Sphinx, for Read the Docs): installation, a step-by-step page
  with recordings for each app, a page on writing and sharing a plugin, the user guide and the
  Python API. `tools/docs_shots.py` records them from the GUI on the tBL-WSe2 moiré phason dataset
### Changed
- One naming: an *app* is an entry on the rail, a *plugin* is what adds one. The result
  pane's *Task* source is now called *Plugin*
- `pip install ptydy` now includes Zarr, RosettaSciIO (DigitalMicrograph, Medipix, ...)
  and scikit-image. The `zarr` and `rsciio` extras are gone; `acbf` (fast-acbf and PyTorch, recommended) is the
  only optional feature left, and `all` means the same
- Python 3.11 or newer (Zarr 3 and RosettaSciIO need it)
- A plugin that is not installed, or fails to load, has a button in the ribbon that shows the
  pip and conda commands, or the error, as text to copy. fast-acbf also checks for scikit-image
### Fixed
- Result inspector: runs opened while the files panel was hidden had no thumbnail when it was
  opened later
- Files that RosettaSciIO gives as dask arrays (`.blo` with its current version) failed to
  open with a `TypeError`
- Result inspector: the residual map of a new aberration fit is drawn on the range chosen
  (±π/4 by default); it took the range of the data until the map or the range was changed

## [0.7.2] - 2026-12-29
### Added
- Result inspector: simple support for the state files of phaser (`iter*.h5`, versions 0.1 and
  0.2) and its output folders: object, probe, positions, loss, propagation and aberration fit.
  *Params* shows the plan if a `post_init` hook saved it in the file (`notes/INSTRUCTION.md`)
  or its YAML is in the folder. Not in phaser's files, so not shown: the log and the planned
  iterations

## [0.7.1] - 2026-12-29
### Changed
- Result inspector: faster opening, stepping and chips. Only the object's phase is read until
  something shows the amplitude (half of each model file); a newly asked iteration stops the
  reads nobody waits for any more (a dragged slider reads where it stops, not every
  iteration it passed); large arrays are read straight from the file, several at a time;
  depth projections are computed in the background and kept; each tab is built when it is
  first shown. Timings in `notes/dev/result_inspector.md`
- *Complex* depth product: amplitudes multiplied and phases added, ~20 times faster on a
  40-slice object (equal within float32 rounding)
- The run page is built, and what it needs imported, while the empty inspector is on screen,
  so the first run opens faster (`PTYDY_NO_PRELOAD=1` turns this off)
- *Ortho*: its levels are computed in the background and kept, and 5 times faster when the
  phase has many exact zeros (e.g. a positivity constraint)
- *Amplitude* and *Complex* say *reading the amplitude…* when it is not read yet
- Image panes: switching colour map or quantity no longer builds 256 tick items per change
- Probe *Propagate*: about 5 times faster and without the freeze. The focus is the sharpest of
  the planes drawn (sum of |ψ|⁴, refined between planes) instead of a search of its own; the
  automatic range is the sample with margins and grows if the focus is outside. The last 4
  results per iteration are kept
### Fixed
- Closing the window stops the reads and waits for background work (at most 5 s), instead of
  leaving threads running while Python exits
- *Δ previous save* could stay on *reading iteration N…* when that model had been read since
### Development
- `tools/bench_responsiveness.py`: every open, step and chip, timed offscreen

## [0.7.0] - 2026-12-27
### Changed
- Result inspector: PtyRAD v2 is read in the layout of **2.0.0.dev13**, the latest v2 tag
  (`components/<name>/{optimized,fixed,derived,config}`, `calibration/`, `run/`,
  `provenance/`, params as YAML text). PtyRAD v1 (1.x) is read as before. Files of the
  private v2 development builds before that layout still open, with a note, through a separate
  reader that is frozen and will be removed (`recon/v2_private.py`)
- Planned iterations of an exact continuation (`resume.mode: exact`) count from the
  iteration it continues (25 of 25, not 25 of 5)
- *Params ▸ Saved in the model* shows a v2 file's own YAML text
- `PyYAML` is a dependency (v2 files store their params as YAML)
### Added
- Inspector, v2: *Started from* (warm start / exact continuation and its source), *Also
  learned* (learned tensors without a view of their own), the *Run* section in Metadata, and
  the device from the model file when there is no log
### Fixed
- Time per iteration from a log line of a minute or more (*1 min 2.5 sec* was read as 2.5 s),
  v1 and v2
- The device of a JAX run is read from its log
- A run whose model cannot be read says why on the Overview, until another model is shown
  (it was in the status bar for 8 s, over blank panels)
### Development
- Tests on real data find it through `PTYDY_TEST_DATA` and `PTYDY_TEST_RUNS` (README,
  *Development*) and skip without them
- Design notes are in `notes/dev/`; `PLAN.md` looks forward only, with the history in
  `notes/dev/session_log.md`

## [0.6.0] - 2026-11-18
### Added
- Data viewer, scan rectangle: a **Mean** chip in *Patterns* (between Sum and Maximum),
  the patterns in the rectangle averaged (`DetectorMode.MEAN`, scan plane only;
  `virtual_image` refuses it)
- Data viewer, *Open ▸ Open with flexible loader* is a flyout: **File…** (Ctrl+Shift+O;
  HDF5, MATLAB, NumPy, Zarr zip) and **Zarr folder…** (a folder picker); the start page's
  *Flexible loader* button opens the same flyout. `ptydy.io.zarr_store_root` /
  `store_path`
- Reciprocal space under the cursor: the data viewer's diffraction pattern (calibrated)
  and the FFT of its virtual image, and the inspector's object FFT, add |k| in Å⁻¹, the
  spacing d = 1/|k| in Å (`KSpace.d`) and the angle in mrad (θ = λ|k|; the other unit from the voltage / the run's beam energy)
  to the readout. `ptydy.core.units.KSpace`, `fft_kspace`, `electron_wavelength`;
  `ImagePane.kspace` (a second readout line on panes that have one, so the readout's
  fixed width still holds the [y, x] and the value)
- Calibration: the pattern centre, k = 0 (`Q_origin_row` / `Q_origin_col`;
  `Calibration.get_Q_origin` / `set_Q_origin` / `q_space`), the detector centre N // 2
  unless set; *Set centre from circle* in the dialog. `transform_calibration(cal, t,
  shape)` carries it through crops, bins, flips and transposes and resets it on a
  scan/detector swap (or without the shape)
- Inspector, object FFT: **Rings** α and 2α (the convergence semi-angle and twice it, at
  k = α/λ and 2α/λ from zero frequency), each toggled, off by default; the row shows
  only while the FFT is on screen
### Fixed
- Zarr stores saved as folders: picking the store's `zarr.json` / `.zgroup` / `.zarray`
  in a file dialog (the only way a file dialog can enter one) failed with *file signature
  not found*; it now opens the store, from its top folder (`open_datacube`,
  `open_source`, the viewer and the flexible loader). A store not named `.zarr` opens
  when dropped, opened or double-clicked in the files panel (was *No reader*). A store
  whose root is the array is named after the folder (was `name:/`)

## [0.5.4] - 2026-10-28
### Fixed
- fast-acbf dashboard and Live View, output frame *Scan* with upscale ≠ 1 and a scan
  rotation: the probe was drawn unrotated next to a rotated χ (fast-acbf's
  `get_probe(frame="scan", upscale > 1)` returned the detector-frame probe). Fixed in
  fast-acbf 0.9.1; ptydy now requires `fast-acbf>=0.9.1` (was `>=0.8`), and the test that
  pinned the bug as an expected failure is a regression test

## [0.5.3] - 2026-10-28
### Changed
- Inspector aberration fit: *Fit* and *Track* tabs under the shared Order / Mode /
  Aperture controls. *Track* (was a plot under the fit that could not be closed) fits
  when the tab opens and plots the **signed** Cartesian coefficients (was |C|, which
  hid a defocus crossing zero, e.g. C10 −130 → +140 Å) against iteration, one plot per
  radial order up to *Show order* (2 by default), fitted at max(Order, Show order) so
  they match the table; the shown iteration is marked
### Added
- Inspector aberration fit: *Show tilt & φ0* (display only, off by default) lists the
  tilt C01a / C01b and global phase φ0 the fit always removes, and adds them back to the
  saved probe (as saved) and χ: the saved Fourier phase of a probe off centre in its
  window is dense stripes, not χ's rings. `AberrationFit.tilt`, `.global_phase`,
  `.tilt_phase`, `.saved_phase(tilt)`, `.fitted_phase(tilt)`, `.rows(tilt)`
### Fixed
- Inspector aberration fit: the residual was labelled "saved − fitted" (tooltip, guide,
  `AberrationFit.residual` docstring) but the map is fitted χ − saved phase; the labels
  now say so (red: χ above the saved phase, blue: below). The map, σ, the Maréchal
  verdict and the ±π/4 share are unchanged (none depends on the sign)

## [0.5.2] - 2026-10-24
### Fixed
- fast-acbf dashboard (and Live View): the probe and χ were drawn on fast-acbf's raw
  detector grid, so with a flip or transpose set they looked mirrored or transposed
  against PtyRAD's probe for the same coefficients (e.g. the inspector's fit of a
  `flipT [1, 0, 1]` run typed into the aberration panel: χ off by up to π). They are now
  laid out on the output frame's own grid (PtyRAD's `meas_flipT`, mirrored about the
  k = 0 pixel): in the detector frame they are PtyRAD's probe and χ. The coefficients
  and the reconstruction were right and are unchanged; the shift arrows stay at the
  recorded pixels

## [0.5.1] - 2026-10-23
### Changed
- Inspector object tab: the phase offers *Depth mean* beside *Depth sum* (chips: sum,
  mean, slice, ortho); the amplitude opens at *Depth mean* instead of the product; each
  quantity keeps its own projection
- Inspector positions tab, which was unreadable on a 128 × 128 scan (16 384 dots and
  magnified displacement arrows): the positions as dots, thinned to every k-th row and
  column of the scan (at most *Max*, 1024 by default) so the pattern's shape reads,
  coloured by scan order, with PtyRAD's scan arrow (first to 10th position); a dot size
  and one toggle for both. The displacement arrows are gone (the RMS / largest / mean
  displacement stays in the footer). The reference positions are a toggle, off by
  default; beside them the positions take PtyRAD's colours (initial C0, optimised C1).
  Axes in px or Å. *Range* fixes the view to the reference positions ± 10 px (PtyRAD's
  scan-position figure) or the object canvas, the same for every iteration, so a drift
  or an affine distortion shows against a fixed frame. Draws in ~14 ms instead of ~53 ms.
  Notes: [notes/dev/result_inspector.md](https://github.com/chiahao3/ptydy/blob/main/notes/dev/result_inspector.md)

## [0.5.0] - 2026-10-23
### Changed
- Panes (data viewer, inspector, fast-acbf dashboard): the histogram stands beside each
  image, full height, on a numbered axis of the values drawn (labelled log₁₀ / √ value
  when that scaling is drawn), as in py4DGUI; the controls stay together under the image,
  a row each. At 1500 × 800 with the result pane open the virtual image is 202 px tall
  instead of 144. Notes: [notes/dev/health_check.md](https://github.com/chiahao3/ptydy/blob/main/notes/dev/health_check.md)
- Calibration: each space has an explicit `R_calibrated` / `Q_calibrated` flag, set with
  its pixel size or units, saved with exports, carried through binning and transforms. A
  pixel size of exactly 1 no longer means "uncalibrated" (a real 1 Å step counts); files
  without the flags are judged by their units, and 0.4.0 exports holding fast-acbf's
  placeholders (exactly 1 Å and 1 Å⁻¹) read as uncalibrated, with a note
- Log scaling clips six decades below the image's (or stack's) maximum instead of at 10⁻³,
  so images of small values are no longer flat
- EWPC of a non-square pattern is padded to a square (one step on both axes), as the FFT
- Inspector: a folder of runs is listed in the background (the panel says so; the newest
  run opens when the list is in, unless another was opened meanwhile), and a study laid
  out as case / version / run opens (runs are looked for four levels down, as listed)
- Flexible loader: the preview reads in the background
- Transform: "Replace" says whether the original can be brought back; recent lists drop
  files and runs that are gone

### Fixed
- Data viewer: a **segfault when switching datasets** (annulus detectors, result pane
  open; 2 runs in 3 of `tools/bench_viewer_tabs.py --part multi`): removed selector and
  crop-box ROIs were freed by the garbage collector mid-way through building new ones;
  they are now deleted when removed (`ptydy.gui.widgets.destroy_item`)
- fast-acbf: a run on an uncalibrated dataset no longer writes its placeholders (1 Å scan
  step, 1 Å⁻¹ detector pixel) into the dataset's calibration, which then showed Å scale
  bars on pixel data; such a reconstruction is shown in pixels
- fast-acbf and the export's PtyRAD hints read µm (RosettaSciIO's `um`) and pm lengths
  (fast-acbf took a µm scan step as Å); one table in `ptydy.core.units`
- fast-acbf: a run refused because a job is running no longer changes the settings
- Calibration dialog: units it does not list (e.g. `um`) are kept instead of becoming
  "pixels"; OK writes only the fields that changed (no rounding to 5 decimals); "not set"
  clears the voltage
- `.npz`: arrays chosen in the flexible loader open (they failed with `KeyError`); only
  the array opened is read (the others were decompressed too); a reader's in-memory array
  is not copied again (a 256 MB array: 0.72 → 0.23 s, peak memory 550 → 298 MB)
- Data viewer: each selection's image is computed once (a drag's release and a keyboard
  nudge computed it twice); scan rectangles are coalesced like the virtual image; a
  failed virtual image runs the request queued behind it; iCoM follows a new detector
  rotation; an empty pane draws nothing; failed TIFF / PNG exports are reported
- The FFT of a non-square image (result pane, object FFT) is padded to a square, so both
  axes have one k step (a 64 × 128 scan's FFT was stretched 2× along y)
- A drop of datasets and PtyRAD outputs together opens each in its app
- Without a dataset, Info and fast-acbf's tcBF / acBF / C10 are disabled
- Inspector: `classify` / `can_open` read no model file (40 runs: 360 ms → <1 ms);
  polling survives a run's files being deleted; the probe's focus search runs in the
  background (0.26 s and more on the GUI thread); 2D / 3D objects read as 4D when loaded
  lazily
- Rebuilt rows (the dashboard's aberration form, the flexible loader, ...) leave no old
  widgets on screen
- README status line: 0.4.0; `tools/check_release.py` checks it

## [0.4.0] - 2026-10-22
### Added
- Tests: fast-acbf ↔ PtyRAD aberration parity (`tests/fast_acbf_task/test_ptyrad_parity.py`):
  with fast-acbf's flips set to PtyRAD's `meas_flipT`, its detector-frame coefficients are
  PtyRAD's `probe_aberrations` as they are; checked on the χ (8 flips), on data simulated
  with PtyRAD's forward model (signs and azimuths of C12, C21, C23), and on a real
  dataset against a PtyRAD 2 aberration probe (`data`, `gpu`). Notes in
  `notes/acbf_ptyrad_parity.md`, including why tcBF misreads odd-order magnitudes
- Data viewer: **several datasets open at once**, one tab each (what tells them apart,
  path / shape / size / RAM or memory map in the tooltip; close, move, "+" to open
  more). Each dataset keeps its detector and scan point, images, zoom, display, result
  source and a task's images, so switching (a tab, Ctrl+Tab / Ctrl+Shift+Tab) recomputes
  nothing (~15–20 ms). Work that finishes after a switch goes to its own dataset.
  Dropping several datasets opens them all; a file open already is switched to
- Data viewer files panel (View ▸ Files, hidden until shown; remembered): a card per open
  dataset (thumbnail of its virtual image, the differing part of its name, size, RAM or
  memory-mapped, close) and a Folder browser of the dataset's folder listing the files
  ptydy reads (double-click opens; open ones in bold)
- fast-acbf: settings, results, history and the solver per dataset; switching datasets
  in the viewer brings them back without a rebuild. Solvers of datasets not on screen
  are kept within 25 % of the memory (at most 4; `PTYDY_ACBF_SOLVER_CACHE_GB`). A run
  that finishes after a switch goes to its dataset. The fast-acbf app shows the dataset
  on screen in the viewer
- Plugin host API: `datasets_changed`, `dataset_closed(datacube)`; `set_virtual_image`
  / `set_result_image` take `datacube=`; `signal_datacube_changed` also fires on a switch
- `tools/bench_viewer_tabs.py`; notes in `notes/dev/data_viewer_tabs.md`
- Data viewer: **Dataset ▸ Transform…** (Ctrl+T): crop, slice, sub-sample, bin, flip,
  transpose and reorder the axes of a dataset. Dashed boxes on the virtual-image (scan)
  and diffraction (detector) panes crop by dragging; dots mark the positions kept with a
  step or bin; ranges can be typed as Python slices (`10:100`, `::2`). The original stays
  open in its tab (the default; the result opens next to it) or the result replaces it.
  The calibration follows: pixel sizes with step × bin, and the detector orientation
  (`QR_rotation` / `QR_flip`) through flips and transposes (checked with CoM, iCoM and
  fast-acbf on real data). `ptydy.core.transform`; `tools/bench_transform.py`; notes in
  `notes/dev/data_viewer_transform.md`
- Data viewer: **Dataset ▸ Export** (Ctrl+E) saves the dataset on screen (e.g. after a
  transform) as HDF5: the data under `/dataset`, the calibration, reader notes and
  transforms under `/ptydy`, and the PtyRAD params the dataset determines
  (`/ptydy/ptyrad`: `meas_Npix`, scan shape and step, `meas_calibration`, kV,
  convergence angle). The button asks for the file; its arrow sets the shape (4D, or the
  scan flattened), compression (none, or gzip 1 / 4 / 9 with one pattern per chunk) and
  the dataset key, kept in the settings. ptydy reopens the file with its calibration
  (memory-mapped when uncompressed); PtyRAD 1.x and 2 build the same measurements from it
  as from the original EMPAD `.raw`. `ptydy.io.save_datacube`, `PtydyReader`;
  `tools/bench_export.py`; notes in `notes/dev/dataset_export.md`
- fast-acbf: its aberrations, orientation, maximum order and BF disk are saved with an
  exported dataset (`/ptydy/fast_acbf`; a switch in the Export menu), and a dataset
  opened from such a file starts from them
- Plugin host API: `add_export_metadata(name, label, provider)`
### Changed
- Data viewer ribbon: one *Dataset* group (Open, Close ▾ Close all, Info, Calibration,
  Transform, Export);
  *Close dataset* is *Close*
- Opening several files: every one opens (the older request was dropped before)
- The inspector's tabs, files panel and run labels are shared widgets
  (`gui/widgets/doc_tabs.py`, `gui/widgets/files_panel.py`, `gui/open_items.py`)
- Image panes draw Log and Sqrt on images with negative values (e.g. a
  background-subtracted diffraction pattern), clipping them at 0 / 0.001, instead of
  falling back to Linear; only the inspector's probe phase stays Linear only
- Inspector object tab: the amplitude's depth projection is *Depth mean* or *Depth
  product* (PtyRAD's `obja_zmean` / `obja_zprod`) instead of *Depth sum*; the phase
  keeps *Depth sum*, the complex shows *Depth product*
### Fixed
- Closing a dataset did not free it: finished workers kept their callbacks (and their
  arguments), and every fast-acbf run stayed alive with its data and solver
- A newly shown dataset's detector and scan point start in the middle of its images (they
  kept the previous dataset's position, off a smaller image)

## [0.3.0] - 2026-10-19
### Added
- Result inspector: **several runs open at once**. Opening a run adds it to the open
  runs; switching (Ctrl+Tab / Ctrl+Shift+Tab, or the run switcher) keeps the tab, every
  view's settings (quantity, mode, colour map, levels, scaling) and the zoom, and
  carries the iteration over (the latest stays the latest; else the same iteration, else
  the nearest saved one), so runs compare at a glance. Models come from the cache (no
  file is read twice); a run in the background pins no arrays; closing a run (Ctrl+W)
  drops its models; *Close ▸ Close all runs*. A live run left in the background picks up
  its new saves when it comes back. Dropping several outputs opens them all
- Run names show what tells the open runs apart (the `_` / `/` tokens they do not share)
- Inspector run tabs: a tab per open run under the ribbon (state dot, closable,
  movable, "+" to open more); the run header is one line
- Inspector files panel (View ▸ Files, hidden until shown; remembered): a card per open
  run (object thumbnail, the differing tokens, state, close) and, when a folder of runs
  is opened, its runs (the panel then shows itself; it replaces the Runs chip)
- CI: `tests.yml` (ruff + pytest, offscreen Qt) on pushes to main / dev, pull requests
  and before every PyPI upload; `tools/check_release.py` stops an upload whose tag does
  not match `__version__` or whose version is already on PyPI
### Changed
- Workflows use `actions/checkout@v7` and `actions/setup-python@v7` (Node 24)
### Fixed
- Inspector: a probe fit still running when the model changed (next iteration, another
  run) left the old model's fit next to the new probe; it is redone

## [0.2.0] - 2026-10-19
### Added
- **Result inspector** app for PtyRAD outputs (rail, after fast-acbf): model files of PtyRAD
  v1 and v2 (schema 2), read without PtyRAD; a run's output folder; a folder of runs
  (output folders, hypertune studies) with a runs panel. Drag and drop on the window or
  `ptydy <path>` routes PtyRAD outputs to it (datasets still open in the data viewer)
- Inspector dashboard: object phase, probe and its modes, the loss of every iteration
  (from the log, live), the run's facts; header with format, state (running / finished
  / no progress / failed), iteration / planned, loss, wall-clock time per iteration, time
  left
- Inspector tabs: object (phase / amplitude / complex, weighted or single mode, depth sum
  / slice / orthogonal sections, scanned area / full canvas, FFT, change since the
  previous save); probe (real / Fourier, amplitude / intensity / phase / complex, mode
  strip, propagation through z in orthogonal sections with the sample and the focus
  marked); positions (refinement arrows, RMS); figures (PtyRAD's saved PNGs following the
  iteration, or redrawn with PtyRAD's plotting functions); metadata (filterable tree,
  raw HDF5 listing, copy); log
- Probe aberration fit (χ to a mode, Krivanek coefficients with magnitude / angle, fitted
  χ and residual, copy as PtyRAD params, coefficients over all saved iterations; for v2
  aberration probes next to PtyRAD's own)
- Iteration bar: step / play through the saved iterations (models cached in memory,
  `PTYDY_CACHE_MB`), *Follow latest* while a job runs (the folder is polled)
- Inspector Params tab (the params file, or the params saved in the model), the whole log
  with line numbers and find, and the compute device (from the log) in the run facts
- `ptydy.recon` (no Qt): `open_model`, `ReconFolder`, `find_runs`, probe propagation,
  `fit_aberrations`, PtyRAD figures; `MainWindow.inspect(path)` for a job monitor
- `tools/inspector_smoke.py` (offscreen screenshots, playback, `--watch` a live job) and
  `tools/bench_inspector.py`
- Inspector feedback round 2: a slice slider (with the slice's depth) in the object's
  Slice and Ortho views and a z-plane slider in the probe propagation (opens at the
  focus); the sample (shaded, entrance / exit dashed) and the focus labelled on the
  sections, with a legend and a *Sample & focus* toggle; the aberration drawer always
  shows the saved probe's −arg ψ(k) next to the fitted χ or the residual (toggle), with
  colour bars, rad readouts, a fixed symmetric residual range (±π/4 default) and the
  residual RMS against the Maréchal limit
- `ImagePane`: colour bar beside the image, readout-only footer, display state
  (`display_state` / `apply_display`); `SliceSlider` widget
### Changed
- `OrthoView` moved to `ptydy.gui.widgets.ortho` (still importable from the fast-acbf
  dialogs)
- Image panes draw an image with negative values linearly and show Linear (Log / Sqrt
  greyed), and show Linear for wrapped colour maps and complex images: the buttons
  could show Sqrt over a phase drawn linearly
- Inspector object and probe views keep one display per kind of image (space, quantity,
  FFT, change), so switching quantities no longer carries a scaling or fixed levels
  from one to another

## [0.1.1] - 2026-10-04
### Added
- fast-acbf: in Depth 3D, each image pane's *Export* menu offers *TIFF stack* to save
  every slice of the reconstruction, probe or χ as one multi-page float32 TIFF. The
  pixel size, slice step and the C10 of each slice go in the metadata. The entry is
  greyed out in 2D
- fast-acbf: export file names say what was saved (`tcbf`, `acbf`, `probe_amp`,
  `probe_int`, `probe_cplx`, `chi`, plus `_stack` for a TIFF stack)
### Fixed
- Switching a pane to a complex image with a complex level stack (fast-acbf: Show ψ in
  3D with one B/C range for the stack) briefly took the levels of the previous real
  image from the stack cast to real (a `ComplexWarning`). A real image now keeps its
  own range, and `stack_levels` refuses a complex stack

## [0.1.0] - 2026-10-03
### Added
- Plugins can place an image in the virtual-image pane over the scan grid
  (`set_virtual_image(..., transform=, rect=)`) when its pixels are not the scan
  positions; the scan selector, cursor readout and scale bar follow
- External plugins (their own packages, registered under the `ptydy.plugins` entry
  points) can add their rail icon with `theme.register_icon`
### Fixed
- A calibration change replaced a task's image in the virtual-image pane with the scan
  pixel size, and the result pane's FFT of a task's image used the scan pixel size

## [0.0.4] - 2026-10-02
### Added
- Opening a file shows its name, size and a percentage bar on the start page, and the
  busy cursor, until the dataset appears
- fast-acbf: PyTorch and fast-acbf are imported in the background after start-up (and
  the CUDA context created once a dataset is open), so the first tcBF / acBF does not
  wait for them; `PTYDY_NO_PRELOAD=1` turns this off
- fast-acbf: the status bar's busy bar runs during every job
### Changed
- Start-up no longer imports matplotlib (pyqtgraph's histogram menu did): the window
  builds in ~0.15 s instead of ~0.55 s
- fast-acbf: changing the upscale factor, its method or the padding re-grids the cached
  solver instead of rebuilding it; accepting the configuration rebuilds the solver only
  when a setting it depends on changed
- Mean / maximum diffraction patterns and rectangle detectors are 3–7× faster and no
  longer make float64 copies of the data
- HDF5 / Zarr files are read into memory in whole chunks (up to ~2× faster for files
  chunked over several scan rows)
### Fixed
- Opening or closing a dataset froze the window for about a second (seconds on a slow
  machine) while PyTorch was imported, even when fast-acbf was never used
- fast-acbf: the BF-disk detection averaged the whole dataset on the GUI thread on the
  first run (a long freeze for large memory-mapped files); it now runs in the background
- fast-acbf: every run of a memory-mapped or integer dataset copied the whole dataset,
  even when the cached solver was reused
- fast-acbf: an old solver (and its copy of the dataset, on the GPU) stayed in memory
  after it was replaced, so two could coexist during a rebuild
- fast-acbf: after a dataset change during a run, the fast-acbf controls stayed disabled
- A rectangle over the whole scan made a float64 copy of the entire dataset
- Of two files opened in quick succession, whichever finished loading last was shown;
  now the newer one is

## [0.0.3] - 2026-09-30
### Added
- fast-acbf app: views of the probe (amplitude, intensity, complex), the aberration
  surface χ and the vBF image shifts (quiver) next to the reconstruction, chosen with a
  row of buttons like the data viewer's
- fast-acbf app: 3D depth mode: a stack of reconstructions and probes over C10 (slices
  and step), cached, with a slider and spin box and an orthogonal (xz / yz) view
- fast-acbf app: double-click a refinement-history row to go back to its aberrations and
  orientation; the history also lists runs started from the data viewer
- fast-acbf app: the pipeline panel on the left hides with the ribbon's *Pipeline* chip
  or Ctrl+B; the ribbon's *Controls* chip hides the controls under every view
- fast-acbf app: ∇χ view (gradient of the χ image as arrows); the shift arrows can be
  drawn in the output frame's axes or on the detector grid (orientation undone)
- fast-acbf app: arrows with heads and a controls row (length, width, most arrows)
- fast-acbf app: the ortho view has the pane controls (scaling, colour map, Auto,
  histogram), a scale bar and round handles to drag the point and the slice
- fast-acbf app: in 3D a pane's *B/C Range* row picks one brightness / contrast range
  for the stack (default) or one per slice
- fast-acbf app: in 3D χ, ∇χ and the shifts follow the slice (the depth stack returns
  them per C10); arrows keep one length scale for the stack
- fast-acbf app: the ortho view shows |ψ|, |ψ|² or complex ψ, as chosen
- Image panes: wrapped colour maps for phases, *Gray 2π* (the default for χ) and
  *Cyclic 2π* (value modulo 2π); Auto levels over a whole stack
  (`ImagePane.set_level_stack`), one magnitude range for a complex stack
### Changed
- fast-acbf app: the ribbon only goes back to the data viewer and toggles the pipeline
  panel and the controls; everything else is on the page. Mode and frame are button rows
- fast-acbf app: *Ortho View* sits next to the (shorter) slice slider and only shows in
  3D; the views keep one footer height and a fixed minimum width
- fast-acbf app: the refinement history is read-only
- Detector-frame reconstructions: the fill outside the rotated data no longer sets the
  display range
### Fixed
- fast-acbf app: the probe's scale bar used the scan step; it now uses the probe's own
  pixel, 1 / (N dk)
- Stack display ranges took the median of the per-slice ranges and clipped the
  slices with the most contrast; they now take the percentiles of all slices together
- fast-acbf app: tcBF / acBF lined up with the other rows' buttons
- Image panes: the footer no longer shrinks when the histogram is hidden (complex
  images), a long cursor value no longer widens the pane, and segment labels are never
  elided

## [0.0.2] - 2026-09-29
### Added
- Pipeline shell: an app rail on the left (one icon per pipeline app), a ribbon under the
  main menu that belongs to the app on screen, and a main menu with ptydy-wide options only
  (File, View ▸ Apps / Show ribbon / Theme, Help); Ctrl+1, Ctrl+2, … switch apps
- Data viewer app (4D-STEM browser replacing py4DGUI without py4DSTEM): blank start page
  with the drop hint, open buttons and recent files; diffraction and virtual-image panes,
  with the result pane (FFT, complex FFT, EWPC or a task's output) shown on demand
  (Ctrl+R) under the virtual image; close dataset (Ctrl+W)
- Controls next to each pane: info line, Fit / Copy / Export, statistics (mean, min, max,
  std) and the value under the cursor at [y, x], rows of buttons for the pane's choices
  (detector shape and response, scan selector and patterns, result source, scaling), the
  colour map, Auto with its percentile range, and a histogram with level handles;
  View ▸ Controls hides them. Diffraction defaults to square-root scaling; all panes to
  the gray colour map
- Virtual detectors: point, rectangle, circle and annulus with integrating, maximum,
  centre-of-mass (complex, X, Y) and iCoM responses; scan point or rectangle (sum or
  maximum) for the diffraction pattern; keyboard nudging (W A S D / I J K L, Shift for 5 px)
- Readers (`ptydy.io.open_datacube`): EMPAD / raw frames (memory-mapped, scan shape from the
  file name), py4DSTEM / emdfile HDF5 with its stored calibration, HDF5 / MATLAB v7.3 /
  Zarr / NumPy with an axis-mapping selection, RosettaSciIO formats (DigitalMicrograph,
  Medipix, blockfile); load into memory or memory-map, detector binning on load
- Flexible loader dialog (from py4D-browser-flexloader) for files with several or
  higher-dimensional arrays; raw-frames dialog for unknown layouts
- Calibration dialog: scan step or field of view, detector pixel directly or from a circle
  of known size, voltage, detector rotation and transpose
- Export of any pane as TIFF (raw values), PNG (as displayed, in its colour map) or to the
  clipboard
- Tests that pin the fast-acbf → PtyRAD probe contract (frame of coefficients and probe
  array for every flip / transpose combination)
- fast-acbf task: tcBF / acBF, orientation, defocus search, C10 and upscale in the data
  viewer's ribbon; a fast-acbf app on the rail with the dashboard (previews, aberrations,
  orientation, automated refinement and its history) and the configuration
- Task plugins through the `ptydy.plugins` entry points; they add ribbon groups and apps
- `tools/gui_smoke.py` for offscreen checks with screenshots

### Fixed
- fast-acbf dashboard showed the reconstruction and the probe transposed (a py4DGUI
  column-major `.T` left over); ptydy's GUI is now row-major everywhere

## [0.0.1] - 2026-09-29
### Added
- Initial placeholder release to register the `ptydy` package name. No functionality yet
