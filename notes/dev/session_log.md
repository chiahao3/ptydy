# Session log

What was done in each session, oldest first, moved here from [PLAN.md](../../PLAN.md) on
2026-12-27 so that the plan only looks forward. Append new sessions at the end of the first
part.

Entries are kept as written. A § or # number means PLAN.md as it was at that time, and "not
merged" was the state at the end of that session (the history at the end says what followed).

## Sessions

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
[notes/dev/result_inspector.md](result_inspector.md). Tests 395 → 497. Not merged.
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
[notes/dev/result_inspector.md](result_inspector.md). Tests 528 → 551 (base), +7 – 8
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
questions: [notes/dev/data_viewer_tabs.md](data_viewer_tabs.md). Not merged.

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
[notes/dev/data_viewer_transform.md](data_viewer_transform.md). Not merged.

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
benchmarks, matrix, open questions: [notes/dev/dataset_export.md](dataset_export.md).
Then, at the user's request, the **fast-acbf ↔ PtyRAD aberration parity** (local branch
`test/acbf-ptyrad-parity`, applied on `dev`): fast-acbf's detector-frame coefficients with
flags = `meas_flipT` are PtyRAD's `probe_aberrations` as they are, checked on the χ (8
flips), on PtyRAD-simulated data and on FeReO4 against the PtyRAD 2 aberration probe (azimuths
within 5–12°; every other flip ≥ 86° off). The earlier fast-acbf values that made PtyRAD's
probe absorb the lattice were a second optimum (start C10 ≥ 323 Å), not another frame.
tcBF misreads odd-order magnitudes (a shift-and-sum model is exact only for quadratic χ);
acBF refinement recovers them much better. Mutation runs show the test catches k → −k, a
wrong flip order and a shift-model-only parity bug.
[notes/acbf_ptyrad_parity.md](../acbf_ptyrad_parity.md). Released as **v0.4.0**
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
[notes/dev/health_check.md](health_check.md). Released as **v0.5.0** (`dev` and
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
[notes/dev/result_inspector.md](result_inspector.md) (decisions 14 – 16, the session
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
and tests. PLAN, the notes' open questions, RELEASING and the benchmark tools stay. PLAN now looks
forward only: this log and the release history moved here, finished items went, and the
PtyRAD param builder app is the first next action. The git
history is kept, so the old files stay readable in it.

**Release 0.7.0 (2026-12-27).** The PtyRAD 2.0.0.dev13 reader (PR 1) and the repository
cleanup (PR 2), both squash merged into `dev`; `main` fast-forwarded to `dev`, tag `v0.7.0`,
GitHub release → PyPI.

**Inspector response speed (2026-12-29, PR 4, from `dev` = v0.7.0).** Reads: the phase first,
the newest request wins, no h5py lock for large arrays. Projections kept with the model, the
complex product from its parts, faster percentiles, tabs built when shown. Images checked
against v0.7.0. Notes and timings: result_inspector.md, *Response speed*.

**Probe Propagate (2026-12-29, PR 5, from `dev`).** One background pass over the planes, the
focus taken from them (L4, refined), no focus search. The first version's narrow range took a
weaker focus on a real probe; found by comparing 6 real runs with the old code.

**Release 0.7.1 (2026-12-29).** PR 4 and PR 5, both squash merged into `dev`; `main`
fast-forwarded to `dev`, tag `v0.7.1`, GitHub release → PyPI.

**phaser state files (2026-12-30, from `dev` = v0.7.1).** The inspector reads phaser's
`iter*.h5` (`recon/phaser.py`), checked against phaser's own code and small runs made with it.
Notes: result_inspector.md, decision 19.

**Release 0.7.2 (2026-12-29).** PR 7 (phaser state files), squash merged into `dev`; `main`
fast-forwarded to `dev`, tag `v0.7.2`, GitHub release → PyPI.

**Public-release PRs (2026-12-30).** Merged in this order: 12 (thumbnails, timing-dependent
tests), 13 (`ptydy_plugins` namespace; "app" and "plugin"), 14 (default and optional
dependencies), 15 (residual map range), 16 (README GIF, `tools/record_gif.py`), 11 (docs site), 17 (docs page on plugins).
CI does not build the docs: run the `sphinx-build -W` of docs/README.md when `docs/`,
`notes/INSTRUCTION.md` or `CHANGELOG.md` change.

**Release 0.7.3 (2026-12-30).** PRs 11 to 17; `main` fast-forwarded to `dev`, tag `v0.7.3`,
GitHub release → PyPI. The `docs` branch (Read the Docs) starts at this release.

## Release, branch and test history (up to v0.6.0)

These were the *version*, *branches* and *tests* rows of PLAN §1.

### Versions

**`0.6.0`** (tag `v0.6.0`: *Patterns* Mean, Zarr folders and the flexible loader's flyout, |k| / d / mrad under the cursor with a calibrated pattern centre, α / 2α rings on the object FFT; `main`, `dev` and the tag pushed; GitHub release → PyPI). `0.5.4` = tag `v0.5.4` ( requires fast-acbf ≥ 0.9.1, which fixed the upscaled scan-frame probe; the strict xfail that pinned it is a regression test; `main`, `dev` and the tag pushed; GitHub release → PyPI). `0.5.3` = tag `v0.5.3`, the inspector's aberration fit in Fit / Track tabs — signed Cartesian coefficients per radial order over the iterations, a display-only *Show tilt & φ0*, the residual labelled fitted − saved as drawn, GitHub release → PyPI. `0.5.2` = tag `v0.5.2`, the fast-acbf dashboard's probe and χ laid out on the output frame's grid, so in the detector frame they are PtyRAD's arrays, GitHub release → PyPI. `0.5.1` = tag `v0.5.1`, the inspector's positions tab made readable — the scan pattern thinned, PtyRAD's scan arrow and colours, the reference on demand, px / Å axes, one view range over the iterations — and the phase depth mean, GitHub release → PyPI. `0.5.0` = tag `v0.5.0`, the health check — a dataset-switch segfault, explicit calibration flags, fast-acbf no longer writing placeholder calibration, square FFT / EWPC, background listing of run folders, faster `.npz` and folder checks — and the histogram beside each image, GitHub release → PyPI. `0.4.0` = tag `v0.4.0`, several datasets open in the viewer, dataset transforms, dataset export, the fast-acbf ↔ PtyRAD parity test, GitHub release → PyPI. `0.3.0` = tag `v0.3.0`, several runs open in the inspector, GitHub release → PyPI. `0.2.0` = tag `v0.2.0`, the result inspector, GitHub release → PyPI. `0.1.1` = tag `v0.1.1`, pushed, not released. `0.1.0` = tag `v0.1.0`, pushed, not released. `0.0.4` = tag `v0.0.4`, local only (its commits are on `main` / `dev`). `0.0.3` = tag `v0.0.3`, GitHub release → PyPI. `0.0.2` was only tagged locally, never published; `0.0.1` on PyPI is an empty placeholder (name reservation)

### Branches

`main` = releases; `dev` = integration; `feat/viewer` = session 1; `feat/pipeline-shell` = session 2 (= `v0.0.2`); `feat/acbf-dashboard` = session 3 (fast-acbf dashboard) and `feat/acbf-dashboard-feedback` = the user's two feedback rounds on it. At the end of session 3, `main`, `dev` and `feat/acbf-dashboard` were fast-forwarded to the `v0.0.3` commit and `main`, `dev` and the tag pushed. `perf/load-and-bfsolver` = session 4 (performance), from `feat/acbf-dashboard-feedback`; at its end `main` and `dev` were fast-forwarded to the `v0.0.4` commit (local only). `feat/scan-placement` = session 5 (task images over the scan grid, icons for external plugins), from `dev` (= v0.0.4); `main` and `dev` were then fast-forwarded to it and to the `v0.1.0` release commit, and pushed with the tag. Session 6 (3D stack export) was committed on `dev` directly; `main` and `dev` fast-forwarded to the `v0.1.1` commit and pushed with the tag. **`feat/result-inspector`** = session 7 (result inspector, from `dev` = v0.1.1) and its two feedback rounds; `main` and `dev` fast-forwarded to it and to the `v0.2.0` release commit, and pushed with the tag. **`feat/inspector-multirun`** = session 8 core (from `dev`), with three switcher designs branched from it (`-dropdown`, `-tabs`, `-explorer`; kept for reference, not merged); the chosen **`feat/inspector-multirun-tabs-explorer`** (tabs + files panel hidden by default) was fast-forwarded into `dev` and `main` as `v0.3.0`. **`feat/viewer-tabs`** = session 9 (from `dev` = v0.3.0): several datasets open in the data viewer (tabs, files panel), fast-acbf per dataset, the leak fixes; not merged. **`feat/viewer-transform`** = session 10 (from `dev` = session 9's head): Dataset ▸ Transform; not merged. **`feat/dataset-export`** = session 11 (from `fix/display-negatives-depth-mean`, c074da2): Dataset ▸ Export. At the end of session 11 `dev` and `main` were fast-forwarded to it (sessions 9, 10 and the fixes come with it), the parity test (developed on the local branch `test/acbf-ptyrad-parity`, kept local) was applied on `dev` with the `v0.4.0` release commit, `main` fast-forwarded to `dev`, and `main`, `dev` and the tag pushed. **`cleanup/health-check`** = session 12 (from `dev` = v0.4.0): the review and the user's round-2 answers; **`design/side-histogram`** (from it): the histogram beside each image. `dev` and `main` were fast-forwarded to the `v0.5.0` release commit on top of it and pushed with the tag. **`feat/inspector-positions-scatter`** = session 13 (from `dev` = v0.5.0): the object tab's phase depth mean and the positions tab; `dev` and `main` fast-forwarded to the `v0.5.1` release commit on top of it and pushed with the tag. The fast-acbf probe / χ frame fix was committed on `dev` directly; `main` and `dev` fast-forwarded to the `v0.5.2` release commit and pushed with the tag. **`aberration-fit-display`** (from `dev` = db5c289): the aberration panel rework; `main` and `dev` fast-forwarded to the `v0.5.3` release commit on top of it and pushed with the tag. **`fix/fast-acbf-scan-probe-xfail`** (from `dev` = v0.5.3): the fast-acbf ≥ 0.9.1 requirement; `main` and `dev` fast-forwarded to the `v0.5.4` release commit on top of it and pushed with the tag. **`feat/viewer-mean-zarr-kspace`** (from `dev` = v0.5.4): the four viewer / inspector requests and d = 1/|k|; `main` and `dev` fast-forwarded to the `v0.6.0` release commit on top of it and pushed with the tag

### Tests

950 at v0.6.0 (941 pass, 9 skipped here; +33: Mean patterns, Zarr folders, the k readout and pattern centre, the α rings), v0.5.4: 917 (915 pass, 2 skipped) in ~220 s with the GPU (v0.5.4: the strict xfail `test_dashboard_upscaled_scan_frame_probe_is_the_scan_coefficients` is a plain regression test, fast-acbf 0.9.1 having fixed it; v0.5.3: +9 for the aberration Fit / Track tabs, the tilt / φ0 display and the residual sign; v0.5.2: +26 for the probe and χ on the output frame's grid, `tests/fast_acbf_task/test_probe_frame.py`; session 13: +4 for the positions tab and the phase depth mean; session 12: +54 for the health check and the layout; the two real-run tests now follow the models saved in `~/scratch`, which were pruned; session 11: +40 for the export, its reader, the menu and fast-acbf's metadata, +15 for the fast-acbf ↔ PtyRAD parity, one of them reading the 3.5 GB FeReO4 file in ~40 s; session 10: +153 for the transforms, 96 of them orientation cases; session 9: +40 for several datasets, the files panel, fast-acbf per dataset and the leaks; session 8: +42 for several runs open and the tabs / files panel; session 7: +102 for `ptydy.recon` and the inspector, +15 in the feedback rounds; before: 395 + 2 in 31 s). Real PtyRAD outputs for the inspector's data tests are read from `~/scratch` (`ptydy_inspector/runs/v1_tBL_small`, `ptyrad_plotting`, `ptyrad_validate`, `ptyrad_reps`); each skips if absent. Real-data tests (`-m data`) read `../phaser/sample_data`, `../emdfile/C60_120kV.hdf5`, `../ptyrad/data/PSO` and `../fast-acbf/data/Figure 4`; each skips if its file is absent. `-m gpu` needs CUDA
