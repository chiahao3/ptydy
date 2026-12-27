# Health check (session 12, 2026-10-22 / 23)

A review of ptydy 0.4.0 for architecture, bugs, layout and performance, done test-first on
`cleanup/health-check` (29 commits on `v0.4.0`), then a layout redesign on
`design/side-histogram` (from it). Released as **v0.5.0**. Each fix is its own commit with
a test that failed before it.

Tests: 824 (821 pass, 2 fail on pruned `~/scratch` data, 1 skipped) → 878 (877 pass,
1 skipped).

## Findings and fixes

### Crash

- **Segfault when switching datasets** (annulus detectors, result pane open): 2 of 3 runs
  of `tools/bench_viewer_tabs.py --part multi` on 0.4.0. Switching rebuilds the detector's
  pyqtgraph ROIs; the old ones, their handles and the handles' context menus (each
  `Handle` builds an unparented `QMenu` bound to itself) form reference cycles that
  Python's cyclic GC frees at some later allocation, and Qt's destructor then calls the
  Python `itemChange` of a half-collected wrapper. With the GC threshold at 100 or the
  default 700 a repro crashed every time; with the GC off, never; `gc.DEBUG_SAVEALL` showed
  the garbage was exactly those ROIs. Fix: `ptydy.gui.widgets.destroy_item` deletes a
  removed item and its menu at once (`shiboken6.delete`); the selectors and the transform
  dialog's crop boxes use it. After: repro 6 / 6, benchmark 3 / 3.

### Calibration and physics

- **fast-acbf made up a calibration.** A tcBF run on an uncalibrated dataset synced its
  placeholders (1 Å scan step, 1 Å⁻¹ detector pixel) back into the dataset: units went from
  pixels to `A` / `A^-1`, so Info, Calibration and every later virtual image showed Å scale
  bars on pixel data (confirmed on tBL_WSe2 on CUDA). The sync now leaves an uncalibrated
  axis alone; the reconstruction is shown in pixels until the scan step has length units.
- **"Size exactly 1.0 means uncalibrated"** (ptydy and fast-acbf) made a real 1.0 Å step or
  1 mrad pixel uncalibrated. `Calibration` now keeps explicit `R_calibrated` /
  `Q_calibrated` flags: set with a pixel size or units (length units: calibrated; pixels:
  not), saved with exports, carried through binning and transforms (a swap swaps them).
  Files without them are judged by their units; a 0.4.0 export holding fast-acbf's exact
  1 Å / 1 Å⁻¹ placeholders reads as uncalibrated, with a reader note. fast-acbf reads the
  flags (its py4D-style fallback keeps the old rule).
- **Units:** fast-acbf read a µm or pm scan step (RosettaSciIO writes µm as `um`) as Å;
  the exporter's PtyRAD hints dropped it. One table, `ptydy.core.units`.
- **Calibration dialog:** units it does not list showed as "pixels" and OK wrote that; OK
  rewrote every field, rounding sizes to 5 decimals. It now writes only what was edited.
- **FFT of a non-square image** (result pane, object FFT) was drawn with square pixels
  though its k steps are 1/(Ny dx) and 1/(Nx dx): a 64 × 128 scan's FFT was stretched 2×
  along y. The Hann-windowed image is zero-padded to a square of its longer side. **EWPC**
  likewise, padded with the mean of the log pattern (no window, so zeros would add an
  edge). Checked with plane waves along x and y.
- **Log scaling** clipped at an absolute 10⁻³ (images of small values drew flat); it now
  clips six decades below the maximum, one floor per stack.
- **iCoM** did not follow a new detector rotation until the detector moved.

### Correctness and robustness

- `.npz`: arrays picked in the flexible loader never opened (`KeyError: '/a'`).
- A failed virtual image dropped the request queued behind it.
- A drop of datasets and PtyRAD outputs together: the first path decided for all.
- Inspector polling raised `FileNotFoundError` once a run's files were deleted.
- A 2D / 3D object read as 4D only when loaded eagerly.
- fast-acbf: a run refused because a job was running had already changed the settings
  (six partial copies of the checks → `_can_run()`).
- `ImagePane.set_image(None)` left the old image drawn; failed TIFF / PNG exports were
  silent; rebuilt rows left old widgets drawn (`clear_layout`, five copies); Info and
  fast-acbf's run controls were live without a dataset; Transform's *Replace* promised
  "reopen the file" for data no file holds; recent lists kept deleted paths; the README
  said 0.3.0 in 0.4.0 (`tools/check_release.py` now checks it).

### Performance

| path | 0.4.0 | 0.5.0 |
|------|-------|-------|
| `classify` a 40-run study (every drop, every inspector open) | 358 ms, 40 model reads | <1 ms, 0 reads |
| open a 256 MB array from a two-array `.npz` | 0.72 s, 550 MB peak | 0.23 s, 298 MB peak |
| 5 point nudges, 1 GB memory-mapped EMPAD | 10 virtual images | 5 |
| probe auto z range, PSO 4 × 256² | 852 ms on the GUI thread | in the worker |
| open `PSO/runs` (22 runs, cluster mount) | refused (`classify` looked 2 levels deep) | window held 9 ms, newest run after 2.7 s |
| flexible-loader preview (compressed HDF5) | GUI thread | worker |

Regression check (worktrees of both on the local NVMe disk, alternating, warm): start-up,
open, annulus image, tcBF and C10 steps (`bench_viewer_tabs --part single`), switching and
memory (`--part multi`), model reads, folders and fit accuracy (`bench_inspector`), and
`bench_multirun` all equal within noise. Imports: median 0.526 s vs 0.527 s over 10 runs
(a first pass from the network-mounted repo showed a false 0.1 s regression).

**Tried and rejected:** cropping circle / annulus detectors to the mask's bounding box.
On 1 GB in RAM the BF circle went 19 → 10 ms but a wide ADF annulus 18 → 209 ms (the crop
copies a non-contiguous block; the full product is one BLAS call). `virtual_image` is
unchanged.

**Correction to the first report:** the "10.8 s for 62 runs" freeze came from
`bench_inspector` scanning `~/scratch/ptyrad_validate` six levels deep; the inspector
never opened that folder. The realistic case is `PSO/runs` above (2.4 s of listing).

## Layout: the histogram beside the image

The user's choice after two attempts (design branch history: `a73b2ab` moved the display
controls under the histogram and let footer controls wrap; `86f4604` kept only the
histogram's move). As in py4DGUI, each image has its histogram beside it, full height, on
a numbered axis (labelled log₁₀ / √ value when that scaling is drawn); the controls stay
together at the bottom, a row each, the display row last, and never wrap. *Controls*
hides the footer; the histogram stays. Panes with a colour bar (the χ maps) have no
histogram column.

| viewer at 1500 × 800, tBL_WSe2 | 0.4.0 | 0.5.0 |
|---|---|---|
| diffraction image | 472 px | 504 px |
| virtual image | 472 px | 504 px |
| virtual image, result pane open | 144 px | 202 px |
| result image | 143 px | 178 px |

The histogram column takes 116 px of a pane's width.

## Compatibility

| change | uncalibrated | calibrated | memory-mapped | task image on screen | several datasets |
|---|---|---|---|---|---|
| calibration sync | stays uncalibrated | works | works | n/a | per dataset |
| results in pixels until the scan is calibrated | pixels, no bar | Å | works | works | background tab too |
| skip repeated image requests | works | rotation in the key | works | a click recomputes | key reset on switch |
| square FFT / EWPC | pixels⁻¹ | Å⁻¹ | works | the image's own pixel | works |
| explicit calibration flags | pixels: off | 1.0 Å counts | works | n/a | per dataset |
| lazy `.npz` | works | works | npz never mapped | n/a | works |
| `destroy_item` | works | works | works | works | 3 / 3 runs |

Untested: `.npz` headers in numpy's format 3.0 (written only for UTF-8 field names) are
read as 2.0; Live View (unreachable in ptydy, kept for the microscope).

## Still open

- Small panes' header buttons (the χ maps) elide at ~210 px; an icon-only header for
  narrow panes would fix it.
- A 0.4.0 export with a genuine 1 Å step *and* a genuine 1 Å⁻¹ pixel would read as
  uncalibrated (the one guess left; physically implausible).
- Closing ptydy while a background job runs prints "Signal source has been deleted".

## Upstream

- fast-acbf: no bug found in the paths ptydy uses (same C10 as 0.4.0 on CUDA; parity tests
  pass); its source was not audited.
- PtyRAD: the v2 rewrite still writes `ptyrad_version = "1.0.0"`; ptydy tells the layouts
  apart by content.
- pyqtgraph 0.14 / PySide6 6.11: ROI `Handle` menus make GC-unsafe cycles (worked around).
