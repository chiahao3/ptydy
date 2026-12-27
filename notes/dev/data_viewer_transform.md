# Dataset transforms in the data viewer (session 10, 2026-10-21)

Branch `feat/viewer-transform` (from `dev` = session 9's `feat/viewer-tabs` head). The
user's request: a *Transform* button under *Dataset*, like the py4D-browser-transform
plugin; a memory copy offered so that it can be undone; slice, crop, sub-sample, flip,
transpose and permute, with interactive cropping (a draggable box, dots for sub-sampling)
if possible.

## What was built

- **`ptydy.core.transform`** (no Qt): `Transform` = per-axis `AxisCrop(start, stop, step,
  bin)`, `Flips(ud, lr, transpose)` for the scan and for the detector, and an axis
  `permutation`. `apply_to_array`, `apply` (a new `DataCube`), `transform_calibration`,
  `parse_slice` / `slice_text` (Python slice text), `describe`, `to_dict` / `from_dict`
  (each transform is appended to `metadata["transforms"]`; `notes` get a line).
- **Dialog** (`gui/dialogs/transform.py`, Dataset ▸ **Transform…**, Ctrl+T): non-modal,
  next to the panes. A row per axis (slice text ⇄ start / stop / step / bin, the resulting
  length), flips and transpose per space, the axis order, the result's shape / type / size
  and the calibration notes, and **The original: Keep it open (new tab, +size) / Replace
  it (frees size)**. `CropBox`: a dashed, pixel-snapped, bounded rectangle with eight
  handles on the virtual-image pane (scan) and the diffraction pane (detector), and dots
  at the output pixels' centres when there is a step or bin (≤ 20 000 dots).
- **Viewer**: `open_transform`, `apply_transform(t, keep_original)` (background worker,
  progress bar, asks first when the result needs > 80 % of the free memory),
  `_replace_dataset` (factored out of `_add_dataset`), `shutdown` closes the dialog;
  switching or closing the dataset closes it.
- **Fix found on the way** (pre-existing): `Selector.set_image_shape(reset=True)` was
  documented to recentre but kept the old centre, which lands off a smaller image (a point
  at [19, 24] on a 23 × 23 detector after a crop).

## Decisions (and the evidence)

1. **One fixed order, everything in the dataset's current axes**: crop / step / bin →
   flips + transpose per space → axis permutation. The dialog, the boxes and the dots all
   refer to the data as shown; the permutation (meant for data loaded with the axes in the
   wrong order) comes last so it never changes what the other controls mean.
   py4D-browser-transform applies flips and permutations as separate stateful dialogs
   whose order matters ("reversing them manually requires applying the opposite
   operations in the opposite order"); one transform with one order avoids that.
2. **The memory copy is the original's tab.** With several datasets open (session 9),
   "keep a copy to go back to" = keep the original open next to the result. The choice is
   in the dialog with the memory it costs, default *Keep*. Switching between the two is
   the usual 13–20 ms (nothing recomputed), and they can be compared side by side.
   *Replace* gives the result the original's tab but **a key of its own**, so opening the
   file again reads it afresh (the way back) instead of switching to the transformed tab.
   No separate checkpoint store (py4D's RAM checkpoints): it would duplicate what tabs do.
3. **The result is always a new, C-contiguous, in-memory array.** Views would be free to
   make but every later virtual image pays for them: a circle detector on the
   py4D-plugin-style result takes 0.32–0.44 s (flipped / transposed view) against 0.02 s
   on the contiguous copy (`tools/bench_transform.py`), and a view would keep the whole
   original alive after *Replace*. The copy is made in blocks along the result's first
   axis from the view, so no full intermediate exists (0 MB temporary memory; the plugin's
   copy-then-slice needs +1.07 GB on 1 GB).
4. **Tiled copy for far strides.** When the result's last axis steps > 4 KiB through the
   source (scan and detector swapped), rows stride through all of it: 7.7 s on a 128⁴
   float32 dataset. Tiles of 32 (axes near in memory) × 16 (far) take 2.0 s; tried 4 – 64
   and mixed shapes (best of 10 shapes; cubes of 16 2.3 s; any tile slower than rows for
   the other cases, so rows stay the default).
5. **Binning by strided-slice addition**: 0.33 s vs 1.47 s (reshape-sum) for 2 × 2 on the
   detector, one block of temporary memory; binned integers widen to ≥ 32 bits (uint16
   60000 × 16 does not overflow).
6. **Calibration.** Pixel sizes × `step × bin` when both axes of a space change by the same
   factor; otherwise left as they were, with a note (ptydy has one pixel size per space).
   A scan ↔ detector swap swaps the two calibrations; a permutation that mixes scan and
   detector axes leaves the calibration and says so. **Orientation**: `QR_rotation` /
   `QR_flip` are carried exactly: with ptydy's convention `v_scan = R(θ)·F·v_det`
   (`detectors.rotate_com`), a transform with scan map `S` and detector map `D` gives
   `M' = S·M·D⁻¹`, decomposed back into `(θ', flip')`. Checked three ways:
   - CoM measured on the transformed data and rotated with the new calibration equals the
     original's field carried to the new grid, for 8 scan × 4 detector flip sets × 3
     starting orientations (96 cases, `atol 1e-9`);
   - iCoM of a transformed synthetic disk dataset recovers the transformed phase
     (corr > 0.95; < 0.5 with the old calibration);
   - **fast-acbf on real data** (tBL-WSe2, `fast-acbf/data/Figure 4`, flipud = True):
     tcBF / acBF of the transformed dataset, with the orientation fast-acbf reads from the
     updated calibration (its own py4D QR decomposition), against the original's
     reconstruction carried through the same scan flips:

     | transform | flags fast-acbf reads | tcBF corr | acBF corr | acBF corr, calibration not updated |
     |---|---|---|---|---|
     | det flip ↕ | flipud F, fliplr F, transpose F | 0.9701 | 0.9641 | 0.5460 |
     | det flip ↔ | T, T, F | 0.9704 | 0.9650 | 0.2925 |
     | det transpose | F, T, T | 1.0000 | 1.0000 | 0.5433 |
     | det ↕ + transpose | F, F, T | 0.9701 | 0.9641 | 0.2137 |
     | scan flip ↔ | T, T, F | 1.0000 | 1.0000 | 0.3011 |
     | scan transpose | T, F, T | 1.0000 | 1.0000 | 0.3851 |
     | scan ↕ + det ↔ | F, T, F | 0.9704 | 0.9650 | −0.2807 |
     | det transpose via axis order | F, T, T | 1.0000 | 1.0000 | 0.5433 |

     The 0.97 of the detector flips is fast-acbf's grid, not the calibration: flipping
     about (N − 1)/2 (what an array flip is) moves k = 0 by one pixel on fast-acbf's
     N/2-centred grid. Flipping then rolling by +1 (a mirror about N/2) gives 1.0000 / 1.0000
     (roll −1: 0.88). See open question 1.

   The canonical form has only one reflection (the transpose), so a detector ↔ flip of a
   dataset with rotation 0 reads as "90°, transposed" in Info: correct, but not how a user
   would say it (open question 2).

## Benchmarks

1.07 GB EMPAD dataset (`scan_x128_y128.raw`, 128⁴ float32), copied to local NVMe
(`~/scratch/ptydy_transform`), best of 3; *temp.* = peak resident memory during the call
minus the result; *VI* = a circle virtual image on the result.

| case | ptydy | numpy `ascontiguousarray` | py4D-plugin style | temp. (ptydy / plugin) | VI (ptydy / plugin) |
|---|---|---|---|---|---|
| flip det ↔ + transpose scan | 0.29 s | 0.29 s | 0.43 s | 0 / 1065 MB | 0.022 / 0.317 s |
| crop centre half (all axes) | 0.018 s | 0.016 s | 0.23 s | 0 / 1065 MB | 0.001 / 0.004 s |
| sub-sample scan ::2 | 0.052 s | 0.052 s | 0.27 s | 0 / 1067 MB | 0.005 / 0.005 s |
| bin detector 2 | 0.33 s | 1.45 s | 1.39 s | 17 / 1870 MB | 0.005 / 0.005 s |
| transpose detector | 0.32 s | 0.32 s | 0.43 s (a view) | 0 / 1072 MB | 0.019 / 0.440 s |
| swap scan/detector | 2.0 s | 7.7 s | 0.44 s (a view) | 0 / 1072 MB | 0.031 / 0.042 s |
| everything (crop, step, bin, flips, order) | 0.056 s | 0.22 s | 0.36 s | 0 / 1167 MB | 0.001 / 0.008 s |

Memory-mapped source: the same within noise (swap 0.56 s: the page cache was warm).
Results identical (binned float32: max rel. diff 1e-7, summation order). In the GUI,
*Apply* of the "everything"-like crop on the same dataset: 0.06 s to the new tab.

Existing paths (dev vs this branch, same script, median of 3, two rounds): open 0.36 –
0.43 s vs 0.35 – 0.36 s, circle virtual image 0.04 – 0.07 s vs 0.04 – 0.07 s, tab switch
14 ms vs 13 ms: no regression.

## Compatibility matrix

| feature × setting | works / unsupported / untested | why |
|---|---|---|
| in-memory dataset | works | tests, bench |
| memory-mapped dataset | works | read only where needed; result in memory; *Replace* text says the file is the way back |
| integer data + bin | works | widened to ≥ 32 bits |
| several datasets / tabs | works | result = a tab; dialog follows the dataset on screen and closes on a switch |
| *Replace* frees the original | works | test (weakref) |
| *Keep*, then close the original | works | test (weakref) |
| reopen a file after *Replace* | works | opens it afresh (own key) |
| fast-acbf on a transformed tab | works | plugin run in the GUI (tcBF + acBF on the result and on the original); orientation verified (table above) |
| CoM / iCoM on a transformed tab | works | orientation carried; 96-case test + iCoM test |
| Calibration dialog after a transform | works | edits the new dataset's own copy |
| a task image in the virtual-image pane | works, no scan box | the pane is not the scan grid; ranges still typed |
| uneven step / bin between rows and columns | works, calibration kept | one pixel size per space; a note says so |
| permutation mixing scan and detector axes | works, calibration kept | no meaningful mapping; a note says so |
| undo after *Replace* of an in-memory dataset with no file | unsupported | the dialog says "no way back but reopening the file" |
| saving the transformed dataset to disk | unsupported | ptydy has no datacube export yet (open question 3) |
| detector origin / centre calibration | n/a | ptydy's calibration has none (py4D's plugin shifted qx0/qy0) |
| very large results (> free memory) | untested beyond the question | asks before starting when > 80 % of the free memory |
| real interactive dragging feel | untested | offscreen only; human checklist |

## Open questions

1. **fast-acbf and detector flips**: a detector flip moves the beam centre by one pixel on
   fast-acbf's N/2-centred grid (acBF corr 0.964 vs 1.000 with a +1 roll). That would be
   the same for data recorded flipped. Offer "flip about N/2" (roll after flip) as an
   option, fix it in fast-acbf (use the measured BF-disk centre), or leave it?
2. **How Info shows the orientation**: after a ↔ flip, "90.0°, transposed" is the canonical
   form and right, but reads oddly. Show the D4 decomposition (flips + residual angle) as
   fast-acbf's dashboard does?
3. **Datacube export** (py4D's *File ▸ Export Datacube*) is not in ptydy yet: a transformed
   dataset lives only in memory. Add *Dataset ▸ Save…* (HDF5 / emdfile, NumPy)?
4. Should the transform also be offered on load (the flexible loader already does
   axis roles and a fixed index; "Bin detector on load" exists)?
