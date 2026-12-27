# Dataset export (session 11, 2026-10-22)

Branch `feat/dataset-export` (from `fix/display-negatives-depth-mean`, c074da2). The
user's request: an **Export** button in the data viewer's *Dataset* group that, like
*Open*, asks for the target file on click, with a chevron menu for the options (dataset
key, compression level, 3D or 4D, ...). HDF5 by default, the data under `/dataset`;
keep the calibration and fast-acbf's aberrations and orientation, so the file is
PtyRAD-ready and reopens in ptydy with its calibration and metadata. A layout of ptydy's
own that can grow, without over-engineering; 4D by default.

## What was built

- **`ptydy.io.writers`** (no Qt): `ExportOptions(key, flatten_scan, compression)`,
  `save_datacube(datacube, path, options, extra=, progress=)`, `ptyrad_hints`,
  `read_tree`. Copies whole scan rows, 64 MB at a time (a memory map is read once, never
  loaded whole), into a `<name>.part` file that is renamed when complete (a failed export
  leaves an existing file as it was).
- **`PtydyReader`** (`io/formats.py`, registered before the emdfile and generic HDF5
  readers; claims a file only when its root has `ptydy_format = "ptydy-dataset"`):
  memory-maps uncompressed data (4D, or 3D reshaped to 4D), reads compressed data by scan
  rows, restores the calibration, the reader notes (after a header line: what it was
  exported from, when, by which ptydy) and the reader metadata (e.g. `transforms`), and
  puts the `/ptydy` groups in `metadata["export"]`. Binning on load scales the detector
  pixel. The flexible loader still reads the file as any HDF5.
- **Viewer** (`Dataset ▸ Export`, Ctrl+E): a split button. Click: a save dialog (start
  name `export_stem`: `scan_x128_y128.raw · T2` → `scan_x128_y128_T2.hdf5`, `run.h5:/data/dp`
  → `run_dp.hdf5`; folder: the last export's, else the dataset's) then
  `export_dataset(path)` in a worker with the progress bar. The arrow: *Export…*,
  *Shape* (4D / 3D), *Compression* (none / gzip 1 / 4 / 9), *Dataset key: /dataset…* (an
  input dialog; validated) and one *Include …* switch per task; all kept in QSettings
  (`export/...`). The file of an open dataset is refused; one export at a time (the
  action stays off, also across tab switches).
- **Plugin host API** `add_export_metadata(name, label, provider)`: `provider(datacube)
  -> dict | None`, written to `/ptydy/<name>`; read back in
  `datacube.metadata["export"][name]`. A provider that raises is left out (status
  message), the export goes on.
- **fast-acbf** registers `fast_acbf`: the latest `config.aberrations` (Krivanek
  Cartesian, Å; fast-acbf's coefficients are PtyRAD's by construction,
  `fast_acbf/core/ptyrad_aberrations.py`), `max_order`, the orientation
  (`flipud`, `fliplr`, `transpose`, `rotation_deg`), `mode`, `upscale`, `max_alpha_mrad`
  / `max_alpha_px`, the fast-acbf version, and `convergence_semiangle_mrad` (= the BF
  disk in mrad) only when the dataset's scan, detector and voltage are calibrated. It
  returns `None` before anything was run or set on the dataset. A new `DatasetState` for
  a dataset read from such a file starts from the saved aberrations, order and flags
  (`_restore_saved`); the ribbon's C10 shows the saved value.

## The file (format version 1)

```
/                    attrs: ptydy_format = "ptydy-dataset", ptydy_format_version = 1,
                     ptydy_version, created (ISO 8601), dataset = "/dataset"
/dataset             (scan_row, scan_col, det_row, det_col), the data's own type
                     or (scan, det_row, det_col), scan flattened row by row
                     attrs: axes, scan_shape = [rows, cols]
/ptydy/calibration   attrs: R_pixel_size, R_pixel_units, Q_pixel_size, Q_pixel_units,
                     QR_rotation (rad), QR_flip, voltage (V), convergence_semiangle_mrad, ...
/ptydy/source        attrs: name, path, format, notes, metadata (the reader's, JSON)
/ptydy/ptyrad        attrs: meas_source, meas_Npix, meas_reshape (4D), pos_N_scan_slow,
                     pos_N_scan_fast, pos_N_scans, pos_scan_step_size (Å), probe_kv,
                     probe_conv_angle; groups meas_params {key}, meas_calibration {mode, value}
/ptydy/fast_acbf     attrs: max_order, mode, upscale, max_alpha_mrad, ...;
                     groups aberrations {C10, C12a, ...} (Å), orientation {flipud, ...}
```

## Decisions (and the evidence)

1. **ptydy's own layout, not emdfile.** PLAN §II item 5 said "write the emdfile layout"
   (py4DSTEM could read it). The user asked for the data under `/dataset` and a
   PtyRAD-ready file; an emdfile tree puts the array at
   `<root>/datacube/data` with its calibration in a `metadatabundle`, which PtyRAD can
   read only with that long key and which carries no place for fast-acbf's results.
   The ptydy layout is flat (`/dataset` + `/ptydy/...`), every value is a plain HDF5
   attribute (readable from h5py, MATLAB, HDFView), and the calibration keeps
   py4DSTEM's names and units, so writing an emdfile copy later is a small exporter.
2. **Extensible without versions.** The reader ignores unknown groups and attributes;
   tasks add groups through the host API; `ptydy_format_version` changes only when a
   field changes meaning. The data key is recorded at the root, so the data can live
   anywhere except under `/ptydy`.
3. **Uncompressed and contiguous by default.** Measured below on the PSO EMPAD dataset:
   float32 EMPAD data compress only ~1.2× (gzip) while writing becomes ~40× and reading
   ~10× slower; a contiguous dataset is memory-mapped again on open (no copy, instant).
   Compression is worth it only for counted (integer) data, ~4×.
4. **One diffraction pattern per chunk** when compressed: PtyRAD reads random batches of
   patterns; with one scan row per chunk every pattern costs a whole row's
   decompression (10× slower random batches below). The **shuffle** filter is on (smaller
   and faster for float data below; standard HDF5, MATLAB reads it). Only gzip is offered:
   LZF / Blosc / bitshuffle need h5py-only or plugin filters that PtyRAD's environment
   and MATLAB may not have.
5. **4D by default**, as asked; 3D (scan flattened row by row, PtyRAD's `N_scans` order)
   is an option. The PtyRAD hints for a 4D file include `meas_reshape: [N, Npix, Npix]`
   (PtyRAD 1.x needs it; PtyRAD 2 reads 4D files lazily without it, and loads them into
   memory with it).
6. **PtyRAD hints only for what is unambiguous**: shape, step size (Å; nm and pm
   converted), detector calibration as PtyRAD's `da` (mrad) or `dk` (Å⁻¹; nm⁻¹ converted)
   so no wavelength conversion is involved, kV, convergence angle (the calibration's,
   else fast-acbf's calibrated BF disk). Left out: `meas_Npix` of a non-square detector,
   anything uncalibrated. **Not translated** (open question 1): the orientation into
   `meas_flipT` / `pos_scan_affine` and the aberrations into `probe_aberrations` (the
   frame has been verified since: see open question 1).
7. **Plugins provide their metadata; the viewer stays task-agnostic** (`add_export_metadata`),
   as with the other host API. fast-acbf's orientation is saved twice on purpose: as its
   flags (what fast-acbf showed) and in the calibration (`QR_rotation` / `QR_flip`, which
   every run writes back and reads again while `use_calibration` is on).
8. **Reader notes about the load are not saved** ("Memory-mapped …"); notes about the
   data are (EMPAD layout, binning, transforms).
9. **The file of an open dataset cannot be the target** (it may be memory-mapped from it;
   on Windows the rename would also fail). Writing to a `.part` file and renaming makes a
   crash or a full disk leave the old file intact.

## Benchmarks (`tools/bench_export.py`, PSO 1.07 GB, local NVMe, page cache dropped before reads)

Rows: the dataset as recorded (EMPAD float32) and as counted electrons (`uint16`,
`round(data / 580)`). *open*: `open_datacube` into RAM; *batches*: 20 random batches of
256 patterns read as PtyRAD 2's lazy `HDF5Source` does; *seq*: all patterns in order, 64
at a time. Two runs agreed within ~5 %; the second (quiet disk) is shown.

| data | layout | size GB | ratio | write s | open s | batches s | seq s |
|---|---|---|---|---|---|---|---|
| float32 | **none (default)** | 1.074 | 1.00 | 0.37 | 0.47 | 0.52 | 0.32 |
| float32 | gzip 1 | 0.898 | 1.20 | 15.3 | 4.66 | 4.92 | 3.88 |
| float32 | gzip 4 | 0.888 | 1.21 | 18.4 | 4.00 | 4.66 | 3.38 |
| float32 | gzip 9 | 0.883 | 1.22 | 75.8 | 3.84 | 4.93 | 3.47 |
| float32 | gzip 4, one scan row per chunk | 0.888 | 1.21 | 22.5 | 4.13 | **48.4** | 3.81 |
| float32 | gzip 4, no shuffle | 0.990 | 1.09 | 25.9 | 5.96 | 5.45 | 5.13 |
| uint16 e⁻ | none | 0.537 | 1.00 | 0.18 | 0.26 | 0.51 | 0.24 |
| uint16 e⁻ | gzip 1 | 0.136 | 3.95 | 3.44 | 1.84 | 4.11 | 1.48 |
| uint16 e⁻ | gzip 4 | 0.127 | 4.21 | 6.42 | 1.79 | 4.13 | 1.51 |
| uint16 e⁻ | gzip 9 | 0.123 | 4.35 | 90.7 | 1.61 | 4.00 | 1.50 |
| uint16 e⁻ | gzip 4, one scan row per chunk | 0.124 | 4.34 | 6.53 | 1.58 | **24.1** | 1.54 |
| uint16 e⁻ | gzip 4, no shuffle | 0.153 | 3.51 | 7.45 | 1.77 | 4.00 | 1.63 |

Reading: no compression is the default (gzip buys 17 % on float data for 40× slower
writes and 8× slower reads); per-pattern chunks (random batches 5–10× faster than
per-row chunks, same size within 3 %); shuffle on (smaller and faster); the menu offers
gzip 1 / 4 / 9 (9: 3 % smaller than 4, 4–14× slower to write). Existing paths: the new
reader's check costs 0.10 ms per HDF5 file opened (`find_reader` 0.24 ms in all); nothing
else on the open / browse paths changed.

## PtyRAD validation (PSO, 128 × 128 × 128 × 128 float32, 1.07 GB)

`ptydy.io.save_datacube` from the EMPAD `.raw` with 0.41 Å, 0.823 mrad/px, 300 kV,
21.4 mrad; PtyRAD params built from the file's `/ptydy/ptyrad` hints (plus 2 probe modes,
3 slices, C10 = 200 Å, seed 42); the reference reads the `.raw` itself.

| check | PtyRAD 1.0.0 | PtyRAD 2.0.0.dev0 |
|---|---|---|
| `ptyrad export-meas`: 4D, 4D + gzip 4, 3D vs `.raw` | identical (max \|Δ\| = 0) | identical (max \|Δ\| = 0) |
| 3 iterations, loss from 4D file vs `.raw` | 0.6352 / 0.4892 / 0.3986, both | 0.6352 / 0.4888 / 0.3981, both |
| reads 4D lazily (no `meas_reshape`) | – | yes (`source lazy=True`) |
| BF disk fitted vs implied by the hints | 26.07 px vs 26.00 px | kMax 2.6754 Å⁻¹, both |
| nested key `/data/dp` (`load_hdf5`) | yes (also `data/dp`, `data.dp`) | – |

Script, params, files and logs: `~/scratch/ptydy_export/ptyrad_check/`
(`ptyrad_check_export.py <raw> <out>` writes the exports and params; then `ptyrad
export-meas` / `ptyrad run` in the `ptydy` (1.0.0) and `ptyrad` (2.0-dev) envs).

## Compatibility matrix

| feature × setting | state | why / evidence |
|---|---|---|
| memory-mapped source (EMPAD `.raw`, 1.07 GB) | works | streamed in 64 MB blocks of scan rows; PSO exports; `test_streams_a_memory_map_in_blocks` |
| source larger than RAM | works (untested at that size) | same blocked copy; memory used = one block |
| transformed dataset (· T1) | works | in memory; name → `<stem>_T1.hdf5`; transforms kept in the metadata |
| data types | works | stored as they are (float32, uint16, ... tested); complex untested |
| 4D, uncompressed → ptydy | works, memory-mapped | contiguous dataset |
| 3D, uncompressed → ptydy | works, memory-mapped | map reshaped to 4D |
| gzip → ptydy, Load into memory *Never* | loads into RAM | compressed data cannot be mapped (as any chunked HDF5) |
| 4D → PtyRAD 1.x | works with `meas_reshape` (in the hints) | identical measurements |
| 4D → PtyRAD 2 | works, lazy without `meas_reshape`; eager with it | `source lazy=True`; identical losses |
| 3D → PtyRAD 1.x / 2 | works | identical measurements |
| gzip → PtyRAD | works | identical; ~10× slower reads (benchmark) |
| custom key (`/data/dp`) → ptydy / PtyRAD 1.x | works | root attr `dataset`; `load_hdf5` takes `/data/dp`, `data/dp`, `data.dp` |
| key under `/ptydy`, empty, `..` | refused | before anything is written |
| non-square detector | data work; no `meas_Npix` hint | PtyRAD needs one Npix |
| uncalibrated dataset | data work; hints without step / calibration / kV | `r_is_calibrated` / `q_is_calibrated` |
| detector in mrad / Å⁻¹ / nm⁻¹ | `meas_calibration` `da` / `dk` / `dk` (÷ 10) | other units: left out |
| fast-acbf, calibrated run | aberrations, flags, rotation, BF disk as convergence angle | test |
| fast-acbf, calibration-free run | aberrations and flags; no convergence angle | the BF disk in mrad is a placeholder there |
| fast-acbf not installed / never run | no group | provider returns `None` |
| task provider raises | export goes on without it | status message |
| target = file of an open dataset | refused | it may be memory-mapped from it |
| flexible loader on an export | works as any HDF5 | `options.selection` → `HDF5Reader` |
| bin detector on load | works, detector pixel × bin | test |
| py4DSTEM reading the calibration | unsupported | not emdfile (decision 1); the array reads with h5py |
| Windows | untested | `os.replace` over a closed file is fine; an open target is refused anyway |

## Open questions

1. **Orientation and aberrations → PtyRAD params** (PLAN §3, the param builder app). **The frame is verified**
   ([acbf_ptyrad_parity.md](../acbf_ptyrad_parity.md), 2026-10-22): with `meas_flipT` =
   fast-acbf's flags [flipud, fliplr, transpose], its detector-frame coefficients (what
   `/ptydy/fast_acbf/aberrations` holds) are PtyRAD's `probe_aberrations` as they are,
   checked in code, on PtyRAD-simulated data and on FeReO4 against a PtyRAD 2 aberration
   probe. Still to do: write `meas_flipT` and `probe_aberrations` into `/ptydy/ptyrad`
   (after checking the sign of `rotation_deg` against `pos_scan_affine`), and note that
   tcBF misreads odd-order magnitudes (refine them with acBF).
2. **emdfile export** for py4DSTEM users (decision 1): a second writer if needed.
3. **Data type option** (e.g. float32 → uint16 electron counts with a counts-per-electron
   factor) would make gzip worthwhile (~4× smaller); not asked for, not built.
4. **Re-pointing the tab** after export (the transformed tab becoming the file) was not
   done: the export is a copy; opening the file gives a new tab.
