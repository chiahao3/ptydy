# Result inspector (session 7, 2026-10-13)

The fifth pipeline app: PtyRAD outputs of **v1** (1.x) and **v2** (the rewrite, schema 2),
from one model file to a live job. User guide: [INSTRUCTION.md](INSTRUCTION.md#result-inspector-ptyrad-outputs).
Branch `feat/result-inspector` (from `dev` = v0.1.1).

## Code

```
src/ptydy/recon/            no Qt, no PtyRAD import
  h5.py                     PtyRAD's HDF5 encoding (__NONE__, bytes, repr'd lists), tree listing
  model.py                  open_model -> ReconModel (v1 and v2 readers, one parameter vocabulary)
  folder.py                 ReconFolder (series by iteration, incremental log, status), find_runs, classify
  cache.py                  LRU of read models by bytes (path + mtime keys)
  views.py                  object stacks / projections / crop, position statistics, loss curve
  probe.py                  k-space views, angular-spectrum propagation, focus (L4 sharpness)
  aberrations.py            chi (Krivanek Cartesian), fit_aberrations
  figures.py                PtyRAD's plotting functions on a ReconModel (optional, needs PtyRAD)
  synthetic.py              v1 / v2 files and folders in the real layouts (tests, demos)
src/ptydy/gui/inspector/    the app: app.py (pages, ribbon, polling, playback), loader.py,
                            timeline.py, widgets.py (header, loss plot, mode strip), overview.py,
                            object_view.py, probe_view.py (propagation, aberration drawer),
                            positions_view.py, figures_view.py, metadata_view.py, log_view.py
src/ptydy/gui/widgets/ortho.py   OrthoView, moved from the fast-acbf plugin (re-exported there)
tools/inspector_smoke.py    offscreen run on real outputs: every tab, screenshots, --play, --watch
tools/bench_inspector.py    reads, folders, fit / propagation, fit accuracy, start-up
```

`MainWindow.inspect(path, iteration=None, follow=None)` is the entry point for a job monitor
(mission control): open the job's output folder; it is followed while the job runs.

## The two layouts

| | v1 (1.0.0) | v2 (schema 2) |
|---|---|---|
| told apart by | `optimizable_tensors/` | `ptyrad_schema >= 2` and `components/` (the version string is still "1.0.0") |
| object | `optimizable_tensors/obja`, `objp` (omode, Nz, Ny, Nx) | `components/object/tensors/amp`, `phase` (every object type renders them) |
| probe | `optimizable_tensors/probe` complex | `components/probe/tensors/modes` complex (`pixels` = real view) |
| positions | `model_attributes/crop_pos`, `optimizable_tensors/probe_pos_shifts` | `components/positions/tensors/{crop_pos, shifts, init_shifts}` |
| calibration | `model_attributes/{dx, dk, lambd, ...}` | `model_meta/{dx, dk, lambd, conv_angle, ...}` |
| histories | top level (`loss_iters`, `lr_iters/`, ...) | `history/` (+ `probe_aberr_iters`, `warp_rms_iters`) |
| params | `params/{init_params, recon_params, model_params, ...}` | `params/{experiment, data, model, recon, optim, loss, ...}` |
| extras | – | aberration coefficients per mode (`probe/meta/aberrations/<m>`), hash tables, planes, Gaussians, warp fields (listed, not read) |

## Decisions (with the evidence)

1. **ptydy reads the files itself (h5py), it does not call PtyRAD's loader.** v2 is still
   changing and not installable next to v1; the reader for each layout is one function
   (`_read_v1`, `_read_v2`), detected from the groups; a newer schema is read with the v2
   reader and flagged. Evidence: on 6 real files (v1 PSO / tBL, v2 pixel / aberration /
   INR / k-planes) every array equals a direct h5py read (`test_real_files_match_direct_reads`);
   read times equal `ptyrad.io.load.load_ptyrad` (table below).
2. **A run's params are read once.** Profile of a v2 read (55 ms warm): params group 40 ms
   (685 small datasets), object arrays 4 ms. Every save of a run has the same params; the
   loader passes them on per (folder, series stem). Playback from cold files: 12 v1 models
   0.85 → 0.44 s, 20 v2 models 1.67 → 0.75 s.
3. **Polling, not file-system events.** Cluster jobs write to network mounts, where events
   are unreliable. A poll of a 400-file folder costs 3–5 ms; 2 s while running, 15 s
   otherwise. A model file is used once unchanged for 1 s (a half-written HDF5 file does
   not open).
4. **Time per iteration = wall clock between log lines.** A live job (warp, shared GPU)
   logged "in 24.6 sec" per iteration while its lines were 145 s apart: the compute-time
   ETA said 1.5 min instead of ~10 min.
5. **Scanned area = box of `crop_pos[indices]`**, as `save_results` crops `*_crop`. An
   `INDICES_MODE: center` run (2304 of 16384 positions) otherwise showed the whole scan.
6. **Aberration fit: gradient start + complex least squares** (`recon/aberrations.py`).
   The linear start fits neighbour phase *differences* (no unwrapping); the refinement
   minimises `|sqrt(w) (exp(i(theta + chi - phi0)) - 1)|^2` with a free global phase and
   tilt. Checked against PtyRAD 1.0.0: chi equals `make_aberration_surface_krivanek_*`,
   our probe equals `make_stem_probe`, the fit recovers `make_stem_probe` coefficients
   (table below). Against PtyRAD **v2's own** probe model: a v2 aberration-probe run
   (PSO `ab_kriv`, iteration 200) stores the coefficients PtyRAD optimised; the fit of
   its saved mode 0 gives them back (C10 236.46 vs 236.52 Å, C12a/b 8.103 / 2.759 vs
   8.103 / 2.760, C21a 1493 vs 1494, C23 to 0.02 Å, C30 −1.232e5 vs −1.231e5; phase RMS
   0.002 rad). Mode 1 does not (fidelity 0.88): the saved modes are orthogonalised after
   they are built from the coefficients, so a weaker mode's phase is not its own χ (the
   fit is meant for the dominant mode). Fit and propagation agree on real runs: C10 ≈
   −z_focus (v1 tBL: fit 51.3 Å, focus −48.6 Å; started from C10 = 50 Å).
7. **Conventions shown as PtyRAD shows them:** Fourier phase = −arg ψ(k) (reads as χ);
   C10 = −defocus; propagation `exp(i z (k_z − k))`, positive z down the beam.
8. **The inspector is a built-in app, not a plugin:** it is a pipeline step that other
   apps (the job monitor) drive. Its tabs are built on the first open, and `ptydy.recon`
   imports h5py lazily: start-up +3–8 ms imports, +4–6 ms window (local disk, 9 runs).
9. **Figures: saved first, redrawn when PtyRAD is installed.** PtyRAD's plotting functions
   take arrays, the same in v1 and v2, so both layouts redraw with either PtyRAD. v2's
   torch-model figures (probe propagation, object overview, PSD) need a live model; the
   saved PNGs cover them, and the inspector's own propagation replaces the first.
10. **Display per kind of image (feedback round 2, 2026-10-19).** The object tab keeps one
   display (scaling, colour map, Auto, percentiles, held levels) per (quantity, FFT,
   change) and the ortho view its own; the probe tab per (space, quantity)
   (`DisplayMemory` in `gui/inspector/common.py`). Defaults: everything linear with Auto;
   object gray 0.5 – 99.5 %; probe inferno 0 – 100 %, its phase cyclic in real space and
   gray 2π in Fourier space. Separately, `ImagePane` draws a signed image linearly
   (Log / Sqrt clamp at `max(x, 0)` / `1e-…`: a phase in Sqrt lost its negative half)
   and its buttons show the scaling drawn. Cost: the sign check is `np.any(raw < 0)`
   per `set_image`, 0.18 ms on 1024², 4.5 ms on 4096² (1–2 % of `set_image`).
11. **How small is the residual (feedback round 2).** The residual map is drawn on a
   fixed symmetric range with a diverging map (CET-D1, white = 0), never on its own
   percentiles, so its colours mean the same on every probe. Default ±π/4: Rayleigh's
   quarter-wave criterion (λ/4 of wavefront peak to valley = π/2 of phase). The verdict
   line compares the intensity-weighted RMS σ (`AberrationFit.phase_rms`) with
   Maréchal's limit σ ≤ 2π/14 = 0.449 rad (λ/14; Strehl ≈ exp(−σ²) ≥ 0.8) and gives the
   share of the aperture intensity within ±π/4. *Assumption to review:* these are
   optical-imaging criteria for a wavefront error over a pupil; here the "pupil" is
   the probe's aperture weighted by |ψ(k)|², and the residual also holds noise and
   the parts of the phase no low-order χ can explain (mode mixing, partial coherence).
   On real runs: v2 tBL σ = 0.111 rad (100 % within ±π/4), v2 PSO σ = 0.195 rad
   (99.7 %): both "below Maréchal".

## Compatibility matrix

✓ works (tested), ◐ partial, – not applicable, ✗ unsupported, ? untested.

| output | open + metadata | object | probe + propagation | aberration fit | positions | saved figures | PtyRAD redraw | live follow |
|---|---|---|---|---|---|---|---|---|
| v1 1.x pixel (tBL 4 slices, PSO 21 slices) | ✓ | ✓ | ✓ | ✓ | ◐ ref = first saved model (v1 keeps no initial positions) | ✓ | ✓ | ◐ the log of a real v1 run reads the same; following tested on v2 |
| v1 `INDICES_MODE` center | ✓ | ✓ crop of used positions | ✓ | ✓ | ✓ used positions only | ✓ | ✓ | ? |
| v2 pixel object / pixel probe | ✓ | ✓ | ✓ | ✓ | ✓ vs initial | ✓ | ✓ | ✓ real job |
| v2 aberration probe (multi_aberration) | ✓ coefficients per mode | ✓ | ✓ | ✓ + PtyRAD's column | ✓ | ✓ | ✓ + trajectories (v2 PtyRAD only) | ? |
| v2 Gaussian probe | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ? |
| v2 INR / hashgrid, k-planes, Gaussian objects | ✓ rendered amp / phase; network tensors listed | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ? |
| v2 warp (fields, `warp_rms`) | ✓ listed | ◐ the unwarped object (warp fields not applied) | ✓ | ✓ | ✓ | ✓ | ✓ | ? |
| v2 region mode (stitched) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ? |
| hypertune study | ✓ as a folder of runs (trials + collated files) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ? |
| object modes > 1 | ✓ | ✓ weighted / per mode (synthetic only) | – | – | – | – | – | – |
| schema > 2 | ◐ read with the v2 reader, flagged | ? | ? | ? | ? | ✓ | ? | ? |
| legacy `.pt` (before 0.1.0b7) | ✗ (pickle; not opened for safety) | | | | | | | |
| PtyRAD not installed | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✗ (list empty) | ✓ |
| network mounts (sshfs) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ? (polling is designed for it; not timed) |

## Benchmarks (this Linux box, local NVMe, 2026-10-13; GPUs busy with another job, all CPU)

Model reads (median of 5; cold = evicted from the page cache):

| file | size | ptydy cold | ptydy warm | ptydy, params shared (GUI) cold / warm | PtyRAD `load_ptyrad` cold / warm |
|---|---|---|---|---|---|
| v1 tBL 4 × 583² obj, 4 × 128² probe | 11.6 MB | 53 ms | 41 ms | 15 / 10 ms | 47 / 42 ms |
| v1 PSO 21 × 639², 4 × 256² | 68.4 MB | 75 ms | 62 ms | 40 / 28 ms | 80 / 63 ms |
| v2 tBL 6 × 583², 6 × 128² | 18.1 MB | 63 ms | 55 ms | 19 / 12 ms | 65 / 57 ms |
| v2 PSO aberration probe | 68.1 MB | 96 ms | 79 ms | 46 / 34 ms | 94 / 80 ms |
| v2 PSO INR (hash tables) | 75.4 MB | 86 ms | 70 ms | 42 / 29 ms | 96 / 78 ms |
| v2 tBL k-planes + warp fields | 156 MB | 67 ms | 60 ms | 21 / 15 ms | 135 / 107 ms (reads the warp fields) |

Inspector (offscreen, 1600 × 1000):

| step | v1 tBL (12 saves) | v2 tBL (20 saves) | v2 PSO (20 saves, 69 MB each) |
|---|---|---|---|
| open folder → dashboard | 0.71 s (first open builds the tabs) | 0.27 s | 0.33 s |
| play all saves, cold files | 0.44 s (~27 fps) | 0.75 s (~27 fps) | 1.16 s (~17 fps) |
| play again (cached) | 0.41 s | 0.67 s | 0.68 s (30 fps cap) |
| memory | | | cache 1.35 GB of 6 GB, peak RSS 1.8 GB; `PTYDY_CACHE_MB=400`: 338 MB, RSS 1.1 GB, replay 0.93 s |
| aberration fit (order 3) | 4 ms (128²) | | 26 ms (256²) |
| propagation, 81 planes | 85 ms | | 417 ms |
| auto z range (focus search) | 177 ms | | 885 ms |
| index + status / refresh poll | 7.6 / 2.6 ms | 10.1 / 4.8 ms | |

`find_runs` over `~/scratch/ptyrad_validate`: 62 runs in 2.8 s. Start-up (median of 9,
both trees on local disk): imports 0.563 → 0.571 s, window 0.121 → 0.125 s without plugins;
0.560 → 0.563 s and 0.213 → 0.219 s with fast-acbf. Tests: 395 → 497 (+102), 31 → 58 s.

Aberration fit accuracy on `make_stem_probe` probes (true C10 120 / 200, C12 ≈ 27 / 32,
C21 ≈ 700 / 950, C23 ≈ 470 / 540, C30 2e4 / 5e4 Å), complex Gaussian noise relative to the
peak amplitude:

| case | noise | C10 error | C12a/b | C21a/b | C23a/b | C30 | phase RMS |
|---|---|---|---|---|---|---|---|
| 80 kV, 24.9 mrad, 128 px | 0 | 4e-4 Å | 1e-4 Å | 4e-3 Å | 3e-3 Å | 0.2 Å | 0 |
| | 0.02 | 0.09 | 0.17 | 8.7 | 3.5 | 372 | 0.017 rad |
| | 0.05 | 0.96 | 0.29 | 15.6 | 2.5 | 2.3e3 | 0.043 |
| | 0.10 | 0.20 | 0.09 | 39.6 | 57 | 3.2e3 | 0.126 |
| 300 kV, 21.4 mrad, 256 px | 0 | 6e-4 | 1e-4 | 6e-3 | 3e-3 | 0.5 | 0 |
| | 0.05 | 0.19 | 0.11 | 8.2 | 3.5 | 652 | 0.039 |
| | 0.10 | 0.17 | 0.60 | 26.6 | 21 | 733 | 0.086 |

Feedback round 2 (offscreen, 1600 × 1000, v2 PSO 21 slices / 256² probe, median of 30):
object slice slider step 6.8 ms, ortho slider step 7.6 ms (only the slice changes; the
stack is not rebuilt), probe z slider step (81 planes) 10.5 ms, χ / residual toggle
34 ms.

## Open questions (for the user)

- **Residual verdict:** are Rayleigh (±π/4) and Maréchal (0.45 rad) the right yardsticks
  for a reconstructed probe, or should the verdict use a threshold from PtyRAD practice
  (e.g. what a converged run on known aberrations gives)?
- **Object overlay on the propagation:** the sample is shown as a shaded slab with its
  entrance / exit; should the object's slice planes (every dz) or the object itself be
  drawn into the xz / yz sections too?

- **Mission control:** what does the job monitor pass? Today `inspect(folder)` is enough
  (the folder has the log and the params); a job id, a remote path (ssh / cluster) or a
  results server would need a remote `ReconFolder` (same interface, other transport).
- **Warp:** show the object with the learned warp applied (needs the v2 warp model's
  interpolation; the fields are in the file), or keep the unwarped object?
- **Aberration fit of weaker modes:** for v2 aberration probes the fit of mode 0 equals
  PtyRAD's coefficients, mode 1 does not (orthogonalised modes, see decision 6). Should
  the inspector warn when a weaker mode is fitted, or show PtyRAD's coefficients only?
- **Aberration fit defaults:** order 3 and the aperture threshold 0.25 (as v2's
  `fit.threshold`). The fit takes the strongest mode; is a fit of the incoherent mode
  sum (or each mode) more useful for mixed-state probes?
- **v1 initial positions:** v1 saves none; the first saved model is the reference. Rebuild
  them from the params (scan step, rotation, random displacement seed) instead?
