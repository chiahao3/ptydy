# Result inspector (session 7, 2026-10-13)

The fifth pipeline app: PtyRAD outputs of **v1** (1.x) and **v2** (the rewrite, schema 2),
from one model file to a live job. User guide: [INSTRUCTION.md](../INSTRUCTION.md#result-inspector-ptyrad-outputs).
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
tools/bench_responsiveness.py  each open, step and chip, in ms (real or synthetic runs)
tools/bench_inspector.py    reads, folders, fit / propagation, fit accuracy, start-up
```

`MainWindow.inspect(path, iteration=None, follow=None)` is the entry point for a job monitor
(mission control): open the job's output folder; it is followed while the job runs.

## The two layouts

| | v1 (1.0.0) | v2 (2.0.0.dev13, schema 2) |
|---|---|---|
| told apart by | `optimizable_tensors/` | `ptyrad_schema >= 2`, `components/` and `provenance/` |
| object | `optimizable_tensors/obja`, `objp` (omode, Nz, Ny, Nx) | `components/object/derived/amp`, `phase` (links to the tensors) |
| probe | `optimizable_tensors/probe` complex | `components/probe/derived/modes` complex |
| positions | `model_attributes/crop_pos`, `optimizable_tensors/probe_pos_shifts` | `components/positions/{optimized,fixed,derived}`: `crop_pos`, `shifts`, `init_shifts` |
| calibration | `model_attributes/{dx, dk, lambd, ...}` | `calibration/{dx, dk, lambd, conv_angle, ...}` |
| histories | top level (`loss_iters`, `lr_iters/`, ...) | `history/<group>/{iter, series}`, `history/convergence/<name>/{iter, value}` |
| params | `params/{init_params, recon_params, model_params, ...}` | `params/{original, resolved, active}`: texts, `resolved` is YAML |
| extras | – | parametric probe coefficients per mode, source size, warp fields (listed, not read); `run/`, `provenance/lineage` |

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
   and its buttons show the scaling drawn. *Superseded for signed images by 12.* Cost: the sign check is `np.any(raw < 0)`
   per `set_image`, 0.18 ms on 1024², 4.5 ms on 4096² (1–2 % of `set_image`).
11. **How small is the residual (feedback round 2).** The residual (fitted χ − saved
   phase, `AberrationFit.residual`; the label said the reverse until 0.5.3) is drawn on a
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
12. **Log / Sqrt clip negatives; only the probe phase is linear only (2026-10-21).**
   Decision 10's rule (any negative pixel → drawn linearly, Log / Sqrt greyed) made
   background-subtracted diffraction patterns, which have a few negative pixels, lose
   Sqrt / Log in the data viewer. `ImagePane` now draws the chosen scaling on any real
   image (`scale()` clips: Sqrt at 0, Log at 10⁻⁶ of the maximum, `LOG_DECADES`; it was
   an absolute 1e-3 until the health check) and says so in the
   scaling tooltip. A quantity that takes no Log / Sqrt is marked `linear_only` in its
   display state: the probe phase (both spaces, whatever colour map). Wrapped colour
   maps and complex images stay linear. The object phase is *not* linear only (the user
   named the probe phase; an unwrapped projected phase is mostly positive and Sqrt can
   be a useful stretch). The sign check stays (tooltip only).
13. **Object depth projections follow the quantity (2026-10-21).** Phase: *Depth sum*.
   Amplitude: *Depth mean* / *Depth product*, PtyRAD's own `obja_zmean` / `obja_zprod`
   (`ptyrad/io/save.py`); a "sum" of amplitudes means nothing. Complex: *Depth product*
   (the transmissions multiply; what "Depth sum" already computed). The amplitude
   defaults to the product (unchanged; what the beam sees) and its choice is kept while
   the phase or complex is shown (`ObjectView.amplitude_projection`). The product gets
   its own display memory (its range is far below a slice's on a thick sample); the mean
   shares the slice's. Δ previous save: sum and mean of the difference are exact, the
   product projects both iterations, then subtracts. `views.PROJECTIONS`.
14. **Phase depth mean; the amplitude opens at its mean (session 13, 2026-10-23;
   amends 13).** The user's request: chips *Depth sum · Depth mean · Slice · Ortho* for the
   phase, and the amplitude at *Depth mean* by default (PtyRAD's `obja_zmean`). Every
   quantity now keeps its own projection (`ObjectView.projections`, replacing
   `amplitude_projection`): with the old rule, the amplitude's mean would carry the phase
   to its mean. The phase sum gets its own display memory (its range is the mean's ×
   the slice count), like the product.
15. **The positions tab shows the scan's shape (session 13).** The old tab drew every
   position and magnified displacement arrows (× 10): on a 128 × 128 scan one orange
   block. Now: the positions only, thinned to every k-th row and column of the raster so
   at most *Max* dots are drawn (as fast-acbf thins its shift arrows; `views.scan_grid`,
   `views.sample_positions`; every k²-th position when `N_scan_slow × N_scan_fast` does
   not match). As PtyRAD's `plot_scan_positions`: coloured by scan order, a red arrow
   from position 0 to position 9, and with the reference shown the reference C0 and the
   positions C1. The arrow's head is 16 screen px (PtyRAD's 5 object px vanish with the
   whole scan in view). *Range Scan* = the reference positions ± 10 px (PtyRAD's xlim /
   ylim), set when a run opens or on a click and never by an iteration step. Axes in px
   or Å through the axis scale (the data stay in px). Dots are probe centres, so ptydy's
   axes read half a probe more than PtyRAD's figure (window top-left corners). The user
   chose scan order over fast-scan colouring and asked for the arrow after a first round
   with three colour modes and no arrow.
16. **Only the shipped position formats (session 13).** A run from PtyRAD's
   `codex/AD-affine` side branch (optimised `probe_pos_affine`, `pos_ref`,
   `probe_pos_offsets`) looked nearly unrefined in ptydy: its positions are
   `crop_pos + probe_pos_offsets`, not `+ probe_pos_shifts`. A reader for it was written
   and then rolled back at the user's request: that design is not being adopted (v1 keeps
   the iteration-wise affine constraint). ptydy follows PtyRAD v1 public `dev`
   (`crop_pos + probe_pos_shifts`; initial positions are not saved, so the first saved
   model is the reference) and v2 (`crop_pos + shifts`, `init_shifts`). A side-branch file
   opens, with positions that leave the affine out.

17. **PtyRAD v1 and the latest v2 tag** (the user, 2026-12-26). `V2_CHECKED` in
    `recon/model.py` names the tag the v2 reader follows (2.0.0.dev13). For a new v2 tag: read
    PtyRAD's `notes/contract_output.md`, update `_read_v2`, the v2 column of the parameter
    table and `synthetic.py`, make new real runs (next section), set `V2_CHECKED`.
18. **The private v2 builds: read, but frozen and apart** (the user, 2026-12-26, amends 17's
    first version, which refused them). `recon/v2_private.py` holds all of it: detection, the
    reader, the old parameter names. It fills the same `ReconModel` under the current names,
    so no other module (folder, GUI, figures) has a branch for these files; `model.py` calls it
    in two places. It takes no new layouts or features and may be removed in 2027; its docstring
    has the steps. The two layouts:

    | layout | written | object arrays | how it is recognised | real files read |
    |---|---|---|---|---|
    | tensors | Oct 9 – mid Nov 2026 | `components/object/tensors/{amp,phase}` | `components/object/tensors` | 347 runs, Oct 21 – Nov 25 |
    | unlinked | mid – late Nov 2026 (tag v2.0.0.dev0) | `components/object/{optimized,fixed}/` only | `provenance/`, no `derived/amp` | 14 runs, Nov 24 – 25 |

    Read from synthetic files only: the parameter names of Oct 9 – 20 (`recon.save_iters`,
    `data.params.path`, ...). No real file was found with the object types removed since (INR,
    k-planes, Gaussians); by PtyRAD's history they stored `amp` / `phase` like the others.

19. **phaser: a reader, no branches elsewhere** (the user, 2026-12-30: "simple support", PtyRAD
    stays the focus). `recon/phaser.py` fills the same `ReconModel`; `model.py` detects the
    file (`type = "phaser_state"`) and splits its complex object when it is loaded. Checked
    against phaser's own code (`develop` c9d14eb, 2026-11-19), on a 64 and a 63 px probe:
    - *Positions:* the window start equals `ObjectSampling._pos_to_object_idx` to 1e-7 px. The
      integer part is taken from the initial positions, so the scanned area does not jump by a
      pixel between iterations.
    - *Signs:* `propagate` equals `fresnel_propagator` with the same z to 3e-4 (the Fresnel
      approximation); phaser's defocus +80 Å (overfocus) fits as C10 = +80 Å. phaser builds
      the probe as `conj(ifft(exp(+iχ)))`, so a fitted odd order (C21, C23) has the opposite
      sign of the one in a phaser plan.
    - *Real files* (Elexa): 14 states of two small simulated runs and 26 of three real cluster
      runs (up to 25 × 1018 × 1006, 6 modes, 256 × 256 positions). Object, probe, loss and
      calibration equal phaser's reader, positions to 2.4e-7 px; every tab opened. Not
      covered by a real file: tilts, version 0.1, non-square pixels, a run being written.
    - *Plan:* phaser never writes it, but each group's free `meta` is kept, so a `post_init`
      hook can (the user, 2026-12-30: every plan we write carries it; INSTRUCTION.md).
      `plan_yaml` there is the text of *Params*; only shown, no value is taken from it.
    - *Not there:* log, planned iterations, convergence angle (measured from the
      aperture at half its maximum: within 4 % of the plan's angle on the runs below; at the
      quarter used elsewhere, up to 7.5 % high with several modes). Follow-ups if
      wanted: take the convergence angle and planned iterations from the plan, list its TIFFs.

## Checked on PtyRAD 2.0.0.dev13 (2026-12-26)

Real runs on simulated data (32 × 32 scan, 64² patterns, 3 slices, CPU), 17 dev13 model
files and 2 of PtyRAD 1.0.0: pixel probe with thickness and tilts learned; fixed object;
`center` indices; parametric probe with source and warp; exact continuation; warm start;
JAX; region mode; a hypertune study. Object, probe and positions equal the arrays in the
file, the scanned area equals PtyRAD's `scan_bbox`. Reads take 18 – 44 ms (v1: 75 – 83 ms).
In the GUI (offscreen, `tools/inspector_smoke.py`): every tab, playback, *Draw with PtyRAD*,
and one job followed while it ran (`--watch`). The fit of the parametric probe returns the
coefficients PtyRAD stored (C10 36.63 Å, C12a 3.543 Å, both equal).

Then on the user's workstation, on real runs (PR 1): 34 model files of 16 cluster runs (v1
1.0.0, v2 dev10 and dev11) and 802 local ones (dev11, dev12, dev13) equal direct h5py reads;
dev10 – dev12 have dev13's layout. Files up to 2.3 GB, 262 144 positions, 112 slices. Cached
files open in under 1 s; over the network mount 400 MB takes 6 s and 1.5 GB 19 s. Every GUI
tab, and a running cluster job followed over the mount.

Not checked: a multi-GPU run, a large dev13 run on the cluster. The benchmarks and the
real-run checks further down that name INR, k-planes, Gaussian or aberration-probe runs were
made on the private v2 builds; dev13 has the pixel object and the pixel and parametric
probes only.

The private builds (decision 18), against direct h5py reads: the newest model of 347 runs in
the "tensors" layout (340 of them all the `2.0.0.dev0` runs on the cluster) and of 14 in the
"unlinked" one, with no difference in object, probe, positions, pixel size or loss. In the GUI
(offscreen): 9 of these runs (pixel and aberration probes, warp, playback), every tab. Their
params are parsed at each save (no sharing within a run): 28 ms of a 91 ms read, and 20 saves
of 167 MB play in 2.7 s, so it stays that way. The "unlinked" files have no `int_sum`.
880 more local runs (dev6 – dev13) read equal too.

Real files for the data tests go in
`$PTYDY_TEST_RUNS/v1` and `/v2`, one run folder each; the benchmark tools
still look under `~/scratch`.

Open: a folder whose log stops before its saved model shows the log's iteration in the
header; a v1 folder with one saved model says *moved 0 Å* (the model is its own reference).
The residual map of the aberration fit is autoscaled on the first draw after a fit,
although *±π/4* is lit; picking a range sets it (`render(reset=True)` in `image_pane.py`
overrides the fixed levels; also in v0.6.0).

## Compatibility matrix

✓ works (tested), ◐ partial, – not applicable, ✗ unsupported, ? untested.

| output | open + metadata | object | probe + propagation | aberration fit | positions | saved figures | PtyRAD redraw | live follow |
|---|---|---|---|---|---|---|---|---|
| v1 1.x pixel (tBL 4 slices, PSO 21 slices) | ✓ | ✓ | ✓ | ✓ | ◐ ref = first saved model (v1 keeps no initial positions) | ✓ | ✓ | ◐ the log of a real v1 run reads the same; following tested on v2 |
| v1 `INDICES_MODE` center | ✓ | ✓ crop of used positions | ✓ | ✓ | ✓ used positions only | ✓ | ✓ | ? |
| v2 pixel object / pixel probe | ✓ | ✓ | ✓ | ✓ | ✓ vs initial | ✓ | ✓ | ✓ real job |
| v2 parametric probe (`aberrations` / `krivanek`, `source` mixed state) | ✓ coefficients per mode | ✓ | ✓ | ✓ + PtyRAD's column | ✓ | ✓ | ✓ + trajectories (v2 PtyRAD only) | ? |
| v2 exact continuation / warm start / JAX backend | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ? |
| v2 warp (fields, `warp_rms`) | ✓ listed | ◐ the unwarped object (warp fields not applied) | ✓ | ✓ | ✓ | ✓ | ✓ | ? |
| v2 region mode (stitched) | ✓ (no params file in the folder: no save interval) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ? |
| hypertune study | ✓ as a folder of runs (trials + collated files) | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ? |
| object modes > 1 | ✓ | ✓ weighted / per mode (synthetic only) | – | – | – | – | – | – |
| private v2 builds, Oct – Nov 2026 (decision 18; to be removed) | ✓ with a note | ✓ (INR, k-planes, Gaussian: ? no real file) | ✓ | ✓ + PtyRAD's column | ✓ | ✓ | ✓ | – (no such run is live) |
| phaser state 0.1 / 0.2 (decision 19) | ✓ params if a hook saved the plan | ✓ | ✓ | ✓ | ✓ vs initial (0.1: first saved) | ✗ | ? | ◐ new files are found, no log |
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
- **Aberration fit of weaker modes:** for v2 parametric probes the fit of mode 0 equals
  PtyRAD's coefficients, mode 1 does not (orthogonalised modes, see decision 6). Should
  the inspector warn when a weaker mode is fitted, or show PtyRAD's coefficients only?
- **Aberration fit defaults:** order 3 and the aperture threshold 0.25 (as v2's
  `fit.threshold`). The fit takes the strongest mode; is a fit of the incoherent mode
  sum (or each mode) more useful for mixed-state probes?
- **v1 initial positions:** v1 saves none (public `dev` keeps them in `init_variables`
  only); the first saved model is the reference, already refined for a few iterations.
  Save `init_variables['probe_pos_shifts']` in PtyRAD v1's HDF5 (as v2's `init_shifts`),
  or rebuild them from the params (scan step, rotation, random displacement seed)?
- **Positions tab (session 13):** is *Max* 1024 / 6 px right for 128² – 256² scans? Should
  the *Scan* range's ± 10 px margin be adjustable, or grow when the positions drift past
  it?

## Several runs open (session 8, 2026-10-19)

Branch `feat/inspector-multirun` (from `dev`): the core, no switcher. Three switcher
designs branch from it, one each, for the user to try and pick:
`feat/inspector-multirun-dropdown` (the run header's title is a drop-down of the open
runs), `feat/inspector-multirun-tabs` (a tab per run under the ribbon) and
`feat/inspector-multirun-explorer` (a collapsible Files panel as in Velox, View ▸ Files).

Code: `gui/inspector/session.py` (`OpenRun`, `OpenRuns`, `carry_iteration`); the app's
`folder` / `first` / `wanted` / `status` are now the current run's (properties), with
`open_runs`, `current`, `switch_to`, `cycle_run`, `close_run(run)`, `close_all` and the
`runs_changed` signal for a switcher. `tools/bench_multirun.py` (switch timings),
`tools/multirun_shots.py` (screenshots per branch).

Decisions:

1. **Settings live in the views, so a switch does not clear them.** A switch to a run
   whose model is cached redraws every view from the cache without `clear()`; the views
   reset their zoom only when the image size changes (object / probe already did;
   overview, positions and figures now keep their size key over `clear()`). A model not
   read yet clears the views while it is read (no stale image under the new run's name).
   Manual levels (Auto off) carry over too: the same contrast on both runs, which is
   what a comparison wants; Auto recomputes per image.
2. **The iteration carries over** (`carry_iteration`): the latest stays the latest
   (comparing results), otherwise the same iteration if that run saved it, otherwise
   the nearest saved one (the lower on a tie). A run following a live job shows its
   latest. The alternative, each run remembering its own iteration, makes "compare
   iteration 100 of both" two steps; it is one line to change if the user prefers it.
3. **Only the run on screen is polled.** A background run is refreshed when it comes
   back (its new saves, state, following). A switcher's state dots of background live
   runs are as of the last switch.
4. **Inactive runs pin no models**: `OpenRun.first` is dropped on switching away (the
   cache keeps it while there is room); closing a run discards its files from the cache
   (`ModelCache.discard`). Memory stays bounded by the cache budget, however many runs
   are open.
5. **Labels.** `OpenRuns.labels()` adds parent folders until runs of the same name differ
   (`v1/full_…`, `v2/full_…`); `short_labels()` / `label_segments()` compare every run on
   the same folders (the deepest label's) and keep the tokens not all open runs share:
   PtyRAD names folders after their settings, so runs of one study differ in a token or
   two (`px_g1_c_b32_v1`, `ab_kriv_v2_ab3krim`). With unrelated runs open the labels stay
   long (little is shared); that is correct, not pretty.
6. **Keys.** Ctrl+Tab / Ctrl+Shift+Tab cycle the runs (browser convention; the analysis
   tabs are views, not documents), Ctrl+W closes the run on screen. App-scoped like the
   other inspector keys.

Benchmarks (`tools/bench_multirun.py --rounds 5`, five real runs: PSO v1 / v2 pixel, PSO v2
aberration, tBL v1, tBL v2; 25 switches per tab, median / max ms):

| branch | Overview | Object | Probe | files read | peak RSS |
|---|---|---|---|---|---|
| `dev` (re-open = old way) | 56 – 61 / 318 – 402 | 34 / 199 – 204 | 41 – 63 / 438 – 556 | 11 | 724 MB |
| `feat/inspector-multirun` | 40 – 42 / 171 – 197 | 20 – 21 / 75 – 77 | 29 / 86 – 115 | 11 | 731 MB |
| `…-dropdown` | 40 / 165 | 21 / 79 | 30 / 112 | 11 | 731 MB |
| `…-tabs` | 42 / 167 | 22 / 80 | 31 / 111 | 11 | 730 MB |
| `…-explorer` | 44 / 218 | 26 / 87 | 35 / 98 | 11 | 735 MB |

`dev` already kept read models in the cache across re-opens, so it read no more files;
switching is faster now because the views are not cleared and re-fitted. The explorer
costs ~4 ms per switch (card restyling); its thumbnail (object phase, reduced to ~160
px) takes 1.2 ms on a 21 × 639² object and is drawn 250 ms after a model is shown, not
on every step of a play. First opens are unchanged (0.2 – 0.8 s on these runs).

Compatibility matrix (several runs open; ✓ tested, ◐ partial, ? untested):

| setting | switch keeps settings | iteration carried | live follow | notes |
|---|---|---|---|---|
| recon folder, finished | ✓ | ✓ | – | |
| lone model file (no folder) | ✓ | ✓ (its one model) | – | mixed with folders ✓ |
| live run | ✓ | ✓ latest while following | ✓ on coming back | not polled in the background (decision 3) |
| folder of runs (runs panel) | ✓ | ✓ | ✓ | clicking a run adds it; the panel stays |
| different object sizes | ✓ settings; zoom re-fitted | ✓ | – | zoom is kept only for the same size |
| v1 ↔ v2 | ✓ | ✓ | – | |
| probe propagation / aberration fit open | ✓ redone for the new run | ✓ | – | a fit in flight is redone (fixed) |
| object Δ previous save | ✓ | ✓ | – | the previous model read as before |
| playing | ◐ stops on a switch | – | – | |
| many runs (> 10) | ? | | | memory bounded by the cache; switchers untested at that count |

Open questions (for the user):

- **Which switcher** (dropdown, tabs, explorer), or a mix (e.g. tabs + the explorer's
  Folder section)?
- Should each run **remember its own iteration** instead of carrying it over (decision 2)?
- Should **background live runs** be polled (slowly) so their state dots stay current?
- A **side-by-side** compare (two runs in one view, linked zoom) would be the next step
  beyond switching; worth it?

**Chosen (user, 2026-10-19): tabs + the explorer, explorer hidden by default.** Branch
`feat/inspector-multirun-tabs-explorer` (from `-tabs`): the run tabs switch runs; the
files panel (`gui/inspector/explorer.py`, View ▸ *Files*) is hidden until shown, and the
choice is remembered (`inspector/files_panel`). Opening a folder of runs shows it, since
that list is the reason to open a folder of runs (the Runs chip is gone). Hidden, it does
not follow the runs (it catches up when shown), so it costs nothing per switch. Cards
and tabs highlight the same tokens (`label_segments` compares on the same folders as
`short_labels`).

## Positions tab and object depth (session 13, 2026-10-23)

Branch `feat/inspector-positions-scatter` (from `dev` = v0.5.0), three rounds of the
user's feedback; decisions 14 – 16 above. Released as v0.5.1.

Timed on a real 128 × 128 run (`smoke_gpu/02_positivity`, 6 slices; `_draw` + paint of
the whole tab, median of 5, offscreen):

| positions tab | dots | time |
|---|---|---|
| 0.5.0 (dots, reference, arrows) | 16 384 × 2 + 16 384 segments | 52.7 ms |
| 0.5.1 default (*Max* 1024, arrow) | 1 024 | 14.0 ms |
| 0.5.1, every position | 16 384 | 41.7 ms |

One brush per dot took 509 ms for every position: the scatter caches a sprite per
brush, so the scan-order colours use 64 shared brushes. The fixed range was checked on
`donut/runs/i_acx60_dz10` (v2, 18 saved iterations): one view range for all of them.

| feature | setting | status |
|---|---|---|
| thinning | raster with `N_scan_slow × N_scan_fast` = positions | works (tests, real runs) |
| thinning | `INDICES_MODE` subset | works (raster index from the global index; unit test) |
| thinning | scan size missing or not matching | works: every k²-th position (unit test) |
| thinning / arrow | serpentine scan | untested; the arrow shows the first row only, as PtyRAD |
| reference | v2 | initial positions (`init_shifts`) |
| reference | v1 public `dev` | the first saved model (folder open); none for a single file |
| range *Scan* | no reference | the current positions ± 10 px, set when the run opens |
| axes in Å | no `dx` | the Å chip is disabled |
| positions | PtyRAD `codex/AD-affine` side branch | unsupported: the affine is left out (decision 16) |
| phase depth mean | modes, FFT, Δ previous save | works (the amplitude mean's path) |

## Response speed (2026-12-29)

Asked by the user: slow on opening files, stepping and switching chips. Decisions:

1. **Read what is on screen.** `ModelLoader.request(path, arrays)`: the phase alone for the
   overview, positions and the object's phase; the amplitude (the other half of the file)
   when the object tab shows it, or once the user stays 0.3 s on a model there
   (`COMPLETE_MS`), so the chip is usually instant. The first saved model, needed only as
   the positions' reference, is read without its object.
2. **The newest request wins.** A request for a model not being read stops all other reads
   (`h5.Cancelled`, checked every 4 MB). If it was already being read ahead, the others go on
   (playback).
3. **`h5.read_array` bypasses h5py for contiguous arrays** (offset from h5py, then plain
   reads in 4 threads). h5py's lock made every read wait for the one before. Chunked,
   compressed, external or user-block files still go through h5py.
4. **Projections belong to the model** (`ReconModel.keep`, `views.object_image`): computed in
   the read's own job for the tab on screen, counted in the cache's bytes, read-only.
   *Δ* sums and means are still taken of the voxels' differences: the difference of two
   float32 means is 4e-5 off for a small change.
5. **Same images.** 144 views of a v1 and a v2 run (every quantity, depth, field and *Δ*, the
   probe views, the propagation) rendered by v0.7.0 and by this branch: values equal within
   1.4e-6 relative, levels equal, pixels within 3 of 255.

Timings, v0.7.0 → this branch (synthetic v2 runs, 4 cores, offscreen, median, ms until
painted):

| | 40 × 799² object, 374 MB files, local disk |
|---|---|
| first open | 1084 → 353 |
| second run | 549 → 239 |
| step, cached: overview / object / positions | 60 / 49 / 58 → 33 / 20 / 32 |
| slider dragged over 5 saves | 778 → 268 |
| Amplitude / Complex / Ortho | 46 / 1600 / 614 → 19 / 84 / 172 |
| probe: Fourier / Real space | 62 / 53 → 19 / 10 |

| | 12 × 511² object, 66 MB files, sshfs with 2 ms latency and at most 110 MB/s |
|---|---|
| first open | 3739 → 1248 |
| second run | 3128 → 1016 |
| slider dragged over 8 saves | 10798 → 1965 |

A real 45-slice run (object 1035 × 1048, scanned area 719 × 732, 18 saves of 397 MB, 24 %
exact zeros in the phase) on a 32-thread workstation, local NVMe, two passes each:

| | v0.7.0 → this branch |
|---|---|
| first open | 948 → 330 (245 after the start page's warm-up) |
| step, cached: overview / object / positions | 70 / 37 / 48 → 41 / 17 / 20 |
| slider dragged over 18 saves (540 ms of it is the drag) | 3250 → 615 |
| Amplitude / Complex | 28 / 1478 → 14 / 62 |
| Ortho, first click / again | 1086 / 853 → 352 / 30 |
| probe: Fourier / Real space | 59 / 42 → 24 / 9 |

6. **Ortho levels.** `fill_mask` labelled every slice whose zeros exceed 0.2 % (a positivity
   constraint gives 24 %): now in threads, with a lookup table for `isin` and shifted ORs for
   the dilation; same levels. They are kept with the model and computed in the read's job.
7. **Closing the window** stops the reads and waits for the pool: threads left in h5py while
   Python exits crashed 6 of 7 closes made during a read (0 of 12 since).

Not measured: v0.7.0 on Windows or on the user's mount.

**Probe propagation (PR 5).** Asked by the user: draw all planes, then take the focus from them
(it only places the line). `probe.through_focus` replaces the search over 121 + 41 planes; the
sharpness is the L4 norm of PtyRAD's `probe_mask_r` and `find_focus`. First range: the sample
and max(T / 4, 4 λ/α²) on both sides. If the sharpest plane is the first or last one, the range
doubles towards it, up to max(2 T, 4 λ/α²) from the sample, then is cut back to that margin
beyond the focus. 1.5 λ/α² was too narrow: a real single-slice probe has its main focus at
-234 Å and a weaker one at -5 Å, which a range of ±122 Å took for the focus. Still open by
design: on a thick sample, a weaker focus inside the first range hides a main one outside. Planes in
4 threads, sharpness and levels in the same job. Synthetic 6 × 256² probe, 81 planes: 1.3 s →
0.09 s for the job, planes equal within 2e-7, focus within 0.1 Å of a fine search (before:
0.7 Å, the plane step). A probe defocused beyond its window (wrapped around) has no meaningful
focus either way.

Checked on 6 real runs (workstation, 128² to 512² probes, 2 to 500 Å thick): 4 to 14 times faster
(6 × 256²: 1034 → 73 ms; 6 × 512²: 4.6 → 1.2 s), planes equal within 3e-7, and the focus is the
global maximum of a dense scan in all six. In the app, first click 785 → 95 ms, longest block
56 → 22 ms; a kept result 13 ms. With a depth of focus of 5 Å and a range of 560 Å, the 81 planes
are 7 Å apart: a narrow peak could be missed there.
