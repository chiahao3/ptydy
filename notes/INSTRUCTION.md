# Ptydy user guide

## The window

- **Rail (left):** one icon per pipeline app. Today: **Data viewer**, **fast-acbf** and the
  **Result inspector** (Ctrl+1, Ctrl+2, Ctrl+3; without fast-acbf the inspector is
  Ctrl+2). Planned: experiment planner, PtyRAD plan helper, monitor, simulator.
- **Drag and drop** anywhere on the window: PtyRAD model files and output folders open in
  the result inspector, datasets in the data viewer (`ptydy <path>` does the same).
- **Ribbon (under the main menu):** the tools of the app on screen; it changes when you
  switch apps. **View ▸ Show ribbon** (Ctrl+F1) hides it.
- **Main menu:** ptydy-wide options only: **File ▸ Quit**, **View** (apps, ribbon, theme),
  **Help** (keyboard shortcuts, about).

## Opening data (Data viewer)

- **Drag and drop** a file on the window, or **Open** in the ribbon (Ctrl+O), or the buttons
  on the start page. The start page also lists recent files; all of them are under the
  arrow next to **Open ▸ Open recent** (files that are gone are dropped from the list).
  Datasets and PtyRAD outputs dropped together each open in their own app.
- EMPAD `.raw` files open directly when the file name contains the scan size
  (`..._x<cols>_y<rows>...`). Otherwise the **raw frames** dialog asks for the detector size,
  data type, header and per-frame gap (the *EMPAD preset* fills them in) and the scan shape.
- py4DSTEM / emdfile `.h5` / `.hdf5` / `.emd` files open with their calibration, and so do
  files ptydy exported (see *Exporting a dataset*).
- Other HDF5, MATLAB v7.3 `.mat`, Zarr and NumPy files open directly when they hold exactly
  one 4D array. Otherwise the **flexible loader** opens (also: Open ▸ Open with flexible
  loader ▸ **File…**, Ctrl+Shift+O, for HDF5, MATLAB, NumPy and Zarr `.zip`, or ▸ **Zarr
  folder…** for a Zarr store saved as a folder; the start page's *Flexible loader* button
  has the same two): pick the array on the left, give each axis a role (scan Y/X,
  detector Y/X, flattened scan with its Y × X factors, or a fixed index), check the preview
  (*Update preview* reads in the background), and Load. This includes the arrays of a
  NumPy `.npz` archive, of which only the one opened is read.
- A **Zarr folder** opens like a file: drop it on the window, double-click it in the files
  panel, or choose it with *Zarr folder…*. It need not end in `.zarr`. A file dialog
  cannot pick a folder, so picking its `zarr.json` (or v2 `.zgroup` / `.zarray`) in *Open*
  or *File…* opens the whole store, from its top folder.
- **Open ▸ Load into memory**: *Automatic* copies the data into RAM when they use less than
  half of the free memory, and memory-maps them otherwise; *Always* / *Never* force it.
  **Open ▸ Bin detector on load** sums 2 × 2 or 4 × 4 detector pixels.
- While a file opens, the start page shows its name, size and how much has been read,
  and the cursor is busy. Memory-mapped files open at once; loading into memory reads
  the whole file (on a network drive that is the slow part).
- **Close** (Ctrl+W) frees the data of the dataset on screen; its arrow has **Close all**.

## Several datasets open

- Every dataset you open (drop several files at once if you like) gets a **tab** above
  the images; the tab says what tells it apart from the others (EMPAD's
  `scan_x128_y128.raw` is named with its folder), its tooltip has the path, shape, size and
  whether it is in memory or memory-mapped (a transformed dataset is named
  `… · T1`, `… · T2`). Click a tab, or **Ctrl+Tab** /
  **Ctrl+Shift+Tab**, to switch; drag tabs to reorder them; **×** or **Close** (Ctrl+W)
  closes one, **Close ▸ Close all** all of them. The **+** after the tabs has the open
  menu.
- Each dataset keeps what you set up for it: the detector and the scan point, the
  images, zoom, colour map and levels, what the result pane shows, and a plugin's image
  (e.g. a tcBF in the virtual-image pane). Switching shows them again without
  recomputing anything (about 15–20 ms). Whether the result pane and the controls are
  shown is the window's, not the dataset's. A new dataset starts with a Point detector and the scan point in the middle.
- Opening a file that is open already switches to its tab; the flexible loader and the
  raw-frames dialog read it again in place of the open one. Something still being
  computed when you switch (a virtual image, a fast-acbf run) goes to its own dataset.
- **Files panel** (**View ▸ Files**, hidden until you show it; remembered): a card per
  open dataset (a thumbnail of its virtual image, its name with what differs from the
  others highlighted, scan and detector size, size, RAM or memory-mapped, ×), and under it
  a **Folder** browser of the folder of the dataset on screen that lists only the files
  ptydy reads; double-click one to open it next to the others (open ones are in bold;
  ↑ goes to the folder above, the folder button browses elsewhere).
- Every open dataset uses its memory until you close it (*Automatic* loading decides
  RAM or memory map from the memory free at the time).
- **Info** shows the shape, memory use, calibration and what the reader assumed ("Reader
  notes"); the right end of the ribbon summarises the dataset.

## Transforming a dataset

**Transform…** in the ribbon's *Dataset* group (Ctrl+T) crops, slices, sub-samples, bins,
flips, transposes or reorders the axes of the dataset on screen. The file on disk is never
changed.

- The dialog stays open next to the images. A **dashed box** on the virtual image (scan)
  and one on the diffraction pattern (detector) show the crop: drag the box or its
  handles, or type the ranges. Each axis has a **Slice** field that takes Python slices
  (`:`, `10:100`, `::2`, a single index such as `5`) and **Start / Stop / Step / Bin**.
  With a step or bin, **dots** mark the positions kept, one per pixel of the result (at
  the centre of its bin). *Bin* sums neighbours; a remainder that does not fill a bin is
  dropped.
- **Flip and transpose**: flip ↕ (rows), flip ↔ (columns) and transpose, for the scan and
  for the detector. **Axis order** (applied last) fixes data loaded with the axes in the
  wrong order (e.g. detector axes first).
- Everything refers to the dataset as it is now, applied in that order: crop / step / bin,
  then flips, then the axis order. The dialog shows the result's shape, type and size, and
  what could not be carried over to the calibration.
- **The original**: *Keep it open* (the default) puts the result in a new tab next to the
  original, so you can go back or compare (it costs the result's memory); *Replace it*
  gives the result the original's tab and frees the original's memory. After a replace,
  opening the file again reads it afresh.
- The calibration follows: the scan step and detector pixel grow with step × bin when
  rows and columns change alike (otherwise they are left as they were and the dialog says
  so); the detector orientation (rotation, transpose) follows flips and transposes, so
  CoM, iCoM and fast-acbf see the same physics. Info lists the transform under *Reader
  notes*.
- A transformed dataset exists only in memory until you export it (below).

## Exporting a dataset

**Export** in the ribbon's *Dataset* group (Ctrl+E) saves the dataset on screen (a
transformed one too) as an HDF5 file: click it and choose where (the name starts as the
dataset's, e.g. `scan_x128_y128_T1.hdf5`). The file of an open dataset cannot be
overwritten. The progress bar runs while it writes; you can keep browsing.

- **The arrow** has the options (kept for next time): **Shape** 4D (scan rows × columns ×
  detector, the default) or 3D (the scan flattened row by row); **Compression** none (the
  default; fastest, and the file is memory-mapped when opened) or gzip 1 / 4 / 9;
  **Dataset key** (where the data go in the file, `/dataset` by default); and **Include
  fast-acbf aberrations and orientation** (on by default).
- **Compression** pays only for counted data: on an EMPAD dataset (float32, 1 GB) gzip
  saves ~17 % while writing takes 15–18 s instead of 0.4 s and reading ~4 s instead of
  0.5 s; electron counts stored as integers shrink ~4× at gzip 1–4. gzip 9 is barely
  smaller than 4 and 4–14× slower to write.
- **What is saved:** the data (in their own type), the calibration (scan step, detector
  pixel, rotation and transpose, voltage, convergence angle), the reader notes, the
  transforms applied, and — when fast-acbf ran on the dataset — its aberrations (Å,
  PtyRAD's names and signs: C10 = −defocus), orientation (flips, transpose, rotation),
  maximum order and BF disk. **Opening the file** in ptydy gives the dataset back with
  its calibration; Info's reader notes say where it came from; fast-acbf starts from the
  saved aberrations (C10 in the ribbon).
- **PtyRAD** reads the file directly: `meas_params: {path: <file>, key: /dataset}`; with a
  4D file add `meas_reshape: [N_scans, Npix, Npix]` for PtyRAD 1.x (PtyRAD 2 reads 4D
  files as they are, without loading them). The file's `/ptydy/ptyrad` group lists the
  params the dataset determines (`meas_Npix`, `pos_N_scan_slow` / `_fast`,
  `pos_scan_step_size`, `meas_calibration`, `probe_kv`, `probe_conv_angle`); PtyRAD 1.x
  and 2 build the same measurements from the file as from the original `.raw`.
  fast-acbf's saved aberrations (`/ptydy/fast_acbf/aberrations`) go into PtyRAD's
  `probe_aberrations` as they are when `meas_flipT` is set to fast-acbf's flips
  (`orientation`: [flipud, fliplr, transpose]); they are not written as PtyRAD params
  yet, and the scan rotation is not translated.

## Browsing

- Positions are given as **[y, x]** = [row, column], row 0 at the top (the cursor value,
  the scan point, the detector centre).
- **Diffraction pane (left):** drag the virtual detector. Under the image, the **Detector**
  row sets its shape (Point, Rectangle, Circle, Annulus) and the **Response** row what it
  measures (Sum, Max, CoM (colour: hue = direction), CoM x, CoM y, iCoM). The centre and
  radius are kept when you switch shapes.
- **Virtual image pane (right):** drag the scan selector. **Scan** sets Point or Rectangle;
  for a rectangle, **Patterns** chooses whether the patterns inside it are summed,
  averaged (**Mean**: the sum over the number of positions, so it stays on the scale of
  one pattern as the rectangle grows) or maximised.
- **Result pane:** **Result** (ribbon or the virtual pane's header, Ctrl+R) shows it under
  the virtual image. **Show** picks the FFT of the virtual image, its complex FFT, the EWPC
  of the diffraction pattern, or the output of a plugin (a plugin that writes there opens the
  pane). The FFT and EWPC of a non-square image are padded to a square first, so both
  axes have the same k step and the scale bar holds in every direction.
- **Beside each image:** the histogram of the values drawn, on a numbered axis (in log₁₀
  or √ units when that scaling is drawn). Drag its handles to set the levels (this turns
  Auto off).
- **Under each image:** mean, min, max and std of the image, the value under the cursor,
  and the controls, a row each: the pane's own, then the **Display** row: scaling (Linear,
  Log, Sqrt; the diffraction pane starts in Sqrt; on an image with negative values, e.g. a
  background-subtracted pattern, Sqrt clips them at 0 and Log six decades below the
  maximum), colour map (gray by default) and **Auto**, whose arrow sets the percentile
  range and autoscales once. **View ▸ Controls** in the ribbon hides them to give the
  images the space; the histogram stays.
- **Reciprocal space under the cursor:** on a calibrated diffraction pattern, and on the
  FFT of a calibrated virtual image, the readout adds a line with **|k|** in Å⁻¹, the
  spacing **d = 1/|k|** in Å and the scattering angle in **mrad** (θ = λ|k|, the small-angle conversion PtyRAD and py4DSTEM use). The
  pattern's |k| is measured from its centre (see *Calibration*), the FFT's from zero
  frequency. The other unit needs the accelerating voltage: without it only the
  calibrated one is shown.
- **Header of each image:** **Fit** shows the whole image, **Copy** copies it as displayed,
  **Export** saves it as TIFF (raw values, float32; complex images as two pages) or PNG
  (as displayed, in its colour map).
- **Keyboard** (while the data viewer is on screen): W A S D moves the detector, I J K L
  the scan selector; hold Shift for 5 px.
- Small datasets (< 512 MB) update while you drag; larger ones when you release.

## Calibration

**Calibration** in the ribbon (Ctrl+K):

- Scan step (Å or nm) or the field of view.
- Detector pixel (Å⁻¹, nm⁻¹ or mrad). To calibrate from a feature of known size, first draw
  a **Circle** detector over it (the bright-field disk for a known convergence angle, or a
  Bragg ring), then enter its size and press *Set pixel from circle*.
- Pattern centre (k = 0, for the cursor's |k| / mrad): **Detector centre** (pixel
  N // 2, as in an FFT; the default), or a pixel [y, x]. *Set centre from circle* takes
  the centre of the Circle (or Annulus) detector: draw it on the bright-field disk.
  Crops, bins and flips carry it; a scan/detector swap resets it to the detector centre.
- Accelerating voltage ("not set" clears it), detector rotation and transpose (used by iCoM
  and fast-acbf).
- **OK** changes only the fields you edited. Units the dialog does not list (a file's own,
  e.g. µm) are offered as they are.
- Each space is either calibrated (a length, Å⁻¹ or mrad) or not (pixels), kept with the
  dataset and saved with an export; a pixel size of exactly 1 is a value like any other.
  Binning and transforms carry it; a scan/detector swap swaps it.

## fast-acbf (tcBF / acBF)

Not part of a plain `pip install ptydy`, because it needs PyTorch: install
`pip install "ptydy[acbf]"` (recommended; see the README). Without it the ribbon shows
*Not installed…*, which opens the install commands.

In the **data viewer's ribbon** (FAST-ACBF group):

- **tcBF** reconstructs the open dataset (no calibration needed: on an uncalibrated
  dataset the result is shown in pixels, and the dataset's calibration is left as it is).
  Its arrow has *Dataset
  orientation…* (flips, transpose, scan rotation, with automatic optimisation), *Coarse
  defocus search*, *Refine defocus* and *Reset aberrations*.
- **acBF** needs the scan step, detector pixel and voltage; if they are missing the
  calibration opens first and the run continues after you save it. Its arrow opens the
  calibration.
- **C10**: the current defocus (-df). Type a value (Enter) or step it to update the
  reconstruction. **⚙** sets the C10 step and the upscale factor.
- The maximum convergence angle comes from a **Circle** detector if you drew one, otherwise
  it is detected from the mean diffraction pattern. A new dataset resets the detector to
  Point for this reason.
- Results appear in the virtual-image pane, titled with the method (or in the result pane,
  per the configuration's output target).
- **Speed.** PyTorch and fast-acbf load in the background after ptydy starts (and the GPU
  is prepared once a dataset is open), so the first run starts quickly; set the
  environment variable `PTYDY_NO_PRELOAD=1` to skip this (e.g. to browse data on a
  machine with little memory). Without a Circle detector, the first run (or the fast-acbf
  app) first averages the diffraction patterns of the dataset to find the BF disk, once
  per dataset (*Averaging the diffraction patterns…* with a progress bar). Later runs
  reuse the solver; changing the upscale factor does too, while a new detector circle,
  calibration or maximum order rebuilds it. The progress bar in the status bar runs while
  a job is going.

- **Several datasets open.** Each dataset keeps its own fast-acbf settings, results,
  history and the C10 / upscale in the ribbon; switching tabs in the data viewer brings
  them back, and a C10 step on a dataset you return to reuses its solver (no rebuild).
  A solver keeps a copy of its dataset in memory, so those of datasets not on screen
  are kept up to a quarter of the computer's memory (at most four; the one used longest
  ago goes first, and is rebuilt when needed; `PTYDY_ACBF_SOLVER_CACHE_GB` sets the
  amount, 0 keeps none). One run at a time: while one runs the controls stay off, on
  any tab; its result goes to its own dataset.
- **Using the aberrations in PtyRAD.** fast-acbf shows the aberrations in the detector
  frame: with PtyRAD's `meas_flipT` set to its flips [flipud, fliplr, transpose], they are
  PtyRAD's `probe_aberrations` as they are (checked against PtyRAD 1.x and 2). tcBF
  measures C10, C12 and the azimuths of C21 / C23 well but misreads odd-order magnitudes
  (about half of them in tests); refine those in acBF mode. The refinement can end in a
  different optimum depending on the starting C10: try a few and keep the sharpest.

**Advanced ›** (or the fast-acbf icon on the rail) opens the **fast-acbf app**. It has
no tabs of its own: it shows the dataset on screen in the data viewer.

- **Pipeline** (left panel): calibration summary with *Edit Calibration* and
  *Configuration* (every setting), per-aberration values and orientation with *Update
  Preview*, automated refinement (all parameters, flips, scan rotation, defocus,
  aberrations) and the **refinement history**. The history cannot be edited;
  **double-click a row** to go back to its aberrations and orientation (the preview
  updates and a "Restored #n" row is added). Show or hide it with the ribbon's
  **Pipeline** chip or Ctrl+B.
- **Mode** tcBF / acBF and **Frame** scan / detector of the reconstruction. In the
  detector frame the rotated image has an empty border; it is left out of the display
  range.
- **Show** picks the second view: probe amplitude |ψ|, intensity |ψ|², complex ψ
  (brightness = amplitude, hue = phase), the aberration surface **χ**, its gradient
  **∇χ**, or **Shifts**.
  - **χ** is drawn modulo 2π in gray (*Gray 2π*); *Cyclic 2π* (seamless phase wraps)
    and the plain maps are in its controls (each view remembers its own). It is the χ of the probe-forming aperture on the output frame's own k grid: in the
    *Detector* frame it is PtyRAD's χ after `meas_flipT` = the flags (the same array the
    inspector fits for a PtyRAD run, so coefficients and pictures port both ways); in the
    *Scan* frame the aberrations are rotated with the scan, like the image. The probe
    views are on the same grid.
  - **∇χ** draws the gradient of the χ image (rad·Å) as arrows on the χ image's axes.
  - **Shifts** draws the image shift of each bright-field pixel's vBF image as an arrow
    at the *recorded* detector pixel (before any flip or rotation). The **Axes** row
    picks the axes of the vectors: *Output frame* (what the reconstruction shifts the
    vBF images by) or *Detector grid* (flips, transpose and rotation undone; then the
    arrows are parallel to ∇χ of fast-acbf's χ on the raw detector grid).
  - The arrows' **Length**, **Width** and the most arrows drawn (**Max**) are in the
    controls under the arrows.
- **Depth 3D** reconstructs a stack over C10: *Slices* values *Step* Å apart, centred on
  the current C10 (*Compute stack*; the stack is kept until the aberrations, orientation,
  mode, frame, upscale, slices or step change). The **Slice** slider or spin box steps
  through the reconstruction and every side view at that C10 (probe, χ, ∇χ, shifts).
  All slices share one brightness / contrast range by default (the Auto percentiles of
  all slices together); a pane's **B/C Range** row (3D only) switches to one range per
  slice. Arrows keep one length scale for the stack, so they grow away from focus.
  **Ortho View** (next to the slider) adds xz (below) and yz (beside) sections of the
  reconstruction and of the chosen probe view (|ψ|, |ψ|² or ψ): drag the
  round handle in the slice to move the point, the one in a section to move that axis
  and the slice. The ortho view has the same controls as the other views (scaling,
  colour map, Auto, histogram; one range for the stack) and a scale bar. With
  zero-insert upscaling the tcBF slice at C10 ≈ 0 is mostly empty: without defocus there
  are no shifts to fill the inserted pixels.
- The ribbon: **‹ Data viewer** goes back; under **View**, **Pipeline** shows or hides the
  left panel and **Controls** the statistics and display controls under every view (as in
  the data viewer).

## Result inspector (PtyRAD outputs)

Reads the model files of **PtyRAD v1** (1.x) and **PtyRAD v2** (the rewrite; the
latest tag, 2.0.0.dev13) without needing PtyRAD installed; the header says which format a
file is. Files of the private v2 development builds (October and November 2026)
still open, with a note on the Overview; that support will be removed.

**phaser** state files (`iter*.h5`) and output folders open the same way (simple support):
object, probe, positions against the initial scan, loss, propagation, aberration fit, playback.
phaser saves no log there, so *Log* is empty, a run
is *Finished* (its `finished` file) or *Saved outputs*, and the convergence angle is measured
from the probe. A slice's phase is wrapped to ±π. The TIFF / SVG images phaser saves are not
listed under *Figures*.

phaser does not save its plan (the settings) by itself. *Params* shows it when the plan's YAML
is in the output folder, or when this hook in the plan saved it in the state files (as
`plan_yaml` in the JSON of `probe/meta`):

```yaml
post_init:
  - {type: 'save_plan:attach_plan', path: /absolute/path/of/this/plan.yaml}
```

```python
# save_plan.py, in a folder on PYTHONPATH
from pathlib import Path
from frozendict import frozendict

def attach_plan(args, props):
    state = args['state']
    text = Path(props['path']).expanduser().read_text()
    state.probe.meta = frozendict(state.probe.meta, plan_yaml=text)
    return args['data'], state
```

Update `path` when you copy or rename a plan; otherwise the old plan is saved.

- **Open:** drop a `model_iter*.hdf5`, a run's output folder, or a folder of runs (an
  `output/` folder, a hypertune study) on the window; or **Open ▸ Model file…** (Ctrl+O)
  / **Folder…** (Ctrl+Shift+O) / **Recent**. A dropped model file opens its whole folder
  at that iteration. A folder of runs (runs up to four levels down, e.g. a study laid out
  as case / version / run) lists them in the **Files** panel's *Folder* section (state,
  iteration, loss); click one to open it. The list is read in the background (the panel
  says so); the newest run opens when it is in, unless you opened another run meanwhile.
- **Several runs:** each run you open stays open, one **tab** per run under the ribbon
  (the tab names what differs between the open runs, e.g. `v1` / `ab3krim`; the tooltip
  has the path and state; drag to reorder, × or **Ctrl+W** to close, **+** to open more,
  *Close ▸ Close all runs*). **Ctrl+Tab** / **Ctrl+Shift+Tab** go through them. Switching
  keeps the tab you are on, every view's settings (quantity, mode, colour map, scaling,
  levels) and the zoom (for images of the same size), and the iteration: the latest
  stays the latest, otherwise the same iteration or the nearest saved one. Runs read
  once are switched to at once. A live run in the background catches up when you come
  back to it.
- **Files panel** (**View ▸ Files**, hidden until you show it; remembered): a card per
  open run with a thumbnail of its object phase, its full name (the differing parts
  highlighted), state and iteration; and, when a folder of runs was opened, that
  folder's runs below (the panel then shows itself).
- **Header:** format, state (**● Running**, **Finished**, **No progress** (the log has
  not changed for a while), **Failed** (a traceback after the last iteration), **Saved
  outputs** (no log)), iteration / planned with a progress bar, loss, time per
  iteration (wall clock, from the log's time stamps; the tooltip has PtyRAD's compute
  time), time left, last change.
- **Iteration bar (bottom):** ⏮ ◀ / ▶ (Play) / ▶| ⏭, the slider over the saved
  iterations, speed, *Loop*. Keys: ← → (previous / next save), Home / End, Space
  (play / pause). Playing waits for each model to be read; models are kept in memory
  (a quarter of the RAM at most, `PTYDY_CACHE_MB` to change it), so the second pass is
  instant. **● Follow latest** (while the job runs) shows each new model as soon as it
  is saved; stepping back turns it off.
- **Live jobs:** the folder is checked every 2 s while the job runs (15 s otherwise) for
  new models, figures and log lines; the loss curve and the log follow every iteration
  even between saves. Before the first save, the dashboard says when it is due and shows
  the settings from the params file. **Refresh** (F5) checks at once.

Tabs:

- **Overview** (the dashboard): object phase (depth sum, scanned area), probe |ψ| with
  one thumbnail per mode and its share of the intensity, the loss of every iteration so
  far (dots: saved iterations; click to go to one), and the run's facts. **Open ›** on a
  tile goes to its tab.
- **Object:** *Show* phase / amplitude / complex (hue = phase); *Mode* Σ weighted (by the
  occupancies) or one mode; *Depth* projection (phase: sum or mean; amplitude: mean,
  the default, or product, what the beam sees, as PtyRAD's `obja_zmean` / `obja_zprod`;
  complex: product; each quantity keeps its own choice) / slice / **Ortho** (xy slice with xz and yz sections; drag the round
  handles). Slice and Ortho add a **Slice** slider with the slice's depth from the
  entrance (z = i·dz to (i+1)·dz); it and the ortho handles follow each other. *Field* scanned area (PtyRAD's `*_crop` box) / full object, Image / FFT, and
  **Δ previous save** (what changed since the iteration saved before). On the FFT the
  cursor readout adds |k| in Å⁻¹ from zero frequency, d = 1/|k| in Å and the angle in
  mrad (from the run's beam energy), and a **Rings** row (only while the FFT is shown) draws the
  convergence semi-angle **α** and **2α** as dashed circles at k = α/λ and 2α/λ, each
  toggled on its own (off by default; the tooltip gives k and d). They need the run's
  convergence angle and beam energy.
- **Probe:** *Space* real / Fourier (Fourier views open zoomed to the aperture; *Fit*
  shows the whole window); *Show* amplitude / intensity / phase / complex (the Fourier
  phase is shown as PtyRAD shows it, −arg ψ(k), which reads as χ; blank outside the
  aperture); pick a mode (or *Σ all*, the incoherent sum) in the strip below. The sum has
  no phase: Phase or Complex on *Σ all* shows the strongest mode. Each space and
  quantity keeps its own display (scaling, colour map, Auto, levels): a phase opens
  linear on a wrapped map (cyclic in real space, gray 2π in Fourier space), and the
  amplitude's settings come back when you return to it.
  *View ▸ Propagate (3D)* (or **Propagate probe** in the ribbon) shows the probe through z
  as orthogonal sections; *Auto* picks a range covering the sample and the focus, found
  by the L4 sharpness; the entrance-plane C10 = −z of the focus. The **Plane** slider
  steps through z (it opens at the focus and shows z and the distance from it). On the
  sections the sample is shaded, its *entrance* (z = 0) and *exit* (z = thickness)
  dashed, and the *focus* solid, labelled on xz; **Sample & focus** turns them off.
  **Aberrations ›** (or **Fit aberrations**) fits χ to a mode; *Order*, *Mode* and
  *Aperture* sit above two tabs. **Fit**: the coefficients (Krivanek C10, C12a/b, ...,
  in Å, with magnitude and angle), the phase RMS and fidelity, the probe offset. Below,
  the **saved probe** −arg ψ(k) (the fitted mode, tilt and global phase removed: what χ
  is fitted to) is always shown next to
  **Fitted χ** (same colours, modulo 2π) or the **Residual** (fitted − saved, wrapped; red: χ above the saved phase);
  both have a colour bar and the value under the cursor in rad. The residual is drawn
  on a fixed symmetric range, white = 0: *±π/4* (Rayleigh's quarter wave; default),
  *±π* or *±0.1*. The line under the maps gives the intensity-weighted residual RMS σ,
  exp(−σ²) (≈ the Strehl ratio) and the share of the aperture intensity within ±π/4,
  and whether σ is below the Maréchal limit (0.45 rad = λ/14 of wavefront: χ explains
  the phase) or above it (a higher order, another mode, or not a pure phase plate);
  **Copy as PtyRAD params** gives `probe_aberrations: {...}` for a params file (v1
  `init_params.probe_aberrations`, v2 `probe.init.aberrations`). The fit always
  removes the global phase φ0 and the tilt C01 (the probe's offset from the window
  centre, a phase ramp across k: on a probe that drifted a few Å off centre it turns
  χ's rings into dense stripes); **Show tilt & φ0** is for display only: it lists
  C01a / C01b (x / y offset, Å) and φ0 in the table and adds them back to both maps
  (the saved probe as saved, and χ + tilt − φ0); the residual and the PtyRAD params
  never include them. For a v2 *parametric* probe the coefficients PtyRAD optimised
  are shown next to the fit. **Track** (fitted when the tab opens; *Track again* after
  new iterations): the signed Cartesian coefficients against iteration, one plot per
  radial order up to *Show order* (2 by default; b parts dashed, the shown iteration
  marked, click a legend entry to hide it). They are fitted at *Order* (the Fit
  table's values) or at *Show order* if higher: a lower fit order leaks the missing
  terms into the lower ones and can flip their signs.
- **Positions:** the shape of the reconstructed scan: the probe positions as dots over
  the object phase, coloured by scan order (dark to bright, first to last), with a red
  arrow from the first position to the 10th (the fast-scan direction), as PtyRAD's
  scan-position figure; with the reference shown, PtyRAD's colours instead (initial
  blue C0, optimised orange C1). The dots are probe centres (PtyRAD's figure plots the
  windows' top-left corners, half a probe up and left). A dense scan is thinned to every k-th row and column (at most
  **Max** dots, 1024 by default; the footer says which); **Size** sets the dots' size.
  **Positions** hides the dots and the arrow, **Reference** shows where they started
  (v2 stores the initial positions, for v1 the first saved model is the reference),
  **Over the object phase** the image. **Axes** in object px or Å. **Range**: *Scan*
  (the reference positions ± 10 px, as PtyRAD) or *Object* (the whole canvas); the view
  stays put while you step through the iterations, so a drift or an affine distortion
  shows against a fixed frame. The footer gives the RMS / largest / mean displacement
  from the reference, in the axes' unit.
- **Figures:** *Saved by PtyRAD*: the summary PNGs in the folder, for the iteration on
  screen (the latest saved at or before it). *Draw with PtyRAD*: PtyRAD's own plotting
  functions (loss, convergence dashboard, probe modes, positions, tilts, learning rates,
  slice thickness, aberration trajectories) drawn now from the model on screen; needs
  PtyRAD installed.
- **Metadata:** everything in the file as a tree: summary, parameters, run and components (v2)
  or model attributes (v1), histories, provenance, and the raw HDF5 listing (read when
  expanded). Type in the filter (e.g. `kv`, `niter`, `lr`); right-click to copy a value,
  its path, or a section as JSON.
- **Params:** the params file PtyRAD copied into the folder, as written (comments kept),
  or *Saved in the model*: the validated params in the model file (defaults filled in; for
  v2 the YAML text PtyRAD stored).
  Line numbers; find with the field on the right (Enter: next, Shift+Enter: previous).
- **Log:** the whole PtyRAD log with line numbers, following the job (it stays at the end
  if you are there); find as in Params; an error after the last iteration is shown in red.
  The device the job ran on (GPU name, CPU, region mode) is read from the log and shown
  in the Overview's run facts.

**Ribbon ▸ View ▸ Controls** hides the controls under the images; **Files** shows or hides
the files panel. Images export as in the data viewer (Export in each pane's header).

## Writing a plugin

An **app** is an entry on the rail. A **plugin** is a Python module that adds apps to the
rail, or controls to the data viewer. For your own use, one file is enough. Save this as
`~/.ptydy/ptydy_plugins/hello.py` and restart ptydy; *Hello* appears on the rail:

```python
from PySide6 import QtWidgets

from ptydy.gui.apps import PipelineApp


class App(PipelineApp):
    app_id = "hello"
    title = "Hello"

    def __init__(self):
        super().__init__()
        self.label = QtWidgets.QLabel("Hello from my app")
        QtWidgets.QVBoxLayout(self).addWidget(self.label)
        group = self.ribbon.add_group("hello", "Hello")
        group.add_button("Greet", lambda: self.label.setText("Nice to meet you"))
```

To work with the open dataset, define `Plugin` instead of `App`. ptydy creates it with the
data viewer as `host`:

```python
class Plugin:
    plugin_id = "mean_pattern"
    display_name = "Mean pattern"

    def __init__(self, host):
        self.host = host
        group = host.add_ribbon_group("mean_pattern", "Mean pattern")
        group.add_button("Show", self.show)

    def show(self):
        if self.host.datacube is not None:
            mean = self.host.datacube.data.mean(axis=(0, 1))
            self.host.set_result_image(mean, title="Mean pattern")
```

To share a plugin, put the module in a pip package as `ptydy_plugins/<name>/`, and leave
`ptydy_plugins` itself without an `__init__.py`. A plugin that fails to load is named in the
data viewer's ribbon, with the error as the tooltip. `PTYDY_NO_PLUGINS=1` starts ptydy
without plugins. The full contract is at the top of
[src/ptydy/gui/plugins.py](https://github.com/chiahao3/ptydy/blob/main/src/ptydy/gui/plugins.py).

Plugins run with your permissions, like any Python code: install only those you trust.
