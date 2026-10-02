# Ptydy user guide

## The window

- **Rail (left):** one icon per pipeline app. Today: **Data viewer** and **fast-acbf**
  (Ctrl+1, Ctrl+2). Planned: experiment planner, PtyRAD plan helper, monitor, result
  inspector, simulator.
- **Ribbon (under the main menu):** the tools of the app on screen; it changes when you
  switch apps. **View ▸ Show ribbon** (Ctrl+F1) hides it.
- **Main menu:** ptydy-wide options only: **File ▸ Quit**, **View** (apps, ribbon, theme),
  **Help** (keyboard shortcuts, about).

## Opening data (Data viewer)

- **Drag and drop** a file on the window, or **Open** in the ribbon (Ctrl+O), or the buttons
  on the start page. The start page also lists recent files; all of them are under the
  arrow next to **Open ▸ Open recent**.
- EMPAD `.raw` files open directly when the file name contains the scan size
  (`..._x<cols>_y<rows>...`). Otherwise the **raw frames** dialog asks for the detector size,
  data type, header and per-frame gap (the *EMPAD preset* fills them in) and the scan shape.
- py4DSTEM / emdfile `.h5` / `.hdf5` / `.emd` files open with their calibration.
- Other HDF5, MATLAB v7.3 `.mat`, Zarr and NumPy files open directly when they hold exactly
  one 4D array. Otherwise the **flexible loader** opens (also: Open ▸ Open with flexible
  loader, Ctrl+Shift+O): pick the array on the left, give each axis a role (scan Y/X,
  detector Y/X, flattened scan with its Y × X factors, or a fixed index), check the preview,
  and Load.
- **Open ▸ Load into memory**: *Automatic* copies the data into RAM when they use less than
  half of the free memory, and memory-maps them otherwise; *Always* / *Never* force it.
  **Open ▸ Bin detector on load** sums 2 × 2 or 4 × 4 detector pixels.
- While a file opens, the start page shows its name, size and how much has been read,
  and the cursor is busy. Memory-mapped files open at once; loading into memory reads
  the whole file (on a network drive that is the slow part).
- **Close dataset** (Ctrl+W) frees the data and returns to the start page.
- **Info** shows the shape, memory use, calibration and what the reader assumed ("Reader
  notes"); the right end of the ribbon summarises the dataset.

## Browsing

- Positions are given as **[y, x]** = [row, column], row 0 at the top (the cursor value,
  the scan point, the detector centre).
- **Diffraction pane (left):** drag the virtual detector. Under the image, the **Detector**
  row sets its shape (Point, Rectangle, Circle, Annulus) and the **Response** row what it
  measures (Sum, Max, CoM (colour: hue = direction), CoM x, CoM y, iCoM). The centre and
  radius are kept when you switch shapes.
- **Virtual image pane (right):** drag the scan selector. **Scan** sets Point or Rectangle;
  for a rectangle, **Patterns** chooses whether the patterns inside it are summed or
  maximised.
- **Result pane:** **Result** (ribbon or the virtual pane's header, Ctrl+R) shows it under
  the virtual image. **Show** picks the FFT of the virtual image, its complex FFT, the EWPC
  of the diffraction pattern, or the output of a task (a task that writes there opens the
  pane).
- **Under each image:** mean, min, max and std of the image, the value under the cursor,
  and the **Display** row: scaling (Linear, Log, Sqrt; the diffraction pane starts in
  Sqrt), colour map (gray by default), **Auto**, and the histogram on the right. Drag the histogram's handles to set the levels
  (this turns Auto off); the arrow next to Auto sets the percentile range and autoscales
  once. **View ▸ Controls** in the ribbon hides all of this to give the images the space.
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
- Accelerating voltage, detector rotation and transpose (used by iCoM and fast-acbf).

## fast-acbf (tcBF / acBF)

Needs `pip install ptydy[acbf]` (PyTorch + fast-acbf); without it the ribbon shows a
disabled "Not installed" entry whose tooltip gives the install command.

In the **data viewer's ribbon** (FAST-ACBF group):

- **tcBF** reconstructs the open dataset (no calibration needed). Its arrow has *Dataset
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

**Advanced ›** (or the fast-acbf icon on the rail) opens the **fast-acbf app**.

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
    and the plain maps are in its controls (each view remembers its own). It is the χ of the probe-forming aperture: every detector pixel shows χ at its
    k *after* the orientation (flips and transpose; in the scan frame the aberrations are
    rotated too), i.e. what the probe sees.
  - **∇χ** draws the gradient of the χ image (rad·Å) as arrows on the detector grid.
  - **Shifts** draws the image shift of each bright-field pixel's vBF image as an arrow
    at the *recorded* detector pixel (before any flip or rotation). The **Axes** row
    picks the axes of the vectors: *Output frame* (what the reconstruction shifts the
    vBF images by) or *Detector grid* (flips, transpose and rotation undone; then the
    arrows are parallel to ∇χ of the detector-frame χ).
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
