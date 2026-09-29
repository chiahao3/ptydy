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

**Advanced ›** (or the fast-acbf icon on the rail) opens the **fast-acbf app**: the
calibration summary, per-aberration values and orientation with *Update Preview*,
automated refinement (all parameters, flips, scan rotation, defocus, aberrations) with its
history, and reconstruction / probe previews. Its ribbon runs tcBF / acBF and opens the
orientation, the **Configuration** (every setting) and the calibration; **‹ Data viewer**
goes back.
