# Ptydy user guide

## Opening data

- **Drag and drop** a file on the window, or **File ▸ Open** (Ctrl+O). Recent files are in
  **File ▸ Open recent**.
- EMPAD `.raw` files open directly when the file name contains the scan size
  (`..._x<cols>_y<rows>...`). Otherwise the **raw frames** dialog asks for the detector size,
  data type, header and per-frame gap (the *EMPAD preset* fills them in) and the scan shape.
- py4DSTEM / emdfile `.h5` / `.hdf5` / `.emd` files open with their calibration.
- Other HDF5, MATLAB v7.3 `.mat`, Zarr and NumPy files open directly when they hold exactly
  one 4D array. Otherwise the **flexible loader** opens (also: File ▸ Open with flexible
  loader, Ctrl+Shift+O): pick the array on the left, give each axis a role (scan Y/X,
  detector Y/X, flattened scan with its Y × X factors, or a fixed index), check the preview,
  and Load.
- **File ▸ Load into memory**: *Automatic* copies the data into RAM when they use less than
  half of the free memory, and memory-maps them otherwise; *Always* / *Never* force it.
  **File ▸ Bin detector on load** sums 2 × 2 or 4 × 4 detector pixels.
- The **Dataset** panel (rail, top icon) shows the shape, memory use, calibration and what
  the reader assumed ("Reader notes").

## Browsing

- **Diffraction pane (left):** drag the virtual detector. Its shape and response are in the
  **Detectors** panel and the **Detector** menu: Point, Rectangle, Circle, Annulus;
  Integrating, Maximum, CoM (colour: hue = direction), CoM X, CoM Y, iCoM. The centre and
  radius are kept when you switch shapes.
- **Virtual image pane (middle):** drag the scan selector (Point, or Rectangle to sum or take
  the maximum of the patterns inside it).
- **Result pane (right):** FFT of the virtual image, its complex FFT, the EWPC of the
  diffraction pattern, or the output of a task (**Result** menu).
- **Keyboard:** W A S D moves the detector, I J K L the scan selector; hold Shift for 5 px.
- **Display** panel: linear / log / square-root scaling and the autoscale range per pane.
  Editing the levels in a histogram turns autoscale off for that pane; *Autoscale now*
  applies it once.
- Small datasets (< 512 MB) update while you drag; larger ones when you release.

## Calibration

**Tasks ▸ Calibration** (Ctrl+K) or the Dataset panel:

- Scan step (Å or nm) or the field of view.
- Detector pixel (Å⁻¹, nm⁻¹ or mrad). To calibrate from a feature of known size, first draw
  a **Circle** detector over it (the bright-field disk for a known convergence angle, or a
  Bragg ring), then enter its size and press *Set pixel from circle*.
- Accelerating voltage, detector rotation and transpose (used by iCoM and fast-acbf).

## fast-acbf (tcBF / acBF)

Needs `pip install ptydy[acbf]` (PyTorch + fast-acbf). Open the **fast-acbf** panel on the
rail:

- **tcBF / acBF** run the Simple Menu reconstruction on the open dataset. tcBF works without
  calibration; acBF needs the scan step, detector pixel and voltage (it opens the
  calibration if they are missing).
- The maximum convergence angle comes from a **Circle** detector if you drew one, otherwise
  it is detected from the mean diffraction pattern. A new dataset resets the detector to
  Point for this reason.
- **Show the Simple Menu toolbar** adds the compact toolbar (orientation, defocus search,
  C10 stepping, upscale). **Advanced Dashboard** has previews, per-aberration overrides and
  automated refinement; **Configuration** has every setting.
- Results appear in the virtual-image or result pane (Configuration ▸ output target).

## Exporting

**File ▸ Export ▸ (pane)**: TIFF with the raw values (float32; complex images as two
pages), PNG as displayed (greyscale or colour), or copy to the clipboard.
