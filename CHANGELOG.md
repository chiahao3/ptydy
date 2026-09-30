# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.0.3] - 2026-09-30
### Added
- fast-acbf app: views of the probe (amplitude, intensity, complex), the aberration
  surface χ and the vBF image shifts (quiver) next to the reconstruction, chosen with a
  row of buttons like the data viewer's
- fast-acbf app: 3D depth mode: a stack of reconstructions and probes over C10 (slices
  and step), cached, with a slider and spin box and an orthogonal (xz / yz) view
- fast-acbf app: double-click a refinement-history row to go back to its aberrations and
  orientation; the history also lists runs started from the data viewer
- fast-acbf app: the pipeline panel on the left hides with the ribbon's *Pipeline* chip
  or Ctrl+B; the ribbon's *Controls* chip hides the controls under every view
- fast-acbf app: ∇χ view (gradient of the χ image as arrows); the shift arrows can be
  drawn in the output frame's axes or on the detector grid (orientation undone)
- fast-acbf app: arrows with heads and a controls row (length, width, most arrows)
- fast-acbf app: the ortho view has the pane controls (scaling, colour map, Auto,
  histogram), a scale bar and round handles to drag the point and the slice
- fast-acbf app: in 3D a pane's *B/C Range* row picks one brightness / contrast range
  for the stack (default) or one per slice
- fast-acbf app: in 3D χ, ∇χ and the shifts follow the slice (the depth stack returns
  them per C10); arrows keep one length scale for the stack
- fast-acbf app: the ortho view shows |ψ|, |ψ|² or complex ψ, as chosen
- Image panes: wrapped colour maps for phases, *Gray 2π* (the default for χ) and
  *Cyclic 2π* (value modulo 2π); Auto levels over a whole stack
  (`ImagePane.set_level_stack`), one magnitude range for a complex stack
### Changed
- fast-acbf app: the ribbon only goes back to the data viewer and toggles the pipeline
  panel and the controls; everything else is on the page. Mode and frame are button rows
- fast-acbf app: *Ortho View* sits next to the (shorter) slice slider and only shows in
  3D; the views keep one footer height and a fixed minimum width
- fast-acbf app: the refinement history is read-only
- Detector-frame reconstructions: the fill outside the rotated data no longer sets the
  display range
### Fixed
- fast-acbf app: the probe's scale bar used the scan step; it now uses the probe's own
  pixel, 1 / (N dk)
- Stack display ranges took the median of the per-slice ranges and clipped the
  slices with the most contrast; they now take the percentiles of all slices together
- fast-acbf app: tcBF / acBF lined up with the other rows' buttons
- Image panes: the footer no longer shrinks when the histogram is hidden (complex
  images), a long cursor value no longer widens the pane, and segment labels are never
  elided

## [0.0.2] - 2026-09-29
### Added
- Pipeline shell: an app rail on the left (one icon per pipeline app), a ribbon under the
  main menu that belongs to the app on screen, and a main menu with ptydy-wide options only
  (File, View ▸ Apps / Show ribbon / Theme, Help); Ctrl+1, Ctrl+2, … switch apps
- Data viewer app (4D-STEM browser replacing py4DGUI without py4DSTEM): blank start page
  with the drop hint, open buttons and recent files; diffraction and virtual-image panes,
  with the result pane (FFT, complex FFT, EWPC or a task's output) shown on demand
  (Ctrl+R) under the virtual image; close dataset (Ctrl+W)
- Controls next to each pane: info line, Fit / Copy / Export, statistics (mean, min, max,
  std) and the value under the cursor at [y, x], rows of buttons for the pane's choices
  (detector shape and response, scan selector and patterns, result source, scaling), the
  colour map, Auto with its percentile range, and a histogram with level handles;
  View ▸ Controls hides them. Diffraction defaults to square-root scaling; all panes to
  the gray colour map
- Virtual detectors: point, rectangle, circle and annulus with integrating, maximum,
  centre-of-mass (complex, X, Y) and iCoM responses; scan point or rectangle (sum or
  maximum) for the diffraction pattern; keyboard nudging (W A S D / I J K L, Shift for 5 px)
- Readers (`ptydy.io.open_datacube`): EMPAD / raw frames (memory-mapped, scan shape from the
  file name), py4DSTEM / emdfile HDF5 with its stored calibration, HDF5 / MATLAB v7.3 /
  Zarr / NumPy with an axis-mapping selection, RosettaSciIO formats (DigitalMicrograph,
  Medipix, blockfile); load into memory or memory-map, detector binning on load
- Flexible loader dialog (from py4D-browser-flexloader) for files with several or
  higher-dimensional arrays; raw-frames dialog for unknown layouts
- Calibration dialog: scan step or field of view, detector pixel directly or from a circle
  of known size, voltage, detector rotation and transpose
- Export of any pane as TIFF (raw values), PNG (as displayed, in its colour map) or to the
  clipboard
- Tests that pin the fast-acbf → PtyRAD probe contract (frame of coefficients and probe
  array for every flip / transpose combination)
- fast-acbf task: tcBF / acBF, orientation, defocus search, C10 and upscale in the data
  viewer's ribbon; a fast-acbf app on the rail with the dashboard (previews, aberrations,
  orientation, automated refinement and its history) and the configuration
- Task plugins through the `ptydy.plugins` entry points; they add ribbon groups and apps
- `tools/gui_smoke.py` for offscreen checks with screenshots

### Fixed
- fast-acbf dashboard showed the reconstruction and the probe transposed (a py4DGUI
  column-major `.T` left over); ptydy's GUI is now row-major everywhere

## [0.0.1] - 2026-09-29
### Added
- Initial placeholder release to register the `ptydy` package name. No functionality yet
