# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]
### Added
- 4D-STEM browser replacing py4DGUI without py4DSTEM: diffraction, virtual image and
  result panes; activity rail with Dataset, Detectors and Display panels; themes
- Virtual detectors: point, rectangle, circle and annulus with integrating, maximum,
  centre-of-mass (complex, X, Y) and iCoM responses; scan point or rectangle (sum or
  maximum) for the diffraction pattern; keyboard nudging (W A S D / I J K L, Shift for 5 px)
- Result pane: windowed FFT (magnitude or complex) of the virtual image, EWPC of the
  diffraction pattern, or an image produced by a task
- Readers (`ptydy.io.open_datacube`): EMPAD / raw frames (memory-mapped, scan shape from the
  file name), py4DSTEM / emdfile HDF5 with its stored calibration, HDF5 / MATLAB v7.3 /
  Zarr / NumPy with an axis-mapping selection, RosettaSciIO formats (DigitalMicrograph,
  Medipix, blockfile); load into memory or memory-map, detector binning on load
- Flexible loader dialog (from py4D-browser-flexloader) for files with several or
  higher-dimensional arrays; raw-frames dialog for unknown layouts
- Calibration dialog: scan step or field of view, detector pixel directly or from a circle
  of known size, voltage, detector rotation and transpose
- Export of any pane as TIFF (raw values), PNG (as displayed) or to the clipboard
- fast-acbf task (ported from py4D-browser-fast-acbf 0.5.1): Simple Menu toolbar, Advanced
  Dashboard, configuration and refinement, plus a rail panel with one-click tcBF / acBF
- Task plugins through the `ptydy.plugins` entry points
- `tools/gui_smoke.py` for offscreen checks with screenshots

## [0.0.1] - 2026-09-29
### Added
- Initial placeholder release to register the `ptydy` package name. No functionality yet
