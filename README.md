# Ptydy

*A PtyRAD studio. Pronounced "tidy".*

![Ptydy: virtual detectors, orientation search, tcBF through defocus and a PtyRAD result](assets/demo.gif)

*A defocused twisted bilayer WSe2 scan ([Science 389, 423 (2025)](https://doi.org/10.1126/science.adw7751);
[data](https://doi.org/10.5281/zenodo.15283331)): virtual detectors, the orientation search, a GPU tcBF
reconstruction and its stack through defocus, then the
[PtyRAD](https://github.com/chiahao3/ptyrad) reconstruction with its slices, FFT, probe,
figures, params and log. Long computations are cut.*

Ptydy is a desktop program that brings the PtyRAD ecosystem together in one window, so the
steps of a ptychography workflow share their settings instead of being copied between tools
by hand.

> **Early development (0.7.2).** Expect the interface to change between releases.

## Apps

Pick an app on the rail at the left; its tools appear in the ribbon under the main menu.

| App | What it does | Status |
|---|---|---|
| **Data viewer** | Browse 4D-STEM data: virtual detectors, centre of mass, iCoM, FFT and EWPC; calibrate, crop, bin and export | available |
| **fast-acbf** | GPU tcBF / acBF reconstruction with automated defocus, orientation and aberration refinement, and 3D depth stacks | available |
| **Result inspector** | PtyRAD results (v1 and v2) and phaser state files: object, probe, positions, loss and log over the iterations; follows running jobs and keeps several runs open | available |
| Experiment planner | Dose, probe overlap, sampling and the expected result | planned |
| PtyRAD plan helper | Build and check reconstruction settings, submit jobs | planned |
| Dataset simulator | Simulated datasets with known ground truth | planned |

**Datasets it reads:** EMPAD `.raw`, py4DSTEM / emdfile HDF5, any HDF5, MATLAB v7.3, Zarr or
NumPy array (you map the axes), and DigitalMicrograph, Medipix and blockfile through
RosettaSciIO. Files that don't fit in memory are memory-mapped.

## Installation (from source)

```sh
conda create -n ptydy python=3.12
conda activate ptydy
git clone https://github.com/chiahao3/ptydy.git
cd ptydy
pip install -e ".[all]"   # or ".[acbf]" for fast-acbf only, "." for the browser alone
```

For GPU reconstructions, install the PyTorch build that matches your CUDA version first
(and torchvision from the same index), e.g.
`pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126`.

Optional extras: `acbf` (fast-acbf + PyTorch), `zarr`, `rsciio` (DigitalMicrograph,
Medipix, ...), `dev` (tests, lint, build).

## Usage

```sh
ptydy                       # then drop a dataset on the window
ptydy path/to/scan_x128_y128.raw
ptydy path/to/ptyrad/output/run_folder    # or a model_iter*.hdf5: the result inspector
```

See [notes/INSTRUCTION.md](notes/INSTRUCTION.md) for every control and feature. The
`ptydy.io` readers also work from scripts:

```python
from ptydy.io import open_datacube

dc = open_datacube("scan_x128_y128.raw")      # DataCube: data[scan_y, scan_x, det_y, det_x]
dc = open_datacube("data.mat", dataset="/dp", scan_shape=(64, 64))
```

## Development

See [PLAN.md](PLAN.md) (state, next actions, architecture, decisions, gotchas),
[notes/dev](notes/dev) (design notes) and [RELEASING.md](RELEASING.md).
The GIF above is recorded by a script: [notes/dev/recording_gifs.md](notes/dev/recording_gifs.md).

```sh
QT_QPA_PLATFORM=offscreen pytest -q
ruff check src tests tools
```

Tests marked `data` need real files and skip without them: `PTYDY_TEST_DATA` is a folder of
datasets (default: the folder holding the repository), `PTYDY_TEST_RUNS` a folder of PtyRAD
output folders, sorted into `v1/` and `v2/`.

## License

LGPL-3.0. See [LICENSE](LICENSE).
