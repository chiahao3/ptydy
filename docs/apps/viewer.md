# Browse a dataset

The data viewer shows the diffraction pattern of a scan position next to an image computed
from a virtual detector. The recordings use the
[tBL-WSe₂ demo dataset](https://doi.org/10.5281/zenodo.15273176) of PtyRAD (twisted
bilayer WSe₂), so you can follow the same steps.

## 1. Open a file

Drop a file on the window, or press **Open…** (Ctrl+O).

```{clip} viewer/1-open
The start page, then a dataset opening.
```

EMPAD `.raw`, py4DSTEM, HDF5, MATLAB, Zarr and NumPy files open directly when their layout is
clear. If it is not, a dialog asks which axis is which.

A `.raw` file carries no calibration. For scale bars in Å, open **Calibration** (Ctrl+K). For
the demo dataset, enter:

| Setting | Value |
|---|---|
| Scan step | 0.429 Å |
| Detector pixel | 0.0512 Å⁻¹ |
| Accelerating voltage | 80 kV |
| Detector rotation | −90°, with transpose (the patterns are flipped up-down) |

## 2. Look around

```{clip} viewer/2-scan-point
The diffraction pattern changes as the scan point is dragged.
```

- **Left:** the diffraction pattern at the blue marker. Drag the marker on the right image to
  move to another scan position.
- **Right:** the virtual image from the orange detector. Drag the detector on the left
  image to change it.
- The recording sets the pattern's **Display** to *Log*, which shows the weak scattering
  outside the bright-field disk.
- Under each image are its statistics and controls; the bar beside it sets the contrast.

## 3. Choose a detector

Set **Detector** to *Circle* or *Annulus* and drag its handles. The virtual image follows: while
you drag for a small dataset, when you release for one over 512 MB, like this one.

```{clip} viewer/3-detector
Point, circle and annulus detectors, and the virtual image each gives.
```

## 4. Choose a response

**Response** sets what the detector measures. With a *Circle* over the bright-field disk,
*iCoM* gives an image close to the projected potential.

```{clip} viewer/4-response
Centre-of-mass and iCoM images from a circular detector.
```

## 5. Check the FFT

**Result** in the ribbon (Ctrl+R) adds a pane with the FFT of the virtual image. With a
calibrated dataset, hover over a spot to read its spacing.

```{clip} viewer/5-fft
The FFT of the virtual image, with the spacing under the cursor.
```

## Next

- Reconstruct the dataset with [fast-acbf](acbf.md).
- Every control is described in the [user guide](../reference/guide.md).
