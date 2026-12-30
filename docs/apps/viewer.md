# Browse a dataset

The data viewer shows the diffraction pattern of a scan position next to an image computed
from a virtual detector. The screenshots use a simulated scan of a MoS₂-like monolayer.

## 1. Open a file

Drop a file on the window, or press **Open…** (Ctrl+O).

```{image} ../_static/shots/viewer/1-start.png
:alt: Start page of the data viewer
```

EMPAD `.raw`, py4DSTEM, HDF5, MATLAB, Zarr and NumPy files open directly when their layout is
clear. If it is not, a dialog asks which axis is which.

## 2. Look around

```{image} ../_static/shots/viewer/2-opened.png
:alt: A dataset open in the data viewer
```

- **Left:** the diffraction pattern at the blue marker. Drag the marker on the right image to
  move to another scan position.
- **Right:** the virtual image from the orange detector. Drag the detector on the left
  image to change it.
- Under each image are its statistics and controls; the bar beside it sets the contrast.

## 3. Choose a detector

Set **Detector** to *Annulus* and drag its handles. The virtual image follows.

```{image} ../_static/shots/viewer/3-annulus.png
:alt: Annular detector on the diffraction pattern
```

## 4. Choose a response

**Response** sets what the detector measures. With a *Circle* over the bright-field disk,
*iCoM* gives an image close to the projected potential.

```{image} ../_static/shots/viewer/4-icom.png
:alt: iCoM image from a circular detector
```

## 5. Check the FFT

**Result** in the ribbon (Ctrl+R) adds a pane with the FFT of the virtual image. With a
calibrated dataset, hover over a spot to read its spacing.

```{image} ../_static/shots/viewer/5-result-fft.png
:alt: FFT of the virtual image in the result pane
```

## Next

- No scale bar in Å? Set the scan step and detector pixel in **Calibration** (Ctrl+K).
- Reconstruct the dataset with [fast-acbf](acbf.md).
- Every control is described in the [user guide](../reference/guide.md).
