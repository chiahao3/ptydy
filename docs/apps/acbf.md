# Reconstruct with fast-acbf

fast-acbf turns the open dataset into a tilt-corrected (tcBF) or aberration-corrected (acBF)
bright-field image. It is not part of `ptydy` alone: install `ptydy[acbf]` (see
[Installation](../installation.md)). A GPU is faster, a CPU works. The recordings use the
calibrated demo dataset from [Browse a dataset](viewer.md).

## 1. Run tcBF

Open a dataset in the data viewer and press **tcBF** in the ribbon. The result replaces the
virtual image, and the defocus found appears as **C10** (C10 = −defocus).

```{clip} acbf/1-tcbf
tcBF replaces the virtual image.
```

## 2. Change the defocus

Type another C10, or step it, to update the image.

```{clip} acbf/2-c10
The reconstruction changes with C10.
```

The arrow next to **tcBF** has the
defocus search and the dataset's orientation (flips and rotation).

## 3. Run acBF

**acBF** also needs the scan step, the detector pixel and the voltage. If one is missing, the
calibration opens first and the run continues when you save it.

```{clip} acbf/3-acbf
acBF replaces the virtual image.
```

## 4. Refine in the dashboard

**Advanced ›** opens the fast-acbf app: a value for each aberration, automated refinement with
a history you can go back through, and the probe next to the reconstruction.

```{clip} acbf/4-dashboard
Aberrations refined in the dashboard, then the probe and χ.
```

## Next

The aberrations and the orientation found here are saved when you **Export** the dataset. The
[user guide](../reference/guide.md) explains how to use them in PtyRAD.
