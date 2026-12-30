# Reconstruct with fast-acbf

fast-acbf turns the open dataset into a tilt-corrected (tcBF) or aberration-corrected (acBF)
bright-field image. It needs the `acbf` extra (see [Installation](../installation.md)); a GPU
is faster, a CPU works.

## 1. Run tcBF

Open a dataset in the data viewer and press **tcBF** in the ribbon. The result replaces the
virtual image, and the defocus found appears as **C10** (C10 = −defocus).

```{image} ../_static/shots/acbf/1-tcbf.png
:alt: tcBF reconstruction in the data viewer
```

Type another C10, or step it, to update the image. The arrow next to **tcBF** has the
defocus search and the dataset's orientation (flips and rotation).

## 2. Run acBF

**acBF** also needs the scan step, the detector pixel and the voltage. If one is missing, the
calibration opens first and the run continues when you save it.

```{image} ../_static/shots/acbf/2-acbf.png
:alt: acBF reconstruction in the data viewer
```

## 3. Refine in the dashboard

**Advanced ›** opens the fast-acbf app: a value for each aberration, automated refinement with
a history you can go back through, and the probe next to the reconstruction.

```{image} ../_static/shots/acbf/3-dashboard.png
:alt: The fast-acbf dashboard
```

## Next

The aberrations and the orientation found here are saved when you **Export** the dataset. The
[user guide](../reference/guide.md) explains how to use them in PtyRAD.
