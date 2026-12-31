# Reconstruct with fast-acbf

fast-acbf turns the open dataset into a tilt-corrected (tcBF) or aberration-corrected (acBF)
bright-field image. It is not part of `ptydy` alone: install `ptydy[acbf]` (see
[Installation](../installation.md)). A GPU is faster, a CPU works. The recordings use the
calibrated dataset from [Browse a dataset](viewer.md); waiting times are shortened.

## 1. Find the orientation

The detector can be flipped or rotated relative to the scan, and tcBF settles on a wrong defocus
if the orientation is wrong. If you don't know it, open the arrow next to **tcBF**, choose
**Dataset orientation…** and press **Optimize Orientation**.

Set **Focus sign** first if you know it. The same orientation turned by 180° with the opposite
defocus fits the data equally well, so the search cannot tell the two apart. This dataset was
taken overfocused.

```{clip} acbf/1-orientation
The orientation search finds that the patterns are flipped up-down.
```

## 2. Run tcBF

Press **tcBF**. The result replaces the virtual image, and the defocus found appears as **C10**
(C10 = −defocus).

```{clip} acbf/2-tcbf
tcBF replaces the virtual image.
```

## 3. Change the defocus

Type another C10, or step it, to update the image.

```{clip} acbf/3-c10
The reconstruction changes with C10.
```

## 4. Run acBF

**acBF** also needs the scan step, the detector pixel and the voltage. If one is missing, the
calibration opens first and the run continues when you save it.

```{clip} acbf/4-acbf
acBF replaces the virtual image.
```

## 5. Refine in the dashboard

**Advanced ›** opens the fast-acbf app: a value for each aberration, automated refinement with
a history you can go back through, and the probe next to the reconstruction.

```{clip} acbf/5-dashboard
Aberrations refined in the dashboard, then the probe and χ.
```

## 6. Go through the defocus

Set **Depth** to *3D* to reconstruct a range of C10 values. After changing **Slices** or **Step**,
press **Compute stack**. Drag the
**Slice** slider to go through them. **Ortho View** adds sections along the defocus axis; drag the
handles to move the point.

```{clip} acbf/6-defocus
A stack over defocus with its orthogonal sections, moving through the slices.
```

## Next

The aberrations and the orientation found here are saved when you **Export** the dataset. The
[user guide](../reference/guide.md) explains how to use them in PtyRAD.
