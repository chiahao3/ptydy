# Inspect a PtyRAD result

The result inspector reads the model files of PtyRAD v1 and v2 without PtyRAD installed. The recordings
show a PtyRAD v2 reconstruction of the [tBL-WSe₂ demo dataset](https://doi.org/10.5281/zenodo.15273176) of PtyRAD (twisted
bilayer WSe₂).

## 1. Open a run

Drop a `model_iter*.hdf5`, a run's output folder, or a folder of runs on the window.

```{clip} inspector/1-open
The start page, then a run opening on its overview.
```

## 2. Read the overview

Object, probe modes, the loss of every iteration and the run's settings. A job that is still
running is followed as it saves. Each run you open keeps a tab, so you can switch between runs
and compare the same view.

```{clip} inspector/2-iterations
The overview while the saved iterations play.
```

The bar at the bottom steps or plays through the saved iterations.

## 3. Look at the object

Phase, amplitude or complex; the depth sum, one slice, or orthogonal sections; the image or
its FFT.

```{clip} inspector/3-object
The object as a depth sum, one slice and orthogonal sections.
```

## 4. Look at the probe

Pick a mode in the strip below, switch to Fourier space, or propagate the probe through the
sample.

```{clip} inspector/4-probe
A probe mode in real and Fourier space, then propagated through z.
```

## 5. Fit the aberrations

**Fit aberrations** measures the probe's aberrations and shows how well they explain its
phase. **Copy as PtyRAD params** puts them in a form you can paste into a params file.

```{clip} inspector/5-aberrations
Aberration fit of a probe mode, with the fitted χ and the residual.
```

## 6. Check the positions

The refined scan positions over the object, and how far they moved.

```{clip} inspector/6-positions
Refined scan positions over the object phase.
```

## Next

Every tab and control is described in the [user guide](../reference/guide.md).
