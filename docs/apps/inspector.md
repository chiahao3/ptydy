# Inspect a PtyRAD result

The result inspector reads the model files of PtyRAD v1 and v2 without PtyRAD installed. The
screenshots show synthetic output folders.

## 1. Open a run

Drop a `model_iter*.hdf5`, a run's output folder, or a folder of runs on the window.

```{image} ../_static/shots/inspector/1-start.png
:alt: Start page of the result inspector
```

## 2. Read the overview

Object, probe modes, the loss of every iteration and the run's settings. A job that is still
running is followed as it saves. Each run you open keeps a tab, so you can switch between runs
and compare the same view.

```{image} ../_static/shots/inspector/2-overview.png
:alt: Overview of a run
```

The bar at the bottom steps or plays through the saved iterations.

## 3. Look at the object

Phase, amplitude or complex; the depth sum, one slice, or orthogonal sections; the image or
its FFT.

```{image} ../_static/shots/inspector/3-object.png
:alt: Object phase
```

## 4. Look at the probe

Pick a mode in the strip below, switch to Fourier space, or propagate the probe through the
sample.

```{image} ../_static/shots/inspector/4-probe.png
:alt: Probe amplitude
```

## 5. Fit the aberrations

**Fit aberrations** measures the probe's aberrations and shows how well they explain its
phase. **Copy as PtyRAD params** puts them in a form you can paste into a params file.

```{image} ../_static/shots/inspector/5-aberrations.png
:alt: Aberration fit of a probe mode
```

## 6. Check the positions

The refined scan positions over the object, and how far they moved.

```{image} ../_static/shots/inspector/6-positions.png
:alt: Scan positions over the object phase
```

## Next

Every tab and control is described in the [user guide](../reference/guide.md).
