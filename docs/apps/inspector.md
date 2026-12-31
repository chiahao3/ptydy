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

## 3. Look through the object

On the **Object** tab, **Ortho** shows a slice with its two depth sections. Drag the **Slice**
slider, or the round handles, to move through the sample.

```{clip} inspector/3-object
Orthogonal sections of the object, moving through the slices.
```

*Depth sum* and *Slice* show one image instead, as phase, amplitude or complex.

## 4. Check the FFT

Switch *Image* to **FFT**. **Rings** draws the convergence angle α and 2α, and the cursor reads
the spacing of a spot.

```{clip} inspector/4-fft
The FFT of the object phase with the α and 2α rings.
```

## 5. Look at the probe

See the probe in **Real space** and **Fourier space**, pick a mode in the strip below, or
propagate it through the sample.

```{clip} inspector/5-probe
The probe in real space, in Fourier space, then propagated through z.
```

## 6. Fit the aberrations

**Fit aberrations** measures the probe's aberrations and shows how well they explain its
phase. **Copy as PtyRAD params** puts them in a form you can paste into a params file.

```{clip} inspector/6-aberrations
Aberration fit of a probe mode, with the fitted χ and the residual.
```

## 7. Check the positions

The refined scan positions over the object, and how far they moved.

```{clip} inspector/7-positions
Refined scan positions over the object phase.
```

## 8. Read the figures, params and log

**Figures** shows the plots PtyRAD saved, **Params** the settings of the run, and **Log** its
whole log.

```{clip} inspector/8-files
The Figures, Params and Log tabs of the run.
```

## Next

Every tab and control is described in the [user guide](../reference/guide.md).
