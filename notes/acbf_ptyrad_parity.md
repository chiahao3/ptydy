# fast-acbf ↔ PtyRAD aberration parity (2026-10-22)

Branch `test/acbf-ptyrad-parity` (from c074da2). The question: can the aberrations fast-acbf
reports go into PtyRAD unchanged? The hypothesis: fast-acbf reports them in the detector
frame (flips and transpose act on its k grid only; the rotation on the scan), and PtyRAD
takes `probe_aberrations` in the detector frame after `meas_flipT` (it flips the data and
rotates the scan pattern). Test: `tests/fast_acbf_task/test_ptyrad_parity.py`.

## Answer

**Yes.** With fast-acbf's flags (flipud, fliplr, transpose) set to PtyRAD's `meas_flipT`, its
detector-frame coefficients are PtyRAD's `probe_aberrations` (1.x) /
`model.probe.init.aberrations` (2): the same names, signs and azimuths, no remap. Its
`rotation_deg` is not part of them.

## Evidence

1. **Same χ (code).** fast-acbf's basis = PtyRAD's (Krivanek Cartesian, `exp(-iχ)`, k on
   `fftshift(fftfreq)`, rows = y; checked against PtyRAD 1.0.0's
   `make_aberration_surface_krivanek_cartesian`). Both apply flipud → fliplr → transpose
   (fast-acbf `CoordinateTransform.apply_to_centers`, PtyRAD 1.x `_meas_flipT`, PtyRAD 2
   `MeasData._geometry`). fast-acbf's detector-frame χ of the recorded detector, after
   PtyRAD's `_meas_flipT`, equals PtyRAD's χ for all 8 flips (odd grid, exact; a 7° scan
   rotation does not change it). PtyRAD 2's aberration probe (`model/probe/basis.py`,
   Kirkland-normalised coefficients) builds the same χ as `make_stem_probe` (max 4e-7 rad
   on the FeReO4 coefficients, checked in the `ptyrad` env). fast-acbf's port test
   (`tests/test_ptyrad_port.py`, code identity of `Aberrations` etc.) passes against
   PtyRAD 1.0.0 and 2.0.0.dev0 (27/27 each).
2. **Same physics (synthetic).** Patterns made with PtyRAD's forward model (probe =
   `make_stem_probe`, `fftshift(|fft2(probe · patch)|²)`) and C10 150, C12 (20, −30),
   C21 (800, −1200), C23 (−600, 900) Å, un-flipped to a recorded detector, give back through
   fast-acbf's own refinement, for all 8 `meas_flipT`, identical results: C10 147.7, C12
   35.3 Å at −28.6° (truth 36.1 at −28.2°), C21 at −52.3° (−56.3°), C23 at 41.5° (41.2°).
   Every other flip of the truth is ≥ 30° off in total.
3. **Real data (FeReO4, Noah scan 24).** PtyRAD 2 run `s3b_abprobe/…abkr3_src6_warp1`
   (aberration probe, `meas_flipT [1, 0, 1]`, no scan rotation, iteration 500) vs fast-acbf
   on the same array with flags (1, 0, 1). fast-acbf's own orientation search from scratch
   finds flipud = 1, fliplr = 0, transpose = 1 and a residual rotation of 2.5°.

   | | C12 | C21 | C23 | tcBF Sobel |
   |---|---|---|---|---|
   | PtyRAD final | 12.6 Å @ +64.9° | 1957 @ +90.2° | 857 @ −20.8° | 7.87e15 |
   | fast-acbf from C10 = 250 / 300 / PtyRAD's values | 22.4 @ +69.5° | 3524 @ +102.5° | 1337 @ −11.8° | **8.40e15** |
   | fast-acbf from C10 = 323 / 350 / 400 | 60.8 @ −68.3° | 3341 @ −51.5° | 1362 @ −51.4° | 7.96e15 |
   | fast-acbf, earlier session (Noah_FeReO4.yaml) | 60.1 @ −66.5° | 3052 @ −46.8° | 1514 @ −53.7° | – |

   Azimuth mismatch of fast-acbf's sharpest optimum against PtyRAD's coefficients as they
   are: C12 4.6°, C21 12.3°, C23 9.0° (sum 26°); against the 7 flips of them: 86–245°.

## Findings on the way

- **The earlier fast-acbf values were another optimum, not another frame.** fast-acbf's
  refinement on this dataset has two optima; started at C10 ≥ 323 Å it lands in one 5 % less
  sharp, with C12 at −68° (what the earlier session reported, and why the probe "absorbed
  the lattice" when PtyRAD started from it). Started at 250–300 Å, or from PtyRAD's values,
  it lands in the sharpest one, which agrees with PtyRAD. Sharpness separates them only by
  5 %: refine from a few C10 starts and keep the sharpest.
- **Magnitudes are not reliable for odd orders.** On the synthetic data fast-acbf's tcBF
  reads |C21| at 45 % and |C23| at 65 % of the truth (C10, C12 within 2–3 %), with or
  without more iterations: the parallax model takes a vBF shift as ∇χ, which drops χ's
  third-order term at high spatial frequencies. On FeReO4 fast-acbf's |C12|, |C21|, |C23|
  are 1.6–1.8× PtyRAD's (a thick, 250 Å sample; PtyRAD's C21 also moved from −116° to +90°
  during its run, coma being degenerate with position and source shifts). Magnitudes do
  not depend on the frame; the frame verdict rests on the azimuths.
- **A shift fit by cross-correlation does not work on crystals**: on FeReO4 the vBF images
  correlate at lattice-period aliases (C10 came out 14 Å instead of ~255 Å).

## What the test catches (mutation runs)

| bug injected into fast-acbf | frame tests (8) | synthetic tests (4) |
|---|---|---|
| k → −k in the coordinate transform | fail (all) | fail (all) |
| transpose applied before the flips | fail (011, 101) | fail (011, 101) |
| χ(−k) in the tcBF shift model only (χ surface intact) | pass | **fail** (C21 off by 179°) |

## Not verified

- The sign / centre convention of fast-acbf's `rotation_deg` against PtyRAD's
  `pos_scan_affine` rotation (fast-acbf's docstring says they match; no run with a
  rotation was compared).
- PtyRAD 2's measurement pipeline was checked by code reading (`_geometry`: flip −2, flip −1,
  transpose), not by running it on the parity patterns.
