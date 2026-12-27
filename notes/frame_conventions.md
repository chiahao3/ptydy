# Frames of fast-acbf, PtyRAD and ptydy: flips, transpose, scan rotation (2026-10-24)

Branch `test/frame-conventions-report` (from `dev` = 0.5.2). The question: do the two
pipelines, fast-acbf (raw data, flips on the k grid, rotation on the shifts) and PtyRAD
(data array flipped by `meas_flipT`, scan positions rotated by `scan_affine`), give the
same probe; and is ptydy's displayed probe, with no scan rotation, the same in both
frames and for any flips, as PtyRAD's is? Scripts and outputs: `~/scratch/ptydy_frames`
(`e1_display.py`, `e2_rotation.py`, `e3_real.py`, `make_figs.py`).

## Answers

1. **Yes, the display is a function of the coefficients only.** ptydy's dashboard probe
   (`worker.optics_diagnostics`) equals PtyRAD's `make_stem_probe(coeffs)` for all 8 flag
   sets, both frames, upscale 1 and 2, N = 128 and 63, when the rotation is 0 (max error
   7.7e-7). PtyRAD is the same: its probe never sees `meas_flipT`. What the flags change
   is which coefficients fit the data. 000, 101, 110 and 011 are proper rotations (0, 90,
   180, 270°), so a flag set can be traded for a scan rotation (101 ≡ 000 + 90°): the
   scan-frame probe stays, and the detector-frame coefficients and probe rotate.
2. **The pipelines agree on FeReO4 scan 24** (s5_ptydy, iteration 60). With PtyRAD's
   final coefficients the dashboard probe is `make_stem_probe` to 1.1e-5 in both frames
   (|ψ|² correlation 0.958 with PtyRAD's 6-mode reconstruction; the pre-0.5.2 raw-grid
   array: 0.535). Refinement from the snapshot gives identical coefficients and tcBF
   (corr 1.00000) for raw + flags 101, for raw + 000 + 90°, and for PtyRAD-flipped data
   rolled by one pixel. The data flipped exactly as PtyRAD does (`np.flip`, about
   (N − 1)/2) differ: C10 187.3 vs 191.0 Å, C21 azimuth 5° off, tcBF corr 0.9915. That is
   the k = 0 pixel: fast-acbf mirrors about N/2. The BF-disk centre of the raw data is at
   (63.8, 63.7), 0.2–0.3 px from fast-acbf's raw (64, 64) and 0.8 px from PtyRAD's
   (63, 64) after flipT 101.
3. **fast-acbf's `rotation_deg` is PtyRAD's `scan_affine` rotation**, same sign, after the
   flips (synthetic, PtyRAD's `compose_affine_matrix`, 25°): tcBF Sobel 1.31 (+25) vs
   0.0057 (−25) vs 0.091 (0); C12 / C23 azimuths recovered within 1.7° / 0.2° only at +25.
   fast-acbf's detector-frame image is PtyRAD's object orientation (best extra rotation
   1°); the scan-frame image is the object turned clockwise on screen by θ.

## Bug found (in fast-acbf; fixed in fast-acbf 0.9.1, which ptydy 0.5.4 requires)

`BFSolver.get_probe(frame="scan", upscale > 1)` evaluates the scan-frame coefficients on
`apply_to_grids(in_scan_frame=True)`, a grid rotated by the same angle: the two rotations
cancel and the detector-frame probe is returned (error vs detector 8e-7, vs scan 0.80).
`get_chi_surface` and the upscale-1 path use the unrotated grid. In ptydy this shows as an
unrotated probe next to a rotated χ when the output frame is *Scan*, upscale ≠ 1 and the
rotation ≠ 0. Fix: `in_scan_frame=False` in that call, made in fast-acbf commit 9d7124d
(0.9.1, 2026-10-25). `test_dashboard_upscaled_scan_frame_probe_is_the_scan_coefficients`
was a strict xfail until then and is now a regression test (it fails at 9d7124d~1 and
passes at 9d7124d).

## Conventions (all checked numerically)

- k grid: `fftshift(fftfreq(N))`, rows = y, k = 0 at index N // 2 (both codes).
- Flips: flipud ky → −ky, fliplr kx → −kx, transpose swaps; order ud → lr → T (both).
  PtyRAD flips the array (about (N − 1)/2), fast-acbf the k values (about N // 2).
- Rotation: fast-acbf `k_scan = R(θ) k_det`, `R = [[c, −s], [s, c]]` on (kx, ky) (vectors
  turn clockwise on screen); PtyRAD `pos @ [[c, s], [−s, c]]` on (y, x) rows (the scan
  footprint turns counter-clockwise in the object). Same θ. Scan coefficients:
  `C_a + i C_b → e^{imθ}(C_a + i C_b)`, i.e. `χ_scan(k) = χ_det(R⁻¹ k)`.
- ptydy: `v_scan = R(θ_QR) T v_det` with the same R; the plugin's D4 table maps 101 to
  +90°, 110 to 180°, 011 to 270°.
- C10 reference plane: fast-acbf's tcBF C10 is the mid-slab defocus, PtyRAD's the entrance
  surface (s5 used 186.45 − 125 = 61.5 Å for T = 250 Å). Not a frame matter, but probes
  only look alike at matched C10.
