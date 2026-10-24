"""fast-acbf's aberrations are PtyRAD's: with fast-acbf's flags set to PtyRAD's ``meas_flipT``,
the coefficients fast-acbf reports in its detector frame go into PtyRAD's probe aberrations
unchanged (no rotation, mirror or sign change). The scan rotation is not part of them (it is
applied to the scan positions).

Three levels:

- the same χ: fast-acbf's basis is PtyRAD's (Krivanek Cartesian, ``exp(-i chi)``, k on
  ``fftshift(fftfreq)``, rows = y), and its detector-frame χ of the recorded detector, after
  PtyRAD's ``meas_flipT`` (flipud, fliplr, transpose in that order), is PtyRAD's χ, for all 8
  flips (odd grids, where a flip maps the grid onto itself exactly);
- the same physics: data simulated with PtyRAD's forward model and known aberrations, un-flipped
  to a "recorded" detector, give back those aberrations (signs and azimuths of C12, C21, C23)
  through fast-acbf's own refinement; this catches a parity error in fast-acbf's tcBF model
  (e.g. χ(-k), which negates only C21 / C23), which the first level cannot;
- real data (``data``, ``gpu``): FeReO4 (Noah, scan 24) against the converged aberration probe
  of a PtyRAD 2 run with ``meas_flipT [1, 0, 1]``.

PtyRAD's own functions are used when PtyRAD is installed; otherwise ptydy's copies of its
conventions (``ptydy.recon``, checked against PtyRAD in ``test_recon_aberrations.py``).
PtyRAD 2's aberration probe builds χ from the same formula (checked separately, 4e-7 rad).
"""

import itertools

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("fast_acbf")

import torch  # noqa: E402

from ptydy.recon.aberrations import basis, chi_surface, k_grid  # noqa: E402
from ptydy.recon.synthetic import stem_probe, wavelength  # noqa: E402

FLIPS = list(itertools.product((0, 1), repeat=3))
KV, CONV = 300.0, 21.4
LAM = wavelength(KV)
K_AP = CONV / 1e3 / LAM
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
COEFFS = {"C10": 150.0, "C12a": 20.0, "C12b": -30.0, "C21a": 800.0, "C21b": -1200.0,
          "C23a": -600.0, "C23b": 900.0, "C30": 2.0e4, "C32a": -3.0e3, "C32b": 5.0e3,
          "C34a": 4.0e3, "C34b": -2.0e3}


def meas_flipT(a: np.ndarray, flip) -> np.ndarray:
    """PtyRAD's ``meas_flipT`` on the last two axes (its own function when installed)."""
    try:
        from ptyrad.init.initializer import Initializer
    except ImportError:
        out = a
        if flip[0]:
            out = np.flip(out, -2)
        if flip[1]:
            out = np.flip(out, -1)
        if flip[2]:
            out = np.swapaxes(out, -1, -2)
        return out
    return Initializer._meas_flipT(None, a[None], list(flip))[0]


def undo_meas_flipT(a: np.ndarray, flip) -> np.ndarray:
    """The recorded detector of patterns PtyRAD sees after ``meas_flipT``."""
    if flip[2]:
        a = np.swapaxes(a, -1, -2)
    if flip[1]:
        a = np.flip(a, -1)
    if flip[0]:
        a = np.flip(a, -2)
    return np.ascontiguousarray(a)


def flags(flip, rotation_deg=0.0):
    return {"flipud": bool(flip[0]), "fliplr": bool(flip[1]), "transpose": bool(flip[2]),
            "rotation_deg": float(rotation_deg)}


def set_coefficients(solver, coeffs):
    for name, value in coeffs.items():
        key = "C_" + "_".join([name[1], name[2]] + ([name[3]] if len(name) > 3 else []))
        solver.ab_state.set_physical(key, float(value))


def azimuths(coeffs):
    """(magnitude, azimuth in degrees) of C12, C21, C23."""
    out = {}
    for nm in ("C12", "C21", "C23"):
        a, b = coeffs.get(nm + "a", 0.0), coeffs.get(nm + "b", 0.0)
        out[nm] = (float(np.hypot(a, b)), float(np.degrees(np.arctan2(b, a) / int(nm[2]))))
    return out


def remapped(coeffs, flip):
    """Coefficients of χ(F k), F a detector flip as ``meas_flipT`` applies it to an array:
    the 'wrong frame' alternatives to the identity."""
    out = dict(coeffs)
    for name in coeffs:
        n, m = int(name[1]), int(name[2])
        if m == 0 or name.endswith("b"):
            continue
        z = complex(coeffs[name], -coeffs.get(f"C{n}{m}b", 0.0))  # chi = Re[z (kx + i ky)^m]
        if flip[0]:
            z = z.conjugate()
        if flip[1]:
            z = (z * (-1) ** m).conjugate()
        if flip[2]:
            z = (z * 1j ** m).conjugate()
        out[f"C{n}{m}a"], out[f"C{n}{m}b"] = z.real, -z.imag
    return out


def azimuth_mismatch(got, ref):
    a, b = azimuths(got), azimuths(ref)
    return {nm: abs((a[nm][1] - b[nm][1] + 180 / int(nm[2])) % (360 / int(nm[2]))
                    - 180 / int(nm[2])) for nm in a}


def solver_for(data, flip, dk, step, aberrations=None, max_order=2, rotation_deg=0.0):
    from fast_acbf import BFSolver

    return BFSolver(np.asarray(data, np.float32), max_alpha=CONV, scan_step_size=step, dk=dk,
                    wavelength=LAM, max_order=max_order, aberrations=aberrations or {},
                    device=DEVICE, coord_transform=flags(flip, rotation_deg))


# ---------------------------------------------------------------------- the same chi
def test_basis_is_ptyrads():
    from fast_acbf.core.aberrations import AberrationState
    from fast_acbf.core.functional import generate_aberration_basis

    kx, ky = k_grid((33, 33), 0.2)
    keys = AberrationState({}, 3).order_keys
    names = [f"C{n}{m}" + ("" if m == 0 else p) for n, m in keys for p in (("",) if m == 0 else "ab")]
    ours = generate_aberration_basis(3, keys, torch.tensor(kx), torch.tensor(ky), LAM).numpy()
    np.testing.assert_allclose(ours, basis(names, kx, ky, LAM), rtol=1e-9, atol=1e-9)
    try:
        from ptyrad.optics.aberrations import Aberrations
        from ptyrad.optics.probe import make_aberration_surface_krivanek_cartesian
    except ImportError:
        return
    nested = Aberrations(dict(COEFFS)).export(notation="krivanek", style="cartesian", layout="nested")
    theirs = make_aberration_surface_krivanek_cartesian(nested, kX=kx, kY=ky, wavelength=LAM)
    coeffs = np.array([COEFFS.get(n, 0.0) for n in names])
    np.testing.assert_allclose(np.tensordot(coeffs, ours, axes=1), theirs,
                               atol=1e-9 * np.abs(theirs).max())


@pytest.mark.parametrize("flip", FLIPS, ids=lambda f: "flipT" + "".join(map(str, f)))
def test_detector_frame_chi_after_meas_flipT_is_ptyrads(flip):
    n, dx = 33, 0.2
    dk = 1 / (n * dx)
    rng = np.random.default_rng(1)
    solver = solver_for(rng.random((3, 4, n, n)), flip, dk, 0.5, COEFFS, max_order=3,
                        rotation_deg=7.0)  # a scan rotation does not enter the detector frame
    chi_recorded = solver.get_chi_surface(frame="detector").detach().double().cpu().numpy()
    kx, ky = k_grid((n, n), dx)
    expected = chi_surface(COEFFS, kx, ky, LAM)
    np.testing.assert_allclose(meas_flipT(chi_recorded, flip), expected,
                               atol=2e-6 * np.abs(expected).max())


# ---------------------------------------------------------------------- the same physics
def simulate_ptyrad(coeffs, n=63, scan=48, seed=0):
    """Patterns as PtyRAD's forward model makes them: a centred probe ``stem_probe`` (=
    ``make_stem_probe``) times an object patch ``obj[y0 + i, x0 + j]``, then
    ``fftshift(|fft2(.)|^2)``; one slice, one mode. Returns (patterns, dx, step)."""
    dk = K_AP / 14
    dx = 1 / (n * dk)
    probe = stem_probe(n, dx, KV, CONV, coeffs)
    size = 2 * scan + n
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    phase = np.zeros((size, size))
    for y0, x0 in rng.uniform(0, size, (int(size * size * dx * dx / 2), 2)):
        phase += 0.4 * np.exp(-((yy - y0) ** 2 + (xx - x0) ** 2) / (2 * (0.35 / dx) ** 2))
    obj = np.exp(1j * phase)
    dps = np.empty((scan, scan, n, n), np.float32)
    for i in range(scan):
        for j in range(scan):
            patch = obj[2 * i:2 * i + n, 2 * j:2 * j + n]
            dps[i, j] = np.abs(np.fft.fftshift(np.fft.fft2(probe * patch, norm="ortho"))) ** 2
    return dps, dx, 2 * dx


@pytest.fixture(scope="module")
def ptyrad_patterns():
    truth = {k: v for k, v in COEFFS.items() if int(k[1]) <= 2}
    return truth, *simulate_ptyrad(truth)


@pytest.mark.parametrize("flip", [(0, 0, 0), (1, 0, 1), (0, 1, 1), (1, 1, 0)],
                         ids=lambda f: "flipT" + "".join(map(str, f)))
def test_ptyrad_simulated_data_give_back_ptyrads_coefficients(flip, ptyrad_patterns):
    from fast_acbf.optimization.refinement import refine_aberrations

    truth, dps, dx, step = ptyrad_patterns
    solver = solver_for(undo_meas_flipT(dps, flip), flip, 1 / (dps.shape[-1] * dx), step,
                        {"C10": 0.8 * truth["C10"]})
    refine_aberrations(solver, lr=1, iters=150)
    got = {k: float(v) for k, v in solver.get_aberrations_dict(frame="detector",
                                                                 layout="flat").items()}
    assert got["C10"] == pytest.approx(truth["C10"], rel=0.05)
    assert azimuths(got)["C12"][0] == pytest.approx(azimuths(truth)["C12"][0], rel=0.1)
    for nm, err in azimuth_mismatch(got, truth).items():
        assert err < 6.0, (nm, err)
    # the identity is the frame map that fits: every other flip of the truth is far off
    for other in FLIPS[1:]:
        assert sum(azimuth_mismatch(got, remapped(truth, other)).values()) > 30.0, other
    # fast-acbf's tcBF reads odd orders low on such an object (|C21| ~45 %, |C23| ~65 %):
    # magnitudes are not a frame matter, so only their signs are held here
    for nm in ("C21a", "C21b", "C23a", "C23b"):
        assert np.sign(got[nm]) == np.sign(truth[nm]), nm


def ptyrad_affine(scan_affine):
    """PtyRAD's ``compose_affine_matrix`` (its own when installed; the same in 1.x and 2)."""
    try:
        from ptyrad.utils.affine import compose_affine_matrix
    except ImportError:
        scale, asymmetry, rotation, shear = scan_affine
        t, sh = np.radians(rotation), np.radians(shear)
        return (np.diag([scale, scale]) @ np.diag([1 + asymmetry / 2, 1 - asymmetry / 2])
                @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
                @ np.array([[1, 0], [np.tan(sh), 1]]))
    return compose_affine_matrix(*scan_affine)


def simulate_ptyrad_rotated(coeffs, rotation, n=48, scan=32, step=2.0, seed=0):
    """Like :func:`simulate_ptyrad`, with the probe positions PtyRAD makes for
    ``scan_affine = [1, 0, rotation, 0]``: the raster (rows (y, x), centred) times
    ``compose_affine_matrix`` from the right, sub-pixel parts as a Fourier shift of the probe."""
    dk = K_AP / 12
    dx = 1 / (n * dk)
    probe = stem_probe(n, dx, KV, CONV, coeffs)
    pos = step * np.array([(y, x) for y in range(scan) for x in range(scan)], float)
    pos = (pos - pos.mean(0)) @ ptyrad_affine([1.0, 0.0, rotation, 0.0])
    size = int(np.ceil(np.ptp(pos, 0).max())) + n + 4
    pos += size / 2 - n / 2
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    phase = np.zeros((size, size))
    for y0, x0 in rng.uniform(0, size, (int(size * size * dx * dx / 2), 2)):
        phase += 0.4 * np.exp(-((yy - y0) ** 2 + (xx - x0) ** 2) / (2 * (0.35 / dx) ** 2))
    obj = np.exp(1j * phase)
    ky, kx = np.fft.fftfreq(n)[:, None], np.fft.fftfreq(n)[None, :]
    fprobe = np.fft.fft2(probe)
    dps = np.empty((scan, scan, n, n), np.float32)
    for i, p in enumerate(pos):
        c = np.round(p).astype(int)
        s = p - c
        shifted = np.fft.ifft2(fprobe * np.exp(-2j * np.pi * (ky * s[0] + kx * s[1])))
        exit_wave = shifted * obj[c[0]:c[0] + n, c[1]:c[1] + n]
        dps[i // scan, i % scan] = np.abs(np.fft.fftshift(np.fft.fft2(exit_wave, norm="ortho"))) ** 2
    return dps, dx, step * dx


@pytest.mark.parametrize("flip", [(0, 0, 0), (1, 0, 1)], ids=lambda f: "flipT" + "".join(map(str, f)))
def test_rotation_deg_is_ptyrads_scan_affine_rotation(flip):
    """fast-acbf's ``rotation_deg`` is PtyRAD's ``scan_affine`` rotation, same sign, applied
    after the flips: on patterns made with PtyRAD's positions for a 25° rotation, the tcBF
    image with the true coefficients is sharp only for ``rotation_deg = +25``, and refinement
    from C10 alone gives back the azimuths there."""
    from fast_acbf.optimization.metrics import QualityMetrics
    from fast_acbf.optimization.refinement import refine_aberrations

    truth = {"C10": 150.0, "C12a": 20.0, "C12b": -30.0, "C23a": -600.0, "C23b": 900.0}
    dps, dx, step = simulate_ptyrad_rotated(truth, 25.0)
    data, dk = undo_meas_flipT(dps, flip), 1 / (dps.shape[-1] * dx)

    def sharpness(rotation):
        s = solver_for(data, flip, dk, step, truth, rotation_deg=rotation)
        with torch.no_grad():
            return float(QualityMetrics.evaluate(s.reconstruct(mode="tcBF"), metric="sobel"))

    right, wrong, none = sharpness(25.0), sharpness(-25.0), sharpness(0.0)
    assert right > 20 * wrong and right > 5 * none, (right, wrong, none)
    solver = solver_for(data, flip, dk, step, {"C10": 120.0}, rotation_deg=25.0)
    refine_aberrations(solver, lr=1, iters=150)
    got = {k: float(v) for k, v in solver.get_aberrations_dict(layout="flat").items()}
    mismatch = azimuth_mismatch(got, truth)
    assert mismatch["C12"] < 6 and mismatch["C23"] < 6, mismatch


def test_remapped_is_chi_of_the_flipped_grid():
    kx, ky = k_grid((33, 33), 0.2)
    base = {k: v for k, v in COEFFS.items() if int(k[1]) <= 2}
    for flip in FLIPS:
        expected = meas_flipT(chi_surface(base, kx, ky, LAM), flip)
        np.testing.assert_allclose(chi_surface(remapped(base, flip), kx, ky, LAM), expected,
                                   atol=1e-9 * np.abs(expected).max())


# ---------------------------------------------------------------------- real data
FERE04_DATA = "+data/20261021_Noah_FeReO4/data/20250402_nis29_FeReO4_ptycho/preproccing/24_full_shifted.mat"
FERE04_RUN = ("ptyrad_work/output/Noah_FeReO4/s3b_abprobe/20261021_full_N65536_dp128_flipT101_random32_p6_"
              "ab3krir_1obj_25slice_dz10_orblur0.4_ozblur1.0_ozrec_oposc_sng1.0_spr0.1_step0.44_T250_"
              "abkr3_src6_warp1/model_iter0500.hdf5")


@pytest.mark.data
@pytest.mark.gpu
def test_fereo4_fast_acbf_matches_the_ptyrad2_aberration_probe(data_file):
    """PtyRAD 2 (aberration probe, ``meas_flipT [1, 0, 1]``, no scan rotation, 500 iterations)
    vs fast-acbf with flags (1, 0, 1) on the same array, refined from C10 = 250 Å. On the
    sharpest fast-acbf optimum the azimuths agree within ~5-12° with PtyRAD's coefficients as
    they are, and every other flip of them is far off. (From C10 >= 323 Å fast-acbf falls into
    another optimum, 5 % less sharp: start near the right defocus.)"""
    import h5py
    from fast_acbf.optimization.refinement import refine_aberrations

    if DEVICE != "cuda":
        pytest.skip("needs CUDA")
    run = data_file(FERE04_RUN)
    with h5py.File(run, "r") as f:
        g = f["components/probe/meta/aberrations/0"]
        ptyrad = {k: float(g[k][()]) for k in g if int(k[1]) <= 2}
        dx = float(f["components/probe/meta/dx"][()])
    with h5py.File(data_file(FERE04_DATA), "r") as f:
        data = f["cbed"][...]  # (256, 256, 128, 128) as PtyRAD reads it, before meas_flipT
    solver = solver_for(data, (1, 0, 1), 1 / (data.shape[-1] * dx), 0.44, {"C10": 250.0})
    del data
    refine_aberrations(solver, lr=1, iters=200)
    got = {k: float(v) for k, v in solver.get_aberrations_dict(layout="flat").items()}
    mismatch = azimuth_mismatch(got, ptyrad)
    assert mismatch["C12"] < 10 and mismatch["C21"] < 20 and mismatch["C23"] < 15, mismatch
    for other in FLIPS[1:]:
        assert sum(azimuth_mismatch(got, remapped(ptyrad, other)).values()) > \
            2 * sum(mismatch.values()), other
