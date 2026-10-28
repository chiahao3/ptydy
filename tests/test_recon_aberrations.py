"""Probe aberration fitting, checked against PtyRAD's own probe construction (independent of
ptydy's code: PtyRAD 1.x ``make_stem_probe`` and ``make_aberration_surface_*``)."""

import numpy as np
import pytest

from ptydy.recon import aberrations as ab
from ptydy.recon.synthetic import stem_probe, wavelength

KV, ALPHA, N, DX = 80.0, 24.9, 128, 0.15
TRUE = {"C10": 120.0, "C12a": 15.0, "C12b": -22.0, "C21a": 600.0, "C21b": -350.0,
        "C23a": 400.0, "C23b": 250.0, "C30": 2.0e4}


def ptyrad_optics():
    return pytest.importorskip("ptyrad.optics.probe")


def test_chi_surface_matches_ptyrad_cartesian_and_polar():
    probe_mod = ptyrad_optics()
    from ptyrad.optics.aberrations import Aberrations

    lam = wavelength(KV)
    k = np.fft.fftshift(np.fft.fftfreq(N, DX))
    ky, kx = np.meshgrid(k, k, indexing="ij")
    coeffs = dict(TRUE, C32a=3e4, C32b=-1e4, C34a=5e3, C34b=2e3)
    nested = Aberrations(coeffs).export(notation="krivanek", style="cartesian", layout="nested")
    ref = probe_mod.make_aberration_surface_krivanek_cartesian(nested, kx, ky, lam)
    polar = Aberrations(coeffs).export(notation="krivanek", style="polar", layout="nested")
    ref_polar = probe_mod.make_aberration_surface_krivanek_polar(polar, kx, ky, lam)
    mine = ab.chi_surface(coeffs, kx, ky, lam)
    np.testing.assert_allclose(mine, ref, atol=1e-9 * np.abs(ref).max())
    # PtyRAD's polar export rounds the angles (3 decimals): ~5e-5 relative
    np.testing.assert_allclose(mine, ref_polar, atol=1e-4 * np.abs(ref).max())


def test_wavelength_matches_ptyrad():
    pytest.importorskip("ptyrad")
    from ptyrad.optics.constants import get_wavelength_ang

    for kv in (60, 80, 200, 300):
        assert wavelength(kv) == pytest.approx(get_wavelength_ang(kv), rel=1e-5)


def test_stem_probe_matches_ptyrad_make_stem_probe():
    probe_mod = ptyrad_optics()
    ref = probe_mod.make_stem_probe(KV, ALPHA, N, DX, dict(TRUE))
    np.testing.assert_allclose(stem_probe(N, DX, KV, ALPHA, TRUE), ref, atol=2e-6)


def _ptyrad_probe(coeffs):
    probe_mod = ptyrad_optics()
    return probe_mod.make_stem_probe(KV, ALPHA, N, DX, dict(coeffs)).astype(np.complex64)


def _assert_recovered(fit, true, tol):
    for name, value in true.items():
        assert fit.coefficients[name] == pytest.approx(value, abs=tol[name[:3]]), name


TOL = {"C10": 0.5, "C12": 0.5, "C21": 15.0, "C23": 15.0, "C30": 500.0}


def test_fit_recovers_ptyrad_probe_aberrations():
    probe = _ptyrad_probe(TRUE)
    fit = ab.fit_aberrations(probe[None], dx=DX, lambd=wavelength(KV), max_order=3)
    _assert_recovered(fit, TRUE, TOL)
    assert fit.phase_rms < 0.02  # rad, noise-free
    assert fit.fidelity > 0.999
    # C32 and C34 were not there
    for name in ("C32a", "C32b", "C34a", "C34b"):
        assert abs(fit.coefficients[name]) < 2e3


def test_fit_sign_follows_ptyrad_c10_convention():
    """C10 = -defocus in PtyRAD: a probe built with C10 = +80 Å fits to +80 Å, and its
    focus is 80 Å *before* the entrance plane (z = -80, see test_recon_probe)."""
    for c10 in (-80.0, 80.0):
        fit = ab.fit_aberrations(_ptyrad_probe({"C10": c10})[None], dx=DX,
                                 lambd=wavelength(KV), max_order=1)
        assert fit.coefficients["C10"] == pytest.approx(c10, abs=0.3)
        assert fit.defocus == pytest.approx(-c10, abs=0.3)


def test_fit_ignores_global_phase_probe_shift_noise_and_weak_modes():
    rng = np.random.default_rng(1)
    p = _ptyrad_probe(TRUE)
    p = np.roll(p, (3, -2), axis=(0, 1)) * np.exp(1j * 1.3)  # off-centre, global phase
    p = p + 0.02 * np.abs(p).max() * (rng.standard_normal(p.shape)
                                      + 1j * rng.standard_normal(p.shape))
    weak = 0.2 * np.roll(_ptyrad_probe({"C10": -300.0}), 5, axis=1)
    modes = np.stack([weak, p]).astype(np.complex64)  # strongest mode second
    fit = ab.fit_aberrations(modes, dx=DX, lambd=wavelength(KV), max_order=3)
    assert fit.mode == 1
    _assert_recovered(fit, TRUE, {k: 2 * v for k, v in TOL.items()})
    shift = fit.probe_offset  # [y, x] Å
    assert shift == pytest.approx((3 * DX, -2 * DX), abs=0.05)


def test_fit_reports_the_tilt_and_global_phase_it_removes():
    """A shift and a global phase are fitted and removed (neither changes the probe's
    shape); they are reported apart from χ, and adding them back gives the saved phase."""
    p = np.roll(_ptyrad_probe(TRUE), (3, -2), axis=(0, 1)) * np.exp(1j * 1.3)
    fit = ab.fit_aberrations(p[None], dx=DX, lambd=wavelength(KV), max_order=3)
    # C01 = the shift: a = x, b = y (Å); the offset is [y, x]
    assert fit.tilt["C01a"] == pytest.approx(-2 * DX, abs=0.01)
    assert fit.tilt["C01b"] == pytest.approx(3 * DX, abs=0.01)
    assert fit.probe_offset == (fit.tilt["C01b"], fit.tilt["C01a"])
    assert np.angle(np.exp(1j * (fit.global_phase - 1.3))) == pytest.approx(0, abs=0.01)
    assert "C01a" not in fit.coefficients and "C01" not in fit.as_ptyrad_yaml()
    kx, ky = ab.k_grid(p.shape, DX)
    np.testing.assert_allclose(fit.tilt_phase,
                               2 * np.pi * (kx * fit.tilt["C01a"] + ky * fit.tilt["C01b"]),
                               atol=1e-9)
    s = fit.support

    def same_angle(a, b, atol):
        assert np.all(np.abs(np.angle(np.exp(1j * (a[s] - b[s])))) < atol)

    raw = -np.angle(ab.to_fourier(p))
    same_angle(fit.saved_phase(tilt=True), raw, 1e-9)  # as saved
    same_angle(fit.saved_phase(), fit.measured, 1e-9)  # tilt and global phase removed
    assert np.isnan(fit.saved_phase(tilt=True)[~s]).all()
    same_angle(fit.fitted_phase(), fit.chi, 1e-9)
    same_angle(fit.fitted_phase(tilt=True), raw, 0.05)  # χ + tilt - φ0 explains it all
    assert np.isnan(fit.fitted_phase()[~s]).all()
    # the residual is fitted minus saved (as the panel says), the same either way
    same_angle(fit.residual, fit.fitted_phase() - fit.saved_phase(), 1e-9)
    same_angle(fit.fitted_phase(tilt=True) - fit.saved_phase(tilt=True),
               fit.fitted_phase() - fit.saved_phase(), 1e-9)
    names = [r[0] for r in fit.rows(tilt=True)]
    assert names == list(fit.coefficients) + ["C01a", "C01b"]
    _, _, mag, ang = fit.rows(tilt=True)[-1]
    assert mag == pytest.approx(np.hypot(3, 2) * DX, abs=0.01)
    assert ang == pytest.approx(np.degrees(np.arctan2(3, -2)), abs=1.0)
    assert [r[0] for r in fit.rows()] == list(fit.coefficients)


def test_fit_large_defocus_no_unwrapping_problem():
    """Tens of radians of phase across the aperture: the gradient start needs no
    unwrapping (C10 = 250 Å is about the most the 19 Å window holds: ~2 rad per k pixel
    at the aperture edge)."""
    true = {"C10": 250.0, "C12a": 40.0, "C12b": 10.0}
    fit = ab.fit_aberrations(_ptyrad_probe(true)[None], dx=DX, lambd=wavelength(KV),
                             max_order=1)
    _assert_recovered(fit, true, {"C10": 0.5, "C12": 0.5})


def test_fit_result_maps_and_names():
    fit = ab.fit_aberrations(_ptyrad_probe(TRUE)[None], dx=DX, lambd=wavelength(KV),
                             max_order=3)
    assert fit.chi.shape == (N, N) and fit.residual.shape == (N, N)
    assert fit.support.dtype == bool and fit.support.any()
    assert fit.alpha_mrad == pytest.approx(ALPHA, rel=0.03)
    polar = fit.polar()
    assert polar["C12"][0] == pytest.approx(np.hypot(15, -22), abs=0.5)
    # Krivanek Cartesian: Ca = C cos(m phi), Cb = C sin(m phi)
    assert polar["C12"][1] == pytest.approx(np.degrees(np.arctan2(-22, 15)) / 2, abs=1.0)
    haider = fit.haider()
    assert haider["C1"] == pytest.approx(fit.coefficients["C10"])
    assert "A1" in haider and "B2" in haider and "C3" in haider
    yaml = fit.as_ptyrad_yaml()
    assert yaml.splitlines()[0].startswith("probe_aberrations:") or "C10" in yaml


def test_term_names_follow_krivanek_symmetry():
    names = ab.term_names(3)
    assert names == ["C10", "C12a", "C12b", "C21a", "C21b", "C23a", "C23b",
                     "C30", "C32a", "C32b", "C34a", "C34b"]
    assert ab.term_names(1) == ["C10", "C12a", "C12b"]
    assert "C56a" in ab.term_names(5)


def test_parse_name():
    assert ab.parse_name("C10") == (1, 0, "")
    assert ab.parse_name("C23b") == (2, 3, "b")
    with pytest.raises(ValueError):
        ab.parse_name("defocus")
