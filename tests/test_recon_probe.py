"""Probe propagation and views, checked against PtyRAD's probe construction: propagating by
z must equal building the probe with C10 + z (PtyRAD: C10 = -defocus)."""

import numpy as np
import pytest

from ptydy.recon import probe as pr
from ptydy.recon.synthetic import stem_probe, wavelength

KV, ALPHA, N, DX = 80.0, 24.9, 128, 0.15
LAM = wavelength(KV)


def make(c10, **more):
    return stem_probe(N, DX, KV, ALPHA, {"C10": c10, **more})


def test_propagation_equals_adding_c10_to_a_ptyrad_probe():
    probe_mod = pytest.importorskip("ptyrad.optics.probe")
    p0 = probe_mod.make_stem_probe(KV, ALPHA, N, DX, {"C10": 40.0})[None]
    for z in (-60.0, 25.0):
        target = np.abs(probe_mod.make_stem_probe(KV, ALPHA, N, DX, {"C10": 40.0 + z}))
        amp = pr.propagate(p0, DX, LAM, [z])[0]
        # the angular spectrum and the paraxial chi differ only by O(alpha^4) terms
        assert np.abs(amp - target).max() < 0.01 * target.max()


def test_focus_is_minus_c10():
    for c10 in (-120.0, 0.0, 90.0):
        z = np.linspace(-300, 300, 121)
        assert pr.find_focus(make(c10)[None], DX, LAM, z) == pytest.approx(-c10, abs=2.0)


def test_propagation_keeps_intensity_and_z0_is_identity():
    modes = np.stack([make(30.0), 0.4 * make(-50.0)])
    amp = pr.propagate(modes, DX, LAM, [0.0, 200.0])
    np.testing.assert_allclose(amp[0], pr.incoherent_amplitude(modes), atol=1e-5)
    total = (np.abs(modes) ** 2).sum()
    assert (amp[1] ** 2).sum() == pytest.approx(total, rel=1e-4)


def test_mode_views():
    modes = np.stack([make(30.0), 0.5 * make(-50.0)]).astype(np.complex64)
    pw = pr.mode_powers(modes)
    assert pw.sum() == pytest.approx(1.0) and pw[0] > pw[1]
    k = pr.fourier(modes)
    # Parseval with norm="ortho"
    assert (np.abs(k) ** 2).sum() == pytest.approx((np.abs(modes) ** 2).sum(), rel=1e-5)
    # the aperture is centred: amplitude peak region symmetric around N // 2
    amp = np.abs(k[0])
    cy, cx = np.unravel_index(np.argmax(amp > 0.5 * amp.max()), amp.shape)
    assert abs(N // 2 - cy) < N // 3
    view = pr.view(modes, space="fourier", quantity="phase", mode=0)
    assert view.shape == (N, N) and np.isnan(view).any()  # outside the aperture
    assert pr.view(modes, "real", "intensity", None).shape == (N, N)  # incoherent sum
    assert np.iscomplexobj(pr.view(modes, "real", "complex", 1))


@pytest.mark.parametrize("c10", [-190.0, -80.0, 0.0, 90.0, 190.0])
def test_through_focus_covers_the_sample_and_finds_the_focus(c10):
    """Also a focus outside the first range (sample and margins): it grows towards it."""
    modes = make(c10)[None]
    out = pr.through_focus(modes, DX, LAM, n=81, thickness=30.0)
    assert out.z[0] < 0 < 30.0 < out.z[-1] and len(out.z) == 81
    assert out.focus == pytest.approx(-c10, abs=2.0)
    np.testing.assert_array_equal(out.amplitude, pr.propagate(modes, DX, LAM, out.z))
    first = pr.default_z_range(modes, DX, LAM, thickness=30.0)
    assert out.z[0] <= first[0] and first[1] <= out.z[-1]


def test_through_focus_takes_the_main_of_two_foci():
    """A weaker focus near a thin sample does not hide the main one 3 depths of focus above."""
    dof = LAM / (ALPHA / 1e3) ** 2
    modes = np.stack([make(3 * dof), 0.9 * make(0.0)])
    out = pr.through_focus(modes, DX, LAM, thickness=2.0, alpha_mrad=ALPHA)
    assert out.focus == pytest.approx(-3 * dof, abs=0.1 * dof)


def test_through_focus_cuts_a_grown_range_back():
    dof, thick = LAM / (ALPHA / 1e3) ** 2, 200.0  # may grow up to 2 T
    first = pr.default_z_range(make(0.0)[None], DX, LAM, thick, ALPHA)
    focus = first[0] - 0.3 * dof
    out = pr.through_focus(make(-focus)[None], DX, LAM, thickness=thick, alpha_mrad=ALPHA)
    assert out.focus == pytest.approx(focus, abs=0.1 * dof)
    assert out.z[-1] == pytest.approx(first[1])
    assert focus + 2 * first[0] < out.z[0] < focus


def test_through_focus_on_given_planes():
    z = np.linspace(-20, 60, 9)
    out = pr.through_focus(make(-33.0)[None], DX, LAM, z)
    np.testing.assert_array_equal(out.z, z)
    assert out.focus == pytest.approx(33.0, abs=3.0)
    assert pr.through_focus(make(60.0)[None], DX, LAM, z).focus == -20  # outside: the edge


def test_fourier_phase_reads_as_chi():
    """PtyRAD plots -arg(psi_k): for psi_k = A exp(-i chi) that is chi (mod 2 pi)."""
    from ptydy.recon.aberrations import chi_surface, k_grid

    coeffs = {"C10": 20.0, "C12a": 5.0}
    p = make(**{"c10": 20.0, "C12a": 5.0})[None]
    ph = pr.view(p, "fourier", "phase", 0)
    kx, ky = k_grid((N, N), DX)
    chi = chi_surface(coeffs, kx, ky, LAM)
    ok = np.isfinite(ph)
    # equal up to a global phase, modulo 2 pi
    d = np.angle(np.exp(1j * (ph - chi)))[ok]
    d0 = np.angle(np.mean(np.exp(1j * d)))
    assert np.abs(np.angle(np.exp(1j * (d - d0)))).max() < 0.05
