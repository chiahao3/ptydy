"""The probe handed from fast-acbf to PtyRAD must be in PtyRAD's frame.

PtyRAD flips the measured patterns with ``meas_flipT = [flipud, fliplr, transpose]``
(``np.flip`` / transpose, in that order) and builds its probe on the plain k grid of the
flipped patterns. fast-acbf keeps the raw patterns and applies the same flags, in the same
order, to the *k values* of each detector pixel. Hence (checked below with asymmetric
aberrations up to 3-fold astigmatism):

- detector-frame coefficients from fast-acbf (``get_aberrations_dict(frame="detector")``)
  are PtyRAD's coefficients when ``meas_flipT`` equals fast-acbf's flags; the scan rotation
  does not enter them
- ``get_probe(frame="detector")`` is that probe on the *raw* detector grid, so its
  aperture function equals PtyRAD's after mirroring about the k = 0 pixel (index N // 2).
  For odd N this is ``np.flip``; for even N it is ``np.flip`` plus a one-pixel roll, i.e.
  the raw array is **not** PtyRAD's probe array whenever a flip is set

So the reliable handoff to PtyRAD is the detector-frame coefficients plus the flags (and
the rotation for the scan positions), not the fast-acbf probe array.

The dashboard (and Live View) shows the probe and χ after ``utils.to_output_grid`` (that
mirror): in the detector frame PtyRAD's arrays, in the scan frame the scan-frame
coefficients' on the plain grid, rotated with the scan like the image (the tests below).
"""

import itertools
import logging

import numpy as np
import pytest

fast_acbf = pytest.importorskip("fast_acbf")
probe_mod = pytest.importorskip("ptyrad.optics.probe")
constants = pytest.importorskip("ptyrad.optics.constants")

KV, ALPHA, DK = 80, 25.0, 0.03
ABERRATIONS = {"C10": 50.0, "C12a": 80.0, "C12b": -30.0, "C21a": 2000.0, "C21b": 900.0,
               "C23a": 1500.0, "C23b": -700.0}
FLAGS = [dict(zip(("flipud", "fliplr", "transpose"), map(bool, v), strict=True))
         for v in itertools.product([0, 1], repeat=3)]


def _solver(n, flags, rotation_deg=0.0):
    # the aperture must fit in the grid (else the Nyquist row has no mirror partner)
    assert ALPHA / 1e3 / constants.get_wavelength_ang(kv=KV) < (n // 2 - 1) * DK
    data = np.random.default_rng(0).random((4, 4, n, n)).astype(np.float32) + 1
    return fast_acbf.BFSolver(
        dataset=data, max_alpha=ALPHA, scan_step_size=1.0, dk=DK,
        wavelength=constants.get_wavelength_ang(kv=KV), max_order=2,
        aberrations=dict(ABERRATIONS), device="cpu",
        coord_transform={**flags, "rotation_deg": rotation_deg})


def _kspace(probe):
    return np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(probe)))


def _mirror_about_k0(a, flags):
    """fast-acbf's flip of a k value (k -> -k) as an index map on a centred grid."""
    if flags["flipud"]:
        a = np.roll(a[::-1], 1 - a.shape[0] % 2, axis=0)
    if flags["fliplr"]:
        a = np.roll(a[:, ::-1], 1 - a.shape[1] % 2, axis=1)
    if flags["transpose"]:
        a = a.T
    return a


def _meas_flipT(a, flags):
    """PtyRAD's ``meas_flipT`` on one pattern."""
    if flags["flipud"]:
        a = a[::-1]
    if flags["fliplr"]:
        a = a[:, ::-1]
    if flags["transpose"]:
        a = a.T
    return a


@pytest.fixture(autouse=True)
def _quiet():
    logging.disable(logging.CRITICAL)
    yield
    logging.disable(logging.NOTSET)


def _ptyrad_kspace(solver, n):
    coeffs = solver.get_aberrations_dict(frame="detector")
    return _kspace(probe_mod.make_stem_probe(KV, ALPHA, n, 1 / (n * DK), coeffs))


@pytest.mark.parametrize("flags", FLAGS, ids=lambda f: "".join(str(int(v)) for v in f.values()))
def test_detector_frame_probe_is_ptyrads_mirrored_about_k0(flags):
    n = 64
    s = _solver(n, flags, rotation_deg=25.0)  # the rotation must not matter
    k_fa = _kspace(s.get_probe(frame="detector").detach().numpy())
    k_pr = _ptyrad_kspace(s, n)
    scale = np.abs(k_pr).max()
    assert np.abs(_mirror_about_k0(k_fa, flags) - k_pr).max() < 1e-4 * scale
    if flags["flipud"] or flags["fliplr"]:  # even N: plain np.flip is off by one pixel
        assert np.abs(_meas_flipT(k_fa, flags) - k_pr).max() > 0.1 * scale


def test_odd_detector_needs_no_roll():
    n, flags = 63, {"flipud": True, "fliplr": True, "transpose": True}
    s = _solver(n, flags)
    k_fa = _kspace(s.get_probe(frame="detector").detach().numpy())
    k_pr = _ptyrad_kspace(s, n)
    assert np.abs(_meas_flipT(k_fa, flags) - k_pr).max() < 1e-4 * np.abs(k_pr).max()


def test_scan_frame_probe_is_not_the_detector_frame_probe():
    s = _solver(64, {"flipud": True}, rotation_deg=30.0)
    det = s.get_probe(frame="detector").detach().numpy()
    scan = s.get_probe(frame="scan").detach().numpy()
    assert np.abs(scan - det).max() > 0.1 * np.abs(det).max()


# ---- what the dashboard shows: the output frame's own k grid (PtyRAD's in the detector frame)

def _ptyrad_chi(solver, n, frame="detector"):
    from ptydy.recon import aberrations as ab

    kx, ky = ab.k_grid((n, n), 1 / (n * DK))
    return ab.chi_surface(solver.get_aberrations_dict(frame=frame, layout="flat"), kx, ky,
                          constants.get_wavelength_ang(kv=KV))


@pytest.mark.parametrize("n", [64, 63])
@pytest.mark.parametrize("flags", FLAGS, ids=lambda f: "".join(str(int(v)) for v in f.values()))
def test_dashboard_detector_frame_probe_and_chi_are_ptyrads(flags, n):
    """The probe and χ the dashboard shows in the detector frame are PtyRAD's arrays for
    ``meas_flipT`` = the flags (not the raw detector grid's), whatever the rotation."""
    from ptydy.plugins.fast_acbf.worker import optics_diagnostics

    s = _solver(n, flags, rotation_deg=25.0)
    d = optics_diagnostics(s, "detector", 1.0)
    disk = np.isfinite(d["chi"])
    expected = _ptyrad_chi(s, n)
    assert np.abs(d["chi"] - expected)[disk].max() < 1e-3 * np.abs(expected[disk]).max()
    k_pr = _ptyrad_kspace(s, n)
    assert np.abs(_kspace(d["probe_complex"]) - k_pr).max() < 1e-4 * np.abs(k_pr).max()


def test_dashboard_upscaled_probe_is_ptyrads():
    from ptydy.plugins.fast_acbf.worker import optics_diagnostics

    flags = {"flipud": True, "fliplr": False, "transpose": True}
    s = _solver(64, flags)
    probe = optics_diagnostics(s, "detector", 1.5)["probe_complex"]
    assert probe.shape == (96, 96)
    k_pr = _ptyrad_kspace(s, 96)
    assert np.abs(_kspace(probe) - k_pr).max() < 1e-4 * np.abs(k_pr).max()


@pytest.mark.parametrize("flags", FLAGS, ids=lambda f: "".join(str(int(v)) for v in f.values()))
def test_dashboard_scan_frame_probe_rotates_like_the_image(flags):
    """In the scan frame the probe is the scan coefficients' χ on the plain grid: rotated
    by ``rotation_deg`` (what brings the scan image to the detector frame) it is the
    detector-frame probe, for every flip."""
    import torch
    from torchvision.transforms.functional import rotate

    from ptydy.plugins.fast_acbf.worker import optics_diagnostics

    n, rot = 64, 30.0
    s = _solver(n, flags, rotation_deg=rot)
    det = np.abs(optics_diagnostics(s, "detector", 1.0)["probe_complex"])
    scan = optics_diagnostics(s, "scan", 1.0)
    disk = np.isfinite(scan["chi"])
    np.testing.assert_allclose(scan["chi"][disk], _ptyrad_chi(s, n, "scan")[disk], atol=1e-2)

    def corr(angle):
        r = rotate(torch.tensor(np.abs(scan["probe_complex"]))[None], angle=angle)
        return np.corrcoef(det.ravel(), r.squeeze(0).numpy().ravel())[0, 1]

    assert corr(rot) > 0.95 > corr(-rot) + 0.2


@pytest.mark.xfail(strict=True, reason=(
    "fast-acbf get_probe(frame='scan', upscale > 1) evaluates the rotated coefficients on a "
    "rotated grid (apply_to_grids(in_scan_frame=True)), so the rotation cancels and the "
    "detector-frame probe comes back; get_chi_surface and the upscale-1 path use the "
    "unrotated grid"))
def test_dashboard_upscaled_scan_frame_probe_is_the_scan_coefficients():
    from ptydy.plugins.fast_acbf.worker import optics_diagnostics

    flags = {"flipud": True, "fliplr": False, "transpose": True}
    s = _solver(64, flags, rotation_deg=30.0)
    probe = optics_diagnostics(s, "scan", 1.5)["probe_complex"]
    scan = s.get_aberrations_dict(frame="scan")
    k_pr = _kspace(probe_mod.make_stem_probe(KV, ALPHA, 96, 1 / (96 * DK), scan))
    assert np.abs(_kspace(probe) - k_pr).max() < 1e-4 * np.abs(k_pr).max()


def test_live_view_probe_and_chi_match_the_dashboard():
    from ptydy.plugins.fast_acbf.config import FastAcbfConfig
    from ptydy.plugins.fast_acbf.live_view.output import compute_one_live_output
    from ptydy.plugins.fast_acbf.worker import optics_diagnostics

    flags = {"flipud": True, "fliplr": False, "transpose": True}
    s = _solver(64, flags)
    cfg = FastAcbfConfig(**flags, output_frame="detector", upscale=1.0)
    d = optics_diagnostics(s, "detector", 1.0)
    np.testing.assert_allclose(compute_one_live_output(s, cfg, "probe"),
                               np.abs(d["probe_complex"]), atol=1e-6)
    disk = np.isfinite(d["chi"])
    wrapped = np.angle(np.exp(1j * d["chi"]))
    live = compute_one_live_output(s, cfg, "chi")
    assert np.abs(np.angle(np.exp(1j * (live - wrapped))))[disk].max() < 1e-4
