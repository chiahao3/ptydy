"""Reciprocal-space readout: |k| in Å⁻¹ and the scattering angle in mrad under the cursor,
for a calibrated diffraction pattern and for an FFT; the diffraction centre (k = 0) and
how a transform carries it."""

import math

import numpy as np
import pytest

from ptydy.core import transform as tr
from ptydy.core.datacube import Calibration
from ptydy.core.units import KSpace, electron_wavelength, fft_kspace
from ptydy.recon.synthetic import wavelength as approx_wavelength


@pytest.mark.parametrize("kv", [60.0, 80.0, 200.0, 300.0])
def test_electron_wavelength(kv):
    assert electron_wavelength(kv) == pytest.approx(approx_wavelength(kv), rel=1e-4)
    assert electron_wavelength(300.0) == pytest.approx(0.019687, rel=1e-4)
    with pytest.raises(ValueError):
        electron_wavelength(0.0)


def test_kspace_magnitude_and_angle():
    lam = electron_wavelength(300.0)
    ks = KSpace.of((10, 20), dk=0.01, wavelength=lam)
    assert ks.dtheta == pytest.approx(0.01 * lam * 1e3)  # θ = λ k (small angle), in mrad
    assert ks.at(10, 20) == (0.0, 0.0)
    k, theta = ks.at(13, 24)  # 3, 4 pixels from the centre: 5 pixels
    assert k == pytest.approx(0.05)
    assert theta == pytest.approx(0.05 * lam * 1e3)
    text = ks.text(13, 24)
    assert "0.05 Å⁻¹" in text and "mrad" in text
    assert "d 20 Å" in text  # d = 1 / |k|
    assert ks.d(13, 24) == pytest.approx(20.0)
    assert ks.d(10, 20) is None and "d " not in ks.text(10, 20)  # k = 0: no spacing
    # from an angular calibration: the same thing the other way round
    ks2 = KSpace.of((10, 20), mrad=ks.dtheta, wavelength=lam)
    assert ks2.dk == pytest.approx(0.01)
    # no wavelength: only what the calibration gives
    only_k = KSpace.of((0, 0), dk=0.01)
    assert only_k.dtheta is None and "mrad" not in only_k.text(3, 4)
    only_mrad = KSpace.of((0, 0), mrad=0.5)
    assert only_mrad.dk is None and "Å⁻¹" not in only_mrad.text(3, 4)
    assert only_mrad.d(3, 4) is None and "d " not in only_mrad.text(3, 4)  # needs |k|
    assert "2.5 mrad" in only_mrad.text(3, 4)
    assert ks.radius_px(ks.dtheta * 7) == pytest.approx(7)
    assert only_k.radius_px(10.0) is None


def test_fft_kspace():
    lam = electron_wavelength(80.0)
    ks = fft_kspace(50, 0.25, lam)
    assert ks.origin == (25, 25)  # fftshift: zero frequency at N // 2
    assert ks.dk == pytest.approx(1 / (50 * 0.25))
    freq = np.fft.fftshift(np.fft.fftfreq(50, 0.25))
    k, _ = ks.at(25, 32)
    assert k == pytest.approx(abs(freq[32]))
    assert fft_kspace(50, None, lam) is None


def test_calibration_q_space():
    lam = electron_wavelength(300.0)
    cal = Calibration(Q_pixel_size=0.02, Q_pixel_units="A^-1", voltage=300e3)
    ks = cal.q_space((32, 36))
    assert ks.origin == (16, 18)  # the detector centre (as an FFT's) unless calibrated
    assert ks.dk == pytest.approx(0.02) and ks.dtheta == pytest.approx(0.02 * lam * 1e3)
    cal.set_Q_origin(12.5, 17.0)
    assert cal.q_space((32, 36)).origin == (12.5, 17.0)
    cal.set_Q_origin(None)
    assert cal.q_space((32, 36)).origin == (16, 18)
    nm = Calibration(Q_pixel_size=0.2, Q_pixel_units="nm^-1")
    assert nm.q_space((8, 8)).dk == pytest.approx(0.02)
    assert nm.q_space((8, 8)).dtheta is None  # no voltage
    mrad = Calibration(Q_pixel_size=0.5, Q_pixel_units="mrad", voltage=300e3)
    assert mrad.q_space((8, 8)).dk == pytest.approx(0.5e-3 / lam)
    assert Calibration().q_space((8, 8)) is None  # pixels: nothing to say
    assert Calibration(Q_pixel_size=1.0, Q_pixel_units="?").q_space((8, 8)) is None


def _origin_after(t, shape, origin):
    cal = Calibration(Q_pixel_size=0.02, Q_pixel_units="A^-1")
    cal.set_Q_origin(*origin)
    new, notes = tr.transform_calibration(cal, t, shape)
    return new.get_Q_origin(), notes


def _brightest(a):
    return tuple(int(v) for v in np.unravel_index(np.argmax(a), a.shape))


@pytest.mark.parametrize("t", [
    tr.Transform(crop=(tr.AxisCrop(),) * 2 + (tr.AxisCrop(3, 27), tr.AxisCrop(5, None))),
    tr.Transform(crop=(tr.AxisCrop(),) * 2 + (tr.AxisCrop(step=2), tr.AxisCrop(1, None, 3))),
    tr.Transform(crop=(tr.AxisCrop(),) * 2 + (tr.AxisCrop(bin=2), tr.AxisCrop(bin=2))),
    tr.Transform(det=tr.Flips(ud=True)),
    tr.Transform(det=tr.Flips(lr=True, transpose=True)),
    tr.Transform(crop=(tr.AxisCrop(),) * 2 + (tr.AxisCrop(2, 30, 1, 2),) * 2,
                 det=tr.Flips(ud=True, lr=True)),
    tr.Transform(permutation=(1, 0, 3, 2)),
])
def test_transform_carries_the_diffraction_centre(t):
    """The centre follows the data: put one bright pixel at it, transform the data and
    the calibration, and the bright pixel is where the new centre says."""
    shape = (2, 3, 32, 36)
    origin = (14.0, 22.0)
    data = np.zeros(shape, np.float32)
    data[:, :, 14, 22] = 1.0
    out = tr.apply_to_array(data, t)
    new_origin, _ = _origin_after(t, shape, origin)
    pattern = out[0, 0] if tuple(t.permutation)[:2] in ((0, 1), (1, 0)) else None
    assert pattern is not None
    # binning: the bright pixel falls in the bin whose centre is half a bin away
    r, c = new_origin
    br, bc = _brightest(pattern)
    assert abs(br - r) <= 0.5 and abs(bc - c) <= 0.5


def test_transform_without_a_centre_keeps_none_and_a_swap_drops_it():
    cal = Calibration(Q_pixel_size=0.02, Q_pixel_units="A^-1")
    new, _ = tr.transform_calibration(cal, tr.Transform(det=tr.Flips(ud=True)), (2, 3, 8, 8))
    assert new.get_Q_origin() is None
    origin, notes = _origin_after(tr.Transform(permutation=(2, 3, 0, 1)), (2, 3, 8, 8),
                                  (4.0, 4.0))
    assert origin is None and any("centre" in n for n in notes)
    # no shape given (older callers): the centre cannot be carried, so it goes
    cal.set_Q_origin(3.0, 3.0)
    new, notes = tr.transform_calibration(cal, tr.Transform(det=tr.Flips(ud=True)))
    assert new.get_Q_origin() is None and any("centre" in n for n in notes)
    # nothing done to the detector: kept as it is, even without a shape
    new, _ = tr.transform_calibration(cal, tr.Transform(scan=tr.Flips(ud=True)))
    assert new.get_Q_origin() == (3.0, 3.0)


def test_binned_centre_formula():
    """A bin of b samples at step s from start a has its centre at a + s (j b + (b-1)/2):
    origin o maps to j = ((o - a) / s - (b - 1) / 2) / b."""
    o, a, s, b = 14.0, 2, 1, 2
    t = tr.Transform(crop=(tr.AxisCrop(),) * 2 + (tr.AxisCrop(a, None, s, b),) * 2)
    (r, c), _ = _origin_after(t, (1, 1, 32, 36), (o, o))
    assert r == pytest.approx(((o - a) / s - (b - 1) / 2) / b)
    assert math.isclose(r, c)


def test_export_keeps_the_diffraction_centre(tmp_path):
    from ptydy.io import ExportOptions, open_datacube, save_datacube
    from ptydy.testing import disk_datacube

    dc, _ = disk_datacube()
    dc.calibration.set_Q_origin(14.5, 17.25)
    save_datacube(dc, tmp_path / "rt.h5", ExportOptions())
    back = open_datacube(tmp_path / "rt.h5")
    assert back.calibration.get_Q_origin() == (14.5, 17.25)
    assert back.calibration.q_space(back.det_shape).origin == (14.5, 17.25)
