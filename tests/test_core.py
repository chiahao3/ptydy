import numpy as np
import pytest

from ptydy.core import detectors as det
from ptydy.core import imaging
from ptydy.core.datacube import Calibration, DataCube
from ptydy.core.detectors import DetectorMode, DetectorShape


def test_datacube_shape_and_names(disk):
    dc, _ = disk
    assert dc.scan_shape == (24, 28) and dc.det_shape == (32, 36)
    assert (dc.R_Nx, dc.R_Ny, dc.Q_Nx, dc.Q_Ny) == dc.shape
    with pytest.raises(ValueError):
        DataCube(np.zeros((3, 3, 3)))


def test_mean_and_max_diffraction_match_numpy(disk):
    dc, _ = disk
    np.testing.assert_allclose(dc.mean_diffraction(), dc.data.mean(axis=(0, 1)), rtol=1e-6)
    np.testing.assert_allclose(dc.max_diffraction(), dc.data.max(axis=(0, 1)))


def test_calibration_py4dstem_accessors():
    cal = Calibration()
    assert not cal.r_is_calibrated() and not cal.q_is_calibrated()
    cal.set_R_pixel_size(0.4)
    cal.set_R_pixel_units("A")
    cal["voltage"] = 300e3
    cal.set_QR_rotation(np.pi / 2)
    assert cal.r_is_calibrated() and cal.get_R_pixel_size() == 0.4
    assert cal["voltage"] == 300e3 and cal.voltage_kv == 300
    assert cal.get_QR_rotation() == pytest.approx(np.pi / 2)
    assert "anything" not in cal
    copy = cal.copy()
    copy.set_R_pixel_size(1.0)
    assert cal.get_R_pixel_size() == 0.4


def test_masks_count_pixels():
    shape = (40, 40)
    circ = det.detector_mask(det.circle(20, 20, 5), shape)
    assert circ.sum() == np.count_nonzero(
        (np.indices(shape)[0] - 20) ** 2 + (np.indices(shape)[1] - 20) ** 2 <= 25)
    ann = det.detector_mask(det.annulus(20, 20, 8, 5), shape)  # radii given in either order
    outer = det.detector_mask(det.circle(20, 20, 8), shape)
    assert ann.sum() == outer.sum() - circ.sum()
    rect = det.detector_mask(det.rectangle(2, 5, 3, 9), shape)
    assert rect.sum() == 3 * 6


@pytest.mark.parametrize("shape", ["circle", "annulus", "rectangle"])
def test_integrating_and_max_match_brute_force(disk, shape):
    dc, _ = disk
    info = {"circle": det.circle(15, 17, 7), "annulus": det.annulus(15, 17, 3, 9),
            "rectangle": det.rectangle(10, 20, 12, 25)}[shape]
    mask = det.detector_mask(info, dc.det_shape)
    data = dc.data.astype(np.float64)
    vi = det.virtual_image(dc.data, info)
    np.testing.assert_allclose(vi, (data * mask).sum(axis=(2, 3)), rtol=1e-5)
    info["mode"] = DetectorMode.MAXIMUM
    vmax = det.virtual_image(dc.data, info)
    np.testing.assert_allclose(vmax, np.where(mask, data, -np.inf).max(axis=(2, 3)))


def test_point_detector_and_progress(disk):
    dc, _ = disk
    calls = []
    vi = det.virtual_image(dc.data, det.point(3, 4))
    np.testing.assert_array_equal(vi, dc.data[:, :, 3, 4])
    det.virtual_image(dc.data, det.circle(15, 17, 7), progress=lambda i, n: calls.append((i, n)))
    assert calls and calls[-1] == (24, 24)


def test_com_recovers_disk_shifts(disk):
    dc, truth = disk
    info = det.circle(*truth["center"], truth["radius"] + 4, mode=DetectorMode.COM_X)
    com_x = det.virtual_image(dc.data, info)
    info["mode"] = DetectorMode.COM_Y
    com_y = det.virtual_image(dc.data, info)
    # background of 1 count dilutes the shift a little; the correlation must be near perfect
    assert np.corrcoef(com_x.ravel(), truth["shift_x"].ravel())[0, 1] > 0.99
    assert np.corrcoef(com_y.ravel(), truth["shift_y"].ravel())[0, 1] > 0.99
    info["mode"] = DetectorMode.COM
    z = det.virtual_image(dc.data, info)
    np.testing.assert_allclose(z.real, com_x)
    np.testing.assert_allclose(z.imag, com_y)


def test_icom_recovers_phase(disk):
    dc, truth = disk
    info = det.circle(*truth["center"], truth["radius"] + 4, mode=DetectorMode.ICOM)
    phi = det.virtual_image(dc.data, info)
    assert np.corrcoef(phi.ravel(), truth["phi"].ravel())[0, 1] > 0.98


def test_integrate_gradient_exact_on_fourier_gradient():
    rng = np.random.default_rng(0)
    phi = rng.normal(size=(16, 20))
    phi -= phi.mean()
    k = np.fft.fftfreq(20)[None, :], np.fft.fftfreq(16)[:, None]
    gx = np.real(np.fft.ifft2(2j * np.pi * k[0] * np.fft.fft2(phi)))
    gy = np.real(np.fft.ifft2(2j * np.pi * k[1] * np.fft.fft2(phi)))
    # Nyquist rows/columns are lost in a real gradient; compare away from them
    rec = det.integrate_gradient(gx, gy)
    assert np.corrcoef(rec.ravel(), phi.ravel())[0, 1] > 0.95


def test_rotate_com_quarter_turn():
    gx, gy = det.rotate_com(np.array([1.0]), np.array([0.0]), np.pi / 2)
    np.testing.assert_allclose([gx[0], gy[0]], [0.0, 1.0], atol=1e-12)
    gx, gy = det.rotate_com(np.array([1.0]), np.array([0.0]), 0.0, flip=True)
    np.testing.assert_allclose([gx[0], gy[0]], [0.0, 1.0])


def test_virtual_diffraction(disk):
    dc, _ = disk
    np.testing.assert_array_equal(det.virtual_diffraction(dc.data, det.point(2, 3)),
                                  dc.data[2, 3])
    rect = det.rectangle(1, 4, 2, 6)
    np.testing.assert_allclose(det.virtual_diffraction(dc.data, rect),
                               dc.data[1:4, 2:6].astype(np.float64).sum(axis=(0, 1)))
    rect["mode"] = DetectorMode.MAXIMUM
    np.testing.assert_allclose(det.virtual_diffraction(dc.data, rect),
                               dc.data[1:4, 2:6].max(axis=(0, 1)))
    rect["mode"] = DetectorMode.MEAN
    np.testing.assert_allclose(det.virtual_diffraction(dc.data, rect),
                               dc.data[1:4, 2:6].astype(np.float64).mean(axis=(0, 1)))
    with pytest.raises(ValueError):
        det.virtual_diffraction(dc.data, det.circle(3, 3, 2))


def test_rectangles_clip_to_image():
    rs, cs = det.clip_rectangle({"row0": -5, "row1": 100, "col0": 10, "col1": 3}, (20, 30))
    assert (rs.start, rs.stop, cs.start, cs.stop) == (0, 20, 10, 11)


def test_describe_and_dict_access():
    info = det.circle(1, 2, 3)
    assert info["shape"] is DetectorShape.CIRCLE and info.shape.name == "CIRCLE"
    assert info.get("geometry")["R"] == 3 and info["geometry"]["x"] == 2
    assert "circle" in det.describe(info)


def test_scaling_and_levels():
    img = np.array([[0.0, 1.0], [10.0, 100.0]])
    assert imaging.scale(img, imaging.Scaling.LOG)[1, 1] == pytest.approx(2.0)
    assert imaging.scale(img, imaging.Scaling.SQRT)[1, 0] == pytest.approx(np.sqrt(10))
    lo, hi = imaging.percentile_levels(np.ones((4, 4)))
    assert hi > lo


def test_fft_and_ewpc_shapes():
    rng = np.random.default_rng(1)
    img = rng.normal(size=(20, 24))
    assert imaging.image_fft(img).shape == (24, 24)  # square: one k step on both axes
    assert np.iscomplexobj(imaging.image_fft(img, complex_output=True))
    assert imaging.ewpc(np.abs(img)).shape == (24, 24)  # square, as the FFT


@pytest.mark.parametrize("shape", [(64, 128), (128, 64), (96, 96)])
def test_fft_of_a_non_square_image_has_one_k_step(shape):
    """k steps are 1/(Ny dx) and 1/(Nx dx): drawn with square pixels, the FFT of a
    64 × 128 scan put one spatial frequency at half the radius along y. The same
    frequency (1/8 per pixel) along x and y now lands at the same radius."""
    ny, nx = shape
    y, x = np.mgrid[:ny, :nx]
    img = np.cos(2 * np.pi * x / 8) + np.cos(2 * np.pi * y / 8)
    f = imaging.image_fft(img)
    n = max(shape)
    assert f.shape == (n, n)
    c = n // 2
    row = f[c].copy()
    col = f[:, c].copy()
    row[c - 2:c + 3] = col[c - 2:c + 3] = 0  # the (removed) mean and its window leakage
    assert abs(int(np.argmax(row)) - c) == abs(int(np.argmax(col)) - c) == n // 8


def test_complex_to_rgb_hue_follows_phase():
    z = np.array([[1.0 + 0j, -1.0 + 0j, 0.0]])
    rgb = imaging.complex_to_rgb(z, 0, 100)
    assert rgb.shape == (1, 3, 3)
    assert rgb[0, 2].max() == 0.0  # zero magnitude is black
    assert not np.allclose(rgb[0, 0], rgb[0, 1])  # opposite phases differ in colour


def test_fill_mask_finds_rotation_fill_but_keeps_inner_zeros():
    from scipy import ndimage

    from ptydy.core.imaging import fill_mask, percentile_levels

    rng = np.random.default_rng(3)
    img = 100 + rng.normal(0, 1, (64, 64))
    img[30, 30] = 0.0  # a genuine zero inside the data
    rot = ndimage.rotate(img, 25, reshape=True, order=1, cval=0.0)
    valid = fill_mask(rot)
    assert valid is not None and valid[rot.shape[0] // 2, rot.shape[1] // 2]
    assert not valid[0, 0]
    lo, hi = percentile_levels(rot[valid], 0.5, 99.5)
    assert 90 < lo < hi < 110  # the fill and its interpolated rim no longer set the range
    assert fill_mask(img) is None  # no border-connected fill


@pytest.mark.parametrize("shape", [(32, 64), (64, 32), (48, 48)])
def test_ewpc_of_a_non_square_pattern_has_one_step(shape):
    """EWPC is the FFT of log(DP): a cropped, non-square detector had two steps and a
    stretched cepstrum, like the image FFT. One periodicity along both axes now lands at
    one radius."""
    ny, nx = shape
    y, x = np.mgrid[:ny, :nx]
    dp = np.exp(np.cos(2 * np.pi * x / 8) + np.cos(2 * np.pi * y / 8))
    e = imaging.ewpc(dp)
    n = max(shape)
    assert e.shape == (n, n)
    c = n // 2
    row, col = e[c].copy(), e[:, c].copy()
    row[c - 2:c + 3] = col[c - 2:c + 3] = 0
    assert abs(int(np.argmax(row)) - c) == abs(int(np.argmax(col)) - c) == n // 8


def test_calibration_state_is_an_explicit_flag():
    """"Size exactly 1.0 means uncalibrated" made a real 1.0 Å step (or 1 mrad pixel)
    uncalibrated. Each space now has a flag: given, or set with its size and units (length
    units: calibrated; pixels: not), or, for files without it, read from the units."""
    from ptydy.core.datacube import Calibration

    assert not Calibration().r_is_calibrated() and not Calibration().q_is_calibrated()
    one = Calibration(R_pixel_size=1.0, R_pixel_units="A", Q_pixel_size=1.0,
                      Q_pixel_units="mrad")
    assert one.r_is_calibrated() and one.q_is_calibrated()
    assert not Calibration(R_pixel_size=0.4, R_pixel_units="pixels").r_is_calibrated()
    assert not Calibration(R_pixel_size=1.0, R_pixel_units="A",
                           R_calibrated=False).r_is_calibrated()  # the flag wins
    cal = Calibration()
    cal.set_R_pixel_size(0.4)
    assert not cal.r_is_calibrated()  # still in pixels
    cal.set_R_pixel_units("nm")
    assert cal.r_is_calibrated() and cal["R_calibrated"] is True
    cal["R_pixel_units"] = "pixels"
    assert not cal.r_is_calibrated()
    assert cal.copy().to_dict() == cal.to_dict()


def test_log_scaling_clips_relative_to_the_maximum():
    """Log clipped at an absolute 10⁻³: an image of small values (a normalised intensity)
    drew as one flat field. The floor is now 10⁻⁶ of the image's maximum."""
    small = np.array([[1e-13, 1e-7], [1e-6, 1e-5]])
    out = imaging.scale(small, imaging.Scaling.LOG)
    assert out[1, 1] == pytest.approx(-5.0) and out[0, 1] == pytest.approx(-7.0)
    assert out[0, 0] == pytest.approx(-11.0)  # 10⁻⁶ of 10⁻⁵: clipped there
    counts = np.array([[0.0, -3.0], [10.0, 1e4]])  # zeros and negative noise
    out = imaging.scale(counts, imaging.Scaling.LOG)
    assert out[0, 0] == out[0, 1] == pytest.approx(-2.0) and out[1, 1] == pytest.approx(4.0)
    assert np.all(np.isfinite(imaging.scale(np.zeros((2, 2)), imaging.Scaling.LOG)))
    assert imaging.scale(small, imaging.Scaling.LOG, floor=1e-8)[0, 0] == pytest.approx(-8.0)


def test_a_stack_takes_one_log_floor():
    """Slices of one stack are clipped at the same value (the stack's), as they share
    their display levels."""
    stack = np.stack([np.full((4, 4), 1e-3), np.full((4, 4), 1e3)])
    stack[0, 0, 0] = stack[1, 0, 0] = 0.0
    floor = imaging.log_floor(stack)
    assert floor == pytest.approx(1e-3)
    lo, hi = imaging.stack_levels(stack, 0, 100, scaling=imaging.Scaling.LOG,
                                  max_zero_fraction=1.0)
    assert (lo, hi) == pytest.approx((-3.0, 3.0))


@pytest.mark.parametrize("kind", ["normal", "ties", "constant", "outliers", "striped"])
def test_percentiles_of_a_large_array(monkeypatch, kind):
    """Bracketed percentiles equal numpy's, also where the sample misleads."""
    from ptydy.core import imaging

    monkeypatch.setattr(imaging, "LARGE", 1000)
    rng = np.random.default_rng(1)
    a = rng.normal(size=300_000).astype(np.float32)
    if kind == "ties":
        a = np.round(a)
    elif kind == "constant":
        a[:] = 3
    elif kind == "outliers":
        a[:50] = 1e6
    elif kind == "striped":  # the sample (every 3rd value) sees only one of the stripes
        a[::3] += 100
    for q in ((0.0, 100.0), (0.5, 99.5), (2.0, 98.0), (50.0, 50.0)):
        np.testing.assert_allclose(imaging._percentiles(a, q),
                                   np.percentile(a.astype(np.float64), q), rtol=1e-6)
