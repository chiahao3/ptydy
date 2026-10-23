"""Dataset transforms (ptydy.core.transform): crop / slice / sub-sample / bin, flips and
transposes, axis permutation, and what they do to the calibration."""

import math

import numpy as np
import pytest

from ptydy.core import detectors as det
from ptydy.core.datacube import Calibration, DataCube
from ptydy.core.detectors import DetectorMode
from ptydy.core.transform import (
    AxisCrop,
    Flips,
    Transform,
    apply,
    apply_to_array,
    parse_slice,
    slice_text,
    transform_calibration,
)
from ptydy.testing import disk_datacube


def ramp(shape=(6, 7, 8, 9), dtype=np.float32):
    return np.arange(np.prod(shape), dtype=dtype).reshape(shape)


# ---------------------------------------------------------------------- slice text
@pytest.mark.parametrize("text, n, expected", [
    (":", 10, (0, 10, 1)),
    ("", 10, (0, 10, 1)),
    ("2:8", 10, (2, 8, 1)),
    ("::3", 10, (0, 10, 3)),
    ("1::2", 10, (1, 10, 2)),
    ("-4:", 10, (6, 10, 1)),
    ("5", 10, (5, 6, 1)),
    ("[2:6:2]", 10, (2, 6, 2)),
    ("0:100", 10, (0, 10, 1)),
])
def test_parse_slice(text, n, expected):
    assert parse_slice(text, n) == expected


@pytest.mark.parametrize("text", ["1:2:3:4", "::0", "::-1", "a:b", "8:2", "12"])
def test_parse_slice_rejects(text):
    with pytest.raises(ValueError):
        parse_slice(text, 10)


def test_slice_text_round_trips():
    assert slice_text(0, 10, 1, 10) == ":"
    assert slice_text(0, 10, 2, 10) == "::2"
    assert slice_text(2, 8, 1, 10) == "2:8"
    assert slice_text(5, 6, 1, 10) == "5"
    for start, stop, step in [(1, 9, 3), (0, 4, 1), (3, 10, 2)]:
        assert parse_slice(slice_text(start, stop, step, 10), 10)[:1] == (start,)


# ---------------------------------------------------------------------- identity and shape
def test_identity():
    t = Transform()
    assert t.is_identity()
    data = ramp()
    out = apply_to_array(data, t)
    np.testing.assert_array_equal(out, data)
    assert out is not data and out.flags.c_contiguous


def test_crop_step_and_bin_match_numpy():
    data = ramp((10, 11, 12, 13))
    t = Transform(crop=(AxisCrop(1, 9, 2), AxisCrop(0, None, 1, 2),
                        AxisCrop(2, 10, 1), AxisCrop(0, None, 3)))
    ref = data[1:9:2, :, 2:10, ::3]
    ref = ref[:, :10].reshape(4, 5, 2, 8, 5).sum(axis=2)
    assert t.output_shape(data.shape) == ref.shape
    np.testing.assert_array_equal(apply_to_array(data, t), ref)


def test_bin_trims_the_remainder_after_the_crop():
    data = ramp((5, 4, 7, 6))
    t = Transform(crop=(AxisCrop(), AxisCrop(), AxisCrop(0, None, 1, 3), AxisCrop()))
    ref = data[:, :, :6].reshape(5, 4, 2, 3, 6).sum(axis=3)
    np.testing.assert_array_equal(apply_to_array(data, t), ref)
    assert t.output_shape(data.shape) == (5, 4, 2, 6)


def test_binned_integers_do_not_overflow():
    data = np.full((2, 2, 4, 4), 60000, dtype=np.uint16)
    t = Transform(crop=(AxisCrop(), AxisCrop(), AxisCrop(bin=4), AxisCrop(bin=4)))
    out = apply_to_array(data, t)
    assert out.dtype == np.uint32
    assert out[0, 0, 0, 0] == 60000 * 16


def test_flips_and_transposes_match_numpy():
    data = ramp()
    t = Transform(scan=Flips(ud=True, transpose=True), det=Flips(lr=True, ud=True))
    ref = np.flip(data, 0).transpose(1, 0, 2, 3)
    ref = np.flip(np.flip(ref, 2), 3)
    np.testing.assert_array_equal(apply_to_array(data, t), ref)


def test_permutation_is_applied_last():
    data = ramp()
    t = Transform(crop=(AxisCrop(1, 5), AxisCrop(), AxisCrop(), AxisCrop(0, None, 2)),
                  permutation=(2, 3, 0, 1))
    ref = data[1:5, :, :, ::2].transpose(2, 3, 0, 1)
    out = apply_to_array(data, t)
    np.testing.assert_array_equal(out, ref)
    assert t.output_shape(data.shape) == ref.shape


def test_everything_together_with_bins_follows_the_axes():
    data = ramp((8, 6, 10, 12))
    t = Transform(crop=(AxisCrop(0, 8, 1, 2), AxisCrop(), AxisCrop(0, None, 1, 5),
                        AxisCrop(0, None, 2)),
                  scan=Flips(transpose=True), det=Flips(lr=True), permutation=(0, 1, 3, 2))
    ref = data.reshape(4, 2, 6, 10, 12).sum(axis=1)
    ref = ref.reshape(4, 6, 2, 5, 12).sum(axis=3)[..., ::2]
    ref = np.flip(ref.transpose(1, 0, 2, 3), 3).transpose(0, 1, 3, 2)
    out = apply_to_array(data, t)
    np.testing.assert_array_equal(out, ref)
    assert out.shape == t.output_shape(data.shape)


def test_chunks_and_progress(tmp_path):
    data = ramp((9, 5, 6, 7))
    mm = np.lib.format.open_memmap(tmp_path / "d.npy", "w+", np.float32, data.shape)
    mm[:] = data
    mm.flush()
    seen = []
    t = Transform(crop=(AxisCrop(1, None, 1), AxisCrop(), AxisCrop(1, 5), AxisCrop()),
                  scan=Flips(ud=True))
    out = apply_to_array(mm, t, progress=lambda i, n: seen.append((i, n)),
                         chunk_bytes=2 * 5 * 4 * 7 * 4)
    np.testing.assert_array_equal(out, np.flip(data[1:, :, 1:5], 0))
    assert not isinstance(out, np.memmap)
    assert seen[-1] == (8, 8) and len(seen) == 4


def test_invalid_permutation_and_crop():
    with pytest.raises(ValueError):
        Transform(permutation=(0, 0, 1, 2)).validate((4, 4, 4, 4))
    with pytest.raises(ValueError):
        Transform(crop=(AxisCrop(3, 2), AxisCrop(), AxisCrop(), AxisCrop())).validate(
            (4, 4, 4, 4))
    with pytest.raises(ValueError):
        Transform(crop=(AxisCrop(bin=5), AxisCrop(), AxisCrop(), AxisCrop())).validate(
            (4, 4, 4, 4))


# ---------------------------------------------------------------------- calibration
def cal(**kw):
    base = dict(R_pixel_size=0.5, R_pixel_units="A", Q_pixel_size=0.02, Q_pixel_units="A^-1",
                voltage=300e3)
    base.update(kw)
    return Calibration(**base)


def test_pixel_sizes_follow_step_and_bin():
    t = Transform(crop=(AxisCrop(step=2), AxisCrop(step=2), AxisCrop(bin=2), AxisCrop(bin=2)))
    new, notes = transform_calibration(cal(), t)
    assert new.get_R_pixel_size() == pytest.approx(1.0)
    assert new.get_Q_pixel_size() == pytest.approx(0.04)
    assert new["voltage"] == 300e3
    assert notes == []


def test_uneven_sampling_keeps_the_size_and_says_so():
    t = Transform(crop=(AxisCrop(step=2), AxisCrop(), AxisCrop(), AxisCrop()))
    new, notes = transform_calibration(cal(), t)
    assert new.get_R_pixel_size() == 0.5
    assert any("scan" in n.lower() for n in notes)


def test_space_swap_swaps_calibrations():
    new, notes = transform_calibration(cal(), Transform(permutation=(2, 3, 0, 1)))
    assert (new.get_R_pixel_size(), new.get_R_pixel_units()) == (0.02, "A^-1")
    assert (new.get_Q_pixel_size(), new.get_Q_pixel_units()) == (0.5, "A")


def test_mixed_permutation_keeps_calibration_with_a_note():
    new, notes = transform_calibration(cal(QR_rotation=0.3), Transform(permutation=(0, 2, 1, 3)))
    assert new.get_R_pixel_size() == 0.5 and new.get_QR_rotation() == 0.3
    assert notes


def _orientation(c: Calibration) -> np.ndarray:
    """The detector-to-scan matrix of ptydy's convention (see detectors.rotate_com)."""
    cx, cy = rotate_com(np.array([1.0, 0.0]), np.array([0.0, 1.0]),
                        c.get_QR_rotation(), c.get_QR_flip())
    return np.array([[cx[0], cx[1]], [cy[0], cy[1]]])


def rotate_com(cx, cy, rot, flip):
    return det.rotate_com(cx, cy, rot, flip)


FLIPS = [Flips(), Flips(ud=True), Flips(lr=True), Flips(transpose=True),
         Flips(ud=True, lr=True), Flips(ud=True, transpose=True),
         Flips(lr=True, transpose=True), Flips(True, True, True)]


@pytest.mark.parametrize("scan", FLIPS)
@pytest.mark.parametrize("detf", FLIPS[::3] + [Flips(True, True, True)])
@pytest.mark.parametrize("rot, flip", [(0.0, False), (0.4, False), (-1.1, True)])
def test_orientation_follows_flips(scan, detf, rot, flip):
    """CoM measured on the transformed data and rotated with the new calibration equals the
    original's scan-frame CoM, carried over to the transformed scan grid."""
    rng = np.random.default_rng(0)
    data = rng.random((5, 6, 7, 8)) ** 4
    c = cal(QR_rotation=rot, QR_flip=flip)
    full = det.rectangle(0, 7, 0, 8, DetectorMode.COM)
    t = Transform(scan=scan, det=detf)
    new, notes = transform_calibration(c, t)
    assert notes == []

    com = det.virtual_image(data, full)
    gx, gy = det.rotate_com(com.real, com.imag, rot, flip)
    out = apply_to_array(data, t)
    full2 = det.rectangle(0, out.shape[2], 0, out.shape[3], DetectorMode.COM)
    com2 = det.virtual_image(out, full2)
    gx2, gy2 = det.rotate_com(com2.real, com2.imag, new.get_QR_rotation(), new.get_QR_flip())

    # the original field, carried to the new scan grid: positions and vectors
    field = np.stack([gx, gy], -1)[:, :, None, :]  # (rows, cols, 1, 2): no detector flips
    moved = apply_to_array(field, Transform(scan=scan))[:, :, 0]
    s = scan.matrix()
    expected = moved @ s.T
    np.testing.assert_allclose(np.stack([gx2, gy2], -1), expected, atol=1e-9)


def test_icom_of_flipped_data_is_the_flipped_phase():
    """End to end: iCoM of a transformed disk dataset, with the updated calibration, gives
    the transformed phase (the rotation would be off by a flip otherwise)."""
    dc, truth = disk_datacube(scan_shape=(24, 24))
    t = Transform(scan=Flips(lr=True), det=Flips(ud=True, transpose=True))
    new = apply(dc, t)
    disk = det.circle(*truth["center"], truth["radius"] + 4, DetectorMode.ICOM)
    g = disk["geometry"]
    r, c = g["row"], g["col"]
    n = dc.det_shape
    # the disk centre on the transformed detector: flip rows, then transpose
    r2, c2 = n[0] - 1 - r, c
    disk2 = det.circle(c2, r2, truth["radius"] + 4, DetectorMode.ICOM)
    calib = new.calibration
    icom = det.virtual_image(new.data, disk2, qr_rotation=calib.get_QR_rotation(),
                             qr_flip=calib.get_QR_flip())
    phi = np.flip(truth["phi"], 1)
    corr = np.corrcoef(icom.ravel(), phi.ravel())[0, 1]
    assert corr > 0.95
    # with the old calibration the result is wrong
    bad = det.virtual_image(new.data, disk2)
    assert np.corrcoef(bad.ravel(), phi.ravel())[0, 1] < 0.5


# ---------------------------------------------------------------------- DataCube
def test_apply_makes_a_new_datacube():
    dc = DataCube(ramp(), calibration=cal(), name="scan", metadata={"a": 1})
    t = Transform(crop=(AxisCrop(0, 4), AxisCrop(), AxisCrop(step=2), AxisCrop(step=2)))
    new = apply(dc, t)
    assert new is not dc and new.data is not dc.data
    assert new.shape == (4, 7, 4, 5)
    assert new.calibration is not dc.calibration
    assert new.calibration.get_Q_pixel_size() == pytest.approx(0.04)
    assert dc.calibration.get_Q_pixel_size() == pytest.approx(0.02)  # untouched
    assert new.metadata["a"] == 1 and new.metadata["transforms"][-1] == t.to_dict()
    assert dc.metadata.get("transforms") is None
    assert any("scan rows :4" in n for n in new.notes)
    assert new.source == dc.source


def test_describe():
    t = Transform(crop=(AxisCrop(0, 4), AxisCrop(), AxisCrop(step=2), AxisCrop(bin=2)),
                  det=Flips(lr=True), permutation=(1, 0, 2, 3))
    text = t.describe((6, 7, 8, 9))
    assert text == ("scan rows :4; detector rows ::2; detector columns bin 2; "
                    "detector flip ↔; axes → (1, 0, 2, 3)")
    assert Transform().describe((6, 7, 8, 9)) == "no change"


def test_to_dict_round_trip():
    t = Transform(crop=(AxisCrop(1, 5, 2, 1), AxisCrop(), AxisCrop(bin=2), AxisCrop()),
                  scan=Flips(ud=True), permutation=(0, 1, 3, 2))
    assert Transform.from_dict(t.to_dict()) == t


def test_angle_wraps():
    new, _ = transform_calibration(cal(QR_rotation=math.radians(170)),
                                   Transform(det=Flips(ud=True, lr=True)))
    assert -math.pi < new.get_QR_rotation() <= math.pi


@pytest.mark.parametrize("t", [
    Transform(permutation=(2, 3, 0, 1)),
    Transform(crop=(AxisCrop(1, None, 1, 2), AxisCrop(), AxisCrop(0, None, 2), AxisCrop(bin=3)),
              scan=Flips(lr=True), det=Flips(ud=True, transpose=True),
              permutation=(3, 2, 1, 0)),
])
def test_tiled_copy_for_far_strides(t, monkeypatch):
    """The space swap reads the source in tiles (rows would stride through all of it)."""
    import ptydy.core.transform as tr

    data = ramp((9, 8, 10, 12))
    ref = apply_to_array(data, t)
    monkeypatch.setattr(tr, "TILE_STRIDE", 0)
    monkeypatch.setattr(tr, "TILE", (3, 2))
    seen = []
    out = apply_to_array(data, t, progress=lambda i, n: seen.append((i, n)))
    np.testing.assert_array_equal(out, ref)
    assert seen and seen[-1][0] == seen[-1][1]


def test_transforms_carry_the_calibration_state():
    """Rescaling or swapping pixel sizes is not a new calibration: an axis flagged
    uncalibrated stays so (and the flags swap with the spaces)."""
    cal = Calibration(R_pixel_size=1.0, R_pixel_units="A", R_calibrated=False,
                      Q_pixel_size=0.02, Q_pixel_units="A^-1")
    t = Transform(crop=(AxisCrop(step=2), AxisCrop(step=2), AxisCrop(), AxisCrop()))
    new, _ = transform_calibration(cal, t)
    assert new.get_R_pixel_size() == 2.0
    assert not new.r_is_calibrated() and new.q_is_calibrated()
    swapped, _ = transform_calibration(cal, Transform(permutation=(2, 3, 0, 1)))
    assert swapped.r_is_calibrated() and not swapped.q_is_calibrated()
