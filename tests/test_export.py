"""Saving a dataset (``ptydy.io.writers``) and reading it back (``PtydyReader``): data,
calibration and metadata round-trip; the file loads in PtyRAD as it is."""

import math

import h5py
import numpy as np
import pytest

from ptydy.core.datacube import Calibration, DataCube
from ptydy.io import find_reader, open_datacube
from ptydy.io.base import is_memmap
from ptydy.io.formats import HDF5Reader, PtydyReader
from ptydy.io.writers import FORMAT, ExportOptions, ptyrad_hints, save_datacube


def cube(scan=(6, 7), detector=(8, 8), dtype=np.float32, **cal) -> DataCube:
    data = (np.random.default_rng(0).random(scan + detector) * 100).astype(dtype)
    values = dict(R_pixel_size=0.41, R_pixel_units="A", Q_pixel_size=0.823,
                  Q_pixel_units="mrad", QR_rotation=math.radians(12.5), QR_flip=True,
                  voltage=300e3)
    values.update(cal)
    return DataCube(data, Calibration(**values), name="scan_x7_y6.raw",
                    notes=["Raw frames 8×8 float32 with a 64-byte footer per frame",
                           "Memory-mapped (0.0 GB): data are read from disk as needed"],
                    metadata={"format": "raw", "transforms": [{"crop": [0, 6]}]})


def test_round_trip_4d_keeps_data_and_calibration(tmp_path):
    dc = cube()
    dc.calibration["convergence_semiangle_mrad"] = 21.4
    path = save_datacube(dc, tmp_path / "out.hdf5")
    assert path == tmp_path / "out.hdf5" and not list(tmp_path.glob("*.part"))
    with h5py.File(path, "r") as f:
        assert f.attrs["ptydy_format"] == FORMAT and f.attrs["dataset"] == "/dataset"
        d = f["/dataset"]
        assert d.shape == (6, 7, 8, 8) and d.dtype == np.float32
        assert d.chunks is None and d.compression is None  # contiguous: memory-mappable
        assert list(d.attrs["scan_shape"]) == [6, 7]
    back = open_datacube(path, in_memory=False)
    assert isinstance(find_reader(path), PtydyReader)
    assert is_memmap(back.data)
    np.testing.assert_array_equal(back.data, dc.data)
    cal = back.calibration
    assert cal.get_R_pixel_size() == pytest.approx(0.41) and cal.get_R_pixel_units() == "A"
    assert cal.get_Q_pixel_size() == pytest.approx(0.823) and cal.get_Q_pixel_units() == "mrad"
    assert cal.get_QR_rotation() == pytest.approx(math.radians(12.5))
    assert cal.get_QR_flip() is True
    assert cal["voltage"] == pytest.approx(300e3)
    assert cal["convergence_semiangle_mrad"] == pytest.approx(21.4)
    assert all(type(v) in (bool, int, float, str) for v in cal.to_dict().values())


def test_round_trip_3d_flattens_the_scan_row_by_row(tmp_path):
    dc = cube()
    path = save_datacube(dc, tmp_path / "flat.h5", ExportOptions(flatten_scan=True))
    with h5py.File(path, "r") as f:
        d = f["/dataset"]
        assert d.shape == (42, 8, 8)
        np.testing.assert_array_equal(d[7 * 2 + 3], dc.data[2, 3])  # row-major scan order
        assert list(d.attrs["axes"]) == ["scan", "det_row", "det_col"]
    for in_memory in (True, False):
        back = open_datacube(path, in_memory=in_memory)
        assert back.shape == dc.shape
        np.testing.assert_array_equal(back.data, dc.data)


def test_compression_chunks_one_pattern_and_reads_back(tmp_path):
    dc = cube(dtype=np.uint16)
    path = save_datacube(dc, tmp_path / "gz.h5", ExportOptions(compression=4))
    with h5py.File(path, "r") as f:
        d = f["/dataset"]
        assert d.compression == "gzip" and d.compression_opts == 4 and d.shuffle
        assert d.chunks == (1, 1, 8, 8)
    back = open_datacube(path, in_memory=False)  # compressed data cannot be mapped
    assert not is_memmap(back.data) and back.data.dtype == np.uint16
    np.testing.assert_array_equal(back.data, dc.data)


def test_own_key_is_found_again(tmp_path):
    dc = cube()
    path = save_datacube(dc, tmp_path / "k.h5", ExportOptions(key="data/dp"))
    with h5py.File(path, "r") as f:
        assert f.attrs["dataset"] == "/data/dp" and "/dataset" not in f
    back = open_datacube(path)
    np.testing.assert_array_equal(back.data, dc.data)
    assert back.metadata["dataset"] == "/data/dp"


@pytest.mark.parametrize("key", ["", "/", "/ptydy", "ptydy/x", "a//b"])
def test_bad_keys_are_refused_before_anything_is_written(tmp_path, key):
    target = tmp_path / "keep.h5"
    target.write_bytes(b"old")
    with pytest.raises(ValueError):
        save_datacube(cube(), target, ExportOptions(key=key))
    assert target.read_bytes() == b"old" and not list(tmp_path.glob("*.part"))


def test_a_failed_write_leaves_the_old_file(tmp_path, monkeypatch):
    import ptydy.io.writers as writers

    target = tmp_path / "keep.h5"
    target.write_bytes(b"old")

    def boom(*a, **k):
        raise RuntimeError("disk full")

    monkeypatch.setattr(writers, "_write_tree", boom)
    with pytest.raises(RuntimeError):
        save_datacube(cube(), target)
    assert target.read_bytes() == b"old" and not list(tmp_path.glob("*.part"))


def test_source_notes_and_reader_metadata_come_back(tmp_path):
    dc = cube()
    path = save_datacube(dc, tmp_path / "n.h5")
    back = open_datacube(path, in_memory=True)
    assert back.name == "n.h5"
    assert back.notes[0].startswith("ptydy export of scan_x7_y6.raw")
    assert "Raw frames 8×8 float32 with a 64-byte footer per frame" in back.notes
    assert not any(n.startswith("Memory-mapped") for n in back.notes)  # said of the old load
    assert back.metadata["transforms"] == [{"crop": [0, 6]}]
    source = back.metadata["export"]["source"]
    assert source["name"] == "scan_x7_y6.raw" and source["format"] == "raw"


def test_task_metadata_round_trips(tmp_path):
    extra = {"fast_acbf": {"aberrations": {"C10": -152.5, "C12a": 3.0},
                           "orientation": {"flipud": True, "fliplr": False,
                                           "transpose": True, "rotation_deg": -4.25},
                           "max_order": 2, "mode": "acBF", "max_alpha_px": None,
                           "labels": ["C10", "C12a"]}}
    path = save_datacube(cube(), tmp_path / "t.h5", extra=extra)
    with h5py.File(path, "r") as f:
        assert f["/ptydy/fast_acbf/aberrations"].attrs["C10"] == -152.5
    saved = open_datacube(path).metadata["export"]["fast_acbf"]
    assert saved["aberrations"] == {"C10": -152.5, "C12a": 3.0}
    assert saved["orientation"] == {"flipud": True, "fliplr": False, "transpose": True,
                                    "rotation_deg": -4.25}
    assert type(saved["orientation"]["flipud"]) is bool
    assert saved["max_order"] == 2 and saved["mode"] == "acBF"
    assert saved["labels"] == ["C10", "C12a"] and "max_alpha_px" not in saved


@pytest.mark.parametrize("name", ["calibration", "source", "ptyrad", "a/b", ""])
def test_task_groups_cannot_take_reserved_names(tmp_path, name):
    with pytest.raises(ValueError):
        save_datacube(cube(), tmp_path / "x.h5", extra={name: {"a": 1}})


def test_ptyrad_hints_from_the_calibration():
    dc = cube()
    dc.calibration["convergence_semiangle_mrad"] = 21.4
    h = ptyrad_hints(dc, ExportOptions())
    assert h["meas_params"] == {"key": "/dataset"}
    assert h["meas_reshape"] == [42, 8, 8]
    assert h["meas_Npix"] == 8
    assert (h["pos_N_scan_slow"], h["pos_N_scan_fast"], h["pos_N_scans"]) == (6, 7, 42)
    assert h["pos_scan_step_size"] == pytest.approx(0.41)
    assert h["meas_calibration"] == {"mode": "da", "value": pytest.approx(0.823)}
    assert h["probe_kv"] == pytest.approx(300.0)
    assert h["probe_conv_angle"] == pytest.approx(21.4)
    flat = ptyrad_hints(dc, ExportOptions(flatten_scan=True))
    assert "meas_reshape" not in flat


def test_ptyrad_hints_convert_nm_and_skip_what_is_unknown():
    dc = cube(R_pixel_size=0.05, R_pixel_units="nm", Q_pixel_size=0.2, Q_pixel_units="nm^-1")
    del dc.calibration._values["voltage"]
    h = ptyrad_hints(dc, ExportOptions(), conv_angle_mrad=18.0)
    assert h["pos_scan_step_size"] == pytest.approx(0.5)
    assert h["meas_calibration"] == {"mode": "dk", "value": pytest.approx(0.02)}
    assert h["probe_conv_angle"] == pytest.approx(18.0)
    assert "probe_kv" not in h
    bare = ptyrad_hints(DataCube(np.zeros((2, 3, 4, 5), np.float32)), ExportOptions())
    for key in ("pos_scan_step_size", "meas_calibration", "probe_kv", "probe_conv_angle",
                "meas_Npix"):  # a 4 × 5 detector is not square: PtyRAD needs one Npix
        assert key not in bare


def test_hints_are_written_with_the_file(tmp_path):
    path = save_datacube(cube(), tmp_path / "h.h5")
    hints = open_datacube(path).metadata["export"]["ptyrad"]
    assert hints["meas_params"] == {"key": "/dataset"} and hints["pos_N_scans"] == 42


def test_streams_a_memory_map_in_blocks(tmp_path, monkeypatch):
    import ptydy.io.writers as writers

    data = np.lib.format.open_memmap(tmp_path / "src.npy", mode="w+", dtype=np.float32,
                                     shape=(9, 5, 6, 6))
    data[:] = np.arange(data.size, dtype=np.float32).reshape(data.shape)
    data.flush()
    src = open_datacube(tmp_path / "src.npy", in_memory=False)
    monkeypatch.setattr(writers, "BLOCK_BYTES", 6 * 6 * 4 * 5 * 2)  # two scan rows a block
    seen = []
    save_datacube(src, tmp_path / "s.h5", progress=lambda d, t: seen.append((d, t)))
    assert seen[-1] == (9, 9) and len(seen) == 5
    np.testing.assert_array_equal(open_datacube(tmp_path / "s.h5").data, data)


def test_bin_on_load_scales_the_detector_pixel(tmp_path):
    path = save_datacube(cube(), tmp_path / "b.h5")
    back = open_datacube(path, bin_detector=2)
    assert back.det_shape == (4, 4)
    assert back.calibration.get_Q_pixel_size() == pytest.approx(0.823 * 2)


def test_plain_hdf5_still_goes_to_the_generic_reader(tmp_path):
    path = tmp_path / "plain.h5"
    with h5py.File(path, "w") as f:
        f["dp"] = np.zeros((2, 2, 3, 3), np.float32)
    assert isinstance(find_reader(path), HDF5Reader)


def test_flexible_loader_options_read_it_like_any_hdf5(tmp_path):
    from ptydy.io.selection import DATACUBE_ROLES, DimensionSelection

    dc = cube()
    path = save_datacube(dc, tmp_path / "f.h5")
    sel = DimensionSelection(DATACUBE_ROLES, (0, 0, 0, 0))
    back = open_datacube(path, dataset="/dataset", selection=sel)
    np.testing.assert_array_equal(back.data, dc.data)


def test_unsupported_suffix(tmp_path):
    with pytest.raises(ValueError, match="HDF5"):
        save_datacube(cube(), tmp_path / "x.npy")


def test_ptyrad_1x_loads_the_file_and_reshapes_it(tmp_path):
    hierarchy = pytest.importorskip("ptyrad.io.hierarchy")
    dc = cube()
    path = save_datacube(dc, tmp_path / "p.hdf5")
    hints = ptyrad_hints(dc, ExportOptions())
    meas = hierarchy.load_hdf5(str(path), key=hints["meas_params"]["key"])
    meas = meas.reshape(hints["meas_reshape"])  # what PtyRAD's meas_reshape does
    np.testing.assert_array_equal(meas, dc.data.reshape(42, 8, 8))


def test_ptyrad_hints_convert_um_and_pm():
    """RosettaSciIO's µm (read as "um") and pm scan steps; reciprocal µm detector pixels."""
    h = ptyrad_hints(cube(R_pixel_size=2e-5, R_pixel_units="um", Q_pixel_size=500.0,
                          Q_pixel_units="1/um"), ExportOptions())
    assert h["pos_scan_step_size"] == pytest.approx(0.2)
    assert h["meas_calibration"] == {"mode": "dk", "value": pytest.approx(0.05)}
    h = ptyrad_hints(cube(R_pixel_size=40.0, R_pixel_units="pm"), ExportOptions())
    assert h["pos_scan_step_size"] == pytest.approx(0.4)


def test_the_calibration_flags_are_saved(tmp_path):
    dc = cube(R_pixel_size=1.0, R_pixel_units="A")  # a real 1.0 Å step
    assert ptyrad_hints(dc, ExportOptions())["pos_scan_step_size"] == pytest.approx(1.0)
    dc.calibration["Q_calibrated"] = False  # e.g. a detector pixel known to be wrong
    back = open_datacube(save_datacube(dc, tmp_path / "x.h5")).calibration
    assert back.r_is_calibrated() and not back.q_is_calibrated()


def test_a_0_4_0_export_with_the_fake_calibration_reads_as_uncalibrated(tmp_path):
    """0.4.0's fast-acbf wrote 1 Å / 1 Å⁻¹ into uncalibrated datasets, and an export kept
    it (with no flags). That exact pair reads as uncalibrated, with a note."""
    import h5py

    dc = cube(R_pixel_size=1.0, R_pixel_units="A", Q_pixel_size=1.0, Q_pixel_units="A^-1")
    path = save_datacube(dc, tmp_path / "old.h5")
    with h5py.File(path, "r+") as f:  # as 0.4.0 wrote it
        f.attrs["ptydy_version"] = "0.4.0"
        for k in ("R_calibrated", "Q_calibrated"):
            del f["ptydy/calibration"].attrs[k]
    back = open_datacube(path)
    assert not back.calibration.r_is_calibrated() and not back.calibration.q_is_calibrated()
    assert any("1 Å" in n for n in back.notes)
    same = open_datacube(save_datacube(dc, tmp_path / "new.h5"))  # flags saved: kept
    assert same.calibration.r_is_calibrated()
