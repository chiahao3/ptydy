import h5py
import numpy as np
import pytest

from ptydy.io import NeedsSelection, ReadError, ScanShapeRequired, find_reader, open_datacube
from ptydy.io.base import bin_frames, is_memmap
from ptydy.io.formats import (
    EmdfileReader,
    HDF5Reader,
    NumpyReader,
    RawFramesReader,
    scan_shape_from_name,
)
from ptydy.io.selection import (
    ROLE_DETECTOR_X,
    ROLE_DETECTOR_Y,
    ROLE_FIXED,
    ROLE_FLATTENED_SCAN,
    ROLE_SCAN_X,
    ROLE_SCAN_Y,
    DimensionSelection,
    default_roles,
)

RNG = np.random.default_rng(0)


def cube(shape=(3, 4, 8, 6), dtype=np.float32):
    return RNG.random(shape).astype(dtype)


def write_empad(path, data):
    rows, cols, nr, nc = data.shape
    frames = np.zeros((rows * cols, nr + 2, nc), dtype=np.float32)
    frames[:, :nr] = data.reshape(-1, nr, nc)
    frames[:, nr:] = -1  # footer rows must not leak into the data
    frames.tofile(path)


def test_scan_shape_from_name():
    assert scan_shape_from_name("scan_x60_y40.raw") == (40, 60)
    assert scan_shape_from_name("PSO_50x_50y_100z_432step_x128_y64.raw") == (64, 128)
    assert scan_shape_from_name("frames.raw") is None


def test_empad_raw_memmapped_and_exact(tmp_path):
    data = cube((5, 7, 16, 16))
    p = tmp_path / "scan_x7_y5.raw"
    write_empad(p, data)
    dc = open_datacube(p, in_memory=False, det_shape=(16, 16))
    assert isinstance(find_reader(p), RawFramesReader)
    assert dc.shape == (5, 7, 16, 16) and is_memmap(dc.data)
    np.testing.assert_array_equal(dc.data, data)
    assert any("file name" in n for n in dc.notes)
    loaded = open_datacube(p, in_memory=True, det_shape=(16, 16))
    assert not is_memmap(loaded.data)
    np.testing.assert_array_equal(loaded.data, data)


def test_raw_without_footer_and_unknown_scan(tmp_path):
    data = cube((2, 3, 8, 8))
    p = tmp_path / "frames.raw"
    data.tofile(p)  # 6 frames, no footer, not square
    with pytest.raises(ScanShapeRequired) as err:
        open_datacube(p, det_shape=(8, 8), gap=0)
    assert err.value.n_frames == 6
    dc = open_datacube(p, det_shape=(8, 8), gap=0, scan_shape=(2, 3))
    np.testing.assert_array_equal(dc.data, data)
    with pytest.raises(ReadError):
        open_datacube(p, det_shape=(8, 8), gap=0, scan_shape=(4, 4))


def test_npy_4d_and_3d(tmp_path):
    data = cube((4, 4, 5, 6))
    np.save(tmp_path / "a.npy", data)
    np.save(tmp_path / "b.npy", data.reshape(16, 5, 6))
    dc = open_datacube(tmp_path / "a.npy")
    assert isinstance(find_reader(tmp_path / "a.npy"), NumpyReader)
    np.testing.assert_array_equal(dc.data, data)
    dc3 = open_datacube(tmp_path / "b.npy")  # 16 frames -> square 4 x 4
    np.testing.assert_array_equal(dc3.data, data)
    assert any("square" in n for n in dc3.notes)


def write_emdfile(path, data, calibration):
    with h5py.File(path, "w") as f:
        f.attrs["emd_group_type"] = "file"
        f.attrs["authoring_program"] = "emdfile"
        root = f.create_group("datacube_root")
        root.attrs["emd_group_type"] = "root"
        g = root.create_group("datacube")
        g.attrs["emd_group_type"] = "array"
        g.create_dataset("data", data=data)
        cal = root.create_group("metadatabundle/calibration")
        for k, v in calibration.items():
            cal.create_dataset(k, data=v)
        cal.create_dataset("_root_treepath", data="/datacube_root")


def test_emdfile_reads_calibration_and_memmaps(tmp_path):
    data = cube()
    p = tmp_path / "x.h5"
    write_emdfile(p, data, {"R_pixel_size": 0.7, "R_pixel_units": "A", "Q_pixel_size": 1.02,
                            "Q_pixel_units": "mrad", "QR_flip": False})
    assert isinstance(find_reader(p), EmdfileReader)
    dc = open_datacube(p, in_memory=False)
    assert is_memmap(dc.data)
    np.testing.assert_array_equal(dc.data, data)
    cal = dc.calibration
    assert cal.get_R_pixel_size() == pytest.approx(0.7) and cal.get_Q_pixel_units() == "mrad"
    assert "_root_treepath" not in cal


def test_emdfile_binning_scales_q_pixel(tmp_path):
    data = cube((2, 2, 8, 8))
    p = tmp_path / "x.h5"
    write_emdfile(p, data, {"Q_pixel_size": 0.5, "Q_pixel_units": "mrad"})
    dc = open_datacube(p, bin_detector=2)
    assert dc.shape == (2, 2, 4, 4)
    np.testing.assert_allclose(dc.data, bin_frames(data, 2))
    assert dc.calibration.get_Q_pixel_size() == pytest.approx(1.0)


def test_generic_hdf5_single_4d_array(tmp_path):
    data = cube()
    p = tmp_path / "plain.h5"
    with h5py.File(p, "w") as f:
        f.create_dataset("meta/scale", data=1.0)
        f.create_dataset("measurement/frames", data=data, chunks=(1, 4, 8, 6))
    assert isinstance(find_reader(p), HDF5Reader)
    dc = open_datacube(p)
    np.testing.assert_array_equal(dc.data, data)
    assert dc.metadata["dataset"] == "/measurement/frames"


def test_generic_hdf5_needs_selection_then_maps_axes(tmp_path):
    data = cube((3, 4, 8, 6))
    p = tmp_path / "multi.h5"
    with h5py.File(p, "w") as f:
        f.create_dataset("a", data=data)
        f.create_dataset("c", data=3 * data)  # two 4D arrays: ambiguous
        f.create_dataset("b", data=np.stack([data, 2 * data]))  # 5D: (2, 3, 4, 8, 6)
    with pytest.raises(NeedsSelection) as err:
        open_datacube(p)
    assert any(c.startswith("/b") for c in err.value.candidates)
    # take the second copy of the 5D array and swap the detector axes
    sel = DimensionSelection((ROLE_FIXED, ROLE_SCAN_Y, ROLE_SCAN_X, ROLE_DETECTOR_X,
                              ROLE_DETECTOR_Y), (1, 0, 0, 0, 0))
    dc = open_datacube(p, dataset="/b", selection=sel)
    np.testing.assert_allclose(dc.data, 2 * data.transpose(0, 1, 3, 2))


def test_flattened_scan_in_hdf5(tmp_path):
    data = cube((4, 5, 8, 6))
    p = tmp_path / "flat.mat"
    with h5py.File(p, "w") as f:
        f.create_dataset("dp", data=data.reshape(20, 8, 6))
    with pytest.raises(NeedsSelection):
        open_datacube(p)
    dc = open_datacube(p, dataset="/dp", scan_shape=(4, 5))
    np.testing.assert_array_equal(dc.data, data)
    assert any("MATLAB" in n for n in dc.notes)


def test_zarr_store(tmp_path):
    zarr = pytest.importorskip("zarr")
    data = cube()
    p = tmp_path / "x.zarr"
    root = zarr.open_group(str(p), mode="w")
    root.create_array("frames", data=data)
    dc = open_datacube(p)
    np.testing.assert_array_equal(dc.data, data)


@pytest.mark.parametrize("version", [2, 3])
def test_zarr_folder_resolves_from_inside_and_without_suffix(tmp_path, version):
    """A Zarr store is a folder: a file dialog hands back a file inside it (``zarr.json``,
    ``.zgroup``, an array's metadata), and a store need not end in ``.zarr``. Each maps
    to the store's top folder, which opens."""
    zarr = pytest.importorskip("zarr")
    from ptydy.io.hierarchy import open_source, zarr_store_root

    data = cube()
    for name in ("x.zarr", "plain"):
        p = tmp_path / f"v{version}" / name
        root = zarr.open_group(str(p), mode="w", zarr_format=version)
        root.create_array("frames", data=data)
        root.create_array("other", data=data[0])
        meta = "zarr.json" if version == 3 else ".zgroup"
        array_meta = "zarr.json" if version == 3 else ".zarray"
        assert zarr_store_root(p) == p
        assert zarr_store_root(p / meta) == p
        assert zarr_store_root(p / "frames" / array_meta) == p  # the top, not the array
        assert zarr_store_root(p / "frames") == p
        for inside in (p, p / meta, p / "frames" / array_meta):
            dc = open_datacube(inside)
            np.testing.assert_array_equal(dc.data, data)
            assert dc.name.split(":")[0] == name  # the store, not the file picked in it
            source = open_source(str(inside))
            try:
                assert {c.name for c in source.scan().children} == {"frames", "other"}
            finally:
                source.close()
    plain = tmp_path / "folder"
    plain.mkdir()
    h5 = plain / "a.h5"
    h5.write_bytes(b"")
    assert zarr_store_root(plain) is None and zarr_store_root(h5) is None


def test_zarr_store_root_single_array(tmp_path):
    zarr = pytest.importorskip("zarr")
    from ptydy.io.hierarchy import zarr_store_root

    p, data = tmp_path / "arr", cube()
    zarr.save_array(str(p), data)
    assert zarr_store_root(p / "zarr.json") == p
    np.testing.assert_array_equal(open_datacube(p).data, data)


def test_unknown_file(tmp_path):
    p = tmp_path / "x.txt"
    p.write_text("hi")
    with pytest.raises(ReadError):
        open_datacube(p)


# ---------------------------------------------------------------------- real data
@pytest.mark.data
def test_real_empad_mos2(data_file):
    p = data_file("phaser/sample_data/experimental_mos2/scan_x60_y60.raw")
    dc = open_datacube(p, in_memory=False)
    assert dc.shape == (60, 60, 128, 128)
    # EMPAD frames: the footer is gone and counts are finite
    assert np.isfinite(dc.data[30, 30]).all()


@pytest.mark.data
def test_real_emdfile_calibration(data_file):
    p = data_file("emdfile/C60_120kV.hdf5")
    dc = open_datacube(p, in_memory=False)
    assert dc.shape == (256, 256, 128, 128)
    assert dc.calibration.get_Q_pixel_units() == "mrad"
    assert dc.calibration.r_is_calibrated()


@pytest.mark.data
def test_real_mat_flattened(data_file):
    p = data_file("ptyrad/data/PSO/sample_data_PrScO3.mat")
    with pytest.raises(NeedsSelection):
        open_datacube(p)
    dc = open_datacube(p, dataset="/dp", scan_shape=(64, 64))
    assert dc.shape == (64, 64, 256, 256)


def test_chunked_sources_are_read_in_whole_chunks():
    """Each HDF5 / Zarr chunk is decompressed once: slabs start on chunk boundaries."""
    from ptydy.io.base import ReadOptions, finish_array

    data = np.zeros((12, 1, 2048, 2048), np.float16)  # 8 MB rows: 8-row slabs by default
    data[:, 0, 0, 0] = np.arange(12)

    class Chunked:  # a sliceable source like h5py.Dataset
        shape, dtype, chunks = data.shape, data.dtype, (5, 1, 256, 256)
        starts: list[int] = []

        def __getitem__(self, rows):
            self.starts.append(rows.start)
            return data[rows]

    source = Chunked()
    out = finish_array(source, ReadOptions(in_memory=True))
    np.testing.assert_array_equal(out, data)
    assert all(start % 5 == 0 for start in source.starts)


def _npz_reads(monkeypatch) -> list[str]:
    """The arrays read from any ``.npz`` from now on (each read decompresses it whole)."""
    reads: list[str] = []
    real = np.lib.npyio.NpzFile.__getitem__

    def getitem(self, key):
        reads.append(key)
        return real(self, key)

    monkeypatch.setattr(np.lib.npyio.NpzFile, "__getitem__", getitem)
    return reads


def test_npz_reads_only_the_array_it_opens(tmp_path, monkeypatch):
    a = np.random.default_rng(0).random((3, 4, 5, 6)).astype(np.float32)
    path = tmp_path / "two.npz"
    np.savez(path, a=a, other=np.zeros(1000), scan=np.zeros((2, 3)))
    reads = _npz_reads(monkeypatch)
    dc = open_datacube(path)
    np.testing.assert_array_equal(dc.data, a)
    assert reads == ["a"] and dc.name == "two.npz:a"


def test_npz_with_several_stacks_needs_selection_then_opens_from_the_loader(tmp_path,
                                                                          monkeypatch):
    """The flexible loader names arrays as paths ("/a"); the reader takes them."""
    from ptydy.io.hierarchy import open_source

    a = np.arange(3 * 4 * 5 * 6, dtype=np.float32).reshape(3, 4, 5, 6)
    b = np.arange(12 * 5 * 6, dtype=np.uint16).reshape(12, 5, 6)
    path = tmp_path / "two.npz"
    np.savez(path, a=a, b=b)
    with pytest.raises(NeedsSelection) as e:
        open_datacube(path)
    assert sorted(e.value.candidates) == ["a", "b"]
    reads = _npz_reads(monkeypatch)
    source = open_source(str(path))
    root = source.scan()
    assert {(c.path, c.shape, c.dtype) for c in root.children} == \
        {("/a", (3, 4, 5, 6), "float32"), ("/b", (12, 5, 6), "uint16")}
    assert reads == []  # listing the archive reads no array
    np.testing.assert_array_equal(source.get_array("/b"), b)
    sel = DimensionSelection(tuple(default_roles(4)), (0, 0, 0, 0))
    np.testing.assert_array_equal(open_datacube(path, dataset="/a", selection=sel).data, a)
    sel = DimensionSelection((ROLE_FLATTENED_SCAN, ROLE_DETECTOR_Y, ROLE_DETECTOR_X),
                             (0, 0, 0), ((3, 4), None, None))
    dc = open_datacube(path, dataset="/b", selection=sel)
    np.testing.assert_array_equal(dc.data, b.reshape(3, 4, 5, 6))


def test_in_memory_arrays_are_not_copied_again():
    """A reader's freshly built in-memory array (an .npz array, mapped axes) is the
    dataset: copying it again doubled the memory while loading."""
    from ptydy.io.base import ReadOptions, finish_array

    a = np.zeros((4, 5, 6, 7), np.float32)
    for in_memory in (None, True, False):
        assert finish_array(a, ReadOptions(in_memory=in_memory)) is a
    part = a[:2]  # a view of a larger array: copied, so the larger one can go
    assert not np.shares_memory(finish_array(part, ReadOptions(in_memory=True)), a)
    view = a.transpose(1, 0, 2, 3)  # not C-contiguous: copied into a contiguous array
    out = finish_array(view, ReadOptions(in_memory=True))
    assert out.flags.c_contiguous and not np.shares_memory(out, a)
    np.testing.assert_array_equal(out, view)


def test_blockfile_through_rosettasciio(tmp_path):
    """RosettaSciIO is a default dependency: a file it writes opens with the same data."""
    from rsciio.blockfile import file_writer

    data = np.random.default_rng(0).integers(0, 255, (4, 5, 16, 16), dtype=np.uint8)
    names = ("y", "x", "dy", "dx")
    axes = [{"name": n, "size": s, "index_in_array": i, "scale": 1.0, "offset": 0.0,
             "units": "nm" if i < 2 else "cm", "navigate": i < 2}
            for i, (n, s) in enumerate(zip(names, data.shape, strict=True))]
    path = tmp_path / "scan.blo"
    file_writer(str(path), {"data": data, "axes": axes, "metadata": {},
                            "original_metadata": {}, "attributes": {"_lazy": False}})
    dc = open_datacube(path)
    np.testing.assert_array_equal(np.asarray(dc.data), data)
