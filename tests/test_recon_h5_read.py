"""Reading large arrays straight from the file."""

import threading

import h5py
import numpy as np
import pytest

from ptydy.recon import h5


@pytest.fixture
def arrays(tmp_path, monkeypatch):
    monkeypatch.setattr(h5, "READ_BLOCK", 1000)  # many blocks of a small array
    a = np.random.default_rng(0).random((1, 7, 31, 29), np.float32)
    p = tmp_path / "a.h5"
    with h5py.File(p, "w") as f:
        f["plain"] = a
        f["double"] = a.astype(">f8")
        f["small"] = a[0, 0, 0, :3]
        f["link"] = h5py.SoftLink("/plain")
        f.create_dataset("chunked", data=a, chunks=(1, 2, 16, 16))
        f.create_dataset("packed", data=a, compression="gzip", shuffle=True)
        f.create_dataset("unwritten", shape=(2, 3, 4), dtype="f4")
        f.create_dataset("empty", shape=(0, 4), dtype="f4")
    with h5py.File(tmp_path / "other.h5", "w") as f:
        f["first"] = np.zeros(5000)
        f["group/array"] = a + 1
    with h5py.File(p, "a") as f:
        f["other_file"] = h5py.ExternalLink("other.h5", "/group/array")
        f["other_group"] = h5py.ExternalLink("other.h5", "/group")
    return str(p), a


@pytest.mark.parametrize("name", ["plain", "double", "small", "link", "chunked", "packed",
                                  "unwritten", "empty", "other_file", "other_group/array"])
def test_equals_h5py(arrays, name):
    path, _ = arrays
    with h5py.File(path, "r") as f:
        want = f[name][()]
    got = h5.read_array(path, name)
    assert got.dtype == want.dtype
    np.testing.assert_array_equal(got, want)


def test_a_file_with_a_user_block(tmp_path):
    a = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    with h5py.File(tmp_path / "u.h5", "w", userblock_size=512) as f:
        f["a"] = a
    np.testing.assert_array_equal(h5.read_array(str(tmp_path / "u.h5"), "a"), a)


@pytest.mark.parametrize("name", ["plain", "chunked"])
def test_cancel(arrays, name):
    stop = threading.Event()
    stop.set()
    with pytest.raises(h5.Cancelled):
        h5.read_array(arrays[0], name, stop)


def test_which_arrays_skip_h5py(arrays):
    with h5py.File(arrays[0], "r") as f:
        direct = {n for n in ("plain", "double", "link", "chunked", "other_file",
                              "other_group/array") if h5._in_one_piece(f, f[n])}
    assert direct == {"plain", "double", "link"}
