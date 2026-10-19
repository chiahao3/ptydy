"""The model cache used to flip through saved iterations."""

import os
import time

import numpy as np

from ptydy.recon.cache import ModelCache, default_budget
from ptydy.recon.model import open_model
from ptydy.recon.synthetic import write_v2_model


def test_lru_eviction_by_bytes(tmp_path):
    paths = [write_v2_model(tmp_path / f"model_iter{i:04d}.hdf5", iteration=i) for i in (1, 2, 3)]
    models = [open_model(p) for p in paths]
    size = models[0].nbytes
    cache = ModelCache(budget_bytes=int(2.5 * size))
    for p, m in zip(paths, models, strict=True):
        cache.put(p, m)
    assert len(cache) == 2 and cache.get(paths[0]) is None  # the oldest went
    assert cache.get(paths[1]) is models[1]  # now most recent
    cache.put(paths[0], models[0])
    assert cache.get(paths[2]) is None and cache.get(paths[1]) is models[1]
    assert cache.nbytes <= cache.budget


def test_rewritten_file_is_not_served_stale(tmp_path):
    p = write_v2_model(tmp_path / "model_iter0001.hdf5", iteration=1)
    cache = ModelCache()
    cache.put(p, open_model(p))
    time.sleep(0.01)
    write_v2_model(p, iteration=2)
    os.utime(p, (time.time() + 5, time.time() + 5))
    assert cache.get(p) is None


def test_one_model_larger_than_the_budget_is_kept(tmp_path):
    p = write_v2_model(tmp_path / "m.hdf5")
    cache = ModelCache(budget_bytes=10)
    m = open_model(p)
    cache.put(p, m)
    assert cache.get(p) is m and len(cache) == 1


def test_default_budget_is_sane():
    b = default_budget()
    assert 256 * 2**20 <= b <= 8 * 2**30
    assert isinstance(np.int64(b).item(), int)


def test_discard(tmp_path):
    a = write_v2_model(tmp_path / "a.hdf5")
    b = write_v2_model(tmp_path / "b.hdf5")
    cache = ModelCache()
    cache.put(a, open_model(a))
    cache.put(b, open_model(b))
    cache.discard(a)
    cache.discard(tmp_path / "never.hdf5")
    assert cache.get(a) is None and cache.get(b) is not None and len(cache) == 1
