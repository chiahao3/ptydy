"""PtyRAD reconstruction outputs: model files, recon folders, probe tools (no Qt).

- :mod:`.model`: ``open_model`` reads a ``model_iter*.hdf5`` of PtyRAD v1 or v2 into a
  :class:`~.model.ReconModel` (one set of fields for both layouts)
- :mod:`.phaser`: the same for the state files of phaser (simple support)
- :mod:`.folder`: a recon folder (saved iterations, figures, log, params) and its live
  status while PtyRAD writes to it
- :mod:`.probe`: probe views (real / Fourier, amplitude / phase, ...) and propagation
- :mod:`.aberrations`: fit the aberration function χ of a probe mode
- :mod:`.figures`: PtyRAD's own plotting functions on a ``ReconModel`` (needs PtyRAD and
  matplotlib)
- :mod:`.synthetic`: small v1 / v2 files and folders for tests and demos

Nothing here imports PtyRAD unless a function says so: ptydy reads both layouts with
h5py, so outputs from any PtyRAD version open without installing it.
"""

__all__ = ["FORMAT_LABELS", "V1", "V2", "NotAPtyradModel", "ReconModel", "detect_format",
           "is_model_file", "open_model", "param"]


def __getattr__(name: str):
    # lazy: importing the package (e.g. the GUI at start-up) does not import h5py
    if name in __all__:
        from . import model

        return getattr(model, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
