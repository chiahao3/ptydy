"""PtyRAD's own plotting functions drawn from a ReconModel of either layout."""

import numpy as np
import pytest

from ptydy.recon import figures
from ptydy.recon.model import open_model
from ptydy.recon.synthetic import write_v1_model, write_v2_model

pytest.importorskip("matplotlib")
pytest.importorskip("ptyrad.plotting")


@pytest.fixture(params=["v1", "v2", "v2-aberration"])
def model(request, tmp_path):
    if request.param == "v1":
        return open_model(write_v1_model(tmp_path / "m.hdf5", iteration=30))
    kw = {"probe_type": "aberration"} if request.param == "v2-aberration" else {}
    return open_model(write_v2_model(tmp_path / "m.hdf5", iteration=30, **kw))


def test_every_available_figure_draws(model):
    keys = [k for k, _ in figures.available(model)]
    assert {"loss", "learning_rates", "slice_thickness", "probe_r_amp", "probe_k_amp",
            "probe_k_phase", "pos", "convergence"} <= set(keys)
    if model.probe_type == "aberration" and figures.has_function("plot_aberration_trajectories"):
        assert "aberrations" in keys
    for key in keys:
        img = figures.draw_image(key, model, dpi=40)
        assert img.ndim == 3 and img.shape[2] == 4 and img.dtype == np.uint8, key
        assert img[..., :3].std() > 0, key  # not blank


def test_initial_probe_row(model, tmp_path):
    init = open_model(write_v2_model(tmp_path / "first.hdf5", iteration=1))
    fig = figures.draw("probe_r_amp", model, first=init)
    assert len(fig.axes) >= 2 * model.n_pmodes  # init row and opt row
    figures.close(fig)


def test_unknown_figure(model):
    with pytest.raises(KeyError):
        figures.draw("nope", model)
