"""Recon folders: saved iterations, figure series, log progress and the live status."""

import os
import time
from pathlib import Path

import pytest

from ptydy.recon import folder as fo
from ptydy.recon.synthetic import log_line, write_png, write_recon_folder, write_v2_model

RUNS = Path(os.environ.get("PTYDY_TEST_RUNS", "no-test-runs"))
"""Real PtyRAD output folders for the ``data`` tests, which skip without them."""


@pytest.fixture(params=["v1", "v2"])
def run(request, tmp_path):
    return write_recon_folder(tmp_path / "run", version=request.param)


def test_index_of_a_finished_run(run):
    rf = fo.ReconFolder(run, settle_s=0)
    assert rf.iterations == [5, 10, 15, 20]
    assert rf.model_path(10).name == "model_iter0010.hdf5"
    assert set(rf.figures) == {"summary_loss", "summary_probe_modes_real_amp"}
    assert sorted(rf.figures["summary_loss"]) == [5, 10, 15, 20]
    assert "summary_pos_grouping" in rf.static_figures
    assert rf.figure_path("summary_loss", 12) == rf.figures["summary_loss"][10]  # at or before
    assert rf.params_path.name == "demo.yaml"
    assert rf.planned_iterations() == 20
    st = rf.status()
    assert st.state == fo.FINISHED
    assert st.iteration == 20 and st.loss == pytest.approx(0.5 * 2.718281828 ** (-20 / 6) + 0.3,
                                                           abs=1e-3)
    assert st.seconds_per_iter == pytest.approx(1.25)
    assert st.planned == 20 and st.eta_s == 0


def test_log_progress_is_read_incrementally(tmp_path):
    run = write_recon_folder(tmp_path / "run", iterations=(5,), finished=False)
    rf = fo.ReconFolder(run, settle_s=0)
    assert rf.log.iterations[-1] == 5 and not rf.log.finished
    log = next(run.glob("*_ptyrad_log.txt"))
    with open(log, "a") as f:
        f.write(log_line(6, 0.4))
        f.write("\n" + log_line(7, 0.39)[:30])  # half a line: not read yet
    ch = rf.refresh()
    assert ch.log and rf.log.iterations[-1] == 6
    with open(log, "a") as f:
        f.write(log_line(7, 0.39)[30:] + "\n")
    rf.refresh()
    assert rf.log.iterations[-1] == 7 and rf.log.losses[-1] == pytest.approx(0.39)
    assert "loss_single" in rf.log.terms


def test_new_model_is_reported_once_it_settles(tmp_path):
    run = write_recon_folder(tmp_path / "run", iterations=(5,), finished=False)
    rf = fo.ReconFolder(run, settle_s=30)
    assert rf.iterations == []  # all files just written: not settled
    rf.settle_s = 0
    assert rf.refresh().new_models == [5]
    write_v2_model(run / "model_iter0010.hdf5", iteration=10)
    write_png(run / "summary_loss_iter0010.png")
    ch = rf.refresh()
    assert ch.new_models == [10] and ch.figures
    assert rf.refresh().new_models == []


def test_status_running_stalled_failed(tmp_path):
    run = write_recon_folder(tmp_path / "run", iterations=(5,), finished=False)
    rf = fo.ReconFolder(run, settle_s=0)
    log = next(run.glob("*_ptyrad_log.txt"))
    now = log.stat().st_mtime
    assert rf.status(now=now + 5).state == fo.RUNNING
    st = rf.status(now=now + 5)
    assert st.planned == 20 and st.eta_s == pytest.approx(15 * 1.25)
    assert rf.status(now=now + 3600).state == fo.STALLED
    with open(log, "a") as f:
        f.write("Traceback (most recent call last):\n  File x\nRuntimeError: CUDA out of memory\n")
    rf.refresh()
    st = rf.status(now=now + 5)
    assert st.state == fo.FAILED and "out of memory" in st.message


def test_folder_without_log_is_saved_state(tmp_path):
    run = write_recon_folder(tmp_path / "run", iterations=(5, 10), log=False)
    st = fo.ReconFolder(run, settle_s=0).status()
    assert st.state == fo.SAVED and st.iteration == 10


def test_series_with_other_stems(tmp_path):
    d = tmp_path / "hyper"
    d.mkdir()
    write_v2_model(d / "model_error_0.49902_t0000_C10_166_iter0002.hdf5", iteration=2)
    write_v2_model(d / "model_error_0.53709_t0001_C10_153_iter0002.hdf5", iteration=2)
    rf = fo.ReconFolder(d, settle_s=0)
    assert len(rf.series) == 2 and rf.iterations == [2]


def test_find_runs_lists_recon_folders(tmp_path):
    write_recon_folder(tmp_path / "out" / "a", iterations=(5,))
    write_recon_folder(tmp_path / "out" / "b" / "deeper", iterations=(5, 10), finished=False)
    (tmp_path / "out" / "empty").mkdir()
    runs = fo.find_runs(tmp_path / "out")
    names = sorted(r.path.name for r in runs)
    assert names == ["a", "deeper"]
    deeper = next(r for r in runs if r.path.name == "deeper")
    assert deeper.n_saved == 2 and deeper.iteration == 10
    assert fo.is_recon_folder(tmp_path / "out" / "a")
    assert not fo.is_recon_folder(tmp_path / "out")


def test_classify_paths(tmp_path):
    run = write_recon_folder(tmp_path / "run", iterations=(5,))
    assert fo.classify(run) == "run"
    assert fo.classify(run / "model_iter0005.hdf5") == "model"
    assert fo.classify(tmp_path) == "runs"
    assert fo.classify(tmp_path / "nothing.txt") is None


@pytest.mark.data
def test_real_v2_folder_with_figures():
    paths = sorted((RUNS / "v2").glob("*_pixel_*"))
    if not paths:
        pytest.skip("no v2 run in PTYDY_TEST_RUNS")
    t0 = time.perf_counter()
    rf = fo.ReconFolder(paths[0])
    assert time.perf_counter() - t0 < 2.0
    saved = sorted(int(m.stem[-4:]) for m in paths[0].glob("model_iter*.hdf5"))
    assert rf.iterations == saved
    assert "summary_loss" in rf.figures and "summary_probe_propagation" in rf.figures
    assert rf.planned_iterations() == saved[-1]
    st = rf.status()
    assert st.state == fo.FINISHED and st.iteration == saved[-1]


def test_wall_clock_time_per_iteration_from_log_stamps(tmp_path):
    """The log's "in N sec" is the compute time; the ETA needs the wall-clock time between
    iterations (saving, figures, a shared GPU), from the line time stamps."""
    run = write_recon_folder(tmp_path / "run", iterations=(5,), log=False, finished=False)
    lines = [log_line(i, 0.4, seconds=24.6, stamp=f"2026-10-13 22:{10 + 2 * i:02d}:00,000")
             for i in range(1, 9)]  # 120 s apart
    (run / "20261013_221000_ptyrad_log.txt").write_text("\n".join(lines) + "\n")
    rf = fo.ReconFolder(run, settle_s=0)
    assert rf.log.compute_seconds_per_iter() == pytest.approx(24.6)
    assert rf.log.seconds_per_iter() == pytest.approx(120.0)
    st = rf.status(now=rf.log.path.stat().st_mtime)
    assert st.seconds_per_iter == pytest.approx(120.0)
    assert st.eta_s == pytest.approx((20 - 8) * 120.0)


def test_params_from_the_yaml_before_the_first_model(tmp_path):
    pytest.importorskip("yaml")
    run = tmp_path / "run"
    run.mkdir()
    (run / "p.yaml").write_text("experiment: {kv: 300, conv_angle: 21.4}\n"
                                "recon: {niter: 100}\noutput: {save_every: 10}\n")
    (run / "20261013_ptyrad_log.txt").write_text(log_line(1, 0.5) + "\n")
    rf = fo.ReconFolder(run, settle_s=0)
    assert rf.params()["experiment"]["kv"] == 300
    assert rf.planned_iterations() == 100 and rf.save_every() == 10
    assert rf.next_save(3) == 10


def test_hypertune_folder_lists_its_trials_and_itself(tmp_path):
    """A hypertune study writes collated model_error_*_iterNNNN.hdf5 next to one folder per
    trial: it is a folder of runs (the trials) that is also a run (the collated files)."""
    study = tmp_path / "hypertune_TPESampler"
    study.mkdir()
    write_v2_model(study / "model_error_0.49902_t0000_C10_166_iter0002.hdf5", iteration=2)
    write_recon_folder(study / "t0000_full", iterations=(2,))
    write_recon_folder(study / "t0001_full", iterations=(2,))
    assert fo.classify(study) == "runs"
    runs = fo.find_runs(study)
    assert {r.path for r in runs} == {study, study / "t0000_full", study / "t0001_full"}


@pytest.mark.parametrize("lines,device", [
    (["2026-10-13 01:18:27,090 - Available CUDA GPUs: ['NVIDIA RTX 5000 Ada Generation', "
      "'NVIDIA RTX 5000 Ada Generation']",
      "2026-10-13 01:18:27,140 - Selected GPU device: cuda:0 (NVIDIA RTX 5000 Ada Generation)"],
     "NVIDIA RTX 5000 Ada Generation (cuda:0)"),
    (["2026-10-13 01:18:27,140 - Specified to use CPU (gpuid='cpu')."], "CPU"),
    (["x - GPU ID specifed as 0 but no GPU found. Using CPU instead."], "CPU"),
    (["x - Selected GPU device: MPS (Apple Silicon)"], "MPS (Apple Silicon)"),
    (["x - Available CUDA GPUs: ['A100', 'A100']", "x - Launching 2 region workers on GPUs [0, 1]",
      "x - Region sync backend: nccl (one region per GPU)"], "2 × A100 (cuda:0, cuda:1; region mode)"),
    (["2026-10-13 12:22:51,767 - Region sync backend: nccl (one region per GPU)",
      "x - JIT auto-detection passed: torch.compile smoke test succeeded on device 'cuda:0' with",
      "x - [regions] iter 1: loss 0.68671 (core-weighted mean over 2 regions), slowest region"],
     "2 GPUs (region mode, one region per GPU)"),
    (["x - Region sync backend: gloo (gloo: GPUs shared or CPU)",
      "x - [regions] iter 1: loss 0.68671 (core-weighted mean over 4 regions), slowest"],
     "4 regions on shared GPUs or CPU (region mode)"),
    (["x - obja            : torch.Size([1, 4, 583, 583])    , torch.float32   , device:cpu, grad:True"],
     "CPU"),
    (["x - JIT auto-detection passed: torch.compile smoke test succeeded on device 'cuda:1' with",
      "x - Available CUDA GPUs: ['RTX A', 'RTX B']"], "RTX B (cuda:1)"),
])
def test_device_from_the_log(tmp_path, lines, device):
    run = tmp_path / "run"
    run.mkdir()
    (run / "20261013_ptyrad_log.txt").write_text("\n".join(lines) + "\n" + log_line(1, 0.5) + "\n")
    assert fo.ReconFolder(run, settle_s=0).log.device == device


def test_whole_log_is_kept(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "20261013_ptyrad_log.txt").write_text("\n".join(log_line(i, 0.5) for i in range(1, 2001)) + "\n")
    log = fo.ReconFolder(run, settle_s=0).log
    assert len(log.lines) == 2000 and log.lines[0].endswith("in 1.250 sec")


def test_classify_reads_no_model_files(tmp_path, monkeypatch):
    """classify() answers "are there runs here?" on every drop and open; it must not read
    each run's model (find_runs does, for the loss of runs without a log)."""
    import ptydy.recon.model as rm

    for i in range(3):
        write_recon_folder(tmp_path / "out" / f"run_{i}", iterations=(5,), log=False,
                           figures=False)
    (tmp_path / "empty" / "a" / "b").mkdir(parents=True)
    reads = []
    real = rm.open_model
    monkeypatch.setattr(rm, "open_model", lambda *a, **k: reads.append(a) or real(*a, **k))
    assert fo.classify(tmp_path / "out") == "runs"
    assert fo.classify(tmp_path) == "runs"  # runs two levels down
    assert fo.classify(tmp_path / "out" / "run_0") == "run"
    assert fo.classify(tmp_path / "empty") is None
    assert reads == []


def test_files_deleted_while_polled(tmp_path):
    """Runs get pruned while the inspector polls them: a params file replaced, a log or
    the whole folder deleted. refresh() and status() keep working."""
    import shutil

    run = write_recon_folder(tmp_path / "run", iterations=(5, 10))
    rf = fo.ReconFolder(run, settle_s=0)
    assert rf.params_path is not None
    old_params = rf.params_path
    (run / "other.yaml").write_text(old_params.read_text())
    old_params.unlink()
    rf.refresh()
    assert rf.params_path == run / "other.yaml"
    rf.log.path.unlink()
    rf.refresh()
    rf.status()
    shutil.rmtree(run)
    rf.refresh()
    st = rf.status()
    assert st.state in (fo.STALLED, fo.FINISHED, fo.SAVED)


def test_a_study_of_cases_and_versions_is_a_folder_of_runs(tmp_path):
    """PtyRAD validation studies are case/version/run (three levels): find_runs lists
    them (depth 4) but classify looked two levels deep, so the study did not open."""
    for case in ("px_b32", "ab_kriv"):
        for version in ("v1", "v2"):
            write_recon_folder(tmp_path / "runs" / case / version / "run_1", version=version,
                               iterations=(5,), figures=False)
    assert fo.classify(tmp_path / "runs") == "runs"
    assert len(fo.find_runs(tmp_path / "runs")) == 4
    (tmp_path / "deep" / "a" / "b" / "c" / "d").mkdir(parents=True)
    write_recon_folder(tmp_path / "deep" / "a" / "b" / "c" / "d" / "run", iterations=(5,))
    assert fo.classify(tmp_path / "deep") is None  # deeper than find_runs looks


def test_iterations_longer_than_a_minute(tmp_path):
    """PtyRAD writes "in 1 min 2.500 sec" from one minute on (it was read as 2.5 s)."""
    d = tmp_path / "slow"
    d.mkdir()
    took = [45.0, "1 min 2.500 sec", "1 hr 0 min 1.000 sec", "1 day 2 hr 0 min 0.000 sec"]
    (d / "20261226_ptyrad_log.txt").write_text(
        "\n".join(log_line(i, 0.5, t) for i, t in enumerate(took, 1)) + "\n")
    log = fo.ReconFolder(d, settle_s=0).log
    assert log.iterations == [1, 2, 3, 4]
    assert log.seconds == [45.0, 62.5, 3601.0, 93600.0]
    assert log.terms["loss_single"] == [0.499] * 4


def test_exact_continuation_ends_after_niter_more_iterations(tmp_path):
    """PtyRAD v2 ``resume.mode: exact`` goes on from the saved iteration, and its log's
    first iteration says from which."""
    d = tmp_path / "cont"
    d.mkdir()
    (d / "p.yaml").write_text("schema: 2\nrecon: {niter: 10}\noutput: {save_every: 5}\n"
                              "resume: {from: a/model_iter0020.hdf5, mode: exact}\n")
    rf = fo.ReconFolder(d, settle_s=0)
    assert rf.planned_iterations() == 30  # before the first iteration: the file's name
    (d / "20261226_ptyrad_log.txt").write_text(log_line(26, 0.4) + "\n")
    rf.refresh()
    assert rf.planned_iterations() == 35  # the log wins
    assert rf.status().progress == pytest.approx(26 / 35)
    assert rf.next_save(26) == 30


@pytest.mark.parametrize("line,device", [
    ("### Selected device: cpu:0 (cpu) ###", "CPU"),
    ("### Selected device: cuda:0 (NVIDIA RTX 5000) ###", "NVIDIA RTX 5000 (cuda:0)"),
    ("Selected GPU device: cuda:1 (NVIDIA RTX 5000)", "NVIDIA RTX 5000 (cuda:1)"),
])
def test_device_of_either_backend(line, device):
    assert fo.device_from_log([f"2026-12-26 22:24:43,370 - {line}"]) == device
