"""A PtyRAD recon folder and its live state while PtyRAD writes to it.

PtyRAD (v1 and v2) writes one folder per run, named after its settings::

    model_iter0010.hdf5 ...             the model at each saved iteration (SAVE_ITERS / save_iters)
    summary_loss_iter0010.png ...       summary figures per saved iteration
    summary_pos_grouping.png            figures drawn once
    objp_zsum_crop_08bit_iter0010.tif   TIFF exports per saved iteration
    <params>.yaml                       a copy of the params file (copy_params)
    20261013_011829_ptyrad_log.txt      the log, flushed line by line

:class:`ReconFolder` indexes the files by series and iteration and reads the log
incrementally; :meth:`ReconFolder.refresh` (called on a timer) reports what is new, so a
viewer can follow a running job. Files are polled, not watched: file-system events are
unreliable on network mounts, where jobs on a cluster usually write.

A model file is used once it has not changed for ``settle_s`` seconds (PtyRAD writes it
in one go, but a half-written HDF5 file cannot be opened).

:func:`find_runs` lists the recon folders under a directory (an ``output/`` folder with
many runs, a hypertune study) with their state, for a run browser or a job monitor.

phaser's output folders are read too: ``iter010.h5`` states and an empty ``finished`` file at
the end. It writes no log there, so such a run is finished or *saved outputs*, never running.
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ITER_RE = re.compile(r"^(?P<stem>.*?)_?iter(?P<it>\d+)$")
MODEL_SUFFIXES = (".hdf5", ".h5")
FIGURE_SUFFIXES = (".png", ".jpg", ".jpeg")
TIFF_SUFFIXES = (".tif", ".tiff")
LOG_GLOB = "*ptyrad_log*.txt"
PHASER_DONE = "finished"
"""The empty file phaser leaves in its output folder at the end."""

LOG_STAMP = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})(?:[,.](\d+))?")
LOG_ITER = re.compile(r"Iter:\s*(\d+),\s*Total Loss:\s*([-+0-9.eEinfa]+)(.*?),\s*in\s+"
                      r"(?:(\d+)\s*day\s+)?(?:(\d+)\s*hr\s+)?(?:(\d+)\s*min\s+)?"
                      r"([0-9.]+)\s*sec")
LOG_TERM = re.compile(r"(\w+):\s*([-+0-9.eE]+)")
LOG_GPUS = re.compile(r"Available CUDA GPUs:\s*(\[.*\])")
LOG_SELECTED = re.compile(r"Selected (?:GPU )?device:\s*(\S+)(?:\s*\((.*)\))?")
LOG_CPU = re.compile(r"Specified to use CPU|no GPU found\. Using CPU instead")
LOG_REGIONS = re.compile(r"Launching (\d+) region workers on GPUs\s*(\[[^\]]*\])")
LOG_REGION_SYNC = re.compile(r"Region sync backend:\s*(\w+)")
LOG_REGION_COUNT = re.compile(r"over (\d+) regions")
LOG_TENSOR_DEVICE = re.compile(r"device[:\s]+'?(cpu|cuda:\d+|mps)'?")
LOG_FINISHED = re.compile(r"### (The PtyRADSolver is finished|Finished \d+ iterations)")
LOG_ERROR = re.compile(r"Traceback \(most recent call last\)|^\S*Error\b|\bError:", re.M)

RUNNING = "running"
FINISHED = "finished"
STALLED = "stalled"
FAILED = "failed"
RUNS_DEPTH = 4
"""How deep under a folder runs are looked for (a study: case / version / run)."""
SAVED = "saved"
"""Outputs only, no log (copied results, or a log that was not kept)."""
STATE_LABELS = {RUNNING: "Running", FINISHED: "Finished", STALLED: "No progress",
                FAILED: "Failed", SAVED: "Saved outputs"}


def split_iter(path: Path) -> tuple[str, int] | None:
    """``("summary_loss", 10)`` for ``summary_loss_iter0010.png``."""
    m = ITER_RE.match(path.stem)
    if not m:
        return None
    return m.group("stem"), int(m.group("it"))


@dataclass
class LogState:
    """What the PtyRAD log says so far (read incrementally)."""

    path: Path | None = None
    offset: int = 0
    iterations: list[int] = field(default_factory=list)
    losses: list[float] = field(default_factory=list)
    seconds: list[float] = field(default_factory=list)
    """Compute time of each iteration (the log's "in N sec")."""
    stamps: list[float | None] = field(default_factory=list)
    """Wall-clock time of each iteration line (epoch seconds; None without a time stamp)."""
    terms: dict[str, list[float]] = field(default_factory=dict)
    finished: bool = False
    error: str = ""
    """The last lines of a traceback after the last iteration, if any."""
    lines: list[str] = field(default_factory=list)
    """Every line read so far (up to ``MAX_LINES``)."""
    device: str | None = None
    """The device PtyRAD ran on, from the log (e.g. "NVIDIA RTX 5000 Ada Generation
    (cuda:0)", "CPU"); see :func:`device_from_log`."""
    _partial: str = ""
    _device_info: dict = field(default_factory=dict)

    MAX_LINES = 1_000_000

    @property
    def tail(self) -> list[str]:
        return self.lines[-400:]

    def read_more(self) -> bool:
        """Parse what was appended since the last call; True if anything was."""
        if self.path is None or not self.path.exists():
            return False
        size = self.path.stat().st_size
        if size < self.offset:  # rewritten: start again
            self.__init__(path=self.path)
        if size == self.offset:
            return False
        with open(self.path, "rb") as f:
            f.seek(self.offset)
            chunk = f.read(size - self.offset)
        self.offset = size
        text = self._partial + chunk.decode("utf-8", "replace")
        lines = text.split("\n")
        self._partial = lines.pop()  # an unfinished last line waits for its end
        error_lines: list[str] = []
        for line in lines:
            m = LOG_ITER.search(line)
            if m:
                self.iterations.append(int(m.group(1)))
                self.losses.append(float(m.group(2)))
                day, hr, mn = (int(g or 0) for g in m.group(4, 5, 6))
                self.seconds.append(60 * (60 * (24 * day + hr) + mn) + float(m.group(7)))
                self.stamps.append(_stamp(line))
                for name, value in LOG_TERM.findall(m.group(3)):
                    self.terms.setdefault(name, []).append(float(value))
                self.error = ""
                error_lines = []
            elif LOG_FINISHED.search(line):
                self.finished = True
            elif error_lines or LOG_ERROR.search(line):
                error_lines.append(line)
        if error_lines:
            self.error = "\n".join(error_lines[-12:])
        self.lines.extend(lines)
        if len(self.lines) > self.MAX_LINES:
            del self.lines[: len(self.lines) - self.MAX_LINES]
        if lines:
            _scan_device(self._device_info, lines)
            self.device = _device_text(self._device_info)
        return bool(lines)

    @property
    def last_iteration(self) -> int | None:
        return self.iterations[-1] if self.iterations else None

    def compute_seconds_per_iter(self, last: int = 20) -> float | None:
        """Median compute time per iteration (the log's "in N sec")."""
        if not self.seconds:
            return None
        return float(np.median(self.seconds[-last:]))

    def seconds_per_iter(self, last: int = 20) -> float | None:
        """Median *wall-clock* time between consecutive iterations (includes saving,
        figures, waiting for a shared GPU): what an ETA needs. Falls back to the compute
        time when the lines have no usable time stamps."""
        gaps = []
        for i in range(len(self.iterations) - 1, 0, -1):
            a, b = self.stamps[i - 1], self.stamps[i]
            if a is not None and b is not None and self.iterations[i] - self.iterations[i - 1] == 1 \
                    and b > a:
                gaps.append(b - a)
            if len(gaps) >= last:
                break
        if gaps:
            return float(np.median(gaps))
        return self.compute_seconds_per_iter(last)


def _scan_device(info: dict, lines: list[str]) -> None:
    """Collect what the log says about the compute device (PtyRAD's
    ``runtime.device.set_gpu_device`` lines, the region-mode launch, or the device of the
    tensors / JIT test as a fallback)."""
    for line in lines:
        m = LOG_GPUS.search(line)
        if m:
            try:
                import ast

                info["gpus"] = [str(g) for g in ast.literal_eval(m.group(1))]
            except (ValueError, SyntaxError):
                pass
            continue
        m = LOG_SELECTED.search(line)
        if m:
            info["selected"] = (m.group(1), m.group(2))
            continue
        if LOG_CPU.search(line):
            info["cpu"] = True
            continue
        m = LOG_REGIONS.search(line)
        if m:
            try:
                import ast

                info["regions"] = [int(i) for i in ast.literal_eval(m.group(2))]
            except (ValueError, SyntaxError):
                pass
            continue
        m = LOG_REGION_SYNC.search(line)
        if m:
            info["region_sync"] = m.group(1)
            continue
        if "region_sync" in info and "n_regions" not in info:
            m = LOG_REGION_COUNT.search(line)
            if m:
                info["n_regions"] = int(m.group(1))
                continue
        if "fallback" not in info:
            m = LOG_TENSOR_DEVICE.search(line)
            if m:
                info["fallback"] = m.group(1)


def _gpu_name(info: dict, dev: str) -> str | None:
    gpus = info.get("gpus") or []
    if dev.startswith("cuda:"):
        try:
            i = int(dev.split(":")[1])
        except ValueError:
            return None
        return gpus[i] if 0 <= i < len(gpus) else None
    return None


def _device_text(info: dict) -> str | None:
    if info.get("region_sync") and not info.get("regions"):
        n = info.get("n_regions")
        if info["region_sync"] == "nccl":
            gpus = set(info.get("gpus") or [])
            name = f"× {gpus.pop()}" if len(gpus) == 1 else "GPUs"
            return (f"{n} {name} (region mode, one region per GPU)" if n
                    else "GPUs (region mode, one region per GPU)")
        return f"{n or 'several'} regions on shared GPUs or CPU (region mode)"
    if info.get("regions"):
        ids = info["regions"]
        devs = [f"cuda:{i}" for i in ids]
        names = {_gpu_name(info, d) for d in devs} - {None}
        name = names.pop() if len(names) == 1 else "GPUs"
        return f"{len(ids)} × {name} ({', '.join(devs)}; region mode)"
    if "selected" in info:
        dev, name = info["selected"]
        if dev.lower().startswith("cpu"):
            return "CPU"
        if dev.upper() == "MPS":
            return f"MPS ({name})" if name else "MPS"
        name = name or _gpu_name(info, dev)
        return f"{name} ({dev})" if name else dev
    if info.get("cpu"):
        return "CPU"
    fb = info.get("fallback")
    if fb == "cpu":
        return "CPU"
    if fb:
        name = _gpu_name(info, fb)
        return f"{name} ({fb})" if name else fb
    return None


def device_from_log(lines: list[str]) -> str | None:
    """The compute device a PtyRAD log reports."""
    info: dict = {}
    _scan_device(info, lines)
    return _device_text(info)


def _stamp(line: str) -> float | None:
    m = LOG_STAMP.match(line)
    if not m:
        return None
    try:
        t = time.mktime(time.strptime(m.group(1), "%Y-%m-%d %H:%M:%S"))
    except (ValueError, OverflowError):
        return None
    return t + (float("0." + m.group(2)) if m.group(2) else 0.0)


@dataclass
class Changes:
    new_models: list[int] = field(default_factory=list)
    figures: bool = False
    log: bool = False

    def __bool__(self) -> bool:
        return bool(self.new_models or self.figures or self.log)


@dataclass
class RunStatus:
    state: str
    iteration: int | None = None
    """Last iteration reached (the log's, else the last saved model's)."""
    saved_iteration: int | None = None
    planned: int | None = None
    loss: float | None = None
    seconds_per_iter: float | None = None
    """Wall-clock seconds per iteration (see :meth:`LogState.seconds_per_iter`)."""
    compute_seconds_per_iter: float | None = None
    eta_s: float | None = None
    message: str = ""
    updated: float | None = None
    """Modification time of the newest file (epoch seconds)."""

    @property
    def label(self) -> str:
        return STATE_LABELS.get(self.state, self.state)

    @property
    def progress(self) -> float | None:
        if self.planned and self.iteration is not None:
            return min(1.0, self.iteration / self.planned)
        return None


class ReconFolder:
    def __init__(self, path: str | os.PathLike, settle_s: float = 1.0):
        self.path = Path(path)
        self.settle_s = float(settle_s)
        self.series: dict[str, dict[int, Path]] = {}
        """Model files per stem (``"model"`` normally; hypertune writes one stem per trial)."""
        self.figures: dict[str, dict[int, Path]] = {}
        self.static_figures: dict[str, Path] = {}
        self.tiffs: dict[str, dict[int, Path]] = {}
        self.params_path: Path | None = None
        self.log = LogState()
        self._pending: dict[Path, tuple[int, float]] = {}
        self._planned: int | None = None
        self._planned_from: tuple[Path, int | None] | None = None
        self._params: tuple[tuple, dict] | None = None
        self.refresh()

    # ------------------------------------------------------------------ index
    @property
    def main_series(self) -> str | None:
        if not self.series:
            return None
        if "model" in self.series:
            return "model"
        return max(self.series, key=lambda s: (len(self.series[s]), s))

    @property
    def models(self) -> dict[int, Path]:
        """Iteration -> model file of the main series."""
        s = self.main_series
        return self.series.get(s, {}) if s is not None else {}  # phaser's stem is ""

    @property
    def iterations(self) -> list[int]:
        return sorted(self.models)

    def model_path(self, iteration: int) -> Path:
        return self.models[iteration]

    def figure_path(self, name: str, iteration: int | None = None) -> Path | None:
        """The figure ``name`` saved at ``iteration``, or the latest one before it (figures
        and models may be saved at different iterations); a static figure has none."""
        if name in self.static_figures:
            return self.static_figures[name]
        files = self.figures.get(name)
        if not files:
            return None
        if iteration is None:
            return files[max(files)]
        older = [i for i in files if i <= iteration]
        return files[max(older)] if older else None

    def figure_names(self) -> list[str]:
        return sorted(set(self.figures) | set(self.static_figures))

    # ------------------------------------------------------------------ refresh
    def refresh(self, now: float | None = None) -> Changes:
        """Look for new files and log lines."""
        now = time.time() if now is None else now
        ch = Changes()
        if not self.path.is_dir():
            return ch
        try:
            entries = list(os.scandir(self.path))
        except OSError:
            return ch
        logs = []
        for e in entries:
            if not e.is_file():
                continue
            p = Path(e.path)
            suffix = p.suffix.lower()
            if p.match(LOG_GLOB):
                logs.append(p)
                continue
            if suffix in (".yaml", ".yml"):
                if self.params_path is None or (_mtime(e) or 0.0) > (
                        _mtime(self.params_path) or -1.0):  # -1: deleted meanwhile
                    self.params_path = p
                continue
            parts = split_iter(p)
            if suffix in MODEL_SUFFIXES and parts:
                stem, it = parts
                known = self.series.get(stem, {})
                if it in known:
                    continue
                if self._settled(p, e.stat(), now):
                    self.series.setdefault(stem, {})[it] = p
                    if stem == self.main_series:
                        ch.new_models.append(it)
            elif suffix in FIGURE_SUFFIXES:
                if parts:
                    stem, it = parts
                    if it not in self.figures.get(stem, {}) and self._settled(p, e.stat(), now):
                        self.figures.setdefault(stem, {})[it] = p
                        ch.figures = True
                elif p.stem not in self.static_figures and self._settled(p, e.stat(), now):
                    self.static_figures[p.stem] = p
                    ch.figures = True
            elif suffix in TIFF_SUFFIXES and parts:
                stem, it = parts
                self.tiffs.setdefault(stem, {})[it] = p
        if logs:
            newest = max(logs, key=lambda q: _mtime(q) or 0.0)
            if self.log.path != newest:
                self.log = LogState(path=newest)
            ch.log = self.log.read_more()
        ch.new_models.sort()
        return ch

    def _settled(self, p: Path, st: os.stat_result, now: float) -> bool:
        """The file has kept its size for ``settle_s`` seconds."""
        if self.settle_s <= 0:
            return True
        seen = self._pending.get(p)
        key = (st.st_size, st.st_mtime)
        if now - st.st_mtime >= self.settle_s and (seen is None or seen == key):
            self._pending.pop(p, None)
            return True
        self._pending[p] = key
        return False

    # ------------------------------------------------------------------ status
    def params(self) -> dict:
        """The params YAML in the folder; ``{}`` if there is none or it cannot be read."""
        p = self.params_path
        if p is None:
            return {}
        try:
            key = (str(p), p.stat().st_mtime)
        except OSError:
            return {}
        if self._params is None or self._params[0] != key:
            self._params = (key, read_params(p))
        return self._params[1]

    def planned_iterations(self) -> int | None:
        """The run's total iterations: from the params file in the folder (or the newest
        model's params)."""
        first = self.log.iterations[0] if self.log.iterations else None
        if self.params_path is not None and self._planned_from != (self.params_path, first):
            self._planned_from = (self.params_path, first)
            self._planned = read_planned_iterations(self.params_path, first)
        if self._planned is None and self.models:
            try:
                from .model import open_model

                m = open_model(self.models[max(self.models)], arrays=False)
                self._planned = m.planned_iterations
            except Exception:
                self._planned = None
        return self._planned

    def save_every(self) -> int | None:
        """``SAVE_ITERS`` (v1) / ``output.save_every`` (v2) from the params file."""
        from .model import param

        v = param(self.params(), "save_iters")
        try:
            return int(v) if v else None
        except (TypeError, ValueError):
            return None

    def next_save(self, iteration: int | None) -> int | None:
        """The iteration of the next saved model after ``iteration``."""
        every = self.save_every()
        if not every:
            return None
        nxt = ((iteration or 0) // every + 1) * every
        planned = self.planned_iterations()
        return min(nxt, planned) if planned else nxt

    def newest_mtime(self) -> float | None:
        """Of the log and the model of the highest iteration (the last ones written; asking
        for every model's would be a request each, per poll, on a network mount)."""
        models = self.models
        paths = [*([models[max(models)]] if models else []),
                 *([self.log.path] if self.log.path else [])]
        times = [t for t in map(_mtime, paths) if t is not None]
        return max(times) if times else None

    def status(self, now: float | None = None, stale_after: float | None = None) -> RunStatus:
        """State of the run. Running: the log changed within ``stale_after`` seconds
        (default ``max(120 s, 10 × s/iter)``: saving and figures take a while)."""
        now = time.time() if now is None else now
        saved = self.iterations[-1] if self.iterations else None
        planned = self.planned_iterations()
        spi = self.log.seconds_per_iter()
        it = self.log.last_iteration if self.log.last_iteration is not None else saved
        loss = self.log.losses[-1] if self.log.losses else None
        if loss is None and saved is not None:
            loss = self._model_loss(saved)
        updated = self.newest_mtime()
        if self.log.path is None:
            done = self.models and (self.path / PHASER_DONE).is_file()
            state, msg = FINISHED if done else SAVED, ""
        elif self.log.finished:
            state, msg = FINISHED, ""
        elif self.log.error:
            state = FAILED
            msg = self.log.error.strip().splitlines()[-1] if self.log.error.strip() else ""
        else:
            limit = stale_after if stale_after is not None else max(120.0, 10 * (spi or 0))
            mtime = _mtime(self.log.path)
            if mtime is None:  # deleted (the run was cleaned up)
                state, msg = STALLED, "the log file is gone"
            else:
                age = now - mtime
                state = RUNNING if age <= limit else STALLED
                msg = "" if state == RUNNING else f"no new log line for {age / 60:.0f} min"
        eta = None
        if planned and it is not None:
            if state == FINISHED:
                eta = 0.0
            elif spi is not None and state == RUNNING:
                eta = max(planned - it, 0) * spi
        return RunStatus(state=state, iteration=it, saved_iteration=saved, planned=planned,
                         loss=loss, seconds_per_iter=spi,
                         compute_seconds_per_iter=self.log.compute_seconds_per_iter(),
                         eta_s=eta, message=msg, updated=updated)

    def _model_loss(self, iteration: int) -> float | None:
        try:
            from .model import open_model

            return open_model(self.models[iteration], arrays=False).loss
        except Exception:
            return None


def _mtime(p) -> float | None:
    """Modification time of a path or ``os.DirEntry``; ``None`` if it is gone."""
    try:
        return p.stat().st_mtime
    except OSError:
        return None


def read_params(params_path: Path) -> dict:
    try:
        import yaml

        d = yaml.safe_load(params_path.read_text(errors="replace"))
    except Exception:
        return {}
    return d if isinstance(d, dict) else {}


def read_planned_iterations(params_path: Path, first: int | None = None) -> int | None:
    """The iteration a run ends at (``NITER`` in v1, ``recon.niter`` in v2), from its params
    YAML; ``first``: see :func:`~.model.planned_iterations`."""
    from .model import planned_iterations

    return planned_iterations(read_params(params_path), first)


# ---------------------------------------------------------------------- discovery
def is_recon_folder(path: str | os.PathLike) -> bool:
    """A folder with PtyRAD model files or a PtyRAD log."""
    p = Path(path)
    if not p.is_dir():
        return False
    try:
        for e in os.scandir(p):
            if e.is_file():
                name = e.name
                if (name.endswith(MODEL_SUFFIXES) and "iter" in name) or \
                        Path(name).match(LOG_GLOB):
                    return True
    except OSError:
        return False
    return False


@dataclass
class RunInfo:
    path: Path
    state: str
    iteration: int | None
    planned: int | None
    n_saved: int
    loss: float | None
    updated: float | None


def find_runs(root: str | os.PathLike, max_depth: int = RUNS_DEPTH) -> list[RunInfo]:
    """Recon folders under ``root`` (not descending into a run), newest first."""
    root = Path(root)
    found: list[RunInfo] = []

    def visit(d: Path, depth: int) -> None:
        if is_recon_folder(d):
            rf = ReconFolder(d, settle_s=0)
            st = rf.status()
            found.append(RunInfo(d, st.state, st.iteration, st.planned, len(rf.iterations),
                                 st.loss, st.updated))
            if depth > 0 or not _has_sub_runs(d):
                return  # a run; only the folder opened may also hold runs (hypertune)
        if depth >= max_depth:
            return
        try:
            subs = sorted(e.path for e in os.scandir(d) if e.is_dir())
        except OSError:
            return
        for s in subs:
            visit(Path(s), depth + 1)

    visit(root, 0)
    found.sort(key=lambda r: -(r.updated or 0))
    return found


def _has_sub_runs(d: Path) -> bool:
    try:
        return any(e.is_dir() and is_recon_folder(e.path) for e in os.scandir(d))
    except OSError:
        return False


def has_runs(root: str | os.PathLike, max_depth: int = RUNS_DEPTH) -> bool:
    """Whether ``root`` or a folder under it (to ``max_depth``) is a recon folder; stops at
    the first, and reads no file (:func:`find_runs` reads each run's state)."""
    d = Path(root)
    if is_recon_folder(d):
        return True
    if max_depth <= 0:
        return False
    try:
        subs = [e.path for e in os.scandir(d) if e.is_dir()]
    except OSError:
        return False
    return any(has_runs(s, max_depth - 1) for s in subs)


def classify(path: str | os.PathLike) -> str | None:
    """``"model"`` (a PtyRAD model file), ``"run"`` (a recon folder), ``"runs"`` (a folder
    holding recon folders, possibly a run itself, as a hypertune study) or ``None``."""
    from .model import is_model_file

    p = Path(path)
    if p.is_file():
        return "model" if is_model_file(p) else None
    if is_recon_folder(p):
        return "runs" if _has_sub_runs(p) else "run"
    if p.is_dir() and has_runs(p):  # as deep as find_runs looks
        return "runs"
    return None
