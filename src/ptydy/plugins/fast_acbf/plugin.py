"""fast-acbf task for ptydy: tcBF/acBF reconstruction of the open dataset.

The plugin runs the reconstruction jobs (:mod:`.solver_job`, in a worker thread) and puts
two front ends on the data viewer (``host``, see :mod:`ptydy.gui.plugins`):

- a group in the viewer's ribbon (:mod:`.ribbon`) with the everyday workflow: tcBF, acBF,
  orientation, defocus search, C10; results appear in the viewer's panes
- a pipeline app on the rail (:mod:`.app`) whose page is the dashboard (previews,
  per-aberration values, automated refinement) for the advanced workflow

Each dataset open in the viewer has its own :class:`DatasetState` (settings, results,
history, the ribbon's values and the solver), so switching datasets in the viewer brings
them back without a rebuild; a run that finishes after a switch goes to its dataset.
Solvers of datasets not on screen are kept within :func:`solver_cache_bytes` (each holds
a float32 copy of its dataset); the one used longest ago is freed first, and rebuilt
when next needed. The fast-acbf app has no dataset switch of its own: it shows the
dataset on screen in the viewer.

Calibration opens the viewer's calibration dialog (``host.open_calibration``). Live View
is available only when the host can stream datacube updates
(``register_result_callback``); ptydy does not stream yet.
"""

from __future__ import annotations

import os
import threading
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QAction
from PySide6.QtWidgets import QDialog, QMessageBox, QWidget

from ptydy.gui.workers import run_async

from .calibration import (
    infer_alpha_px_from_detector,
    is_calibration_unset,
    is_voltage_unset,
    resolved_wavelength_angstrom,
    result_pixel_units,
    sync_config_to_datacube_calibration,
)
from .config import FastAcbfConfig, labels_for_order, simple_menu_search_order
from .dialogs import (
    ConfigurationDialog,
    FastAcbfDashboard,
    SimpleMenuOrientationDialog,
)
from .live_view import (
    LIVE_OUTPUT_NONE,
    LiveViewDock,
    LiveViewSession,
    live_output_title,
    stop_live_view,
)
from .ribbon import AcbfRibbonGroup
from .solver_job import (
    OptimizeOrientationJob,
    PreviewJob,
    RefineDefocusJob,
    SimpleMenuReconstructJob,
)
from .utils import free_device_memory
from .worker import FastAcbfJobState, FastAcbfRunner, warm_up

if TYPE_CHECKING:
    from ptydy.gui.viewer import DataViewer

    from .app import FastAcbfApp

WARM_UP_DELAY_MS = 1500
"""After start-up, import torch and fast-acbf in the background (``PTYDY_NO_PRELOAD=1``
turns it off); the CUDA context follows once a dataset is open."""
MAX_BACKGROUND_SOLVERS = 4
"""At most this many solvers of datasets not on screen are kept."""
SOLVER_CACHE_FRACTION = 0.25
"""Solvers of datasets not on screen may hold this fraction of the physical memory."""


def solver_bytes(datacube) -> int:
    """Host memory a solver of ``datacube`` holds: a float32 copy of the data (measured:
    +1.0 GB for the 1 GB demo dataset, +0.26 GB for a 0.27 GB one)."""
    data = getattr(datacube, "data", None)
    if data is None:
        return 0
    return int(np.prod(data.shape)) * 4


def solver_cache_bytes() -> int:
    """How much the solvers of datasets not on screen may hold
    (``PTYDY_ACBF_SOLVER_CACHE_GB`` overrides it; 0 keeps none)."""
    env = os.environ.get("PTYDY_ACBF_SOLVER_CACHE_GB")
    if env:
        return int(float(env) * 2**30)
    from ptydy.io.base import total_memory

    total = total_memory()
    return int(SOLVER_CACHE_FRACTION * total) if total else 2 * 2**30


def _restore_saved(state: DatasetState) -> None:
    """Start a dataset read from a ptydy export from the aberrations (and orientation)
    saved with it (:meth:`FastAcbfPlugin.export_metadata`). The orientation is also in
    the saved calibration, which runs read while ``use_calibration`` is on."""
    metadata = getattr(state.datacube, "metadata", None) or {}
    saved = (metadata.get("export") or {}).get("fast_acbf")
    if not isinstance(saved, dict):
        return
    cfg = state.config
    try:
        cfg.aberrations = {str(k): float(v) for k, v in
                           (saved.get("aberrations") or {}).items()}
        if saved.get("max_order"):
            cfg.max_order = int(saved["max_order"])
        orientation = saved.get("orientation") or {}
        for key in ("flipud", "fliplr", "transpose"):
            if key in orientation:
                setattr(cfg, key, bool(orientation[key]))
        if "rotation_deg" in orientation:
            cfg.rotation_deg = float(orientation["rotation_deg"])
    except (TypeError, ValueError):
        state.config = FastAcbfConfig()  # a damaged group: start afresh


def _fast_acbf_version() -> str | None:
    try:
        from importlib.metadata import version

        return version("fast-acbf")
    except Exception:
        return None


def _drop_solver(job_state: FastAcbfJobState) -> bool:
    """Forget ``job_state``'s solver in place (a runner may still hold that job state);
    True if there was one."""
    had = job_state.solver is not None
    job_state.solver = job_state.signature = None
    return had


@dataclass(eq=False)
class DatasetState:
    """What fast-acbf keeps for one dataset."""

    datacube: object
    config: FastAcbfConfig = field(default_factory=FastAcbfConfig)
    job_state: FastAcbfJobState = field(default_factory=FastAcbfJobState)
    last_result: dict | None = None
    """The latest reconstruction (shown when the dashboard comes to this dataset)."""
    last_stack: tuple[dict, tuple | None] | None = None
    """The latest depth stack and the dashboard's request key it was computed for."""
    history: list[dict] = field(default_factory=list)
    """Refinement history (label, config, metric), including runs from the ribbon."""
    pending_label: str | None = None
    pending_acbf: bool = False
    """An acBF waits for the calibration dialog to close."""
    ribbon: dict | None = None
    """The ribbon group's values while another dataset is on screen."""
    depth_mode: str = "2D"
    used: float = 0.0
    """When it was last on screen (the solver used longest ago is freed first)."""


class FastAcbfPlugin(QWidget):
    plugin_id = "ptydy.fast_acbf"
    display_name = "fast-acbf (tcBF/acBF)"
    requires = ("torch", "fast_acbf")
    install_hint = "Install with: pip install ptydy[acbf]"

    def __init__(self, host: DataViewer, **kwargs):
        super().__init__(parent=host)
        self.setVisible(False)  # a QObject-like helper; its UI is the ribbon group and app
        self.host = host
        self._states: dict[int, DatasetState] = {}
        """id(datacube) -> its state, for the datasets open in the host."""
        self._idle = DatasetState(None)
        """The state while no dataset is open."""
        self._shown: DatasetState | None = None
        """The state the ribbon (and the dashboard, see ``_dashboard_for``) show."""
        self._dashboard_for: DatasetState | None = None
        self.runner: FastAcbfRunner | None = None
        self.dashboard: FastAcbfDashboard | None = None
        self.live_view_session: LiveViewSession | None = None
        self.live_view_dock: LiveViewDock | None = None
        self.simple_menu_orientation_dialog: SimpleMenuOrientationDialog | None = None
        self._live_view_callback_registered = False
        self._stopping_live_view = False
        self._live_view_display_keys: dict[str, tuple[str, tuple[int, ...]]] = {}
        self._live_view_last_display: dict[str, tuple[str, np.ndarray, FastAcbfConfig]] = {}
        self._dataset_generation = 0
        self._mean_dp_pending: tuple[object, list[Callable[[], None]]] | None = None
        """(datacube, calls waiting for its mean pattern) while it is computed."""
        self._warmed_up = 0  # 1: torch and fast-acbf imported, 2: and the CUDA context

        # Live View needs a host that streams datacube updates; the action is offered by
        # such a host (ptydy does not stream yet)
        self.live_view_action = QAction("Live View", self)
        self.live_view_action.setCheckable(True)
        self.live_view_action.toggled.connect(self._live_view_toggled)

        host.signal_datacube_changed.connect(self._datacube_changed)
        self._several = hasattr(host, "dataset_closed")
        """The host keeps several datasets open (and says when one is closed)."""
        if self._several:
            host.dataset_closed.connect(self._dataset_closed)

        self.ribbon = AcbfRibbonGroup(upscale=self.config.upscale)
        self._connect_ribbon(self.ribbon)
        self.ribbon.set_enabled(True, getattr(host, "datacube", None) is not None)
        host.add_ribbon_group("fast_acbf", self.ribbon)

        if hasattr(host, "add_export_metadata"):
            host.add_export_metadata("fast_acbf", "fast-acbf aberrations and orientation",
                                     self.export_metadata)

        self.app: FastAcbfApp | None = None
        if hasattr(host, "add_app"):
            from .app import FastAcbfApp

            self.app = FastAcbfApp(self)
            host.add_app(self.app)
        QTimer.singleShot(WARM_UP_DELAY_MS, self, lambda: self._warm_up(cuda=False))

    def _warm_up(self, cuda: bool) -> None:
        """Start :func:`.worker.warm_up` in a background thread (once per level)."""
        level = 2 if cuda else 1
        if self._warmed_up >= level or os.environ.get("PTYDY_NO_PRELOAD"):
            return
        self._warmed_up = level
        cuda = cuda and self.config.device in ("auto", "cuda")

        def run() -> None:
            try:
                warm_up(cuda=cuda)
            except Exception:  # the first run reports any problem
                pass

        threading.Thread(target=run, name="fast-acbf warm-up", daemon=True).start()

    # ---- the state of the dataset on screen
    @property
    def state(self) -> DatasetState:
        """The state of the dataset on screen in the host."""
        dc = getattr(self.host, "datacube", None)
        if dc is None:
            return self._idle
        return self._state_of(dc)

    def _state_of(self, dc) -> DatasetState:
        st = self._states.get(id(dc))
        if st is None or st.datacube is not dc:
            st = self._states[id(dc)] = DatasetState(dc)
            _restore_saved(st)
        return st

    def export_metadata(self, datacube) -> dict | None:
        """What to save with ``datacube`` when the viewer exports it
        (``host.add_export_metadata``): the aberrations (Krivanek, Å, PtyRAD's names
        and signs: C10 = -defocus) and the orientation of its latest settings, or
        ``None`` before anything was run or set on it. A dataset read back from the
        file starts from them (:func:`_restore_saved`)."""
        st = self._states.get(id(datacube))
        if st is None or st.datacube is not datacube:
            return None
        cfg = st.config
        if not st.history and not any(cfg.aberrations.values()):
            return None
        out = {"aberrations": {k: float(v) for k, v in cfg.aberrations.items()},
               "aberration_units": "A", "max_order": int(cfg.max_order),
               "orientation": cfg.coord_transform(), "mode": cfg.mode,
               "upscale": float(cfg.upscale), "max_alpha_mrad": cfg.max_alpha_mrad,
               "max_alpha_px": cfg.max_alpha_px, "fast_acbf_version": _fast_acbf_version()}
        if cfg.max_alpha_mrad and not is_calibration_unset(datacube) \
                and not is_voltage_unset(datacube):
            # the bright-field disk radius in real mrad: the probe's convergence angle
            out["convergence_semiangle_mrad"] = float(cfg.max_alpha_mrad)
        return out

    def _state_attr(name: str, doc: str):  # noqa: N805 (a property factory)
        def get(self):
            return getattr(self.state, name)

        def set_(self, value):
            setattr(self.state, name, value)

        return property(get, set_, doc=doc)

    config = _state_attr("config", "The settings of the dataset on screen.")
    job_state = _state_attr("job_state", "Its solver (reused while its signature holds).")
    _last_result = _state_attr("last_result", "Its latest reconstruction.")
    history = _state_attr("history", "Its refinement history.")
    _pending_label = _state_attr("pending_label", "The label of its next history row.")
    _pending_simple_menu_acbf = _state_attr("pending_acbf", "An acBF waiting for calibration.")
    del _state_attr

    def _connect_ribbon(self, ribbon: AcbfRibbonGroup) -> None:
        ribbon.tcbf_requested.connect(lambda: self._run_simple_menu("tcBF"))
        ribbon.acbf_requested.connect(lambda: self._run_simple_menu("acBF"))
        ribbon.orientation_requested.connect(self.launch_simple_menu_orientation)
        ribbon.coarse_defocus_requested.connect(self._run_simple_menu_coarse_defocus)
        ribbon.refine_defocus_requested.connect(self._run_simple_menu_refine_defocus)
        ribbon.reset_aberrations_requested.connect(self._run_reset_aberrations)
        ribbon.calibration_requested.connect(self.launch_calibration)
        ribbon.advanced_requested.connect(self.launch_dashboard)
        ribbon.c10_value_requested.connect(self._run_set_c10)
        ribbon.upscale_changed.connect(self._on_simple_menu_upscale_changed)
        ribbon.set_c10(self.config.aberrations.get("C10", 0.0))

    def close(self):
        self._stop_live_view(restore_callback=False)
        if self.runner is not None and self.runner.isRunning():
            self.runner.wait(1000)
        if self.dashboard is not None:
            self.dashboard.close()
        if self.simple_menu_orientation_dialog is not None:
            self.simple_menu_orientation_dialog.close()

    def _datacube_changed(self) -> None:
        """The host's dataset on screen changed: a new one (fresh settings), one shown
        before (its settings, results and solver come back) or none."""
        if self.live_view_session is not None:
            self._reassert_live_view_outputs()
            QTimer.singleShot(0, self._reassert_live_view_outputs)
            return
        self._dataset_generation += 1
        prev = self._shown
        if prev is not None:
            prev.pending_acbf = False  # it was waiting for that dataset's calibration
            if prev.datacube is not None and id(prev.datacube) in self._states:
                prev.ribbon = self.ribbon.state()
                if self.dashboard is not None and self._dashboard_for is prev:
                    prev.depth_mode = self.dashboard.depth_mode
        dc = getattr(self.host, "datacube", None)
        if not self._several:  # the host shows one dataset at a time: always a new one
            for st in self._states.values():
                self._forget(st)
            self._states.clear()
        new = dc is None or id(dc) not in self._states \
            or self._states[id(dc)].datacube is not dc
        if dc is None:
            self._forget(self._idle)
            self._idle = DatasetState(None)
        state = self.state
        state.used = time.monotonic()
        self._shown = state
        if new:
            self._reset_diffraction_detector_selection()
        if self._mean_dp_pending is not None:  # the old dataset's average is not needed
            self._mean_dp_pending = None
        self._show_state(state)
        self._keep_solvers_within_budget()
        if dc is not None:
            self._warm_up(cuda=True)  # a run is likely now
        if dc is None:
            self._status("Dataset closed; fast-acbf state reset.")
        elif new:
            self._status("New datacube loaded; fast-acbf state reset.")
        else:
            self._status(f"fast-acbf: the settings and results of {getattr(dc, 'name', '')}")

    def _show_state(self, state: DatasetState) -> None:
        """Put ``state`` on the ribbon, the orientation dialog and (now, or when the app
        comes on screen) the dashboard."""
        if state.ribbon is None:
            self.ribbon.reset_for_new_dataset(state.config)
        else:
            self.ribbon.restore(state.ribbon)
        self._set_actions_enabled(not self.busy)
        if self.simple_menu_orientation_dialog is not None:
            self.simple_menu_orientation_dialog.set_config(state.config)
        if self.live_view_dock is not None:
            self.live_view_dock.set_config(state.config)
        if self.dashboard is not None:
            self._dashboard_for = None  # filled again when the app comes on screen
            shell = getattr(self.host, "shell", None)
            if self.app is None or getattr(shell, "current_app", None) is self.app:
                self.ensure_dashboard()

    def _fill_dashboard(self, state: DatasetState, config: FastAcbfConfig | None = None) -> None:
        """The dashboard as it was for ``state``: settings (``config``, default its own),
        history, the latest result and depth stack (the views' own settings carry over,
        as in the inspector)."""
        dash = self.dashboard
        dash.reset_for_new_dataset(config or state.config)
        earlier = state.history[:-1] if state.last_result is not None else state.history
        for entry in earlier:
            dash.add_history(entry)
        if state.last_result is not None:
            dash.set_result(state.last_result)
        if state.last_stack is not None:
            result, key = state.last_stack
            dash._pending_stack_key = key
            dash.set_stack(result)
            if state.depth_mode == "2D":
                dash.set_depth_mode("2D")
        self._dashboard_for = state

    def _dataset_closed(self, dc) -> None:
        state = self._states.pop(id(dc), None)
        if state is not None and state.datacube is dc:
            self._forget(state)
            if self._dashboard_for is state:
                self._dashboard_for = None
            if self._shown is state:
                self._shown = None

    def _forget(self, state: DatasetState) -> None:
        """Free a state's solver (a run still going on puts its solver in a state no
        longer kept; :meth:`_job_finished` frees that one)."""
        if _drop_solver(state.job_state):
            self._collect_device_memory()
        state.last_result = state.last_stack = None
        state.history = []

    def _keeps(self, state: DatasetState) -> bool:
        return state is self._idle or self._states.get(id(state.datacube)) is state

    def _keep_solvers_within_budget(self) -> None:
        """Free the solvers of datasets not on screen, the one used longest ago first,
        beyond :data:`MAX_BACKGROUND_SOLVERS` or :func:`solver_cache_bytes`."""
        on_screen = self.state
        kept = sorted((st for st in self._states.values()
                       if st is not on_screen and st.job_state.solver is not None),
                      key=lambda st: st.used, reverse=True)
        budget, total, freed = solver_cache_bytes(), 0, False
        for i, st in enumerate(kept):
            total += solver_bytes(st.datacube)
            if i >= MAX_BACKGROUND_SOLVERS or total > budget:
                freed = _drop_solver(st.job_state) or freed
        if freed:
            self._collect_device_memory()

    def _reset_diffraction_detector_selection(self) -> None:
        """Replace any area detector with the neutral Point selector.

        A circle left over from the previous dataset would otherwise be read as the
        BF-disk radius (max alpha) of the new one. (A host that keeps several datasets
        starts each with a point; setting it again would recompute its virtual image.)
        """
        try:
            shape = self.host.get_diffraction_detector()["shape"]
            if getattr(shape, "value", shape) == "Point":
                return
        except Exception:
            pass
        self.host.set_detector_shape("Point")

    def _status(self, message: str, timeout: int = 5000) -> None:
        try:
            self.host.statusBar().showMessage(message, timeout)
        except Exception:
            print(message)
        if self.dashboard is not None:
            self.dashboard.set_status(message)
        if self.simple_menu_orientation_dialog is not None:
            self.simple_menu_orientation_dialog.set_status(message)
        ribbon = getattr(self, "ribbon", None)
        if ribbon is not None:
            ribbon.set_status(message)
        app = getattr(self, "app", None)
        if app is not None:
            app.set_status(message)

    def _on_simple_menu_upscale_changed(self, upscale: float) -> None:
        self.config.upscale = upscale
        self._status(f"Upscale set to {upscale:g}")

    def _run_set_c10(self, value: float) -> None:
        """Set C10 to an absolute value and update the current reconstruction."""
        if not self._has_datacube():
            return
        if self.job_state.solver is None:
            self._status("Run a reconstruction first before adjusting defocus.", 0)
            return
        if self.live_view_session is not None:
            QMessageBox.information(self.host, "fast-acbf", "Stop Live View before running fast-acbf.")
            return
        if self.runner is not None and self.runner.isRunning():
            QMessageBox.information(self.host, "fast-acbf", "A fast-acbf job is already running.")
            return

        cfg = self.config.copy()
        cfg.aberrations["C10"] = float(value)
        self.config = cfg

        self._status(f"C10 set to {value:.2f} Å")
        self._run(PreviewJob())

    def _run_reset_aberrations(self) -> None:
        """Zero all active and already-known aberrations, then update the preview."""
        if not self._has_datacube():
            return
        if self.live_view_session is not None:
            QMessageBox.information(
                self.host,
                "fast-acbf",
                "Stop Live View before running fast-acbf.",
            )
            return
        if self.runner is not None and self.runner.isRunning():
            QMessageBox.information(
                self.host,
                "fast-acbf",
                "A fast-acbf job is already running.",
            )
            return

        cfg = self.config.copy()
        labels = set(cfg.aberrations)
        labels.update(labels_for_order(cfg.max_order))
        cfg.aberrations = {label: 0.0 for label in labels}
        self.config = cfg

        self.ribbon.set_c10(0.0)
        if self.dashboard is not None:
            self.dashboard.set_config(cfg)
        if self.simple_menu_orientation_dialog is not None:
            self.simple_menu_orientation_dialog.set_config(cfg)
        self._status("Aberrations reset to zero.")
        self._run(PreviewJob())


    def _has_datacube(self) -> bool:
        if getattr(self.host, "datacube", None) is None:
            QMessageBox.warning(self.host, "fast-acbf", "Load a 4D datacube before running fast-acbf.")
            return False
        data = getattr(self.host.datacube, "data", None)
        if data is None or len(getattr(data, "shape", ())) != 4:
            QMessageBox.warning(self.host, "fast-acbf", "fast-acbf requires a 4D datacube.")
            return False
        return True

    def _resolved_config(self) -> FastAcbfConfig:
        return self.config.resolved_for(self.host)

    def _calibration_free_active(self) -> bool:
        """True when the Simple Menu should use the pixel-native calibration-free
        path: calibration-free is enabled, "read from the dataset calibration" is on, and the
        datacube's own calibration is still at pixel defaults. Re-checked on every run,
        so as soon as real calibration is set (or the user disables use_calibration and
        types real values by hand), the very next run automatically falls back to the
        normal calibrated branch.
        """
        datacube = getattr(self.host, "datacube", None)
        if datacube is None:
            return False
        return (
            bool(self.config.use_calibration)
            and bool(self.config.calibration_free)
            and is_calibration_unset(datacube)
        )

    def _prepare_config_for_run(self, config: FastAcbfConfig) -> FastAcbfConfig | None:
        cfg = config.copy()
        messages = cfg.coerce_upscale_method_for_mode()
        try:
            cfg.validate_upscale_settings()
        except ValueError as exc:
            QMessageBox.warning(self.host, "Invalid fast-acbf settings", str(exc))
            return None
        if messages:  # the upscale method: the cached solver re-grids (prepare_vbf)
            QMessageBox.warning(self.host, "fast-acbf settings adjusted", "\n".join(messages))
            if self.live_view_session is not None:
                self.job_state = FastAcbfJobState()
        if cfg.max_alpha_mrad is None:
            QMessageBox.warning(
                self.host,
                "fast-acbf",
                "Max alpha is not set. Draw a circular BF detector selection, or set it "
                "under Configuration, before running.",
            )
            return None
        if cfg.wavelength_angstrom is None:
            if cfg.uses_acbf_reconstruction():
                # acBF's phase-based aberration correction genuinely needs a real
                # wavelength, unlike tcBF's pure shift-and-add.
                QMessageBox.warning(
                    self.host,
                    "fast-acbf",
                    "Accelerating voltage is not set. Set it via Calibration or "
                    "Configuration before running acBF.",
                )
                return None
            # tcBF doesn't need a physically real wavelength, but the solver constructor
            # still requires a concrete number; use the same calibration-free placeholder
            # FastAcbfConfig.resolved_for uses internally.
            cfg.wavelength_angstrom = resolved_wavelength_angstrom(None)
        return cfg

    def _wait_for_mean_diffraction(self, then: Callable[[], None]) -> bool:
        """True if ``then`` has to wait for the dataset's mean diffraction pattern, which
        is then computed in a worker thread (once per dataset) before ``then`` runs.

        Without a circle detector, resolving the configuration finds the BF disk in the
        mean pattern; computed on the GUI thread, that froze the window for a full read of
        the dataset (seconds for a large or memory-mapped file)."""
        dc = getattr(self.host, "datacube", None)
        if (dc is None or getattr(dc, "has_mean_diffraction", True)
                or getattr(dc, "_fast_acbf_auto_alpha_px", None) is not None
                or infer_alpha_px_from_detector(self.host) is not None):
            return False
        if self._mean_dp_pending is not None and self._mean_dp_pending[0] is dc:
            self._mean_dp_pending[1].append(then)
            return True
        self._mean_dp_pending = (dc, [then])
        self._status("Averaging the diffraction patterns (once per dataset)...", 0)
        self._set_actions_enabled(False)
        self._host_busy(True)
        run_async(dc.mean_diffraction,
                  on_done=lambda _mean: self._mean_diffraction_done(dc),
                  on_error=lambda trace: self._mean_diffraction_done(dc, trace),
                  on_progress=getattr(self.host, "set_progress", None))
        return True

    def _mean_diffraction_done(self, dc, trace: str | None = None) -> None:
        self._host_busy(False)
        pending = self._mean_dp_pending
        if pending is None or pending[0] is not dc:
            return  # another dataset by now
        self._mean_dp_pending = None
        self._set_actions_enabled(not self._runner_busy())
        if trace is not None:
            self._status("Could not average the diffraction patterns.")
            QMessageBox.critical(self.host, "fast-acbf", trace)
            return
        for then in pending[1]:
            then()

    def _host_busy(self, busy: bool) -> None:
        """The host's busy bar (the status bar's progress), if it has one."""
        method = getattr(self.host, "start_progress" if busy else "stop_progress", None)
        if method is not None:
            method()

    def _runner_busy(self) -> bool:
        return self.runner is not None and self.runner.isRunning()

    @property
    def busy(self) -> bool:
        """A job is running, or waiting for the dataset's mean pattern."""
        return self._mean_dp_pending is not None or self._runner_busy()

    def _refresh_calibration_display(self) -> None:
        if self._wait_for_mean_diffraction(self._refresh_calibration_display):
            return
        refreshed = self._resolved_config()
        self.config.voltage_kv = refreshed.voltage_kv
        self.config.wavelength_angstrom = refreshed.wavelength_angstrom
        self.config.scan_step_angstrom = refreshed.scan_step_angstrom
        self.config.dk_inv_angstrom = refreshed.dk_inv_angstrom
        self.config.max_alpha_mrad = refreshed.max_alpha_mrad
        if self.dashboard is not None:
            self.dashboard.set_config(refreshed)
        self._update_live_view_config(config=refreshed)
        self._resume_pending_simple_menu_acbf()

    def _resume_pending_simple_menu_acbf(self) -> None:
        """After the calibration dialog closes, auto-run a deferred Simple Menu acBF if calibrated."""
        if not self._pending_simple_menu_acbf:
            return
        # Clear before re-checking so the duplicate finished/destroyed callback is a no-op.
        self._pending_simple_menu_acbf = False
        datacube = getattr(self.host, "datacube", None)
        if datacube is None or is_calibration_unset(datacube) or is_voltage_unset(datacube):
            self._status("acBF needs calibration; run cancelled.")
            return
        QTimer.singleShot(0, lambda: self._run_simple_menu("acBF"))

    def _sync_dataset_calibration_from_config(self, config: FastAcbfConfig,
                                              datacube=None) -> None:
        if not config.use_calibration:
            return
        datacube = datacube if datacube is not None else getattr(self.host, "datacube", None)
        if datacube is not None:
            sync_config_to_datacube_calibration(datacube, config)

    def ensure_dashboard(self) -> FastAcbfDashboard | None:
        """Create the dashboard on first use (the fast-acbf app's page), or refresh it.

        ``None`` while the dataset's mean pattern is being computed; the dashboard is
        built when it is ready (the app shows a message meanwhile)."""
        if self._wait_for_mean_diffraction(self.ensure_dashboard):
            if self.dashboard is None and self.app is not None:
                self.app.show_waiting("Averaging the diffraction patterns of the dataset…")
            return self.dashboard
        cfg = self._resolved_config()
        if self.dashboard is None:
            self.dashboard = FastAcbfDashboard(cfg)
            self.dashboard.run_requested.connect(self._dashboard_run_requested)
            self.dashboard.restore_requested.connect(self._restore_history)
            self.dashboard.config_requested.connect(self.launch_config)
            self.dashboard.calibration_requested.connect(self.launch_calibration)
            self.dashboard.config_changed.connect(self._dashboard_config_changed)
            if self.app is not None:
                self.app.set_page(self.dashboard)
            self._fill_dashboard(self.state, cfg)
        elif self._dashboard_for is not self.state:  # another dataset since it was filled
            self._fill_dashboard(self.state, cfg)
        else:
            self.dashboard.set_config(cfg)
        return self.dashboard

    def launch_dashboard(self) -> None:
        """Switch to the fast-acbf app (or, without an app host, show the dashboard)."""
        if self.app is not None:
            self.ensure_dashboard()
            self.host.show_app(self.app.app_id)
        elif self.ensure_dashboard() is not None:
            self.dashboard.show()
            self.dashboard.raise_()
        else:
            self._mean_dp_pending[1].append(self.launch_dashboard)

    def _dashboard_config_changed(self, config: FastAcbfConfig) -> None:
        self.config = config.copy()
        self._sync_dataset_calibration_from_config(self.config)
        self._update_live_view_config(config=self.config)

    def _restore_history(self, row: int, state: dict) -> None:
        """Go back to the aberrations and orientation of history row ``row`` and update
        the preview (the run becomes a new history row)."""
        cfg = self.config.copy()
        cfg.aberrations = dict(state["aberrations"])
        cfg.rotation_deg = float(state["rotation_deg"])
        cfg.flipud = bool(state["flipud"])
        cfg.fliplr = bool(state["fliplr"])
        cfg.transpose = bool(state["transpose"])
        self.config = cfg
        self._sync_dataset_calibration_from_config(cfg)
        if self.dashboard is not None:
            self.dashboard.set_config(cfg)
        self.ribbon.set_c10(cfg.aberrations.get("C10", 0.0))
        self._pending_label = f"Restored #{row + 1}"
        self._status(f"Restoring history row {row + 1}...")
        self._run(PreviewJob())

    def _dashboard_run_requested(self, job) -> None:
        if self.live_view_session is not None:
            QMessageBox.information(self.host, "fast-acbf", "Stop Live View before running a preview.")
            return
        if self.dashboard is not None:
            self.config = self.dashboard.config.copy()
        self._run(job)

    # ---- Simple Menu (the viewer's ribbon group)

    def _run_simple_menu_coarse_defocus(self) -> None:
        if not self._has_datacube():
            return
        if self.live_view_session is not None:
            QMessageBox.information(self.host, "fast-acbf", "Stop Live View before running fast-acbf.")
            return

        cfg = self.config.copy()
        cfg.mode = "tcBF"
        cfg.refinement_mode = "tcBF"
        cfg.output_target = cfg.simple_menu_output_target
        cfg.defocus_method = "max"
        self.config = cfg

        job = RefineDefocusJob()
        self._run(job)

    def _run_simple_menu_refine_defocus(self) -> None:
        if not self._has_datacube():
            return
        if self.live_view_session is not None:
            QMessageBox.information(self.host, "fast-acbf", "Stop Live View before running fast-acbf.")
            return

        cfg = self.config.copy()
        cfg.mode = "tcBF"
        cfg.refinement_mode = "tcBF"
        cfg.output_target = cfg.simple_menu_output_target
        cfg.defocus_method = "brent"
        self.config = cfg

        job = RefineDefocusJob()
        self._run(job)

    def _run_simple_menu(self, mode: str) -> None:
        if not self._has_datacube():
            return
        if self.live_view_session is not None:
            QMessageBox.information(self.host, "fast-acbf", "Stop Live View before running fast-acbf.")
            return
        # acBF's phase-based aberration correction genuinely needs real calibration
        # (it depends on wavelength nonlinearly, unlike tcBF's pure shift-and-add), so
        # its gate checks the raw calibration state (scan step, dk, and voltage) regardless
        # of calibration_free.
        if (
            mode == "acBF"
            and bool(self.config.use_calibration)
            and (is_calibration_unset(self.host.datacube) or is_voltage_unset(self.host.datacube))
        ):
            # acBF needs real calibration; prompt first and auto-run once it is saved.
            self._pending_simple_menu_acbf = True
            self._status("acBF needs calibration; opening calibration...")
            self.launch_calibration()
            return

        level = self.config.simple_menu_aberration_search
        order = simple_menu_search_order(level)
        cfg = self.config.copy()
        cfg.mode = mode
        cfg.refinement_mode = "tcBF"
        cfg.output_target = cfg.simple_menu_output_target
        if order > int(cfg.max_order):
            cfg.max_order = order
        self.config = cfg
        pixel_mode = mode == "tcBF" and self._calibration_free_active()
        job = SimpleMenuReconstructJob(
            aberration_search=level,
            pixel_mode=pixel_mode,
        )
        self._run(job)

    def launch_config(self) -> None:
        if self._wait_for_mean_diffraction(self.launch_config):
            return
        if self.dashboard is not None:
            self.config = self.dashboard.config.copy()
        dialog = ConfigurationDialog(self._resolved_config(), parent=self.host)
        dialog.request_calibration.connect(self.launch_calibration)
        if dialog.exec() == QDialog.DialogCode.Accepted:
            self.config = dialog.config.copy()
            self._sync_dataset_calibration_from_config(self.config)
            if self.config.use_calibration:
                self.config = self._resolved_config()
            # the next run rebuilds the solver only if a setting in its signature changed
            if self.live_view_session is not None:
                self.job_state = FastAcbfJobState()
            if self.dashboard is not None:
                self.dashboard.set_config(self.config)
            if self.simple_menu_orientation_dialog is not None:
                self.simple_menu_orientation_dialog.set_config(self.config)
            self._update_live_view_config(config=self.config)
            self._status("fast-acbf configuration updated.")

    def launch_simple_menu_orientation(self) -> None:
        if self._wait_for_mean_diffraction(self.launch_simple_menu_orientation):
            return
        cfg = self._resolved_config()
        if self.simple_menu_orientation_dialog is None:
            self.simple_menu_orientation_dialog = SimpleMenuOrientationDialog(cfg, parent=self.host)
            self.simple_menu_orientation_dialog.run_requested.connect(self._simple_menu_orientation_run_requested)
            self.simple_menu_orientation_dialog.config_changed.connect(self._dashboard_config_changed)
        else:
            self.simple_menu_orientation_dialog.set_config(cfg)
        self.simple_menu_orientation_dialog.show()
        self.simple_menu_orientation_dialog.raise_()

    def _simple_menu_orientation_run_requested(self, job) -> None:
        if self.live_view_session is not None:
            QMessageBox.information(self.host, "fast-acbf", "Stop Live View before running a preview.")
            return
        if self.simple_menu_orientation_dialog is not None:
            self.config = self.simple_menu_orientation_dialog.config.copy()
            self._sync_dataset_calibration_from_config(self.config)
        if isinstance(job, OptimizeOrientationJob):
            job = OptimizeOrientationJob(
                pixel_mode=self._calibration_free_active(),
            )
        self._run(job)

    def launch_calibration(self) -> None:
        if getattr(self.host, "datacube", None) is None:
            QMessageBox.warning(self.host, "Calibration", "Load a datacube before editing calibration.")
            return
        try:
            self.host.open_calibration()  # modal; returns when the dialog closes
        except Exception:
            QMessageBox.critical(self.host, "Calibration", traceback.format_exc())
        self._refresh_calibration_display()

    def _set_actions_enabled(self, enabled: bool) -> None:
        self.live_view_action.setEnabled(enabled)
        self.ribbon.set_enabled(enabled, getattr(self.host, "datacube", None) is not None)
        if self.app is not None:
            self.app.set_enabled(enabled)

    def _collect_device_memory(self) -> None:
        free_device_memory()  # on the GUI thread: never imports torch

    def _run(self, job, *, dataset_generation: int | None = None) -> None:
        generation = (
            self._dataset_generation if dataset_generation is None else dataset_generation
        )
        if generation != self._dataset_generation:
            return
        if not self._has_datacube():
            return
        if self.live_view_session is not None:
            QMessageBox.information(self.host, "fast-acbf", "Stop Live View before running fast-acbf.")
            return
        if self.runner is not None and self.runner.isRunning():
            QMessageBox.information(self.host, "fast-acbf", "A fast-acbf job is already running.")
            return
        if self._wait_for_mean_diffraction(
                lambda: self._run(job, dataset_generation=generation)):
            return

        config = self._prepare_config_for_run(self._resolved_config())
        if config is None:
            return
        self.config = config.copy()
        if self.dashboard is not None:
            self.dashboard.set_config(config)
        if self.simple_menu_orientation_dialog is not None:
            self.simple_menu_orientation_dialog.set_config(config)
        data = self.host.datacube.data
        state = self.state
        state.used = time.monotonic()
        self.runner = FastAcbfRunner(
            job=job,
            data=data,
            config=config,
            state=state.job_state,
            parent=self,
        )
        self.runner.message.connect(lambda msg: self._status(msg, 0))
        self.runner.finished_result.connect(
            lambda result: self._job_finished(result, generation, state)
        )
        self.runner.failed.connect(lambda trace: self._job_failed(trace, generation, state))
        runner = self.runner
        runner.finished.connect(lambda: self._job_runner_finished(generation, runner))
        self._set_actions_enabled(False)
        self._host_busy(True)
        self._status("Starting fast-acbf...")
        self.runner.start()

    def _job_finished(
        self,
        result: dict,
        dataset_generation: int | None = None,
        state: DatasetState | None = None,
    ) -> None:
        """Keep a finished run in the state of the dataset it ran on (``state``; without
        it, the dataset on screen unless it changed since ``dataset_generation``) and show
        it, in the viewer's dataset in the background if another one is on screen."""
        if state is None:
            if (dataset_generation is not None
                    and dataset_generation != self._dataset_generation):
                return
            state = self.state
        # keep the solver in job_state only: results are stored (here, in the dashboard),
        # and a solver left in one would keep its dataset in GPU memory after a rebuild
        solver = result.pop("solver", None)
        if not self._keeps(state):  # its dataset was closed during the run
            _drop_solver(state.job_state)
            if solver is not None:
                del solver
                self._collect_device_memory()
            return
        on_screen = state is self.state
        state.job_state.solver = solver
        state.job_state.signature = result.get("signature")
        state.config = result.get("config", state.config).copy()
        self._sync_dataset_calibration_from_config(state.config, state.datacube)
        if result.get("command") == "depth_stack":
            # a view of the current state, not a new one: no viewer update, no history
            key = None
            if on_screen and self.dashboard is not None and self._dashboard_for is state:
                self.dashboard.set_result(result)
                key = self.dashboard.stack_key  # the request it answers
            state.last_stack = (result, key)
            state.depth_mode = "3D"
            return
        if state.pending_label:
            result["label"], state.pending_label = state.pending_label, None
        image = np.asarray(result["image"])
        title = f"fast-acbf {result.get('mode', state.config.mode)}"
        units = result_pixel_units(state.datacube)
        if on_screen:
            where = {}
        elif self._several:  # its dataset is in the background: the image goes there
            where = {"datacube": state.datacube}
        else:
            where = None  # a host with one dataset: that one is gone
        try:
            if where is None:
                pass
            elif state.config.output_target == "result_image" \
                    and hasattr(self.host, "set_result_image"):
                self.host.set_result_image(
                    image,
                    reset=True,
                    title=title,
                    pixel_size=state.config.output_pixel_size_angstrom(),
                    pixel_units=units,
                    **where,
                )
            else:
                self.host.set_virtual_image(
                    image,
                    reset=True,
                    pixel_size=state.config.output_pixel_size_angstrom(),
                    pixel_units=units,
                    title=title,
                    **where,
                )
        except Exception:
            QMessageBox.critical(self.host, "fast-acbf display error", traceback.format_exc())
            raise
        state.last_result = result
        state.history.append({"command": result.get("command", "manual"),
                              "label": result.get("label"), "config": state.config.copy(),
                              "metric_text": result.get("metric_text", "")})
        c10 = solver.ab_state.get_physical("C_1_0") if solver is not None else None
        mode = result.get("mode", state.config.mode)
        if not on_screen:  # shown when its dataset comes back
            ribbon = state.ribbon or self.ribbon.state()
            state.ribbon = {**ribbon, "c10": 0.0 if c10 is None else float(c10),
                            "result": (f"{mode} on {result.get('device')}"
                                       if result.get("device") else str(mode))}
            if self._dashboard_for is state:
                self._dashboard_for = None
            self._status(f"fast-acbf: {title} of {getattr(state.datacube, 'name', '')} "
                         "is ready (in its tab)")
            self._keep_solvers_within_budget()
            return
        if self.dashboard is not None:
            if self._dashboard_for is state:
                self.dashboard.set_config(state.config)
                self.dashboard.set_result(result)
            else:
                self._dashboard_for = None
        if self.simple_menu_orientation_dialog is not None:
            self.simple_menu_orientation_dialog.set_config(state.config)
        self.ribbon.set_result(mode, c10, result.get("device"))

    def _job_runner_finished(self, dataset_generation: int, runner=None) -> None:
        self._host_busy(False)
        if runner is not None:  # its callbacks hold its dataset's state: let it go
            runner.data = None
            if self.runner is runner:
                self.runner = None
            runner.deleteLater()
        # also after a dataset change during the run (the controls were left disabled)
        self._set_actions_enabled(self._mean_dp_pending is None)

    def _job_failed(
        self,
        trace: str,
        dataset_generation: int | None = None,
        state: DatasetState | None = None,
    ) -> None:
        if state is not None:
            if not self._keeps(state):
                return  # its dataset was closed
        elif (
            dataset_generation is not None
            and dataset_generation != self._dataset_generation
        ):
            return
        self._set_actions_enabled(True)
        self._status("fast-acbf failed.")
        QMessageBox.critical(self.host, "fast-acbf error", trace)
        print(trace)

    def _live_view_toggled(self, checked: bool) -> None:
        if checked:
            self._ensure_live_view_dock(self._resolved_config())
        else:
            self._stop_live_view(remove_dock=True)

    def _start_live_view(self) -> None:
        if self.live_view_session is not None:
            if self.live_view_dock is not None:
                self.live_view_dock.set_active(True)
            return
        if not hasattr(self.host, "register_result_callback"):
            if self.live_view_dock is not None:
                self.live_view_dock.set_status("this host cannot stream datacube updates")
            QMessageBox.warning(
                self.host,
                "fast-acbf Live View",
                "Live View needs a host that streams datacube updates.",
            )
            return
        if self.runner is not None and self.runner.isRunning():
            if self.live_view_dock is not None:
                self.live_view_dock.set_status("fast-acbf job already running")
            QMessageBox.information(self.host, "fast-acbf", "A fast-acbf job is already running.")
            return
        try:
            config = self._prepare_config_for_run(self._resolved_config())
            if config is None:
                if self.live_view_dock is not None:
                    self.live_view_dock.set_status("Invalid Live View configuration")
                return
            self.config = config.copy()
            session = LiveViewSession(parent=self)
            session.frame_ready.connect(self._live_view_frame_ready)
            session.started_ready.connect(self._live_view_started)
            session.error.connect(self._live_view_failed)
            session.finished.connect(self._live_view_finished)
            self.live_view_session = session
            self._live_view_display_keys = {}
            self._ensure_live_view_dock(config)
            self._set_live_view_action_checked(True)
            self.host.register_result_callback(
                "fast-acbf Live View",
                cleanup=self._live_view_cleanup_requested,
                callback_datacube_changed=self._live_view_datacube_changed,
            )
            self._live_view_callback_registered = True
            session.start()
            self._status("fast-acbf Live View active; waiting for datacube updates.", 0)
            self._submit_live_view_current_datacube()
        except Exception:
            self._set_live_view_action_checked(False)
            self._stop_live_view(restore_callback=False, remove_dock=True)
            trace = traceback.format_exc()
            QMessageBox.critical(self.host, "fast-acbf Live View error", trace)
            print(trace)

    def _ensure_live_view_dock(self, config: FastAcbfConfig) -> None:
        if self.live_view_dock is None:
            self.live_view_dock = LiveViewDock(
                config,
                start_callback=self._start_live_view,
                stop_callback=lambda: self._stop_live_view(remove_dock=False),
                configure_callback=self.launch_config,
                parent=self.host,
            )
            self.live_view_dock.auto_refinement_changed.connect(
                self._live_view_auto_refinement_changed
            )
            self.live_view_dock.closed.connect(lambda: self.live_view_action.setChecked(False))
            self.host.addDockWidget(Qt.DockWidgetArea.TopDockWidgetArea, self.live_view_dock)
        else:
            self.live_view_dock.set_config(config)
        self.live_view_dock.set_active(self.live_view_session is not None)
        self.live_view_dock.show()

    def _set_live_view_action_checked(self, checked: bool) -> None:
        previous = self.live_view_action.blockSignals(True)
        self.live_view_action.setChecked(checked)
        self.live_view_action.blockSignals(previous)

    def _live_view_cleanup_requested(self) -> None:
        self._live_view_callback_registered = False
        self._stop_live_view(restore_callback=False, remove_dock=False)

    def _stop_live_view(
        self,
        status: str = "Live View stopped.",
        restore_callback: bool = True,
        *,
        remove_dock: bool = True,
    ) -> None:
        if self._stopping_live_view:
            return
        self._stopping_live_view = True
        try:
            session = self.live_view_session
            self.live_view_session = None
            if session is not None:
                stop_live_view(session)
                self._collect_device_memory()
            if self.live_view_dock is not None:
                self.live_view_dock.set_active(False)
                self.live_view_dock.set_status("Live View stopped")
            if remove_dock:
                self._remove_live_view_dock()
            self._live_view_display_keys = {}
            self._live_view_last_display = {}
            if remove_dock:
                self._set_live_view_action_checked(False)
            if restore_callback and self._live_view_callback_registered:
                self._live_view_callback_registered = False
                restore = getattr(self.host, "set_internal_result_callback", None)
                if restore is not None:
                    restore()
            self._status(status)
        finally:
            self._stopping_live_view = False

    def _remove_live_view_dock(self) -> None:
        if self.live_view_dock is None:
            return
        dock = self.live_view_dock
        self.live_view_dock = None
        dock.hide()
        self.host.removeDockWidget(dock)
        dock.deleteLater()

    def _update_live_view_config(self, config: FastAcbfConfig | None = None) -> None:
        if self.live_view_session is None:
            return
        resolved = config.copy() if config is not None else self._resolved_config()
        prepared = self._prepare_config_for_run(resolved)
        if prepared is None:
            self._stop_live_view(status="Live View stopped: invalid configuration.")
            return
        self.config = prepared.copy()
        if self.live_view_dock is not None:
            self.live_view_dock.set_config(prepared)
        self._sync_live_view_display_cache_to_config(prepared)
        self._submit_live_view_current_datacube(prepared)

    def _live_view_auto_refinement_changed(self, focus: bool, aberrations: bool) -> None:
        if self.live_view_session is None:
            return
        setter = getattr(self.live_view_session, "set_auto_refinement", None)
        if setter is not None:
            setter(focus=bool(focus), aberrations=bool(aberrations))

    def _sync_live_view_auto_refinement_to_worker(self) -> None:
        if self.live_view_session is None or self.live_view_dock is None:
            return
        state = getattr(self.live_view_dock, "auto_refinement_state", None)
        setter = getattr(self.live_view_session, "set_auto_refinement", None)
        if state is None or setter is None:
            return
        focus, aberrations = state()
        setter(focus=focus, aberrations=aberrations)

    def _submit_live_view_current_datacube(self, config: FastAcbfConfig | None = None) -> None:
        if self.live_view_session is None:
            return
        datacube = getattr(self.host, "datacube", None)
        data = getattr(datacube, "data", None)
        if data is None or len(getattr(data, "shape", ())) != 4:
            if self.live_view_dock is not None:
                self.live_view_dock.set_status("Live View active; waiting for 4D datacube")
            return
        cfg = config or self._prepare_config_for_run(self._resolved_config())
        if cfg is None:
            self._stop_live_view(status="Live View stopped: invalid configuration.")
            return
        self.config = cfg.copy()
        self._sync_live_view_auto_refinement_to_worker()
        self.live_view_session.submit(data, cfg)

    def _live_view_datacube_changed(self) -> None:
        self._reassert_live_view_outputs()
        self._submit_live_view_current_datacube()
        QTimer.singleShot(0, self._reassert_live_view_outputs)

    def _live_view_started(self, device: str) -> None:
        if self.live_view_dock is not None:
            self.live_view_dock.set_status("Live View active")
            self.live_view_dock.set_active(True)
        self._status(f"fast-acbf Live View worker ready ({device}).", 0)

    def _live_view_frame_ready(self, payload: dict) -> None:
        config = payload.get("config", self.config)
        self.config = config.copy()
        metrics = payload.get("metrics", {})
        routes = payload.get("routes", {})
        outputs = payload.get("outputs", {})
        force_reset = bool(payload.get("reset", False))
        if self.live_view_dock is not None:
            self.live_view_dock.set_config(config)
            self.live_view_dock.set_active(True)
            self.live_view_dock.set_metrics(metrics)
            self._update_live_view_auto_refinement_from_metrics(metrics)
        try:
            self._display_live_view_target("virtual", routes, outputs, force_reset, config)
            self._display_live_view_target("result", routes, outputs, force_reset, config)
        except Exception:
            trace = traceback.format_exc()
            QMessageBox.critical(self.host, "fast-acbf Live View display error", trace)
            print(trace)
            self._stop_live_view(status="Live View stopped after display error.")
            return
        self._status("fast-acbf Live View updated.", 0)
        if self.dashboard is not None:
            self.dashboard.set_config(self.config)

    def _update_live_view_auto_refinement_from_metrics(self, metrics: dict) -> None:
        messages = list(metrics.get("auto_refinement_messages") or [])
        if messages and self.live_view_dock is not None:
            self.live_view_dock.set_status(str(messages[-1]))
        if self.live_view_dock is None:
            return
        if "auto_focus_error" not in metrics and "auto_aberrations_error" not in metrics:
            return
        focus, aberrations = self.live_view_dock.auto_refinement_state()
        if "auto_focus_error" in metrics:
            focus = False
        if "auto_aberrations_error" in metrics:
            aberrations = False
        self.live_view_dock.set_auto_refinement_state(focus=focus, aberrations=aberrations)

    def _display_live_view_target(
        self,
        target: str,
        routes: dict,
        outputs: dict,
        force_reset: bool,
        config: FastAcbfConfig,
    ) -> None:
        kind = routes.get(target, LIVE_OUTPUT_NONE)
        if kind == LIVE_OUTPUT_NONE:
            self._live_view_last_display.pop(target, None)
            return
        image = outputs.get(kind)
        if image is None:
            return
        image = np.asarray(image)
        key = (str(kind), tuple(image.shape))
        reset = force_reset or self._live_view_display_keys.get(target) != key
        self._live_view_display_keys[target] = key
        if target == "virtual":
            self.host.set_virtual_image(
                image,
                reset=reset,
                pixel_size=config.output_pixel_size_angstrom(),
                pixel_units=result_pixel_units(self.host.datacube),
            )
            self._live_view_last_display[target] = (str(kind), image.copy(), config.copy())
            return
        self._set_result_scaling_linear()
        self.host.set_result_image(
            image,
            reset=reset,
            title=live_output_title(kind),
            pixel_size=config.output_pixel_size_angstrom(),
            pixel_units=result_pixel_units(self.host.datacube),
        )
        self._live_view_last_display[target] = (str(kind), image.copy(), config.copy())

    def _reassert_live_view_outputs(self) -> None:
        if self.live_view_session is None:
            return
        for target in ("virtual", "result"):
            cached = self._live_view_last_display.get(target)
            if cached is None:
                continue
            kind, image, config = cached
            configured = self.config.live_virtual_output if target == "virtual" else self.config.live_result_output
            if str(configured) == LIVE_OUTPUT_NONE or str(configured) != kind:
                continue
            if target == "virtual":
                self.host.set_virtual_image(
                    np.asarray(image),
                    reset=False,
                    pixel_size=config.output_pixel_size_angstrom(),
                    pixel_units=result_pixel_units(self.host.datacube),
                )
                continue
            self._set_result_scaling_linear()
            self.host.set_result_image(
                np.asarray(image),
                reset=False,
                title=live_output_title(kind),
                pixel_size=config.output_pixel_size_angstrom(),
                pixel_units=result_pixel_units(self.host.datacube),
            )

    def _sync_live_view_display_cache_to_config(self, config: FastAcbfConfig) -> None:
        for target, output in (
            ("virtual", config.live_virtual_output),
            ("result", config.live_result_output),
        ):
            cached = self._live_view_last_display.get(target)
            if cached is None:
                continue
            if str(output) == LIVE_OUTPUT_NONE or str(output) != cached[0]:
                self._live_view_last_display.pop(target, None)

    def _set_result_scaling_linear(self) -> None:
        from ptydy.core.imaging import Scaling

        self.host.set_result_scaling(Scaling.LINEAR)

    def _live_view_failed(self, trace: str) -> None:
        self._status("fast-acbf Live View failed.")
        QMessageBox.critical(self.host, "fast-acbf Live View error", trace)
        print(trace)
        self._stop_live_view(status="Live View failed.", remove_dock=False)

    def _live_view_finished(self) -> None:
        if self.live_view_session is not None:
            self._stop_live_view()
