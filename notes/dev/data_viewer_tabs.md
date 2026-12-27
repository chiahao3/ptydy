# Several datasets open in the data viewer (session 9, 2026-10-21)

Branch `feat/viewer-tabs` (from `dev` = v0.3.0). The user's request:

1. one *Dataset* ribbon group instead of *Data* + *Dataset*, *Close* instead of *Close
   dataset*;
2. a *Files* chip and files panel as in the result inspector, a file explorer for datasets;
3. tabs as in the inspector, benchmarked so that switching tabs and datasets stays smooth;
4. each dataset keeps its own fast-acbf settings and results, so toggling does not
   rebuild; the toggle lives in the data viewer only.

## What was built

- **Ribbon.** *Dataset*: Open ▾ (loaders, recent, load options), Close ▾ (Close all),
  Info, Calibration. *View*: Result, Controls, **Files**.
- **Shared widgets** (from the inspector, which now uses them unchanged in behaviour):
  `gui/widgets/doc_tabs.py` (`DocumentTabs`), `gui/widgets/files_panel.py` (`FilesPanel`,
  `FileCard`, `thumbnail`), `gui/open_items.py` (`OpenItems`: order, labels, short labels,
  highlighted segments).
- **Viewer** (`gui/viewer.py`): `OpenDataset` per tab; `switch_to`, `cycle_dataset`
  (Ctrl+Tab / Ctrl+Shift+Tab), `close_dataset`, `close_all`; `save_view` / `restore_view`;
  signals `datasets_changed`, `dataset_closed(datacube)`; `signal_datacube_changed` also on a
  switch; `set_virtual_image` / `set_result_image` take `datacube=`.
- **Files panel** (`gui/viewer_files.py`): a card per open dataset and a *Folder* browser
  (`QFileSystemModel` filtered to the formats ptydy reads, open ones in bold).
- **fast-acbf** (`plugins/fast_acbf/plugin.py`): `DatasetState` per dataset; the old
  attributes (`config`, `job_state`, `history`, `_last_result`, …) are properties of the
  state on screen; a solver budget for datasets not on screen.
- **Fixes found on the way** (pre-existing on `dev`): a closed dataset was never freed (a
  finished worker's signals kept its callbacks; every fast-acbf runner stayed a child of
  the plugin, with its data, job state and so the solver).

## Decisions

1. **Per dataset: what was set up for it; per window: the layout.** A dataset keeps its
   selectors, each pane's image, calibration, title, placement, display (colour map,
   scaling, Auto / levels) and zoom, the result source and a task's images. The result
   pane's visibility, *Controls* and *Files* are the window's. (The inspector carries the
   views' settings over between runs to compare them; datasets differ in shape and kind,
   so here a dataset comes back as it was left.) A new dataset starts with a point
   detector (a stale circle would be read as the BF disk) and keeps the panes' display
   choices, as before.
2. **Snapshots, one set of panes** rather than a page of panes per dataset. A switch is
   ~15–20 ms either way (below); snapshots cost no widgets per dataset, and plugins keep
   talking to one `virtual_pane` / `detector`. The result pane's FFT is recomputed on a
   switch (~1 ms); a task's result image is restored.
3. **Late results go to their dataset.** A virtual image or pattern that finishes after a
   switch is stored in its dataset's saved view (tokens per dataset). A request *queued*
   on the dataset left is not run on the new one (it would replace, e.g., a tcBF image by
   a recomputed virtual image); its dataset recomputes it when it comes back.
4. **Opening.** Every open comes in; the newest asked for comes on screen, an older one
   finishing later opens in a tab behind it (before: the older was dropped). A file open
   already is switched to; the loader dialogs' explicit options read it again in place
   of the open one. The key is the resolved path plus the array inside the file (two
   arrays of one HDF5 file can be open side by side).
5. **Labels.** The inspector's: the name, with parent folders only to tell clashes apart,
   and the tab shows what differs. EMPAD names (`scan_x128_y128.raw`) are the same in every
   scan folder, so they are labelled with their folder.
6. **fast-acbf state per dataset, the switch in the viewer only.** The plugin keeps a
   `DatasetState` per open dataset (config, solver, latest result and depth stack,
   history, the ribbon's C10 / step / upscale, the dashboard's depth mode). The fast-acbf
   app shows the dataset on screen in the viewer; it has no tabs. Its dashboard is
   refilled from the state when the app comes on screen after a switch (not on every
   switch, so viewer switches stay cheap). The dashboard views' own settings (side view,
   colour maps) carry over, as in the inspector.
7. **A run belongs to the dataset it started on.** One run at a time (one GPU); switching
   while it runs is allowed, the controls stay off on every tab, and the result goes to
   its dataset (history, ribbon values, and the image into the viewer's saved view); if
   that dataset was closed, the solver is freed.
8. **Solver budget.** Measured: a solver holds a float32 copy of its dataset in host
   memory (+1.0 GB for the 1 GB demo, +0.26 GB for a 0.27 GB dataset) and 64–94 MB on the
   GPU. Solvers of datasets not on screen are kept up to 25 % of physical memory and at
   most 4, the one used longest ago freed first (`PTYDY_ACBF_SOLVER_CACHE_GB` overrides; 0
   keeps none). Settings and results always stay; a freed solver is rebuilt on the next
   run (0.4–0.8 s here). Session 4's "one solver in memory at a time" is replaced by this
   budget, at the user's request.
9. **Hosts without `dataset_closed`** (the fast-acbf tests' fake host, older hosts): the
   plugin keeps the old behaviour, every change is a new dataset.

## Benchmarks

Linux box, RTX 5000 Ada, datasets copied to local NVMe (`~/scratch/ptydy_viewer_tabs/data`):
the fast-acbf demo (1.07 GB, 128 × 128 scan, in RAM), the same file memory-mapped, MoS2
(60 × 60, 0.24 GB), PrScO3 (64 × 64, 0.27 GB). `tools/bench_viewer_tabs.py`, code imported
from `git worktree`s on local disk (the workspace is on sshfs), offscreen.

**Switching** (`switch_to` until the event queue is empty, i.e. drawn; 4 datasets × 5
rounds; no virtual image computed in any row):

| on screen | median | max |
|---|---|---|
| point detectors | 13.4 ms | 15.3 ms |
| annulus detectors | 14.6 ms | 20.6 ms |
| + result pane (FFT) | 16.9 ms | 19.5 ms |
| + files panel | 19.9 ms | 23.2 ms |
| tcBF images in the virtual pane | 12.4 ms | 16.4 ms |

What a switch would cost if it recomputed the annulus image instead: 50 ms (demo, RAM),
28 ms (memory-mapped, warm page cache), 17 ms (MoS2, PSO); before the tabs, looking at
another dataset meant opening it again (60–350 ms here, seconds on a network drive or a
cold cache).

**fast-acbf after a switch:** a C10 step reuses the dataset's solver: median 118 ms (8
steps, 0 solver builds) against 367–822 ms when the solver has to be rebuilt.

**Memory** (RSS): 2.69 GB with the 4 datasets open; 6.50 GB with every solver (GPU +300
MB); 1.43 GB after *Close all* (torch and CUDA stay loaded), 0 datasets still referenced.
Before the leak fixes the 6.5 GB stayed after *Close all* (and on `dev`, one dataset and
*Close*: still alive).

**Existing one-dataset paths, `dev` vs this branch** (`--part single`, 2–3 runs each,
ms):

| | dev | feat/viewer-tabs |
|---|---|---|
| window (start-up) | 215–275 | 236–258 |
| open demo / mmap / MoS2 / PSO | 355–426 / 162 / 216–219 / 228 | 341–360 / 71–76 / 89–93 / 100–104 |
| annulus image | 37–93 / 41–74 / 17–25 / 18–24 | 38–60 / 30–32 / 19–26 / 17–23 |
| first tcBF (torch import included) | 4116–4367 / 937–943 / 485–494 / 541–594 | 4006–4017 / 912–935 / 487–560 / 546–601 |
| C10 step | 59–60 / 61–71 / 151–164 / 148–181 | 41–65 / 60–73 / 155–173 / 150–184 |

No regression. Opening is faster: on `dev` each open released the previous solver
(`gc.collect`, ~0.2 s once torch is loaded) and computed the virtual image twice (the
plugin reset the detector after the viewer had asked for one).

## Compatibility matrix

✓ tested, ◐ partial, – not applicable, ? untested.

| feature | several datasets | switch keeps it | late result to its dataset | notes |
|---|---|---|---|---|
| virtual detectors (point, rectangle, circle, annulus; Sum, Max, CoM, iCoM) | ✓ | ✓ | ✓ | tests + bench |
| scan selector (point, rectangle) | ✓ | ✓ | ✓ (rectangle is async) | |
| display (colour map, scaling, Auto / levels) and zoom | ✓ | ✓ | – | per dataset |
| result pane: FFT / FFT complex / EWPC | ✓ | ✓ (recomputed, ~1 ms) | – | visibility is the window's |
| result pane: task image | ✓ | ✓ | ✓ (`datacube=`) | |
| task image placed over the scan grid | ✓ | ✓ | ✓ | |
| calibration (dialog, `set_calibration_changed`) | ✓ | ✓ | – | per dataset (its DataCube) |
| memory-mapped datasets | ✓ | ✓ | ✓ | bench |
| flexible loader / raw frames | ✓ | – | – | re-reads in place of the open tab |
| HDF5 with several arrays | ◐ | – | – | keyed by array; one test path |
| export / copy | ✓ | – | – | the dataset on screen |
| keyboard W A S D / I J K L | ✓ | ✓ | – | the dataset on screen only |
| fast-acbf tcBF / acBF / C10 / defocus / orientation from the ribbon | ✓ | ✓ | ✓ | tests + bench (GPU) |
| fast-acbf dashboard (history, result, depth stack) | ✓ | ✓ (on app activation) | ✓ | depth stack finished in the background: its request key is not known (marked current) |
| fast-acbf solver | ✓ | ✓ (within the budget) | ✓ | freed on close; LRU beyond the budget |
| fast-acbf acBF waiting for calibration | ◐ | – | – | cancelled by a switch |
| fast-acbf Live View | – | – | – | not offered in ptydy (no streaming host) |
| other plugins (e.g. external) | ◐ | ◐ | – | they see the dataset on screen and `signal_datacube_changed` on every switch; keeping state per dataset is up to them (`dataset_closed` tells them when to forget) |
| many datasets (> 10) | ? | | | memory: each holds its data; tabs scroll |

## Open questions

- Should the display (colour map, scaling) carry over between datasets as in the
  inspector instead of staying per dataset? Kept per dataset (decision 1).
- Should switching be blocked while a fast-acbf run is going? Allowed now; the run's
  result goes to its dataset.
- The solver budget (25 % of RAM, at most 4) on the old Windows machine with little
  memory: is it too generous? `PTYDY_ACBF_SOLVER_CACHE_GB=0` keeps none.
- The files panel's folder browser lists `.raw` files of any kind (EMPAD or not) and
  folders without datasets; filter folders too?
- External plugins (ptydy's plugin API): document `dataset_closed` / `datasets_changed`
  for plugin authors, and whether `signal_datacube_changed` on a switch should carry a
  "switched, not new" flag.
