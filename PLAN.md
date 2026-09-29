# Ptydy: high-level plan

*One desktop program that brings the PtyRAD tools together, from experiment planning to reading the reconstruction.*

Status: concept / planning (2026-09-28)

---

## 1. Why build this

- PtyRAD has a real user base, and industry users keep asking for a GUI, mainly to **learn** ptychography.
- A GUI for *running* an iterative reconstruction adds little: runs take minutes to hours, and the plan file is what really matters. It can be reproduced, compared and run in batches.
- The GUI pays off in the **steps around the reconstruction**, where feedback is instant and beginners fail most often: scan rotation or transpose, pixel size, diffraction center, defocus and convergence angle, probe overlap.
- The tools already exist (PtyRAD, fast-acbf, quanpty, py4DGUI plugins, veelsi) but are scattered. Users have to carry settings between them by hand.

**Name:** *ptydy* is pronounced "tidy" (the p is silent, as in "ptychography"). It keeps the ptycho workflow tidy by bringing scattered tools into one place, and it also sounds like "tie-dye", which suggests a colorful logo. Subtitle: *"Ptydy: a PtyRAD studio."* The name was free on PyPI when checked (2026-09-29); only one unrelated GitHub repository used it. Alternatives considered: PtyLoom, ptyra (too close to `ptyrad`; easy to mistype and confuse in search), radon and radix (both taken on PyPI).

## 2. Scope: five tasks, one chain

Each task is an entry in a side rail, as in VSCode:

| # | Task | Built on | Passes to the next steps |
|---|------|----------|--------------------------|
| 1 | Experiment planning | quanpty | dose, overlap, sampling, expected success |
| 2 | Dataset inspection | new 4D-STEM viewer + fast-acbf | scan rotation, defocus/aberrations, diffraction center, calibrations |
| 3 | PtyRAD plan helper / reconstruction | PtyRAD | a validated PtyRAD settings file; submitted jobs |
| 4 | Dataset simulation | quanpty / abTEM | simulated data with known ground truth |
| 5 | Output inspector | PtyRAD outputs | comparison with inputs, calibrations and simulation |

**The value comes from passing data along the chain, not from the side rail.** A launcher that opens five unconnected tools isn't worth building.

## 3. Design principles

1. **A shared project file comes first.** One plain YAML file holds the dataset path, microscope settings, measured calibrations and PtyRAD settings. Every task reads and writes it. It must be usable from scripts and notebooks with no GUI.
2. **A thin shell with plugins.** Each task is a plugin found through Python entry points. The shell depends on none of the tools directly. A task whose package isn't installed is shown greyed out, with install instructions.
3. **Libraries stay GUI-free.** No Qt imports in PtyRAD, fast-acbf or quanpty. The GUI and scripts call the same functions.
4. **Show the generated settings.** Every step displays the PtyRAD settings / YAML it produces, so users learn the format and move on to scripts.
5. **Anything the GUI does can be done in a script.** No GUI-only features.
6. **Run reconstructions somewhere else.** The GUI runs on a laptop or workstation and sends jobs to a GPU node or Slurm (the server/worker split, as in phaser's job server), then shows progress. Don't assume the user is sitting at the GPU machine.
7. **Quick preview runs.** A small crop, a few iterations and low resolution give a rough result in seconds. That teaches more than waiting an hour for a full run.

## 4. Technology decisions

- **Qt binding: PySide6 + pyqtgraph.** Keep veelsi's layout and look. Use one binding only; PyQt5 and PySide6 can't be used in the same app.
- **Drop py4DSTEM.** Rewrite py4DGUI's functionality without it (details in §5).
- **Reuse veelsi.** It already has a side rail (`gui/widgets/rail.py`), session and document handling, background workers, a theme, dockable panels and readers that depend only on numpy and h5py.
- **Licensing:**
  - py4DGUI is **GPL-3**: write the new viewer from scratch and use py4DGUI only as a reference for behavior. Copying its code would make the result GPL-3.
  - PtyRAD and fast-acbf are **LGPL-3.0**. Choosing a license that's compatible with them is still an open question.
  - veelsi has **no LICENSE file** yet; add one before other projects depend on it.

## 5. Replacing py4DGUI (about 3.7k lines)

| Current py4DSTEM use | Replacement |
|---|---|
| `DataCube` / `Calibration` | A small class of our own: the array plus real/diffraction pixel sizes, units and rotation. It lines up with the project file. |
| `import_file` (dm3/dm4, mib, gtg, raw), `read_arina`, EMD/HDF5 | Extend veelsi's `io/` readers. Fold in the flexloader and dataset-streamer plugin code. **This is the largest piece of work.** |
| `py4DSTEM.save` | Our own HDF5 layout, plus a py4DSTEM export option if users need it |
| DPC | Center of mass plus integration in plain numpy (~50 lines) |
| tcBF plugin (`Parallax`) | fast-acbf, which covers it |
| `tqdmnd` | A trivial helper |

Port the virtual-detector and live-view code (`update_views.py`, ~960 lines) with care, because speed on large datasets depends on it.

## 6. Architecture sketch

```
ptydy-core     (split out of veelsi; not specific to EELS)
  ├─ shell: main window, side rail, docks, theme, settings
  ├─ workers: background jobs, progress, cancellation
  ├─ io: 4D-STEM / EELS readers (numpy + h5py only)
  ├─ data model: dataset + calibration
  └─ plugin API + entry-point loading

ptydy          (the hub app; each task is an optional extra)
  ├─ [viewer]    4D-STEM viewer (replaces py4DGUI)
  ├─ [acbf]      fast-acbf plugin
  ├─ [ptyrad]    plan helper, job submission, output inspector
  ├─ [plan,sim]  quanpty-based planning and simulation
  └─ [remote]    job server / worker client

veelsi         (the EELS app, rebuilt on ptydy-core)
```

**Plugin API.** Keep it narrow. Plugins must not reach into the main window, as py4DGUI plugins currently do through `DataViewer`. A plugin can:

- get the current dataset and calibration
- read and write the project file
- get the current selection (real-space or diffraction ROI)
- add a view or dock panel
- add menu actions
- run a task in the background with progress reporting

## 7. Roadmap

| Phase | Deliverable | Checkpoint |
|---|---|---|
| 0 | Project file schema, plugin API draft, license decision | Schema can be read and written from a notebook |
| 1 | Split `ptydy-core` out of veelsi; veelsi still works on top of it | veelsi tests pass |
| 2 | 4D-STEM viewer on the core: loading, virtual detectors, DPC | Matches py4DGUI on sample datasets, with no py4DSTEM installed |
| 3 | Port fast-acbf as the first real plugin (~5.4k lines, PyQt5 → PySide6) | Calibrations flow into the project file |
| 4 | PtyRAD plan helper + output inspector + remote job submission | Beginners go from a raw dataset to a reconstruction without editing YAML by hand |
| 5 | Experiment planning + simulation (quanpty / abTEM) | The whole chain works end to end |

Start with the middle of the chain (phases 2–4): that's where beginners fail most and where passing data along helps most.

**Porting from PyQt5 to PySide6:**

- `pyqtSignal` → `Signal`
- `exec_()` → `exec()`
- Qt6 needs full enum names (`Qt.AlignLeft` → `Qt.AlignmentFlag.AlignLeft`)
- `QAction` moves to `QtGui`

## 8. Risks

- **Maintenance:** one maintainer supporting a desktop app on three operating systems, GPU drivers and several changing libraries. GUI bug reports are also harder to act on.
- **Dependency conflicts:** torch, abTEM and Qt in one environment. Keep every heavy dependency optional and import it only when needed.
- **Out-of-date forms:** GUI forms fall behind as the PtyRAD settings change. Generate forms from the settings schema wherever possible.
- **Scope creep:** exposing every solver and regularizer setting in the GUI. Leave the advanced settings as YAML.
- **Users judge by the GUI:** industry users will judge the whole package by how polished the GUI is.

## 9. Open questions

- The license for `ptydy-core` and `ptydy`, and whether it's compatible with LGPL-3.0.
- Whether the project file is a new format or an extension of the PtyRAD settings file.
- How remote runs work: reuse phaser's job-server design, or build a PtyRAD-specific one on SSH/Slurm.
- Whether the py4DGUI plugins (`py4D-browser-*`) get a compatibility layer or are simply ported.
- Reserve the `ptydy` name: placeholder release on PyPI, GitHub repository, and later conda-forge.
