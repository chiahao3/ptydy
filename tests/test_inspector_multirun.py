"""Several runs open in the result inspector: switching keeps the tab, the views' settings,
the zoom and the iteration, and reads nothing twice."""
# ruff: noqa: F811  (the inspector fixtures are imported from test_inspector_gui)

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["PTYDY_NO_PLUGINS"] = "1"

pytest.importorskip("pytestqt")
from PySide6 import QtCore, QtWidgets  # noqa: E402

from ptydy.gui.inspector.session import OpenRun, OpenRuns, carry_iteration  # noqa: E402
from ptydy.recon.synthetic import write_recon_folder, write_v2_model  # noqa: E402
from test_inspector_gui import ins, settle, shell  # noqa: E402, F401


# ====================================================================== the run list
def test_carry_iteration():
    assert carry_iteration([5, 10, 20], [5, 10, 15, 20], 20) == 20  # at the latest: latest
    assert carry_iteration([5, 10, 30], [5, 10, 15, 20], 20) == 30
    assert carry_iteration([5, 10, 30], [5, 10, 15, 20], 10) == 10  # the same iteration
    assert carry_iteration([5, 10, 30], [5, 10, 15, 20], 15) == 10  # else the nearest (lower on a tie)
    assert carry_iteration([0], [5, 10], 5) == 0
    assert carry_iteration([], [5, 10], 5) is None
    assert carry_iteration([5, 10], [], None) == 10  # nothing before: the latest


def test_open_runs_list(tmp_path):
    runs = OpenRuns()
    a = runs.add(OpenRun(tmp_path / "x" / "run"))
    b = runs.add(OpenRun(tmp_path / "y" / "run"))
    c = runs.add(OpenRun(tmp_path / "z" / "other"))
    assert runs.items == [a, b, c]
    assert runs.find(tmp_path / "x" / ".." / "x" / "run") is a  # resolved paths
    assert runs.find(tmp_path / "nope") is None
    assert runs.labels() == ["x/run", "y/run", "other"]  # duplicates get their parent
    assert runs.step(c, 1) is a and runs.step(a, -1) is c
    assert runs.remove(b) is c  # the next one, else the previous
    assert runs.remove(c) is a
    assert runs.remove(a) is None and not runs.items
    runs.add(OpenRun(tmp_path / "w"))
    with pytest.raises(ValueError):  # one entry per path
        runs.add(OpenRun(tmp_path / "w"))


def test_open_runs_move(tmp_path):
    runs = OpenRuns()
    a, b, c = (runs.add(OpenRun(tmp_path / n)) for n in "abc")
    runs.move(0, 2)
    assert runs.items == [b, c, a]


# ====================================================================== in the app
@pytest.fixture
def two(tmp_path):
    a = write_recon_folder(tmp_path / "a", version="v2", iterations=(5, 10, 15, 20))
    b = write_recon_folder(tmp_path / "b", version="v1", iterations=(5, 10, 30))
    return a, b


def test_open_keeps_the_others(ins, two, qtbot):
    a, b = two
    seen = []
    ins.runs_changed.connect(lambda: seen.append(1))
    ins.open_path(a)
    settle(qtbot, ins)
    ins.open_path(b)
    settle(qtbot, ins)
    assert [r.path for r in ins.open_runs] == [Path(a), Path(b)]
    assert ins.current.path == Path(b) and ins.folder.path == Path(b)
    assert seen
    ins.open_path(a)  # already open: switch, no second entry
    settle(qtbot, ins)
    assert len(ins.open_runs) == 2 and ins.current.path == Path(a)


def test_switching_reads_nothing_twice(ins, two, qtbot):
    a, b = two
    ins.open_path(a)
    settle(qtbot, ins)
    ins.open_path(b)
    settle(qtbot, ins)
    reads = ins.loader.reads
    for _ in range(3):
        ins.cycle_run(1)
        settle(qtbot, ins)
        assert ins.model is not None and ins.model.path == str(ins.path_of(ins.wanted))
    assert ins.loader.reads == reads


def test_switch_carries_tab_settings_and_zoom(ins, two, qtbot):
    a, b = two
    ins.open_path(a)
    settle(qtbot, ins)
    ins.show_tab("object")
    settle(qtbot, ins)
    ov = ins.views["object"]
    ov.set_quantity("amplitude")
    ov.pane.set_colormap("viridis")
    settle(qtbot, ins)
    ov.pane.vb.setRange(xRange=(3, 9), yRange=(4, 10), padding=0)
    def view_range():
        return [v for axis in ov.pane.vb.viewRange() for v in axis]

    zoom = view_range()
    state = ov.pane.display_state()
    pv = ins.views["probe"]
    pv.set_space("fourier")
    ins.open_path(b)
    settle(qtbot, ins)
    assert ins.tabs.currentWidget() is ov and ov.quantity == "amplitude"
    assert ov.pane.display_state()["cmap"] == state["cmap"] == "viridis"
    assert view_range() == pytest.approx(zoom)  # same object size: same region
    assert ov.model.path.startswith(str(b))
    ins.cycle_run(-1)
    settle(qtbot, ins)
    assert ov.quantity == "amplitude" and view_range() == pytest.approx(zoom)
    ins.show_tab("probe")
    settle(qtbot, ins)
    assert pv.space == "fourier"


def test_switch_carries_the_iteration(ins, two, qtbot):
    a, b = two
    ins.open_path(b)
    settle(qtbot, ins)
    ins.open_path(a)  # opened: its latest
    settle(qtbot, ins)
    assert ins.wanted == 20
    ins.show_iteration(10)
    settle(qtbot, ins)
    ins.switch_to(ins.open_runs[0])  # b has 10 too
    settle(qtbot, ins)
    assert ins.wanted == 10 and ins.model.niter == 10
    ins.show_iteration(30)  # b's latest -> a's latest
    settle(qtbot, ins)
    ins.switch_to(ins.open_runs[1])
    settle(qtbot, ins)
    assert ins.wanted == 20
    ins.show_iteration(15)  # b has no 15: the nearest saved one
    settle(qtbot, ins)
    ins.switch_to(ins.open_runs[0])
    settle(qtbot, ins)
    assert ins.wanted == 10


def test_close_one_then_all(ins, two, qtbot):
    a, b = two
    ins.open_path(a)
    settle(qtbot, ins)
    ins.open_path(b)
    settle(qtbot, ins)
    b_paths = [str(ins.path_of(i)) for i in ins.iterations]
    ins.close_run()
    settle(qtbot, ins)
    assert [r.path for r in ins.open_runs] == [Path(a)] and ins.folder.path == Path(a)
    assert ins.pages.currentWidget() is ins.main and ins.model is not None
    assert not any(ins.loader.cached(p) for p in b_paths)  # its models leave the cache
    ins.close_run()
    assert ins.pages.currentWidget() is ins.empty and not ins.open_runs and ins.current is None


def test_close_all(ins, two, qtbot):
    for p in two:
        ins.open_path(p)
        settle(qtbot, ins)
    ins.close_all()
    assert ins.pages.currentWidget() is ins.empty and not ins.open_runs


def test_inactive_runs_do_not_pin_models(ins, two, qtbot):
    a, b = two
    ins.open_path(a)
    settle(qtbot, ins)
    ins.open_path(b)
    settle(qtbot, ins)
    assert ins.current.first is not None
    assert ins.open_runs[0].first is None  # held by the cache only (evictable)
    ins.cycle_run(1)
    settle(qtbot, ins)
    assert ins.current.first is not None


def test_ctrl_tab_cycles_runs(ins, two, qtbot):
    for p in two:
        ins.open_path(p)
        settle(qtbot, ins)
    target = ins.timeline.slider  # focus somewhere in the inspector (app-scoped keys)
    ins.window().activateWindow()
    qtbot.waitUntil(lambda: ins.window().isActiveWindow(), timeout=3000)
    target.setFocus()
    assert target.hasFocus() or ins.isAncestorOf(QtWidgets.QApplication.focusWidget())
    qtbot.keyClick(target, QtCore.Qt.Key.Key_Tab, QtCore.Qt.KeyboardModifier.ControlModifier)
    settle(qtbot, ins)
    assert ins.current.path == Path(two[0])
    qtbot.keyClick(target, QtCore.Qt.Key.Key_W, QtCore.Qt.KeyboardModifier.ControlModifier)
    settle(qtbot, ins)
    assert [r.path for r in ins.open_runs] == [Path(two[1])]


def test_a_lone_file_and_a_folder(ins, tmp_path, two, qtbot):
    lone = write_v2_model(tmp_path / "result.hdf5")
    ins.open_path(lone)
    settle(qtbot, ins)
    ins.open_path(two[0])
    settle(qtbot, ins)
    ins.switch_to(ins.open_runs[0])
    settle(qtbot, ins)
    assert ins.folder is None and ins.iterations == [0] and ins.model.path == str(lone)
    assert ins.current.label == "result.hdf5"


def test_runs_panel_adds_runs(ins, tmp_path, qtbot):
    write_recon_folder(tmp_path / "out" / "a", version="v1", iterations=(5, 10))
    write_recon_folder(tmp_path / "out" / "b", version="v2", iterations=(5, 10))
    ins.open_path(tmp_path / "out")
    settle(qtbot, ins)
    assert len(ins.open_runs) == 1
    other = next(r.path for r in ins.runs.runs if r.path != ins.current.path)
    ins.runs.run_selected.emit(str(other))
    settle(qtbot, ins)
    assert len(ins.open_runs) == 2 and ins.current.path == other and ins.runs.isVisible()


def test_drop_several(shell, ins, two, qtbot):
    shell.open_paths([str(p) for p in two])
    settle(qtbot, ins)
    assert [r.path for r in ins.open_runs] == [Path(p) for p in two]


def test_overview_and_positions_keep_their_zoom(ins, two, qtbot):
    a, b = two
    ins.open_path(a)
    settle(qtbot, ins)
    vb = ins.views["overview"].object_pane.vb
    vb.setRange(xRange=(2, 6), yRange=(2, 6), padding=0)
    zoom = [v for axis in vb.viewRange() for v in axis]
    ins.show_tab("positions")
    settle(qtbot, ins)
    pvb = ins.views["positions"].plot.getViewBox()
    pvb.setRange(xRange=(1, 5), yRange=(1, 5), padding=0)
    pzoom = [v for axis in pvb.viewRange() for v in axis]
    ins.open_path(b)  # not read yet: the views are cleared while it is read
    settle(qtbot, ins)
    # (x moves by ~0.01: the aspect lock follows the plot's height, set by the stats line)
    assert [v for axis in pvb.viewRange() for v in axis] == pytest.approx(pzoom, abs=0.05)
    ins.show_tab("overview")
    settle(qtbot, ins)
    assert [v for axis in vb.viewRange() for v in axis] == pytest.approx(zoom)


def test_short_labels(tmp_path):
    runs = OpenRuns()
    a = runs.add(OpenRun(tmp_path / "px" / "v1" / "full_N4096_dp256_p4_1obj_21slice_dz10"))
    assert runs.short_labels()[a] == "full_N4096_dp256_p4_1obj_21slice_dz10"  # alone: whole
    b = runs.add(OpenRun(tmp_path / "px" / "v2" / "full_N4096_dp256_p4_1obj_21slice_dz10"))
    c = runs.add(OpenRun(tmp_path / "ab" / "full_N4096_dp256_p4_ab3krim_1obj_21slice_dz10"))
    short = runs.short_labels()
    assert (short[a], short[b], short[c]) == ("v1", "v2", "ab_ab3krim")  # parents compared too


def test_run_caption_and_state_icon(ins, two, qtbot):
    from ptydy.gui.inspector.widgets import run_caption, state_icon

    ins.open_path(two[0])
    settle(qtbot, ins)
    assert run_caption(ins.current) == "v2 · Finished · iter 20/20"
    for state in ("running", "finished", "failed", None):
        assert not state_icon(state).isNull()
    assert ins.open_menu.actions()  # for a switcher's "+"


def test_label_segments(tmp_path):
    runs = OpenRuns()
    a = runs.add(OpenRun(tmp_path / "full_N4096_p4_1obj"))
    assert runs.label_segments(a) == [("full_N4096_p4_1obj", False)]
    runs.add(OpenRun(tmp_path / "full_N4096_p6_1obj"))
    assert runs.label_segments(a) == [("full_N4096_", False), ("p4", True), ("_1obj", False)]
    assert "".join(t for t, _ in runs.label_segments(a)) == a.label


def test_short_labels_compare_at_one_depth(tmp_path):
    """b and d need their grandparent to tell them apart; a and c are then compared at
    that depth too (else a would lose its "px_g1" against b's)."""
    leaf = "full_N4096_p4_1obj"
    runs = OpenRuns()
    a = runs.add(OpenRun(tmp_path / "px_g1_c" / "v1" / leaf))
    b = runs.add(OpenRun(tmp_path / "px_g1_c" / "v2" / leaf))
    c = runs.add(OpenRun(tmp_path / "ab_kriv" / "v2" / "full_N4096_p4_ab3krim_1obj"))
    d = runs.add(OpenRun(tmp_path / "px_g2_c" / "v2" / leaf))
    assert a.label == f"v1/{leaf}" and b.label == f"px_g1_c/v2/{leaf}"  # labels stay short
    short = runs.short_labels()
    assert [short[r] for r in (a, b, c, d)] == ["px_g1_c_v1", "px_g1_c_v2",
                                                "ab_kriv_v2_ab3krim", "px_g2_c_v2"]


def test_a_live_run_in_the_background(ins, tmp_path, two, qtbot):
    """Only the run on screen is polled; coming back to a live run reads what it saved
    meanwhile and, if it was following, shows the latest; its follow state is its own."""
    from ptydy.recon import folder as fo
    from ptydy.recon.synthetic import log_line

    live = write_recon_folder(tmp_path / "live", version="v2", iterations=(5,), finished=False)
    ins.open_path(live)
    settle(qtbot, ins)
    assert ins.status.state == fo.RUNNING and ins.timeline.following
    ins.current.folder.settle_s = 0
    ins.open_path(two[0])  # finished: not following
    settle(qtbot, ins)
    assert not ins.timeline.following and ins.wanted == 20
    write_v2_model(live / "model_iter0010.hdf5", iteration=10)
    with open(next(live.glob("*_ptyrad_log.txt")), "a") as f:
        f.write("\n".join(log_line(i, 0.35) for i in range(6, 11)) + "\n")
    ins.cycle_run(-1)
    settle(qtbot, ins)
    assert ins.current.path == Path(live) and ins.iterations == [5, 10]
    assert ins.timeline.following and ins.wanted == 10 and ins.model.niter == 10
    assert ins.refresh_timer.interval() == 2000  # polled at the live rate again


def test_probe_propagation_and_fit_follow_the_switch(ins, two, qtbot):
    a, b = two
    ins.open_path(a)
    settle(qtbot, ins)
    ins.propagate_probe()
    ins.fit_aberrations()
    settle(qtbot, ins)
    pv = ins.views["probe"]
    assert pv.depth == "propagate" and pv._prop_key[0].startswith(str(a))
    ins.open_path(b)
    settle(qtbot, ins)
    assert pv.depth == "propagate" and pv._prop_key[0].startswith(str(b))
    assert pv.aberrations.isVisible() and pv.aberrations.model.path.startswith(str(b))


def test_a_fit_in_flight_is_redone_for_the_new_model(ins, two, qtbot):
    a, b = two
    ins.open_path(a)
    settle(qtbot, ins)
    ins.open_path(b)
    settle(qtbot, ins)
    ins.fit_aberrations()  # fitting b ...
    ins.cycle_run(-1)  # ... when a comes on screen (cached: at once)
    settle(qtbot, ins)
    drawer = ins.views["probe"].aberrations
    assert drawer.fitted_path == ins.model.path and ins.model.path.startswith(str(a))


def test_label_segments_match_short_labels(tmp_path):
    leaf = "full_N4096_p4_1obj"
    runs = OpenRuns()
    a = runs.add(OpenRun(tmp_path / "px_g1_c" / "v1" / leaf))
    runs.add(OpenRun(tmp_path / "px_g1_c" / "v2" / leaf))
    runs.add(OpenRun(tmp_path / "px_g2_c" / "v2" / leaf))
    hot = "_".join(t for t, d in runs.label_segments(a) if d)
    assert hot == runs.short_labels()[a] == "g1_v1"  # "px", "c" are shared
