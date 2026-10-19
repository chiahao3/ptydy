"""The run switcher, tab design: one tab per open run between the ribbon and the run
header (closable, movable), a "+" to open more; the header keeps the path and numbers."""
# ruff: noqa: F811  (the inspector fixtures are imported from test_inspector_gui)

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["PTYDY_NO_PLUGINS"] = "1"

pytest.importorskip("pytestqt")

from ptydy.recon.synthetic import write_recon_folder  # noqa: E402
from test_inspector_gui import ins, settle, shell  # noqa: E402, F401


@pytest.fixture
def three(ins, tmp_path, qtbot):
    paths = [write_recon_folder(tmp_path / "study" / f"full_N64_p{p}_1obj", version=v,
                                iterations=(5, 10))
             for p, v in ((4, "v2"), (6, "v1"), (8, "v2"))]
    for p in paths:
        ins.open_path(p)
        settle(qtbot, ins)
    return paths


def test_one_tab_per_run(ins, three):
    tabs = ins.switcher.tabs
    assert tabs.count() == 3 and tabs.currentIndex() == 2
    assert [tabs.tabText(i) for i in range(3)] == ["p4", "p6", "p8"]  # what differs
    assert str(three[0]) in tabs.tabToolTip(0) and "Finished" in tabs.tabToolTip(0)
    assert not tabs.tabIcon(0).isNull()  # the state dot
    assert tabs.tabsClosable() and tabs.isMovable()


def test_one_run_shows_its_whole_name(ins, tmp_path, qtbot):
    ins.open_path(write_recon_folder(tmp_path / "full_N64_p4_1obj", iterations=(5,)))
    settle(qtbot, ins)
    assert ins.switcher.tabs.tabText(0) == "full_N64_p4_1obj"


def test_clicking_a_tab_switches(ins, three, qtbot):
    ins.switcher.tabs.setCurrentIndex(0)
    settle(qtbot, ins)
    assert ins.current.path == Path(three[0])
    ins.cycle_run(1)  # and the tabs follow the inspector
    settle(qtbot, ins)
    assert ins.switcher.tabs.currentIndex() == 1


def test_close_a_tab(ins, three, qtbot):
    ins.switcher.tabs.tabCloseRequested.emit(0)
    settle(qtbot, ins)
    assert [r.path for r in ins.open_runs] == [Path(three[1]), Path(three[2])]
    assert ins.current.path == Path(three[2]) and ins.switcher.tabs.count() == 2
    assert ins.switcher.tabs.currentIndex() == 1


def test_move_a_tab(ins, three, qtbot):
    ins.switcher.tabs.moveTab(2, 0)
    settle(qtbot, ins)
    assert [r.path for r in ins.open_runs] == [Path(three[2]), Path(three[0]), Path(three[1])]
    assert ins.current.path == Path(three[2])


def test_plus_opens_the_open_menu(ins, three):
    assert ins.switcher.add_button.menu() is ins.open_menu


def test_header_is_one_line(ins, three):
    h = ins.header
    assert not h.title.isVisibleTo(h)  # the tab has the name
    assert h.path.text() == str(three[2])
    assert h.path.parentWidget() is h and h._top.indexOf(h.path) >= 0


def test_close_all_hides_the_tabs(ins, three):
    ins.close_all()
    assert ins.switcher.tabs.count() == 0
