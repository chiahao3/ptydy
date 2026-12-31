"""The files panel next to the run tabs: hidden by default (View ▸ Files shows it), a card
per open run and, when a folder of runs was opened, that folder's runs (then it shows
itself). The choice is remembered."""
# ruff: noqa: F811  (the inspector fixtures are imported from test_inspector_gui)

import os
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["PTYDY_NO_PLUGINS"] = "1"

pytest.importorskip("pytestqt")
from PySide6 import QtCore  # noqa: E402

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


def test_hidden_by_default(ins, three):
    assert not ins.explorer.isVisible() and not ins.files_action.isChecked()
    assert ins.switcher.tabs.count() == 3  # the tabs switch runs meanwhile


def test_a_card_per_run(ins, three):
    ins.files_action.setChecked(True)
    ex = ins.explorer
    assert ex.isVisible()
    cards = ex.cards
    assert [c.run.path for c in cards] == [Path(p) for p in three]
    assert cards[2].current and not cards[0].current
    assert "p4" in cards[0].name.text() and "<b" in cards[0].name.text()
    assert "Finished" in cards[0].caption.text()
    assert ex.open_title.text().endswith("3")


def test_thumbnails(ins, three, qtbot):
    ins.files_action.setChecked(True)
    # drawn a moment after the model is shown (not on every step of a play); every run
    # opened was shown once
    qtbot.waitUntil(lambda: all(not c.thumb.pixmap().isNull() for c in ins.explorer.cards),
                    timeout=5000)


def test_thumbnails_of_runs_shown_while_the_panel_was_hidden(ins, three, qtbot):
    """They were dropped when their timer fired before the panel was first opened."""
    ex = ins.explorer
    assert not ex.isVisible()
    qtbot.waitUntil(lambda: not ex._thumb_timer.isActive(), timeout=5000)
    ins.files_action.setChecked(True)
    assert len(ex.cards) == 3
    assert all(not c.thumb.pixmap().isNull() for c in ex.cards)


def test_click_and_close_cards(ins, three, qtbot):
    ins.files_action.setChecked(True)
    ex = ins.explorer
    qtbot.mouseClick(ex.cards[0], QtCore.Qt.MouseButton.LeftButton)
    settle(qtbot, ins)
    assert ins.current.path == Path(three[0]) and ex.cards[0].current
    qtbot.mouseClick(ex.cards[1].close_button, QtCore.Qt.MouseButton.LeftButton)
    settle(qtbot, ins)
    assert [c.run.path for c in ex.cards] == [Path(three[0]), Path(three[2])]
    assert ins.current.path == Path(three[0])
    assert ins.switcher.tabs.count() == 2 and ins.switcher.tabs.currentIndex() == 0


def test_files_chip_and_collapse(ins, three, qtbot):
    ex = ins.explorer
    ins.files_action.setChecked(True)
    assert ex.isVisible()
    qtbot.mouseClick(ex.collapse_button, QtCore.Qt.MouseButton.LeftButton)
    assert not ex.isVisible() and not ins.files_action.isChecked()


def test_files_chip_is_next_to_controls(ins):
    group = ins.ribbon.groups["view"]
    buttons = [w for w in group.findChildren(QtCore.QObject)
               if getattr(w, "defaultAction", lambda: None)() is not None]
    assert [b.defaultAction().text() for b in buttons][:2] == ["Controls", "Files"]


def test_folder_of_runs_is_a_section(ins, tmp_path, qtbot):
    write_recon_folder(tmp_path / "out" / "a", version="v1", iterations=(5, 10))
    write_recon_folder(tmp_path / "out" / "b", version="v2", iterations=(5, 10))
    ins.open_path(tmp_path / "out")
    settle(qtbot, ins)
    ex = ins.explorer
    assert ins.runs.parentWidget() is not None and ex.isAncestorOf(ins.runs)
    assert ex.isVisible() and ins.files_action.isChecked()  # shows itself for a folder
    assert ins.runs.isVisible() and not ins.runs_button.isVisible()  # one sidebar
    other = next(r.path for r in ins.runs.runs if r.path != ins.current.path)
    ins.runs.run_selected.emit(str(other))
    settle(qtbot, ins)
    assert len(ex.cards) == 2


def test_plus_opens_the_open_menu(ins, three):
    assert ins.explorer.add_button.menu() is ins.open_menu


def test_the_choice_is_remembered(shell, tmp_path, qtbot):
    from ptydy.gui.inspector.app import FILES_PANEL_KEY

    ins = shell.inspector
    assert shell.settings.value(FILES_PANEL_KEY, False, type=bool) is False
    ins.open_path(write_recon_folder(tmp_path / "r", iterations=(5,)))
    settle(qtbot, ins)
    ins.files_action.setChecked(True)
    assert shell.settings.value(FILES_PANEL_KEY, False, type=bool) is True


def test_hidden_panel_catches_up_when_shown(ins, three, qtbot):
    ins.close_run(ins.open_runs[0])
    settle(qtbot, ins)
    ins.files_action.setChecked(True)
    assert [c.run.path for c in ins.explorer.cards] == [Path(p) for p in three[1:]]
    assert ins.explorer.cards[-1].current
