"""Several datasets open in the data viewer: each keeps its own images, selectors, zoom,
display and plugin images, so switching back and forth recomputes nothing."""
# ruff: noqa: F811  (the viewer fixtures are imported from test_gui)

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["PTYDY_NO_PLUGINS"] = "1"

pytest.importorskip("pytestqt")
from ptydy.core import detectors as det  # noqa: E402
from ptydy.core.datacube import DataCube  # noqa: E402
from ptydy.core.detectors import DetectorShape  # noqa: E402
from ptydy.gui.workers import wait_all  # noqa: E402
from ptydy.testing import disk_datacube  # noqa: E402
from test_gui import settle, shell, win  # noqa: E402, F401


def cube(seed: int, scan=(6, 7), detector=(16, 18), name="") -> DataCube:
    data = np.random.default_rng(seed).random(scan + detector).astype(np.float32)
    return DataCube(data, name=name or f"cube{seed}")


@pytest.fixture
def two(win, qtbot):
    a, b = disk_datacube()[0], cube(1)
    win.set_datacube(a)
    settle(qtbot, win)
    win.set_datacube(b)
    settle(qtbot, win)
    return a, b


def count_virtual_images(monkeypatch) -> list:
    calls = []
    real = det.virtual_image

    def spy(*args, **kwargs):
        calls.append(args[1]["shape"])
        return real(*args, **kwargs)

    monkeypatch.setattr(det, "virtual_image", spy)
    return calls


def test_both_stay_open_and_the_new_one_is_on_screen(win, two):
    a, b = two
    assert [d.datacube for d in win.open_datasets] == [a, b]
    assert win.datacube is b and win.current.datacube is b
    assert win.virtual_pane.raw.shape == b.scan_shape


def test_switching_restores_selectors_images_zoom_and_display(win, two, qtbot, monkeypatch):
    a, b = two
    win.switch_to(win.open_datasets[0])
    settle(qtbot, win)
    win.set_detector_shape(DetectorShape.CIRCLE)
    settle(qtbot, win)
    info_a = win.detector.info()
    vi_a = win.virtual_pane.raw.copy()
    win.virtual_pane.set_colormap("viridis")
    win.virtual_pane.vb.setRange(xRange=(2, 10), yRange=(3, 9), padding=0)
    zoom_a = win.virtual_pane.vb.viewRange()
    win.scan_selector.nudge(1, 2)
    settle(qtbot, win)
    scan_a = win.scan_selector.info()
    dp_a = win.diffraction_pane.raw.copy()

    calls = count_virtual_images(monkeypatch)
    win.switch_to(win.open_datasets[1])
    settle(qtbot, win)
    assert win.datacube is b
    assert win.detector.info()["shape"] is DetectorShape.POINT  # b's own detector
    assert win.virtual_pane.cmap == "gray"
    assert win.virtual_pane.raw.shape == b.scan_shape
    win.switch_to(win.open_datasets[0])
    settle(qtbot, win)
    assert calls == []  # nothing recomputed either way
    assert win.datacube is a
    assert win.detector.info() == info_a and win.scan_selector.info() == scan_a
    np.testing.assert_array_equal(win.virtual_pane.raw, vi_a)
    np.testing.assert_array_equal(win.diffraction_pane.raw, dp_a)
    assert win.virtual_pane.cmap == "viridis"
    np.testing.assert_allclose(win.virtual_pane.vb.viewRange(), zoom_a)


def test_a_new_dataset_starts_with_a_point_detector(win, qtbot):
    win.set_datacube(disk_datacube()[0])
    win.set_detector_shape(DetectorShape.CIRCLE)
    settle(qtbot, win)
    win.set_datacube(cube(2))
    settle(qtbot, win)
    assert win.detector.shape is DetectorShape.POINT
    win.switch_to(win.open_datasets[0])
    assert win.detector.shape is DetectorShape.CIRCLE


def test_task_image_stays_with_its_dataset(win, two, qtbot):
    a, b = two
    win.switch_to(win.open_datasets[0])
    img = np.arange(24.0).reshape(4, 6)
    win.set_virtual_image(img, pixel_size=0.5, pixel_units="Å", title="fast-acbf tcBF",
                          rect=(0, 0, a.scan_shape[1], a.scan_shape[0]))
    tr = win.virtual_pane.transform.copy()
    win.switch_to(win.open_datasets[1])
    assert win.virtual_pane.title.text() == "Virtual image"
    win.switch_to(win.open_datasets[0])
    np.testing.assert_array_equal(win.virtual_pane.raw, img)
    assert win.virtual_pane.title.text() == "fast-acbf tcBF"
    assert win.virtual_pane.pixel_size == 0.5 and win.virtual_pane.units == "Å"
    np.testing.assert_allclose(win.virtual_pane.transform, tr)
    assert win._virtual_from_plugin  # a calibration change keeps the plugin's image


def test_task_image_for_a_dataset_in_the_background(win, two):
    a, b = two
    vi_b = win.virtual_pane.raw.copy()
    img = np.ones((4, 4))
    win.set_virtual_image(img, title="plugin", datacube=a)
    win.set_result_image(2 * img, title="plugin result", datacube=a)
    np.testing.assert_array_equal(win.virtual_pane.raw, vi_b)  # b untouched
    assert win.result_source != "Plugin" and not win.result_visible
    win.switch_to(win.open_datasets[0])
    np.testing.assert_array_equal(win.virtual_pane.raw, img)
    assert win.result_source == "Plugin" and win.result_visible
    np.testing.assert_array_equal(win.result_pane.raw, 2 * img)


def test_result_pane_source_per_dataset(win, two):
    win.set_result_image(np.ones((3, 3)), title="Plugin")
    assert win.result_source == "Plugin"
    win.switch_to(win.open_datasets[0])
    assert win.result_visible  # the layout is the window's
    assert win.result_source == "Virtual image FFT"  # a never had a plugin result
    assert win.result_pane.raw.shape == (max(win.virtual_pane.raw.shape),) * 2  # square FFT
    win.switch_to(win.open_datasets[1])
    assert win.result_source == "Plugin"
    np.testing.assert_array_equal(win.result_pane.raw, np.ones((3, 3)))


def test_virtual_image_finishing_after_a_switch_goes_to_its_dataset(win, two, qtbot):
    a, b = two
    win.switch_to(win.open_datasets[0])
    settle(qtbot, win)
    vi_b = win.open_datasets[1].view["panes"]["virtual"]["raw"]
    win.set_detector_shape(DetectorShape.CIRCLE)  # a's virtual image starts
    info = win.detector.info()
    win.switch_to(win.open_datasets[1])  # before it is back
    settle(qtbot, win)
    np.testing.assert_array_equal(win.virtual_pane.raw, vi_b)
    win.switch_to(win.open_datasets[0])
    settle(qtbot, win)
    want = det.virtual_image(a.data, info, qr_rotation=a.calibration.get_QR_rotation(),
                             qr_flip=a.calibration.get_QR_flip())
    np.testing.assert_allclose(win.virtual_pane.raw, want)


def test_switch_drops_a_queued_virtual_image_of_the_other_dataset(win, two, qtbot,
                                                                  monkeypatch):
    """A queued request belongs to the dataset it was made on; on b it would replace b's
    image (e.g. a plugin's) by a recomputed virtual image."""
    win.set_virtual_image(np.ones((5, 5)), title="plugin")  # on b
    win.switch_to(win.open_datasets[0])
    win.set_detector_shape(DetectorShape.CIRCLE)
    win.set_detector_shape(DetectorShape.ANNULUS)  # queued behind the circle
    win.switch_to(win.open_datasets[1])
    settle(qtbot, win)
    assert win.virtual_pane.title.text() == "plugin"
    win.switch_to(win.open_datasets[0])
    settle(qtbot, win)
    assert win.detector.shape is DetectorShape.ANNULUS
    a = win.datacube
    want = det.virtual_image(a.data, win.detector.info(),
                             qr_rotation=a.calibration.get_QR_rotation(),
                             qr_flip=a.calibration.get_QR_flip())
    np.testing.assert_allclose(win.virtual_pane.raw, want)  # the annulus, not the circle


def test_signals_on_switch_and_close(win, two, qtbot):
    a, b = two
    changed, closed, lists = [], [], []
    win.signal_datacube_changed.connect(lambda: changed.append(win.datacube))
    win.dataset_closed.connect(closed.append)
    win.datasets_changed.connect(lambda: lists.append(len(win.open_datasets)))
    win.switch_to(win.open_datasets[0])
    assert changed == [a]
    win.close_datacube()  # a, on screen: b comes back
    settle(qtbot, win)
    assert closed == [a] and changed == [a, b] and win.datacube is b
    assert win.stack.currentWidget() is win.splitter
    win.close_all()
    assert closed == [a, b] and changed[-1] is None and win.datacube is None
    assert win.open_datasets == [] and lists[-1] == 0
    assert win.stack.currentWidget() is win.empty


def test_close_a_dataset_in_the_background(win, two):
    a, b = two
    closed = []
    win.dataset_closed.connect(closed.append)
    win.close_dataset(win.open_datasets[0])
    assert closed == [a] and win.datacube is b and len(win.open_datasets) == 1


def test_cycle(win, two, qtbot):
    a, b = two
    win.cycle_dataset(1)
    assert win.datacube is a
    win.cycle_dataset(-1)
    assert win.datacube is b
    win.cycle_action.trigger()  # Ctrl+Tab
    assert win.datacube is a


def test_opening_an_open_file_switches_to_it(win, qtbot, tmp_path):
    p = tmp_path / "cube.npy"
    np.save(p, np.zeros((4, 5, 8, 6), np.float32))
    q = tmp_path / "other.npy"
    np.save(q, np.ones((3, 3, 8, 6), np.float32))
    for path in (p, q):
        win.open_path(str(path))
        qtbot.waitUntil(lambda path=path: win.datacube is not None
                        and win.datacube.name == path.name, timeout=10000)
        settle(qtbot, win)
    win.open_path(str(p))
    qtbot.waitUntil(lambda: win.datacube.name == "cube.npy", timeout=10000)
    wait_all(10000)
    assert len(win.open_datasets) == 2


def test_several_opens_all_come_in(win, qtbot, tmp_path):
    paths = []
    for i in range(3):
        p = tmp_path / f"c{i}.npy"
        np.save(p, np.full((3, 4, 8, 6), i, np.float32))
        paths.append(p)
    win.open_paths([str(p) for p in paths])
    qtbot.waitUntil(lambda: len(win.open_datasets) == 3, timeout=10000)
    settle(qtbot, win)
    assert win.datacube.name == "c2.npy"  # the last asked for is on screen
    assert sorted(d.datacube.name for d in win.open_datasets) == ["c0.npy", "c1.npy",
                                                                  "c2.npy"]


def test_generic_empad_names_are_labelled_with_their_folder(win, qtbot, tmp_path):
    from ptydy.gui.viewer import OpenDataset

    for folder in ("mos2", "pso"):
        dc = cube(3, name="scan_x7_y6.raw")
        dc.source = tmp_path / folder / "scan_x7_y6.raw"
        win.set_datacube(dc)
    assert [d.label for d in win.open_datasets] == ["mos2/scan_x7_y6.raw",
                                                    "pso/scan_x7_y6.raw"]
    assert OpenDataset(cube(4, name="x.npy")).label == "x.npy"


def test_window_title_and_status_follow_the_dataset(win, two):
    a, b = two
    from ptydy.gui.dataset_info import summary

    win.switch_to(win.open_datasets[0])
    assert a.name in win.window().windowTitle()
    assert win.ribbon.status.text() == summary(a)
    win.switch_to(win.open_datasets[1])
    assert b.name in win.window().windowTitle()
    assert win.ribbon.status.text() == summary(b)


def test_calibration_change_on_one_dataset_only(win, two):
    a, b = two
    b.calibration.set_R_pixel_size(2.0)
    b.calibration.set_R_pixel_units("Å")
    win.set_calibration_changed()
    assert win.virtual_pane.pixel_size == 2.0
    win.switch_to(win.open_datasets[0])
    assert win.virtual_pane.pixel_size == a.calibration.get_R_pixel_size()


def test_keyboard_moves_only_the_dataset_on_screen(win, two, qtbot):
    win.switch_to(win.open_datasets[0])
    before = win.open_datasets[1].view["scan"]
    win.nudge_scan(1, 0)
    settle(qtbot, win)
    assert win.open_datasets[1].view["scan"] == before


# ---------------------------------------------------------------------- tabs
def test_tabs_mirror_the_open_datasets(win, two):
    a, b = two
    tabs = win.tabs.tabs
    assert win.tabs.isVisible() and tabs.count() == 2
    assert tabs.currentIndex() == 1
    assert "scan 24 × 28" in tabs.tabToolTip(0)  # the path and the summary
    tabs.setCurrentIndex(0)  # the user clicks the first tab
    assert win.datacube is a
    win.cycle_dataset(1)
    assert tabs.currentIndex() == 1


def test_tabs_close_and_move(win, two):
    a, b = two
    win.tabs.tabs.tabCloseRequested.emit(0)
    assert [d.datacube for d in win.open_datasets] == [b] and win.tabs.tabs.count() == 1
    win.set_datacube(cube(5))
    win.tabs.tabs.moveTab(1, 0)
    assert win.open_datasets[1].datacube is b  # the order follows the tabs
    win.close_all()
    assert win.tabs.isHidden() and win.tabs.tabs.count() == 0


def test_tab_texts_tell_the_datasets_apart(win, tmp_path):
    for folder in ("mos2", "pso"):
        dc = cube(3, name="scan_x7_y6.raw")
        dc.source = tmp_path / folder / "scan_x7_y6.raw"
        win.set_datacube(dc)
    texts = [win.tabs.tabs.tabText(i) for i in range(2)]
    assert texts == ["mos2", "pso"]  # what differs; the tooltip has the whole path


def test_plus_button_opens_the_open_menu(win):
    menu = win.tabs.add_button.menu()
    assert menu is win.open_menu
    assert {a.text() for a in menu.actions()} >= {"Open…", "Open with flexible loader"}


# ---------------------------------------------------------------------- files panel
def test_files_chip_hidden_by_default_and_remembered(win, two):
    group = win.ribbon.groups["view"]
    assert win.files_action in [b.defaultAction() for b in group.findChildren(
        type(win.close_button))]
    assert not win.files_action.isChecked() and win.files.isHidden()
    win.files_action.setChecked(True)
    assert win.files.isVisible()
    assert win.settings.value("viewer/files_panel", False, type=bool)
    win.files.collapse_button.click()
    assert not win.files_action.isChecked() and win.files.isHidden()


def test_files_panel_on_the_empty_page(win):
    win.files_action.setChecked(True)
    assert win.files.isVisible() and win.stack.currentWidget() is win.empty
    assert win.files.cards == [] and win.files.open_title.text().endswith("0")


def test_a_card_per_dataset(win, two, qtbot):
    a, b = two
    win.files_action.setChecked(True)
    cards = win.files.cards
    assert [c.entry.datacube for c in cards] == [a, b]
    assert cards[1].current and not cards[0].current
    assert "24×28" in cards[0].caption.text() and "RAM" in cards[0].caption.text()
    # the thumbnail follows the virtual image a moment later
    qtbot.waitUntil(lambda: not cards[1].thumb.pixmap().isNull(), timeout=5000)
    cards[0].clicked.emit()
    assert win.datacube is a and win.files.cards[0].current
    qtbot.waitUntil(lambda: not win.files.cards[0].thumb.pixmap().isNull(), timeout=5000)
    win.files.cards[1].close_clicked.emit()
    assert [d.datacube for d in win.open_datasets] == [a]
    assert len(win.files.cards) == 1


def test_folder_browser_lists_datasets_and_opens_them(win, qtbot, tmp_path):
    folder = tmp_path / "session"
    (folder / "scan2").mkdir(parents=True)
    np.save(folder / "a.npy", np.zeros((3, 4, 8, 6), np.float32))
    np.save(folder / "scan2" / "b.npy", np.ones((3, 4, 8, 6), np.float32))
    (folder / "notes.txt").write_text("not a dataset")
    win.open_path(str(folder / "a.npy"))
    qtbot.waitUntil(lambda: win.datacube is not None, timeout=10000)
    win.files_action.setChecked(True)
    browser = win.files.browser
    assert browser.root() == folder  # the folder of the dataset on screen
    qtbot.waitUntil(lambda: browser.names() == ["scan2", "a.npy"], timeout=5000)
    assert browser.is_open(folder / "a.npy")  # open datasets are marked (bold)
    browser.open_file(folder / "scan2" / "b.npy")  # double-click
    qtbot.waitUntil(lambda: len(win.open_datasets) == 2, timeout=10000)
    assert win.datacube.name == "b.npy"
    assert browser.root() == folder  # it stays where the user browsed
    browser.go_up()
    assert browser.root() == tmp_path


# ---------------------------------------------------------------------- memory
@pytest.mark.parametrize("files_panel", ["shown then hidden", "never shown"])
def test_closing_frees_the_dataset(win, qtbot, files_panel):
    """Nothing keeps a closed dataset: not the viewer, not a finished worker's callback,
    not a card of the files panel (hidden when the datasets are closed)."""
    import gc
    import weakref

    win.files_action.setChecked(files_panel == "shown then hidden")
    win.set_datacube(cube(7))
    win.set_detector_shape(DetectorShape.ANNULUS)  # a worker whose callback holds it
    settle(qtbot, win)
    win.set_datacube(cube(8))
    settle(qtbot, win)
    refs = [weakref.ref(d.datacube) for d in win.open_datasets]
    win.files_action.setChecked(False)
    win.close_dataset(win.open_datasets[0])  # one in the background
    win.close_all()
    settle(qtbot, win)
    qtbot.wait(10)  # deleteLater of the finished workers' signals
    gc.collect()
    assert [r() for r in refs] == [None, None]


def test_finished_worker_drops_its_callbacks(qtbot):
    import gc
    import weakref

    from ptydy.gui.workers import run_async

    class Big:
        pass

    big, got = Big(), []
    ref = weakref.ref(big)
    run_async(lambda b: 1, big, on_done=lambda v, b=big: got.append(v))
    del big
    qtbot.waitUntil(lambda: got == [1], timeout=5000)
    qtbot.wait(10)
    gc.collect()
    assert ref() is None


def test_dropping_several_datasets_opens_them_all(shell, qtbot, tmp_path):  # noqa: F811
    paths = []
    for i in range(2):
        p = tmp_path / f"d{i}.npy"
        np.save(p, np.full((3, 4, 8, 6), i, np.float32))
        paths.append(str(p))
    shell.open_paths(paths)  # what a drop of both files does
    qtbot.waitUntil(lambda: len(shell.viewer.open_datasets) == 2, timeout=10000)
    assert shell.current_app is shell.viewer


def test_ctrl_tab_key_switches_datasets(shell, qtbot):  # noqa: F811
    from PySide6 import QtCore

    win = shell.viewer
    a, b = disk_datacube()[0], cube(1)
    win.set_datacube(a)
    win.set_datacube(b)
    settle(qtbot, win)
    shell.activateWindow()
    win.virtual_pane.view.setFocus()
    qtbot.keyClick(win.virtual_pane.view, QtCore.Qt.Key.Key_Tab,
                   QtCore.Qt.KeyboardModifier.ControlModifier)
    assert win.datacube is a
    qtbot.keyClick(win.virtual_pane.view, QtCore.Qt.Key.Key_Backtab,
                   QtCore.Qt.KeyboardModifier.ControlModifier
                   | QtCore.Qt.KeyboardModifier.ShiftModifier)
    assert win.datacube is b


def test_mean_patterns_kept_per_dataset(win, two, qtbot):
    """Patterns ▸ Mean on one dataset's scan rectangle comes back with that dataset."""
    from ptydy.core.detectors import DetectorMode, DetectorShape

    a, _ = two
    win.switch_to(win.open_datasets[0])
    settle(qtbot, win)
    win.set_scan_shape(DetectorShape.RECTANGLE)
    win.set_scan_mode(DetectorMode.MEAN)
    settle(qtbot, win)
    shown = win.diffraction_pane.raw.copy()
    win.switch_to(win.open_datasets[1])
    settle(qtbot, win)
    win.switch_to(win.open_datasets[0])
    settle(qtbot, win)
    assert win.scan_selector.mode is DetectorMode.MEAN
    assert win.scan_mode_buttons.current() is DetectorMode.MEAN
    np.testing.assert_allclose(win.diffraction_pane.raw, shown)
    info = win.get_virtual_image_detector()
    rs, cs = det.clip_rectangle(info.geometry, a.data.shape[:2])
    np.testing.assert_allclose(shown, a.data[rs, cs].astype(np.float64).mean(axis=(0, 1)))
