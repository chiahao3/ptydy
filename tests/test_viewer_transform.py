"""Dataset ▸ Transform in the data viewer: the dialog, the crop boxes and sampling dots on
the panes, and applying (the result in a new tab next to the original, or in its place)."""
# ruff: noqa: F811  (the viewer fixtures are imported from test_gui)

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ["PTYDY_NO_PLUGINS"] = "1"

pytest.importorskip("pytestqt")
from PySide6 import QtWidgets  # noqa: E402

from ptydy.core.datacube import Calibration, DataCube  # noqa: E402
from ptydy.core.transform import AxisCrop, Flips, Transform  # noqa: E402
from ptydy.gui.workers import wait_all  # noqa: E402
from test_gui import settle, shell, win  # noqa: E402, F401


def cube(scan=(12, 14), detector=(20, 24), name="cube") -> DataCube:
    data = np.random.default_rng(0).random(scan + detector).astype(np.float32)
    return DataCube(data, name=name, calibration=Calibration(
        R_pixel_size=0.5, R_pixel_units="A", Q_pixel_size=0.1, Q_pixel_units="A^-1"))


@pytest.fixture
def one(win, qtbot):
    dc = cube()
    win.set_datacube(dc)
    settle(qtbot, win)
    return dc


@pytest.fixture
def dialog(win, one, qtbot):
    win.open_transform()
    d = win.transform_dialog
    assert d is not None and d.isVisible()
    return d


def finish(qtbot, win):
    for _ in range(100):
        wait_all(10000)
        qtbot.wait(5)
        if not win.transform_busy:
            break
    settle(qtbot, win)


def test_button_in_the_dataset_group_follows_the_dataset(win, qtbot):
    assert win.transform_action in win._dataset_actions
    assert not win.transform_action.isEnabled()
    win.set_datacube(cube())
    settle(qtbot, win)
    assert win.transform_action.isEnabled()


def test_dialog_starts_as_no_change_with_boxes_over_everything(win, dialog, one):
    assert dialog.transform().is_identity(one.shape)
    assert not dialog.apply_button.isEnabled()
    scan, detector = dialog.boxes["scan"], dialog.boxes["detector"]
    assert scan.region() == (0, 12, 0, 14)
    assert detector.region() == (0, 20, 0, 24)
    assert scan.roi in win.virtual_pane.vb.addedItems
    assert detector.roi in win.diffraction_pane.vb.addedItems


def test_dragging_a_box_sets_the_crop(win, dialog, one):
    box = dialog.boxes["detector"]
    box.roi.setPos((3, 2))       # x = column, y = row
    box.roi.setSize((10, 8))
    t = dialog.transform()
    assert (t.crop[2].start, t.crop[2].stop) == (2, 10)
    assert (t.crop[3].start, t.crop[3].stop) == (3, 13)
    assert dialog.rows[2].text.text() == "2:10"
    assert dialog.apply_button.isEnabled()
    assert "detector 8 × 10" in dialog.summary.text()


def test_box_snaps_and_stays_inside(win, dialog):
    box = dialog.boxes["scan"]
    box.roi.setPos((2.4, 1.6))
    box.roi.setSize((30.0, 4.2))
    r0, r1, c0, c1 = box.region()
    assert (r0, r1) == (2, 6)
    assert c0 == 2 and c1 == 14  # clipped to the scan's 14 columns


def test_typing_moves_the_box(win, dialog):
    dialog.rows[0].text.setText("2:9")
    dialog.rows[0].text.editingFinished.emit()
    assert dialog.boxes["scan"].region()[:2] == (2, 9)
    dialog.rows[1].start.setValue(4)
    assert dialog.boxes["scan"].region()[2] == 4
    assert dialog.rows[1].text.text() == "4:"


def test_bad_slice_text_is_reported_and_blocks_apply(win, dialog):
    dialog.rows[0].text.setText("9:2")
    dialog.rows[0].text.editingFinished.emit()
    assert not dialog.apply_button.isEnabled()
    assert "nothing" in dialog.summary.text()


def test_sub_sampling_shows_dots(win, dialog):
    box = dialog.boxes["detector"]
    assert box.dots.data.size == 0  # nothing to show without a step or bin
    dialog.rows[2].step.setValue(4)
    dialog.rows[3].step.setValue(3)
    assert len(box.dots.data) == 5 * 8
    x, y = box.dots.getData()
    assert sorted(set(y))[:2] == [0.5, 4.5]  # pixel centres of rows 0, 4
    dialog.rows[3].bin.setValue(2)  # 8 samples -> 4 bins of 2: a dot per bin
    assert len(box.dots.data) == 5 * 4
    x, y = box.dots.getData()
    assert sorted(set(x))[0] == pytest.approx(0.5 + 1.5)  # between columns 0 and 3


def test_flips_transpose_and_order(win, dialog, one):
    dialog.flips["detector"]["lr"].setChecked(True)
    dialog.flips["scan"]["transpose"].setChecked(True)
    dialog.set_permutation((0, 1, 3, 2))
    t = dialog.transform()
    assert t.det == Flips(lr=True) and t.scan == Flips(transpose=True)
    assert t.permutation == (0, 1, 3, 2)
    assert t.output_shape(one.shape) == (14, 12, 24, 20)


def test_a_repeated_axis_is_refused(win, dialog):
    dialog.set_permutation((0, 0, 2, 3))
    assert not dialog.apply_button.isEnabled()
    assert "order" in dialog.summary.text()


def test_reset(win, dialog, one):
    dialog.rows[0].step.setValue(2)
    dialog.flips["scan"]["ud"].setChecked(True)
    dialog.reset_button.click()
    assert dialog.transform().is_identity(one.shape)
    assert dialog.boxes["scan"].region() == (0, 12, 0, 14)


def test_keep_original_is_the_default_and_shows_the_memory(win, dialog, one):
    assert dialog.keep_button.isChecked()
    dialog.rows[2].step.setValue(2)
    assert "MB" in dialog.keep_button.text() or "kB" in dialog.keep_button.text()


def test_apply_keeping_the_original(win, dialog, one, qtbot):
    t = Transform(crop=(AxisCrop(2, 10), AxisCrop(), AxisCrop(step=2), AxisCrop(step=2)),
                  det=Flips(ud=True))
    dialog.set_transform(t)
    before = one.data.copy()
    dialog.apply_button.click()
    finish(qtbot, win)
    assert len(win.open_datasets) == 2
    orig, new = win.open_datasets
    assert orig.datacube is one
    np.testing.assert_array_equal(one.data, before)
    assert win.current is new and win.datacube is new.datacube
    np.testing.assert_array_equal(new.datacube.data, before[2:10, :, ::2, ::2][:, :, ::-1])
    assert new.datacube.calibration.get_Q_pixel_size() == pytest.approx(0.2)
    assert new.label != orig.label
    assert win.virtual_pane.raw.shape == (8, 14)
    assert win.transform_dialog is None  # closed after applying
    # the selectors start in the middle of the smaller images, not at the old centre
    g = win.get_diffraction_detector()["geometry"]
    assert abs(g["row"] - 4.5) <= 0.5 and abs(g["col"] - 5.5) <= 0.5
    g = win.get_virtual_image_detector()["geometry"]
    assert abs(g["row"] - 3.5) <= 0.5 and abs(g["col"] - 6.5) <= 0.5


def test_apply_replacing_the_original(win, dialog, one, qtbot):
    closed = []
    win.dataset_closed.connect(closed.append)
    dialog.set_transform(Transform(crop=(AxisCrop(), AxisCrop(), AxisCrop(bin=2),
                                         AxisCrop(bin=2))))
    dialog.replace_button.setChecked(True)
    dialog.apply_button.click()
    finish(qtbot, win)
    assert len(win.open_datasets) == 1
    entry = win.current
    assert entry.datacube is not one and entry.datacube.det_shape == (10, 12)
    assert closed == [one]
    assert entry.label == "cube"


def test_reopening_the_file_after_a_replace_opens_it_fresh(win, qtbot, tmp_path):
    path = tmp_path / "d.npy"
    np.save(path, cube().data)
    win.open_path(str(path))
    finish(qtbot, win)
    win.open_transform()
    win.transform_dialog.set_transform(Transform(scan=Flips(ud=True)))
    win.transform_dialog.replace_button.setChecked(True)
    win.transform_dialog.apply_button.click()
    finish(qtbot, win)
    win.open_path(str(path))
    finish(qtbot, win)
    assert len(win.open_datasets) == 2


def test_switching_datasets_closes_the_dialog_and_its_boxes(win, dialog, qtbot):
    roi = dialog.boxes["scan"].roi
    win.set_datacube(cube(name="other"))
    settle(qtbot, win)
    assert win.transform_dialog is None
    assert roi not in win.virtual_pane.vb.addedItems


def test_closing_the_dialog_removes_the_boxes(win, dialog):
    rois = [b.roi for b in dialog.boxes.values()]
    dialog.close()
    assert win.transform_dialog is None
    assert rois[0] not in win.virtual_pane.vb.addedItems
    assert rois[1] not in win.diffraction_pane.vb.addedItems


def test_no_scan_box_over_a_task_image(win, one, qtbot):
    win.set_virtual_image(np.zeros((40, 40)))
    win.open_transform()
    assert "scan" not in win.transform_dialog.boxes
    assert "detector" in win.transform_dialog.boxes


def test_too_little_memory_asks_first(win, dialog, qtbot, monkeypatch):
    import ptydy.gui.viewer as viewer_mod

    monkeypatch.setattr(viewer_mod, "available_memory", lambda: 1000)
    asked = []

    def no(*args, **kwargs):
        asked.append(args)
        return QtWidgets.QMessageBox.StandardButton.No

    monkeypatch.setattr(QtWidgets.QMessageBox, "question", no)
    dialog.set_transform(Transform(scan=Flips(ud=True)))
    dialog.apply_button.click()
    finish(qtbot, win)
    assert asked and len(win.open_datasets) == 1


def test_transform_notes_reach_the_info(win, dialog, qtbot):
    dialog.set_transform(Transform(crop=(AxisCrop(step=2), AxisCrop(), AxisCrop(),
                                         AxisCrop())))
    assert "square" in dialog.notes.text()
    dialog.apply_button.click()
    finish(qtbot, win)
    assert any("Transformed" in n for n in win.datacube.notes)


@pytest.mark.parametrize("keep", [False, True])
def test_the_original_is_freed_once_closed(win, qtbot, keep):
    """Neither the closed dialog, its boxes nor the worker keep the original alive: after
    *Replace* it is gone; after *Keep*, once its tab is closed."""
    import gc
    import weakref

    win.set_datacube(cube())
    settle(qtbot, win)
    ref = weakref.ref(win.datacube)
    win.open_transform()
    win.transform_dialog.set_transform(Transform(crop=(AxisCrop(step=2), AxisCrop(step=2),
                                                       AxisCrop(), AxisCrop())))
    (win.transform_dialog.keep_button if keep else
     win.transform_dialog.replace_button).setChecked(True)
    win.transform_dialog.apply_button.click()
    finish(qtbot, win)
    if keep:
        win.close_dataset(win.open_datasets[0])
        settle(qtbot, win)
    qtbot.wait(10)  # deleteLater of the dialog and of the finished workers' signals
    gc.collect()
    assert ref() is None
    assert len(win.open_datasets) == 1


def test_closing_destroys_the_crop_boxes(win, dialog):
    """Like the viewer's selectors: removed ROIs are deleted at once, not left to the
    garbage collector (whose late collection of an ROI can segfault)."""
    import shiboken6

    items = [i for box in dialog.boxes.values() for i in (box.roi, box.dots)]
    handles = [h for box in dialog.boxes.values() for h in box.roi.getHandles()]
    assert items and handles
    dialog.close()
    assert not any(shiboken6.isValid(i) for i in items + handles)


def test_replace_says_how_to_go_back(win, qtbot, tmp_path):
    """"Replace" promised "reopen the file" for data that no file holds (a dataset made
    in memory, an earlier transform's result)."""
    from ptydy.io import open_datacube

    win.set_datacube(cube())  # made in memory: no file
    settle(qtbot, win)
    win.open_transform()
    assert "cannot be brought back" in win.transform_dialog.replace_button.text()
    win.transform_dialog.close()
    path = tmp_path / "c.npy"
    np.save(path, cube().data)
    win.set_datacube(open_datacube(path, in_memory=True))
    settle(qtbot, win)
    win.open_transform()
    assert "reopen" in win.transform_dialog.replace_button.text()
    win.transform_dialog.close()
    win.set_datacube(open_datacube(path, in_memory=False))  # memory-mapped
    settle(qtbot, win)
    win.open_transform()
    assert "stays on disk" in win.transform_dialog.replace_button.text()
    t = Transform(crop=(AxisCrop(0, 2), AxisCrop(), AxisCrop(), AxisCrop()))
    win.apply_transform(t)
    finish(qtbot, win)  # the result is in memory, made from the file but not in it
    win.open_transform()
    assert "cannot be brought back" in win.transform_dialog.replace_button.text()
