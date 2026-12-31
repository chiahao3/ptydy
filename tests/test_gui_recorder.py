"""tools/gui_recorder.py and record_gif.py: the recorder behind the GIFs (no encoder needed)."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("pytestqt")
from PySide6 import QtWidgets  # noqa: E402

TOOLS = Path(__file__).resolve().parents[1] / "tools"


@pytest.fixture
def tools(monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    import gui_recorder
    import record_gif

    yield gui_recorder, record_gif
    for name in ("gui_recorder", "record_gif"):
        sys.modules.pop(name, None)


@pytest.fixture
def window(qtbot):
    w = QtWidgets.QWidget()
    lay = QtWidgets.QVBoxLayout(w)
    w.button, w.line = QtWidgets.QPushButton("Run"), QtWidgets.QLineEdit("old")
    w.slider = QtWidgets.QSlider()
    w.slider.setOrientation(w.slider.orientation().Horizontal)
    w.slider.setRange(0, 10)
    for x in (w.button, w.line, w.slider):
        lay.addWidget(x)
    qtbot.addWidget(w)
    w.resize(300, 200)
    w.show()
    return w


def test_mouse_and_keyboard_reach_the_widgets(tools, window, tmp_path):
    rec = tools[0].Recorder(window, tmp_path, lambda: False)
    clicks = []
    window.button.clicked.connect(lambda: clicks.append(1))
    rec.click(tools[0].button(window, "Run"), 0.1)
    rec.type(window.line, "42")
    rec.slide(window.slider, 10, 4, seconds=0.1)
    assert clicks == [1]
    assert window.line.text() == "42"
    assert window.slider.value() == 4
    assert len(list(tmp_path.glob("f*.png"))) == rec.n > 0


def test_nothing_is_recorded_off_camera(tools, window, tmp_path):
    rec = tools[0].Recorder(window, tmp_path, lambda: False)
    with rec.off_camera():
        rec.click(window.button)
        rec.wait()
    assert rec.n == 0
    rec.hold(0.2)
    assert rec.n == 3


def test_a_copied_run_shows_no_folders(tools, tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "params.yaml").write_text("path: /home/someone/my data/scan.raw\nniter: 5\n")
    (run / "log.txt").write_text("output_path = '/home/someone/out/run_1' is generated\n")
    out = tools[1].copy_run(run, tmp_path / "copy")
    assert (out / "params.yaml").read_text() == "path: scan.raw\nniter: 5\n"
    assert (out / "log.txt").read_text() == "output_path = 'run_1' is generated\n"
    assert "someone" in (run / "params.yaml").read_text()  # the original is left alone
