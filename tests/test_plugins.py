"""Plugin discovery (the ``ptydy_plugins`` namespace, the older entry points) and loading."""

import importlib.metadata
import re
import sys
from pathlib import Path

import pytest

pytest.importorskip("PySide6")


def test_external_entry_point_is_discovered(monkeypatch):
    from ptydy.gui import plugins

    ep = importlib.metadata.EntryPoint(name="example", value="example_pkg:ExamplePlugin",
                                       group=plugins.ENTRY_POINT_GROUP)
    monkeypatch.setattr(importlib.metadata, "entry_points",
                        lambda group=None: [ep] if group == plugins.ENTRY_POINT_GROUP else [])
    found = plugins.discover()
    assert found["example"] == "example_pkg:ExamplePlugin"
    assert found["fast_acbf"] == plugins.BUILTIN["fast_acbf"]


def test_register_icon_for_external_plugin():
    from ptydy.gui import theme

    theme.register_icon("test_external_dot", '<circle cx="8" cy="8" r="3" fill="{c}"/>')
    svg = Path(theme.icon_path("test_external_dot", "#123456")).read_text()
    assert 'fill="#123456"' in svg


@pytest.fixture
def window(qtbot, tmp_path, monkeypatch):
    """``window({"name.py": source, ...}) -> MainWindow`` with those user plugins."""
    pytest.importorskip("pytestqt")
    from PySide6 import QtCore

    from ptydy.gui.main_window import MainWindow

    def forget():
        for name in [m for m in sys.modules if m.split(".")[0] == "ptydy_plugins"]:
            del sys.modules[name]

    monkeypatch.setenv("PTYDY_HOME", str(tmp_path))
    monkeypatch.delenv("PTYDY_NO_PLUGINS", raising=False)
    monkeypatch.setattr(sys, "path", list(sys.path))
    forget()

    def make(files):
        folder = tmp_path / "ptydy_plugins"
        folder.mkdir()
        for name, source in files.items():
            (folder / name).write_text(source)
        settings = QtCore.QSettings(str(tmp_path / "s.ini"), QtCore.QSettings.Format.IniFormat)
        w = MainWindow(settings=settings)
        qtbot.addWidget(w)
        return w

    yield make
    forget()


def guide_examples():
    guide = Path(__file__).parents[1] / "notes" / "INSTRUCTION.md"
    text = guide.read_text(encoding="utf-8").split("## Writing a plugin")[1]
    return re.findall(r"```python\n(.*?)```", text, re.S)


def test_the_user_guide_examples_work(window, disk):
    app, plugin = guide_examples()
    w = window({"hello.py": app, "mean_pattern.py": plugin})
    w.show_app("hello")
    assert w.current_app.title == "Hello"
    ids = list(w.apps)
    assert ids[0] == "viewer" and ids[-1] == w.inspector.app_id
    w.viewer.set_datacube(disk[0])
    next(p for p in w.loaded_plugins if p.plugin_id == "mean_pattern").show()
    assert w.viewer.result_source == "Plugin"


def test_the_docs_page_has_the_same_examples():
    """docs/plugins.md shows the examples that the test above runs."""
    page = (Path(__file__).parents[1] / "docs" / "plugins.md").read_text(encoding="utf-8")
    for example in guide_examples():
        assert example in page


def test_a_broken_plugin_is_named_and_the_others_load(window):
    clash = guide_examples()[0].replace('"hello"', '"inspector"')
    w = window({"a_broken.py": "1 / 0", "b_empty.py": "", "c_clash.py": clash,
                "hello.py": guide_examples()[0]})
    assert "hello" in w.apps and w.apps["inspector"] is w.inspector
    groups = w.viewer.ribbon.groups
    assert "ZeroDivisionError" in groups["unavailable:a_broken"].toolTip()
    assert "neither App nor Plugin" in groups["unavailable:b_empty"].toolTip()
    assert "used by another app" in groups["unavailable:c_clash"].toolTip()


def test_an_init_file_in_the_namespace_is_reported(window):
    w = window({"__init__.py": "", "hello.py": guide_examples()[0]})
    assert "hello" in w.apps
    assert "must not have an __init__.py" in \
        w.viewer.ribbon.groups["unavailable:ptydy_plugins"].toolTip()


def test_plugin_attributes_are_optional(window, monkeypatch, capsys):
    from PySide6 import QtWidgets

    w = window({"bare.py": "class Plugin:\n    def __init__(self, host):\n        pass\n"})
    shown = []
    monkeypatch.setattr(QtWidgets.QMessageBox, "about", lambda *a: shown.append(a[-1]))
    w.show_about()
    assert "Plugins: " in shown[0] and "bare" in shown[0]
    capsys.readouterr()
    w.close()
    assert "Traceback" not in capsys.readouterr().err


def test_a_plugin_cannot_take_the_inspectors_place(window):
    w = window({"mine.py": "from ptydy.gui.inspector import ResultInspector\n\n\n"
                           "class App(ResultInspector):\n    def __init__(self):\n"
                           "        from PySide6.QtCore import QSettings\n"
                           "        super().__init__(QSettings())\n"})
    assert w.apps["inspector"] is w.inspector
    assert "used by another app" in w.viewer.ribbon.groups["unavailable:mine"].toolTip()


def test_missing_requirement_offers_install_commands(window, monkeypatch):
    """Without scikit-image fast-acbf is not loaded; the ribbon's button shows the pip and
    conda commands as text to copy."""
    from PySide6 import QtCore, QtWidgets

    from ptydy.gui import plugins

    monkeypatch.setattr(plugins, "missing_requirements",
                        lambda cls: [m for m in getattr(cls, "requires", ()) if m == "skimage"])
    w = window({})
    w.show()
    button = w.viewer.ribbon.groups["unavailable:fast_acbf"].findChild(QtWidgets.QToolButton)
    assert button.isEnabled() and button.text().startswith("Not installed")
    button.click()
    box = w.findChild(QtWidgets.QMessageBox)
    assert box.isVisible()
    assert 'pip install "ptydy[acbf]"' in box.text() and "conda install" in box.text()
    assert box.textInteractionFlags() & QtCore.Qt.TextInteractionFlag.TextSelectableByMouse
    box.close()
