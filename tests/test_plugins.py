"""Plugin discovery: external packages register under the ``ptydy.plugins`` entry points."""

import importlib.metadata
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
