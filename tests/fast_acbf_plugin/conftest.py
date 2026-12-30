"""Tests of the fast-acbf plugin, ported from py4D-browser-fast-acbf (same author)."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("torch")
pytest.importorskip("fast_acbf")
