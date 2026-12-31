import os
from pathlib import Path

import pytest

from ptydy.testing import disk_datacube

os.environ.setdefault("PTYDY_NO_PRELOAD", "1")  # no background torch / CUDA warm-up in tests
os.environ["PTYDY_HOME"] = os.devnull  # not the plugins of whoever runs the tests

WORKSPACE = Path(os.environ.get("PTYDY_TEST_DATA") or Path(__file__).resolve().parents[2])
"""Real test data: ``PTYDY_TEST_DATA``, else the folder holding ptydy and its sibling projects."""


@pytest.fixture(scope="session")
def disk():
    """(DataCube, ground truth) of a shifted bright-field disk."""
    return disk_datacube()


@pytest.fixture
def data_file():
    """``data_file(relative)``: a real dataset under ``WORKSPACE``, or skip the test."""

    def find(relative: str) -> Path:
        path = WORKSPACE / relative
        if not path.exists():
            pytest.skip(f"test data not found: {path}")
        return path

    return find
