import os
from pathlib import Path

import pytest

from ptydy.testing import disk_datacube

os.environ.setdefault("PTYDY_NO_PRELOAD", "1")  # no background torch / CUDA warm-up in tests

WORKSPACE = Path(__file__).resolve().parents[2]
"""The folder holding ptydy and its sibling projects (real test data lives there)."""


@pytest.fixture(scope="session")
def disk():
    """(DataCube, ground truth) of a shifted bright-field disk."""
    return disk_datacube()


@pytest.fixture
def data_file():
    """``data_file(relative)``: a real dataset next to the repository, or skip the test."""

    def find(relative: str) -> Path:
        path = WORKSPACE / relative
        if not path.exists():
            pytest.skip(f"test data not found: {path}")
        return path

    return find
