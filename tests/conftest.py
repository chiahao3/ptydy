from pathlib import Path

import pytest

from ptydy.testing import disk_datacube

WORKSPACE = Path(__file__).resolve().parents[2]
"""The folder holding ptydy and its sibling projects (real test data lives there)."""


@pytest.fixture(scope="session")
def disk():
    """(DataCube, ground truth) of a shifted bright-field disk."""
    return disk_datacube()


def data_file(relative: str) -> Path:
    """A real dataset next to the repository; skip the test when it is absent."""
    path = WORKSPACE / relative
    if not path.exists():
        pytest.skip(f"test data not found: {path}")
    return path
