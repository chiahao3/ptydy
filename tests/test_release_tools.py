"""tools/check_release.py: the publish workflow's guard against a tag that does not match
``__version__`` and against re-uploading a version PyPI already has."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def cr():
    spec = importlib.util.spec_from_file_location("check_release",
                                                  ROOT / "tools" / "check_release.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_reads_the_package_version(cr):
    import ptydy

    assert cr.package_version(ROOT / "src" / "ptydy" / "__init__.py") == ptydy.__version__


def test_tag_must_match_the_version(cr):
    assert cr.tag_problem("v0.2.0", "0.2.0") is None
    assert cr.tag_problem("0.2.0", "0.2.0") is None
    msg = cr.tag_problem("v0.2.1", "0.2.0")
    assert "v0.2.1" in msg and "0.2.0" in msg


def test_main_fails_on_a_mismatch_and_on_a_published_version(cr, capsys):
    version = cr.package_version(ROOT / "src" / "ptydy" / "__init__.py")
    assert cr.main(["--tag", f"v{version}"], published=lambda v: False) == 0
    assert cr.main(["--tag", "v99.0.0"], published=lambda v: False) == 1
    assert cr.main(["--tag", f"v{version}", "--pypi"], published=lambda v: True) == 1
    assert "already on PyPI" in capsys.readouterr().out
    assert cr.main([], published=lambda v: True) == 0  # no tag, no PyPI check: nothing to do


def test_readme_status_names_the_version(cr, tmp_path):
    """The README's status line said 0.3.0 in the 0.4.0 release."""
    version = cr.package_version(ROOT / "src" / "ptydy" / "__init__.py")
    assert cr.readme_problem(version, ROOT / "README.md") is None
    readme = tmp_path / "README.md"
    readme.write_text("> **Status: early development (0.3.0).** The data viewer ...\n")
    assert cr.readme_problem("0.3.0", readme) is None
    msg = cr.readme_problem("0.4.0", readme)
    assert "0.3.0" in msg and "0.4.0" in msg
    readme.write_text("# ptydy\n")  # no status line: nothing to check
    assert cr.readme_problem("0.4.0", readme) is None
