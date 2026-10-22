"""Check a release before it is built and uploaded (run by publish_pypi.yml).

    python tools/check_release.py [--tag vX.Y.Z] [--pypi]

- ``--tag``: the release tag must be ``v`` + ``__version__`` (a release ``v0.2.0`` from a
  commit that still says ``0.1.1`` would upload the old number).
- ``--pypi``: the version must not be on PyPI yet (PyPI refuses a re-upload, after the
  build; this says so first, with the reason).
- always: the README's status line names ``__version__`` (it said 0.3.0 in 0.4.0).

Reads ``__version__`` from ``src/ptydy/__init__.py`` without importing the package (the
workflow does not install it). Exits 1 with a message on a problem.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

INIT = Path(__file__).resolve().parents[1] / "src" / "ptydy" / "__init__.py"
README = INIT.parents[2] / "README.md"
PACKAGE = "ptydy"


def package_version(init: Path = INIT) -> str:
    m = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', init.read_text(), re.M)
    if m is None:
        raise ValueError(f"no __version__ in {init}")
    return m.group(1)


def tag_problem(tag: str, version: str) -> str | None:
    """None if ``tag`` names ``version`` (with or without the ``v``), else why not."""
    if tag.removeprefix("v") == version:
        return None
    return (f"the release tag {tag} does not match __version__ = {version!r} in "
            f"src/ptydy/__init__.py: bump the version (or tag v{version})")


def readme_problem(version: str, readme: Path = README) -> str | None:
    """None if the README's ``**Status: ... (X.Y.Z).**`` line names ``version`` (or there
    is none), else why not."""
    m = re.search(r"\*\*Status:[^*]*\((\d+\.\d+\.\d+[^)]*)\)", readme.read_text())
    if m is None or m.group(1) == version:
        return None
    return (f"README.md says {m.group(1)} in its status line, __version__ is {version}: "
            "update the README")


def on_pypi(version: str, package: str = PACKAGE) -> bool:
    url = f"https://pypi.org/pypi/{package}/{version}/json"
    try:
        with urllib.request.urlopen(url, timeout=20) as r:
            json.load(r)
            return True
    except urllib.error.HTTPError as e:
        if e.code == 404:
            return False
        raise


def main(argv=None, published=on_pypi) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", help="the release tag, e.g. v0.2.0")
    ap.add_argument("--pypi", action="store_true",
                    help="fail if this version is already on PyPI")
    args = ap.parse_args(argv)
    version = package_version()
    problems = []
    if args.tag and (p := tag_problem(args.tag, version)):
        problems.append(p)
    if p := readme_problem(version):
        problems.append(p)
    if args.pypi and published(version):
        problems.append(f"{PACKAGE} {version} is already on PyPI: bump __version__ first")
    for p in problems:
        print(f"::error::{p}")
    if not problems:
        print(f"ok: {PACKAGE} {version}" + (f", tag {args.tag}" if args.tag else ""))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
