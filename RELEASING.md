# Releasing ptydy

## How to release

1. Bump `__version__` in `src/ptydy/__init__.py` and add the version to `CHANGELOG.md`.
2. Commit and push to `main`.
3. Publish a GitHub release with a matching tag:

   ```sh
   gh release create vX.Y.Z --title "vX.Y.Z" --notes "..."
   ```

4. Publishing the release triggers `.github/workflows/publish_pypi.yml`. It runs two gates first, and uploads only if both pass:
   - **check** (`tools/check_release.py`): the release tag must equal `v` + `__version__`, and that version must not be on PyPI yet. Each failure says what to fix.
   - **tests**: the test workflow (`tests.yml`, called as a reusable workflow): ruff and pytest, CPU only, offscreen Qt.

   Then it builds the package, runs `twine check`, and uploads to PyPI through Trusted Publishing (no API token stored anywhere).

You can also start the workflow by hand from the Actions tab, or with `gh workflow run publish_pypi.yml --ref main`. It publishes whatever version is in `__init__.py` on that branch (the PyPI check still runs; there is no tag to compare).

To check a release locally before tagging: `python tools/check_release.py --tag vX.Y.Z --pypi`.

## Tests on GitHub

`.github/workflows/tests.yml` runs on every push to `main` or `dev`, on pull requests, by hand (`gh workflow run tests.yml --ref dev`), and before every upload. It installs `.[test,zarr]` plus PyYAML and matplotlib on Ubuntu 24.04 with Python 3.12. The skipped tests need torch / fast-acbf, PtyRAD or real data files, which CI does not have. A run takes about 2–3 minutes.

- The runner is pinned to `ubuntu-24.04` so the apt packages for Qt's offscreen platform (`libegl1 libgl1 libxkbcommon0 libfontconfig1 libdbus-1-3`) keep their names. Move it when 24.04 runners are retired.
- Only Python 3.12 is tested, although `requires-python` says `>=3.10`.

## Publishing setup

- PyPI uses Trusted Publishing: the publisher configured on PyPI (*ptydy → Settings → Publishing*) names this repository and `publish_pypi.yml`, with **no environment name**. It must match the workflow, or the upload fails.
- Keep `contents: read` next to `id-token: write`. A job that lists any permission sets the others to `none`, and `actions/checkout` needs to read the repository while it is private.
- Once the repository is public, a protected `pypi` environment can require approval before an upload. Add it to the publish job and set the same name on PyPI in the same change:

  ```yaml
  environment:
    name: pypi
    url: https://pypi.org/p/ptydy
  ```
