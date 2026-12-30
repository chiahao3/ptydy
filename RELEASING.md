# Releasing ptydy

## How to release

1. Bump `__version__` in `src/ptydy/__init__.py` and add the version to `CHANGELOG.md`.
2. Get that commit onto `dev` (branch, PR, squash merge), fast-forward `main` to `dev`, and push `main` (PLAN.md §1, *Release routine*).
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

## Publishing the docs

Read the Docs builds the site from the `docs` branch, on every push to it. Nobody commits to that branch: it always points to a commit of `dev` or `main`, so every update is a fast-forward. Docs are edited like code, on a feature branch with a pull request into `dev` ([docs/README.md](docs/README.md)).

- **At a release**, after `main` is pushed: `git push origin main:docs`.
- **Between releases**, to publish a fix early: `git push origin dev:docs`. The site then also shows whatever else is new on `dev`.

Before the release commit, take the screenshots again if the interface changed: `QT_QPA_PLATFORM=offscreen python tools/docs_shots.py`.

## Tests on GitHub

`.github/workflows/tests.yml` runs on every push to `main` or `dev`, on pull requests, by hand (`gh workflow run tests.yml --ref dev`), and before every upload. It installs `.[test,zarr]` plus PyYAML and matplotlib on Ubuntu 24.04 with Python 3.12. That gives 183 passed and 11 skipped in a clean local environment (2026-10-19). The skipped tests need torch / fast-acbf or PtyRAD, which CI does not install; the real-data tests skip because their files are only on the lab machine. A run takes about 2–3 minutes, which counts against the free plan's 2,000 Actions minutes a month for private repositories.

- The runner is pinned to `ubuntu-24.04` so the apt packages for Qt's offscreen platform (`libegl1 libgl1 libxkbcommon0 libfontconfig1 libdbus-1-3`) keep their names. Move it when 24.04 runners are retired.
- Only Python 3.12 is tested, although `requires-python` says `>=3.10`.

## Current setup and why it differs from PtyRAD

The workflow is a copy of PtyRAD's, with two changes. Both exist only because the repository is **private** and on a **free GitHub plan**.

| Setting | PtyRAD (public) | ptydy (private, free plan) | Reason |
|---|---|---|---|
| `environment: pypi` in the job | yes | **removed** | GitHub environments in private repositories require a paid plan |
| PyPI Trusted Publisher environment name | `pypi` | **empty** | Must match the workflow; an environment name that the workflow doesn't use makes the upload fail |
| `permissions: contents: read` | not set | **added** | See the fix below |

## Fix: checkout failed with "Repository not found" (2026-09-29)

**Symptom.** The first v0.0.1 release run failed at `actions/checkout`:

```
remote: Repository not found.
fatal: repository 'https://github.com/chiahao3/ptydy/' not found
```

**Cause.** The job sets `permissions: id-token: write`, which Trusted Publishing needs. When a job lists any permission explicitly, every permission it doesn't list is set to `none`, including `contents`. Without `contents: read`, the job's token can't read the repository. A public repository can still be cloned without that permission, which is why PtyRAD's identical workflow works. In a private repository, GitHub answers "Repository not found".

**Fix.** Added `contents: read` next to `id-token: write` (commit "Grant contents read permission to the PyPI publish workflow").

**How v0.0.1 was published.** The `v0.0.1` tag points at the commit *before* the fix. Re-running the release run would use that broken workflow again, so the workflow was started manually on `main` instead (`gh workflow run publish_pypi.yml --ref main`). The only difference between the two commits is the workflow file, so the package on PyPI matches the tagged source exactly. The tag was left in place rather than moved.

**Keep this permission.** `contents: read` is harmless in a public repository, so leave it in even after going public. PtyRAD's workflow has the same gap and would fail in the same way if PtyRAD were made private.

## Returning to the normal setup

### If the repository becomes public, or the plan becomes paid

Restore the protected `pypi` environment. It lets you require approval before uploads and limit which branches or tags can publish.

1. Add the environment back to the job in `publish_pypi.yml`:

   ```yaml
   environment:
     name: pypi
     url: https://pypi.org/p/ptydy
   ```

2. On PyPI, go to *ptydy → Settings → Publishing* and change the Trusted Publisher's environment to `pypi`. Do this in the same change as step 1, because the workflow and PyPI must agree or the upload fails.
3. Optional: in *GitHub → Settings → Environments → pypi*, add required reviewers or restrict deployments to `v*` tags.

### Before making the repository public

- `PLAN.md` becomes public too, including notes on licensing and on replacing py4DGUI. Remove or edit it first if that isn't wanted.
- The PyPI project links (Homepage, Repository, Issues, Changelog) start working. They point to a private repository until then.

### Housekeeping for the workflow

Done on 2026-10-19, after the v0.2.0 run warned about Node 20:

- **Actions updated** to `actions/checkout@v7` and `actions/setup-python@v7`, which run on Node 24, so the Node 20 deprecation warning is gone. Neither release changes anything these workflows use: checkout v7 blocks fork checkouts under `pull_request_target`, and setup-python v7 removes the `pip-install` input. `pypa/gh-action-pypi-publish@release/v1` updates itself.
- **Tag and version check** (`tools/check_release.py`, tested in `tests/test_release_tools.py`) runs before every upload.
- **Tests before publishing**: the publish job `needs: [check, tests]`.
- **Runner image**: the build and publish jobs stay on `ubuntu-latest` (now Ubuntu 26), which is fine for a pure-Python build; the test job is pinned to `ubuntu-24.04` (see above).

The first `tests.yml` run on GitHub (push to `dev`, 2026-10-19, run 39334759008) passed in 2 min 15 s: ruff clean, 174 passed, 23 skipped. Every skip is expected: torch / fast-acbf or PtyRAD not installed, or real data that is only on the lab machine.
