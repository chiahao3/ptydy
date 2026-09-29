# Releasing ptydy

## How to release

1. Bump `__version__` in `src/ptydy/__init__.py` and add the version to `CHANGELOG.md`.
2. Commit and push to `main`.
3. Publish a GitHub release with a matching tag:

   ```sh
   gh release create vX.Y.Z --title "vX.Y.Z" --notes "..."
   ```

4. Publishing the release triggers `.github/workflows/publish_pypi.yml`, which builds the package, runs `twine check`, and uploads to PyPI through Trusted Publishing (no API token stored anywhere).

You can also start the workflow by hand from the Actions tab, or with `gh workflow run publish_pypi.yml --ref main`. It publishes whatever version is in `__init__.py` on that branch.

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

These aren't urgent, but they will need attention:

- **Update the actions.** `actions/checkout@v4` and `actions/setup-python@v5` run on Node.js 20, which GitHub has deprecated. Each run shows a warning because GitHub forces them onto Node 24. The latest releases, as of 2026-09-29, are `checkout@v7` and `setup-python@v7`. Check their release notes before upgrading. `pypa/gh-action-pypi-publish@release/v1` updates itself.
- **Runner image.** `ubuntu-latest` moves to Ubuntu 26 starting 2026-10-19, according to a GitHub notice in the run log. That shouldn't matter for a pure-Python build, but it's worth knowing if a run fails around that date.
- **Check that the tag matches the version.** Nothing currently stops you from publishing release `v0.2.0` while `__version__` still says `0.1.0`: the upload would use the old number, and PyPI would reject it if that version already exists. A step that compares `${{ github.ref_name }}` with `__version__` for release events would catch this.
- **Run tests before publishing.** Once there's real code, add a test job (like PtyRAD's `interface_tests.yml`) and make the publish job depend on it with `needs:`.
