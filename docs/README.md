# Building the docs

```sh
pip install -r docs/requirements.txt
sphinx-build -W -b html docs docs/_build/html   # then open docs/_build/html/index.html
```

`-W` turns warnings into errors, as on Read the Docs.

**Screenshots** come from the real interface on simulated data, not from a person's screen.
After a change to the interface, take them again and commit the ones that differ:

```sh
QT_QPA_PLATFORM=offscreen python tools/docs_shots.py                 # all pages
QT_QPA_PLATFORM=offscreen python tools/docs_shots.py --only viewer   # one page
```

**Branches.** Docs are written in `docs/` on a feature branch and reviewed in a pull request
into `dev`, together with the code they describe. The site is built from the `docs` branch,
which nobody develops on: at a release it is moved to `main`, so the site describes
the version people install (RELEASING.md, *Publishing the docs*). Do not name a branch `docs/<something>`: Git cannot have it next
to the branch `docs`.

`reference/guide.md` and `reference/changelog.md` include `notes/INSTRUCTION.md` and
`CHANGELOG.md`; edit those files, not the pages.
