# Building the docs

```sh
pip install -r docs/requirements.txt
sphinx-build -W -b html docs docs/_build/html   # then open docs/_build/html/index.html
```

`-W` turns warnings into errors, as on Read the Docs.

**Recordings** (`_static/clips/`) are short videos of the real window, made by a script on Qt's
offscreen platform, not from a person's screen. They need
`scan_x128_y128.raw` from `Figure 4.zip` of the
[tBL-WSe₂ moiré phason dataset](https://doi.org/10.5281/zenodo.15283332), a PtyRAD
reconstruction of it with several saved iterations, figures, params and log, an ffmpeg with
libx264, and fast-acbf for its page. After a change
to the interface, record again (about 2 minutes) and commit the clips that differ:

```sh
python tools/docs_shots.py --data path/to/scan_x128_y128.raw --run path/to/ptyrad/output
python tools/docs_shots.py --data path/to/scan_x128_y128.raw --run path/to/ptyrad/output --only viewer   # one page
```

A page shows one with the `clip` directive (`conf.py`); its text is read out by screen readers.

**Branches.** Docs are written in `docs/` on a feature branch and reviewed in a pull request
into `dev`, together with the code they describe. The site is built from the `docs` branch,
which nobody develops on: at a release it is moved to `main`, so the site describes
the version people install (RELEASING.md, *Publishing the docs*). Do not name a branch `docs/<something>`: Git cannot have it next
to the branch `docs`.

`reference/guide.md` and `reference/changelog.md` include `notes/INSTRUCTION.md` and
`CHANGELOG.md`; edit those files, not the pages.
