# ptydy

*A PtyRAD studio. Pronounced "tidy".*

Ptydy is a desktop program for electron ptychography: browse a 4D-STEM dataset, reconstruct
it live with fast-acbf, and inspect [PtyRAD](https://ptyrad.readthedocs.io) results, in one
window.

```{clip} viewer/4-response
The data viewer with a diffraction pattern and an iCoM image.
```

::::{grid} 1 2 2 2
:gutter: 3
:margin: 4 0 0 0

:::{grid-item-card} Install
:link: installation
:link-type: doc
All three apps in one install.
:::

:::{grid-item-card} Data viewer
:link: apps/viewer
:link-type: doc
Open a dataset, draw virtual detectors, calibrate, export.
:::

:::{grid-item-card} fast-acbf
:link: apps/acbf
:link-type: doc
tcBF and acBF reconstructions and aberrations from the open dataset.
:::

:::{grid-item-card} Result inspector
:link: apps/inspector
:link-type: doc
PtyRAD outputs, finished or still running: object, probe, positions, loss.
:::

:::{grid-item-card} Write your own plugin
:link: plugins
:link-type: doc
Add your own app or tool with one Python file, and share it with pip.
:::
::::

```{note}
Ptydy is in early development. The interface can change between releases.
```

```{toctree}
:hidden:
:caption: Get started
installation
```

```{toctree}
:hidden:
:caption: Step by step
apps/viewer
apps/acbf
apps/inspector
```

```{toctree}
:hidden:
:caption: Extend
plugins
```

```{toctree}
:hidden:
:caption: Reference
reference/guide
reference/api
reference/changelog
```
