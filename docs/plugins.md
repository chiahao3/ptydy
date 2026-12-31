# Write your own plugin

You can add your own tools to ptydy without changing ptydy itself.

- An **app** is an entry on the rail at the left, with its own page and ribbon.
- A **plugin** is the Python module that adds one. It can also add controls to the data viewer.

Start with one file on your own computer. When it is useful to others,
[make it a pip package](#share-it-with-pip): the code stays the same.

```{note}
This needs a ptydy newer than 0.7.2.
```

## Add an app

Save this as `~/.ptydy/ptydy_plugins/hello.py` (on Windows, `~` is `C:\Users\<you>`). Create the
folder if it is not there.

```python
from PySide6 import QtWidgets

from ptydy.gui.apps import PipelineApp


class App(PipelineApp):
    app_id = "hello"
    title = "Hello"

    def __init__(self):
        super().__init__()
        self.label = QtWidgets.QLabel("Hello from my app")
        QtWidgets.QVBoxLayout(self).addWidget(self.label)
        group = self.ribbon.add_group("hello", "Hello")
        group.add_button("Greet", lambda: self.label.setText("Nice to meet you"))
```

Restart ptydy. *Hello* is on the rail. Click it, then click **Greet** in its ribbon.

The class must be called `App`. It is a normal Qt widget, so anything you can build with PySide6
can go on the page.

## Work with the open dataset

To use the dataset in the data viewer, define `Plugin` instead of `App`. ptydy creates it with the
data viewer as `host`. Save this as `~/.ptydy/ptydy_plugins/mean_pattern.py`:

```python
class Plugin:
    plugin_id = "mean_pattern"
    display_name = "Mean pattern"

    def __init__(self, host):
        self.host = host
        group = host.add_ribbon_group("mean_pattern", "Mean pattern")
        group.add_button("Show", self.show)

    def show(self):
        if self.host.datacube is not None:
            mean = self.host.datacube.data.mean(axis=(0, 1))
            self.host.set_result_image(mean, title="Mean pattern")
```

Restart ptydy and open a dataset. The data viewer's ribbon has a *Mean pattern* group; **Show**
puts the average diffraction pattern in the result pane.

These are the parts of `host` you will use most:

| | |
|---|---|
| `datacube` | the open dataset, or `None`; `datacube.data` is `[scan_y, scan_x, det_y, det_x]` |
| `signal_datacube_changed` | another dataset was opened, or it was closed |
| `get_diffraction_detector()` | the detector drawn on the diffraction pattern |
| `set_result_image()` | show an image in the result pane |
| `set_virtual_image()` | show an image in the virtual-image pane |
| `add_ribbon_group()` | a group of buttons in the data viewer's ribbon |
| `add_app()`, `show_app()` | add an app to the rail, and switch to it |

The full list is at the top of
[plugins.py](https://github.com/chiahao3/ptydy/blob/dev/src/ptydy/gui/plugins.py). Use only what
is listed there: the rest of the data viewer can change in any release.

## Share it with pip

A pip package is the best way to give a plugin to other people: they install it with one command,
and pip also installs what it needs. For the example above, make this folder:

```text
ptydy-mean-pattern/
├── pyproject.toml
└── src/
    └── ptydy_plugins/
        └── mean_pattern/
            └── __init__.py      the code from above
```

with this `pyproject.toml`:

```toml
[build-system]
requires = ["setuptools>=61"]
build-backend = "setuptools.build_meta"

[project]
name = "ptydy-mean-pattern"
version = "0.1.0"
dependencies = ["ptydy"]
```

```{important}
Do not put an `__init__.py` in `ptydy_plugins` itself, only in your own folder inside it. All
plugin packages share `ptydy_plugins`, and an `__init__.py` there hides the others.
```

Install it in the environment that has ptydy, and restart ptydy. There is nothing to register.

```sh
pip install -e ./ptydy-mean-pattern                            # while you work on it
pip install git+https://github.com/<you>/ptydy-mean-pattern    # from GitHub
pip install ptydy-mean-pattern                                 # once it is on PyPI
```

Before you install it, remove `mean_pattern.py` from `~/.ptydy/ptydy_plugins/`. ptydy loads only one
plugin of each name.

If your plugin needs a large or optional package, name it in the class. Without that package ptydy
still starts, and the ribbon says how to install it:

```python
class Plugin:
    requires = ("torch",)
    install_hint = "pip install torch"
```

## If it does not show up

- **A plugin fails to load:** the data viewer's ribbon has a group with its name and a *Failed to
  load* button. Click it to see the error. The other plugins still load.
- **There is no such group:** check the folder and the file name, and that you installed the
  package in the environment ptydy runs in.
- **ptydy does not start any more:** start it once with the environment variable
  `PTYDY_NO_PLUGINS=1`, which skips all plugins.

```{warning}
A plugin can do anything you can do on your computer, like any Python code. Install only plugins
you trust.
```
