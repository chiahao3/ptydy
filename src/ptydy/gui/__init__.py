"""ptydy's Qt front end.

Every image in ptydy is a row-major numpy array ``[row, col]`` = ``[y, x]`` drawn with row 0
at the top. pyqtgraph's default is column-major (``[x, y]``), which is why py4DGUI and the
ported plugins passed ``image.T``; setting the option here, before any view exists, keeps
all views (viewer panes, fast-acbf dashboard) in the same orientation as the arrays.
"""

import pyqtgraph as _pg

_pg.setConfigOptions(imageAxisOrder="row-major")


def _list_matplotlib_maps_on_demand() -> None:
    """Building a histogram's right-click colour-map menu, pyqtgraph asks whether
    matplotlib has maps beyond its categories ("Others"), which imports
    ``matplotlib.pyplot``: 0.45 s of the 0.55 s window build here, seconds on a slow
    machine. Answer yes without importing, and list them when that submenu opens."""
    try:
        from pyqtgraph.widgets import ColorMapMenu as menu_module
    except ImportError:
        return
    find = getattr(menu_module, "find_mpl_leftovers", None)
    if find is None:
        return

    class Leftovers:  # what find_mpl_leftovers() returns from now on
        def __bool__(self) -> bool:
            return True

        def __iter__(self):
            return iter(find())

    menu_module.find_mpl_leftovers = Leftovers


_list_matplotlib_maps_on_demand()
