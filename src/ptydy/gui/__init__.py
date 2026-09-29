"""ptydy's Qt front end.

Every image in ptydy is a row-major numpy array ``[row, col]`` = ``[y, x]`` drawn with row 0
at the top. pyqtgraph's default is column-major (``[x, y]``), which is why py4DGUI and the
ported plugins passed ``image.T``; setting the option here, before any view exists, keeps
all views (viewer panes, fast-acbf dashboard) in the same orientation as the arrays.
"""

import pyqtgraph as _pg

_pg.setConfigOptions(imageAxisOrder="row-major")
