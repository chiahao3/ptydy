"""Entry point for the ``ptydy`` desktop app."""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ptydy", description="ptydy: a PtyRAD studio. 4D-STEM browser with fast-acbf "
                                  "tcBF/acBF reconstruction, and a result inspector for "
                                  "PtyRAD outputs.")
    parser.add_argument("path", nargs="?",
                        help="4D-STEM dataset, or a PtyRAD model file / output folder (opens "
                             "in the result inspector)")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    import pyqtgraph as pg
    from PySide6 import QtWidgets

    from .main_window import MainWindow

    pg.setConfigOptions(imageAxisOrder="row-major", antialias=True)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    app.setApplicationName("ptydy")
    app.setOrganizationName("ptydy")
    win = MainWindow()
    win.show()
    if args.path:
        win.open_path(args.path)
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
