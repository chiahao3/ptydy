"""Sphinx configuration of the ptydy docs (the same tools as PtyRAD's docs)."""

import re
import sys
from html import escape
from pathlib import Path

from docutils import nodes
from sphinx.util.docutils import SphinxDirective

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

project = "ptydy"
author = "Chia-Hao Lee"
copyright = "2026, Chia-Hao Lee"
release = re.search(r'^__version__ = "([^"]+)"',
                    (ROOT / "src/ptydy/__init__.py").read_text(), re.M).group(1)
version = release

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx_copybutton",
    "sphinx_design",
]
exclude_patterns = ["_build", "README.md"]
myst_enable_extensions = ["attrs_block", "attrs_inline", "colon_fence", "deflist", "dollarmath",
                          "linkify"]
myst_heading_anchors = 3
autodoc_member_order = "bysource"
autodoc_typehints = "description"

html_theme = "sphinx_book_theme"
html_title = f"ptydy {release}"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_theme_options = {
    "repository_url": "https://github.com/chiahao3/ptydy",
    "repository_branch": "dev",  # "Edit this page" proposes changes where they are reviewed
    "path_to_docs": "docs",
    "use_repository_button": True,
    "use_edit_page_button": True,
    "use_issues_button": True,
    "show_toc_level": 2,
    "navbar_persistent": [],  # the sidebar has the search field already
}


class Clip(SphinxDirective):
    """A screen recording that plays silently in a loop, made by ``tools/docs_shots.py``::

        ```{clip} viewer/1-open
        What the clip shows, for readers who cannot see it.
        ```
    """

    required_arguments = 1
    has_content = True

    def run(self):
        name = self.arguments[0]
        for suffix in (".mp4", ".png"):
            if not (ROOT / "docs/_static/clips" / f"{name}{suffix}").is_file():
                raise self.error(f"no recording {name}{suffix} in docs/_static/clips")
        base = "../" * self.env.docname.count("/") + f"_static/clips/{name}"
        label = escape(" ".join(self.content), quote=True)
        return [nodes.raw("", f'<video class="clip" controls autoplay loop muted playsinline '
                              f'preload="metadata" poster="{base}.png" aria-label="{label}">'
                              f'<source src="{base}.mp4" type="video/mp4"></video>',
                          format="html")]


def setup(app):
    app.add_directive("clip", Clip)
