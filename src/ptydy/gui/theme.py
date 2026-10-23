"""Visual themes: Qt palette + style sheet + pyqtgraph colours, from one set of tokens.

Shared with veelsi (same author); the EELS-specific plot tokens are unused here.

All themes share the same layout; a theme only sets colours, fonts and small styling
touches. ``THEMES`` lists them (the user picks one in View ▸ Theme, remembered in the
settings); ``install()`` applies one to the running ``QApplication`` and widgets read
plot colours from ``current()`` (and re-read them in their ``restyle()``). ``classic``
keeps the stock Qt look.
"""

from __future__ import annotations

import atexit
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

from PySide6 import QtGui, QtWidgets


@dataclass(frozen=True)
class Theme:
    name: str
    label: str = ""
    """Name shown in the View ▸ Theme menu."""
    dark: bool = False
    styled: bool = True
    """False: stock Qt look (no palette / style sheet), only the plot colours below."""

    # ---- chrome
    window: str = "#f0f0f0"
    """Main window and dock background."""
    surface: str = "#ffffff"
    """Raised panels (group boxes, section bodies, menus)."""
    base: str = "#ffffff"
    """Inputs, lists and tables."""
    alt_base: str = "#f7f7f7"
    border: str = "#d0d0d0"
    text: str = "#1e1e1e"
    muted: str = "#707070"
    accent: str = "#3574f0"
    accent_text: str = "#ffffff"
    hover: str = "#e6e6e6"
    title_bg: str = "#f0f0f0"
    """Dock title bars."""
    title_text: str = "#1e1e1e"
    title_caps: bool = True
    """Panel titles in small capitals."""
    chrome: str | None = None
    """Menu bar, rail and status bar (default: a shade of ``window``)."""
    radius: int = 4
    font_families: tuple[str, ...] = ()
    font_pt: float = 0
    """0: keep the platform default size."""
    mono_families: tuple[str, ...] = ("JetBrains Mono", "Cascadia Mono", "Consolas",
                                      "SF Mono", "Ubuntu Mono", "DejaVu Sans Mono")
    serif_families: tuple[str, ...] = ("Charter", "Georgia", "Cambria", "Bitstream Charter",
                                       "Source Serif Pro", "DejaVu Serif")
    qss_extra: str = ""
    """Appended to the generated style sheet; ``@mono`` / ``@serif`` are replaced by the
    monospace / serif family."""

    # ---- plots
    image_bg: str = "k"
    plot_bg: str = "w"
    plot_fg: str | None = None
    """Axis / label colour (``None``: pyqtgraph default)."""
    plot_grid_alpha: float = 0.2
    window_label_fill: tuple = (255, 255, 255, 190)
    bkg_label: tuple = (30, 80, 200)
    sig_label: tuple = (190, 90, 0)
    edge_selected: tuple = (200, 60, 0)
    edge_other: tuple = (110, 110, 110)
    fit_pen: str = "k"
    mean_pen: str = "#888888"
    legend_text: str | None = None
    """Spectrum / profile legend text (``None``: pyqtgraph default)."""

    def is_light_plot(self) -> bool:
        return QtGui.QColor(_pg_color(self.plot_bg)).lightness() > 128


def _pg_color(c: str) -> str:
    return {"w": "#ffffff", "k": "#000000"}.get(c, c)


_installed: Theme | None = None
_icon_dir: Path | None = None
_stock: tuple | None = None
"""``(style name, palette, font)`` of the application before the first install."""


def current() -> Theme:
    return _installed or THEMES[DEFAULT]


def get(name: str | None) -> Theme:
    """Theme called ``name`` (the default theme if unknown)."""
    return THEMES.get(name or "", THEMES[DEFAULT])


# ---------------------------------------------------------------------- icons
_SVG = {
    "check": '<path d="M3.5 8.5l3 3 6-7" fill="none" stroke="{c}" stroke-width="2" '
             'stroke-linecap="round" stroke-linejoin="round"/>',
    "partial": '<path d="M4 8h8" stroke="{c}" stroke-width="2" stroke-linecap="round"/>',
    "down": '<path d="M4 6l4 4 4-4" fill="none" stroke="{c}" stroke-width="1.6" '
            'stroke-linecap="round" stroke-linejoin="round"/>',
    "up": '<path d="M4 10l4-4 4 4" fill="none" stroke="{c}" stroke-width="1.6" '
          'stroke-linecap="round" stroke-linejoin="round"/>',
    "right": '<path d="M6 4l4 4-4 4" fill="none" stroke="{c}" stroke-width="1.6" '
             'stroke-linecap="round" stroke-linejoin="round"/>',
    "close": '<path d="M4.5 4.5l7 7M11.5 4.5l-7 7" stroke="{c}" stroke-width="1.5" '
             'stroke-linecap="round"/>',
    "float": '<rect x="3.5" y="5.5" width="7" height="7" rx="1.2" fill="none" stroke="{c}" '
             'stroke-width="1.3"/><path d="M6 3.5h5.3a1.2 1.2 0 0 1 1.2 1.2V10" fill="none" '
             'stroke="{c}" stroke-width="1.3"/>',
    # panel icons (activity rail)
    "files": '<path d="M2 4.5A1.5 1.5 0 0 1 3.5 3h3l1.5 1.5h4.5A1.5 1.5 0 0 1 14 6v5.5a1.5 '
             '1.5 0 0 1-1.5 1.5h-9A1.5 1.5 0 0 1 2 11.5z" fill="none" stroke="{c}" '
             'stroke-width="1.2" stroke-linejoin="round"/>',
    "layers": '<path d="M8 2.5l6 3-6 3-6-3z" fill="none" stroke="{c}" stroke-width="1.2" '
              'stroke-linejoin="round"/><path d="M2 8.2l6 3 6-3M2 10.8l6 3 6-3" fill="none" '
              'stroke="{c}" stroke-width="1.2" stroke-linejoin="round"/>',
    "processing": '<path d="M2.5 4h11M2.5 8h11M2.5 12h11" stroke="{c}" stroke-width="1.2" '
                  'stroke-linecap="round"/><circle cx="6" cy="4" r="1.7" fill="{c}"/>'
                  '<circle cx="10.5" cy="8" r="1.7" fill="{c}"/>'
                  '<circle cx="5" cy="12" r="1.7" fill="{c}"/>',
    "spectrum": '<path d="M1.5 13.5h13" stroke="{c}" stroke-width="1" opacity=".5"/>'
                '<path d="M2 12.5L4 12 5 3.5 6.3 9.5 8 10.5 9.5 7 11 10.8 14 11.8" '
                'fill="none" stroke="{c}" stroke-width="1.2" stroke-linejoin="round" '
                'stroke-linecap="round"/>',
    "dataset": '<rect x="2.5" y="2.5" width="11" height="11" rx="1.5" fill="none" '
               'stroke="{c}" stroke-width="1.2"/><path d="M2.5 6.2h11M2.5 9.8h11M6.2 2.5v11'
               'M9.8 2.5v11" stroke="{c}" stroke-width="1" opacity=".7"/>',
    "detector": '<circle cx="8" cy="8" r="5.5" fill="none" stroke="{c}" stroke-width="1.2"/>'
                '<circle cx="8" cy="8" r="2.4" fill="none" stroke="{c}" stroke-width="1.2"/>'
                '<circle cx="8" cy="8" r=".9" fill="{c}"/>',
    "display": '<circle cx="8" cy="8" r="5.5" fill="none" stroke="{c}" stroke-width="1.2"/>'
               '<path d="M8 2.5a5.5 5.5 0 0 1 0 11z" fill="{c}"/>',
    "calibration": '<path d="M2 11.5L11.5 2l2.5 2.5L4.5 14z" fill="none" stroke="{c}" '
                   'stroke-width="1.2" stroke-linejoin="round"/><path d="M5 8.5l1.3 1.3M7 '
                   '6.5l1.8 1.8M9 4.5l1.3 1.3" stroke="{c}" stroke-width="1.1" '
                   'stroke-linecap="round"/>',
    "acbf": '<path d="M1.5 8c2-3.2 4.2-4.8 6.5-4.8S12.5 4.8 14.5 8c-2 3.2-4.2 4.8-6.5 4.8'
            'S3.5 11.2 1.5 8z" fill="none" stroke="{c}" stroke-width="1.2"/><circle cx="8" '
            'cy="8" r="2" fill="{c}"/>',
    # media transport (the iteration bar): drawn, so every platform shows the same glyphs
    "tl_first": '<path d="M4 3.5v9" stroke="{c}" stroke-width="1.6" stroke-linecap="round"/>'
                '<path d="M12.5 3.8v8.4L6 8z" fill="{c}"/>',
    "tl_prev": '<path d="M11.5 3.8v8.4L5 8z" fill="{c}"/>',
    "tl_play": '<path d="M5 3.5v9l7.5-4.5z" fill="{c}"/>',
    "tl_pause": '<rect x="4.5" y="3.5" width="2.4" height="9" rx=".6" fill="{c}"/>'
                '<rect x="9.1" y="3.5" width="2.4" height="9" rx=".6" fill="{c}"/>',
    "tl_next": '<path d="M4.5 3.8v8.4L11 8z" fill="{c}"/>',
    "tl_last": '<path d="M12 3.5v9" stroke="{c}" stroke-width="1.6" stroke-linecap="round"/>'
               '<path d="M3.5 3.8v8.4L10 8z" fill="{c}"/>',
    "tl_loop": '<path d="M3 7.5V7a3 3 0 0 1 3-3h6M13 8.5V9a3 3 0 0 1-3 3H4" fill="none" '
               'stroke="{c}" stroke-width="1.4" stroke-linecap="round"/><path d="M10.5 2l2 2-2 2'
               'M5.5 14l-2-2 2-2" fill="none" stroke="{c}" stroke-width="1.4" '
               'stroke-linecap="round" stroke-linejoin="round"/>',
    "inspector": '<rect x="1.5" y="2.5" width="9" height="9" rx="1.3" fill="none" stroke="{c}" '
                 'stroke-width="1.1" opacity=".75"/><path d="M1.5 7h9M6 2.5v9" stroke="{c}" '
                 'stroke-width=".9" opacity=".55"/><circle cx="10" cy="10" r="3" fill="none" '
                 'stroke="{c}" stroke-width="1.3"/><path d="M12.2 12.2l2.3 2.3" stroke="{c}" '
                 'stroke-width="1.6" stroke-linecap="round"/>',
    "profile": '<path d="M3 13L12.2 3.8" stroke="{c}" stroke-width="1.2" '
               'stroke-linecap="round"/><circle cx="3" cy="13" r="1.6" fill="none" '
               'stroke="{c}" stroke-width="1.2"/><path d="M14 2l-1.2 4.2-3-3z" fill="{c}"/>',
}


def register_icon(name: str, svg: str) -> None:
    """Add an icon for :func:`icon_path` (e.g. an external plugin's rail icon).

    ``svg`` is the inside of a 16 x 16 ``<svg>``, with ``{c}`` where the colour goes.
    """
    _SVG[name] = svg


def icon_path(name: str, color: str) -> str:
    """File path of a small themed SVG icon (for ``url()`` in style sheets)."""
    global _icon_dir
    if _icon_dir is None:
        _icon_dir = Path(tempfile.mkdtemp(prefix="ptydy_icons_"))
        atexit.register(shutil.rmtree, _icon_dir, True)
    f = _icon_dir / f"{name}_{color.lstrip('#')}.svg"
    if not f.exists():
        f.write_text('<svg xmlns="http://www.w3.org/2000/svg" width="16" height="16" '
                     f'viewBox="0 0 16 16">{_SVG[name].format(c=color)}</svg>')
    return f.as_posix()


# ---------------------------------------------------------------------- style sheet
def _mix(a: str, b: str, t: float) -> str:
    """``a`` blended toward ``b`` by ``t`` (0-1)."""
    ca, cb = QtGui.QColor(a), QtGui.QColor(b)
    return QtGui.QColor(*(round(x + (y - x) * t) for x, y in
                          zip(ca.getRgb()[:3], cb.getRgb()[:3], strict=True))).name()


def build_qss(t: Theme) -> str:
    r, r2 = t.radius, max(t.radius - 2, 0)
    chrome = t.chrome or _mix(t.window, "#000000", 0.25 if t.dark else 0.03)
    chip_text = _mix(t.accent, "#ffffff" if t.dark else "#000000", 0.3)
    disabled = _mix(t.muted, t.window, 0.35)
    accent_hover = _mix(t.accent, "#ffffff" if t.dark else "#000000", 0.12)
    sel_bg = _mix(t.base, t.accent, 0.22)
    ico = {n: icon_path(n, t.muted) for n in ("down", "up", "right", "close", "float")}
    ico_hi = {n: icon_path(n, t.text) for n in ("down", "up", "right", "close", "float")}
    check = icon_path("check", t.accent_text)
    partial = icon_path("partial", t.accent_text)
    return f"""
QWidget {{ color: {t.text}; }}
QMainWindow, QDialog {{ background: {t.window}; }}
QMainWindow::separator {{ background: {t.window}; width: 5px; height: 5px; }}
QMainWindow::separator:hover {{ background: {t.accent}; }}
QToolTip {{ background: {t.surface}; color: {t.text}; border: 1px solid {t.border};
    border-radius: {r}px; padding: 5px 7px; }}
QLabel:disabled, QCheckBox:disabled {{ color: {disabled}; }}

/* ---- docks */
QDockWidget {{ titlebar-close-icon: url({ico['close']});
    titlebar-normal-icon: url({ico['float']}); }}
QDockWidget::title {{ background: {t.title_bg}; color: {t.title_text};
    padding: 6px 8px; text-align: left; }}
QDockWidget::close-button, QDockWidget::float-button {{ border: none; background: transparent;
    padding: 1px; icon-size: 14px; }}
QDockWidget::close-button:hover, QDockWidget::float-button:hover {{
    background: {t.hover}; border-radius: {r2}px; }}
QWidget#dockTitle {{ background: {t.title_bg}; }}
QLabel#dockTitleLabel {{ color: {t.title_text}; }}
QToolButton#dockTitleButton {{ padding: 2px; }}
QWidget#imageToolbar {{ background: {t.window}; }}
QLabel#hint {{ color: {disabled}; }}
QLabel#emptyState {{ color: {t.muted}; background: transparent; }}

/* ---- menus */
QMenuBar {{ background: {t.window}; padding: 2px 4px; }}
QMenuBar::item {{ padding: 4px 9px; border-radius: {r}px; background: transparent; }}
QMenuBar::item:selected, QMenuBar::item:pressed {{ background: {t.hover}; }}
QMenu {{ background: {t.surface}; border: 1px solid {t.border}; border-radius: {r + 2}px;
    padding: 5px; }}
QMenu::item {{ padding: 5px 26px 5px 10px; border-radius: {r}px; }}
QMenu::item:selected {{ background: {t.accent}; color: {t.accent_text}; }}
QMenu::item:disabled {{ color: {disabled}; background: transparent; }}
QMenu::separator {{ height: 1px; background: {t.border}; margin: 5px 6px; }}
QMenu::icon {{ padding-left: 8px; }}
QMenu::right-arrow {{ image: url({ico['right']}); width: 12px; height: 12px; }}

/* ---- buttons */
QPushButton {{ background: {t.surface}; border: 1px solid {t.border}; border-radius: {r}px;
    padding: 4px 8px; min-height: 16px; }}
QPushButton:hover {{ background: {t.hover}; border-color: {_mix(t.border, t.text, 0.25)}; }}
QPushButton:pressed {{ background: {_mix(t.hover, t.text, 0.08)}; }}
QPushButton:disabled {{ color: {disabled}; background: {t.window}; border-color: {t.border}; }}
QPushButton[primary="true"] {{ background: {t.accent}; color: {t.accent_text};
    border-color: {t.accent}; font-weight: 600; }}
QPushButton[primary="true"]:hover {{ background: {accent_hover}; border-color: {accent_hover}; }}
QPushButton[primary="true"]:disabled {{ background: {_mix(t.accent, t.window, 0.6)};
    border-color: transparent; color: {_mix(t.accent_text, t.window, 0.35)}; }}
QToolButton {{ border: 1px solid transparent; border-radius: {r}px; padding: 3px 6px;
    background: transparent; }}
QToolButton:hover {{ background: {t.hover}; }}
QToolButton:pressed, QToolButton:checked {{ background: {_mix(t.hover, t.accent, 0.25)}; }}

/* ---- inputs */
QLineEdit, QAbstractSpinBox, QComboBox {{ background: {t.base}; border: 1px solid {t.border};
    border-radius: {r}px; padding: 3px 5px; min-height: 18px;
    selection-background-color: {t.accent}; selection-color: {t.accent_text}; }}
QLineEdit:hover, QAbstractSpinBox:hover, QComboBox:hover {{
    border-color: {_mix(t.border, t.text, 0.3)}; }}
QLineEdit:focus, QAbstractSpinBox:focus, QComboBox:focus, QComboBox:on {{
    border-color: {t.accent}; }}
QLineEdit:disabled, QAbstractSpinBox:disabled, QComboBox:disabled {{ color: {disabled};
    background: {t.window}; }}
QComboBox {{ padding-right: 22px; }}
QComboBox::drop-down {{ border: none; width: 20px; subcontrol-origin: padding;
    subcontrol-position: center right; }}
QComboBox::down-arrow {{ image: url({ico['down']}); width: 12px; height: 12px; }}
QComboBox::down-arrow:hover {{ image: url({ico_hi['down']}); }}
QComboBox QAbstractItemView {{ background: {t.surface}; border: 1px solid {t.border};
    padding: 4px; outline: 0; selection-background-color: {t.accent};
    selection-color: {t.accent_text}; }}
QAbstractSpinBox {{ padding-right: 15px; }}
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button {{ border: none; width: 14px;
    background: transparent; subcontrol-origin: border; }}
QAbstractSpinBox::up-button {{ subcontrol-position: top right; margin: 2px 2px 0 0; }}
QAbstractSpinBox::down-button {{ subcontrol-position: bottom right; margin: 0 2px 2px 0; }}
QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover {{
    background: {t.hover}; border-radius: {r2}px; }}
QAbstractSpinBox::up-arrow {{ image: url({ico['up']}); width: 10px; height: 10px; }}
QAbstractSpinBox::down-arrow {{ image: url({ico['down']}); width: 10px; height: 10px; }}
QAbstractSpinBox::up-arrow:disabled, QAbstractSpinBox::down-arrow:disabled {{ image: none; }}

QCheckBox {{ spacing: 7px; }}
QCheckBox::indicator, QTreeView::indicator {{ width: 14px;
    height: 14px; border: 1px solid {_mix(t.border, t.text, 0.25)}; border-radius: {r2 + 1}px;
    background: {t.base}; }}
QCheckBox::indicator:hover {{ border-color: {t.accent}; }}
QCheckBox::indicator:checked, QTreeView::indicator:checked {{ background: {t.accent};
    border-color: {t.accent}; image: url({check}); }}
/* layer table: the check sits on the layer's colour swatch; keep the colour visible */
QTableView::indicator {{ width: 14px; height: 14px; border: 1.5px solid rgba(255,255,255,200);
    border-radius: {r2 + 1}px; background: rgba(0,0,0,70); }}
QTableView::indicator:checked {{ image: url({icon_path("check", "#ffffff")});
    background: rgba(0,0,0,110); }}
QCheckBox::indicator:indeterminate {{ background: {t.accent}; border-color: {t.accent};
    image: url({partial}); }}
QCheckBox::indicator:disabled {{ background: {t.window}; border-color: {t.border}; }}
QCheckBox::indicator:checked:disabled {{ background: {_mix(t.accent, t.window, 0.6)}; }}

QSlider::groove:horizontal {{ height: 4px; background: {t.border}; border-radius: 2px; }}
QSlider::sub-page:horizontal {{ background: {t.accent}; border-radius: 2px; }}
QSlider::handle:horizontal {{ width: 14px; height: 14px; margin: -5px 0;
    border-radius: 7px; background: {t.surface if t.dark else "#ffffff"};
    border: 2px solid {t.accent}; }}
QSlider::handle:horizontal:hover {{ background: {t.accent}; }}
QSlider::sub-page:horizontal:disabled {{ background: {disabled}; }}
QSlider::handle:horizontal:disabled {{ border-color: {disabled}; }}

/* ---- views */
QAbstractItemView {{ background: {t.base}; alternate-background-color: {t.alt_base};
    border: 1px solid {t.border}; border-radius: {r}px; outline: 0;
    selection-background-color: {sel_bg}; selection-color: {t.text}; }}
QTreeView::item, QListView::item {{ padding: 3px 2px; border-radius: {r2}px; }}
QTreeView::item:hover {{ background: {t.hover}; }}
QTreeView::item:selected {{ background: {sel_bg}; color: {t.text}; }}
QTreeView::branch:has-children:closed {{ image: url({ico['right']}); }}
QTreeView::branch:has-children:open {{ image: url({ico['down']}); }}
QTableView {{ gridline-color: {t.border}; }}
QHeaderView {{ background: transparent; border: none; }}
QHeaderView::section {{ background: {t.window}; color: {t.muted}; border: none;
    border-bottom: 1px solid {t.border}; padding: 4px 6px; font-weight: 600; }}
QTableCornerButton::section {{ background: {t.window}; border: none; }}

QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
QScrollBar::handle {{ background: {_mix(t.border, t.text, 0.15)}; border-radius: 3px;
    margin: 2px; min-height: 24px; min-width: 24px; }}
QScrollBar::handle:hover {{ background: {t.muted}; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QScrollBar::add-page, QScrollBar::sub-page {{ background: transparent; }}
QScrollArea {{ border: none; background: transparent; }}
QScrollArea > QWidget > QWidget {{ background: transparent; }}

QFrame#layerDetails {{ background: {t.surface}; border: 1px solid {t.border};
    border-radius: {r + 2}px; }}
QGroupBox {{ background: {t.surface}; border: 1px solid {t.border}; border-radius: {r + 2}px;
    margin-top: 18px; padding: 8px 6px 6px 6px; }}
QGroupBox::title {{ subcontrol-origin: margin; left: 4px; top: 0px; color: {t.muted};
    font-weight: 600; }}

/* collapsible processing sections */
QToolButton#sectionHeader {{ font-weight: 600; padding: 6px 4px; text-align: left;
    border-radius: {r}px; }}
QToolButton#sectionHeader:checked {{ background: transparent; }}
QToolButton#sectionHeader:hover {{ background: {t.hover}; }}
QFrame#sectionBody {{ background: {t.surface}; border: 1px solid {t.border};
    border-radius: {r + 2}px; }}

QTabBar {{ qproperty-drawBase: 0; }}
QTabBar::tab {{ background: transparent; color: {t.muted}; padding: 6px 16px;
    border: none; border-bottom: 2px solid transparent; font-weight: 600; }}
QTabBar::tab:selected {{ color: {t.accent}; border-bottom: 2px solid {t.accent}; }}
QTabBar::tab:hover:!selected {{ color: {t.text}; background: {t.hover}; }}

/* window chrome */
QMainWindow, QMainWindow::separator, QMenuBar {{ background: {chrome}; }}
QMainWindow::separator:hover {{ background: {t.accent}; }}
QDockWidget > QWidget {{ background: {t.window}; }}
QWidget#dockTitle {{ border-bottom: 1px solid {chrome}; }}

/* activity rail */
QToolBar#rail {{ background: {chrome}; border: none; border-right: 1px solid {t.border};
    padding: 6px 5px; spacing: 6px; }}
QToolBar#rail QToolButton {{ padding: 7px; border-radius: 7px; border: none; }}
QToolBar#rail QToolButton:hover {{ background: {t.hover}; }}
QToolBar#rail QToolButton:checked {{ background: {_mix(chrome, t.accent, 0.16)}; }}

/* image toolbar: segmented view switch and toggle chips */
QWidget#imageToolbar {{ background: {t.window}; border-bottom: 1px solid {chrome}; }}
QWidget#imageToolbar QCheckBox, QCheckBox#chip {{ padding: 3px 10px; border-radius: 11px;
    border: 1px solid {t.border}; color: {t.muted}; }}
QWidget#imageToolbar QCheckBox:hover, QCheckBox#chip:hover {{
    border-color: {_mix(t.border, t.text, 0.3)}; color: {t.text}; }}
QWidget#imageToolbar QCheckBox:checked, QCheckBox#chip:checked {{
    background: {_mix(t.window, t.accent, 0.18)};
    border-color: {_mix(t.window, t.accent, 0.5)}; color: {chip_text}; }}
QWidget#imageToolbar QCheckBox::indicator, QCheckBox#chip::indicator {{ width: 0;
    height: 0; border: none; image: none; background: transparent; }}
QToolButton#segment {{ border: 1px solid {t.border}; border-radius: 0; padding: 4px 9px;
    color: {t.muted}; background: {t.base}; }}
QToolButton#segment[compact="true"] {{ padding: 3px 6px; }}
QToolButton#segment[first="true"] {{ border-top-left-radius: 6px;
    border-bottom-left-radius: 6px; }}
QToolButton#segment[last="true"] {{ border-top-right-radius: 6px;
    border-bottom-right-radius: 6px; border-left: none; }}
QToolButton#segment:hover {{ color: {t.text}; }}
QToolButton#segment:checked {{ background: {t.accent}; border-color: {t.accent};
    color: {t.accent_text}; font-weight: 600; }}

/* ribbon (the active app's tool strip under the main menu) */
QWidget#ribbon {{ background: {t.window}; border-bottom: 1px solid {t.border}; }}
QLabel#ribbonCaption {{ color: {disabled}; font-size: 8pt; font-weight: 600;
    letter-spacing: 1px; }}
QFrame#ribbonRule {{ background: {t.border}; margin: 3px 0; border: none; }}
QLabel#ribbonStatus {{ color: {t.muted}; }}
QToolButton#ribbonButton {{ padding: 3px 8px; }}
QToolButton:disabled {{ color: {disabled}; }}
QToolButton::menu-button {{ border: none; border-left: 1px solid transparent; width: 14px;
    border-top-right-radius: {r}px; border-bottom-right-radius: {r}px; }}
QToolButton::menu-button:hover {{ background: {t.hover}; border-left-color: {t.border}; }}
QToolButton::menu-arrow, QToolButton::menu-indicator {{ image: url({ico['down']});
    width: 10px; height: 10px; }}
QToolButton::menu-indicator {{ subcontrol-position: right center; right: 3px; }}
QToolButton[popupMode="2"] {{ padding-right: 16px; }}
QToolButton#chipButton, QToolButton#paneTool {{ padding: 2px 9px; border-radius: 10px;
    border: 1px solid {t.border}; color: {t.muted}; }}
QToolButton#chipButton:hover, QToolButton#paneTool:hover {{
    border-color: {_mix(t.border, t.text, 0.3)}; color: {t.text}; }}
QToolButton#chipButton:checked {{ background: {_mix(t.window, t.accent, 0.18)};
    border-color: {_mix(t.window, t.accent, 0.5)}; color: {chip_text}; }}
QToolButton#chipButton[popupMode="1"] {{ padding-right: 16px; }}

/* image panes of the data viewer */
QWidget#paneHeader {{ background: {t.window}; }}
QLabel#paneTitle {{ font-weight: 600; }}
QLabel#paneInfo, QLabel#paneLabel {{ color: {t.muted}; }}
QWidget#paneFooter {{ background: {t.window}; border-top: 1px solid {chrome}; }}
QLabel#paneStats {{ font-family: "{_pick_family(t.mono_families) or 'monospace'}"; }}
QLabel#paneReadout {{ color: {t.accent};
    font-family: "{_pick_family(t.mono_families) or 'monospace'}"; }}
QWidget#paneFooter QComboBox {{ padding: 1px 4px; padding-right: 20px; min-height: 16px; }}
QWidget#paneFooter QToolButton#segment {{ padding: 2px 9px; }}
QToolButton#segment[first="false"] {{ border-left: none; }}

/* empty page of the data viewer */
QWidget#emptyState {{ background: {t.window}; }}
QLabel#emptyTitle {{ color: {t.text}; font-size: 15pt; }}
QLabel#emptyHint {{ color: {t.muted}; }}
QToolButton#recentLink {{ color: {t.accent}; padding: 2px 6px; }}
QLabel#sectionTitle {{ color: {t.muted}; font-weight: 600; margin-top: 6px; }}

QStatusBar {{ background: {chrome}; color: {t.muted}; border-top: 1px solid {t.border}; }}
QStatusBar::item {{ border: none; }}
QProgressBar {{ background: {t.base}; border: 1px solid {t.border}; border-radius: {r}px;
    text-align: center; height: 14px; color: {t.text}; }}
QProgressBar::chunk {{ background: {t.accent}; border-radius: {r2}px; }}
QSplitter::handle {{ background: {t.border}; }}
QSplitter#centerSplit::handle {{ background: {chrome}; height: 5px; }}
QSplitter#centerSplit::handle:hover {{ background: {t.accent}; }}
QTabWidget#analysisTabs::pane {{ border: none; border-top: 1px solid {chrome}; }}
QTabWidget#analysisTabs > QTabBar {{ background: {t.window}; }}
QToolButton#drawerToggle {{ border: 1px solid {t.border}; border-radius: 11px;
    padding: 3px 10px; color: {t.muted}; }}
QToolButton#drawerToggle:hover {{ color: {t.text}; border-color: {_mix(t.border, t.text, 0.3)}; }}
QToolButton#drawerToggle:checked {{ background: {_mix(t.window, t.accent, 0.18)};
    border-color: {_mix(t.window, t.accent, 0.5)}; color: {chip_text}; }}

/* result inspector */
QWidget#runHeader, QWidget#timeline {{ background: {chrome}; }}
QWidget#runHeader {{ border-bottom: 1px solid {t.border}; }}
QWidget#timeline {{ border-top: 1px solid {t.border}; }}
QLabel#runTitle {{ font-size: 12pt; font-weight: 600; }}
QWidget#runTabStrip {{ background: {t.window}; border-bottom: 1px solid {t.border}; }}
QTabBar#runTabs::tab {{ background: transparent; color: {t.muted}; margin: 4px 1px 0 0;
    padding: 5px 6px 5px 10px; border: 1px solid transparent; border-bottom: none;
    border-top-left-radius: {r}px; border-top-right-radius: {r}px; min-width: 40px; }}
QTabBar#runTabs::tab:selected {{ background: {chrome}; color: {t.text}; font-weight: 600;
    border-color: {t.border}; border-top: 2px solid {t.accent}; }}
QTabBar#runTabs::tab:hover:!selected {{ color: {t.text}; background: {t.hover}; }}
QTabBar#runTabs::close-button {{ image: url({ico['close']}); subcontrol-position: right;
    margin-left: 4px; }}
QTabBar#runTabs::close-button:hover {{ background: {t.hover}; border-radius: 3px; }}
QToolButton#runTabAdd {{ padding: 3px; border-radius: {r}px; margin-top: 3px; }}
QToolButton#runTabAdd::menu-indicator {{ image: none; width: 0; }}
QWidget#explorer {{ background: {t.window}; border-right: 1px solid {t.border}; }}
QWidget#explorerBody, QScrollArea#explorerScroll {{ background: {t.window}; }}
QFrame#runCard {{ border-left: 3px solid transparent; background: transparent; }}
QFrame#runCard:hover {{ background: {t.hover}; }}
QFrame#runCard[current="true"] {{ border-left-color: {t.accent};
    background: {_mix(t.window, t.accent, 0.10)}; }}
QLabel#runThumb {{ background: {t.base}; border: 1px solid {t.border}; }}
QToolButton#rowClose {{ padding: 2px; border-radius: {r}px; }}
QToolButton#rowClose:hover {{ background: {_mix(t.hover, t.text, 0.08)}; }}
QLabel#kpiLabel {{ color: {t.muted}; font-size: 7.5pt; letter-spacing: 0.5px; }}
QLabel#kpiValue {{ font-size: 11pt; font-family: "{_pick_family(t.mono_families) or 'monospace'}"; }}
QLabel#formatChip, QLabel#statusChip {{ border: 1px solid {t.border}; border-radius: 9px;
    padding: 1px 8px; color: {t.muted}; }}
QLabel#statusChip[state="running"] {{ color: #2fbf71; border-color: #2fbf71; }}
QLabel#statusChip[state="finished"] {{ color: {t.text}; border-color: {_mix(t.border, t.text, 0.4)}; }}
QLabel#statusChip[state="stalled"] {{ color: #e0a030; border-color: #e0a030; }}
QLabel#statusChip[state="failed"] {{ color: #e5534b; border-color: #e5534b; }}
QLineEdit[notFound="true"] {{ border-color: #e5534b; }}
QLabel#logError {{ color: #e5534b; font-family: "{_pick_family(t.mono_families) or 'monospace'}"; }}
QFrame#tile {{ border: 1px solid {t.border}; border-radius: {r}px; background: {t.window}; }}
QFrame#drawer, QWidget#drawer {{ background: {t.window}; border-left: 1px solid {t.border}; }}
QToolButton#modeThumb {{ padding: 2px; border: 1px solid transparent; border-radius: {r}px;
    color: {t.muted}; font-size: 8pt; }}
QToolButton#modeThumb:checked {{ border-color: {t.accent}; color: {t.text}; }}
QToolButton#modeThumb:hover {{ border-color: {t.border}; }}
""" + (t.qss_extra.replace("@mono", _pick_family(t.mono_families) or "monospace")
       .replace("@serif", _pick_family(t.serif_families) or "serif"))


# ---------------------------------------------------------------------- plots
def style_plot(plot, legend=None) -> None:
    """Apply the current theme to a ``pg.PlotWidget`` (background, grid, axes, legend
    text; existing legend entries keep their colour until the plot is redrawn)."""
    import pyqtgraph as pg

    t = current()
    plot.setBackground(t.plot_bg)
    plot.showGrid(x=True, y=True, alpha=t.plot_grid_alpha)
    fg = t.plot_fg or pg.getConfigOption("foreground")
    for name in ("left", "bottom", "right", "top"):
        ax = plot.getPlotItem().getAxis(name)
        ax.setPen(fg)
        ax.setTextPen(fg)
    if legend is not None:
        legend.opts["labelTextColor"] = t.legend_text or fg


# ---------------------------------------------------------------------- install
def _pick_family(families) -> str | None:
    have = set(QtGui.QFontDatabase.families())
    return next((f for f in families if f in have), None)


def mono_font(size_pt: float | None = None) -> QtGui.QFont:
    f = QtGui.QFont(_pick_family(current().mono_families) or "monospace")
    f.setStyleHint(QtGui.QFont.StyleHint.Monospace)
    if size_pt:
        f.setPointSizeF(size_pt)
    return f


def _palette(t: Theme) -> QtGui.QPalette:
    R, G = QtGui.QPalette.ColorRole, QtGui.QPalette.ColorGroup
    p = QtGui.QPalette()
    for role, c in ((R.Window, t.window), (R.WindowText, t.text), (R.Base, t.base),
                    (R.AlternateBase, t.alt_base), (R.Text, t.text), (R.Button, t.surface),
                    (R.ButtonText, t.text), (R.ToolTipBase, t.surface),
                    (R.ToolTipText, t.text), (R.Highlight, t.accent),
                    (R.HighlightedText, t.accent_text), (R.PlaceholderText, t.muted),
                    (R.Link, t.accent), (R.Mid, t.border), (R.Midlight, t.hover),
                    (R.Dark, _mix(t.border, "#000000", 0.3)), (R.Light, t.surface)):
        p.setColor(role, QtGui.QColor(c))
    dim = _mix(t.muted, t.window, 0.35)
    for role in (R.WindowText, R.Text, R.ButtonText):
        p.setColor(G.Disabled, role, QtGui.QColor(dim))
    return p


def install(app: QtWidgets.QApplication | None = None, theme: Theme | None = None) -> Theme:
    """Apply ``theme`` (default: the current one) to ``app``; switching at run time is
    supported (widgets then need ``restyle()``)."""
    global _installed, _stock
    import pyqtgraph as pg

    theme = theme or current()
    app = app or QtWidgets.QApplication.instance()
    if app is None or _installed is theme:
        return theme
    if _stock is None:
        _stock = (app.style().name(), QtGui.QPalette(app.palette()), QtGui.QFont(app.font()))
    _installed = theme
    pg.setConfigOption("foreground", theme.plot_fg or "d")
    if not theme.styled:
        app.setStyleSheet("")
        app.setStyle(_stock[0])
        app.setPalette(_stock[1])
        app.setFont(_stock[2])
        return theme
    app.setStyle("Fusion")
    app.setPalette(_palette(theme))
    font = QtGui.QFont(_stock[2])
    family = _pick_family(theme.font_families)
    if family:
        font.setFamily(family)
    if theme.font_pt:
        font.setPointSizeF(theme.font_pt)
    app.setFont(font)
    app.setStyleSheet(build_qss(theme))
    return theme


# ---------------------------------------------------------------------- themes
_SANS = ("Inter", "Segoe UI", "SF Pro Text", "Roboto", "Ubuntu", "Noto Sans", "Cantarell")

STUDIO = Theme(
    "studio", "Studio (warm dark, amber)", dark=True,
    window="#232323", surface="#2c2c2c", base="#1b1b1b", alt_base="#202020",
    border="#3a3a3a", text="#e8e6e3", muted="#9b9893", accent="#f0a020",
    accent_text="#1d1400", hover="#353535", title_bg="#232323", title_text="#9b9893",
    chrome="#1b1b1b", radius=5, font_families=_SANS,
    image_bg="#141414", plot_bg="#1b1b1b", plot_fg="#9b9893", plot_grid_alpha=0.12,
    window_label_fill=(27, 27, 27, 215), bkg_label=(120, 165, 255), sig_label=(255, 185, 70),
    edge_selected=(255, 110, 80), edge_other=(125, 125, 125), fit_pen="#eeeeee",
    mean_pen="#a0a0a0", legend_text="#d0cec9",
)

GRAPHITE = Theme(
    "graphite", "Graphite (neutral dark, blue)", dark=True,
    window="#1e1f22", surface="#2b2d30", base="#1a1b1e", alt_base="#222326",
    border="#393b40", text="#dfe1e5", muted="#8c9099", accent="#3d7cf5",
    accent_text="#ffffff", hover="#35373c", title_bg="#1e1f22", title_text="#8c9099",
    chrome="#191a1c", radius=5, font_families=_SANS,
    image_bg="#111214", plot_bg="#1a1b1e", plot_fg="#8c9099", plot_grid_alpha=0.12,
    window_label_fill=(30, 31, 34, 215), bkg_label=(120, 165, 255), sig_label=(255, 175, 70),
    edge_selected=(255, 120, 70), edge_other=(125, 128, 138), fit_pen="#e8e8e8",
    mean_pen="#9aa0aa", legend_text="#c9ccd3",
)

MIDNIGHT = Theme(
    "midnight", "Midnight (navy, cyan)", dark=True,
    window="#0c1220", surface="#131b2d", base="#0a0f1b", alt_base="#0f1626",
    border="#223049", text="#d7dfee", muted="#7d8aa5", accent="#22d3ee",
    accent_text="#03141c", hover="#1a2540", title_bg="#0c1220", title_text="#67c7dc",
    chrome="#080d18", radius=6, font_families=_SANS,
    image_bg="#05080f", plot_bg="#0a0f1b", plot_fg="#7d8aa5", plot_grid_alpha=0.14,
    window_label_fill=(10, 15, 27, 220), bkg_label=(110, 170, 255), sig_label=(252, 196, 60),
    edge_selected=(244, 114, 182), edge_other=(100, 116, 139), fit_pen="#f1f5f9",
    mean_pen="#94a3b8", legend_text="#cbd5e1",
    qss_extra="""
QAbstractSpinBox, QLabel#readout { font-family: "@mono"; }
QLabel#readout { color: #67c7dc; }
QWidget#dockTitle { background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
    stop:0 #10233a, stop:0.6 #0c1220); border-left: 2px solid #22d3ee; }
QWidget#imageToolbar { background: qlineargradient(x1:0, y1:0, x2:0, y2:1,
    stop:0 #111a2e, stop:1 #0c1220); }
QHeaderView::section { color: #67c7dc; background: #0c1220; }
QToolButton#sectionHeader { color: #67c7dc; }
QFrame#sectionBody, QFrame#layerDetails, QGroupBox { background: #10182a; border-color: #1d2a42; }
QPushButton { background: #172238; border-color: #26365a; }
QPushButton:hover { border-color: #22d3ee; background: #1a2944; }
QSlider::handle:horizontal { background: #22d3ee; border: 3px solid #0c1220; }
QProgressBar::chunk { background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
    stop:0 #22d3ee, stop:1 #a78bfa); }
""",
)

FROST = Theme(
    "frost", "Frost (light, indigo)", dark=False,
    window="#eceff4", surface="#ffffff", base="#ffffff", alt_base="#f6f7fa",
    border="#dce0e8", text="#1f2430", muted="#6b7280", accent="#5b5bd6",
    accent_text="#ffffff", hover="#e6e9f1", title_bg="#ffffff", title_text="#1f2430",
    title_caps=False, chrome="#e4e8ef", radius=7, font_families=_SANS,
    image_bg="#15171c", plot_bg="#ffffff", plot_fg="#6b7280", plot_grid_alpha=0.12,
    window_label_fill=(255, 255, 255, 215), bkg_label=(59, 90, 220), sig_label=(200, 110, 0),
    edge_selected=(220, 50, 50), edge_other=(140, 145, 155), fit_pen="#2d3340",
    mean_pen="#9ca3af", legend_text="#374151",
    qss_extra="""
QDockWidget > QWidget { background: #ffffff; }
QFrame#sectionBody, QFrame#layerDetails, QGroupBox { background: #f8f9fb;
    border: 1px solid #e6e9ef; }
QAbstractItemView { border: 1px solid #e6e9ef; }
QHeaderView::section { background: #ffffff; }
QPushButton { background: #ffffff; }
QPushButton:hover { background: #f3f4f8; }
""",
)

PAPER = Theme(
    "paper", "Paper (warm light, teal)", dark=False,
    window="#f3f0e9", surface="#fbfaf6", base="#ffffff", alt_base="#faf8f3",
    border="#e1dbcf", text="#2a2926", muted="#7a756b", accent="#0f766e",
    accent_text="#ffffff", hover="#ebe6db", title_bg="#f3f0e9", title_text="#2a2926",
    title_caps=False, chrome="#ebe7de", radius=6, font_families=_SANS,
    image_bg="#1b1a18", plot_bg="#fffdf8", plot_fg="#7a756b", plot_grid_alpha=0.13,
    window_label_fill=(255, 253, 248, 220), bkg_label=(45, 90, 190), sig_label=(190, 100, 0),
    edge_selected=(200, 50, 40), edge_other=(150, 145, 135), fit_pen="#2a2926",
    mean_pen="#a8a298", legend_text="#3d3a35",
    qss_extra="""
QLabel#dockTitleLabel { font-family: "@serif"; font-size: 11pt; font-weight: 600; }
QToolButton#sectionHeader { font-family: "@serif"; font-size: 10.5pt; }
QFrame#sectionBody, QFrame#layerDetails, QGroupBox { background: #fbfaf6; border-color: #e7e2d7; }
QHeaderView::section { background: #ffffff; }
""",
)

CLASSIC = Theme("classic", "Classic (system look)", styled=False, muted="gray")

THEMES = {t.name: t for t in (STUDIO, GRAPHITE, MIDNIGHT, FROST, PAPER, CLASSIC)}
DEFAULT = "studio"
