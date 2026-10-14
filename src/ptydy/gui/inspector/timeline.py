"""The iteration bar under the inspector: step through, or play, the saved iterations.

``⏮ ◀ ▶ ▶| ⏭``, a slider with one stop per saved model, the iteration readout, the
playback speed, *Loop* and *Follow latest* (a running job: jump to each new model as it
is saved). The bar only reports what the user asked for; the app loads the models and
decides when a step is shown (playback waits for the next model to be read).
"""

from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from .. import theme
from ..widgets.ribbon import tool_button

ICONS = {"first": "tl_first", "prev": "tl_prev", "play": "tl_play", "next": "tl_next",
         "last": "tl_last", "loop": "tl_loop"}


class Timeline(QtWidgets.QWidget):
    index_requested = QtCore.Signal(int)
    """The user moved to saved model ``index`` (slider, buttons, keys)."""
    play_toggled = QtCore.Signal(bool)
    follow_toggled = QtCore.Signal(bool)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("timeline")
        self.setAttribute(QtCore.Qt.WidgetAttribute.WA_StyledBackground, True)
        self.iterations: list[int] = []
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(10, 4, 10, 4)
        lay.setSpacing(6)
        self.first_button = tool_button("", lambda: self._go(0), tip="First saved iteration (Home)")
        self.prev_button = tool_button("", lambda: self.step(-1),
                                       tip="Previous saved iteration (←)")
        self.play_button = tool_button("Play", None, checkable=True,
                                       tip="Play through the saved iterations (Space)")
        self.play_button.toggled.connect(self._play_toggled)
        self.next_button = tool_button("", lambda: self.step(1),
                                       tip="Next saved iteration (→)")
        self.last_button = tool_button("", lambda: self._go(len(self.iterations) - 1),
                                       tip="Latest saved iteration (End)")
        self.play_button.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        for b in (self.first_button, self.prev_button, self.next_button, self.last_button):
            # tool_button() makes text-only buttons, which would hide the icon
            b.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonIconOnly)
        for b in (self.first_button, self.prev_button, self.play_button, self.next_button,
                  self.last_button):
            b.setObjectName("chipButton")
            lay.addWidget(b)
        self.slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.slider.setTickPosition(QtWidgets.QSlider.TickPosition.TicksBelow)
        self.slider.setPageStep(1)
        self.slider.valueChanged.connect(self._slider_moved)
        lay.addWidget(self.slider, 1)
        self.label = QtWidgets.QLabel("")
        self.label.setObjectName("paneReadout")
        self.label.setMinimumWidth(self.label.fontMetrics().horizontalAdvance(
            "iter 00000 · 000 / 000") + 8)
        lay.addWidget(self.label)
        self.speed = QtWidgets.QDoubleSpinBox()
        self.speed.setRange(0.25, 30.0)
        self.speed.setSingleStep(0.5)
        self.speed.setValue(3.0)
        self.speed.setSuffix(" fps")
        self.speed.setToolTip("Playback speed: saved iterations per second (playback waits "
                              "for each model to be read)")
        lay.addWidget(self.speed)
        self.loop_button = tool_button("Loop", None, checkable=True,
                                       tip="Start again from the first iteration")
        self.loop_button.setObjectName("chipButton")
        lay.addWidget(self.loop_button)
        self.loop_button.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.follow_button = tool_button("● Follow latest", None, checkable=True,
                                         tip="Show each new model as the job saves it")
        self.follow_button.setObjectName("chipButton")
        self.follow_button.toggled.connect(self.follow_toggled.emit)
        lay.addWidget(self.follow_button)
        self.restyle()
        self._sync()

    # ------------------------------------------------------------------ state
    @property
    def index(self) -> int:
        return self.slider.value() if self.iterations else -1

    @property
    def iteration(self) -> int | None:
        i = self.index
        return self.iterations[i] if 0 <= i < len(self.iterations) else None

    @property
    def playing(self) -> bool:
        return self.play_button.isChecked()

    @property
    def following(self) -> bool:
        return self.follow_button.isChecked()

    def set_iterations(self, iterations: list[int], index: int | None = None) -> None:
        """New list of saved iterations; keeps the current iteration if it is still there
        (or goes to ``index``). Emits nothing."""
        current = self.iteration
        self.iterations = list(iterations)
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(len(self.iterations) - 1, 0))
        if index is None:
            index = (self.iterations.index(current) if current in self.iterations
                     else len(self.iterations) - 1)
        self.slider.setValue(max(index, 0))
        self.slider.blockSignals(False)
        self._sync()

    def set_index(self, index: int) -> None:
        """Move the bar without emitting (the app shows the model)."""
        self.slider.blockSignals(True)
        self.slider.setValue(int(index))
        self.slider.blockSignals(False)
        self._sync()

    def set_playing(self, on: bool) -> None:
        self.play_button.setChecked(on)

    def set_following(self, on: bool) -> None:
        self.follow_button.blockSignals(True)
        self.follow_button.setChecked(on)
        self.follow_button.blockSignals(False)

    def set_live(self, live: bool) -> None:
        """Offer *Follow latest* only while the job runs."""
        self.follow_button.setVisible(live)

    # ------------------------------------------------------------------ actions
    def step(self, delta: int) -> bool:
        """One saved iteration back / forward; False at either end (no loop)."""
        if not self.iterations:
            return False
        i = self.index + delta
        if not 0 <= i < len(self.iterations):
            if not self.loop_button.isChecked() or len(self.iterations) < 2:
                return False
            i %= len(self.iterations)
        self._go(i)
        return True

    def _go(self, index: int) -> None:
        if not self.iterations:
            return
        index = max(0, min(index, len(self.iterations) - 1))
        if index != self.index:
            self.slider.setValue(index)  # emits through _slider_moved
        else:
            self.index_requested.emit(index)

    def _slider_moved(self, value: int) -> None:
        self._sync()
        if self.following and value != len(self.iterations) - 1:
            self.follow_button.setChecked(False)  # looking back: stop following
        self.index_requested.emit(value)

    def _play_toggled(self, on: bool) -> None:
        self.play_button.setText("Pause" if on else "Play")
        self._set_icon(self.play_button, "tl_pause" if on else "tl_play")
        if on and self.index >= len(self.iterations) - 1 and not self.loop_button.isChecked():
            self.set_index(0)
            self.index_requested.emit(0)
        self.play_toggled.emit(on)

    def _set_icon(self, button: QtWidgets.QToolButton, name: str) -> None:
        t = theme.current()
        icon = QtGui.QIcon()
        icon.addFile(theme.icon_path(name, t.text), QtCore.QSize(),
                     QtGui.QIcon.Mode.Normal, QtGui.QIcon.State.Off)
        icon.addFile(theme.icon_path(name, t.text), QtCore.QSize(),
                     QtGui.QIcon.Mode.Normal, QtGui.QIcon.State.On)
        icon.addFile(theme.icon_path(name, t.muted), QtCore.QSize(),
                     QtGui.QIcon.Mode.Disabled, QtGui.QIcon.State.Off)
        button.setIcon(icon)
        button.setIconSize(QtCore.QSize(14, 14))

    def restyle(self) -> None:
        """Draw the transport icons in the theme's colours."""
        for b, name in ((self.first_button, "tl_first"), (self.prev_button, "tl_prev"),
                        (self.next_button, "tl_next"), (self.last_button, "tl_last"),
                        (self.loop_button, "tl_loop")):
            self._set_icon(b, name)
        self._set_icon(self.play_button, "tl_pause" if self.playing else "tl_play")

    def _sync(self) -> None:
        n = len(self.iterations)
        it = self.iteration
        self.label.setText("" if it is None else f"iter {it} · {self.index + 1} / {n}")
        for b in (self.first_button, self.prev_button, self.play_button, self.next_button,
                  self.last_button, self.slider):
            b.setEnabled(n > 1)
        self.slider.setTickInterval(max(1, n // 25))
