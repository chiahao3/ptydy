# Recording GIFs of the GUI

`tools/record_gif.py` records the README's GIF and shorter ones per feature from the real GUI.
No screen is needed: ptydy runs on Qt's offscreen platform, so it works over ssh or on a
locked desktop, and nothing else on the screen can end up in the GIF.

```sh
conda install -c conda-forge gifski      # once, or pass --gifski PATH
python tools/record_gif.py --list
python tools/record_gif.py readme  --data scan_x128_y128.raw --run path/to/ptyrad_output
python tools/record_gif.py defocus --data scan_x128_y128.raw --out defocus.gif
```

The scan is the tBL-WSe2 of the moiré phason paper
([Zenodo](https://doi.org/10.5281/zenodo.15283331), "Figure 4.zip"), and the PtyRAD output comes
from `tools/demo_ptyrad_params.yaml` (200 iterations, about 5 minutes on an RTX 5000 Ada).

## A GIF for a new feature

Write a scene in `tools/record_gif.py` and a story that uses it. In `STORIES`, the
first list of scenes runs off camera, to bring the window to where the feature starts; the
second is recorded.

```python
def show_fft(rec, win, files) -> None:
    """The FFT of the virtual image."""
    v = win.viewer
    rec.click(button(v.ribbon, "Result"))   # find a button by its text
    rec.wait()                              # record until idle, at most 0.6 s of it
    rec.hold(1.0)                           # let people read it

STORIES["fft"] = ("the FFT of the virtual image", [open_dataset, virtual_detectors], [show_fft])
```

| `Recorder` | does |
|---|---|
| `click(widget, at=None)` | move to the widget and click it |
| `drag(start, *stops)`, `move`, `press`, `release` | mouse steps in window coordinates |
| `slide(slider, *values)` | drag a slider's handle through values |
| `menu(button, text)` | open a ribbon button's menu and pick an entry |
| `type(line, text)` | replace the text of a field, then Enter |
| `drop(path, target)` | drag a file in and drop it |
| `scroll(text_view, fraction)` | scroll a text view |
| `wait(show)`, `hold(seconds)` | wait until idle (cutting the rest), stay |
| `off_camera()` | `with` block that is not recorded |

`in_pane(win, pane, row, col)` and `in_box(win, viewbox, y, x)` give the window position of an
image pixel or a plot point, for `move` and `drag`.

## Good to know

- Modal dialogs opened with `exec()` (calibration, transform) block the story. Open the dialog's
  menu entry only if it is non-modal, as *Dataset orientation…* is.
- The window needs 1340 px of width, or the ribbon is cut off (`SIZE`).
- Keep a GIF in the repository under 10 MB. Size comes from large changes on screen: scrolling
  text and stacks cost the most. `--keep-frames` keeps the PNGs, to try other `gifski` settings.
- Look at the frames before committing: a calibration or flip that is wrong shows up as odd
  aberrations. For this scan the orientation search needs *Focus sign: Overfocus*; without it
  the search returns the image turned by 180° (left-right flip, negative C10).
