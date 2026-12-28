"""Window for adjusting one crack gauge by hand (matplotlib).

Left: the photo at the largest opening, and the strain map. Right: opening against gauge
length when only one side is lengthened, and the result of the checks. Usage::

    placed = place_gauges(engine, seq, stations, 230, path, strain=strain)
    editor = GaugeEditor(engine, seq, path, placed, "C1", strain=strain)
    record = adjust_gauge(editor, scale)          # None if closed without accepting

Mouse: drag point a or b, or the white square to move the gauge along the crack. Use the
toolbar to zoom; switch its tool off again before dragging a point.

Everything that decides anything is in ``post/gauge_edit.py``. This file only draws the
state of a ``GaugeEditor`` and passes the mouse on to it.
"""

from __future__ import annotations

import textwrap

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.widgets import Button, TextBox

from .calib.scale import Scale
from .plots.maps import _extent
from .post.gauge_edit import GaugeEditor, GaugeRecord, direction_deg
from .post.strain import FAILED, crack_classes

COLOR = {"a": "#257de0", "b": "#f47230"}                   # the same for a point and its curve
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
GOOD, BAD = "#006c10", "#c02a2b"
GRAB = 14                                                  # screen px around a point


class GaugeWindow:
    """The figure. ``record`` is the accepted gauge, or None."""

    def __init__(self, editor: GaugeEditor, scale: Scale | None = None):
        self.editor, self.scale = editor, scale or Scale.identity()
        self.unit = "px" if scale is None else "mm"
        self.record: GaugeRecord | None = None
        self.note, self._drag, self._artists = "", None, []

        self.fig = plt.figure(figsize=(15, 8.2))
        self.fig.canvas.manager.set_window_title(f"Crack gauge {editor.name}")
        g = self.fig.add_gridspec(2, 2, width_ratios=(1.05, 1), height_ratios=(1, 1), left=0.05,
                                  right=0.985, top=0.95, bottom=0.07, hspace=0.24, wspace=0.13)
        self.ax_photo = self.fig.add_subplot(g[0, 0])
        self.ax_map = self.fig.add_subplot(g[1, 0], sharex=self.ax_photo, sharey=self.ax_photo)
        self.ax_curve = self.fig.add_subplot(g[0, 1])
        right = g[1, 1].get_position(self.fig)
        x0, w, y1 = right.x0 - 0.02, right.width + 0.02, right.y1
        self.text = [self.fig.text(x0, y1 - dy, "", va="top", size=s, weight=wt, color=INK)
                     for dy, s, wt in ((0, 13, "bold"), (0.035, 10, "normal"), (0.115, 9, "normal"))]
        self.reason = TextBox(self.fig.add_axes((x0 + 0.05, 0.135, w - 0.05, 0.04)), "Reason  ")
        self.buttons = {}
        names = ("Unlock direction", "Reset", "Check all images", "Accept", "Close")
        for i, n in enumerate(names):
            b = Button(self.fig.add_axes((x0 + i * w / 5, 0.07, w / 5 - 0.006, 0.05)), n)
            b.label.set_fontsize(9)
            self.buttons[n] = b
        self.buttons["Unlock direction"].on_clicked(lambda _: self.toggle_direction())
        self.buttons["Reset"].on_clicked(lambda _: self._do(self.editor.reset))
        self.buttons["Check all images"].on_clicked(lambda _: self._do(self.editor.check_all, slow=True))
        self.buttons["Accept"].on_clicked(lambda _: self.accept())
        self.buttons["Close"].on_clicked(lambda _: plt.close(self.fig))
        for event, f in (("button_press_event", self.on_press), ("motion_notify_event", self.on_move),
                         ("button_release_event", self.on_release)):
            self.fig.canvas.mpl_connect(event, f)
        self._images_at = None
        self.draw()

    # ------------------------------------------------------------------ actions
    def _do(self, action, *args, slow: bool = False) -> bool:
        """Run one change; a move that is not possible is explained and changes nothing."""
        if slow:
            self.text[2].set_text("Tracking the points again …")
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
        try:
            action(*args)
            self.note = ""
            return True
        except ValueError as e:
            self.note = str(e)
            return False
        finally:
            self.draw()

    def toggle_direction(self) -> None:
        if self.editor.unlocked:
            self._do(self.editor.lock, slow=self.editor.by_hand)
        else:
            self._do(self.editor.unlock)

    def accept(self) -> None:
        def go():
            self.record = self.editor.accept(self.reason.text)
        if self._do(go, slow=not self.editor.complete):
            plt.close(self.fig)

    # ------------------------------------------------------------------ mouse
    def _handles(self, ax) -> dict[str, np.ndarray]:
        """Points as drawn: where they are now on the photo, reference position on the map."""
        ed, p = self.editor, self.editor.points
        d = {s: ed.displacement(s) if ax is self.ax_photo else np.zeros(2) for s in "ab"}
        return {"a": p["a"] + d["a"], "b": p["b"] + d["b"],
                "middle": np.array([ed.station.x, ed.station.y]) + (d["a"] + d["b"]) / 2}

    def on_press(self, event) -> None:
        toolbar = getattr(self.fig.canvas, "toolbar", None)
        if event.button != 1 or event.inaxes not in (self.ax_photo, self.ax_map) \
                or (toolbar is not None and getattr(toolbar, "mode", "")):
            return
        ax, h = event.inaxes, self._handles(event.inaxes)
        dist = {n: np.hypot(*(ax.transData.transform(p) - (event.x, event.y))) for n, p in h.items()}
        name = min(dist, key=dist.get)
        if dist[name] <= GRAB:
            # remember where the point was held, and the movement between reference and photo
            shift = h[name] - self._handles(self.ax_map)[name]
            self._drag = (name, ax, h[name] - (event.xdata, event.ydata) - shift)

    def _target(self, event):
        name, ax, offset = self._drag
        if event.inaxes is not ax:
            return None
        return offset + (event.xdata, event.ydata)

    def on_move(self, event) -> None:
        if self._drag is None or (xy := self._target(event)) is None:
            return
        name, ax, _ = self._drag
        if name != "middle" and not self.editor.unlocked:
            self._do(self.editor.move_point, name, *xy)
        else:                                              # needs tracking: wait for the release
            shift = self._handles(ax)[name] - self._handles(self.ax_map)[name]
            self._ghost.set_data(*(np.array(xy) + (shift if ax is self.ax_photo else 0))[:, None])
            self._ghost_map.set_data(*np.array(xy)[:, None])
            self.fig.canvas.draw_idle()

    def on_release(self, event) -> None:
        if self._drag is None:
            return
        name, xy = self._drag[0], self._target(event)
        self._drag = None
        if xy is None:
            self.draw()
        elif name == "middle":
            self._do(self.editor.move_along, *xy, slow=True)
        else:
            self._do(self.editor.move_point, name, *xy, slow=self.editor.unlocked)

    # ------------------------------------------------------------------ drawing
    def _draw_images(self) -> None:
        """The two pictures, cut out around the gauge. Only when they change."""
        ed, st = self.editor, self.editor.station
        k = ed.gauge.check_image
        if self._images_at == (k, st.x, st.y):
            return
        self._images_at = (k, st.x, st.y)
        reach = ed.candidates.offsets_px[-1] + 1.5 * ed.candidates.subset
        photo, ref = ed.images[k], ed.images[0]
        for ax, img in ((self.ax_photo, photo), (self.ax_map, ref)):
            ax.clear()
            h, w = img.shape
            m = 1.8 * reach
            x0, y0 = max(int(st.x - m), 0), max(int(st.y - m), 0)
            x1, y1 = min(int(st.x + m), w), min(int(st.y + m), h)
            ax.imshow(img[y0:y1, x0:x1], cmap="gray", extent=(x0 - .5, x1 - .5, y1 - .5, y0 - .5))
            ax.set_ylabel("y [px]")
        self.ax_map.set_xlabel("x [px]")
        name = getattr(ed.images, "names", None)
        self.ax_photo.set_title(f"Photo at the largest opening, {name[k] if name else f'image {k}'}",
                                fontsize=10)
        strain = ed.choose.get("strain")
        title = "Reference image"
        if strain is not None:
            f, th = ed.choose.get("strain_image", -1), ed.choose.get("threshold", 2e-3)
            e = np.ma.masked_less(np.ma.masked_invalid(strain.e1[f]), th / 4)
            self.ax_map.imshow(e, extent=_extent(strain), cmap="Reds", vmin=0, vmax=4 * th,
                               alpha=0.75, interpolation="nearest")
            cls = crack_classes(strain, f, th, crack_quality=ed.choose.get("crack_quality", 0.95))
            no_match = np.zeros(cls.shape + (4,))
            no_match[cls == FAILED] = (0.1, 0.1, 0.1, 0.85)
            self.ax_map.imshow(no_match, extent=_extent(strain), interpolation="nearest")
            title = f"Strain map: red = ε₁ up to {400 * th:.2g} %, black = no match (wide crack)"
        self.ax_map.plot(*ed.path.xy.T, "-", color="#00d5e0", lw=1.5)
        self.ax_map.set_title(title + ", cyan line = traced crack", fontsize=10)
        h, w = ref.shape
        self.ax_photo.set_xlim(max(st.x - 1.35 * reach, 0), min(st.x + 1.35 * reach, w))
        self.ax_photo.set_ylim(min(st.y + reach, h), max(st.y - reach, 0))
        for ax in (self.ax_photo, self.ax_map):
            ax.set_aspect("equal", adjustable="box")
        self._artists = []

    def _draw_gauge(self) -> None:
        for a in self._artists:
            a.remove()
        self._artists = []
        ed, g = self.editor, self.editor.gauge
        edge = [patheffects.withStroke(linewidth=3, foreground="black")]
        names = list(ed.candidates.points)
        k = ed._k
        q = ed.tracks.quality[:, [ed.tracks.names.index(n) for n in names]]
        good = q.min(axis=0) >= g.min_quality
        ref = np.array([ed.candidates.points[n] for n in names])
        now = ed.tracks.xy[k][[ed.tracks.names.index(n) for n in names]]
        for ax, row in ((self.ax_photo, now), (self.ax_map, ref)):
            h = self._handles(ax)
            add = self._artists.extend
            add(ax.plot(*row[good].T, ".", color="white", ms=3, path_effects=edge))
            add(ax.plot(*row[~good].T, "x", color="#ff5a5a", ms=4, mew=1))
            add(ax.plot(*np.transpose([h["a"], h["b"]]), "-", color="white", lw=1.5, path_effects=edge))
            add(ax.plot(*h["middle"], "s", color="white", mec="black", ms=7))
            for s in "ab":
                add(ax.plot(*h[s], "o", color=COLOR[s], mec="white", mew=1.5, ms=10))
                self._artists.append(ax.annotate(s, h[s], xytext=(9, 6), textcoords="offset points",
                                                 color="white", weight="bold", path_effects=edge))
        self._ghost, = self.ax_photo.plot([], [], "o", mfc="none", mec="yellow", ms=13)
        self._ghost_map, = self.ax_map.plot([], [], "o", mfc="none", mec="yellow", ms=13)
        self._artists += [self._ghost, self._ghost_map]

    def _draw_curve(self) -> None:
        ax, ed, mm = self.ax_curve, self.editor, self.scale.to_mm
        ax.clear()
        top = 0.0
        for s, other in (("a", "b"), ("b", "a")):
            length, opening = ed.gauge.side_curve(s)
            ax.plot(mm(length), mm(opening), ".-", color=COLOR[s], lw=2, ms=6,
                    label=f"point {s} moved, {other} stays")
            if np.isfinite(opening).any():
                top = max(top, float(np.nanmax(mm(opening))))
        now = mm(ed.values_px()["opening"])
        ax.plot(mm(ed.gauge.length_px), now, "o", mfc="white", mec=INK, mew=2, ms=10,
                label="this gauge", zorder=5)
        ax.set_ylim(min(0, 1.1 * now if np.isfinite(now) else 0), 1.18 * max(top, 1e-6))
        ax.set_xlabel(f"Gauge length [{self.unit}]", color=MUTED)
        ax.set_ylabel(f"Opening [{self.unit}]", color=MUTED)
        ax.set_title("Opening against length – must stay flat to the end, gaps are points "
                     "that do not match", fontsize=10)
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(fontsize=8, loc="lower right", frameon=False)

    def _draw_text(self) -> None:
        ed, g, mm, u = self.editor, self.editor.gauge, self.scale.to_mm, self.unit
        v = {n: mm(x) for n, x in ed.values_px().items()}
        self.text[0].set_text(f"{ed.name}: " + ("✓ confirmed by the checks" if g.ok
                                                else "⚠ not confirmed"))
        self.text[0].set_color(GOOD if g.ok else BAD)
        line = f"Opening {v['opening']:.2f} {u}"
        if ed.by_hand:
            line += f"   (perpendicular to the traced crack {v['across_trace']:.2f} {u})"
        slip = f"{v['slip']:.2f} {u}" if np.isfinite(v["slip"]) else "cannot be shown"
        state = ("unlocked" if ed.unlocked else "locked") + (", set by hand" if ed.by_hand else
                                                             ", perpendicular to the traced crack")
        self.text[1].set_text(f"{line}\nSlip at the crack {slip}\nDirection "
                              f"{direction_deg(ed.station):.0f}° – {state}")
        out = [] if ed.complete else ["Quick check on some images only."]
        checks = g.describe(self.scale if self.unit == "mm" else None).splitlines()[1:]
        out += [x for r in checks if not r.strip().startswith("Recommended")
                for x in textwrap.wrap(r[2:], 100, subsequent_indent="    ")]
        if self.note:
            out += [""] + textwrap.wrap("▶ " + self.note, 100)
        self.text[2].set_text("\n".join(out))
        self.buttons["Unlock direction"].label.set_text(
            "Lock direction" if ed.unlocked else "Unlock direction")

    def draw(self) -> None:
        self._draw_images()
        self._draw_gauge()
        self._draw_curve()
        self._draw_text()
        self.fig.canvas.draw_idle()


def adjust_gauge(editor: GaugeEditor, scale: Scale | None = None) -> GaugeRecord | None:
    """Open the window, wait until it is closed, and return the accepted gauge or None."""
    w = GaugeWindow(editor, scale)
    if getattr(w.fig.canvas, "required_interactive_framework", None) is None:
        plt.close(w.fig)
        raise RuntimeError(f"The matplotlib backend {plt.get_backend()!r} cannot open a window. "
                           "Use for example matplotlib.use('TkAgg')")
    plt.show(block=True)
    return w.record
