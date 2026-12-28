"""Window for looking at the crack gauges and adjusting them by hand (matplotlib).

Left: the photo at the largest opening, and the strain map, with the whole crack and all gauges.
Right: the width as a function of the distance of each point from the crack. Usage::

    placed = place_gauges(engine, seq, stations, 230, path, strain=strain)
    editors = [GaugeEditor(engine, seq, path, placed, n, strain=strain) for n in placed.gauges]
    records = adjust_gauges(editors, scale)       # the accepted ones, by name

Mouse
  pictures : wheel = zoom, drag beside the gauges = move the picture, click a gauge = select it,
             drag a or b = move the point, drag the white square = move the gauge along the crack
  diagram  : drag a or b along the axis

In the diagram the crack is in the middle, a on the left and b on the right. The curve on each
side is the width that would be measured with that point there and the other one where it is. Beyond
the dashed line it is constant in all required images: a point must lie in the green part. In the pale
part it is constant at the largest opening, but not in every image.

Two gauges on the two branches of a split crack are shown together, the second with a' and b'.

Everything that decides anything is in ``post/gauge_edit.py``. This file only draws the
state of the ``GaugeEditor`` objects and passes the mouse on to them.
"""

from __future__ import annotations

import textwrap

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter
from matplotlib.transforms import Bbox, blended_transform_factory
from matplotlib.widgets import Button, TextBox
from PIL import Image

from .calib.scale import Scale
from .post.gauge_edit import (GaugeEditor, GaugeRecord, direction_deg, inner_spread_px,
                              station_opposite)
from .post.strain import FAILED, crack_classes

COLOR = {"a": "#257de0", "b": "#f47230"}                   # the same for a point and its curve
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
OTHER = "#f2c230"                                          # another crack that is not measured
GOOD, BAD, BAND, BAND_HERE = "#006c10", "#c02a2b", "#cdebd0", "#eef8ef"
GRAB = 14                                                  # screen px around a point
EDGE = [patheffects.withStroke(linewidth=3, foreground="black")]


class GaugeWindow:
    """The figure. ``records`` holds the accepted gauges by name.

    on_accept(record) is called for every accepted gauge, for example to save it at once.
    With a single gauge the window closes when it is accepted.
    """

    def __init__(self, editors, scale: Scale | None = None, active: str | None = None, on_accept=None):
        editors = [editors] if isinstance(editors, GaugeEditor) else list(editors)
        self.editors = {e.name: e for e in editors}
        self.scale, self.unit = scale or Scale.identity(), "px" if scale is None else "mm"
        self.active = active or editors[0].name
        self.on_accept, self.records = on_accept, {}
        self.note, self._drag, self._pictures, self._shown = "", None, {}, {}
        self._discard = False

        with plt.rc_context({"toolbar": "None"}):          # wheel and dragging replace it
            self.fig = plt.figure(figsize=(16.5, 9))
        self.fig.canvas.manager.set_window_title("Crack gauges: " + ", ".join(self.editors))
        self.ax_photo = self.fig.add_axes((0.035, 0.535, 0.49, 0.43))
        self.ax_map = self.fig.add_axes((0.035, 0.045, 0.49, 0.43))
        self.ax_profile = [self.fig.add_axes((0.57, 0.5, 0.42, 0.46)) for _ in range(2)]
        x0, w = 0.555, 0.435
        self.text = [self.fig.text(x0, y, "", va="top", size=s, weight=wt, color=INK)
                     for y, s, wt in ((0.425, 13, "bold"), (0.392, 10, "normal"), (0.30, 9, "normal"))]
        self.reason = TextBox(self.fig.add_axes((x0 + 0.045, 0.13, w - 0.045, 0.035)), "Reason  ")
        self.buttons = {}
        rows = ((0.075, ("Whole crack", "This gauge", "Previous", "Next")),
                (0.02, ("Unlock direction", "Reset", "Check all images", "Accept", "Close")))
        for y, names in rows:
            for i, n in enumerate(names):
                k = len(names)
                b = Button(self.fig.add_axes((x0 + i * w / k, y, w / k - 0.005, 0.045)), n)
                b.label.set_fontsize(9)
                self.buttons[n] = b
        for n, f in {"Whole crack": self.show_all, "This gauge": self.show_gauge,
                     "Previous": lambda: self.step(-1), "Next": lambda: self.step(1),
                     "Unlock direction": self.toggle_direction, "Reset": self.reset,
                     "Check all images": lambda: self._do(self.editor.check_all, slow=True),
                     "Accept": self.accept, "Close": self.close}.items():
            self.buttons[n].on_clicked(lambda _, f=f: f())
        # what changes while a point is dragged is drawn on top of a kept background
        for a in (*self.ax_profile, *self.text):
            a.set_animated(True)
        self._background, self._artists, self._ghost = None, [], {}
        # covers the left side, where the pictures are, before they are drawn again
        self._cover = Rectangle((0, 0), 0.53, 1, transform=self.fig.transFigure, color="white", lw=0)
        self._cover.set_figure(self.fig)
        self.fig.canvas.mpl_connect("draw_event", self._on_draw)
        for event, f in (("button_press_event", self.on_press), ("motion_notify_event", self.on_move),
                         ("button_release_event", self.on_release), ("scroll_event", self.on_scroll),
                         ("resize_event", self.on_resize)):
            self.fig.canvas.mpl_connect(event, f)
        for ax in (self.ax_photo, self.ax_map):
            ax.set_autoscale_on(False)
        self._photo_of = None
        self.view = (0.0, 0.0, 1.0)                        # centre x, y and width [px of the photo]
        self.select(self.active, view=False)
        self.show_all()

    # ------------------------------------------------------------------ which gauge
    @property
    def editor(self) -> GaugeEditor:
        return self.editors[self.active]

    def pair(self) -> list[GaugeEditor]:
        """The active gauge, or the two on the branches of a split crack, first branch first."""
        ed = self.editor
        for other in self.editors.values():
            if other is not ed and any(p is other.path for p in ed.neighbours) \
                    and any(p is ed.path for p in other.neighbours):
                near = min((o for o in self.editors.values() if o.path is other.path),
                           key=lambda o: np.hypot(o.station.x - ed.station.x, o.station.y - ed.station.y))
                order = list(self.editors)
                return sorted((ed, near), key=lambda e: order.index(e.name))
        return [ed]

    def _prime(self, ed: GaugeEditor) -> str:
        p = self.pair()
        return "'" if len(p) == 2 and ed is p[1] else ""

    def select(self, name: str, view: bool = False) -> None:
        self.active, self.note = name, ""
        self.reason.set_val(self.editor.record.reason)
        if view:
            self.show_gauge()
        else:
            self.draw()

    def step(self, by: int) -> None:
        names = list(self.editors)
        self.select(names[(names.index(self.active) + by) % len(names)], view=True)

    # ------------------------------------------------------------------ actions
    def _do(self, action, *args, slow: bool = False) -> bool:
        """Run one change; a move that is not possible is explained and changes nothing."""
        self._discard = False
        if slow:
            self.text[2].set_text("Tracking the points again …")
            self._refresh()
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

    def reset(self) -> None:
        self._do(self.editor.reset)

    def toggle_direction(self) -> None:
        if self.editor.unlocked:
            self._do(self.editor.lock, slow=self.editor.by_hand)
        else:
            self._do(self.editor.unlock)

    def move_along(self, x: float, y: float) -> None:
        """Move the active gauge along the crack. The gauge on the second branch follows the
        first one, because the two are compared on the same line."""
        def go():
            pair = self.pair()
            self.editor.move_along(x, y)
            if len(pair) == 2 and self.editor is pair[0]:
                other = pair[1]
                st = station_opposite(other.name, self.editor.station, other.path,
                                      float(self.editor.candidates.offsets_px[-1]))
                other.move_along(st.x, st.y)
        self._do(go, slow=True)

    def accept(self) -> None:
        """Accept the active gauge, and the other one of a pair if it has been changed too."""
        ed = self.editor
        if ed.name in self.records and not ed.changed and self.reason.text.strip() == ed.record.reason:
            self.note = f"{ed.name} is already saved, and nothing has changed since"
            self.draw()
            return
        todo = [self.editor] + [e for e in self.pair() if e is not self.editor and e.changed]

        def go():
            for ed in todo:
                r = ed.accept(self.reason.text)
                ed.commit(r)
                self.records[ed.name] = r
                if self.on_accept:
                    self.on_accept(r)
        if self._do(go, slow=not all(e.complete for e in todo)):
            if len(self.editors) == 1:
                plt.close(self.fig)
            else:
                self.note = "Saved: " + " and ".join(e.name for e in todo)
                self.draw()

    def close(self) -> None:
        left = [n for n, e in self.editors.items() if e.changed]
        if left and not self._discard:
            self._discard = True
            self.note = f"{', '.join(left)}: changes not accepted. Press Close again to discard them"
            self.draw()
        else:
            plt.close(self.fig)

    # ------------------------------------------------------------------ view of the pictures
    def _limits(self, ax) -> tuple[float, float, float, float]:
        x, y, w = self.view
        box = ax.get_window_extent()
        h = w * box.height / box.width
        return x - w / 2, x + w / 2, y - h / 2, y + h / 2

    def _set_view(self, x: float, y: float, width: float) -> None:
        h, w = self._picture(0).shape
        width = float(np.clip(width, 60, 1.3 * max(w, 2 * h)))
        self.view = (float(np.clip(x, 0, w)), float(np.clip(y, 0, h)), width)
        self._draw_pictures()
        self._refresh_pictures()

    def on_resize(self, _) -> None:
        self._background = None                            # it has the old size
        self._set_view(*self.view)

    def show_all(self) -> None:
        """The whole traced crack with every gauge."""
        xy = [e.path.xy[e.path.found] for e in self.editors.values()]
        xy = np.vstack(xy + [np.array(list(e.points.values())) for e in self.editors.values()])
        self._fit(xy, 1.1)

    def show_gauge(self) -> None:
        """The active gauge, with its whole row of points."""
        n = self.editor.name + ":"
        self._fit(np.array([p for k, p in self.editor.candidates.points.items() if k.startswith(n)]), 1.35)

    def _fit(self, xy, margin) -> None:
        lo, hi = xy.min(axis=0), xy.max(axis=0)
        box = self.ax_photo.get_window_extent()
        self._set_view(*(lo + hi) / 2, margin * max(hi[0] - lo[0], (hi[1] - lo[1]) * box.width / box.height))
        self.draw()

    # ------------------------------------------------------------------ mouse
    def _handles(self, ax, ed: GaugeEditor | None = None) -> dict[str, np.ndarray]:
        """Points as drawn: where they are now on the photo, reference position on the map."""
        ed = ed or self.editor
        p = ed.points
        d = {s: ed.displacement(s) if ax is self.ax_photo else np.zeros(2) for s in "ab"}
        return {"a": p["a"] + d["a"], "b": p["b"] + d["b"],
                "middle": np.array([ed.station.x, ed.station.y]) + (d["a"] + d["b"]) / 2}

    def on_press(self, event) -> None:
        if event.button != 1:
            return
        if event.inaxes in self.ax_profile:
            ed = self.pair()[self.ax_profile.index(event.inaxes)]
            at = {"a": -self.scale.to_mm(ed.a_px), "b": self.scale.to_mm(ed.b_px)}
            dist = {s: abs(event.inaxes.transData.transform((v, 0))[0] - event.x) for s, v in at.items()}
            s = min(dist, key=dist.get)
            if dist[s] <= GRAB:
                self._select_for_drag(ed)
                self._drag = {"kind": "profile", "name": s, "ax": event.inaxes, "moved": False,
                              "offset": at[s] - event.xdata, "start": (event.x, event.y)}
        elif event.inaxes in (self.ax_photo, self.ax_map):
            ax, best = event.inaxes, None
            for ed in [self.editor] + [e for e in self.editors.values() if e is not self.editor]:
                for n, p in self._handles(ax, ed).items():
                    d = np.hypot(*(ax.transData.transform(p) - (event.x, event.y)))
                    if d <= GRAB and (best is None or d < best[0] - 1e-6):
                        best = (d, ed, n, p)
            if best is None:
                self._drag = {"kind": "pan", "ax": ax, "start": (event.x, event.y), "view": self.view}
                return
            _, ed, n, p = best
            self._select_for_drag(ed)
            # remember where the point was held, and the movement between reference and photo
            shift = p - self._handles(self.ax_map, ed)[n]
            self._drag = {"kind": "point", "name": n, "ax": ax, "moved": False, "shift": shift,
                          "offset": p - (event.xdata, event.ydata) - shift, "start": (event.x, event.y)}

    def _select_for_drag(self, ed: GaugeEditor) -> None:
        if ed is not self.editor:
            self.select(ed.name)

    def on_move(self, event) -> None:
        d = self._drag
        if d is None or event.x is None:
            return
        if d["kind"] == "pan":
            box, (x, y, w) = d["ax"].get_window_extent(), d["view"]
            k = w / box.width
            self._set_view(x - (event.x - d["start"][0]) * k, y + (event.y - d["start"][1]) * k, w)
            return
        if np.hypot(event.x - d["start"][0], event.y - d["start"][1]) > 2:
            d["moved"] = True                              # a click alone moves nothing
        if not d["moved"] or event.inaxes is not d["ax"]:
            return
        if d["kind"] == "profile":
            mm = d["offset"] + event.xdata
            self._do(self.editor.slide, d["name"],
                     (-mm if d["name"] == "a" else mm) / self.scale.mm_per_px)
            return
        xy = d["offset"] + (event.xdata, event.ydata)
        if d["name"] != "middle" and not self.editor.unlocked:
            self._do(self.editor.move_point, d["name"], *xy)
        else:                                              # needs tracking: wait for the release
            self._ghost[self.ax_photo].set_data(*(xy + d["shift"])[:, None])
            self._ghost[self.ax_map].set_data(*xy[:, None])
            self._refresh()

    def on_release(self, event) -> None:
        d, self._drag = self._drag, None
        if d is None or d["kind"] == "pan" or not d["moved"]:
            return
        if d["kind"] == "point" and (d["name"] == "middle" or self.editor.unlocked):
            if event.inaxes is not d["ax"]:
                self.draw()
                return
            xy = d["offset"] + (event.xdata, event.ydata)
            if d["name"] == "middle":
                self.move_along(*xy)
            else:
                self._do(self.editor.move_point, d["name"], *xy, slow=True)

    def on_scroll(self, event) -> None:
        """Zoom around the cursor."""
        if event.inaxes not in (self.ax_photo, self.ax_map):
            return
        k = 1.25 ** -event.step
        x, y, w = self.view
        self._set_view(event.xdata + (x - event.xdata) * k, event.ydata + (y - event.ydata) * k, w * k)

    # ------------------------------------------------------------------ drawing
    def _left(self):
        return Bbox.from_extents(0, 0, int(0.53 * self.fig.bbox.width), self.fig.bbox.height)

    def _on_draw(self, event) -> None:
        """After every full draw: keep it as background and add the parts that change."""
        if not self.fig.canvas.is_saving():
            self._background = self.fig.canvas.copy_from_bbox(self.fig.bbox)
            self._background_left = self.fig.canvas.copy_from_bbox(self._left())
        self._draw_moving(event.renderer)

    def _draw_moving(self, renderer) -> None:
        for a in (*self._artists, *self.ax_profile, *self.text):
            a.draw(renderer)

    def _refresh(self) -> None:
        """Draw the parts that change, without the pictures."""
        canvas = self.fig.canvas
        if self._background is None:
            canvas.draw_idle()
            return
        canvas.restore_region(self._background)
        canvas.restore_region(self._background_left)
        self._draw_moving(canvas.get_renderer())
        canvas.blit(self.fig.bbox)

    def _refresh_pictures(self) -> None:
        """Draw the pictures and what is on them, but not the right side of the window."""
        canvas = self.fig.canvas
        if self._background is None:
            canvas.draw_idle()
            return
        renderer = canvas.get_renderer()
        for a in (self._cover, self.ax_photo, self.ax_map):
            a.draw(renderer)
        self._background_left = canvas.copy_from_bbox(self._left())
        for a in self._artists:
            a.draw(renderer)
        canvas.blit(self._left())

    def _picture(self, k: int) -> np.ndarray:
        """Image k as 8 bit; the last few are kept."""
        if k not in self._pictures:
            img = np.asarray(self.editor.images[k], float)
            lo, hi = np.percentile(img[::7, ::7], (0.2, 99.8))
            if len(self._pictures) > 3:
                self._pictures.pop(next(i for i in self._pictures if i != 0))
            self._pictures[k] = np.uint8(np.clip((img - lo) / max(hi - lo, 1e-9), 0, 1) * 255)
        return self._pictures[k]

    def _draw_pictures(self) -> None:
        """The visible part of both pictures, reduced to the size of the screen."""
        ed = self.editor
        for ax, k in ((self.ax_photo, ed.gauge.check_image), (self.ax_map, 0)):
            img = self._picture(k)
            x0, x1, y0, y1 = self._limits(ax)
            h, w = img.shape
            c0, c1 = max(int(x0), 0), min(int(np.ceil(x1)) + 1, w)
            r0, r1 = max(int(y0), 0), min(int(np.ceil(y1)) + 1, h)
            part = img[r0:r1, c0:c1]
            box = ax.get_window_extent()
            f = min(1.0, 1.2 * box.width / (x1 - x0))      # screen px per image px
            if f < 1:
                size = max(int(part.shape[1] * f), 1), max(int(part.shape[0] * f), 1)
                part = np.asarray(Image.fromarray(part).resize(size, Image.Resampling.BOX))
            part = np.repeat(part[..., None], 3, axis=2)
            if ax is self.ax_map:
                part = self._with_strain(part, (c0, c1, r0, r1))
            extent = (c0 - 0.5, c1 - 0.5, r1 - 0.5, r0 - 0.5)
            if ax not in self._shown:
                self._shown[ax] = ax.imshow(part, extent=extent, aspect="auto", zorder=0,
                                            interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                if ax is self.ax_map:
                    self._draw_traces()
            self._shown[ax].set_data(part)
            self._shown[ax].set_extent(extent)
            ax.set_xlim(x0, x1)
            ax.set_ylim(y1, y0)
        names = getattr(ed.images, "names", None)
        k = ed.gauge.check_image
        self.ax_photo.set_title(f"Photo at the largest opening, {names[k] if names else f'image {k}'}"
                                "   (wheel = zoom, drag = move)", fontsize=10)

    def _with_strain(self, part, where) -> np.ndarray:
        """The strain map laid over a piece of the reference image, columns and rows ``where``."""
        strain, c = self.editor.choose.get("strain"), self.editor.choose
        if strain is None:
            return part
        if not hasattr(self, "_overlay"):
            f, th = c.get("strain_image", -1), c.get("threshold", 2e-3)
            e = np.nan_to_num(strain.e1[f], nan=0.0)
            rgba = plt.get_cmap("Reds")(np.clip(e / (4 * th), 0, 1))
            rgba[..., 3] = np.where(e >= th / 4, 0.75, 0.0)
            rgba[crack_classes(strain, f, th, crack_quality=c.get("crack_quality", 0.95)) == FAILED] = \
                (0.1, 0.1, 0.1, 0.85)
            self._overlay = rgba
        c0, c1, r0, r1 = where
        h = float(strain.x[1] - strain.x[0])
        j = np.round((np.linspace(c0, c1, part.shape[1]) - strain.x[0]) / h).astype(int)
        i = np.round((np.linspace(r0, r1, part.shape[0]) - strain.y[0]) / h).astype(int)
        over = self._overlay[np.ix_(np.clip(i, 0, len(strain.y) - 1), np.clip(j, 0, len(strain.x) - 1))]
        inside = ((i >= 0) & (i < len(strain.y)))[:, None] & ((j >= 0) & (j < len(strain.x)))[None, :]
        k = (over[..., 3] * inside)[..., None]
        return np.uint8(part * (1 - k) + 255 * over[..., :3] * k)

    def _draw_traces(self) -> None:
        ax, c = self.ax_map, self.editor.choose
        title = "Reference image" if c.get("strain") is None else (
            f"Strain map: red = ε₁ up to {400 * c.get('threshold', 2e-3):.2g} %, black = no match (wide crack)")
        done = []
        for p in [e.path for e in self.editors.values()] + [p for e in self.editors.values() for p in e.neighbours]:
            if not any(p is q for q in done):
                ax.plot(*p.xy.T, "-", color="#00d5e0", lw=1.5, zorder=2)
                done.append(p)
        ax.set_title(title + ", cyan = traced", fontsize=10)

    def _draw_gauges(self) -> None:
        for a in getattr(self, "_artists", []):
            a.remove()
        self._artists, self._ghost = [], {}
        add, pair = self._artists.extend, self.pair()
        for ax in (self.ax_photo, self.ax_map):
            for ed in self.editors.values():
                h, near = self._handles(ax, ed), ed in pair
                if near:
                    quality = ed.row_quality()
                    names = list(quality)
                    good = np.array([quality[n] >= ed.gauge.min_quality for n in names])
                    i = [ed.tracks.names.index(n) for n in names]
                    row = ed.tracks.xy[ed._k if ax is self.ax_photo else 0][i]
                    add(ax.plot(*row[good].T, "o", color="white", mec="black", mew=0.7, ms=3.2))
                    add(ax.plot(*row[~good].T, "x", color="#ff5a5a", ms=3.5, mew=1))
                    for s, sign in (("a", -1), ("b", 1)):
                        if np.isfinite(o := getattr(ed.gauge, s).beyond_px):
                            st = ed.station
                            at = np.array([st.x, st.y]) + sign * o * np.array([st.nx, st.ny])
                            at = at + (ed.displacement(s) if ax is self.ax_photo else 0)
                            add(ax.plot(*at, "D", color=OTHER, mec="black", ms=11))
                line = np.transpose([h["a"], h["b"]])
                add(ax.plot(*line, "-", color="yellow" if ed is self.editor else "white",
                            lw=2 if near else 1.5, path_effects=EDGE))
                add(ax.plot(*h["middle"], "s", color="white", mec="black", ms=7 if near else 4))
                for s in "ab":
                    add(ax.plot(*h[s], "o", color=COLOR[s], mec="white", mew=1.2, ms=9 if near else 5))
                    if near:
                        self._artists.append(ax.annotate(
                            s + self._prime(ed), h[s], xytext=(8, 5), textcoords="offset points",
                            color="white", weight="bold", path_effects=EDGE, annotation_clip=True, clip_on=True))
                # the name goes to the outer end, where a gauge on the other branch is not in the way
                end, start = ("a", "b") if self._prime(ed) else ("b", "a")
                d = (h[end] - h[start]) / max(np.hypot(*(h[end] - h[start])), 1e-9)
                self._artists.append(ax.annotate(
                    f"{ed.name} {'✓' if ed.gauge.ok else '⚠'}{'*' if ed.changed else ''}", h[end],
                    xytext=(14 * d[0], -20 * d[1]), textcoords="offset points", weight="bold",
                    path_effects=EDGE, ha="left" if d[0] > 0 else "right", va="center",
                    color="yellow" if ed is self.editor else "white", annotation_clip=True, clip_on=True))
            self._ghost[ax], = ax.plot([], [], "o", mfc="none", mec="yellow", ms=14)
            self._artists.append(self._ghost[ax])
        for a in self._artists:
            a.set_animated(True)

    def _draw_profile(self, ax, ed: GaugeEditor) -> None:
        """Width against the distance of each point from the crack."""
        mm, g, u = self.scale.to_mm, ed.gauge, self.unit
        ax.clear()
        offs = g.curve["offset_px"].to_numpy()
        now = mm(ed.values_px()["opening"])
        w = {s: mm(g.side_curve(s)[1]) for s in "ab"}
        every = np.concatenate([w["a"], w["b"], [now]])
        top = max(np.nanmax(every) if np.isfinite(every).any() else 0, 1e-6)
        beyond = [mm(v) for v in (g.a.beyond_px, g.b.beyond_px) if np.isfinite(v)]
        reach = max([float(mm(offs[-1])) * 1.04] + [float(v) * 1.08 for v in beyond])
        up = blended_transform_factory(ax.transData, ax.transAxes)
        other = [e for e in self.pair() if e is not ed]
        for s, sign in (("a", -1), ("b", 1)):
            side, color = getattr(g, s), COLOR[s]
            lo, hi = (float(mm(v)) for v in side.plateau_px)
            here = [float(mm(v)) for v in side.rigid_px]
            if np.isfinite(here).all():
                ax.axvspan(*sorted(sign * v for v in here), color=BAND_HERE, zorder=0)
            if side.status not in ("edge", "no_plateau", "no_match", "narrow") and np.isfinite(lo):
                ax.axvspan(*sorted((sign * lo, sign * hi)), color=BAND, zorder=0.5)
                ax.axvline(sign * lo, color=GOOD, ls="--", lw=1.2, zorder=1)
                outward = lo < 0.65 * reach                # otherwise there is no room outside
                ax.text(sign * (lo + (0.01 if outward else -0.01) * reach), 0.97, f"constant from {lo:.0f} {u}",
                        transform=up, ha="left" if (sign > 0) == outward else "right", va="top",
                        fontsize=8, color=GOOD)
            else:
                ax.text(sign * 0.5 * reach, 0.97, "no constant width", transform=up, ha="center",
                        va="top", fontsize=8, color=BAD)
            if np.isfinite(side.neighbour_px):
                x = sign * float(mm(side.neighbour_px))
                ax.axvline(x, color="#9c9c9c", lw=5, alpha=0.7, zorder=1)
                ax.text(x + sign * 0.012 * reach, 0.5, other[0].name if other else "next branch",
                        transform=up, rotation=90, ha="right" if sign < 0 else "left", va="center",
                        fontsize=9, color=MUTED)
            if np.isfinite(side.beyond_px):
                x = sign * float(mm(side.beyond_px))
                ax.axvline(x, color=OTHER, lw=5, zorder=1)
                ax.text(x - sign * 0.015 * reach, 0.5, "another crack", transform=up, rotation=90,
                        ha="left" if sign < 0 else "right", va="center", fontsize=9, color=INK)
            ax.plot(sign * mm(offs), w[s], ".-", color=color, lw=2, ms=5, zorder=3)
            x = sign * float(mm(side.offset_px))
            if np.isfinite(now):
                ax.plot([x, x], [0, now], ":", color=color, lw=1.5, zorder=3)
                ax.plot(x, now, "o", mfc="white", mec=color, mew=2, ms=7, zorder=5)
            ax.plot(x, 0, "o", color=color, mec=INK, mew=1.2, ms=13, zorder=6)
            ax.annotate(s + self._prime(ed), (x, 0), xytext=(0, -20), textcoords="offset points",
                        ha="center", weight="bold", fontsize=11, color=INK)
        ax.axhline(0, color=INK, lw=1.5, zorder=2)
        ax.axvline(0, color=INK, lw=4, zorder=4)
        ax.set_xlim(-reach, reach)
        ax.set_ylim(min(-0.3 * top, 1.1 * np.nanmin(every) if np.isfinite(every).any() else 0), 1.3 * top)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):g}"))
        ax.set_yticks([t for t in ax.get_yticks() if 0 <= t <= 1.3 * top])
        ax.set_ylabel(f"w [{u}]", color=MUTED)
        ax.set_xlabel(f"Distance from the crack [{u}]", color=MUTED, labelpad=1)
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        move = [s for s in "ab" if getattr(g, s).status in ("short", "bad_point")]
        ax.set_title(f"{ed.name}:  w = {now:.2f} {u}" + ("   – drag " + " and ".join(
                     s + self._prime(ed) for s in move) + " into the green part" if move else ""), fontsize=11,
                     weight="bold" if ed is self.editor else "normal", loc="left")

    def _draw_profiles(self) -> None:
        pair = self.pair()
        boxes = [(0.57, 0.50, 0.42, 0.46)] if len(pair) == 1 else [
            (0.57, 0.765, 0.42, 0.20), (0.57, 0.485, 0.42, 0.20)]
        for i, ax in enumerate(self.ax_profile):
            ax.set_visible(i < len(pair))
            if i < len(pair):
                ax.set_position(boxes[i])
                self._draw_profile(ax, pair[i])
            else:                                          # out of the way of the mouse
                ax.set_position((0.999, 0.999, 0.0005, 0.0005))

    def branch_text(self) -> str:
        """Both branches against the opening across them, or an empty string."""
        pair, mm, u = self.pair(), self.scale.to_mm, self.unit
        if len(pair) < 2:
            return ""
        first, second = pair
        if first.whole is None:
            return "The line of the first gauge does not reach the other branch"
        st = station_opposite(second.name, first.station, second.path,
                              float(first.candidates.offsets_px[-1]) + first.candidates.subset)
        apart = np.hypot(st.x - second.station.x, st.y - second.station.y)
        if apart > first.candidates.subset:
            return (f"{second.name} is {mm(apart):.0f} {u} away from the line of {first.name}: they cannot be "
                    f"compared.\nMove the white square of {first.name}, and {second.name} follows")
        c = {k: mm(v) for k, v in first.compare(second).items()}
        s = [mm(inner_spread_px(e.gauge)) for e in pair]
        spread = " / ".join("?" if np.isnan(v) else f"{v:.2f}" for v in s)
        return (f"Across both branches {c['whole']:.2f} = {first.name} {c['this']:.2f} + {second.name} "
                f"{c['other']:.2f} + between them {c['between']:.2f} {u}, along the line of {first.name}.\n"
                f"Total: {first.whole.status}. Moving an inner point between the cracks changes w by up "
                f"to {spread} {u}")

    def instructions(self) -> list[str]:
        """What is wrong with the active gauge and what to do about it, in plain words."""
        ed, g, u = self.editor, self.editor.gauge, self.unit
        mm = lambda v: f"{self.scale.to_mm(v):.0f} {u}"    # noqa: E731
        move, decide = [], []
        for s in "ab":
            side, p = getattr(g, s), s + self._prime(ed)
            lo, hi = side.plateau_px
            if side.status == "short":
                move.append(f"Drag {p} further from the crack, into the green part ({mm(lo)} to {mm(hi)}). Where it "
                            f"is now, the width differs by up to {self.scale.to_mm(side.missed_px):.2f} {u}.")
            elif side.status == "bad_point":
                move.append(f"Drag {p} to another place in the green part: the image does not match well at this point.")
            row = side.row_status
            if row == "crack_beyond":
                decide.append(f"There is another crack about {mm(side.beyond_px)} away on side {p} (yellow in the pictures "
                              "and the diagram). This gauge does not measure it, and dragging does not change that. "
                              "Is it a separate crack? Then the gauge is good: say so under Reason and press Accept. "
                              "Is it a branch of this crack? Then the width is only a part of the total, "
                              "and the other branch needs a gauge too.")
            elif row == "lost_beyond":
                decide.append(f"Beyond {mm(hi)} on side {p} the image does not match (red crosses). Look there on the photo. "
                              "No crack? Say so under Reason and press Accept. A crack? Then the width may be "
                              "only a part of the total.")
            elif row == "edge":
                decide.append(f"Side {p} is too short: the surface ends before a constant width can be shown. Move the gauge "
                              "along the crack with the white square, or give a Reason and press Accept.")
            elif row in ("no_plateau", "no_match"):
                why = "the width keeps changing" if row == "no_plateau" else "too few points match"
                decide.append(f"No constant width on side {p}: {why}. Move the gauge along the crack with the "
                              "white square, or give a Reason and press Accept.")
            elif row == "narrow":
                decide.append(f"The other branch is too close on side {p} to show a constant width. Move the gauge with the "
                              "white square to where the branches are further apart, or give a Reason and press Accept.")
        if g.direction_by_hand:
            decide.append("The direction was set by hand, and that is never confirmed. Press Lock direction to return to the "
                          "traced direction, or give a Reason and press Accept.")
        return move + decide

    def _draw_text(self) -> None:
        ed, g, mm, u = self.editor, self.editor.gauge, self.scale.to_mm, self.unit
        settled = not ed.changed and (g.ok or ed.record.accepted)
        todo = self.instructions()
        if g.ok:
            head, color = f"✓ {g.status}", GOOD
        elif settled:
            head, color = "✓ accepted by you, but not confirmed by the checks", INK
        else:
            head, color = "⚠ not confirmed", BAD
        if ed.changed:
            head += "   (not saved yet)"
        elif ed.name in self.records:
            head += "   (saved)"
        self.text[0].set_text(f"{ed.name}: {head}")
        self.text[0].set_color(color)

        lines = textwrap.wrap("▶ " + self.note, 105) if self.note else []
        if settled:
            lines.append("Nothing more to do for this gauge.")
            title = "The checks do not confirm it because of this:"
            todo = [f"Side {s + self._prime(ed)}: {p}" for s in "ab"
                    for p in getattr(g, s).problems(self.scale.mm_per_px, u)]
            if g.direction_by_hand:
                todo.append("The direction was set by hand")
        else:
            title = "What to do:"
        if g.ok and ed.changed:
            todo = ["The points are well placed. Give a Reason and press Accept to save them."]
        if todo:
            lines.append(title)
            for t in todo:
                lines += textwrap.wrap("• " + t, 105, subsequent_indent="   ")
        if not ed.complete:
            lines.append("Only some images are checked so far. Accept checks all of them first.")
        self.text[2].set_text("\n".join(lines))

        v = {n: mm(x) for n, x in ed.values_px().items()}
        line = f"Opening {v['opening']:.2f} {u}"
        if ed.by_hand:
            line += f"   (perpendicular to the traced crack {v['across_trace']:.2f} {u})"
        slip = f"{v['slip']:.2f} {u}" if np.isfinite(v["slip"]) else "cannot be shown"
        state = ("unlocked" if ed.unlocked else "locked") + (", set by hand" if ed.by_hand else
                                                             ", perpendicular to the traced crack")
        self.text[1].set_text(f"{line},  slip at the crack {slip}\nDirection "
                              f"{direction_deg(ed.station):.0f}° – {state}\n" + self.branch_text())
        # the instructions come first, and the values follow them
        y = 0.396
        row = 1.25 / 72 / self.fig.get_figheight()         # height of a line per point of font size
        self.text[2].set_position((0.555, y))
        self.text[1].set_position((0.555, y - (len(lines) * self.text[2].get_size() + 7) * row))
        label = self.buttons["Unlock direction"].label
        if label.get_text() != (now := "Lock direction" if ed.unlocked else "Unlock direction"):
            label.set_text(now)
            self._background = None                        # the buttons are part of it

    def draw(self) -> None:
        if self._photo_of is not None and self._photo_of != self.editor.gauge.check_image:
            self._draw_pictures()
            self._background = None
        self._photo_of = self.editor.gauge.check_image
        self._draw_gauges()
        self._draw_profiles()
        self._draw_text()
        self._refresh()


def adjust_gauges(editors, scale: Scale | None = None, active: str | None = None,
                  on_accept=None) -> dict[str, GaugeRecord]:
    """Open the window, wait until it is closed, and return the accepted gauges by name."""
    w = GaugeWindow(editors, scale, active, on_accept)
    if getattr(w.fig.canvas, "required_interactive_framework", None) is None:
        plt.close(w.fig)
        raise RuntimeError(f"The matplotlib backend {plt.get_backend()!r} cannot open a window. "
                           "Use for example matplotlib.use('TkAgg')")
    plt.show(block=True)
    return w.records


def adjust_gauge(editor: GaugeEditor, scale: Scale | None = None) -> GaugeRecord | None:
    """As ``adjust_gauges`` for a single gauge; None if it was not accepted."""
    return adjust_gauges(editor, scale).get(editor.name)
