"""Adjusting crack gauges by hand, and the file that keeps the decisions.

Automatic placement (``autogauge.py``) runs first. Where it cannot confirm a gauge, a person
who sees the crack may do better. ``GaugeEditor`` holds the state of such an adjustment
without drawing anything; ``gauge_window.py`` is one window on top of it.

Three rules keep an adjusted gauge honest:

* The status is always the result of the checks. A gauge can be *accepted* although it is
  not confirmed, with a reason, but nothing here sets the status itself. A status read from
  a file is only compared with a new check.
* The checks look at the whole row of points out to the original search distance. Making
  a gauge shorter therefore cannot make it pass.
* The width is the opening perpendicular to the traced crack. A direction set by hand can be
  accepted but is never confirmed.
"""

from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..engine.base import Engine, PointTracks
from .autogauge import (AutoGauge, GaugeCandidates, GaugeStation, check_gauge, choose_gauge,
                        gauge_candidates)
from .cracks import CrackPath

FORMAT = 1
MAX_DEVIATION_DEG = 2.0    # a saved "traced" direction may differ this much from a new trace


def gauge_points(station: GaugeStation, a_px: float, b_px: float) -> tuple[np.ndarray, np.ndarray]:
    """Reference positions of points a and b."""
    c, n = np.array([station.x, station.y]), np.array([station.nx, station.ny])
    return c - a_px * n, c + b_px * n


def direction_deg(station: GaugeStation) -> float:
    """Direction of a gauge, counter-clockwise on screen from the x axis, 0 … 180°."""
    return float(np.degrees(np.arctan2(-station.ny, station.nx)) % 180)


def _deviation_deg(station: GaugeStation, path: CrackPath) -> float:
    nx, ny = path.normal[path.nearest(station.x, station.y)]
    return float(np.degrees(np.arccos(min(1.0, abs(nx * station.nx + ny * station.ny)))))


def _crossing(a, b, path: CrackPath, near) -> np.ndarray | None:
    """Where the line from a to b crosses the traced crack, closest to ``near``."""
    a, d = np.asarray(a, float), np.subtract(b, a)
    p, q = path.xy[:-1], path.xy[1:]
    ok = np.isfinite(p[:, 0]) & np.isfinite(q[:, 0])
    p, e = p[ok], (q - p)[ok]
    det = e[:, 0] * d[1] - e[:, 1] * d[0]
    with np.errstate(divide="ignore", invalid="ignore"):
        r = a - p
        t = (e[:, 0] * r[:, 1] - e[:, 1] * r[:, 0]) / -det    # along a–b
        s = (d[0] * r[:, 1] - d[1] * r[:, 0]) / -det          # along the crack
    hit = np.flatnonzero((t > 0) & (t < 1) & (s >= 0) & (s <= 1))
    if not hit.size:
        return None
    xy = a + t[hit, None] * d
    return xy[np.argmin(np.hypot(*(xy - near).T))]


@dataclass
class GaugeRecord:
    """One gauge as it is saved. Coordinates in the images that were tracked."""

    name: str
    placement: str                       # "automatic" or "manual"
    status: str                          # from the checks, never from the user
    reason: str = ""                     # given by the user
    status_reasons: list[str] = field(default_factory=list)
    accepted: bool = False               # accepted by the user although not confirmed
    direction: str = "traced"            # "traced" (perpendicular to the crack) or "manual"
    deviation_deg: float = 0.0
    station: GaugeStation | None = None
    a_px: float = np.nan
    b_px: float = np.nan
    original_station: GaugeStation | None = None
    original_a_px: float = np.nan
    original_b_px: float = np.nan
    original_status: str = ""
    subset: int = 0
    max_offset_px: float = np.nan
    note_for: str | None = None          # this value is only a note to another gauge

    @classmethod
    def from_auto(cls, g: AutoGauge, station: GaugeStation, candidates: GaugeCandidates,
                  max_offset_px: float, note_for: str | None = None) -> "GaugeRecord":
        """Record of a gauge that nobody has changed."""
        return cls(g.name, "automatic", g.status, "", g.reasons, False,
                   "manual" if g.direction_by_hand else "traced", g.deviation_deg,
                   station, g.a.offset_px, g.b.offset_px, station, g.a.offset_px, g.b.offset_px,
                   g.status, candidates.subset, max_offset_px, note_for)


def _points_dict(station, a_px, b_px, to_full):
    pts = dict(zip("ab", gauge_points(station, a_px, b_px))) | {"crack": (station.x, station.y)}
    return {n: ([round(float(v), 9) for v in to_full(np.asarray(p, float))]
                if np.isfinite(p).all() else None) for n, p in pts.items()} | {
                    "direction_deg": round(direction_deg(station), 2),
                    "normal": [round(station.nx, 12), round(station.ny, 12)]}


def _from_points(name, d, to_crop):
    c = to_crop(np.array(d["crack"], float))
    n = np.array(d["normal"], float)
    n /= np.hypot(*n)
    off = []
    for side, sign in (("a", -1), ("b", 1)):
        if d[side] is None:
            off.append(np.nan)
            continue
        v = to_crop(np.array(d[side], float)) - c
        if abs(v[0] * n[1] - v[1] * n[0]) > 0.5 or sign * (v @ n) <= 0:
            raise ValueError(f"{name}: point {side} does not lie on the line of the gauge. "
                             "Adjust the gauge in the window instead of editing the file")
        off.append(float(sign * (v @ n)))
    return GaugeStation(name, float(c[0]), float(c[1]), float(n[0]), float(n[1])), *off


def save_gauges(records: dict[str, GaugeRecord], path: str | Path, reference_image: str,
                to_full=lambda p: p) -> None:
    """Write the gauges as JSON. ``to_full`` is ``ImageSequence.to_full`` for cropped images."""
    out = {}
    for r in records.values():
        out[r.name] = {
            "placement": r.placement, "reason": r.reason, "status": r.status,
            "status_reasons": r.status_reasons, "accepted_unconfirmed": r.accepted,
            "direction": r.direction, "deviation_deg": round(r.deviation_deg, 2),
            "original": _points_dict(r.original_station, r.original_a_px, r.original_b_px, to_full)
            | {"status": r.original_status},
            "adjusted": (_points_dict(r.station, r.a_px, r.b_px, to_full)
                         if r.placement == "manual" else None),
            "subset_px": r.subset, "max_offset_px": r.max_offset_px, "note_for": r.note_for}
    doc = {"format": FORMAT, "reference_image": reference_image,
           "coordinates": "full-image px in the reference image, x right, y down; "
                          "direction counter-clockwise from the x axis",
           "note": "The status is a record. It is checked again whenever the file is used.",
           "gauges": out}
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")               # never leave half a file behind
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def load_gauges(path: str | Path, reference_image: str, to_crop=lambda p: p) -> dict[str, GaugeRecord]:
    """Read ``save_gauges``. ``to_crop`` is ``ImageSequence.to_crop`` for cropped images."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("format") != FORMAT:
        raise ValueError(f"{path}: unknown format {doc.get('format')!r}")
    if doc["reference_image"] != reference_image:
        raise ValueError(f"{path} belongs to reference image {doc['reference_image']}, "
                         f"not {reference_image}: the points would be in the wrong place")
    out = {}
    for name, d in doc["gauges"].items():
        st0, a0, b0 = _from_points(name, d["original"], to_crop)
        st, a, b = _from_points(name, d["adjusted"], to_crop) if d["adjusted"] else (st0, a0, b0)
        out[name] = GaugeRecord(
            name, d["placement"], d["status"], d["reason"], list(d["status_reasons"]),
            bool(d["accepted_unconfirmed"]), d["direction"], float(d["deviation_deg"]),
            st, a, b, st0, a0, b0, d["original"]["status"], int(d["subset_px"]),
            float(d["max_offset_px"]), d["note_for"])
    return out


@dataclass
class PlacedGauges:
    """Result of ``place_gauges``: gauges and records by name, and what they came from."""

    gauges: dict[str, AutoGauge]
    records: dict[str, GaugeRecord]
    candidates: GaugeCandidates
    tracks: PointTracks


def place_gauges(engine: Engine, images, stations: list[GaugeStation], max_offset_px: float,
                 path: CrackPath, saved: dict[str, GaugeRecord] | None = None,
                 notes: dict[str, str] | None = None, subset: int | None = None,
                 spacing_px: float | None = None, roi=None, mask=None, track=None,
                 **choose) -> PlacedGauges:
    """Gauges from the saved file where it has them, automatic ones elsewhere. No window.

    A saved gauge keeps its points and is checked again. If its status is no longer the saved
    one, the new status counts and a warning is given.

    notes  : {gauge: main gauge} for values that only comment on another gauge
    track  : ``track(points) -> PointTracks``, instead of ``engine.track_points(images, …)``,
             for example to keep the result between runs
    choose : as for ``choose_gauge`` (``required_images`` instead of ``images``)
    """
    saved, notes = saved or {}, notes or {}
    subset = subset or getattr(engine, "subset", None)
    if not subset:
        raise ValueError("Give the subset size used by the engine")
    if "required_images" in choose:
        choose["images"] = choose.pop("required_images")
    used = []
    for st in stations:
        r = saved.get(st.name)
        if r is None or not (np.isfinite(r.a_px) and np.isfinite(r.b_px)):
            used.append(st)
            continue
        if r.subset != subset:
            raise ValueError(f"{st.name} was saved with subset {r.subset}, not {subset}: "
                             "adjust it again, or remove it from the file")
        if r.max_offset_px > max_offset_px:
            raise ValueError(f"{st.name} was checked out to {r.max_offset_px:g} px. A search of only "
                             f"{max_offset_px:g} px could miss a branch that was seen then")
        used.append(r.station)
    cand = gauge_candidates(used, subset, max_offset_px, spacing_px, roi, mask)
    tracks = track(cand.points) if track else engine.track_points(images, cand.points)

    gauges, records = {}, {}
    for given, st in zip(stations, used):
        r = saved.get(st.name)
        if r is None or st is given:
            g = choose_gauge(tracks, cand, st, **choose)
            _judge_direction(g, st, path, by_hand=False)
            rec = GaugeRecord.from_auto(g, st, cand, max_offset_px, notes.get(st.name))
        else:
            g = check_gauge(tracks, cand, st, r.a_px, r.b_px, **choose)
            for side, want in ((g.a, r.a_px), (g.b, r.b_px)):
                if abs(side.offset_px - want) > 0.5:
                    raise ValueError(f"{st.name}: the saved point is not among the candidates, so the "
                                     "search settings have changed: adjust it again")
            g.manual = r.placement == "manual"
            if np.hypot(*(path.xy[path.nearest(st.x, st.y)] - (st.x, st.y))) > subset:
                raise ValueError(f"{st.name}: the saved gauge is not on this traced crack")
            _judge_direction(g, st, path, by_hand=r.direction != "traced")
            rec = GaugeRecord(**{**vars(r), "status": g.status, "status_reasons": g.reasons,
                                 "accepted": r.accepted and not g.ok,
                                 "direction": "manual" if g.direction_by_hand else "traced",
                                 "deviation_deg": g.deviation_deg,
                                 "max_offset_px": max_offset_px})
            if g.status != r.status:
                warnings.warn(f"{st.name} was saved as {r.status}, but is now {g.status}. "
                              f"Look at it again.\n{g.message}", stacklevel=2)
        gauges[st.name], records[st.name] = g, rec
    return PlacedGauges(gauges, records, cand, tracks)


def _judge_direction(g: AutoGauge, station: GaugeStation, path: CrackPath, by_hand: bool) -> None:
    g.deviation_deg = _deviation_deg(station, path)
    g.direction_by_hand = by_hand or g.deviation_deg > MAX_DEVIATION_DEG


class _Part:
    """The images around one gauge only, so that tracking a few points again is quick."""

    def __init__(self, images, box):
        self.images, (self.x0, self.y0, self.x1, self.y1) = images, box

    def __len__(self):
        return len(self.images)

    def __getitem__(self, i):
        return self.images[i][self.y0:self.y1, self.x0:self.x1]


class _Chosen:
    """Some images of a sequence; ``keep`` holds them in memory."""

    def __init__(self, images, index, keep: bool):
        self.images, self.index, self.keep, self._kept = images, list(index), keep, {}

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        if i in self._kept:
            return self._kept[i]
        img = self.images[self.index[i]]
        if self.keep:
            self._kept[i] = img
        return img


class GaugeEditor:
    """One gauge that is being adjusted by hand. Draws nothing.

    Moving a point along the line of the gauge needs no new tracking. Moving the gauge along
    the crack, or a point after ``unlock``, does: that is first done on ``quick_images`` only
    (``complete`` is then False), and ``accept`` checks all images before it agrees.

    Every method that changes something checks the gauge again and leaves the result in
    ``gauge``. A move that is not possible raises ValueError and changes nothing.

    quick_images : indices for the quick check, starting with 0. Take the largest opening in,
                   and steps small enough for the tracking to follow (default: all).
    images, engine : only used when points have to be tracked again
    margin_px    : how far points may move during the test, for cutting out the images
    choose       : as for ``choose_gauge`` (``required_images`` instead of ``images``)
    """

    def __init__(self, engine: Engine, images, path: CrackPath, placed: PlacedGauges, name: str,
                 quick_images=None, roi=None, mask=None, margin_px: float = 100.0, **choose):
        self.engine, self.images, self.path, self.name = engine, images, path, name
        self.roi, self.mask, self.margin_px = roi, mask, margin_px
        if "required_images" in choose:
            choose["images"] = choose.pop("required_images")
        self.required = choose.pop("images", None)
        self.choose = choose
        self.record = placed.records[name]
        self._offsets = placed.candidates.offsets_px
        self._subset = placed.candidates.subset
        n = placed.tracks.xy.shape[0]
        req = range(n) if self.required is None else [int(i) % n for i in self.required]
        self._all = sorted({0, *req})
        self._quick = self._all if quick_images is None else [int(i) for i in quick_images]
        if self._quick[0] != 0 or not set(self._quick) <= set(self._all):
            raise ValueError("quick_images must start with 0 and be among the required images")
        self._quick_images = _Chosen(images, self._quick, keep=True)
        self._start = (self.record.station, self.record.a_px, self.record.b_px,
                       self.record.direction != "traced", placed.candidates, placed.tracks,
                       list(range(n)), True)
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self) -> None:
        """Back to the gauge as it was when the editor was opened."""
        st, a, b, by_hand, cand, tracks, frames, complete = self._start
        row = [self._row_end(cand, st.name, s) for s in "ab"]
        # where the automatic search found no point at all, start in the middle of the row
        a, b = (o if np.isfinite(o) else self._offsets[max(m // 2, 0)] for o, m in zip((a, b), row))
        self.unlocked = by_hand
        self._set(st, a, b, by_hand, cand, tracks, frames, complete)

    @staticmethod
    def _row_end(cand, name, side) -> int:
        n = 0
        while cand.point_name(name, side, n) in cand.points:
            n += 1
        return n - 1

    def _set(self, station, a_px, b_px, by_hand, candidates, tracks, frames, complete) -> None:
        """``frames``: which images of the sequence ``tracks`` holds."""
        required = [k for k, i in enumerate(frames) if i in self._all]
        g = check_gauge(tracks, candidates, station, a_px, b_px, images=required, **self.choose)
        g.check_image = frames[g.check_image]              # as an index of the whole sequence
        _judge_direction(g, station, self.path, by_hand)
        self.station, self.gauge, self.by_hand = station, g, g.direction_by_hand
        self.candidates, self.tracks, self.complete = candidates, tracks, complete
        self._frames = frames
        g.manual = self.changed or self.record.placement == "manual"

    @property
    def changed(self) -> bool:
        """Is this another gauge than the one the editor was opened with?"""
        st, a, b, *_ = self._start
        return self.station != st or self.a_px != a or self.b_px != b

    @property
    def _k(self) -> int:
        """Position of the check image in ``tracks``."""
        return self._frames.index(self.gauge.check_image)

    @property
    def a_px(self) -> float:
        return self.gauge.a.offset_px

    @property
    def b_px(self) -> float:
        return self.gauge.b.offset_px

    @property
    def points(self) -> dict[str, np.ndarray]:
        """Reference positions of a and b."""
        return dict(zip("ab", gauge_points(self.station, self.a_px, self.b_px)))

    def displacement(self, side: str) -> np.ndarray:
        """Movement of point a or b at the check image, zero if it was lost."""
        d = self.tracks[getattr(self.gauge, side).point]
        d = d[self._k] - d[0]
        return d if np.isfinite(d).all() else np.zeros(2)

    def row_quality(self) -> dict[str, float]:
        """Lowest match quality of the candidate points of this gauge over the required images."""
        k = [k for k, i in enumerate(self._frames) if i in self._all]
        q = np.nan_to_num(self.tracks.quality[k], nan=0.0).min(axis=0)
        return {n: float(q[self.tracks.names.index(n)]) for n in self.candidates.points
                if n.startswith(self.name + ":")}

    def values_px(self) -> dict[str, float]:
        """Opening and slip at the check image, and the opening across the traced crack."""
        d = self.tracks.displacement[self._k]
        i = [self.tracks.names.index(s.point) for s in (self.gauge.a, self.gauge.b)]
        rel = d[i[1]] - d[i[0]]
        n = self.path.normal[self.path.nearest(self.station.x, self.station.y)]
        s = np.array([self.station.nx, self.station.ny])
        n = n if n @ s >= 0 else -n
        return {"opening": float(rel @ s), "across_trace": float(rel @ n),
                "slip": float(self.gauge.slip_px(self.tracks)[self._k])}

    # ------------------------------------------------------------------ changes
    def move_point(self, side: str, x: float, y: float) -> None:
        """Move point "a" or "b" towards (x, y), reference position in px.

        Locked, it slides along the line of the gauge. Unlocked, it goes where it is put, and
        the direction of the gauge follows.
        """
        if not self.unlocked:
            st, sign = self.station, -1 if side == "a" else 1
            o = sign * ((x - st.x) * st.nx + (y - st.y) * st.ny)
            end = self._row_end(self.candidates, st.name, side)
            o = float(np.clip(o, self._offsets[0], self._offsets[end]))
            a, b = (o, self.b_px) if side == "a" else (self.a_px, o)
            self._set(st, a, b, self.by_hand, self.candidates, self.tracks, self._frames,
                      self.complete)
            return
        p = self.points
        p[side] = np.array([x, y], float)
        c = _crossing(p["a"], p["b"], self.path, (self.station.x, self.station.y))
        if c is None:
            raise ValueError("The gauge would no longer cross the traced crack")
        a, b = np.hypot(*(c - p["a"])), np.hypot(*(p["b"] - c))
        if min(a, b) < self._offsets[0]:
            raise ValueError("A point must be more than half a subset away from the crack")
        n = (p["b"] - p["a"]) / np.hypot(*(p["b"] - p["a"]))
        self._retrack(GaugeStation(self.name, *map(float, c), *map(float, n)), a, b, True)

    def move_along(self, x: float, y: float) -> None:
        """Move the whole gauge along the crack to the place closest to (x, y), in the
        direction perpendicular to the crack there."""
        self._retrack(GaugeStation.on_path(self.name, self.path, (x, y)), self.a_px, self.b_px, False)
        self.unlocked = False

    def unlock(self) -> None:
        """Let the points move freely. The direction changes only when one is moved."""
        self.unlocked = True

    def lock(self) -> None:
        """Perpendicular to the traced crack again, at the same place."""
        if self.by_hand:
            self.move_along(self.station.x, self.station.y)
        self.unlocked = False

    def check_all(self) -> None:
        """Repeat a quick check on all required images."""
        if not self.complete:
            self._retrack(self.station, self.a_px, self.b_px, self.by_hand, quick=False)

    def _retrack(self, station, a_px, b_px, by_hand, quick: bool = True) -> None:
        quick = quick and self._quick != self._all
        cand = gauge_candidates([station], self._subset, self.record.max_offset_px,
                                float(self._offsets[1] - self._offsets[0]), self.roi, self.mask)
        for side, o in (("a", a_px), ("b", b_px)):
            end = self._row_end(cand, station.name, side)
            if end < 0 or o > self._offsets[end] + 0.5 * (self._offsets[1] - self._offsets[0]):
                raise ValueError(f"Point {side} would lie outside the specimen")
        images = self._quick_images if quick else _Chosen(self.images, self._all, keep=False)
        h, w = np.shape(images[0])
        m = self.margin_px + self._subset
        xy = np.array(list(cand.points.values()))
        lo, hi = np.floor(xy.min(axis=0) - m).astype(int), np.ceil(xy.max(axis=0) + m).astype(int)
        box = max(lo[0], 0), max(lo[1], 0), min(hi[0], w), min(hi[1], h)
        t = self.engine.track_points(_Part(images, box), {
            n: (x - box[0], y - box[1]) for n, (x, y) in cand.points.items()})
        tracks = PointTracks(t.names, t.xy + np.array(box[:2], float), t.quality)
        self._set(station, a_px, b_px, by_hand, cand, tracks,
                  self._quick if quick else self._all, not quick)

    # ------------------------------------------------------------------ result
    def accept(self, reason: str = "") -> GaugeRecord:
        """Record of the gauge as it is now.

        A change by hand, or a gauge that is not confirmed, needs a reason. If only the quick
        check has been done, all images are checked first; should that change the status,
        ValueError is raised so that the user can look before accepting again.
        """
        if not self.complete:
            before = self.gauge.status
            self.check_all()
            if self.gauge.status != before:
                raise ValueError(f"With all images the gauge is {self.gauge.status}, not {before}. "
                                 "Look at it again")
        g, r, reason = self.gauge, self.record, reason.strip()
        if not reason and (self.changed or not g.ok):
            raise ValueError("Give a reason: " + ("the gauge was changed by hand" if g.ok
                                                  else "the gauge is not confirmed"))
        manual = self.changed or r.placement == "manual"
        return GaugeRecord(
            r.name, "manual" if manual else "automatic", g.status, reason, g.reasons, not g.ok,
            "manual" if g.direction_by_hand else "traced", g.deviation_deg,
            self.station, self.a_px, self.b_px, r.original_station, r.original_a_px,
            r.original_b_px, r.original_status, r.subset, r.max_offset_px, r.note_for)
