"""Crack gauges that choose their own length, and say when they cannot.

A gauge is right only if every branch of the crack lies between its two points. Good
match quality does not show this: a point on the sound wedge between two branches
matches perfectly, and the gauge then misses the second branch.

So a row of candidate points is tracked on each side of the crack. Beyond the last
branch the concrete moves as one body, and the displacement across the crack stops
changing with distance. Each side must reach such a plateau, and keep it **to the end
of the row**: a flat part followed by a step is a wedge, not the end of the crack.

A gauge set by hand (``gauge_edit.py``) goes through ``check_gauge``, which uses the same
rules and the same rows: always to the end of the search, so a shorter gauge cannot pass
by leaving the rest of the row out.

A crack that splits can also be measured branch by branch. The row of a branch gauge then
ends at the traced line of the other branch (``neighbour_px``), and its status says that it
is only one branch. Such widths belong together with the opening across all branches:
``compare_branches`` in ``gauge_edit.py`` gives what is left between them.

Rotation of the two sides hardly matters for the opening (it enters with 1 − cos θ),
but it does for the sliding (sin θ × gauge length). ``sliding_mm`` of a gauge is therefore
not the slip of the crack. ``slip_mm`` is: the movement along the crack of each side, as a
straight line through the points on its sound part, extrapolated to the crack.

The opening is measured along the direction of the gauge. If that is off by δ, the
result changes by w (1 − cos δ), plus the sliding times sin δ. The direction of a traced
crack is an average over some length, so it is least certain near a bend: there, choose
the direction yourself (``GaugeStation``) or compare a few.

Everything here works on ``PointTracks``, so any engine can be used.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from ..calib.scale import Scale
from ..engine.base import Engine, PointTracks
from .cracks import CrackPath
from .gauges import Gauge, gauge_series
from .strain import CRACKED, FAILED, StrainField, crack_classes


@dataclass(frozen=True)
class GaugeStation:
    """Place on a crack where its width is wanted: a point on it and the direction across."""

    name: str
    x: float
    y: float
    nx: float
    ny: float

    @classmethod
    def on_path(cls, name: str, path: CrackPath, near) -> "GaugeStation":
        """Station of a traced crack closest to the point ``near`` = (x, y)."""
        i = path.nearest(*near)
        return cls(name, *map(float, path.xy[i]), *map(float, path.normal[i]))


@dataclass
class GaugeCandidates:
    """Points to track. Side a lies at -normal, side b at +normal."""

    stations: list[GaugeStation]
    offsets_px: np.ndarray
    points: dict[str, tuple[float, float]]
    subset: int

    @staticmethod
    def point_name(station: str, side: str, j: int) -> str:
        return f"{station}:{side}{j:03d}"


def gauge_candidates(stations: list[GaugeStation], subset: int, max_offset_px: float,
                     spacing_px: float | None = None, roi=None,
                     mask: np.ndarray | None = None) -> GaugeCandidates:
    """Rows of points on both sides of the crack, from half a subset to ``max_offset_px``.

    ``max_offset_px`` must reach past every branch, with at least one subset to spare.
    ``roi = (x0, y0, x1, y1)`` or ``mask`` (bool image) is the specimen surface. A row ends
    where a subset would no longer lie completely on it.
    """
    half = subset // 2
    offsets = np.arange(half + 1, max_offset_px + 1e-9, spacing_px or max(subset / 6, 2.0))
    if len(offsets) < 3:
        raise ValueError("max_offset_px is too short for a gauge search")

    def on_specimen(x, y):
        if roi is not None and not (roi[0] + half <= x <= roi[2] - 1 - half
                                    and roi[1] + half <= y <= roi[3] - 1 - half):
            return False
        if mask is not None:
            i, j = int(round(y)), int(round(x))
            if i < half or j < half or i + half >= mask.shape[0] or j + half >= mask.shape[1]:
                return False
            return bool(mask[i - half:i + half + 1, j - half:j + half + 1].all())
        return True

    points = {}
    for st in stations:
        for side, sign in (("a", -1), ("b", 1)):
            for j, o in enumerate(offsets):
                x, y = st.x + sign * o * st.nx, st.y + sign * o * st.ny
                if not on_specimen(x, y):
                    break
                points[GaugeCandidates.point_name(st.name, side, j)] = (x, y)
    return GaugeCandidates(list(stations), offsets, points, subset)


@dataclass
class GaugeSide:
    """Result of the search on one side.

    status : "ok"            constant from ``plateau_px[0]`` to the end of the row
             "edge"          the specimen ends before a plateau can be shown
             "no_plateau"    the displacement still changes with distance
             "no_match"      too few points match well enough
             "lost_beyond"   constant, but the points beyond it do not match: maybe another branch
             "crack_beyond"  constant, but the strain map has a crack just past the row
             and only for a point set by hand:
             "short"         the opening still changes further out than the point
             "bad_point"     the point itself does not match well enough
             and only towards another traced branch:
             "narrow"        no constant part of one subset before that branch
    levels : earlier constant parts at the check image, as (from_px, to_px, opening_px):
             what a gauge ending there would have shown
    rigid_px : constant part at the check image that holds the point, where this side moves
             as one body; NaN if it is shorter than a subset
    missed_px : for "short", opening between the point and the end of the row, in the image
             where it is largest
    row_status : ``status`` of this side if the point itself were well placed. For "short" and
             "bad_point" it tells whether moving the point is enough.
    beyond_px : for "crack_beyond", about how far away that crack is
    """

    status: str
    point: str | None
    offset_px: float
    plateau_px: tuple[float, float]
    levels: list[tuple[float, float, float]] = field(default_factory=list)
    rigid_px: tuple[float, float] = (np.nan, np.nan)
    missed_px: float = 0.0
    neighbour_px: float = np.nan      # distance to another traced branch, where the row ends
    row_status: str = "ok"
    beyond_px: float = np.nan

    def problems(self, mm: float = 1.0, unit: str = "px") -> list[str]:
        """Everything that keeps this side from being confirmed, not only the first thing."""
        return [_REASON[s].format(hi=self.plateau_px[1] * mm, missed=self.missed_px * mm,
                                  beyond=self.beyond_px * mm, u=unit)
                for s in dict.fromkeys((self.status, self.row_status)) if s != "ok"]


_REASON = {
    "edge": "the specimen ends before a constant opening can be shown",
    "no_plateau": "the opening still changes with gauge length",
    "no_match": "too few points match",
    "lost_beyond": "points beyond {hi:.0f} {u} do not match, there may be another branch",
    "crack_beyond": "the strain map has another crack about {beyond:.0f} {u} away, just beyond the search",
    "short": "further out than this point the opening changes by up to another {missed:.2f} {u}",
    "bad_point": "this point does not match well enough",
    "narrow": "no constant opening can be shown before the next branch",
}
_ADVICE = {
    "edge": "try another place along the crack, or a smaller subset",
    "no_plateau": "look at the curve and the crack map, and decide which cracks belong together",
    "no_match": "try another place along the crack",
    "lost_beyond": "look for another branch on the photo",
    "crack_beyond": "decide whether that crack belongs to this one",
    "short": "move the point further out, or state which cracks are left out",
    "bad_point": "move the point away from the crack",
    "narrow": "measure across both branches, or where they are further apart",
}


@dataclass
class AutoGauge:
    """A chosen gauge and the evidence for it.

    curve : opening against gauge length at ``check_image`` (largest opening among the
            required images), both sides lengthened together. Look at it.
    """

    name: str
    a: GaugeSide
    b: GaugeSide
    check_image: int
    curve: pd.DataFrame
    min_quality: float
    manual: bool = False              # at least one thing was set by hand
    direction_by_hand: bool = False   # not perpendicular to the traced crack: never confirmed
    deviation_deg: float = 0.0        # from the perpendicular to the traced crack

    @property
    def ok(self) -> bool:
        return self.a.status == "ok" and self.b.status == "ok" and not self.direction_by_hand

    @property
    def one_branch(self) -> bool:
        """Does the gauge leave another traced branch to another gauge?"""
        return bool(np.isfinite([self.a.neighbour_px, self.b.neighbour_px]).any())

    @property
    def status(self) -> str:
        if not self.ok:
            return "not confirmed"
        return "confirmed, one branch" if self.one_branch else "confirmed"

    @property
    def reasons(self) -> list[str]:
        """Why the gauge is not confirmed; empty if it is."""
        out = [f"side {n}: {p}" for n, s in (("a", self.a), ("b", self.b)) for p in s.problems()]
        if self.direction_by_hand:
            out.append(f"the direction was set by hand, {self.deviation_deg:.1f}° from the "
                       "perpendicular to the traced crack")
        return out

    @property
    def length_px(self) -> float:
        return self.a.offset_px + self.b.offset_px

    @property
    def message(self) -> str:
        return self.describe()

    def describe(self, scale: Scale | None = None) -> str:
        """Result of the checks in words, in mm if a scale is given."""
        mm, u = (scale or Scale.identity()).mm_per_px, "px" if scale is None else "mm"
        out = [f"{self.name}: " + ("ok" if self.ok else "not confirmed")
               + (", one branch only" if self.one_branch else "")
               + (" (set by hand)" if self.manual else "")]
        for label, side in (("a", self.a), ("b", self.b)):
            if side.status == "ok":
                end = ("the end of the search at" if np.isnan(side.neighbour_px) else
                       f"the next branch, {side.neighbour_px * mm:.0f} {u} away; last point at")
                out.append(f"  side {label}: constant from {side.plateau_px[0] * mm:.0f} {u} to {end} "
                           f"{side.plateau_px[1] * mm:.0f} {u}")
            else:
                out += [f"  side {label}: NOT CONFIRMED: {p}" for p in side.problems(mm, u)]
            for lo, hi, w in side.levels:
                out.append(f"    a point {lo * mm:.0f}–{hi * mm:.0f} {u} away would give only "
                           f"{w * mm:.2f} {u} opening")
        if self.direction_by_hand:
            out.append(f"  NOT CONFIRMED: {self.reasons[-1]}")
        if not self.ok and not self.manual:
            todo = dict.fromkeys(_ADVICE[s.status] for s in (self.a, self.b) if s.status != "ok")
            out.append("  Recommended: adjust this gauge by hand (gauge_window.adjust_gauge) – "
                       + "; ".join(todo))
        return "\n".join(out)

    def side_curve(self, side: str) -> tuple[np.ndarray, np.ndarray]:
        """(length_px, opening_px) at ``check_image`` when only this side is lengthened.

        The other point stays where it is, so the curve passes through the present gauge.
        """
        other = self.b if side == "a" else self.a
        offs = self.curve["offset_px"].to_numpy()
        if other.point is None:
            return offs + np.nan, offs + np.nan
        j = int(np.argmin(np.abs(offs - other.offset_px)))
        fixed = self.curve["b_px" if side == "a" else "a_px"].to_numpy()[j]
        p = self.curve[f"{side}_px"].to_numpy()
        return offs + other.offset_px, (fixed - p if side == "a" else p - fixed)

    def gauge(self, allow_unconfirmed: bool = False) -> Gauge:
        if self.a.point is None or self.b.point is None:
            raise ValueError(f"No usable gauge.\n{self.message}")
        if not (self.ok or allow_unconfirmed):
            raise ValueError(f"The gauge may miss a part of the crack.\n{self.message}")
        return Gauge(self.name, self.a.point, self.b.point)

    def series(self, tracks: PointTracks, scale: Scale | None = None,
               allow_unconfirmed: bool = False) -> pd.DataFrame:
        """``gauge_series`` of the chosen gauge; NaN from the first untrusted image on.

        ``opening_mm`` is the width of the crack and ``slip_mm`` its slip, both in the
        direction of the gauge. ``slip_mm`` is NaN where a side has no constant part of at
        least one subset to extrapolate from, or has to be extrapolated by more than twice
        the length of that part.
        """
        df = gauge_series(tracks, self.gauge(allow_unconfirmed), scale)
        df["slip_mm"] = self.slip_px(tracks) * (scale or Scale.identity()).mm_per_px
        lost = np.cumsum(~(df["quality"].to_numpy() >= self.min_quality)) > 0
        df.loc[lost, [c for c in df.columns if c not in ("image", "quality")]] = np.nan
        df["confirmed"] = self.ok
        return df

    def slip_px(self, tracks: PointTracks, images=None) -> np.ndarray:
        """Movement of side b along the crack relative to side a, at the crack, per image
        (or only for ``images``, positions in ``tracks``)."""
        images = np.arange(tracks.xy.shape[0]) if images is None else np.atleast_1d(images)
        d = tracks[self.b.point][0] - tracks[self.a.point][0]
        along = np.array([-d[1], d[0]]) / np.hypot(*d)     # as sliding_mm in gauge_series
        index = {n: i for i, n in enumerate(tracks.names)}
        offs = self.curve["offset_px"].to_numpy()
        at_crack = []
        for side, s, sign in (("a", self.a, -1), ("b", self.b, 1)):
            lo, hi = s.rigid_px
            use = [(sign * o, index[n]) for j, o in enumerate(offs) if lo <= o <= hi
                   and (n := GaugeCandidates.point_name(self.name, side, j)) in index]
            out = np.full(len(images), np.nan)
            if use:
                x, i = np.array([u[0] for u in use]), [u[1] for u in use]
                y = (tracks.xy[np.ix_(images, i)] - tracks.xy[0, i]) @ along
                q = tracks.quality[np.ix_(images, i)]
                for k in range(len(out)):
                    good = (q[k] >= self.min_quality) & np.isfinite(y[k])
                    # rows may lose points in later images; half of the part must remain
                    if (good.sum() >= 4 and np.ptp(x[good]) >= 0.5 * (hi - lo)
                            and np.abs(x[good]).min() <= 2 * np.ptp(x[good])):
                        out[k] = np.polyfit(x[good], y[k, good], 1)[1]
            at_crack.append(out)
        return at_crack[1] - at_crack[0]


def _levels(offsets, p, usable, tol, min_len):
    """Constant parts (first, last index) along one row at one image."""
    out, i, n = [], 0, len(p)
    while i < n:
        if not usable[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and usable[j + 1] and np.ptp(p[i:j + 2]) <= 2 * tol:
            j += 1
        if offsets[j] - offsets[i] >= min_len:
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def choose_gauge(tracks: PointTracks, candidates: GaugeCandidates, station: GaugeStation,
                 images=None, min_quality: float = 0.9, tol_px: float = 0.1,
                 tol_rel: float = 0.02, plateau_px: float | None = None,
                 strain: StrainField | None = None, strain_image: int = -1,
                 threshold: float = 2e-3, look_ahead_px: float | None = None,
                 crack_quality: float | None = 0.95,
                 fixed_px: tuple[float | None, float | None] = (None, None),
                 neighbour_px: tuple[float, float] = (np.nan, np.nan)) -> AutoGauge:
    """Shortest gauge at ``station`` that contains the whole crack.

    images      : indices of the images in which the gauge must hold (default all). Include
                  the largest opening of interest – a branch may open late.
    min_quality : both points must reach this ZNCC in all these images
    tol_px, tol_rel : a side is constant while its displacement across the crack stays
                  within ± max(tol_px, tol_rel × opening) of the median. It has to cover the
                  noise and the strain of the sound concrete, not a hairline branch.
    plateau_px  : shortest part that counts as constant (default one subset)
    strain      : if given, the strain map ``strain_image`` is searched for cracks up to
                  ``look_ahead_px`` (default two subsets) beyond the end of the rows.
                  Without it, a search that ends on a wedge cannot be recognised.
    threshold, crack_quality : as in ``crack_map``, for that search
    fixed_px    : distances of points a and b from the crack, if they are given and only
                  have to be checked – see ``check_gauge``
    neighbour_px : distance on side a and b to another *traced* branch that has a gauge of
                  its own; that side is judged only up to there
    """
    offs, subset = candidates.offsets_px, candidates.subset
    need = float(subset if plateau_px is None else plateau_px)
    k_req = np.arange(tracks.xy.shape[0])[slice(None) if images is None else np.asarray(images)]
    k_req = np.atleast_1d(k_req)
    nrm = np.array([station.nx, station.ny])
    disp, index = tracks.displacement, {n: i for i, n in enumerate(tracks.names)}

    rows, matched = {}, {}
    stop = {s: v if np.isfinite(v) else np.inf for s, v in zip("ab", neighbour_px)}
    for side in "ab":
        p, good = np.full((len(k_req), len(offs)), np.nan), np.zeros(len(offs), bool)
        n = 0
        for j in range(len(offs)):
            i = index.get(candidates.point_name(station.name, side, j))
            if i is None:
                break
            p[:, j] = disp[k_req, i] @ nrm
            good[j] = bool(np.all(tracks.quality[k_req, i] >= min_quality)
                           and np.all(np.isfinite(p[:, j])))
            n = j + 1
        matched[side] = good.copy()
        good[offs >= stop[side]] = False
        rows[side] = (p, good, n)

    def outer(side):
        p, good, _ = rows[side]
        j = np.flatnonzero(good)[-3:]
        return np.median(p[:, j], axis=1) if j.size else np.zeros(len(k_req))

    far = {s: outer(s) for s in "ab"}
    w = far["b"] - far["a"]                                # opening of the longest gauge
    tol = np.maximum(tol_px, tol_rel * np.abs(w))
    kc = int(np.argmax(np.abs(w)))

    def crack_beyond(sign, n):                             # about how far away it is, or NaN
        if strain is None:
            return np.nan
        ahead = 2 * subset if look_ahead_px is None else look_ahead_px
        h = float(strain.x[1] - strain.x[0])
        o = np.arange(offs[n - 1], offs[n - 1] + ahead + h / 2, h / 2)
        c = np.round((station.x + sign * o * nrm[0] - strain.x[0]) / h).astype(int)
        r = np.round((station.y + sign * o * nrm[1] - strain.y[0]) / h).astype(int)
        inside = (c >= 0) & (c < len(strain.x)) & (r >= 0) & (r < len(strain.y))
        cls = crack_classes(strain, strain_image, threshold,
                            crack_quality=crack_quality)[r[inside], c[inside]]
        hit = (cls == CRACKED) | (cls == FAILED)
        return float(o[inside][hit].mean()) if hit.any() else np.nan

    def side_result(side, fixed):
        p, good, n = rows[side]
        sign = -1 if side == "a" else 1
        idx = np.flatnonzero(good)
        if n and stop[side] > offs[n - 1] + need:          # the row does not get that far
            stop[side] = np.inf
        neighbour = stop[side] if np.isfinite(stop[side]) else np.nan
        at, name = None, None
        if fixed is not None:
            if n == 0:
                raise ValueError(f"{station.name}: no room for a point on side {side}")
            at = int(np.argmin(np.abs(offs[:n] - fixed)))
            name = candidates.point_name(station.name, side, at)
        if idx.size < 2:
            status = "edge" if n < len(offs) else "no_match"
            return GaugeSide(status, name, np.nan if at is None else float(offs[at]),
                             (np.nan, np.nan), neighbour_px=neighbour, row_status=status)
        # the longest part, counted from the far end, in which nothing changes
        first = idx[-1]
        for j0 in idx:
            run = p[:, idx[idx >= j0]]
            if np.all(np.abs(run - np.median(run, axis=1, keepdims=True)) <= tol[:, None]):
                first = j0
                break
        lo, hi = float(offs[first]), float(offs[idx[-1]])
        levels, parts = [], _levels(offs, p[kc], good, tol[kc], need)
        for i, j in parts:
            if j < first:
                here = np.median(p[kc, i:j + 1])
                w_here = (here - far["a"][kc]) if side == "b" else (far["b"][kc] - here)
                levels.append((float(offs[i]), float(offs[j]), float(w_here)))
        # half a subset further than needed, to stay clear of the crack
        clear = idx[offs[idx] >= lo + subset // 2]
        pick = clear[0] if hi - lo >= need and clear.size else idx[-1]
        beyond = np.nan
        if np.isfinite(stop[side]):
            # subsets that touch the next branch do not match, and that is expected
            if hi - lo < need:
                status = "narrow"
            elif stop[side] - hi > 2 * subset:
                status = "lost_beyond"
            else:
                status = "ok"
        elif hi - lo < need:
            status = "edge" if n < len(offs) else "no_plateau"
        elif n - 1 - idx[-1] >= 2:
            status = "lost_beyond"
        elif np.isfinite(beyond := crack_beyond(sign, n)):
            status = "crack_beyond"
        else:
            status = "ok"
        missed, row_status = 0.0, status
        if at is not None:
            pick = at
            if at < first:
                status = "short"
                missed = float(np.max(np.abs(p[:, at] - far[side])))
            if not good[at]:
                status = "bad_point"
        # at the largest opening, not over all images: small early movements near the crack
        # would leave only its far end, too short to extrapolate the slip from
        rigid = next(((float(offs[i]), float(offs[j])) for i, j in parts if i <= pick <= j),
                     (np.nan, np.nan))
        return GaugeSide(status, candidates.point_name(station.name, side, int(pick)),
                         float(offs[pick]), (lo, hi), levels, rigid, missed, neighbour,
                         row_status, beyond)

    pa, pb, ga, gb = rows["a"][0], rows["b"][0], matched["a"], matched["b"]
    both = ga & gb
    curve = pd.DataFrame({
        "offset_px": offs, "length_px": 2 * offs,
        "opening_px": np.where(both, pb[kc] - pa[kc], np.nan),
        "a_px": np.where(ga, pa[kc], np.nan), "b_px": np.where(gb, pb[kc], np.nan)})
    return AutoGauge(station.name, side_result("a", fixed_px[0]), side_result("b", fixed_px[1]),
                     int(k_req[kc]), curve, min_quality)


def check_gauge(tracks: PointTracks, candidates: GaugeCandidates, station: GaugeStation,
                a_px: float, b_px: float, **choose) -> AutoGauge:
    """Check a gauge whose points are given, by the rules of ``choose_gauge``.

    a_px, b_px : distances of the two points from the crack; the nearest candidates are used
    choose     : as for ``choose_gauge``
    """
    g = choose_gauge(tracks, candidates, station, fixed_px=(a_px, b_px), **choose)
    g.manual = True
    return g


def auto_gauges(engine: Engine, images, stations: list[GaugeStation], max_offset_px: float,
                subset: int | None = None, spacing_px: float | None = None, roi=None,
                mask: np.ndarray | None = None, **choose) -> tuple[list[AutoGauge], PointTracks]:
    """Track candidates for all stations at once and choose a gauge at each.

    ``subset`` defaults to the one of the engine. Further arguments go to ``choose_gauge``
    (its ``images`` is called ``required_images`` here).
    """
    subset = subset or getattr(engine, "subset", None)
    if not subset:
        raise ValueError("Give the subset size used by the engine")
    if "required_images" in choose:
        choose["images"] = choose.pop("required_images")
    cand = gauge_candidates(stations, subset, max_offset_px, spacing_px, roi, mask)
    tracks = engine.track_points(images, cand.points)
    return [choose_gauge(tracks, cand, st, **choose) for st in stations], tracks
