"""Crack gauges that choose their own length, and say when they cannot.

A gauge is right only if every branch of the crack lies between its two points. Good
match quality does not show this: a point on the sound wedge between two branches
matches perfectly, and the gauge then misses the second branch.

So a row of candidate points is tracked on each side of the crack. Beyond the last
branch the concrete moves as one body, and the displacement across the crack stops
changing with distance. Each side must reach such a plateau, and keep it **to the end
of the row**: a flat part followed by a step is a wedge, not the end of the crack.

Rotation of the two sides hardly matters for the opening (it enters with 1 − cos θ),
but it does for the sliding (sin θ × gauge length). Do not read ``sliding_mm`` of a long
gauge as slip of the crack.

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
    levels : earlier constant parts at the check image, as (from_px, to_px, opening_px):
             what a gauge ending there would have shown
    """

    status: str
    point: str | None
    offset_px: float
    plateau_px: tuple[float, float]
    levels: list[tuple[float, float, float]] = field(default_factory=list)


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

    @property
    def ok(self) -> bool:
        return self.a.status == "ok" and self.b.status == "ok"

    @property
    def length_px(self) -> float:
        return self.a.offset_px + self.b.offset_px

    @property
    def message(self) -> str:
        text = {
            "ok": "constant from {0:.0f} px to the end of the search at {1:.0f} px",
            "edge": "NOT CONFIRMED: the specimen ends before a constant opening can be shown",
            "no_plateau": "NOT CONFIRMED: the opening still changes with gauge length",
            "no_match": "NOT CONFIRMED: too few points match",
            "lost_beyond": "NOT CONFIRMED: points beyond {1:.0f} px do not match, "
                           "there may be another branch",
            "crack_beyond": "NOT CONFIRMED: there is a crack just beyond the search",
        }
        out = [f"{self.name}: " + ("ok" if self.ok else "not confirmed")]
        for label, side in (("a", self.a), ("b", self.b)):
            out.append(f"  side {label}: " + text[side.status].format(*side.plateau_px))
            for lo, hi, w in side.levels:
                out.append(f"    a point {lo:.0f}–{hi:.0f} px away would give only {w:.2f} px opening")
        return "\n".join(out)

    def gauge(self, allow_unconfirmed: bool = False) -> Gauge:
        if self.a.point is None or self.b.point is None:
            raise ValueError(f"No usable gauge.\n{self.message}")
        if not (self.ok or allow_unconfirmed):
            raise ValueError(f"The gauge may miss a part of the crack.\n{self.message}")
        return Gauge(self.name, self.a.point, self.b.point)

    def series(self, tracks: PointTracks, scale: Scale | None = None,
               allow_unconfirmed: bool = False) -> pd.DataFrame:
        """``gauge_series`` of the chosen gauge; NaN from the first untrusted image on."""
        df = gauge_series(tracks, self.gauge(allow_unconfirmed), scale)
        lost = np.cumsum(~(df["quality"].to_numpy() >= self.min_quality)) > 0
        df.loc[lost, [c for c in df.columns if c not in ("image", "quality")]] = np.nan
        df["confirmed"] = self.ok
        return df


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
                 crack_quality: float | None = 0.95) -> AutoGauge:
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
    """
    offs, subset = candidates.offsets_px, candidates.subset
    need = float(subset if plateau_px is None else plateau_px)
    k_req = np.arange(tracks.xy.shape[0])[slice(None) if images is None else np.asarray(images)]
    k_req = np.atleast_1d(k_req)
    nrm = np.array([station.nx, station.ny])
    disp, index = tracks.displacement, {n: i for i, n in enumerate(tracks.names)}

    rows = {}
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
        rows[side] = (p, good, n)

    def outer(side):
        p, good, _ = rows[side]
        j = np.flatnonzero(good)[-3:]
        return np.median(p[:, j], axis=1) if j.size else np.zeros(len(k_req))

    far = {s: outer(s) for s in "ab"}
    w = far["b"] - far["a"]                                # opening of the longest gauge
    tol = np.maximum(tol_px, tol_rel * np.abs(w))
    kc = int(np.argmax(np.abs(w)))

    def crack_beyond(sign, n):
        if strain is None:
            return False
        ahead = 2 * subset if look_ahead_px is None else look_ahead_px
        h = float(strain.x[1] - strain.x[0])
        o = np.arange(offs[n - 1], offs[n - 1] + ahead + h / 2, h / 2)
        c = np.round((station.x + sign * o * nrm[0] - strain.x[0]) / h).astype(int)
        r = np.round((station.y + sign * o * nrm[1] - strain.y[0]) / h).astype(int)
        inside = (c >= 0) & (c < len(strain.x)) & (r >= 0) & (r < len(strain.y))
        cls = crack_classes(strain, strain_image, threshold,
                            crack_quality=crack_quality)[r[inside], c[inside]]
        return bool(np.any((cls == CRACKED) | (cls == FAILED)))

    def side_result(side):
        p, good, n = rows[side]
        sign = -1 if side == "a" else 1
        idx = np.flatnonzero(good)
        if idx.size < 2:
            status = "edge" if n < len(offs) else "no_match"
            return GaugeSide(status, None, np.nan, (np.nan, np.nan))
        # the longest part, counted from the far end, in which nothing changes
        first = idx[-1]
        for j0 in idx:
            run = p[:, idx[idx >= j0]]
            if np.all(np.abs(run - np.median(run, axis=1, keepdims=True)) <= tol[:, None]):
                first = j0
                break
        lo, hi = float(offs[first]), float(offs[idx[-1]])
        levels = []
        for i, j in _levels(offs, p[kc], good, tol[kc], need):
            if j < first:
                here = np.median(p[kc, i:j + 1])
                w_here = (here - far["a"][kc]) if side == "b" else (far["b"][kc] - here)
                levels.append((float(offs[i]), float(offs[j]), float(w_here)))
        # half a subset further than needed, to stay clear of the crack
        clear = idx[offs[idx] >= lo + subset // 2]
        pick = clear[0] if hi - lo >= need and clear.size else idx[-1]
        if hi - lo < need:
            status = "edge" if n < len(offs) else "no_plateau"
        elif n - 1 - idx[-1] >= 2:
            status = "lost_beyond"
        elif crack_beyond(sign, n):
            status = "crack_beyond"
        else:
            status = "ok"
        return GaugeSide(status, candidates.point_name(station.name, side, int(pick)),
                         float(offs[pick]), (lo, hi), levels)

    (pa, ga, _), (pb, gb, _) = rows["a"], rows["b"]
    both = ga & gb
    curve = pd.DataFrame({
        "offset_px": offs, "length_px": 2 * offs,
        "opening_px": np.where(both, pb[kc] - pa[kc], np.nan),
        "a_px": np.where(ga, pa[kc], np.nan), "b_px": np.where(gb, pb[kc], np.nan)})
    return AutoGauge(station.name, side_result("a"), side_result("b"), int(k_req[kc]), curve,
                     min_quality)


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
