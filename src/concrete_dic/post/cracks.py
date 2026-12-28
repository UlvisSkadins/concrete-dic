"""Centre line of a crack, traced on the strain map from a rough line given by the user.

The strain map shows *where* the crack is, not how wide it is. The traced line gives
the places and directions for the gauges that measure the width (``autogauge.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .strain import CRACKED, FAILED, NO_DATA, StrainField, crack_classes


@dataclass
class CrackPath:
    """Points along a crack [px], in the direction of the rough line.

    s        distance of each station along the rough line
    xy       (m, 2) centre line; NaN where no crack was found
    normal   (m, 2) unit vectors across the crack, turned +90° clockwise on screen
             from the direction of the line (a line to the right has normals downwards)
    band_px  (m, 2) reach of the cracked zone from the centre, along -normal and +normal.
             It includes about half a subset on each side, and only the branch that
             was traced: sound concrete between two branches ends the zone.
    """

    s: np.ndarray
    xy: np.ndarray
    normal: np.ndarray
    band_px: np.ndarray

    @property
    def found(self) -> np.ndarray:
        return np.isfinite(self.xy[:, 0])

    def nearest(self, x: float, y: float) -> int:
        """Index of the found station closest to a point."""
        if not self.found.any():
            raise ValueError("No crack was found along this line")
        return int(np.nanargmin(np.hypot(self.xy[:, 0] - x, self.xy[:, 1] - y)))


def _resample(line, step: float):
    line = np.asarray(line, dtype=float)
    if line.ndim != 2 or line.shape[1] != 2 or len(line) < 2:
        raise ValueError("The rough line needs at least two (x, y) points")
    d = np.hypot(*np.diff(line, axis=0).T)
    if np.any(d == 0):
        raise ValueError("The rough line has two equal points in a row")
    s0 = np.concatenate([[0.0], np.cumsum(d)])
    s = np.linspace(0, s0[-1], max(int(round(s0[-1] / step)) + 1, 2))
    return s, np.column_stack([np.interp(s, s0, line[:, 0]), np.interp(s, s0, line[:, 1])])


def _normals(xy: np.ndarray, sigma: float) -> np.ndarray:
    """Unit normals of a line from local straight-line fits (Gaussian weights, σ in stations).

    A fit stays accurate at the two ends, where differences between neighbours do not.
    """
    i = np.arange(len(xy), dtype=float)
    w = np.exp(-0.5 * ((i[:, None] - i[None, :]) / max(sigma, 0.5)) ** 2)
    w /= w.sum(axis=1, keepdims=True)
    di = i[None, :] - (w @ i)[:, None]
    t = (w * di) @ xy                                      # slope, up to a positive factor
    t /= np.hypot(t[:, 0], t[:, 1])[:, None]
    return np.column_stack([-t[:, 1], t[:, 0]])


def trace_crack(strain: StrainField, rough_line, image: int = -1, search_px: float = 60.0,
                threshold: float = 2e-3, component: str = "e1", smooth_px: float | None = None,
                stiffness: float = 0.5, crack_quality: float | None = 0.95) -> CrackPath:
    """Follow the crack closest to a rough line on the strain map of one image.

    rough_line : two or more (x, y) points [px], drawn roughly along the crack
    search_px  : how far to either side of the rough line the crack may lie
    threshold  : strain above which a grid point is cracked, as in ``crack_map``
    smooth_px  : length over which the crack direction is averaged (default 5 grid steps)
    stiffness  : resistance against sideways jumps between neighbouring stations
    crack_quality : as in ``crack_map``. Real images often match with less than 0.95 on
                 sound concrete; use a lower value or None there.

    The line is the path of highest strain through all stations together, so one noisy
    point cannot pull it away. Failed subsets count as highest strain: a crack too wide
    to match is still a crack. Strains are capped, so that a wide branch is
    not preferred only because its (meaningless) strain value is larger.
    """
    h = float(strain.x[1] - strain.x[0])
    cls = crack_classes(strain, image, threshold, component, crack_quality)
    cracked = (cls == CRACKED) | (cls == FAILED)
    cap = 5 * threshold
    e = np.clip(np.nan_to_num(strain.component(component)[image], nan=0.0), 0, cap)
    e = np.where(cls == FAILED, cap, np.where(cls == NO_DATA, 0.0, e)) / cap
    score = ndimage.gaussian_filter(e, 1.0)                # peak in the middle of a wide band

    def sample(a, xy, order=1):
        c = [(xy[..., 1] - strain.y[0]) / h, (xy[..., 0] - strain.x[0]) / h]
        return ndimage.map_coordinates(a.astype(float), c, order=order, mode="constant", cval=0.0)

    s, base = _resample(rough_line, h)
    nb = _normals(base, 2.0)
    off = np.arange(-search_px, search_px + h / 4, h / 2)
    S = sample(score, base[:, None, :] + off[None, :, None] * nb[:, None, :])     # (m, p)

    # best path: largest sum of score, less a penalty on sideways steps
    jump = stiffness * ((off[:, None] - off[None, :]) / h) ** 2 * 0.1
    total, back = S[0].copy(), np.zeros(S.shape, int)
    for i in range(1, len(s)):
        cand = total[None, :] - jump                       # to offset j (row) from offset l (col)
        back[i] = cand.argmax(axis=1)
        total = cand.max(axis=1) + S[i]
    j = np.empty(len(s), int)
    j[-1] = total.argmax()
    for i in range(len(s) - 1, 0, -1):
        j[i - 1] = back[i, j[i]]

    # sub-step position: centroid of the score close to the path
    o = np.empty(len(s))
    for i, ji in enumerate(j):
        near = np.abs(off - off[ji]) <= 1.5 * h
        w = S[i, near]
        o[i] = (w @ off[near]) / w.sum() if w.sum() > 0 else off[ji]
    xy = base + o[:, None] * nb
    normal = _normals(xy, (5 * h if smooth_px is None else smooth_px) / h)

    # is there a crack at each station, and how far does the cracked zone reach?
    reach = np.arange(0, 2 * search_px + h / 4, h / 4)
    band = np.full((len(s), 2), np.nan)
    for i in range(len(s)):
        for side, sign in enumerate((-1, 1)):
            on = sample(cracked, xy[i] + sign * reach[:, None] * normal[i], order=0) > 0.5
            start = np.flatnonzero(on[reach <= h])         # allow one grid step of misfit
            if start.size:
                gap = np.flatnonzero(~on[start[0]:])
                band[i, side] = reach[start[0] + (gap[0] if gap.size else len(on) - start[0]) - 1]
    lost = np.isnan(band).all(axis=1)
    band = np.where(np.isnan(band) & ~lost[:, None], 0.0, band)
    xy[lost] = np.nan
    return CrackPath(s, xy, normal, band)


def find_branches(strain: StrainField, path: CrackPath, reach_px: float, image: int = -1,
                  threshold: float = 2e-3, component: str = "e1",
                  crack_quality: float | None = 0.95,
                  min_length_px: float | None = None) -> list[CrackPath]:
    """Other branches of a traced crack, found by looking sideways from it.

    At every station the strain map is searched along the normal, out to ``reach_px`` on both
    sides, for the next cracked zone behind a strip of sound concrete. Neighbouring finds are
    joined to a line, and the line is traced like any other crack.

    Only zones connected to the traced crack on the map count as branches; a separate crack
    beside it does not. Connected on a grid map does not prove one crack: look at the result.

    min_length_px : shortest branch (default 6 grid steps)
    Returns the branches, longest first, in the direction of ``path``.
    """
    h = float(strain.x[1] - strain.x[0])
    need = 6 * h if min_length_px is None else min_length_px
    cls = crack_classes(strain, image, threshold, component, crack_quality)
    label, _ = ndimage.label((cls == CRACKED) | (cls == FAILED), structure=np.ones((3, 3)))

    def at(xy):
        c = np.round((xy[..., 0] - strain.x[0]) / h).astype(int)
        r = np.round((xy[..., 1] - strain.y[0]) / h).astype(int)
        inside = (c >= 0) & (c < label.shape[1]) & (r >= 0) & (r < label.shape[0])
        return np.where(inside, label[np.clip(r, 0, label.shape[0] - 1),
                                      np.clip(c, 0, label.shape[1] - 1)], 0)

    own = np.unique(at(path.xy[path.found]))
    own = own[own > 0]
    o = np.arange(0, reach_px + h / 8, h / 4)
    out = []
    for side, sign in enumerate((-1, 1)):
        hits = []                                          # (station, point)
        for i in np.flatnonzero(path.found):
            on = at(path.xy[i] + sign * o[:, None] * path.normal[i])
            k = int(np.searchsorted(o, path.band_px[i, side]))
            while k < len(o) and on[k]:                    # to the end of the traced branch
                k += 1
            start = k
            while k < len(o) and not on[k]:                # sound concrete
                k += 1
            if k == len(o) or o[k] - o[start] < h or not np.isin(on[k], own):
                continue
            end = k
            while end < len(o) and on[end]:
                end += 1
            hits.append((i, path.xy[i] + sign * (o[k] + o[end - 1]) / 2 * path.normal[i]))
        chain = []
        for hit in hits + [None]:
            if chain and (hit is None or hit[0] - chain[-1][0] > 3
                          or np.hypot(*(hit[1] - chain[-1][1])) > 3 * h * (hit[0] - chain[-1][0])):
                line = [chain[0][1]]                       # points at least 2 steps apart
                for _, p in chain[1:]:
                    if np.hypot(*(p - line[-1])) >= 2 * h:
                        line.append(p)
                if len(line) >= 2 and np.hypot(*np.diff(line, axis=0).T).sum() >= need:
                    out.append(trace_crack(strain, line, image, 2 * h, threshold, component,
                                           crack_quality=crack_quality))
                chain = []
            if hit is not None:
                chain.append(hit)
    return sorted(out, key=lambda b: -b.s[-1])
