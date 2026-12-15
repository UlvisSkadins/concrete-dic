"""Virtual gauges between two tracked points A and B.

For each image, a gauge gives

length_mm      current distance |AB|
dL_mm          change of length  |AB| − |AB|₀
strain         dL / L₀                       (virtual extensometer)
opening_mm     relative displacement of B to A along the initial AB direction
sliding_mm     relative displacement perpendicular to the initial AB direction
rotation_deg   rotation of the line AB from its initial direction
               (positive = counter-clockwise *as seen on screen*, i.e. with y up)

Crack width: put A and B on either side of the crack, a few mm from it, with
AB roughly perpendicular to the crack. Then opening_mm ≈ crack width
(w) and sliding_mm ≈ shear slip. The elastic elongation of the concrete
between the points (ε·L₀, tiny for short gauges) is included – keep L₀ short.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..calib.scale import Scale
from ..engine.base import PointTracks


@dataclass(frozen=True)
class Gauge:
    name: str
    a: str  # point name in PointTracks
    b: str


def gauge_series(tracks: PointTracks, gauge: Gauge, scale: Scale | None = None) -> pd.DataFrame:
    s = (scale or Scale.identity()).mm_per_px
    pa, pb = tracks[gauge.a], tracks[gauge.b]          # (n, 2) px, y down
    d = (pb - pa) * s                                    # vector A->B [mm]
    d0 = d[0]
    L0 = float(np.hypot(*d0))
    L = np.hypot(d[:, 0], d[:, 1])
    t0 = d0 / L0                                         # unit along AB₀
    n0 = np.array([-t0[1], t0[0]])                       # unit perpendicular
    rel = d - d0                                         # relative displacement of B to A
    # screen convention: y down, so flip sign of y for a counter-clockwise positive angle
    ang = np.unwrap(np.arctan2(-d[:, 1], d[:, 0]))
    q = np.minimum(tracks.quality[:, tracks.names.index(gauge.a)],
                   tracks.quality[:, tracks.names.index(gauge.b)])
    return pd.DataFrame({
        "image": np.arange(len(L)),
        "length_mm": L,
        "dL_mm": L - L0,
        "strain": (L - L0) / L0,
        "opening_mm": rel @ t0,
        "sliding_mm": rel @ n0,
        "rotation_deg": np.degrees(ang - ang[0]),
        "quality": q,
    })


def gauges_to_frame(tracks: PointTracks, gauges: list[Gauge], scale: Scale | None = None,
                    times_s: np.ndarray | None = None) -> pd.DataFrame:
    """One wide table: columns '<gauge>.<quantity>', one row per image."""
    out = pd.DataFrame({"image": np.arange(tracks.xy.shape[0])})
    if times_s is not None:
        out["time_s"] = np.asarray(times_s, dtype=float)
    for g in gauges:
        df = gauge_series(tracks, g, scale).drop(columns="image")
        out = pd.concat([out, df.add_prefix(f"{g.name}.")], axis=1)
    return out
