"""Pixel -> millimetre scale.

2D DIC assumes the surface is flat and the camera is square to it, so a single
scale factor holds across the image. Set it from a scale bar or any known
distance (e.g. two marks 500 mm apart) on the specimen surface, or better from
several distances with ``fit_scale``, which also shows how well they agree.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Scale:
    mm_per_px: float

    @classmethod
    def from_points(cls, p1, p2, distance_mm: float) -> "Scale":
        """Scale from two image points (x, y in px) that are ``distance_mm`` apart."""
        d_px = float(np.hypot(p2[0] - p1[0], p2[1] - p1[1]))
        if d_px <= 0:
            raise ValueError("The two points must be different")
        return cls(distance_mm / d_px)

    @classmethod
    def identity(cls) -> "Scale":
        """1 px = 1 'mm' – results stay in pixels."""
        return cls(1.0)

    def to_mm(self, value_px):
        return np.asarray(value_px) * self.mm_per_px

    def to_px(self, value_mm):
        return np.asarray(value_mm) / self.mm_per_px


@dataclass(frozen=True)
class ScaleFit:
    """Scale from several known distances, with the disagreement between them.

    scale           the least-squares scale
    pairs           one row per distance: its own scale, and its error against the fit
    residual_mm     root mean square of the errors
    spread_percent  largest minus smallest single scale, relative to the fit

    Look at the errors before using the scale. A single bad pair is a wrong reading or a
    badly placed point. Errors that change steadily across the image, or differ between
    horizontal and vertical pairs, mean that the camera was not square to the surface.
    """

    scale: Scale
    pairs: pd.DataFrame
    residual_mm: float
    spread_percent: float


def fit_scale(points: dict, distances) -> ScaleFit:
    """Least-squares scale from marked points.

    points    : name -> (x, y) px
    distances : list of (name_1, name_2, distance_mm), measured on the specimen

    Minimises the errors in mm, so long distances count more: a ruler is off by about
    the same millimetre whatever the length.
    """
    rows = [(a, b, float(mm), float(np.hypot(points[b][0] - points[a][0],
                                             points[b][1] - points[a][1])))
            for a, b, mm in distances]
    if not rows:
        raise ValueError("Give at least one distance")
    df = pd.DataFrame(rows, columns=["point_1", "point_2", "distance_mm", "distance_px"])
    if (df["distance_px"] <= 0).any() or (df["distance_mm"] <= 0).any():
        raise ValueError("Distances must be positive, between two different points")
    L, d = df["distance_px"].to_numpy(), df["distance_mm"].to_numpy()
    s = float(L @ d / (L @ L))
    df["mm_per_px"] = d / L
    df["error_mm"] = s * L - d
    df["error_percent"] = 100 * df["error_mm"] / d
    return ScaleFit(Scale(s), df, float(np.sqrt(np.mean(df["error_mm"] ** 2))),
                    float(100 * np.ptp(d / L) / s) if len(df) > 1 else float("nan"))
