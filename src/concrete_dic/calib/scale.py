"""Pixel -> millimetre scale.

2D DIC assumes the surface is flat and the camera is square to it, so a single
scale factor holds across the image. Set it from a scale bar or any known
distance (e.g. two marks 500 mm apart) on the specimen surface.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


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
