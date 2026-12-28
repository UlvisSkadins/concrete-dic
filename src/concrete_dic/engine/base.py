"""Engine interface and result containers.

Every engine (built-in, Pyvale, SUN-DIC ...) must return these two containers,
so the post-processing, plots and GUI never depend on which engine was used.

Convention: x to the right, y downwards (image coordinates), units = pixels.
Displacements are measured from the *reference* image (image 0) – Lagrangian.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np

# Status of one grid point in one image. "No displacement" has several reasons, and
# only one of them (the match failed) points to a crack.
STATUS_OK = 0             # matched; the quality says how well
STATUS_FAILED = 1         # on the specimen, but no acceptable match (typically a wide crack)
STATUS_OUTSIDE = 2        # the subset has moved out of the image
STATUS_NOT_REQUESTED = 3  # outside the region of interest, never correlated


@dataclass
class DisplacementField:
    """Displacements on a regular grid of points defined in the reference image.

    x, y     : 1D arrays of grid coordinates [px]  (len nx, ny)
    u, v     : arrays (n_images, ny, nx) of displacement [px]; NaN where correlation failed
    quality  : arrays (n_images, ny, nx), 0 (bad) … 1 (perfect) correlation coefficient
    status   : arrays (n_images, ny, nx) of STATUS_* codes. An engine that cannot tell
               may leave it out; a NaN is then "not requested" if the point has no
               value in image 0 either, and "failed" otherwise.
    """

    x: np.ndarray
    y: np.ndarray
    u: np.ndarray
    v: np.ndarray
    quality: np.ndarray
    status: np.ndarray | None = None

    def __post_init__(self):
        if self.status is None:
            missing = ~(np.isfinite(self.u) & np.isfinite(self.v))
            status = np.where(missing, STATUS_FAILED, STATUS_OK).astype(np.uint8)
            status[:, missing[0]] = STATUS_NOT_REQUESTED
            self.status = status

    @property
    def n_images(self) -> int:
        return self.u.shape[0]

    @property
    def step(self) -> float:
        return float(self.x[1] - self.x[0]) if len(self.x) > 1 else 1.0

    def masked(self, min_quality: float = 0.6) -> "DisplacementField":
        """Copy with low-quality points set to NaN (e.g. subsets cut by a wide crack).

        They get the status "failed", so that the crack map still counts them.
        """
        bad = self.quality < min_quality
        status = self.status.copy()
        status[bad & (status == STATUS_OK)] = STATUS_FAILED
        u, v = self.u.copy(), self.v.copy()
        u[bad] = np.nan
        v[bad] = np.nan
        return DisplacementField(self.x, self.y, u, v, self.quality, status)


@dataclass
class PointTracks:
    """Positions of individual points through the image sequence.

    names   : point labels, e.g. ["A", "B"]
    xy      : array (n_images, n_points, 2) of current positions [px]
    quality : array (n_images, n_points)
    """

    names: list[str]
    xy: np.ndarray
    quality: np.ndarray

    def __getitem__(self, name: str) -> np.ndarray:
        """(n_images, 2) trajectory of one point."""
        return self.xy[:, self.names.index(name), :]

    @property
    def displacement(self) -> np.ndarray:
        return self.xy - self.xy[0:1]


class Engine(ABC):
    """Minimal engine interface."""

    @abstractmethod
    def track_points(self, images, points: dict[str, tuple[float, float]]) -> PointTracks:
        """Follow named points through the sequence."""

    @abstractmethod
    def field(self, images, roi: tuple[int, int, int, int] | None = None,
              mask: np.ndarray | None = None) -> DisplacementField:
        """Full-field displacements on a grid inside ``roi = (x0, y0, x1, y1)``."""
