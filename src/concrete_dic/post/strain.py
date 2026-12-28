"""Strain fields and crack maps from a DisplacementField.

Strain is dimensionless, so pixels or millimetres give the same numbers as
long as displacement and coordinates use the same unit.

Over a crack the "strain" is really a displacement jump smeared over one grid
step: ε ≈ w / step. That is why high-strain bands show the crack pattern, and
why the crack *width* should be read with a two-point gauge (``gauges.py``)
rather than from the strain value.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from ..engine.base import STATUS_FAILED, STATUS_OK, DisplacementField

# Classes of ``crack_classes``
NO_DATA = -1     # not requested, left the image, or nothing to compute a strain from
INTACT = 0
CRACKED = 1      # matched, but the strain or the drop in quality shows a crack
FAILED = 2       # no match on the specimen: a wide crack, spalling, or something in front


@dataclass
class StrainField:
    """Arrays (n_images, ny, nx). Small-strain or Green–Lagrange components."""

    x: np.ndarray
    y: np.ndarray
    exx: np.ndarray
    eyy: np.ndarray
    exy: np.ndarray  # tensor shear (γxy / 2)
    quality: np.ndarray | None = None  # ZNCC from the engine, same shape
    status: np.ndarray | None = None   # STATUS_* from the engine, same shape

    @property
    def e1(self) -> np.ndarray:
        """Major principal strain – tension, crack opening."""
        c = 0.5 * (self.exx + self.eyy)
        r = np.sqrt((0.5 * (self.exx - self.eyy)) ** 2 + self.exy ** 2)
        return c + r

    @property
    def e2(self) -> np.ndarray:
        """Minor principal strain – compression."""
        c = 0.5 * (self.exx + self.eyy)
        r = np.sqrt((0.5 * (self.exx - self.eyy)) ** 2 + self.exy ** 2)
        return c - r

    @property
    def angle1(self) -> np.ndarray:
        """Direction of e1 from the x axis [rad]. Cracks run perpendicular to it."""
        return 0.5 * np.arctan2(2 * self.exy, self.exx - self.eyy)

    def component(self, name: str) -> np.ndarray:
        return {"exx": self.exx, "eyy": self.eyy, "exy": self.exy,
                "e1": self.e1, "e2": self.e2}[name]


def _nan_smooth(a: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing that ignores NaN values."""
    if sigma <= 0:
        return a
    valid = np.isfinite(a)
    filled = np.where(valid, a, 0.0)
    num = ndimage.gaussian_filter(filled, sigma)
    den = ndimage.gaussian_filter(valid.astype(float), sigma)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = num / den
    out[~valid] = np.nan
    return out


def _gradient(a: np.ndarray, h: float, axis: int) -> np.ndarray:
    """Derivative that uses only valid neighbours.

    Central difference where both neighbours are valid, one-sided where one is, NaN
    where none is or the point itself is NaN. Without this a failed point would also
    take the strain of its neighbours away and make the hole in the map wider.
    """
    a = np.moveaxis(a, axis, 0)
    fwd = np.full(a.shape, np.nan)
    bwd = np.full(a.shape, np.nan)
    fwd[:-1] = (a[1:] - a[:-1]) / h
    bwd[1:] = fwd[:-1]
    g = np.where(np.isfinite(fwd), np.where(np.isfinite(bwd), 0.5 * (fwd + bwd), fwd), bwd)
    return np.moveaxis(g, 0, axis)


def compute_strain(field: DisplacementField, smooth: float = 0.0,
                   large_strain: bool = False) -> StrainField:
    """Strain from displacement gradients on the grid.

    smooth       : Gaussian σ in grid points applied to u, v before differentiating
                   (0 = none). 1–2 reduces noise; it also widens crack bands.
    large_strain : Green–Lagrange instead of small (engineering) strain.
    """
    h = field.step
    n = field.n_images
    shape = field.u.shape
    exx = np.full(shape, np.nan)
    eyy = np.full(shape, np.nan)
    exy = np.full(shape, np.nan)
    for k in range(n):
        u = _nan_smooth(field.u[k], smooth)
        v = _nan_smooth(field.v[k], smooth)
        if u.shape[0] < 2 or u.shape[1] < 2:
            continue
        du_dy, du_dx = _gradient(u, h, 0), _gradient(u, h, 1)
        dv_dy, dv_dx = _gradient(v, h, 0), _gradient(v, h, 1)
        if large_strain:
            exx[k] = du_dx + 0.5 * (du_dx ** 2 + dv_dx ** 2)
            eyy[k] = dv_dy + 0.5 * (du_dy ** 2 + dv_dy ** 2)
            exy[k] = 0.5 * (du_dy + dv_dx + du_dx * du_dy + dv_dx * dv_dy)
        else:
            exx[k] = du_dx
            eyy[k] = dv_dy
            exy[k] = 0.5 * (du_dy + dv_dx)
    return StrainField(field.x, field.y, exx, eyy, exy, field.quality, field.status)


def crack_classes(strain: StrainField, image: int = -1, threshold: float = 2e-3,
                  component: str = "e1", crack_quality: float | None = 0.95) -> np.ndarray:
    """Class of every grid point: NO_DATA, INTACT, CRACKED or FAILED.

    CRACKED: the chosen strain exceeds ``threshold``, or – when ``crack_quality`` is
    given – the correlation quality has dropped below that value (a subset cut by an
    open crack no longer matches well, so a quality drop is itself a crack indicator).
    It must lie well below the usual quality on sound concrete, which on real images can
    itself be under 0.95: check it first, and lower it or give None.

    FAILED: no match although the point is on the specimen. A wide crack does this,
    but so do spalling, shadows and anything that passes in front of the camera, so
    it is a class of its own.

    2e-3 (0.2 %) is well above the cracking strain of plain concrete
    (~0.1–0.15 ‰), so it marks open cracks rather than micro-cracking; tune it
    per test.
    """
    e = strain.component(component)[image]
    if strain.status is None:
        ok, failed = np.isfinite(e), np.zeros(e.shape, bool)
    else:
        ok, failed = strain.status[image] == STATUS_OK, strain.status[image] == STATUS_FAILED
    out = np.full(e.shape, NO_DATA, dtype=np.int8)
    out[ok & np.isfinite(e)] = INTACT
    # a matched point cut off from its neighbours by failed ones has no strain;
    # it lies inside the failed zone and is not evidence of sound concrete
    out[ok & ~np.isfinite(e) & ndimage.binary_dilation(failed)] = FAILED
    out[ok & (np.nan_to_num(e, nan=0.0) > threshold)] = CRACKED
    if crack_quality is not None and strain.quality is not None:
        out[ok & (strain.quality[image] < crack_quality)] = CRACKED
    out[failed] = FAILED
    return out


def crack_map(strain: StrainField, image: int = -1, threshold: float = 2e-3,
              component: str = "e1", crack_quality: float | None = 0.95,
              failed_as_cracked: bool = True) -> np.ndarray:
    """Boolean map of grid points that are cracked (see ``crack_classes``).

    Failed subsets count as cracked, because the widest cracks are exactly where the
    correlation fails. Points outside the region of interest, or that left the image,
    do not. ``failed_as_cracked=False`` leaves the failed ones out.
    """
    c = crack_classes(strain, image, threshold, component, crack_quality)
    return (c == CRACKED) | (failed_as_cracked & (c == FAILED))
