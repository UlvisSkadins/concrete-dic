"""Built-in reference engine – local subset DIC, dependency-light.

Method (standard subset DIC, e.g. Pan et al., 2013)
---------------------------------------------------
* square subsets of ``subset`` px with a first-order (affine) shape function:
  u, ∂u/∂x, ∂u/∂y, v, ∂v/∂x, ∂v/∂y – so stretch, shear and rotation of the
  subset are followed, not only translation;
* criterion: zero-normalised sum of squared differences (ZNSSD), insensitive
  to brightness/contrast changes in lighting;
* solver: inverse-compositional Gauss–Newton (IC-GN) on bicubic B-spline
  interpolated grey levels;
* first guess: the result of the previous image, corrected by an integer
  phase-correlation search – so points may travel far over the sequence as
  long as each step is less than ~subset/3;
* quality: ZNCC (1 = perfect match). Subsets crossed by an open crack get low
  quality – mask them with ``DisplacementField.masked``.

Good for tracking discrete points (virtual gauges) and for fields on
moderate image sizes. For very large images or many points use an adapter to
Pyvale or SUN-DIC (``engine/adapters.py``).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage
from skimage.registration import phase_cross_correlation

from .base import (STATUS_FAILED, STATUS_NOT_REQUESTED, STATUS_OK, STATUS_OUTSIDE,
                   DisplacementField, Engine, PointTracks)


def _affine(p: np.ndarray) -> np.ndarray:
    u, ux, uy, v, vx, vy = p
    return np.array([[1 + ux, uy, u], [vx, 1 + vy, v], [0.0, 0.0, 1.0]])


def _params(M: np.ndarray) -> np.ndarray:
    return np.array([M[0, 2], M[0, 0] - 1, M[0, 1], M[1, 2], M[1, 0], M[1, 1] - 1])


class _RefSubset:
    """Pre-computed reference data for one subset (the 'inverse' part of IC-GN)."""

    def __init__(self, coeffs, x0, y0, dx, dy):
        self.x0, self.y0 = x0, y0
        pts = np.stack([dy.ravel() + y0, dx.ravel() + x0])
        f = ndimage.map_coordinates(coeffs, pts, order=3, prefilter=False, mode="nearest")
        # analytic gradients of the B-spline, via a half-pixel central difference
        e = 0.5
        fx = (ndimage.map_coordinates(coeffs, pts + [[0], [e]], order=3, prefilter=False, mode="nearest")
              - ndimage.map_coordinates(coeffs, pts - [[0], [e]], order=3, prefilter=False, mode="nearest"))
        fy = (ndimage.map_coordinates(coeffs, pts + [[e], [0]], order=3, prefilter=False, mode="nearest")
              - ndimage.map_coordinates(coeffs, pts - [[e], [0]], order=3, prefilter=False, mode="nearest"))
        self.fm = f.mean()
        self.f0 = f - self.fm
        self.df = np.sqrt((self.f0 ** 2).sum())
        ddx, ddy = dx.ravel(), dy.ravel()
        self.J = np.column_stack([fx, fx * ddx, fx * ddy, fy, fy * ddx, fy * ddy])
        self.H = self.J.T @ self.J
        try:
            self.Hinv = np.linalg.inv(self.H)
        except np.linalg.LinAlgError:
            self.Hinv = None  # textureless subset
        self.image = f.reshape(dx.shape)


class SubsetEngine(Engine):
    def __init__(self, subset: int = 31, step: int = 10, tol: float = 1e-3,
                 max_iter: int = 30, min_quality: float = 0.0, verbose: bool = False):
        """
        subset      : subset size [px], odd; ≥ 3 speckles across is a good rule
        step        : grid spacing for ``field`` [px]
        tol         : convergence limit on the parameter update [px at subset edge]
        min_quality : points below this ZNCC are set to NaN (and lost for later images)
        """
        if subset % 2 == 0:
            subset += 1
        self.subset = subset
        self.half = subset // 2
        self.step = step
        self.tol = tol
        self.max_iter = max_iter
        self.min_quality = min_quality
        self.verbose = verbose
        h = self.half
        self._dy, self._dx = np.mgrid[-h:h + 1, -h:h + 1].astype(np.float64)

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _prepare(image: np.ndarray) -> np.ndarray:
        # filtered in double precision, kept as float32: rounding is ~1e-5 grey levels
        return ndimage.spline_filter(image, order=3, output=np.float32)

    def _inside(self, shape, x, y) -> bool:
        """Rough check of the centre during the iterations; ``_subset_inside`` decides at the end."""
        m = self.half
        return m <= x < shape[1] - m and m <= y < shape[0] - m

    def _subset_inside(self, shape, ref: _RefSubset, p, margin: float = 0.0) -> bool:
        """All four corners of the deformed subset lie inside the image, ``margin`` px from the limit."""
        M = _affine(p)
        h = self.half
        c = np.array([[-h, -h, 1], [h, -h, 1], [-h, h, 1], [h, h, 1]], float)
        xy = c @ M.T
        xs, ys = ref.x0 + xy[:, 0], ref.y0 + xy[:, 1]
        lo, hi = 1 + margin, 2 + margin
        return bool(xs.min() >= lo and ys.min() >= lo
                    and xs.max() <= shape[1] - hi and ys.max() <= shape[0] - hi)

    def _warped(self, coeffs, ref: _RefSubset, p):
        M = _affine(p)
        xs = ref.x0 + M[0, 0] * self._dx + M[0, 1] * self._dy + M[0, 2]
        ys = ref.y0 + M[1, 0] * self._dx + M[1, 1] * self._dy + M[1, 2]
        return ndimage.map_coordinates(coeffs, np.stack([ys.ravel(), xs.ravel()]), order=3,
                                       prefilter=False, mode="nearest")

    def _coarse(self, coeffs, ref: _RefSubset, p):
        """Integer correction of the translation guess by phase correlation."""
        g = self._warped(coeffs, ref, p).reshape(ref.image.shape)
        shift, _, _ = phase_cross_correlation(ref.image, g, normalization=None)
        p = p.copy()
        p[0] -= shift[1]
        p[3] -= shift[0]
        return p

    def _icgn(self, coeffs, ref: _RefSubset, p, shape):
        if ref.Hinv is None:
            return p, 0.0
        h = self.half
        for _ in range(self.max_iter):
            if not self._inside(shape, ref.x0 + p[0], ref.y0 + p[3]):
                return np.full(6, np.nan), 0.0
            g = self._warped(coeffs, ref, p)
            g0 = g - g.mean()
            dg = np.sqrt((g0 ** 2).sum())
            if dg == 0:
                return np.full(6, np.nan), 0.0
            err = ref.f0 - (ref.df / dg) * g0
            dp = -ref.Hinv @ (ref.J.T @ err)
            M = _affine(p) @ np.linalg.inv(_affine(dp))
            p = _params(M)
            if np.hypot(dp[0], dp[3]) + h * np.abs(dp[[1, 2, 4, 5]]).sum() < self.tol:
                break
        if not self._subset_inside(shape, ref, p):
            return np.full(6, np.nan), 0.0
        g = self._warped(coeffs, ref, p)
        g0 = g - g.mean()
        dg = np.sqrt((g0 ** 2).sum())
        zncc = float((ref.f0 @ g0) / (ref.df * dg)) if dg > 0 else 0.0
        return p, zncc

    def _why_lost(self, shape, refs, pts, P, k, lost) -> np.ndarray:
        """Status of the points ``lost`` in image ``k``: moved out of the image, or match failed.

        Where the subset should be now is its last position plus the movement of the nearest
        points that are still tracked. Grid points start at least 1 px inside the limit, so a
        margin of 0.25 px covers the error of this estimate without catching points at rest.
        """
        out = np.full(len(lost), STATUS_FAILED, dtype=np.uint8)
        ok = np.flatnonzero(np.isfinite(P[k, :, 0]) & np.isfinite(P[k - 1, :, 0]))
        for n, i in enumerate(lost):
            p, margin = P[k - 1, i], float(self.half)      # nothing near: was it about to leave?
            if ok.size:
                near = ok[np.argsort(((pts[ok] - pts[i]) ** 2).sum(axis=1))[:8]]
                p, margin = p + np.median(P[k, near] - P[k - 1, near], axis=0), 0.25
            if not self._subset_inside(shape, refs[i], p, margin):
                out[n] = STATUS_OUTSIDE
        return out

    def _run(self, images, pts: np.ndarray):
        """Track an (n, 2) array of reference positions; returns positions, quality, status."""
        n_img, n_pts = len(images), len(pts)
        P = np.full((n_img, n_pts, 6), np.nan)
        qual = np.zeros((n_img, n_pts))
        status = np.full((n_img, n_pts), STATUS_OK, dtype=np.uint8)
        ref_coeffs = self._prepare(images[0])
        refs = [_RefSubset(ref_coeffs, x, y, self._dx, self._dy) for x, y in pts]
        P[0] = 0.0
        qual[0] = 1.0
        for k in range(1, n_img):
            img = images[k]
            coeffs = self._prepare(img)
            for i, ref in enumerate(refs):
                p = P[k - 1, i]
                if not np.all(np.isfinite(p)):
                    continue
                p = self._coarse(coeffs, ref, p)
                p, q = self._icgn(coeffs, ref, p, img.shape)
                if q < self.min_quality:
                    p = np.full(6, np.nan)
                P[k, i] = p
                qual[k, i] = q
            status[k] = status[k - 1]                      # a lost point stays lost
            lost = np.flatnonzero((status[k] == STATUS_OK) & ~np.isfinite(P[k, :, 0]))
            status[k, lost] = self._why_lost(img.shape, refs, pts, P, k, lost)
            if self.verbose:
                print(f"image {k}/{n_img - 1}: median quality {np.nanmedian(qual[k]):.3f}")
        xy = pts[None, :, :] + P[:, :, [0, 3]]
        return xy, qual, status

    # ---------------------------------------------------------------- API
    def track_points(self, images, points: dict[str, tuple[float, float]]) -> PointTracks:
        names = list(points)
        pts = np.array([points[n] for n in names], dtype=np.float64)
        xy, qual, _ = self._run(images, pts)
        return PointTracks(names, xy, qual)

    def field(self, images, roi=None, mask=None) -> DisplacementField:
        """Displacements on a grid; ``roi = (x0, y0, x1, y1)`` px, ``mask`` = bool image."""
        ref = images[0]
        m = self.half + 2
        if roi is None:
            roi = (0, 0, ref.shape[1], ref.shape[0])
        x0, y0, x1, y1 = roi
        xs = np.arange(max(x0, m), min(x1, ref.shape[1] - m), self.step, dtype=np.float64)
        ys = np.arange(max(y0, m), min(y1, ref.shape[0] - m), self.step, dtype=np.float64)
        gx, gy = np.meshgrid(xs, ys)
        keep = np.ones(gx.shape, bool)
        if mask is not None:
            keep = mask[gy.astype(int), gx.astype(int)].astype(bool)
        pts = np.column_stack([gx[keep], gy[keep]])
        xy, qual, stat = self._run(images, pts)

        n = len(images)
        u = np.full((n,) + gx.shape, np.nan)
        v = np.full_like(u, np.nan)
        q = np.zeros_like(u)
        u[:, keep] = xy[:, :, 0] - pts[None, :, 0]
        v[:, keep] = xy[:, :, 1] - pts[None, :, 1]
        q[:, keep] = qual
        status = np.full(u.shape, STATUS_NOT_REQUESTED, dtype=np.uint8)
        status[:, keep] = stat
        return DisplacementField(xs, ys, u, v, q, status)
