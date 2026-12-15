"""Synthetic speckle images with a known deformation.

Used by the tests and the demo, and useful to check settings (subset size,
step, smoothing) before a real test: if the tool cannot recover a known
crack width from synthetic images, it will not do so on real ones.

The speckle surface is rendered once at ``oversample`` × resolution and then
sampled at the reference positions X(x) of every pixel of a deformed image,
so arbitrary sub-pixel motions are reproduced accurately.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


@dataclass
class SpeckleSurface:
    width: int = 800
    height: int = 300
    speckle_px: float = 4.0       # speckle diameter in image pixels
    density: float = 0.5          # fraction of area covered (roughly)
    oversample: int = 4
    seed: int = 0
    noise: float = 0.0            # grey-level noise σ (0–255 scale)

    def __post_init__(self):
        rng = np.random.default_rng(self.seed)
        o = self.oversample
        pad = 20
        H, W = (self.height + 2 * pad) * o, (self.width + 2 * pad) * o
        r = self.speckle_px / 2 * o
        n = int(self.density * H * W / (np.pi * r * r))
        img = np.zeros((H, W))
        ys = rng.integers(0, H, n)
        xs = rng.integers(0, W, n)
        img[ys, xs] = 1.0
        disk = ndimage.binary_dilation(img > 0, structure=_disk(int(round(r))))
        img = ndimage.gaussian_filter(disk.astype(float), sigma=0.35 * r)
        self._hi = ndimage.spline_filter(220 - 180 * img, order=3)
        self._pad = pad
        self._rng = rng

    def sample(self, X: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """Grey level at reference positions (X, Y) [image px]."""
        o, p = self.oversample, self._pad
        coords = np.stack([(Y + p) * o + (o - 1) / 2, (X + p) * o + (o - 1) / 2])
        out = ndimage.map_coordinates(self._hi, coords, order=3, prefilter=False, mode="nearest")
        if self.noise > 0:
            out = out + self._rng.normal(0, self.noise, out.shape)
        return out

    def reference(self) -> np.ndarray:
        y, x = np.mgrid[0:self.height, 0:self.width].astype(float)
        return self.sample(x, y)


def _disk(r: int) -> np.ndarray:
    y, x = np.mgrid[-r:r + 1, -r:r + 1]
    return x * x + y * y <= r * r


def beam_with_crack_sequence(widths_px=(0, 0.5, 1, 2, 3, 4), crack_x: float = 400.0,
                             hinge_y: float = 0.0, surface: SpeckleSurface | None = None,
                             crack_grey: float = 15.0):
    """Images of a beam side face with one flexural crack opening from the bottom.

    The block right of ``crack_x`` rotates rigidly about the hinge point
    (``crack_x``, ``hinge_y``), so the crack opens linearly with depth –
    ``widths_px[k]`` at the bottom edge, 0 at the hinge. The left block stays
    still. Pixels inside the open crack are dark (``crack_grey``).

    Returns (images, true) where ``true(k, X, Y)`` gives the exact (u, v) of a
    reference point, and ``true.theta_deg[k]`` the block rotation
    (positive = counter-clockwise on screen).
    """
    s = surface or SpeckleSurface()
    H, W = s.height, s.width
    y, x = np.mgrid[0:H, 0:W].astype(float)
    arm = (H - 1) - hinge_y
    thetas = [np.arcsin(w / arm) for w in widths_px]
    images = []
    for t in thetas:
        c, sn = np.cos(t), np.sin(t)
        dx, dy = x - crack_x, y - hinge_y
        Xr = crack_x + c * dx - sn * dy          # reference position if the pixel is on the right block
        Yr = hinge_y + sn * dx + c * dy
        right = Xr >= crack_x
        left = x < crack_x
        X = np.where(right, Xr, x)
        Y = np.where(right, Yr, y)
        img = s.sample(X, Y)
        img[~right & ~left] = crack_grey
        images.append(img)

    def true(k, Xr, Yr):
        Xr, Yr = np.asarray(Xr, float), np.asarray(Yr, float)
        c, sn = np.cos(thetas[k]), np.sin(thetas[k])
        dx, dy = Xr - crack_x, Yr - hinge_y
        u = crack_x + c * dx + sn * dy - Xr
        v = hinge_y - sn * dx + c * dy - Yr
        on_right = Xr >= crack_x
        return np.where(on_right, u, 0.0), np.where(on_right, v, 0.0)

    true.theta_deg = np.degrees(thetas)
    return images, true


def rigid_motion_sequence(angles_deg=(0, 0.5, 1.0, 2.0), shifts_px=((0, 0), (1.3, -0.7), (2.6, -1.4), (5.2, -2.8)),
                          center=None, surface: SpeckleSurface | None = None):
    """Rigid rotation (counter-clockwise on screen, positive) + translation of the whole image."""
    s = surface or SpeckleSurface()
    H, W = s.height, s.width
    cx, cy = center if center is not None else (W / 2, H / 2)
    y, x = np.mgrid[0:H, 0:W].astype(float)
    images = []
    for a, (tx, ty) in zip(angles_deg, shifts_px):
        t = np.radians(a)
        # screen-CCW rotation with y down: x' = c + R(-t) applied in (x, y-down) coordinates
        c, sn = np.cos(t), np.sin(t)
        # inverse map: reference X from current x
        dx, dy = x - cx - tx, y - cy - ty
        X = cx + c * dx - sn * dy
        Y = cy + sn * dx + c * dy
        images.append(s.sample(X, Y))
    return images
