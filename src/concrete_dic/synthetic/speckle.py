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


def branched_crack_sequence(widths_px=(0, 1, 2, 4, 6), share: float = 0.4,
                            separation_px: float = 90.0, junction=(210.0, 110.0),
                            angle_deg: float = 0.0, slip_ratio: float = 0.0, rotation_deg=0.0,
                            surface: SpeckleSurface | None = None, crack_grey: float = 15.0):
    """Images of a crack that splits into two branches with a wedge between them.

    Three rigid blocks: A stays still, B moves away from it by ``widths_px[k]``
    along the crack normal, and the wedge W between the branches by ``share`` of
    that. So the total opening is known everywhere, and a gauge that crosses only
    the A–W branch sees ``share * widths_px[k]`` of it, with perfectly matching points.

    Local coordinates: s along the crack, n along its normal from A to B, zero at
    ``junction``. For s < 0 there is a single crack at n = 0. For s > 0 the branches
    run apart at 45° until they are ``separation_px`` from each other, then parallel.

    angle_deg     direction of the normal: 0 = to the right (vertical crack that
                  branches downwards), positive = turned clockwise on screen
    slip_ratio    sliding of B along the crack, as a part of the opening
    rotation_deg  rotation of B about the junction (counter-clockwise on screen, one
                  value, or one per image). The opening then varies along the crack.

    Returns (images, true). ``true(k, X, Y)`` gives the exact (u, v) of reference points,
    ``true.point(s, n)`` the image coordinates of a local point, ``true.normal`` the unit
    normal and ``true.block(X, Y)`` 0 for A, 1 for W, 2 for B.
    """
    surf = surface or SpeckleSurface(width=420, height=420)
    y, x = np.mgrid[0:surf.height, 0:surf.width].astype(float)
    jx, jy = junction
    a = np.radians(angle_deg)
    nrm, tan = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
    rot = np.radians(np.broadcast_to(np.asarray(rotation_deg, float), len(widths_px)))
    move = [w * (nrm + slip_ratio * tan) for w in widths_px]

    def block(X, Y):
        dx, dy = np.asarray(X, float) - jx, np.asarray(Y, float) - jy
        s, n = dx * tan[0] + dy * tan[1], dx * nrm[0] + dy * nrm[1]
        half = np.clip(s, 0, separation_px / 2)
        return np.where(n < -half, 0, np.where(n >= half, 2, 1))

    def motion(k, b):
        """Rotation (cos, sin) and translation of block b in image k."""
        t = rot[k] if b == 2 else 0.0
        return np.cos(t), np.sin(t), (0.0, share, 1.0)[b] * move[k]

    def true(k, X, Y):
        X, Y = np.asarray(X, float), np.asarray(Y, float)
        b, dx, dy = block(X, Y), X - jx, Y - jy
        u, v = np.zeros(np.shape(X)), np.zeros(np.shape(X))
        for i in range(3):
            c, sn, d = motion(k, i)
            u = np.where(b == i, c * dx + sn * dy + d[0] - dx, u)
            v = np.where(b == i, -sn * dx + c * dy + d[1] - dy, v)
        return u, v

    images = []
    for k in range(len(widths_px)):
        X, Y, hit = np.zeros(x.shape), np.zeros(x.shape), np.zeros(x.shape, bool)
        for i in range(3):
            c, sn, d = motion(k, i)
            dx, dy = x - jx - d[0], y - jy - d[1]
            Xi, Yi = jx + c * dx - sn * dy, jy + sn * dx + c * dy
            inside = block(Xi, Yi) == i
            X[inside], Y[inside] = Xi[inside], Yi[inside]
            hit |= inside
        img = surf.sample(X, Y)
        img[~hit] = crack_grey
        images.append(img)

    true.block = block
    true.normal = nrm
    true.point = lambda s, n: (jx + s * tan[0] + n * nrm[0], jy + s * tan[1] + n * nrm[1])
    return images, true
