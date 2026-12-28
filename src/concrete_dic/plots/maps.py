"""Strain maps and crack maps drawn over the specimen image."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from ..post.strain import CRACKED, FAILED, StrainField, crack_classes


def _extent(strain: StrainField):
    h = (strain.x[1] - strain.x[0]) / 2 if len(strain.x) > 1 else 0.5
    return (strain.x[0] - h, strain.x[-1] + h, strain.y[-1] + h, strain.y[0] - h)


def plot_strain_map(strain: StrainField, image: np.ndarray | None = None, frame: int = -1,
                    component: str = "e1", vmin: float | None = None, vmax: float | None = None,
                    alpha: float = 0.7, ax=None, cmap: str = "turbo", percent: bool = True,
                    title: str | None = None):
    """Colour map of one strain component, optionally over the grey image."""
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))
    if image is not None:
        ax.imshow(image, cmap="gray")
    e = strain.component(component)[frame] * (100 if percent else 1)
    if vmax is None:
        vmax = np.nanpercentile(e, 99)
    if vmin is None:
        vmin = 0.0 if component == "e1" else np.nanpercentile(e, 1)
    im = ax.imshow(np.ma.masked_invalid(e), extent=_extent(strain), cmap=cmap,
                   vmin=vmin, vmax=vmax, alpha=alpha, interpolation="nearest")
    unit = "%" if percent else "–"
    names = {"e1": "ε₁", "e2": "ε₂", "exx": "εxx", "eyy": "εyy", "exy": "εxy"}
    ax.figure.colorbar(im, ax=ax, label=f"{names.get(component, component)} [{unit}]", shrink=0.8)
    idx = frame if frame >= 0 else strain.exx.shape[0] + frame
    ax.set_title(title or f"{names.get(component, component)}, image {idx}")
    ax.set_xlabel("x [px]")
    ax.set_ylabel("y [px]")
    return ax


def plot_crack_map(strain: StrainField, image: np.ndarray | None = None, frame: int = -1,
                   threshold: float = 2e-3, crack_quality: float | None = 0.95, ax=None,
                   color: str = "red", title: str | None = None, failed_color: str = "orange"):
    """Cracked grid points in ``color``, failed ones in ``failed_color``, over the image.

    Failed points are nearly always a crack too wide to match, but look at the image:
    spalling or an object in front of the specimen gives the same result.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(10, 4))
    if image is not None:
        ax.imshow(image, cmap="gray")
    c = crack_classes(strain, frame, threshold, crack_quality=crack_quality)
    rgba = np.zeros(c.shape + (4,))
    rgba[c == CRACKED] = plt.matplotlib.colors.to_rgba(color)
    rgba[c == FAILED] = plt.matplotlib.colors.to_rgba(failed_color)
    ax.imshow(rgba, extent=_extent(strain), interpolation="nearest")
    idx = frame if frame >= 0 else strain.exx.shape[0] + frame
    ax.set_title(title or f"Crack map (ε₁ > {threshold * 100:.2g} %), image {idx}")
    ax.set_xlabel("x [px]")
    ax.set_ylabel("y [px]")
    return ax
