"""Interactive point picking on the reference image (stage 1 – matplotlib).

Usage in a script or Jupyter (with an interactive backend, e.g. ``%matplotlib qt``)::

    pts = pick_points(seq[0], ["A", "B", "C", "D"])
    roi = pick_roi(seq[0])

Left click = place point, right click / Backspace = undo, Enter = finish.
Zoom with the toolbar before clicking for sub-pixel care. A GUI (napari)
replaces this in stage 3.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def pick_points(image: np.ndarray, names: list[str], title: str | None = None) -> dict:
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.imshow(image, cmap="gray")
    ax.set_title(title or f"Click points in order: {', '.join(names)}  (Enter = done)")
    clicks = plt.ginput(n=len(names), timeout=0, show_clicks=True)
    plt.close(fig)
    if len(clicks) != len(names):
        raise RuntimeError(f"Expected {len(names)} clicks, got {len(clicks)}")
    return {n: (float(x), float(y)) for n, (x, y) in zip(names, clicks)}


def pick_roi(image: np.ndarray) -> tuple[int, int, int, int]:
    """Two clicks: top-left and bottom-right corner of the region of interest."""
    p = pick_points(image, ["top-left", "bottom-right"], "Click ROI top-left, then bottom-right")
    (x0, y0), (x1, y1) = p["top-left"], p["bottom-right"]
    return int(min(x0, x1)), int(min(y0, y1)), int(max(x0, x1)), int(max(y0, y1))


def save_points(points: dict, path: str | Path) -> None:
    Path(path).write_text(json.dumps(points, indent=2))


def load_points(path: str | Path) -> dict:
    return {k: tuple(v) for k, v in json.loads(Path(path).read_text()).items()}
