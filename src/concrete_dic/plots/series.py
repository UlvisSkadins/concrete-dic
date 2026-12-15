"""Diagrams from the results table: quantity vs time, vs load, vs image number."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd


def plot_series(df: pd.DataFrame, y: str | list[str], x: str = "time_s", ax=None,
                marker: str = "o", xlabel: str | None = None, ylabel: str | None = None):
    """Plot one or more columns against ``x`` (time_s, image, a load column ...)."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    for col in [y] if isinstance(y, str) else y:
        ax.plot(df[x], df[col], marker=marker, ms=3, label=col)
    ax.set_xlabel(xlabel or x)
    ax.set_ylabel(ylabel or (y if isinstance(y, str) else ""))
    ax.grid(True, alpha=0.3)
    if not isinstance(y, str):
        ax.legend()
    return ax


def plot_xy(df: pd.DataFrame, x: str, y: str, **kw):
    """E.g. crack width (x) vs load (y), or rotation vs moment."""
    return plot_series(df, y=y, x=x, **kw)
