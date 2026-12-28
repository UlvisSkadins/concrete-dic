"""External data (load cell, actuator stroke, LVDT ...) on the image time base.

Typical case: the testing machine logs a CSV at 1–10 Hz, the camera takes an
image every few seconds. We interpolate the machine data to each image time.

Clock alignment
---------------
Camera clock and logger clock rarely agree. Either
* give ``offset_s`` (logger_time = image_time + offset_s), found from a clear
  event visible in both – e.g. the first load step or failure – or with
  ``fit_time_offset`` from a displacement that DIC and a sensor both measured; or
* use absolute timestamps in both and let ``merge_on_time`` subtract them.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


def load_external(path: str | Path, time_col: str = "time", sep: str | None = None,
                  decimal: str = ".", time_format: str | None = None, **read_kw) -> pd.DataFrame:
    """Read a CSV / TXT / Excel file and add a float column ``t_s`` (seconds).

    ``time_col`` may hold seconds (numbers) or date-times (text). For date-times
    the absolute start is stored in ``df.attrs['start_time']``.
    """
    path = Path(path)
    if path.suffix.lower() in (".xlsx", ".xls"):
        df = pd.read_excel(path, **read_kw)
    else:
        df = pd.read_csv(path, sep=sep, decimal=decimal, engine="python", **read_kw)
    if time_col not in df.columns:
        raise KeyError(f"Column {time_col!r} not found. Columns: {list(df.columns)}")
    col = df[time_col]
    if pd.api.types.is_numeric_dtype(col):
        df["t_s"] = col.astype(float)
    else:
        ts = pd.to_datetime(col, format=time_format)
        df.attrs["start_time"] = ts.iloc[0].to_pydatetime()
        df["t_s"] = (ts - ts.iloc[0]).dt.total_seconds()
    return df


def merge_on_time(dic: pd.DataFrame, external: pd.DataFrame, columns: list[str] | None = None,
                  offset_s: float = 0.0, image_start: datetime | None = None,
                  dic_time_col: str = "time_s") -> pd.DataFrame:
    """Add interpolated external columns to the DIC table (one row per image).

    If both ``image_start`` and ``external.attrs['start_time']`` exist, the clock
    difference is taken into account automatically (plus ``offset_s``).
    Values outside the logged time range become NaN.
    """
    ext_start = external.attrs.get("start_time")
    shift = offset_s
    if image_start is not None and ext_start is not None:
        shift += (image_start - ext_start).total_seconds()
    t_img = dic[dic_time_col].to_numpy(float) + shift
    t_ext = external["t_s"].to_numpy(float)
    if columns is None:
        columns = [c for c in external.columns
                   if c != "t_s" and pd.api.types.is_numeric_dtype(external[c])]
    out = dic.copy()
    for c in columns:
        out[c] = np.interp(t_img, t_ext, external[c].to_numpy(float), left=np.nan, right=np.nan)
    return out
