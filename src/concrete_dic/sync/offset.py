"""Clock difference between camera and logger, from a displacement that both have measured."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class TimeOffset:
    """Result of ``fit_time_offset``; ``log_time = image_time + offset_s``.

    offset_s     best offset
    gain         reference ≈ gain × DIC displacement. Far from 1: wrong scale, wrong
                 points, or a sensor that measures something else.
    residual     root mean square of reference − gain × DIC, in the unit of the reference
    range_s      offsets that fit about equally well (95 %, for independent errors – with
                 slow drifts the real uncertainty is larger). A wide range means that
                 the data do not fix the offset.
    n_images     images used at the best offset
    in_log       for every image: does its time fall inside the log?
    curve        residual and gain for every offset tried

    After such a fit the agreement of DIC and sensor is no longer an independent check of
    the timing, only of the shape and the gain.
    """

    offset_s: float
    gain: float
    residual: float
    range_s: tuple[float, float]
    n_images: int
    in_log: np.ndarray
    curve: pd.DataFrame


def fit_time_offset(image_time_s, displacement, log_time_s, reference,
                    search_s: tuple[float, float] = (-120.0, 120.0), step_s: float = 0.5,
                    use=None, min_inside: float = 0.8) -> TimeOffset:
    """Find the offset at which a DIC displacement fits a sensor (e.g. an LVDT) best.

    image_time_s, displacement : one value per image; NaN is ignored
    log_time_s, reference      : the sensor record, in any unit (the gain absorbs it)
    search_s, step_s : offsets to try; the best one is then refined
    use        : bool array, images to use – e.g. only those before the peak, or while the
                 sensor was in range
    min_inside : at least this part of the used images must fall inside the log

    Both displacements must start from the same zero, so image 0 should be taken before
    loading starts. Raises ValueError if the best offset lies at an end of ``search_s``.
    """
    t = np.asarray(image_time_s, float)
    d = np.asarray(displacement, float)
    tl, r = np.asarray(log_time_s, float), np.asarray(reference, float)
    good = np.isfinite(tl) & np.isfinite(r)
    order = np.argsort(tl[good], kind="stable")
    tl, r = tl[good][order], r[good][order]
    sel = np.isfinite(t) & np.isfinite(d)
    if use is not None:
        sel &= np.asarray(use, bool)
    ts, ds = t[sel], d[sel]
    if len(ts) < 5 or len(tl) < 2:
        raise ValueError("Too few images or log values to fit a time offset")
    if np.ptp(ds) == 0:
        raise ValueError("The DIC displacement does not change, so it cannot fix the offset")
    need = max(5, int(np.ceil(min_inside * len(ts))))

    def fit(tau):
        """(mean square residual, gain, number of images)"""
        inside = (ts + tau >= tl[0]) & (ts + tau <= tl[-1])
        n = int(inside.sum())
        x = ds[inside]
        if n < need or not (x @ x > 0):
            return np.inf, np.nan, n
        y = np.interp(ts[inside] + tau, tl, r)
        g = (y @ x) / (x @ x)
        return float(np.mean((y - g * x) ** 2)), float(g), n

    taus = np.arange(search_s[0], search_s[1] + step_s / 2, step_s)
    tried = [fit(tau) for tau in taus]
    ms = np.array([f[0] for f in tried])
    if not np.isfinite(ms).any():
        raise ValueError("At no offset in the search range do enough images fall inside the log")
    k = int(np.argmin(ms))
    valid = np.flatnonzero(np.isfinite(ms))
    if k in (valid[0], valid[-1]):
        raise ValueError(f"The best offset ({taus[k]:.1f} s) lies at the end of the range that could "
                         "be searched. Widen search_s, or check the signals.")

    # Noise in the log makes the misfit slightly jagged, so neither its lowest point nor the
    # places where it crosses a limit can be read off directly. A parabola through the
    # points around the minimum smooths this out.
    chi2 = 3.84 / max(tried[k][2] - 2, 1)                  # χ² with one parameter, 95 %
    near = np.flatnonzero(ms <= ms[k] * (1 + 4 * chi2))    # about twice the 95 % range
    lo, hi = min(near[0], k - 2), max(near[-1], k + 2)
    w = np.arange(max(lo, valid[0]), min(hi, valid[-1]) + 1)
    c2, c1, c0 = np.polyfit(taus[w] - taus[k], ms[w], 2)
    tau, half = float(taus[k]), None
    if c2 > 0 and abs(c1 / (2 * c2)) <= taus[w[-1]] - taus[w[0]]:
        tau += -c1 / (2 * c2)
        floor = max(c0 - c1 ** 2 / (4 * c2), 0.0)
        half = float(np.sqrt(max(floor, ms[k]) * chi2 / c2))
    best, gain, n = fit(tau)
    if half is None or not np.isfinite(best):              # no clear minimum: say so by the range
        tau = float(taus[k])
        best, gain, n = fit(tau)
        range_s = (float(taus[w[0]]), float(taus[w[-1]]))
    else:
        range_s = (max(tau - half, float(taus[valid[0]])), min(tau + half, float(taus[valid[-1]])))

    return TimeOffset(
        offset_s=tau, gain=gain, residual=float(np.sqrt(best)), range_s=range_s,
        n_images=n, in_log=(t + tau >= tl[0]) & (t + tau <= tl[-1]),
        curve=pd.DataFrame({"offset_s": taus, "residual": np.sqrt(ms), "gain": [f[1] for f in tried]}))
