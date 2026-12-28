"""PC-400-2 – crack widths, deflection under the load and rotations by DIC.

Second analysis of the first real beam, with automatic crack gauges. The first one used
gauges placed by hand, some of which missed a branch of the crack.

Inputs (edit SETTINGS), all in data/PC-400-2/, which git ignores, except the images:
  * camera images DSC05032 … DSC05294 (6000 x 4000 px)
  * PC-400-2.csv – time_s, load_kN, midspan_deflection_mm, lvdt_in_range
  * PC-400-2_points.json – marked points and the old gauges, full-image px in DSC05032
  * PC-400-2_distances.json – measured distances between the marked points
  * PC-400-2_crack_line.json – rough line along the main inclined crack, full-image px

Run:     python examples/pc400_2_analysis.py       (about 10 minutes)
Output:  data/PC-400-2/results_v2/  (CSV + figures)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from concrete_dic import (Gauge, GaugeStation, SubsetEngine, auto_gauges, compute_strain,
                          fit_scale, fit_time_offset, gauge_series, gauges_to_frame,
                          load_external, load_sequence, merge_on_time, trace_crack)
from concrete_dic.plots import plot_crack_map
from concrete_dic.post.autogauge import GaugeCandidates

# ============================== SETTINGS ===================================
DATA = Path(__file__).resolve().parents[1] / "data" / "PC-400-2"
OUT = DATA / "results_v2"
IMAGE_DIR = Path(r"D:\DCIM\100MSDCF")
IMAGES = range(5032, 5295, 2)                      # every 2nd image, 10 s apart
MAP_IMAGES = (5032, 5060, 5080, 5092, 5104, 5116, 5128, 5140, 5148, 5156, 5166, 5176)
PEAK = 5176                                        # gauges must hold up to this image
CROP = (1230, 1190, 4480, 2520)                    # x0, y0, x1, y1 [px]
SURFACE = (2100, 1228, 4450, 2486)                 # painted surface used for map and gauges
SUBSET, STEP = 41, 24
GAUGE_SUBSET = 31                                  # smaller, to leave room at the top edge near C1
QMIN = 0.9                                         # ZNCC for a trusted gauge point
MAX_OFFSET = 230                                   # px, length of the search on each side
FIT_UNTIL_S = 600                                  # time offset from images before this
MAP = dict(threshold=4e-3, crack_quality=None)     # strain only: see crack_quality in the README
OLD_GAUGES = ["C1", "C2", "C3", "C4", "D1", "D2"]
# ===========================================================================


def sequence(numbers):
    return load_sequence([IMAGE_DIR / f"DSC{n:05d}.JPG" for n in numbers], crop=CROP)


def shifted(roi, seq):
    (x0, y0), (x1, y1) = seq.to_crop([roi[:2], roi[2:]]).astype(int)
    return x0, y0, x1, y1


def strain_at_peak():
    """Strain map of the shear span; the images before the peak lead the matching there."""
    seq = sequence(MAP_IMAGES)
    field = SubsetEngine(subset=SUBSET, step=STEP).field(seq, roi=shifted(SURFACE, seq))
    return compute_strain(field.masked(0.8))


def crack_gauges(seq, strain, subset=GAUGE_SUBSET):
    """Traced crack and automatic gauges on it, nearest to the old gauges C1–C4.

    Each place is measured in two directions: across the traced crack (C1 …), and in the
    direction of the old gauge (C1_olddir …) for a fair comparison. The sides of an inclined
    crack also slide, so the opening depends on the direction chosen.
    """
    old = json.loads((DATA / "PC-400-2_points.json").read_text("utf-8"))["points"]
    line = json.loads((DATA / "PC-400-2_crack_line.json").read_text("utf-8"))["line"]
    path = trace_crack(strain, seq.to_crop(line), search_px=60, **MAP)
    stations = [GaugeStation.on_path(g, path, seq.to_crop(np.add(old[g + "a"], old[g + "b"]) / 2))
                for g in ("C1", "C2", "C3", "C4")]
    for st in list(stations):
        d = np.subtract(old[st.name + "a"], old[st.name + "b"])
        stations.append(GaugeStation(st.name + "_olddir", st.x, st.y, *map(float, d / np.hypot(*d))))
    before_peak = range(IMAGES.index(PEAK) + 1)
    autos, tracks = auto_gauges(SubsetEngine(subset=subset), seq, stations, MAX_OFFSET,
                                roi=shifted(SURFACE, seq), required_images=list(before_peak),
                                min_quality=QMIN, strain=strain, **MAP)
    return path, stations, autos, tracks


def main_crack_gauge(g):
    """For a side where the opening keeps growing: end the gauge at its first constant part.

    Meant for a separate crack beside the main one, which this leaves out. Check on the
    crack map that it is one, and not a branch. A side that does become constant at the end
    keeps its point: an earlier constant part there is a wedge between two branches.
    """
    if "no_plateau" not in (g.a.status, g.b.status):
        return None
    ends = []
    for side, s in (("a", g.a), ("b", g.b)):
        if s.status == "no_plateau":
            if not s.levels:
                return None
            j = int(np.argmin(np.abs(g.curve.offset_px - np.mean(s.levels[0][:2]))))
            ends.append(GaugeCandidates.point_name(g.name, side, j))
        else:
            ends.append(s.point)
    return Gauge(g.name + "_main_crack", *ends)


def deflection_mm(tracks, scale):
    """Vertical movement of the line under the load relative to the line at the support."""
    v = {n: scale.to_mm(tracks[n][:, 1] - tracks[n][0, 1]) for n in ("L_top", "L_bot", "R_top", "R_bot")}
    return 0.5 * (v["L_top"] + v["L_bot"]) - 0.5 * (v["R_top"] + v["R_bot"])


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    seq = sequence(IMAGES)
    points = json.loads((DATA / "PC-400-2_points.json").read_text("utf-8"))["points"]
    fit = fit_scale(points, json.loads((DATA / "PC-400-2_distances.json").read_text("utf-8"))["distances_mm"])
    scale = fit.scale
    fit.pairs.to_csv(OUT / "scale.csv", index=False)
    print(f"{len(seq)} images; scale {scale.mm_per_px:.5f} mm/px, spread {fit.spread_percent:.1f} %")

    # marked points and the old gauges, for comparison
    tracks = SubsetEngine(subset=SUBSET).track_points(seq, seq.to_crop(points))
    gauges = [Gauge(f"{g}_old", g + "a", g + "b") for g in OLD_GAUGES] + [
        Gauge("rot_support", "R_top", "R_bot"), Gauge("rot_load", "L_top", "L_bot"),
        Gauge("chord", "L_top", "R_top")]
    res = gauges_to_frame(tracks, gauges, scale, seq.times_s)
    res.insert(1, "file", seq.names)
    for g in OLD_GAUGES:                                   # drop values once a point is lost
        bad = np.cumsum(~(res[f"{g}_old.quality"] >= QMIN)) > 0
        res.loc[bad, [f"{g}_old.opening_mm", f"{g}_old.sliding_mm"]] = np.nan
    res["deflection_dic_mm"] = deflection_mm(tracks, scale)

    # crack gauges
    strain = strain_at_peak()
    path, stations, autos, ctracks = crack_gauges(seq, strain)
    for g in autos:
        print(g.message)
        if g.a.point and g.b.point:
            s = g.series(ctracks, scale, allow_unconfirmed=True)
            for c in ("opening_mm", "quality", "confirmed"):
                res[f"{g.name}.{c}"] = s[c]
        part = main_crack_gauge(g)
        if part:
            s = gauge_series(ctracks, part, scale)
            lost = np.cumsum(~(s["quality"] >= QMIN)) > 0
            res[f"{part.name}.opening_mm"] = s["opening_mm"].where(~lost)
        g.curve.assign(length_mm=scale.to_mm(g.curve.length_px),
                       opening_mm=scale.to_mm(g.curve.opening_px)).to_csv(
                           OUT / f"length_curve_{g.name}.csv", index=False)

    # machine log
    log = load_external(DATA / "PC-400-2.csv", time_col="time_s")
    off = fit_time_offset(seq.times_s, res.deflection_dic_mm, log.t_s, log.midspan_deflection_mm,
                          search_s=(-120, 180), use=seq.times_s < FIT_UNTIL_S)
    print(f"time offset {off.offset_s:+.1f} s (range {off.range_s[0]:+.1f} to {off.range_s[1]:+.1f}), "
          f"gain {off.gain:.3f}, residual {off.residual:.3f} mm, "
          f"{(~off.in_log).sum()} images outside the log")
    res = merge_on_time(res, log, ["load_kN", "midspan_deflection_mm"], offset_s=off.offset_s)
    res["in_log"] = off.in_log
    res.to_csv(OUT / "PC-400-2_dic_results.csv", index=False)
    print(res.loc[IMAGES.index(PEAK), ["file", "load_kN", "deflection_dic_mm", "midspan_deflection_mm"]
                  + sorted(c for c in res if c.startswith("C") and c.endswith("opening_mm"))].to_string())
    figures(seq, scale, strain, path, stations[:4], autos[:4], res, log)


def figures(seq, scale, strain, path, stations, autos, res, log):
    fig, ax = plt.subplots(figsize=(12, 6.5))
    plot_crack_map(strain, seq[IMAGES.index(PEAK)], ax=ax, title="Crack map at peak load", **MAP)
    ax.plot(*path.xy.T, "-", color="cyan", lw=1.5)
    for st, g in zip(stations, autos):
        a, b = (np.array([st.x, st.y]) + s * o * np.array([st.nx, st.ny])
                for s, o in ((-1, g.a.offset_px), (1, g.b.offset_px)))
        ax.plot(*np.transpose([a, b]), "o-" if g.ok else "o--", color="blue", ms=4)
        ax.annotate(g.name, b, color="blue", xytext=(5, 5), textcoords="offset points")
    fig.tight_layout()
    fig.savefig(OUT / "crack_map_peak.png", dpi=130)

    fig, axs = plt.subplots(1, len(autos), figsize=(4 * len(autos), 3.8))
    for g, ax in zip(autos, axs):
        ax.plot(scale.to_mm(g.curve.length_px), scale.to_mm(g.curve.opening_px), ".-")
        ax.axvline(scale.to_mm(g.length_px), color="grey", ls="--", label="chosen length")
        ax.set(xlabel="Gauge length (mm)", ylabel="Opening (mm)",
               ylim=(0, 1.15 * scale.to_mm(g.curve.opening_px.max())),
               title=g.name + ("" if g.ok else " – not confirmed"))
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "opening_against_length.png", dpi=130)

    fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
    for i, g in enumerate(("C1", "C2", "C3", "C4")):
        if f"{g}.opening_mm" in res:
            ok = bool(res[f"{g}.confirmed"].iloc[0])
            axs[0].plot(res[f"{g}.opening_mm"], res.load_kN, ".-", color=f"C{i}",
                        label=g + ("" if ok else " (not confirmed)"))
        axs[0].plot(res[f"{g}_old.opening_mm"], res.load_kN, ":", color=f"C{i}", label=f"{g} old")
    axs[0].set(xlabel="Crack opening (mm)", ylabel="Load (kN)", title="Main inclined crack")
    good = log.lvdt_in_range == 1
    axs[1].plot(log.midspan_deflection_mm[good], log.load_kN[good], color="grey", label="LVDT")
    axs[1].plot(res.deflection_dic_mm, res.load_kN, "o", ms=3, label="DIC")
    axs[1].set(xlabel="Deflection under the load (mm)", ylabel="Load (kN)", title="Deflection")
    for g, label in (("rot_support", "support line R_top–R_bot"), ("chord", "chord L_top–R_top")):
        axs[2].plot(res[f"{g}.rotation_deg"], res.load_kN, ".", label=label)
    axs[2].set(xlabel="Rotation (°)", ylabel="Load (kN)", title="Rotation")
    for ax in axs:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "summary.png", dpi=150)


if __name__ == "__main__":
    main()
