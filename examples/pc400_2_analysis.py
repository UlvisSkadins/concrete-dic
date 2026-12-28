"""PC-400-2 – crack widths, deflection under the load and rotations by DIC.

Third analysis of the first real beam. Crack gauges are placed automatically. The ones that
need it are adjusted by hand, and the decisions are kept in a file for later runs.

Inputs (edit SETTINGS), all in data/PC-400-2/, which git ignores, except the images:
  * camera images DSC05032 … DSC05294 (6000 x 4000 px)
  * PC-400-2.csv – time_s, load_kN, midspan_deflection_mm, lvdt_in_range
  * PC-400-2_points.json – marked points and the old gauges, full-image px in DSC05032
  * PC-400-2_distances.json – measured distances between the marked points
  * PC-400-2_crack_line.json, …_D.json – rough lines along the two inclined cracks
  * PC-400-2_gauges.json – the crack gauges, written by this script

Run:     python examples/pc400_2_analysis.py                      no window
         python examples/pc400_2_analysis.py --adjust C1 C4       adjust these gauges first
Output:  data/PC-400-2/results_v3/  (CSV + figures)

Width = opening perpendicular to the traced crack. Slip = movement along it, at the crack.
Tracking takes a few minutes the first time. It is kept in CACHE, which may be deleted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import matplotlib
import numpy as np

from concrete_dic import (DisplacementField, Gauge, GaugeEditor, GaugeStation, PointTracks,
                          SubsetEngine, compute_strain, fit_scale, fit_time_offset,
                          gauges_to_frame, load_external, load_gauges, load_sequence,
                          merge_on_time, place_gauges, save_gauges, trace_crack)
from concrete_dic.engine import base, builtin

# ============================== SETTINGS ===================================
DATA = Path(__file__).resolve().parents[1] / "data" / "PC-400-2"
OUT = DATA / "results_v3"
GAUGE_FILE = DATA / "PC-400-2_gauges.json"
CACHE = Path.home() / ".cache" / "concrete_dic" / "PC-400-2"     # not in the synchronised folder
WORKERS = 6                                        # processes, about 0.5 GB each
IMAGE_DIR = Path(r"D:\DCIM\100MSDCF")
IMAGES = range(5032, 5295, 2)                      # every 2nd image, 10 s apart
CROP = (1230, 1190, 4480, 2520)                    # x0, y0, x1, y1 [px]
SUBSET, STEP = 41, 24
GAUGE_SUBSET = 31                                  # smaller, to leave room at the top edge near C1
QMIN = 0.9                                         # ZNCC for a trusted gauge point
MAX_OFFSET = 230                                   # px, length of the search on each side
FIT_UNTIL_S = 600                                  # time offset from images before this
PEAK = 5176
MAP = dict(threshold=4e-3, crack_quality=None)     # strain only: see crack_quality in the README
OLD_GAUGES = ["C1", "C2", "C3", "C4", "D1", "D2"]
# One entry per crack. The gauges must hold up to the image ``last``; ``maps`` lead the matching
# to the strain map (the last of them), and are the images of the quick check in the window.
CRACKS = {
    "C": dict(line="PC-400-2_crack_line.json", gauges=["C1", "C2", "C3", "C4"], last=PEAK,
              surface=(2100, 1228, 4450, 2486),
              maps=(5032, 5060, 5080, 5092, 5104, 5116, 5128, 5140, 5148, 5156, 5166, 5176)),
    # checked to the end of the log
    "D": dict(line="PC-400-2_crack_line_D.json", gauges=["D1", "D2"], last=5288,
              surface=(1870, 1570, 3290, 2486),
              maps=(5032, 5080, 5128, 5176, 5200, 5230, 5232, 5234, 5236, 5260, 5284)),
}
# Second value at the same place, reported only as a note: C4 is given for the two main
# branches, and this one stays automatic, with the thin cracks beside them inside.
NOTES = {"C4_with_thin_cracks": "C4"}
# ===========================================================================


def sequence(numbers, crop=CROP):
    return load_sequence([IMAGE_DIR / f"DSC{n:05d}.JPG" for n in numbers], crop=crop)


def shifted(roi, seq):
    (x0, y0), (x1, y1) = seq.to_crop([roi[:2], roi[2:]]).astype(int)
    return x0, y0, x1, y1


# --- slow parts: in parallel, and kept between runs ------------------------------------------
def _cache_file(kind, *what) -> Path:
    code = b"".join(Path(m.__file__).read_bytes() for m in (base, builtin))
    key = json.dumps([str(IMAGE_DIR), CROP, *what], default=str).encode()
    return CACHE / f"{kind}_{hashlib.sha256(key + code).hexdigest()[:16]}.npz"


def _save(file, **arrays):
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(f".{os.getpid()}.tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(file)


def track_job(numbers, points, subset, margin=200) -> PointTracks:
    """Track points in the part of the images around them; ``margin`` px allows for movement."""
    numbers = list(numbers)
    points = {n: tuple(round(float(v), 6) for v in p) for n, p in points.items()}
    file = _cache_file("tracks", numbers, points, subset)
    if not file.exists():
        xy, size = np.array(list(points.values())), np.subtract(CROP[2:], CROP[:2])
        x0, y0 = np.maximum(xy.min(axis=0) - margin, 0).astype(int).tolist()
        x1, y1 = np.minimum(xy.max(axis=0) + margin, size).astype(int).tolist()
        part = sequence(numbers, (CROP[0] + x0, CROP[1] + y0, CROP[0] + x1, CROP[1] + y1))
        t = SubsetEngine(subset=subset).track_points(part, {n: (x - x0, y - y0) for n, (x, y) in points.items()})
        _save(file, names=np.array(t.names), xy=t.xy + [x0, y0], quality=t.quality)
    with np.load(file) as d:
        return PointTracks([str(n) for n in d["names"]], d["xy"], d["quality"])


def field_job(numbers, surface) -> DisplacementField:
    file = _cache_file("field", numbers, surface, SUBSET, STEP)
    if not file.exists():
        seq = sequence(numbers)
        f = SubsetEngine(subset=SUBSET, step=STEP).field(seq, roi=shifted(surface, seq))
        _save(file, x=f.x, y=f.y, u=f.u, v=f.v, quality=f.quality, status=f.status)
    with np.load(file) as d:
        return DisplacementField(*(d[n] for n in ("x", "y", "u", "v", "quality", "status")))


def track_rows(pool, points) -> PointTracks:
    """Rows of candidate points, one job per gauge, so that an adjusted one is done alone."""
    rows = {}
    for n, p in points.items():
        rows.setdefault(n.split(":")[0], {})[n] = p
    parts = list(pool.map(track_job, *zip(*((IMAGES, r, GAUGE_SUBSET) for r in rows.values()))))
    return PointTracks([n for t in parts for n in t.names],
                       np.concatenate([t.xy for t in parts], axis=1),
                       np.concatenate([t.quality for t in parts], axis=1))


# --- crack gauges ----------------------------------------------------------------------------
class Crack:
    """One traced crack with its gauges."""

    def __init__(self, key, seq, field, old):
        s = CRACKS[key]
        self.seq, self.settings, self.last = seq, s, IMAGES.index(s["last"])
        self.roi = shifted(s["surface"], seq)
        self.strain = compute_strain(field.masked(0.8))
        line = json.loads((DATA / s["line"]).read_text("utf-8"))["line"]
        self.path = trace_crack(self.strain, seq.to_crop(line), search_px=60, **MAP)
        self.stations = [GaugeStation.on_path(g, self.path, seq.to_crop(np.add(old[g + "a"], old[g + "b"]) / 2))
                         for g in s["gauges"]]
        self.stations += [replace(st, name=n) for n, main in NOTES.items()
                          for st in self.stations if st.name == main]
        self.checks = dict(required_images=list(range(self.last + 1)), min_quality=QMIN,
                           strain=self.strain, **MAP)

    def place(self, pool, saved):
        self.placed = place_gauges(SubsetEngine(subset=GAUGE_SUBSET), self.seq, self.stations, MAX_OFFSET,
                                   self.path, saved, NOTES, roi=self.roi,
                                   track=lambda p: track_rows(pool, p), **self.checks)
        return self.placed.records

    def editor(self, name) -> GaugeEditor:
        return GaugeEditor(SubsetEngine(subset=GAUGE_SUBSET), self.seq, self.path, self.placed, name,
                           quick_images=[IMAGES.index(n) for n in self.settings["maps"]],
                           roi=self.roi, **self.checks)


def crack_gauges(seq, scale, old, adjust=(), pool=None):
    """Both cracks with their gauges: saved ones where there are any, else automatic."""
    fields = pool.map(field_job, *zip(*((c["maps"], c["surface"]) for c in CRACKS.values())))
    cracks = [Crack(k, seq, f, old) for k, f in zip(CRACKS, fields)]
    ref = seq.names[0]
    records = load_gauges(GAUGE_FILE, ref, seq.to_crop) if GAUGE_FILE.exists() else {}
    known = set(records)
    for c in cracks:
        records |= c.place(pool, records)
    if set(records) != known:
        save_gauges(records, GAUGE_FILE, ref, seq.to_full)
    if adjust:
        from concrete_dic.gauge_window import adjust_gauge
        for name in adjust:
            c = next(c for c in cracks if name in c.placed.records)
            r = adjust_gauge(c.editor(name), scale)
            print(f"{name}: " + ("left as it was" if r is None else f"saved, {r.status}"))
            if r is not None:
                records[name] = r
                save_gauges(records, GAUGE_FILE, ref, seq.to_full)
        for c in cracks:
            records |= c.place(pool, records)
    return cracks


def deflection_mm(tracks, scale):
    """Vertical movement of the line under the load relative to the line at the support."""
    v = {n: scale.to_mm(tracks[n][:, 1] - tracks[n][0, 1]) for n in ("L_top", "L_bot", "R_top", "R_bot")}
    return 0.5 * (v["L_top"] + v["L_bot"]) - 0.5 * (v["R_top"] + v["R_bot"])


def main(adjust=()):
    OUT.mkdir(parents=True, exist_ok=True)
    seq = sequence(IMAGES)
    points = json.loads((DATA / "PC-400-2_points.json").read_text("utf-8"))["points"]
    fit = fit_scale(points, json.loads((DATA / "PC-400-2_distances.json").read_text("utf-8"))["distances_mm"])
    scale = fit.scale
    fit.pairs.to_csv(OUT / "scale.csv", index=False)
    print(f"{len(seq)} images; scale {scale.mm_per_px:.5f} mm/px, spread {fit.spread_percent:.1f} %")

    with ProcessPoolExecutor(WORKERS) as pool:
        marked = pool.submit(track_job, IMAGES, seq.to_crop(points), SUBSET)
        cracks = crack_gauges(seq, scale, points, adjust, pool)
        tracks = marked.result()

    # marked points and the old gauges, for comparison
    gauges = [Gauge(f"{g}_old", g + "a", g + "b") for g in OLD_GAUGES] + [
        Gauge("rot_support", "R_top", "R_bot"), Gauge("rot_load", "L_top", "L_bot"),
        Gauge("chord", "L_top", "R_top")]
    res = gauges_to_frame(tracks, gauges, scale, seq.times_s)
    res.insert(1, "file", seq.names)
    for g in OLD_GAUGES:                                   # drop values once a point is lost
        bad = np.cumsum(~(res[f"{g}_old.quality"] >= QMIN)) > 0
        res.loc[bad, [f"{g}_old.opening_mm", f"{g}_old.sliding_mm"]] = np.nan
    res["deflection_dic_mm"] = deflection_mm(tracks, scale)

    for c in cracks:
        for name, g in c.placed.gauges.items():
            print(g.describe(scale))
            if g.a.point is None or g.b.point is None:
                continue
            s = g.series(c.placed.tracks, scale, allow_unconfirmed=True)
            for q in ("opening_mm", "slip_mm", "quality"):
                res[f"{name}.{q}"] = s[q]
            # the checks say nothing about images after the last required one
            res[f"{name}.confirmed"] = s["confirmed"] & (res["image"] <= c.last)
            curve = g.curve[["offset_px"]].copy()
            for side in "ab":
                length, opening = g.side_curve(side)
                curve[f"length_mm_moving_{side}"] = scale.to_mm(length)
                curve[f"opening_mm_moving_{side}"] = scale.to_mm(opening)
            curve.to_csv(OUT / f"length_curve_{name}.csv", index=False)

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
    cols = [f"{n}.{q}" for c in cracks for n in c.placed.gauges for q in ("opening_mm", "slip_mm")]
    print(res.loc[sorted({c.last for c in cracks}), ["file", "load_kN", "deflection_dic_mm",
          "midspan_deflection_mm"] + [c for c in cols if c in res]].T.to_string())
    figures(seq, scale, cracks, res, log)


def figures(seq, scale, cracks, res, log):
    import matplotlib.pyplot as plt

    from concrete_dic.plots import plot_crack_map
    fig, axs = plt.subplots(len(cracks), 1, figsize=(12, 6 * len(cracks)))
    for ax, c in zip(axs, cracks):
        n = c.settings["maps"][-1]
        plot_crack_map(c.strain, seq[IMAGES.index(n)], ax=ax, title=f"Crack map, DSC{n:05d}", **MAP)
        ax.plot(*c.path.xy.T, "-", color="cyan", lw=1.5)
        for name, g in c.placed.gauges.items():
            if g.a.point and g.b.point and name not in NOTES:
                a, b = (c.placed.tracks[p][0] for p in (g.a.point, g.b.point))
                ax.plot(*np.transpose([a, b]), "o-" if g.ok else "o--", color="blue", ms=4)
                ax.annotate(name, b, color="blue", xytext=(5, 5), textcoords="offset points")
    fig.tight_layout()
    fig.savefig(OUT / "crack_maps.png", dpi=110)

    named = [(n, g) for c in cracks for n, g in c.placed.gauges.items() if n not in NOTES]
    fig, axs = plt.subplots(2, 3, figsize=(14, 7.5))
    for (name, g), ax in zip(named, axs.flat):
        for side, color in (("a", "#257de0"), ("b", "#f47230")):
            length, opening = g.side_curve(side)
            ax.plot(scale.to_mm(length), scale.to_mm(opening), ".-", color=color, label=f"point {side} moved")
        ax.axvline(scale.to_mm(g.length_px), color="grey", ls="--", label="this gauge")
        ax.set(xlabel="Gauge length (mm)", ylabel="Opening (mm)",
               title=name + (", by hand" if g.manual else "") + ("" if g.ok else " – not confirmed"))
        ax.set_ylim(min(0, ax.get_ylim()[0]), 1.1 * ax.get_ylim()[1])
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "opening_against_length.png", dpi=120)

    fig, axs = plt.subplots(1, 4, figsize=(18, 4.2))
    for i, (name, g) in enumerate(named):
        if f"{name}.opening_mm" in res:
            label = name + ("" if g.ok else " (not confirmed)")
            axs[0].plot(res[f"{name}.opening_mm"], res.load_kN, ".-", color=f"C{i}", label=label)
            axs[1].plot(res[f"{name}.slip_mm"], res.load_kN, ".-", color=f"C{i}", label=label)
    axs[0].set(xlabel="Crack width (mm)", ylabel="Load (kN)", title="Width, perpendicular to the crack")
    axs[1].set(xlabel="Slip (mm)", ylabel="Load (kN)", title="Slip along the crack")
    good = log.lvdt_in_range == 1
    axs[2].plot(log.midspan_deflection_mm[good], log.load_kN[good], color="grey", label="LVDT")
    axs[2].plot(res.deflection_dic_mm, res.load_kN, "o", ms=3, label="DIC")
    axs[2].set(xlabel="Deflection under the load (mm)", ylabel="Load (kN)", title="Deflection")
    for g, label in (("rot_support", "support line R_top–R_bot"), ("chord", "chord L_top–R_top")):
        axs[3].plot(res[f"{g}.rotation_deg"], res.load_kN, ".", label=label)
    axs[3].set(xlabel="Rotation (°)", ylabel="Load (kN)", title="Rotation")
    for ax in axs:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "summary.png", dpi=130)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Crack widths, slip and deflection of PC-400-2")
    p.add_argument("--adjust", nargs="+", default=[], metavar="GAUGE",
                   choices=[g for c in CRACKS.values() for g in c["gauges"]],
                   help="open a window for these gauges first, e.g. --adjust C1 C4")
    adjust = p.parse_args().adjust
    matplotlib.use("TkAgg" if adjust else "Agg")
    main(adjust)
