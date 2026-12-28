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
         python examples/pc400_2_analysis.py --adjust C4-1        window with this gauge first
Output:  data/PC-400-2/results_v3/  (CSV + figures)

Width = opening perpendicular to the traced crack. Slip = movement along it, at the crack.
Where the crack has split, C4-1 and C4-2 measure one branch each, and C4 the opening across both on
the line of C4-1. C4.between_mm is what the two branch gauges leave out.
Tracking takes a few minutes the first time. It is kept in CACHE, which may be deleted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np

from concrete_dic import (DisplacementField, Gauge, GaugeEditor, GaugeStation, PointTracks,
                          SubsetEngine, compare_branches, compute_strain, find_branches, fit_scale,
                          fit_time_offset, gauges_to_frame, load_external, load_gauges,
                          load_sequence, merge_on_time, place_gauges, save_gauges,
                          station_opposite, trace_crack)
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
# Where the crack has split: one gauge on each branch, the second opposite the first one
SPLIT = {"C4": ("C4-1", "C4-2")}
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
        self.stations = [GaugeStation.on_path(SPLIT[g][0] if g in SPLIT else g, self.path,
                                              seq.to_crop(np.add(old[g + "a"], old[g + "b"]) / 2))
                         for g in s["gauges"]]
        self.paths, self.neighbours = {st.name: self.path for st in self.stations}, {}
        self.checks = dict(required_images=list(range(self.last + 1)), min_quality=QMIN,
                           strain=self.strain, **MAP)

    def split(self, saved):
        """Add the second gauge where the crack has split, on the longest branch opposite the first."""
        for first, second in SPLIT.values():
            if first not in self.paths or second in self.paths:
                continue
            st = saved[first].station if first in saved else next(s for s in self.stations if s.name == first)
            for branch in find_branches(self.strain, self.path, MAX_OFFSET, **MAP):
                try:
                    self.stations.append(station_opposite(second, st, branch, MAX_OFFSET))
                except ValueError:                         # this branch is somewhere else
                    continue
                self.paths[second] = branch
                self.neighbours |= {first: [branch], second: [self.path]}
                break
            else:
                raise ValueError(f"No second branch found opposite {first}")

    def place(self, pool, saved):
        self.split(saved)
        self.placed = place_gauges(SubsetEngine(subset=GAUGE_SUBSET), self.seq, self.stations, MAX_OFFSET,
                                   self.paths, saved, roi=self.roi, neighbours=self.neighbours,
                                   track=lambda p: track_rows(pool, p), **self.checks)
        return self.placed.records

    def editors(self) -> list[GaugeEditor]:
        out = []
        for name in self.placed.gauges:
            out.append(GaugeEditor(SubsetEngine(subset=GAUGE_SUBSET), self.seq, self.paths[name],
                                   self.placed, name, neighbours=self.neighbours.get(name),
                                   quick_images=[IMAGES.index(n) for n in self.settings["maps"]],
                                   share=out[0] if out else None, roi=self.roi, **self.checks))
        return out

    def totals(self):
        """(name, gauge across both branches, the two gauges) where the crack has split."""
        return [(n, self.placed.wholes[one], [self.placed.gauges[one], self.placed.gauges[two]])
                for n, (one, two) in SPLIT.items() if one in self.placed.wholes]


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
        from concrete_dic.gauge_window import adjust_gauges

        def save(r):
            records[r.name] = r
            save_gauges(records, GAUGE_FILE, ref, seq.to_full)
            print(f"{r.name}: saved, {r.status}")
        for c in cracks:                                   # one window per crack, with all its gauges
            first = [n for n in adjust if n in c.placed.records]
            if first:
                adjust_gauges(c.editors(), scale, first[0], save)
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
        for name, whole, parts in c.totals():
            t = c.placed.tracks
            s = whole.series(t, scale, allow_unconfirmed=True)
            for q in ("opening_mm", "slip_mm", "quality"):
                res[f"{name}.{q}"] = s[q]
            res[f"{name}.confirmed"] = s["confirmed"] & (res["image"] <= c.last)
            res[f"{name}.between_mm"] = compare_branches(whole, t, [(g, t) for g in parts], scale)["between_mm"]
            print(f"{name}, across both branches: " + whole.describe(scale).split(": ", 1)[1])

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
    cols = [f"{n}.{q}" for c in cracks for n in [*c.placed.gauges, *(t[0] for t in c.totals())]
            for q in ("opening_mm", "slip_mm", "between_mm")]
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
        for path in c.paths.values():
            ax.plot(*path.xy.T, "-", color="cyan", lw=1.5)
        for name, g in c.placed.gauges.items():
            if g.a.point and g.b.point:
                a, b = (c.placed.tracks[p][0] for p in (g.a.point, g.b.point))
                ax.plot(*np.transpose([a, b]), "o-" if g.ok else "o--", color="blue", ms=4)
                ax.annotate(name, b, color="blue", xytext=(5, 5), textcoords="offset points")
    fig.tight_layout()
    fig.savefig(OUT / "crack_maps.png", dpi=110)

    named = [(n, g) for c in cracks for n, g in c.placed.gauges.items()]
    fig, axs = plt.subplots(2, 4, figsize=(18, 7.5), squeeze=False)
    for ax in axs.flat[len(named):]:
        ax.set_visible(False)
    for (name, g), ax in zip(named, axs.flat):
        for side, sign, color in (("a", -1, "#257de0"), ("b", 1, "#f47230")):
            s, w = getattr(g, side), scale.to_mm(g.side_curve(side)[1])
            ax.plot(sign * scale.to_mm(g.curve["offset_px"]), w, ".-", color=color)
            ax.plot(sign * scale.to_mm(s.offset_px), 0, "o", color=color, ms=9, clip_on=False, zorder=5,
                    label=f"point {side}")
            ax.axvline(sign * scale.to_mm(s.plateau_px[0]), color="green", ls="--", lw=1)
        ax.axvline(0, color="black", lw=2)
        ax.set(xlabel="Distance from the crack (mm), a left, b right", ylabel="w (mm)",
               title=name + (", by hand" if g.manual else "") + f" – {g.status}")
        ax.set_ylim(min(0, ax.get_ylim()[0]), 1.1 * ax.get_ylim()[1])
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "width_against_distance.png", dpi=110)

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
                   choices=[n for c in CRACKS.values() for g in c["gauges"] for n in SPLIT.get(g, (g,))],
                   help="open the window of the crack with this gauge, e.g. --adjust C4-1 or C4-1 D1")
    adjust = p.parse_args().adjust
    matplotlib.use("TkAgg" if adjust else "Agg")
    main(adjust)
