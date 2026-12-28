"""Template for analysing a real test. Copy it next to your test data and edit SETTINGS.

Steps
1. images + times          (EXIF, or a fixed interval)
2. scale                   (two points a known distance apart)
3. points and gauges       (picked once by clicking, then saved to points.json)
4. tracking + strain field
5. merge with the testing-machine log
6. export results.csv and figures

Run from a terminal:  python run_test_template.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from concrete_dic import (Gauge, Scale, SubsetEngine, compute_strain, gauges_to_frame,
                          load_external, load_sequence, merge_on_time)
from concrete_dic.pick import load_points, pick_points, pick_roi, save_points
from concrete_dic.plots import plot_crack_map, plot_strain_map, plot_xy

# ============================== SETTINGS ===================================
TEST_DIR = Path(r"C:\path\to\test\B1")        # folder of this test
IMAGES = TEST_DIR / "images"                   # camera images
PATTERN = "*.JPG"
INTERVAL_S = None                              # e.g. 5.0 if EXIF time is missing / unreliable

SCALE_DISTANCE_MM = 500.0                      # distance between the two scale points
LOG_FILE = TEST_DIR / "machine_log.csv"        # None if there is no log
LOG_TIME_COL = "time"                          # seconds or date-time
LOG_COLUMNS = ["load_kN"]                      # columns to bring over
LOG_OFFSET_S = 0.0                             # logger_time = image_time + offset

POINT_NAMES = ["A", "B", "C", "D"]             # A–B across a crack, C–D for rotation ...
# A crack gauge must span every branch of the crack – see auto_gauges in the README
GAUGES = [Gauge("crack1", "A", "B"), Gauge("rot1", "C", "D")]

SUBSET = 41                                    # px, ≥ 3 speckles across
STEP = 15                                      # px, grid spacing for the field
RUN_FIELD = True
CRACK_THRESHOLD = 2e-3                         # e1 for crack map
CRACK_QUALITY = 0.8                            # ZNCC below this is a crack; well below sound concrete
OUT = TEST_DIR / "dic_results"
# ===========================================================================

OUT.mkdir(exist_ok=True)
seq = load_sequence(IMAGES, PATTERN, interval_s=INTERVAL_S)
print(f"{len(seq)} images, time from {seq.time_source}, last at {seq.times_s[-1]:.0f} s")
ref = seq[0]

# --- scale and points: click once, re-used on later runs
pts_file = OUT / "points.json"
if pts_file.exists():
    saved = load_points(pts_file)
else:
    saved = pick_points(ref, ["scale1", "scale2"] + POINT_NAMES)
    save_points(saved, pts_file)
scale = Scale.from_points(saved["scale1"], saved["scale2"], SCALE_DISTANCE_MM)
points = {n: saved[n] for n in POINT_NAMES}
print(f"scale: {scale.mm_per_px:.4f} mm/px")

engine = SubsetEngine(subset=SUBSET, step=STEP, verbose=True)
tracks = engine.track_points(seq, points)
res = gauges_to_frame(tracks, GAUGES, scale, seq.times_s)
res.insert(1, "file", seq.names)

if LOG_FILE and Path(LOG_FILE).exists():
    log = load_external(LOG_FILE, time_col=LOG_TIME_COL)
    res = merge_on_time(res, log, LOG_COLUMNS, offset_s=LOG_OFFSET_S,
                        image_start=seq.start_time if seq.time_source == "exif" else None)
res.to_csv(OUT / "results.csv", index=False)

if RUN_FIELD:
    roi_file = OUT / "roi.json"
    roi = tuple(load_points(roi_file)["roi"]) if roi_file.exists() else pick_roi(ref)
    save_points({"roi": roi}, roi_file)
    field = engine.field(seq, roi=roi).masked(0.5)
    strain = compute_strain(field, smooth=1.0)
    for k in range(1, len(seq)):
        fig, ax = plt.subplots(1, 2, figsize=(16, 5))
        plot_strain_map(strain, seq[k], frame=k, component="e1", ax=ax[0])
        plot_crack_map(strain, seq[k], frame=k, threshold=CRACK_THRESHOLD,
                       crack_quality=CRACK_QUALITY, ax=ax[1])
        fig.tight_layout()
        fig.savefig(OUT / f"map_{k:03d}.png", dpi=110)
        plt.close(fig)

for g in GAUGES:
    x = LOG_COLUMNS[0] if LOG_COLUMNS and LOG_COLUMNS[0] in res else "time_s"
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    plot_xy(res, x=f"{g.name}.opening_mm", y=x, ax=ax[0], xlabel=f"{g.name} opening [mm]")
    plot_xy(res, x=x, y=f"{g.name}.rotation_deg", ax=ax[1], ylabel=f"{g.name} rotation [°]")
    fig.tight_layout()
    fig.savefig(OUT / f"gauge_{g.name}.png", dpi=110)
    plt.close(fig)

print(f"done – results in {OUT}")
