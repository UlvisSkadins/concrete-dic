"""PC-400-2 – crack widths, deflection under the load and support rotation by DIC.

Reproduces the first real-test analysis of concrete-dic (December 2026).

Inputs (edit SETTINGS):
  * camera images DSC05032 … DSC05294 (Sony ILCE-6400, 6000 x 4000 px)
  * load–deflection CSV of the beam (DATAVERSE 01_beams/load_deflection/PC-400-2.csv:
    time_s, load_kN, midspan_deflection_mm = Deform A, lvdt_in_range)
  * PC-400-2_points.json – reference positions of the six marked points and the crack gauges

Run:  python examples/pc400_2_analysis.py
Output: data/PC-400-2/results/  (CSV + figures)
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from concrete_dic import Gauge, Scale, SubsetEngine, gauge_series, gauges_to_frame
from concrete_dic.io.images import read_timestamp

# ============================== SETTINGS ===================================
ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = Path(r"D:\DCIM\100MSDCF")
FIRST, LAST = 5032, 5294
STEP = 2                               # every 2nd image (the first analysis used 2–8)
LOG_CSV = ROOT / "data" / "PC-400-2" / "PC-400-2.csv"
POINTS = ROOT / "data" / "PC-400-2" / "PC-400-2_points.json"
OUT = ROOT / "data" / "PC-400-2" / "results"
CROP = (1000, 1150, 4950, 3250)        # x0, y0, x1, y1 of the beam face [px]
SUBSET = 41
QMIN = 0.9                             # gauge trusted while both points have ZNCC >= QMIN
FIT_UNTIL_S = 600                      # time-offset fit to Deform A uses images before this
# ===========================================================================


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    files = [IMAGE_DIR / f"DSC{n:05d}.JPG" for n in range(FIRST, LAST + 1, STEP)]
    files = [f for f in files if f.exists()]
    x0, y0, x1, y1 = CROP
    images = [np.asarray(Image.open(f).convert("L"))[y0:y1, x0:x1].astype(np.float32) for f in files]
    stamps = [read_timestamp(f) for f in files]
    t_img = np.array([(s - stamps[0]).total_seconds() for s in stamps])
    print(f"{len(files)} images, {t_img[-1]:.0f} s")

    cfg = json.loads(POINTS.read_text())
    scale = Scale(cfg["scale_mm_per_px"])
    pts = {n: (p[0] - x0, p[1] - y0) for n, p in cfg["points"].items()}
    tracks = SubsetEngine(subset=SUBSET).track_points(images, pts)

    crack_gauges = ["C1", "C2", "C3", "C4", "D1", "D2"]
    gauges = [Gauge(g, g + "a", g + "b") for g in crack_gauges] + [
        Gauge("rot_support", "R_top", "R_bot"), Gauge("rot_load", "L_top", "L_bot"),
        Gauge("chord", "L_top", "R_top")]
    res = gauges_to_frame(tracks, gauges, scale, t_img)
    res.insert(1, "file", [f.name for f in files])
    for g in crack_gauges:                                   # drop values once a point is lost
        bad = np.cumsum(res[f"{g}.quality"].values < QMIN) > 0
        res.loc[bad, [f"{g}.opening_mm", f"{g}.sliding_mm"]] = np.nan

    def v(n):
        j = tracks.names.index(n)
        return (tracks.xy[:, j, 1] - tracks.xy[0, j, 1]) * scale.mm_per_px
    res["deflection_dic_mm"] = 0.5 * (v("L_top") + v("L_bot")) - 0.5 * (v("R_top") + v("R_bot"))

    # time offset image -> log by best fit of DIC deflection to Deform A
    log = pd.read_csv(LOG_CSV)
    tl, dl, Fl = log.time_s.values, log.midspan_deflection_mm.values, log.load_kN.values
    pre = t_img < FIT_UNTIL_S
    d = res.deflection_dic_mm.values

    def misfit(tau):
        y = np.interp(t_img[pre] + tau, tl, dl)
        a = (y @ d[pre]) / (d[pre] @ d[pre])
        return np.sqrt(np.mean((y - a * d[pre]) ** 2))
    taus = np.arange(-120, 180, 0.5)
    tau = taus[np.argmin([misfit(t) for t in taus])]
    t_log = t_img + tau
    in_log = t_log <= tl[-1]
    res["time_log_s"] = t_log
    res["load_kN"] = np.where(in_log, np.interp(t_log, tl, Fl), np.nan)
    res["deform_A_mm"] = np.where(in_log, np.interp(t_log, tl, dl), np.nan)
    res.to_csv(OUT / "PC-400-2_dic_results.csv", index=False)
    print(f"time offset {tau:+.1f} s; results -> {OUT}")

    ok = in_log
    F = res.load_kN.values
    fig, ax = plt.subplots(1, 3, figsize=(13, 4))
    for g in crack_gauges:
        ax[0].plot(res[f"{g}.opening_mm"][ok], F[ok], ".-", label=g)
    ax[0].set(xlabel="Crack opening (mm)", ylabel="Load (kN)", title="Inclined crack widths")
    ax[0].legend()
    ax[1].plot(dl[log.lvdt_in_range == 1], Fl[log.lvdt_in_range == 1], "-", color="grey", label="Deform A")
    ax[1].plot(d[ok], F[ok], "o", ms=3, label="DIC")
    ax[1].set(xlabel="Deflection under the load (mm)", ylabel="Load (kN)", title="Deflection")
    ax[1].legend()
    ax[2].plot(res["rot_support.rotation_deg"][ok], F[ok], "o", ms=3, label="support line R_top–R_bot")
    ax[2].plot(res["chord.rotation_deg"][ok], F[ok], "-", color="grey", label="chord L_top–R_top")
    ax[2].set(xlabel="Rotation (°)", ylabel="Load (kN)", title="Rotation at the support")
    ax[2].legend()
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "PC-400-2_summary.png", dpi=150)


if __name__ == "__main__":
    main()
