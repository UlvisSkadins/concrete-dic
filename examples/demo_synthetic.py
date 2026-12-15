"""Demo on synthetic images – runs without any real test data.

A beam side face (800 × 300 px, 0.1 mm/px) with one flexural crack opening
from the bottom edge (the right half rotates about the top edge). The demo

1. generates the images and a fake load-cell log,
2. tracks a crack-width gauge, a long extensometer and a rotation line,
3. computes the full strain field and the crack map,
4. merges load with the DIC results on time and draws the diagrams.

Run:  python examples/demo_synthetic.py
Output goes to  examples/output/
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from concrete_dic import (Gauge, Scale, SubsetEngine, compute_strain, gauges_to_frame,
                          merge_on_time)
from concrete_dic.plots import plot_crack_map, plot_strain_map, plot_xy
from concrete_dic.synthetic.speckle import beam_with_crack_sequence

OUT = Path(__file__).parent / "output"
OUT.mkdir(exist_ok=True)

# ---------------------------------------------------------------- 1. data
widths_px = [0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0]            # crack opening at the bottom edge
images, true = beam_with_crack_sequence(widths_px, crack_x=400, hinge_y=0)
times_s = np.arange(len(images)) * 30.0                    # one image every 30 s
scale = Scale(0.1)                                         # 0.1 mm / px

# fake testing-machine log: 1 Hz, load rising with crack width, started 12 s before the camera
t_log = np.arange(-12, times_s[-1] + 20, 1.0)
load = 20 + 25 * np.interp(t_log, times_s, widths_px)      # kN
pd.DataFrame({"time": t_log + 12, "load_kN": load}).to_csv(OUT / "machine_log.csv", index=False)

# ---------------------------------------------------------------- 2. points
engine = SubsetEngine(subset=31, step=8)
points = {
    "A": (370, 280), "B": (430, 280),      # crack gauge across the crack, near the bottom
    "C": (100, 200), "D": (700, 200),      # long extensometer over the whole span
    "E": (450, 60), "F": (750, 60),        # line on the right block – rotation
}
tracks = engine.track_points(images, points)
gauges = [Gauge("crack1", "A", "B"), Gauge("ext", "C", "D"), Gauge("rot", "E", "F")]
res = gauges_to_frame(tracks, gauges, scale, times_s)

# ---------------------------------------------------------------- 3. field
field = engine.field(images).masked(min_quality=0.5)   # drop only real failures
strain = compute_strain(field, smooth=1.0)

# ---------------------------------------------------------------- 4. sync + plots
log = pd.read_csv(OUT / "machine_log.csv")
log["t_s"] = log["time"]
res = merge_on_time(res, log, ["load_kN"], offset_s=12.0)   # logger started 12 s earlier
res.to_csv(OUT / "results.csv", index=False)

true_w_mm = np.array([true(k, 430, 280)[0] - true(k, 370, 280)[0] for k in range(len(images))]) * 0.1
print("image  crack width [mm] meas / true    rotation [deg] meas / true")
for k in range(len(images)):
    print(f"  {k}      {res['crack1.opening_mm'][k]:.4f} / {true_w_mm[k]:.4f}"
          f"          {res['rot.rotation_deg'][k]:.4f} / {true.theta_deg[k]:.4f}")

fig, ax = plt.subplots(figsize=(11, 4))
plot_strain_map(strain, images[-1], frame=-1, component="exx", vmin=0, vmax=2.5, ax=ax)
for n, (x, y) in points.items():
    ax.plot(*tracks[n][-1], "w+", ms=10)
    ax.annotate(n, tracks[n][-1], color="w", xytext=(4, -4), textcoords="offset points")
fig.tight_layout()
fig.savefig(OUT / "strain_map.png", dpi=120)

fig, ax = plt.subplots(figsize=(11, 4))
plot_crack_map(strain, images[-1], frame=-1, threshold=5e-3, ax=ax)
fig.tight_layout()
fig.savefig(OUT / "crack_map.png", dpi=120)

fig, axs = plt.subplots(1, 3, figsize=(14, 4))
plot_xy(res, x="crack1.opening_mm", y="load_kN", ax=axs[0], xlabel="crack width w [mm]",
        ylabel="load [kN]")
axs[0].plot(true_w_mm, res["load_kN"], "k--", lw=1, label="true w")
axs[0].legend()
plot_xy(res, x="time_s", y="ext.dL_mm", ax=axs[1], xlabel="time [s]", ylabel="ΔL C–D [mm]")
plot_xy(res, x="time_s", y="rot.rotation_deg", ax=axs[2], xlabel="time [s]",
        ylabel="rotation E–F [°]")
fig.tight_layout()
fig.savefig(OUT / "diagrams.png", dpi=120)
print(f"figures and results.csv written to {OUT}")
