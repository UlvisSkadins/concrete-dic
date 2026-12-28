# concrete-dic

Open-source 2D Digital Image Correlation (DIC) for testing concrete structures – beams, slabs, walls.

**What it does**

- **Crack pattern** – principal strain maps (ε₁) and crack maps over the specimen image
- **Virtual gauges** between two points – change of length, strain, **crack width** (opening) and slip
- **Automatic crack gauges** – trace a crack on the strain map, and lengthen a gauge until every branch
  of the crack is inside; reports when that cannot be shown
- **Manual adjustment** of such a gauge in a small window, with the same checks after every change
- **Rotation** of the line between two points
- **Scale** from one or several known distances, and the **clock offset** to the testing machine from an LVDT
- **Diagrams** – any result vs time, image number or testing-machine data (load, stroke …),
  synchronised on image time (EXIF or fixed interval)

The built-in engine is a standard subset DIC: first-order shape function, ZNSSD criterion,
IC-GN solver, bicubic B-spline interpolation. On synthetic images it recovers displacements
to about 0.01 px. Adapters for faster external engines ([Pyvale](https://github.com/Computer-Aided-Validation-Laboratory/pyvale),
[SUN-DIC](https://pypi.org/project/SUN-DIC/)) are planned for stage 3 of the [roadmap](docs/roadmap.md).

## Install

```bash
git clone https://github.com/UlvisSkadins/concrete-dic.git
cd concrete-dic
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -e .[dev]
pytest
python examples/demo_synthetic.py # writes examples/output/*.png and results.csv
```

With Anaconda: `conda create -n dic python=3.12` → `conda activate dic` → `pip install -e .[dev]`.
Python 3.12 or later is needed.

## Quick use

```python
from concrete_dic import load_sequence, Scale, SubsetEngine, Gauge, gauges_to_frame

seq = load_sequence(r"C:\tests\B1\images", "*.JPG")          # times from EXIF
scale = Scale.from_points((512, 1880), (4410, 1876), 500.0)  # 500 mm scale bar
eng = SubsetEngine(subset=41)
tracks = eng.track_points(seq, {"A": (2100, 1500), "B": (2160, 1500)})
res = gauges_to_frame(tracks, [Gauge("crack1", "A", "B")], scale, seq.times_s)
print(res[["time_s", "crack1.opening_mm"]])
```

Crack widths without placing the points by hand:

```python
from concrete_dic import GaugeStation, auto_gauges, compute_strain, trace_crack

eng = SubsetEngine(subset=31, step=20)
strain = compute_strain(eng.field(seq, roi=(1000, 800, 4000, 2400)).masked(0.8))
path = trace_crack(strain, [(1500, 1000), (2600, 1900)], crack_quality=None)   # rough line, px
stations = [GaugeStation.on_path("C1", path, near=(2100, 1500))]
(g,), tracks = auto_gauges(eng, seq, stations, max_offset_px=250, strain=strain, crack_quality=None)
print(g.message)                              # confirmed or not, and why
g.curve.plot("length_px", "opening_px")       # always look at this: it must end in a flat part
w = g.series(tracks, scale)["opening_mm"]     # refuses if the gauge may miss a branch
```

When a gauge is not confirmed, `g.message` says why. Look at it, and move it if you know better:

```python
from pathlib import Path

from concrete_dic import GaugeEditor, load_gauges, place_gauges, save_gauges
from concrete_dic.gauge_window import adjust_gauges

saved = load_gauges("gauges.json", seq.names[0]) if Path("gauges.json").exists() else {}
placed = place_gauges(eng, seq, stations, 250, path, saved, strain=strain, crack_quality=None)
editors = [GaugeEditor(eng, seq, path, placed, n, strain=strain, crack_quality=None) for n in placed.gauges]
records = adjust_gauges(editors, scale)       # the accepted ones, by name
save_gauges(placed.records | records, "gauges.json", seq.names[0])
```

- **Pictures** (photo and strain map): the wheel zooms, dragging beside the gauges moves the picture. Click a gauge
  to select it. Drag point a or b: they slide perpendicular to the traced crack, unless you unlock the direction.
  The white square moves the whole gauge along the crack.
- **Diagram:** the crack is in the middle, a on the left, b on the right. Each curve is the width that would be
  measured with that point at that distance. It is constant from the dashed line on. Drag a and b along the axis
  into the green parts. In the pale part the width is constant at the largest opening, but not in every image.
- **What to do** below the diagram lists everything that keeps the gauge from being confirmed, and how to solve it. Not
  everything can be solved by dragging: for another crack just beyond the search (yellow) you decide whether it
  belongs to this one.
- The status always comes from the checks. You can accept a gauge that is not confirmed, with a reason, and
  it stays "not confirmed". The same holds for every gauge with a direction set by hand.
- Later runs give `saved` to `place_gauges`: no window opens, the points are used again and checked again.
  To return to automatic placement, delete the gauge from the file.
- With several gauges pass `on_accept` to save each one at once: the window stays open.
- For cropped images pass `seq.to_full` to `save_gauges` and `seq.to_crop` to `load_gauges`.

Where a crack splits, each branch can have its own gauge, perpendicular to that branch:

```python
from concrete_dic import compare_branches, find_branches, station_opposite

upper = find_branches(strain, path, 250, crack_quality=None)[0]      # the longest one; look at it on the map
one = stations[0]
two = station_opposite("C1-2", one, upper, 250)                      # opposite the first gauge
placed = place_gauges(eng, seq, [one, two], 250, {"C1": path, "C1-2": upper},
                      neighbours={"C1": [upper], "C1-2": [path]}, strain=strain, crack_quality=None)
g1, g2 = placed.gauges.values()               # "confirmed, one branch"
total = placed.wholes["C1"]                   # across both, on the line of the first
print(compare_branches(total, placed.tracks, [(g1, placed.tracks), (g2, placed.tracks)], scale))
```

- `between_mm` is what the two gauges leave out: strain, fine cracks and rotation of the concrete between them.
- The widths of the branches do not add up to the total by themselves, because their directions differ.
  `compare_branches` takes all of them in the direction of the total.

`crack_quality` is the match quality below which a point counts as cracked (default 0.95). Real images may
match with less than that on sound concrete; `None` uses the strain only.

Large images: `load_sequence(..., crop=(x0, y0, x1, y1))` reads only the specimen. Points are then in
cropped coordinates; `seq.to_crop(points)` and `seq.to_full(points)` convert.

For a whole test, copy `examples/run_test_template.py`, edit the SETTINGS block and run it.
You click the scale points, gauge points and region once; they are saved to `points.json`.

## Layout

```
src/concrete_dic/
  io/         image sequences, EXIF timestamps
  calib/      pixel → mm scale
  engine/     base.py (interface + result types), builtin.py (IC-GN subset DIC), adapters.py (Pyvale / SUN-DIC – stage 2)
  post/       strain.py (strain, principal strains, crack map), gauges.py (length, crack width, rotation),
              cracks.py (crack tracing), autogauge.py (gauges that contain every branch),
              gauge_edit.py (adjusting them by hand, one gauge per branch, saving them)
  sync/       external data (CSV/Excel) interpolated onto image times, clock offset from a sensor
  plots/      strain/crack maps, diagrams
  synthetic/  speckle images with known crack opening / rotation – tests and validation
  pick.py     click points and ROI on the reference image
  gauge_window.py  window for looking at the crack gauges and adjusting them
examples/     demo_synthetic.py, run_test_template.py, pc400_2_analysis.py (first real beam)
tests/        pytest
docs/         test-setup checklist, roadmap
```

## Conventions

- Image coordinates: x to the right, **y downwards**, pixels. Displacements are from image 0.
- Rotation: positive = counter-clockwise as seen on screen.
- Crack width: gauge points **on either side of the crack, outside the subset reach** (≥ subset/2 from the crack),
  gauge perpendicular to the traced crack. `opening_mm` = width.
- Slip along the crack is `slip_mm` of `AutoGauge.series`. `sliding_mm` is the movement between the two gauge points:
  it also contains the rotation of the sides times the gauge length. The slip is extrapolated to the crack, so
  it is noisier than the width. Its scatter before cracking shows how much.
- A crack gauge must span **every branch** of the crack. Points that match perfectly do not prove it:
  the opening must stay constant when the gauge is made longer. The exception is a gauge on one of several traced
  branches. Its status says "one branch", and the total across all branches is given beside it.
- The sides of an inclined crack also slide, so its opening depends on the direction of the gauge.
  State the direction together with the width.
- Failed subsets count as cracked in the crack map and are drawn in orange.
- Strain over a crack is a smeared displacement jump (≈ w / step). Use it to *find* cracks, and use gauges to *measure* them.

## Limitations of 2D DIC

Out-of-plane movement (toward/away from the camera) looks like strain: false strain ≈ Δz / Z, so with the
camera 2 m away, 1 mm out-of-plane gives ≈ 0.05 % false strain. Keep the camera square to the surface and far away, and use a
still reference target. See `docs/test_setup_checklist.md`.

## Licence

MIT – see `LICENSE`.
