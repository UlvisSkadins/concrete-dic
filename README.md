# concrete-dic

Open-source 2D Digital Image Correlation (DIC) for testing concrete structures – beams, slabs, walls.

**What it does (stage 1)**

- **Crack pattern** – principal strain maps (ε₁) and crack maps over the specimen image
- **Virtual gauges** between two points – change of length, strain, **crack width** (opening) and slip
- **Rotation** of the line between two points
- **Diagrams** – any result vs time, image number or testing-machine data (load, stroke …),
  synchronised on image time (EXIF or fixed interval)

The built-in engine is a standard subset DIC: first-order shape function, ZNSSD criterion,
IC-GN solver, bicubic B-spline interpolation. On synthetic images it recovers displacements
to about 0.01 px. Adapters for faster external engines ([Pyvale](https://github.com/Computer-Aided-Validation-Laboratory/pyvale),
[SUN-DIC](https://pypi.org/project/SUN-DIC/)) are planned for stage 2.

## Install

```bash
git clone https://github.com/UlvisSkadins/concrete-dic.git
cd concrete-dic
python -m venv .venv
.venv\Scripts\activate            # Windows   (Linux/macOS: source .venv/bin/activate)
pip install -e .[dev]
pytest                            # 10 tests, ~10 s
python examples/demo_synthetic.py # writes examples/output/*.png and results.csv
```

With Anaconda: `conda create -n dic python=3.12` → `conda activate dic` → `pip install -e .[dev]`.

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

For a whole test, copy `examples/run_test_template.py`, edit the SETTINGS block and run it.
You click the scale points, gauge points and region once; they are saved to `points.json`.

## Layout

```
src/concrete_dic/
  io/         image sequences, EXIF timestamps
  calib/      pixel → mm scale
  engine/     base.py (interface + result types), builtin.py (IC-GN subset DIC), adapters.py (Pyvale / SUN-DIC – stage 2)
  post/       strain.py (strain, principal strains, crack map), gauges.py (length, crack width, rotation)
  sync/       external data (CSV/Excel) interpolated onto image times
  plots/      strain/crack maps, diagrams
  synthetic/  speckle images with known crack opening / rotation – tests and validation
  pick.py     click points and ROI on the reference image
examples/     demo_synthetic.py, run_test_template.py
tests/        pytest
docs/         test-setup checklist, roadmap
```

## Conventions

- Image coordinates: x to the right, **y downwards**, pixels. Displacements are from image 0.
- Rotation: positive = counter-clockwise as seen on screen.
- Crack width: gauge points **on either side of the crack, outside the subset reach** (≥ subset/2 from the crack),
  gauge roughly perpendicular to the crack. `opening_mm` = width, `sliding_mm` = slip.
- Strain over a crack is a smeared displacement jump (≈ w / step). Use it to *find* cracks, and use gauges to *measure* them.

## Limitations of 2D DIC

Out-of-plane movement (toward/away from the camera) looks like strain: false strain ≈ Δz / Z, so with the
camera 2 m away, 1 mm out-of-plane gives ≈ 0.05 % false strain. Keep the camera square to the surface and far away, and use a
still reference target. See `docs/test_setup_checklist.md`.

## Licence

MIT – see `LICENSE`.
