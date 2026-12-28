# concrete-dic

2D Digital Image Correlation for tests on concrete members (beams, slabs): crack maps, crack widths, deflections and rotations, synchronised with testing-machine data. Users are structural engineers who run it on Windows. Numbers from this tool go into papers, so a wrong result that looks right is the worst kind of bug.

Plan and priorities: `docs/roadmap.md`. Work on one stage at a time.

## Commands

```
conda activate dic                    # Python 3.12 environment
pip install -e .[dev]
pytest                                # must pass before every commit
python examples/demo_synthetic.py     # end-to-end check, writes examples/output/
```

## Layout

`src/concrete_dic/`: `io` (images, EXIF times), `calib` (mm/px), `engine` (correlation), `post` (strain, crack map, gauges), `sync` (machine log), `plots`, `synthetic` (images with known deformation), `pick.py` (clicking points).

Post-processing and plots depend only on `DisplacementField` and `PointTracks` in `engine/base.py`, never on a specific engine. Keep it that way.

## Conventions

- Image coordinates in pixels, x right, **y down**. Arrays are indexed `[image, row, col]`.
- Displacements are measured from image 0.
- Rotation is positive counter-clockwise as seen on screen.
- Lengths become mm only through `Scale`. Put units in names: `_px`, `_mm`, `_s`, `_kN`, `_deg`.
- `log_time = image_time + offset_s`.
- Lost or unreliable points are `NaN`, never 0 and never interpolated silently.

## Measurement rules

- **Strain is for finding cracks, gauges are for measuring them.** Over a crack, strain is a displacement jump divided by the grid step, so its value depends on the settings.
- **A crack gauge must span every branch of the crack.** Good match quality at both points does not prove this: a short gauge can match perfectly and miss an open branch beside it. Check that the opening stays constant when the gauge is made longer.
- **Gauge points must be more than half a subset away from any crack.** ZNCC below 0.9 means the value is not trusted.
- **A failed subset is not an uncracked one.** Wide cracks make subsets fail.
- A line rotation is not a section rotation once a crack crosses the line.

## Tests

- New numerical code needs a test against a known answer, normally with `concrete_dic.synthetic`. State the tolerance and why it is that size.
- When fixing a bug, first write a test that fails because of it.
- Never loosen a tolerance or change an expected value just to make a test pass. Report the disagreement instead.
- Tests must run without real test data. Tests that need it skip when `data/` is empty.

## Data and git

- **This repository is public.** Never commit test images, machine logs or measured results of real specimens, and do not quote such results in code, docs, commit messages or issues. They belong in `data/`, which git ignores.
- Treat original images and logs as read-only, wherever they are.
- Work on a branch, in small commits. Ask before pushing, merging to `main` or tagging a version.
- The folder is synchronised by MEGA. Keep caches and other large temporary files outside it.

## Practical notes

- Images are 6000 x 4000 px, and a test has hundreds of them. As float64 one image is 192 MB: load lazily, crop to the specimen, use float32, and never hold a whole sequence at full size.
- Use `pathlib` and make sure paths with spaces and Latvian letters work.
- Ask before adding a required dependency. Optional engines go in extras.
- Add user-visible changes to `CHANGELOG.md`, and tick items in `docs/roadmap.md` when they are done and tested.
- In text, use the short dash "–", not the long one.
