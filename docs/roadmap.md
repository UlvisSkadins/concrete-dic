# Roadmap

Stages are in order of priority. An item is done when it has a test and the documentation matches.

## Stage 1 – core (done, v0.1.0)

- [x] Image sequences, EXIF / interval timestamps
- [x] Scale from two points
- [x] Built-in subset DIC engine (affine IC-GN, ZNSSD)
- [x] Strain field, principal strains, crack map
- [x] Virtual gauges: length change, strain, crack width/slip, rotation
- [x] External data sync (CSV/Excel), absolute or offset clocks
- [x] Plots: strain map, crack map, diagrams
- [x] Synthetic speckle images + tests
- [x] Template script for real tests, point picking by clicking
- [x] First real beam analysed (`examples/pc400_2_analysis.py`)

## Stage 2a – reliable results on real tests (done, v0.2.0)

The first real beam worked only with extra one-off code. This stage moves that code into the package and fixes the faults it exposed.

### Bugs

- [x] **`crack_map` misses the widest cracks.** After `field.masked(...)`, failed subsets become NaN and are counted as uncracked, so a wide crack appears as a hole in the map. The template script and the demo both use this combination. Failed subsets inside the specimen should count as cracked, or as a separate "failed" class. Points outside the region of interest, or that left the image, should not.
- [x] **`ImageSequence` keeps every image in memory as float64.** One 24 MP image takes 192 MB, so a real test runs out of memory. Load lazily, support a crop, use float32 and limit the cache.
- [x] **The `sundic` extra cannot be installed.** The package is called `SUN-DIC` on PyPI. It needs Python 3.12 or later, and Pyvale needs 3.11 or later, while this package allows 3.10.

### Features

- [x] **Crack tracing:** centre line of a crack from the strain map, starting from a rough line given by the user.
- [x] **Automatic gauge length:** place points on either side of a crack and lengthen the gauge until
  1. both points stay well matched (ZNCC of at least 0.9) over the required images, and
  2. the opening no longer changes when the gauge gets longer, which shows that every branch is inside.

  Condition 1 alone is not enough. On the first beam it accepted gauges that missed an open branch. Return the opening-against-length curve so that the user can check it, and report clearly when no plateau is found, for example near an edge.
- [x] **Manual adjustment of crack gauges:** automatic placement runs first. When it cannot confirm a gauge it says why and recommends an adjustment by hand.
  - Matplotlib window: photo and strain map of the whole crack with all gauges, with zoom and scrolling. Beside them the width against the distance of each point from the crack, with the limits of the constant part. Either point can be moved. The direction stays perpendicular to the traced crack unless it is unlocked.
  - Every change goes through the same checks as the automatic gauge. An unconfirmed gauge can be accepted with a reason, but its status always comes from the checks.
  - Saved per gauge: automatic or manual, reason, original and adjusted points, direction, status. Later runs reuse the file without a window, and check again.
  - The logic is separate from the window, for tests and for the napari GUI (stage 6).
- [x] **Cracks that split:** trace the second branch, measure each branch with its own gauge, and compare their sum with the opening across both. A gauge on one branch is called "confirmed, one branch", never just "confirmed".
- [x] **Slip at the crack**, reported apart from the width. The width is the opening perpendicular to the traced crack. The sliding between two gauge points also contains the rotation of the sides times the gauge length, so the slip is extrapolated to the crack.
- [x] **Time offset from a reference sensor:** fit `offset_s` by matching a DIC displacement to an LVDT. Return the offset, the gain and the residual, and mark images outside the log.
- [x] **Scale from several known distances:** least-squares fit that reports the spread.
- [x] Reduce `examples/pc400_2_analysis.py` to calls to these functions.

### Done when

- A synthetic image series with a **branched** crack exists, and automatic gauges recover the total opening on it.
- On the same series, gauges on the two branches recover the share of each, and their sum is the total.
- A gauge that ends on the wedge of that crack is reported, can be corrected by hand, and cannot be set to confirmed.
- `crack_map` shows a continuous crack on a synthetic wide crack, with and without `masked()`.
- A known time offset is recovered from noisy synthetic data.
- The first beam has been analysed again and its crack widths corrected.

## Stage 2b – setup check before a test

- [ ] `check_setup(images)` for a few photos taken without load, also as a command: `python -m concrete_dic.check <folder>`
  - camera settings (ISO, shutter, same in all images) and a plausible clock
  - exposure and clipping, evenness of lighting, brightness change between images (flicker)
  - speckle size and contrast, and pattern-to-noise ratio. Separate pattern from noise by comparing two images: the pattern repeats, the noise does not.
  - camera movement between images
  - zero-load test: displacement noise in px and mm, strain noise in µε
- [ ] Result as a short report with pass / warning / fail and what to change. Limits in one place and documented. Starting values:

| Check | Pass | Fail |
|---|---|---|
| Displacement noise | up to 0.02 px | over 0.05 px |
| Camera movement between images | up to 0.2 px | over 1 px |
| Brightness change between images | up to 1 % | over 3 % |
| Clipped pixels on the specimen | up to 0.1 % | over 1 % |

These limits are first estimates from two setups. Revise them as more tests are analysed.

## Stage 3 – speed

- [ ] Measure first: a benchmark on a fixed synthetic case, reporting points per second
- [ ] Adapter for one external engine (Pyvale or SUN-DIC), chosen after trying both on the same images
- [ ] Every engine passes the same accuracy tests as the built-in one
- [ ] Reliability-guided field: start at a seed point and grow around cracks

Goal: full field of one beam (about 70 images, 14 000 grid positions) in under 2 minutes. The built-in engine took 13 minutes on a two-core machine.

## Stage 4 – validation

- [ ] DIC Challenge 2.0 images, results documented in `docs/validation.md`
- [ ] More beams of the first series, deflection against LVDT
- [ ] Crack width against an independent measurement (clip gauge, crack microscope). None exists so far.
- [ ] Effect of subset size, step and smoothing on crack width and strain noise

## Stage 5 – a whole test series

- [ ] One settings file per specimen (images, crop, scale, points, gauges, log)
- [ ] Batch run over a series, with one summary table
- [ ] Excel export
- [ ] Automatic report per specimen

## Stage 6 – GUI (napari)

- [ ] Load a test, place and move points and gauges, draw the region of interest
- [ ] Strain map with a frame slider, click a point to see its history
- [ ] Uses the settings file from stage 5

## Later

- [ ] Crack width profile along a crack, crack spacing, number of cracks against load
- [ ] Correction of camera movement from a still reference target
- [ ] Lens distortion calibration
- [ ] Map sequence exported as video

## Housekeeping

- [ ] GitHub Actions: run `pytest` on Windows and Linux on every push
- [ ] Contribution notes for the team
