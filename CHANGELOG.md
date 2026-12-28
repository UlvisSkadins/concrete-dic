# Changelog

## 0.2.0 – 2026-12-28

### Fixed
- `crack_map` no longer shows a wide crack as a hole: failed subsets count as cracked, with and
  without `masked()`. Points outside the region of interest, or that left the image, do not count.
  `crack_classes` returns the failed points as a class of their own, and `plot_crack_map` draws them in orange.
- `ImageSequence` kept every image in memory. It now loads images as float32 when needed and keeps the last
  two (`cache_size`).
- The `sundic` extra could not be installed: the package on PyPI is called `SUN-DIC`.

### Added
- `load_sequence(..., crop=(x0, y0, x1, y1))`, with `to_crop` and `to_full` to convert coordinates.
- `branched_crack_sequence`: synthetic images of a crack that splits into two branches.
- `trace_crack`: centre line and direction of a crack from the strain map, starting from a rough line.
- `auto_gauges`: crack gauges that lengthen until every branch is inside, with the opening-against-length
  curve as evidence. They report when this cannot be shown, for example near an edge.
- `fit_time_offset`: clock offset between images and log from a displacement both have measured, with gain,
  residual, the range of offsets that fit, and a mark for images outside the log.
- `fit_scale`: scale from several known distances, with the error of each and the spread.
- `find_branches`: finds and traces the other branches of a crack that splits.
- A gauge for each branch (`neighbours` in `place_gauges`, `station_opposite`), with the status "confirmed, one branch".
  `compare_branches` gives the opening across all branches, the part of each, and what lies between them.
- `GaugeEditor` and `gauge_window.adjust_gauges`: adjust crack gauges by hand, with the checks of the automatic
  gauge after every change. A gauge that is not confirmed can be accepted with a reason, but not set to confirmed.
  The window shows the whole crack with all its gauges, with zoom and scrolling. In a diagram of the width against
  the distance from the crack, the points are dragged into the part where the width is constant.
  It says what to do about a gauge that is not confirmed, names every problem and not only the first, marks another
  crack just beyond the search, and shows when a gauge has been saved.
- `save_gauges`, `load_gauges` and `place_gauges`: keep the gauges in a file and use them again without a window.
  Their status is checked again, with a warning if it has changed.
- `check_gauge`: check a gauge whose points are given.
- `slip_mm`: slip along the crack, at the crack, without the rotation of its sides.

### Changed
- An automatic gauge that is not confirmed recommends an adjustment by hand, and says what to look for.
- Python 3.12 or later is required (was 3.10), because SUN-DIC needs it.
- `examples/pc400_2_analysis.py` uses the new functions, gives every width perpendicular to the traced crack, keeps
  slow results in a cache, and writes to `results_v3/`. `--adjust` opens the window for the gauges named.
  C4 is measured on each branch (C4-1, C4-2) and across both.

## 0.1.0 – 2026-12-15
- Stage 1 scaffold: image I/O with EXIF times, scale, built-in IC-GN subset DIC engine,
  strain and crack maps, virtual gauges (length, crack width, rotation), external data sync,
  plots, synthetic speckle generator, tests, demo and real-test template.
