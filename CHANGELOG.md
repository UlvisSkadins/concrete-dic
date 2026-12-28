# Changelog

## Unreleased

### Fixed
- `crack_map` no longer shows a wide crack as a hole: failed subsets count as cracked, with and
  without `masked()`. Points outside the region of interest, or that left the image, do not count.
  `crack_classes` returns the failed points as a class of their own, and `plot_crack_map` draws them in orange.

## 0.1.0 – 2026-12-15
- Stage 1 scaffold: image I/O with EXIF times, scale, built-in IC-GN subset DIC engine,
  strain and crack maps, virtual gauges (length, crack width, rotation), external data sync,
  plots, synthetic speckle generator, tests, demo and real-test template.
