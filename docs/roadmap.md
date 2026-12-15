# Roadmap

## Stage 1 – core (this version)
- [x] Image sequences, EXIF / interval timestamps
- [x] Scale from two points
- [x] Built-in subset DIC engine (affine IC-GN, ZNSSD)
- [x] Strain field, principal strains, crack map
- [x] Virtual gauges: length change, strain, crack width/slip, rotation
- [x] External data sync (CSV/Excel), absolute or offset clocks
- [x] Plots: strain map, crack map, diagrams
- [x] Synthetic speckle images + tests
- [x] Template script for real tests, point picking by clicking

## Stage 2 – production
- [ ] Pyvale / SUN-DIC adapters for fast full fields on large images
- [ ] Reliability-guided field (seed point, grows around cracks)
- [ ] Camera-movement correction from a still reference target
- [ ] Lens distortion calibration (checkerboard)
- [ ] Export to Excel with one sheet per gauge; per-image map export as video
- [ ] Validate on DIC Challenge 2.0 images and on a beam with LVDTs / clip gauges

## Stage 3 – GUI (napari)
- [ ] Load test, show images, place/move points and gauges, draw ROI and masks
- [ ] Live strain map with a frame slider; click a point → its time history
- [ ] Project files (settings + points + results) per test

## Stage 4 – crack analysis
- [ ] Automatic crack detection along the whole crack (skeleton of crack map)
- [ ] Crack width profile along each crack, crack spacing, crack count vs load
- [ ] Batch processing of several tests
