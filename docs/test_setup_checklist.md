# 2D DIC test-setup checklist – concrete members

## Surface
- [ ] Surface ground/cleaned, thin white matt base coat (no gloss).
- [ ] Black speckles, random, ~50 % coverage. Speckle size **3–5 px in the image**
      → speckle [mm] ≈ 4 × (field of view [mm] / image width [px]).
      Example: 1200 mm view on a 6000 px sensor → 0.2 mm/px → speckles ≈ 0.8 mm.
- [ ] Scale bar or two marks with a measured distance on the **same plane** as the surface.
- [ ] Paint is not too thick or rubbery – it must crack with the concrete.

## Camera
- [ ] Optical axis **perpendicular** to the surface (check with a level / mirror method).
- [ ] As far away as practical, with a longer focal length (reduces out-of-plane error: ε_false ≈ Δz/Z).
- [ ] Manual focus, manual exposure, fixed ISO, fixed white balance; image stabilisation **off**.
- [ ] Aperture f/8–f/11 for depth of field; shutter fast enough for the loading rate.
- [ ] Tripod on the floor, not on the test rig; remote release or tethered capture (no touching).
- [ ] RAW+JPEG or TIFF if possible; JPEG at highest quality otherwise.
- [ ] Camera clock set; note offset to the testing-machine clock (or photograph the logger screen).

## Lighting
- [ ] Two diffuse lights at ±30–45°, steady (LED without flicker), no daylight changes.
- [ ] No reflections / hot spots; histogram uses the full range without clipping.

## Before loading
- [ ] 5–10 images with **no load** → noise check: virtual gauges should read ≈ 0 (record the scatter).
- [ ] Still reference target in view (off the specimen) to detect camera movement.
- [ ] Image interval chosen: e.g. every load step + every 2–10 s during cracking stages.

## During the test
- [ ] Note load steps / events (first crack, yielding, peak) with time.
- [ ] Do not change zoom, focus or lights.

## After the test
- [ ] Copy images unchanged (keep EXIF), plus the machine log, into the test folder.
- [ ] Record: scale distance, specimen ID, camera position sketch, settings.
