"""Image sequences: memory use, crop and coordinates."""

import tracemalloc

import numpy as np
import pytest
from PIL import Image

from concrete_dic import SubsetEngine, load_sequence
from concrete_dic.synthetic.speckle import SpeckleSurface, rigid_motion_sequence


def _write(folder, images):
    folder.mkdir(parents=True, exist_ok=True)
    for i, a in enumerate(images):
        Image.fromarray(np.clip(np.round(a), 0, 255).astype(np.uint8)).save(folder / f"img_{i}.png")
    return folder


def test_a_long_sequence_does_not_stay_in_memory(tmp_path):
    n, side = 12, 1000
    seq = load_sequence(_write(tmp_path, [np.full((side, side), i) for i in range(n)]), interval_s=1)
    tracemalloc.start()
    for i in range(n):
        assert seq[i][0, 0] == i
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    # one float32 image is 4 MB. Two cached, one being loaded and its 8-bit original
    # are 13 MB; all twelve would be 48 MB, or 96 MB as float64.
    assert peak < 20e6


def test_images_are_float32_and_values_unchanged(tmp_path):
    a = np.arange(200, dtype=np.uint8).reshape(10, 20)
    seq = load_sequence(_write(tmp_path, [a]), interval_s=1)
    assert seq[0].dtype == np.float32
    np.testing.assert_array_equal(seq[0], a)
    np.testing.assert_array_equal(seq[-1], a)


def test_crop_returns_that_part_of_the_image(tmp_path):
    a = np.arange(200, dtype=np.uint8).reshape(10, 20)
    seq = load_sequence(_write(tmp_path, [a]), interval_s=1, crop=(3, 2, 15, 9))
    np.testing.assert_array_equal(seq[0], a[2:9, 3:15])


@pytest.mark.parametrize("crop", [(-1, 0, 10, 10), (0, 0, 21, 10), (5, 5, 5, 8)])
def test_impossible_crop_is_refused(tmp_path, crop):
    folder = _write(tmp_path, [np.zeros((10, 20))])
    with pytest.raises(ValueError, match="crop"):
        load_sequence(folder, interval_s=1, crop=crop)[0]


def test_tracking_on_a_crop_gives_full_image_positions(tmp_path):
    """Also with a space and Latvian letters in the path."""
    images = rigid_motion_sequence(angles_deg=(0, 0.2), shifts_px=((0, 0), (2.3, -1.2)),
                                   surface=SpeckleSurface(width=400, height=300))
    folder = _write(tmp_path / "Sija Nr 1 āčēģīķļņšūž", images)
    pts = {"A": (200.0, 150.0), "B": (260.0, 170.0)}
    engine = SubsetEngine(subset=31)
    full = engine.track_points(load_sequence(folder, interval_s=1), pts)
    seq = load_sequence(folder, interval_s=1, crop=(120, 80, 350, 260))
    part = engine.track_points(seq, seq.to_crop(pts))
    # the spline of the cropped image differs only near its edge: nothing is left of
    # that 40 px away, so the two agree far better than the 0.01 px of the engine
    np.testing.assert_allclose(seq.to_full(part.xy), full.xy, atol=1e-3)
    assert seq.to_full(seq.to_crop(pts)) == pts
