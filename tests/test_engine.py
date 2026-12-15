"""Engine and gauges against synthetic images with known motion."""

import numpy as np
import pytest

from concrete_dic import Gauge, Scale, SubsetEngine, gauge_series
from concrete_dic.synthetic.speckle import (SpeckleSurface, beam_with_crack_sequence,
                                            rigid_motion_sequence)


@pytest.fixture(scope="module")
def crack():
    return beam_with_crack_sequence((0, 0.5, 1.0, 2.0, 4.0), crack_x=400, hinge_y=0)


def test_points_follow_known_displacement(crack):
    images, true = crack
    pts = {"A": (370, 280), "B": (430, 280), "C": (600, 150)}
    tr = SubsetEngine(subset=31).track_points(images, pts)
    for k in range(len(images)):
        for n, (x, y) in pts.items():
            u, v = true(k, x, y)
            assert tr.displacement[k, tr.names.index(n), 0] == pytest.approx(float(u), abs=0.01)
            assert tr.displacement[k, tr.names.index(n), 1] == pytest.approx(float(v), abs=0.01)
    assert tr.quality.min() > 0.99


def test_crack_width_gauge(crack):
    images, true = crack
    tr = SubsetEngine(subset=31).track_points(images, {"A": (370, 280), "B": (430, 280)})
    df = gauge_series(tr, Gauge("w", "A", "B"), Scale(0.1))
    w_true = np.array([true(k, 430, 280)[0] for k in range(len(images))]) * 0.1
    np.testing.assert_allclose(df["opening_mm"], w_true, atol=0.001)  # 0.001 mm = 0.01 px


def test_rotation_and_length_rigid_motion():
    angles = (0, 0.5, 1.0, 2.0)
    imgs = rigid_motion_sequence(angles_deg=angles)
    tr = SubsetEngine(subset=31).track_points(imgs, {"A": (300, 150), "B": (500, 150)})
    df = gauge_series(tr, Gauge("g", "A", "B"))
    np.testing.assert_allclose(df["rotation_deg"], angles, atol=0.005)
    np.testing.assert_allclose(df["dL_mm"], 0, atol=0.01)


def test_noise_robustness():
    surf = SpeckleSurface(noise=3.0, seed=3)
    images, true = beam_with_crack_sequence((0, 1.0, 2.0), surface=surf)
    tr = SubsetEngine(subset=31).track_points(images, {"B": (430, 250)})
    u = float(true(2, 430, 250)[0])
    assert tr.displacement[2, 0, 0] == pytest.approx(u, abs=0.05)


def test_point_lost_outside_image():
    imgs = rigid_motion_sequence(angles_deg=(0, 0), shifts_px=((0, 0), (30, 0)))
    tr = SubsetEngine(subset=31).track_points(imgs, {"edge": (780, 150)})
    assert np.isnan(tr.xy[1, 0, 0])
