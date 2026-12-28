"""The branched-crack images move as stated, and show the trap they were made for."""

import numpy as np
import pytest

from concrete_dic import Gauge, SubsetEngine, gauge_series
from concrete_dic.synthetic import branched_crack_sequence

WIDTHS = (0, 1, 3, 6)


@pytest.fixture(scope="module")
def branched():
    return branched_crack_sequence(WIDTHS, share=0.4, angle_deg=30, slip_ratio=0.2,
                                   rotation_deg=(0, 0.1, 0.3, 0.6), junction=(230, 120))


def test_blocks_follow_the_stated_motion(branched):
    images, true = branched
    pts = {"A": true.point(120, -100), "W": true.point(120, 0), "B": true.point(120, 100),
           "stemA": true.point(-60, -40), "stemB": true.point(-60, 40)}
    assert [int(true.block(*pts[n])) for n in pts] == [0, 1, 2, 0, 2]
    tr = SubsetEngine(subset=31).track_points(images, pts)
    assert tr.quality.min() > 0.99
    for k in range(len(images)):
        want = np.array([true(k, *p) for p in pts.values()], float)
        # 0.01 px is what the engine reaches on noise-free images (see test_engine)
        np.testing.assert_allclose(tr.displacement[k], want, atol=0.01)


def test_crack_opens_as_a_gap_only_where_it_should(branched):
    images, true = branched
    assert images[0].min() > 16                           # closed: no crack-grey pixel
    ys, xs = np.nonzero(images[-1] == 15.0)
    assert ys.size > 500
    # every gap pixel has two different blocks within 12 px (6 px opening + rotation)
    around = np.array([true.block(xs + dx, ys + dy)
                       for dx, dy in ((12, 0), (-12, 0), (0, 12), (0, -12))])
    assert np.all(around.max(axis=0) > around.min(axis=0))


def test_short_gauge_misses_a_branch_although_both_points_match():
    """The fault seen on a real beam: good ZNCC does not prove a complete gauge."""
    images, true = branched_crack_sequence(WIDTHS, share=0.4)
    pts = {"a": true.point(150, -75), "w": true.point(150, -5), "b": true.point(150, 75)}
    tr = SubsetEngine(subset=31).track_points(images, pts)
    short = gauge_series(tr, Gauge("short", "a", "w"))
    whole = gauge_series(tr, Gauge("whole", "a", "b"))
    assert short["quality"].min() > 0.99 and whole["quality"].min() > 0.99
    np.testing.assert_allclose(short["opening_mm"], 0.4 * np.array(WIDTHS), atol=0.02)
    np.testing.assert_allclose(whole["opening_mm"], WIDTHS, atol=0.02)
