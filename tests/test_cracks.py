"""Tracing a crack on the strain map."""

import numpy as np
import pytest

from concrete_dic import SubsetEngine, compute_strain, trace_crack
from concrete_dic.engine.base import DisplacementField
from concrete_dic.synthetic import branched_crack_sequence

STEP = 10


@pytest.fixture(scope="module")
def inclined():
    """Inclined single crack (the part before the branches), 1 px and 12 px wide."""
    images, true = branched_crack_sequence((0, 1, 6, 12), angle_deg=30, junction=(110, 380))
    return SubsetEngine(subset=31, step=STEP).field(images), true


def _distance_from_crack(xy, true):
    p0 = np.array(true.point(0, 0))
    return (xy - p0) @ true.normal


@pytest.mark.parametrize("image", [1, 2, 3])
@pytest.mark.parametrize("min_quality", [None, 0.8])
def test_centre_line_of_a_straight_crack(inclined, image, min_quality):
    field, true = inclined
    f = field if min_quality is None else field.masked(min_quality)
    # a rough line: 25 px off at one end and 20 px off to the other side at the other end
    line = [true.point(-40, 25), true.point(-300, -20)]
    path = trace_crack(compute_strain(f), line, image=image, search_px=50)
    assert path.found.all()
    # the crack may sit anywhere between two grid points, so half a step is the best to
    # expect of the strain map; the limit is one step
    assert np.abs(_distance_from_crack(path.xy, true)).max() < STEP
    # direction across the crack within 5 degrees: cos(5°) costs 0.4 % of the opening
    assert np.abs(path.normal @ true.normal).min() > np.cos(np.radians(5))


def test_traced_zone_reaches_about_half_a_subset(inclined):
    field, true = inclined
    path = trace_crack(compute_strain(field), [true.point(-40, 0), true.point(-300, 0)], image=2)
    # half a subset (15) plus at most two grid steps, and never less than one step
    assert np.all(path.band_px > STEP) and np.all(path.band_px < 15 + 2 * STEP)


def test_no_crack_gives_nan(inclined):
    field, true = inclined
    path = trace_crack(compute_strain(field), [true.point(-40, 120), true.point(-250, 120)],
                       image=2, search_px=40)
    assert not path.found.any()
    with pytest.raises(ValueError, match="No crack"):
        path.nearest(100, 100)


def test_line_stops_at_the_crack_tip():
    """Ideal field, no engine: a crack along x = 205 that ends at y = 200."""
    x, y = np.arange(0, 400, 10.0), np.arange(0, 400, 10.0)
    X, Y = np.meshgrid(x, y)
    u = np.stack([0 * X, np.where((X > 205) & (Y <= 200), 2.0, 0.0)])
    f = DisplacementField(x, y, u, 0 * u, np.ones_like(u))
    path = trace_crack(compute_strain(f), [(215, 10), (195, 390)])
    assert path.found[path.s < 170].all()
    assert not path.found[path.s > 230].any()
    np.testing.assert_allclose(path.xy[path.s < 170, 0], 205, atol=5)   # half a grid step


def test_moderate_quality_is_not_a_crack_when_told_so():
    """Real images match with e.g. 0.93 on sound concrete."""
    x, y = np.arange(0, 400, 10.0), np.arange(0, 200, 10.0)
    zero = np.zeros((2, len(y), len(x)))
    strain = compute_strain(DisplacementField(x, y, zero, zero, np.full_like(zero, 0.93)))
    line = [(20, 100), (380, 100)]
    assert trace_crack(strain, line).found.any()                 # default limit 0.95
    assert not trace_crack(strain, line, crack_quality=None).found.any()
    assert not trace_crack(strain, line, crack_quality=0.8).found.any()


def test_nearest_station(inclined):
    field, true = inclined
    path = trace_crack(compute_strain(field), [true.point(-40, 0), true.point(-300, 0)], image=2)
    x, y = true.point(-150, 5)
    i = path.nearest(x, y)
    assert np.hypot(path.xy[i, 0] - x, path.xy[i, 1] - y) < 2 * STEP


@pytest.mark.parametrize("line", [[(1, 1)], [(1, 1), (1, 1)]])
def test_unusable_rough_line_is_refused(inclined, line):
    with pytest.raises(ValueError, match="rough line"):
        trace_crack(compute_strain(inclined[0]), line)
