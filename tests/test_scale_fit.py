"""Scale from several known distances."""

import numpy as np
import pytest

from concrete_dic import fit_scale

POINTS = {"A": (100, 100), "B": (4100, 100), "C": (100, 1100), "D": (4100, 1100), "E": (2000, 700)}
PAIRS = [("A", "B"), ("A", "C"), ("B", "D"), ("C", "E"), ("E", "D")]


def true_mm(a, b, scale=0.25):
    return scale * np.hypot(POINTS[a][0] - POINTS[b][0], POINTS[a][1] - POINTS[b][1])


def test_exact_distances_give_the_exact_scale():
    f = fit_scale(POINTS, [(a, b, true_mm(a, b)) for a, b in PAIRS])
    assert f.scale.mm_per_px == pytest.approx(0.25, rel=1e-12)
    assert f.residual_mm == pytest.approx(0, abs=1e-9)
    assert f.spread_percent == pytest.approx(0, abs=1e-9)


def test_reading_errors_average_out_and_the_spread_is_reported():
    err = np.array([0.5, -0.5, 0.5, -0.5, 0.5])                  # mm, a ruler read to 0.5 mm
    f = fit_scale(POINTS, [(a, b, true_mm(a, b) + e) for (a, b), e in zip(PAIRS, err)])
    # worst case for these errors: 0.5 * sum(L) / sum(L²) = 0.5 * 10133 / 2.44e7 = 2.1e-4 mm/px
    assert f.scale.mm_per_px == pytest.approx(0.25, abs=2.1e-4)
    single = f.pairs["mm_per_px"]
    assert f.spread_percent == pytest.approx(100 * (single.max() - single.min()) / 0.25, rel=1e-3)
    np.testing.assert_allclose(f.pairs["error_mm"], -err, atol=0.9)   # 2.1e-4 * 4000 px


def test_a_wrong_distance_stands_out():
    d = [(a, b, true_mm(a, b)) for a, b in PAIRS]
    d[2] = ("B", "D", 230.0)                                     # should be 250
    f = fit_scale(POINTS, d)
    assert f.pairs["error_mm"].abs().idxmax() == 2
    assert f.spread_percent > 5


def test_one_distance_equals_the_two_point_scale():
    f = fit_scale(POINTS, [("A", "B", 1000.0)])
    assert f.scale.mm_per_px == pytest.approx(0.25)
    assert np.isnan(f.spread_percent)                            # nothing to compare with


@pytest.mark.parametrize("bad", [[], [("A", "A", 10.0)], [("A", "B", 0.0)]])
def test_unusable_distances_are_refused(bad):
    with pytest.raises(ValueError):
        fit_scale(POINTS, bad)
