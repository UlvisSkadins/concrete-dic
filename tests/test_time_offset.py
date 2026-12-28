"""Clock offset between images and log from a displacement measured by both."""

import numpy as np
import pytest

from concrete_dic import fit_time_offset

RATE = 0.01          # mm/s while loading
NOISE = 0.02         # mm, on the DIC values


def lvdt(t):
    """Loading from 60 s, a hold from 300 to 360 s, then on: mm at log time t."""
    return RATE * (np.clip(t - 60, 0, 240) + np.clip(t - 360, 0, None))


def case(offset, seed=0, gain=1.0, n=60, every=10.0, log_end=640.0):
    rng = np.random.default_rng(seed)
    t_log = np.arange(0, log_end, 0.1)
    t_img = np.arange(n) * every
    d = lvdt(t_img + offset) / gain + rng.normal(0, NOISE, n)
    return t_img, d, t_log, lvdt(t_log) + rng.normal(0, 0.002, len(t_log))


def best_possible(t, signal=lvdt):
    """Smallest standard error (Cramér–Rao) of the offset, in s, with the gain also unknown.

    The gain matters: a later start and a steeper slope look much alike. With a known gain
    the error would be about half as large.
    """
    t = t[t >= 0]
    r, dr = signal(t), (signal(t + 0.05) - signal(t - 0.05)) / 0.1
    return NOISE / np.sqrt(dr @ dr - (dr @ r) ** 2 / (r @ r))


@pytest.mark.parametrize("offset", [-27.5, 0.0, 33.3])
def test_known_offset_from_noisy_data(offset):
    n = 100
    sigma = best_possible(np.arange(60) * 10.0 + offset)
    assert 0.4 < sigma < 0.6                                     # s; images are 10 s apart
    errors, covered = [], 0
    for seed in range(n):
        f = fit_time_offset(*case(offset, seed), search_s=(-60, 80))
        errors.append(f.offset_s - offset)
        covered += f.range_s[0] <= offset <= f.range_s[1]
        assert f.gain == pytest.approx(1.0, abs=0.01)
        assert f.residual == pytest.approx(NOISE, rel=0.35)      # 60 values: ± 9 % (1 σ)
    # scatter: the best possible, + 3 standard errors of an rms from 100 cases (7 % each)
    assert np.sqrt(np.mean(np.square(errors))) < 1.21 * sigma
    assert abs(np.mean(errors)) < 3 * sigma / np.sqrt(n)         # no bias
    assert covered >= 88                                         # 95 of 100, - 3 x 2.2


def test_gain_is_reported():
    f = fit_time_offset(*case(-27.5, gain=0.97), search_s=(-60, 80))
    assert f.gain == pytest.approx(0.97, abs=0.01)


def test_images_outside_the_log_are_marked():
    t_img, d, t_log, ref = case(-27.5, log_end=500.0)
    f = fit_time_offset(t_img, d, t_log, ref, search_s=(-60, 60))
    assert f.offset_s == pytest.approx(-27.5, abs=3 * best_possible(t_img[t_img < 527] - 27.5))
    np.testing.assert_array_equal(f.in_log[:4], [False, False, False, True])   # -27.5 … 2.5 s
    np.testing.assert_array_equal(f.in_log, (t_img - 27.5 >= 0) & (t_img - 27.5 <= t_log[-1]))


def test_only_selected_images_are_used():
    """After the peak the sensor is wrong; leaving those images out saves the fit."""
    t_img, d, t_log, ref = case(-27.5)
    ref = np.where(t_log > 400, 0.3 * ref, ref)
    f = fit_time_offset(t_img, d, t_log, ref, search_s=(-60, 60), use=t_img < 400)
    assert f.offset_s == pytest.approx(-27.5, abs=3 * best_possible(t_img[:40] - 27.5))


def test_offset_outside_the_search_range_is_an_error():
    with pytest.raises(ValueError, match="end of the range"):
        fit_time_offset(*case(-27.5), search_s=(-10, 40))


def test_a_straight_ramp_has_a_wide_range():
    """Image 0 in the middle of a steady ramp: the offset and the gain cannot be separated well."""
    t_log = np.arange(0, 1000, 0.5)
    t_img = np.arange(30) * 10.0
    d = RATE * (t_img + 300) + np.random.default_rng(1).normal(0, NOISE, 30)
    f = fit_time_offset(t_img, d, t_log, RATE * t_log, search_s=(100, 500))
    sigma = best_possible(t_img + 300, signal=lambda t: RATE * t)
    assert sigma > 1.8                                           # s, against 0.5 with a clear start
    # the width is estimated from 30 residuals: ± 13 %, three times that is 40 %
    assert np.diff(f.range_s)[0] == pytest.approx(2 * 1.96 * sigma, rel=0.4)
    assert f.range_s[0] < 300 < f.range_s[1]


def test_flat_displacement_is_an_error():
    t_img, d, t_log, ref = case(0.0)
    with pytest.raises(ValueError, match="does not change"):
        fit_time_offset(t_img, 0 * d, t_log, ref)
