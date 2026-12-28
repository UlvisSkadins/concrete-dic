"""Crack map on a wide crack: failed subsets are cracks, lost or unused points are not."""

import numpy as np
import pytest

from concrete_dic import SubsetEngine, compute_strain, crack_map
from concrete_dic.engine.base import DisplacementField
from concrete_dic.synthetic.speckle import beam_with_crack_sequence, rigid_motion_sequence

CRACK_X = 400


@pytest.fixture(scope="module")
def wide_crack():
    """Crack opening to 14 px at the bottom edge: wide enough to break the subsets on it."""
    images, true = beam_with_crack_sequence((0, 3, 6, 10, 14), crack_x=CRACK_X)
    return SubsetEngine(subset=31, step=10).field(images, roi=(300, 180, 500, 300)), true


@pytest.mark.parametrize("min_quality", [None, 0.5, 0.8])
def test_wide_crack_is_continuous(wide_crack, min_quality):
    field, _ = wide_crack
    f = field if min_quality is None else field.masked(min_quality)
    m = crack_map(compute_strain(f), -1, threshold=5e-3)
    for row in m:
        cols = np.flatnonzero(row)
        assert cols.size > 0                                   # the crack crosses every row
        assert np.all(np.diff(cols) == 1)                      # and has no hole in it
        # it lies on the crack: within half a subset plus one grid step
        assert np.all(np.abs(field.x[cols] - CRACK_X) <= 15 + 10)
        assert np.abs(field.x[cols] - CRACK_X).min() <= 5      # the crack line itself is included


def test_masking_does_not_shrink_the_crack(wide_crack):
    field, _ = wide_crack
    plain = crack_map(compute_strain(field), -1, threshold=5e-3)
    masked = crack_map(compute_strain(field.masked(0.8)), -1, threshold=5e-3)
    on_crack = np.abs(field.x - CRACK_X) <= 10
    assert np.array_equal(plain[:, on_crack], masked[:, on_crack])


def test_points_that_left_the_image_are_not_cracks():
    images = rigid_motion_sequence(angles_deg=(0, 0, 0), shifts_px=((0, 0), (8, 0), (16, 0)))
    f = SubsetEngine(subset=31, step=10).field(images, roi=(700, 100, 800, 160))
    assert np.isnan(f.u[-1]).any()                             # some points did leave
    assert not crack_map(compute_strain(f.masked(0.5)), -1).any()


def test_edge_row_of_a_rotating_block_is_not_a_crack():
    """The right block turns upwards, so its top row of subsets slowly leaves the image."""
    images, _ = beam_with_crack_sequence((0, 0.5, 1, 2, 3), crack_x=CRACK_X)
    f = SubsetEngine(subset=31, step=20).field(images, roi=(460, 0, 800, 60)).masked(0.5)
    assert np.isnan(f.u[-1, 0]).any()                          # some did leave
    assert not crack_map(compute_strain(f), -1, threshold=5e-3).any()


def test_points_outside_the_mask_are_not_cracks():
    images = rigid_motion_sequence(angles_deg=(0, 0), shifts_px=((0, 0), (1.3, 0.4)))
    mask = np.ones(images[0].shape, bool)
    mask[:, 340:380] = False
    f = SubsetEngine(subset=31, step=10).field(images, roi=(300, 100, 420, 160), mask=mask)
    assert not crack_map(compute_strain(f.masked(0.5)), -1).any()


def test_failed_block_in_an_ideal_field_is_cracked():
    """No engine involved: a 3 x 3 block of low quality in an undeformed field."""
    x, y = np.arange(0, 100, 10.0), np.arange(0, 80, 10.0)
    zero = np.zeros((2, len(y), len(x)))
    q = np.ones_like(zero)
    q[1, 3:6, 4:7] = 0.1
    m = crack_map(compute_strain(DisplacementField(x, y, zero, zero, q).masked(0.5)), -1)
    expected = np.zeros(m.shape, bool)
    expected[3:6, 4:7] = True
    np.testing.assert_array_equal(m, expected)
