"""Slip at the crack, apart from the rotation of its sides."""

import numpy as np
import pytest

from concrete_dic import GaugeStation, SubsetEngine, auto_gauges
from concrete_dic.engine.base import PointTracks
from concrete_dic.post.autogauge import check_gauge, choose_gauge, gauge_candidates
from concrete_dic.synthetic import SpeckleSurface, branched_crack_sequence


def test_slip_does_not_contain_the_rotation_of_a_side():
    widths = (0, 1.5, 3, 5)
    images, true = branched_crack_sequence(
        widths, share=0.5, separation_px=70, angle_deg=30, slip_ratio=0.3, junction=(230, 120),
        rotation_deg=(0, 0.2, 0.5, 1.0), surface=SpeckleSurface(420, 420, noise=3.0, seed=5))
    st = GaugeStation("C", *true.point(120, 0), *true.normal)
    (g,), tracks = auto_gauges(SubsetEngine(subset=31), images, [st], max_offset_px=140)
    assert g.ok, g.message
    # exact motion of side b extended to the station: it is affine, so two points give it
    def at_station(k):
        near, far = (np.array(true(k, *true.point(120, n)), float) for n in (50, 100))
        return (2 * near - far) @ np.array([-st.ny, st.nx])
    want = np.array([at_station(k) for k in range(len(widths))])
    s = g.series(tracks)
    # 0.05 px per point with this noise (test_engine); a line through about ten overlapping
    # points, extrapolated by its own length, does no worse than twice that
    np.testing.assert_allclose(s["slip_mm"], want, atol=0.1)
    # between the points of the gauge the rotation adds sin(1°) x offset of b: over 1 px
    assert abs(s["sliding_mm"].iloc[-1] - want[-1]) > 1


def ideal(move_b, quality=None, max_offset=150):
    """Side a at rest; side b moves by move_b(offset) = (across, along) in image 1."""
    st = GaugeStation("C", 500, 500, 1, 0)
    c = gauge_candidates([st], 31, max_offset)
    xy = np.repeat(np.array(list(c.points.values()))[None], 2, axis=0)
    q = np.ones(xy.shape[:2])
    for i, n in enumerate(c.points):
        if ":b" in n:
            o = xy[0, i, 0] - 500
            xy[1, i] += move_b(o)
            q[1, i] = 1.0 if quality is None else quality(o)
    return PointTracks(list(c.points), xy, q), c, st


def test_sign_and_size():
    """Along the crack is sliding_mm's direction: across turned 90° clockwise on screen."""
    t, c, st = ideal(lambda o: (3.0, 1.2 - 0.01 * o))
    g = choose_gauge(t, c, st)
    s = g.series(t)
    assert s["slip_mm"].tolist() == pytest.approx([0, 1.2])
    assert s["sliding_mm"].iloc[1] == pytest.approx(1.2 - 0.01 * g.b.offset_px)


def test_gauge_that_ends_on_the_wedge_uses_the_wedge_only():
    """The slip belongs to the branches that the gauge spans, like the opening."""
    t, c, st = ideal(lambda o: (2.0, 0.5) if o < 80 else (5.0, 2.0))
    g = check_gauge(t, c, st, 40, 40)
    assert g.b.status == "short"
    s = g.series(t, allow_unconfirmed=True)
    assert s["opening_mm"].iloc[1] == pytest.approx(2.0)
    assert s["slip_mm"].iloc[1] == pytest.approx(0.5)


def test_no_slip_without_a_constant_part():
    t, c, st = ideal(lambda o: (0.03 * o, 1.0))
    s = choose_gauge(t, c, st).series(t, allow_unconfirmed=True)
    assert np.isfinite(s["opening_mm"].iloc[1]) and np.isnan(s["slip_mm"].iloc[1])


def test_point_that_does_not_match():
    t, c, st = ideal(lambda o: (3.0, 0.0), quality=lambda o: 0.5 if o < 45 else 1.0)
    assert check_gauge(t, c, st, 40, 30).b.status == "bad_point"
    assert check_gauge(t, c, st, 40, 70).ok


def test_slip_uses_the_whole_rigid_part():
    """Small early movements near the crack must not leave only the far end for the slip.

    In image 1 the first 100 px of side b lag by 0.25 px, so the part that is constant in
    *all* images is 100–150 px away. In image 2, with the crack open, the whole side is one body.
    """
    t, c, st = ideal(lambda o: (6.0, 2.0 - 0.01 * o))
    b = np.array([":b" in n for n in t.names])
    o = np.where(b, t.xy[0, :, 0] - 500, 0)
    first = t.xy[0].copy()
    first[b, 0] += np.where(o[b] < 100, 0.25, 0.5)
    t = PointTracks(t.names, np.stack([t.xy[0], first, t.xy[1]]), np.ones((3, len(t.names))))
    g = choose_gauge(t, c, st)
    assert g.ok and g.b.plateau_px[0] >= 100
    assert g.b.rigid_px[0] < 20
    assert g.series(t)["slip_mm"].iloc[2] == pytest.approx(2.0)


def test_no_slip_from_a_short_part_far_away():
    """Extrapolated by more than twice its length, a line says little about the crack."""
    t, c, st = ideal(lambda o: (6.0, 1.0), quality=lambda o: 1.0 if o > 112 else 0.3)
    g = choose_gauge(t, c, st)
    assert g.ok and g.b.rigid_px[0] > 2 * (g.b.rigid_px[1] - g.b.rigid_px[0])
    assert np.isnan(g.series(t)["slip_mm"].iloc[1])


def test_reported_change_is_the_one_that_decides():
    """A side that is "short" because of an earlier image states the change in that image."""
    t, c, st = ideal(lambda o: (6.0, 0.0))
    b = np.array([":b" in n for n in t.names])
    o = np.where(b, t.xy[0, :, 0] - 500, 0)
    first = t.xy[0].copy()
    first[b, 0] += np.where(o[b] < 80, 0.25, 1.0)
    t = PointTracks(t.names, np.stack([t.xy[0], first, t.xy[1]]), np.ones((3, len(t.names))))
    g = check_gauge(t, c, st, 40, 40)
    assert g.b.status == "short" and g.b.missed_px == pytest.approx(0.75)
