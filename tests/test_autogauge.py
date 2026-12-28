"""Automatic gauges must contain every branch, or say that they do not."""

import numpy as np
import pytest

from concrete_dic import (GaugeStation, Scale, SubsetEngine, auto_gauges, choose_gauge,
                          compute_strain, gauge_candidates, trace_crack)
from concrete_dic.engine.base import PointTracks
from concrete_dic.synthetic import SpeckleSurface, branched_crack_sequence

WIDTHS = np.array([0, 1, 2, 4, 6.0])
SUBSET = 31
SEP = 90.0


def station(true, s, n=0.0, name="C"):
    return GaugeStation(name, *true.point(s, n), *true.normal)


@pytest.fixture(scope="module")
def straight():
    return branched_crack_sequence(WIDTHS, share=0.4, separation_px=SEP)


@pytest.mark.parametrize("where", ["on branch 1", "on branch 2", "on the wedge", "before the branches"])
def test_total_opening_of_a_branched_crack(straight, where):
    images, true = straight
    st = station(true, *{"on branch 1": (180, -SEP / 2), "on branch 2": (180, SEP / 2),
                         "on the wedge": (180, 0), "before the branches": (-60, 0)}[where])
    (g,), tracks = auto_gauges(SubsetEngine(subset=SUBSET), images, [st], max_offset_px=150)
    assert g.ok, g.message
    w = g.series(tracks)["opening_mm"]                     # no scale: px
    # two points at 0.01 px each (test_engine)
    np.testing.assert_allclose(w, WIDTHS, atol=0.02)
    # and it is a short gauge, not simply the longest one
    assert g.length_px < 2 * 150


def test_the_wedge_is_reported_as_a_false_plateau(straight):
    images, true = straight
    (g,), _ = auto_gauges(SubsetEngine(subset=SUBSET), images, [station(true, 180, -SEP / 2)],
                          max_offset_px=150)
    assert g.a.levels == []
    (lo, hi, w), = g.b.levels
    assert w == pytest.approx(0.4 * WIDTHS[-1], abs=0.1)   # what the short gauge would show
    assert hi < SEP                                        # it ends before branch 2
    assert "would give only" in g.message
    # the curve shows the step from the share of one branch to the whole crack
    c = g.curve.dropna()
    assert c["opening_px"].iloc[-1] == pytest.approx(6, abs=0.05)


def test_noise_inclination_slip_and_rotation():
    widths = (0, 1.5, 3, 5)
    images, true = branched_crack_sequence(
        widths, share=0.5, separation_px=70, angle_deg=30, slip_ratio=0.3, junction=(230, 120),
        rotation_deg=(0, 0.1, 0.2, 0.4), surface=SpeckleSurface(420, 420, noise=3.0, seed=5))
    st = station(true, 120, 0)
    (g,), tracks = auto_gauges(SubsetEngine(subset=SUBSET), images, [st], max_offset_px=140)
    assert g.ok, g.message
    # exact opening at the station: motion of side B extended to it, along the normal
    X, Y = true.point(120, 100)
    u, v = true(len(widths) - 1, X, Y)
    want = float(u * st.nx + v * st.ny)
    # 0.05 px per point with this noise (test_engine), and 1 - cos(0.4°) over 100 px is 0.002 px
    assert g.series(tracks)["opening_mm"].iloc[-1] == pytest.approx(want, abs=0.1)


def test_edge_of_the_specimen_is_reported(straight):
    """Only 40 px of concrete on side b: too little to show that the crack is complete."""
    images, true = straight
    x = true.point(180, SEP / 2)[0]
    (g,), tracks = auto_gauges(SubsetEngine(subset=SUBSET), images, [station(true, 180, SEP / 2)],
                               max_offset_px=150, roi=(0, 0, int(x) + 40, 420))
    assert g.a.status == "ok" and g.b.status == "edge" and not g.ok
    assert "specimen ends" in g.message
    with pytest.raises(ValueError, match="may miss a part"):
        g.series(tracks)
    df = g.series(tracks, allow_unconfirmed=True)
    assert not df["confirmed"].any()


def test_search_that_ends_on_the_wedge_is_caught_by_the_strain_map(straight):
    images, true = straight
    engine = SubsetEngine(subset=SUBSET, step=10)
    strain = compute_strain(engine.field([images[0], images[2], images[4]], roi=(60, 200, 400, 400)))
    st = station(true, 180, -SEP / 2)
    reach = 65                                             # branch 2 is 90 px away
    (g,), _ = auto_gauges(engine, images, [st], max_offset_px=reach, strain=strain)
    assert g.b.status == "crack_beyond" and not g.ok
    assert g.b.beyond_px == pytest.approx(SEP, abs=15)     # 1.5 grid steps: read from the strain map
    (g,), _ = auto_gauges(engine, images, [st], max_offset_px=150, strain=strain)
    assert g.ok, g.message


def test_from_traced_crack_to_width(straight):
    """The whole chain: strain map, rough line, traced crack, gauges, mm."""
    images, true = straight
    engine = SubsetEngine(subset=SUBSET, step=10)
    strain = compute_strain(engine.field(images).masked(0.8))
    path = trace_crack(strain, [true.point(-90, 15), true.point(60, -30), true.point(280, -60)],
                       search_px=40)
    stations = [GaugeStation.on_path(n, path, near=true.point(s, -SEP / 2 if s > 0 else 0))
                for n, s in (("stem", -60), ("branched", 200))]
    gauges, tracks = auto_gauges(engine, images, stations, max_offset_px=150, strain=strain)
    for g, st in zip(gauges, stations):
        assert g.ok, g.message
        w_mm = g.series(tracks, Scale(0.3))["opening_mm"]
        # a gauge measures along its own direction; 0.02 px for its two points
        along = st.nx * true.normal[0] + st.ny * true.normal[1]
        np.testing.assert_allclose(w_mm, 0.3 * WIDTHS * abs(along), atol=0.3 * 0.02)
    # where the crack is straight that is the full opening: plus 0.4 % (0.024 px) for a
    # direction up to 5° off (test_cracks). The stem station is too close to the 45° bend.
    np.testing.assert_allclose(w_mm, 0.3 * WIDTHS, atol=0.3 * 0.05)


# --- decision rules on ideal displacements, no images ------------------------------------
def ideal(profile_b, quality_b=None, max_offset=150):
    """Side a at rest, side b displaced by profile_b(offset) in image 1."""
    st = GaugeStation("C", 500, 500, 1, 0)
    c = gauge_candidates([st], SUBSET, max_offset)
    xy = np.repeat(np.array(list(c.points.values()))[None], 2, axis=0)
    q = np.ones(xy.shape[:2])
    for i, n in enumerate(c.points):
        if ":b" in n:
            o = xy[0, i, 0] - 500
            xy[1, i, 0] += profile_b(o)
            q[1, i] = 1.0 if quality_b is None else quality_b(o)
    return choose_gauge(PointTracks(list(c.points), xy, q), c, st)


def test_opening_that_keeps_growing_is_no_plateau():
    g = ideal(lambda o: 0.03 * o)
    assert g.b.status == "no_plateau" and not g.ok


def test_unmatched_points_beyond_the_plateau_are_suspicious():
    g = ideal(lambda o: 3.0, quality_b=lambda o: 1.0 if o < 100 else 0.5)
    assert g.b.status == "lost_beyond" and not g.ok


def test_unmatched_points_on_a_second_branch_are_passed_over():
    g = ideal(lambda o: 2.0 if o < 80 else 5.0,
              quality_b=lambda o: 0.5 if 65 < o < 95 else 1.0)
    assert g.ok and g.b.offset_px > 95
    assert g.b.levels[0][2] == pytest.approx(2.0)


def test_strain_of_sound_concrete_is_within_the_tolerance():
    """0.15 ‰, about the cracking strain, over 135 px is 0.02 px."""
    assert ideal(lambda o: 3.0 + 0.15e-3 * o).ok


def test_nothing_matches():
    g = ideal(lambda o: 3.0, quality_b=lambda o: 0.2)
    assert g.b.status == "no_match"
    with pytest.raises(ValueError, match="No usable gauge"):
        g.gauge(allow_unconfirmed=True)


def test_values_stop_once_a_point_is_lost(straight):
    images, true = straight
    (g,), tracks = auto_gauges(SubsetEngine(subset=SUBSET), images, [station(true, -60)],
                               max_offset_px=100, required_images=[0, 1, 2])
    tracks.quality[3, tracks.names.index(g.b.point)] = 0.5
    w = g.series(tracks)["opening_mm"]
    assert np.isfinite(w[:3]).all() and np.isnan(w[3:]).all()   # stays lost afterwards
