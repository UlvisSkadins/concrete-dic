"""A crack that splits: both branches traced, one gauge on each, and their sum against the total."""

import warnings

import numpy as np
import pytest

from concrete_dic import (GaugeEditor, GaugeStation, SubsetEngine, compare_branches, compute_strain,
                          find_branches, place_gauges, station_opposite, trace_crack)
from concrete_dic.engine.base import DisplacementField
from concrete_dic.post.gauge_edit import inner_spread_px
from concrete_dic.synthetic import SpeckleSurface, branched_crack_sequence

WIDTHS = np.array([0, 1, 2, 4, 6.0])
SEP, SHARE, REACH = 100.0, 0.4, 170


class Split:
    """Branch 1 is traced from a rough line, branch 2 is found from it."""

    def __init__(self, **kw):
        self.images, self.true = branched_crack_sequence(
            WIDTHS, share=SHARE, separation_px=SEP, surface=SpeckleSurface(520, 440, seed=3),
            junction=(240, 110), **kw)
        self.engine = SubsetEngine(subset=31, step=12)
        t = self.true
        self.strain = compute_strain(self.engine.field([self.images[i] for i in (0, 2, 4)]).masked(0.8))
        # drawn from the far end to the junction, so that side b is towards branch 2
        self.lower = trace_crack(self.strain, [t.point(300, -SEP / 2), t.point(50, -SEP / 2), t.point(-60, 0)],
                                 search_px=30)
        self.found = find_branches(self.strain, self.lower, REACH)
        self.upper = self.found[0]
        st = GaugeStation.on_path("C-1", self.lower, t.point(200, -SEP / 2))
        self.stations = [st, station_opposite("C-2", st, self.upper, REACH)]
        self.paths = {"C-1": self.lower, "C-2": self.upper}
        self.neighbours = {"C-1": [self.upper], "C-2": [self.lower]}
        self.kw = dict(strain=self.strain)
        self.placed = self.place()

    def place(self, saved=None):
        return place_gauges(self.engine, self.images, self.stations, REACH, self.paths, saved,
                            neighbours=self.neighbours, **self.kw)

    def editor(self, name="C-1"):
        return GaugeEditor(self.engine, self.images, self.paths[name], self.placed, name,
                           neighbours=self.neighbours[name], **self.kw)


@pytest.fixture(scope="module")
def split():
    return Split(slip_ratio=0.3)


# --- tracing -------------------------------------------------------------------------------
def test_second_branch_is_found(split):
    assert len(split.found) == 1
    n = (split.upper.xy[split.upper.found] - split.true.point(0, 0)) @ split.true.normal
    # it lies on branch 2 within one grid step, as in test_cracks
    assert np.abs(n - SEP / 2).max() < 12
    s = (split.upper.xy[split.upper.found] - split.true.point(0, 0)) @ [-split.true.normal[1],
                                                                        split.true.normal[0]]
    assert s.min() > 0 and np.ptp(s) > 150                 # only where there are two


def test_a_single_crack_has_no_branches():
    images, true = branched_crack_sequence((0, 3, 6), junction=(110, 380), angle_deg=30)
    strain = compute_strain(SubsetEngine(subset=31, step=12).field(images))
    path = trace_crack(strain, [true.point(-40, 0), true.point(-300, 0)])
    assert find_branches(strain, path, 150) == []


def bands(*columns, joined):
    """Displacement field with vertical cracks at these grid columns."""
    x = y = np.arange(0, 400, 10.0)
    u = np.zeros((2, 40, 40))
    for c in columns:
        u[1, :, c:] += 1.0
    if joined:                                             # and a horizontal one that connects them
        u[1, 20:, columns[0]:columns[1]] += 0.0
        v = np.zeros_like(u)
        v[1, 20:, columns[0]:columns[1]] = 1.0
    else:
        v = np.zeros_like(u)
    return compute_strain(DisplacementField(x, y, u, v, np.ones_like(u)))


@pytest.mark.parametrize("joined", [True, False])
def test_separate_crack_is_not_a_branch(joined):
    strain = bands(12, 24, joined=joined)
    path = trace_crack(strain, [(115, 20), (115, 370)], search_px=20)
    assert len(find_branches(strain, path, 200)) == (1 if joined else 0)


# --- gauges on the branches ----------------------------------------------------------------
def test_each_branch_has_its_own_width(split):
    g1, g2 = (split.placed.gauges[n] for n in ("C-1", "C-2"))
    assert g1.status == g2.status == "confirmed, one branch", g1.message + g2.message
    assert "one branch only" in g1.message
    t = split.placed.tracks
    # two points at 0.01 px, plus slip x sin of a direction that is up to 1° off: 0.3 x 6 x 0.017
    np.testing.assert_allclose(g1.series(t)["opening_mm"], SHARE * WIDTHS, atol=0.05)
    np.testing.assert_allclose(g2.series(t)["opening_mm"], (1 - SHARE) * WIDTHS, atol=0.05)
    whole = split.placed.wholes["C-1"]
    assert whole.status == "confirmed" and not whole.one_branch
    np.testing.assert_allclose(whole.series(t)["opening_mm"], WIDTHS, atol=0.05)


def test_sum_of_the_branches_is_the_total_wherever_the_inner_points_are(split):
    """The wedge is one rigid body here, so nothing may be left between the branches."""
    ed1, ed2 = split.editor("C-1"), split.editor("C-2")
    for inner1, inner2 in ((20, 20), (60, 20), (20, 60), (75, 75)):
        ed1.slide("b", inner1)
        ed2.slide("a", inner2)
        c = compare_branches(ed1.whole, ed1.tracks, [(ed1.gauge, ed1.tracks), (ed2.gauge, ed2.tracks)])
        # six points at 0.01 px each
        np.testing.assert_allclose(c["between_mm"], 0, atol=0.03)
        assert ed1.compare(ed2)["between"] == pytest.approx(c["between_mm"].iloc[-1], abs=1e-9)
    assert inner_spread_px(ed1.gauge) < 0.03


def test_deformation_of_the_wedge_is_found_between_the_branches(split):
    """A fine crack of 0.5 px on the wedge belongs to no branch gauge: it must show up."""
    t = split.placed.tracks
    st, n = split.stations[0], np.array(split.true.normal)
    xy = t.xy.copy()
    across = (xy[0] - split.true.point(0, 0)) @ n
    xy[-1, across > 0] += 0.5 * n                          # everything beyond the middle of the wedge
    from concrete_dic.engine.base import PointTracks
    moved = PointTracks(t.names, xy, t.quality)
    g = split.placed.gauges
    # inner points on their own side of the fine crack
    i = {s: getattr(g["C-1"], s).offset_px for s in "ab"}, {s: getattr(g["C-2"], s).offset_px for s in "ab"}
    assert i[0]["b"] < SEP / 2 and i[1]["a"] < SEP / 2
    c = compare_branches(split.placed.wholes["C-1"], moved, [(g["C-1"], moved), (g["C-2"], moved)])
    assert c["between_mm"].iloc[-1] == pytest.approx(0.5, abs=0.03)


def test_point_cannot_be_moved_past_the_other_branch(split):
    ed = split.editor("C-1")
    ed.slide("b", REACH)
    assert ed.b_px < SEP and ed.gauge.one_branch


def test_narrow_wedge_is_reported():
    """45 px between the branches is less than half a subset at each and one subset between."""
    images, true = branched_crack_sequence((0, 2, 5), share=0.5, separation_px=45)
    st = GaugeStation("C-1", *true.point(180, -22.5), *true.normal)
    line = lambda n: trace_like(true, n)                   # noqa: E731
    p = place_gauges(SubsetEngine(subset=31), images, [st], 130, line(-22.5),
                     neighbours={"C-1": [line(22.5)]})
    g = p.gauges["C-1"]
    assert g.b.status in ("narrow", "no_match") and not g.ok
    assert g.status == "not confirmed"


def trace_like(true, n):
    from concrete_dic import CrackPath
    s = np.arange(60.0, 281.0, 10.0)
    return CrackPath(s, np.array([true.point(i, n) for i in s]), np.tile(true.normal, (len(s), 1)),
                     np.zeros((len(s), 2)))


def test_branch_gauges_are_used_again_without_a_warning(split):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        again = split.place(split.placed.records)
    assert {r.status for r in again.records.values()} == {"confirmed, one branch"}


def test_without_the_other_branch_the_same_gauge_is_not_confirmed(split):
    """"One branch" is only possible together with a traced second branch."""
    with pytest.warns(UserWarning, match="now not confirmed"):
        p = place_gauges(split.engine, split.images, split.stations, REACH, split.paths,
                         split.placed.records, **split.kw)
    assert p.gauges["C-1"].b.status == "short"
