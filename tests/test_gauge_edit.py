"""Gauges adjusted by hand: same checks, honest status, and a file that can be used again.

The crack is the branched synthetic one: 40 % of the opening on branch 1, a sound wedge of
90 px, the rest on branch 2. A point on the wedge matches perfectly and is still wrong.
"""

import json

import numpy as np
import pytest

from concrete_dic import (CrackPath, GaugeEditor, GaugeStation, SubsetEngine, load_gauges,
                          place_gauges, save_gauges)
from concrete_dic.synthetic import branched_crack_sequence

WIDTHS = np.array([0, 1, 2, 4, 6.0])
SUBSET, SEP, REACH = 31, 90.0, 150
ENGINE = SubsetEngine(subset=SUBSET)
SLIP = 0.3


def straight_path(true, n, s=np.arange(60.0, 281.0, 10.0)):
    """The traced line of one branch, exactly known here: at distance n from the middle."""
    xy = np.array([true.point(si, n) for si in s])
    return CrackPath(s, xy, np.tile(true.normal, (len(s), 1)), np.zeros((len(s), 2)))


class World:
    def __init__(self):
        self.images, self.true = branched_crack_sequence(WIDTHS, share=0.4, separation_px=SEP,
                                                         slip_ratio=SLIP)
        self.path = straight_path(self.true, -SEP / 2)     # branch 1 was traced
        self.station = GaugeStation.on_path("C", self.path, self.true.point(180, -SEP / 2))
        self.placed = self.place()

    def place(self, saved=None, reach=REACH, **kw):
        return place_gauges(ENGINE, self.images, [self.station], reach, self.path, saved, **kw)

    def editor(self, placed=None, **kw):
        return GaugeEditor(ENGINE, self.images, self.path, placed or self.placed, "C", **kw)

    def at(self, s, n):
        return self.true.point(s, n)


@pytest.fixture(scope="module")
def w():
    return World()


# --- the checks after a move ---------------------------------------------------------------
def test_point_on_the_wedge_is_not_confirmed_and_moving_it_past_branch_2_is(w):
    ed = w.editor()
    assert ed.gauge.ok and not ed.changed
    ed.move_point("b", *w.at(180, 0))                      # wedge, 45 px from branch 1
    assert ed.gauge.b.status == "short" and not ed.gauge.ok
    # 0.02 px: two points at 0.01 px each (test_engine); the offsets are snapped to the row,
    # which changes nothing on a rigid block
    assert ed.values_px()["opening"] == pytest.approx(0.4 * 6, abs=0.02)
    assert ed.gauge.b.missed_px == pytest.approx(0.6 * 6, abs=0.02)
    assert "another 3.60 px" in ed.gauge.message
    ed.move_point("b", *w.at(180, SEP / 2 + 40))
    assert ed.gauge.ok, ed.gauge.message
    assert ed.values_px()["opening"] == pytest.approx(6, abs=0.02)


def test_locked_point_stays_on_the_perpendicular(w):
    ed = w.editor()
    ed.move_point("a", *w.at(230, -SEP / 2 - 70))          # dragged 50 px sideways as well
    s = (np.array(ed.points["a"]) - w.at(180, -SEP / 2)) @ [-w.true.normal[1], w.true.normal[0]]
    assert s == pytest.approx(0, abs=1e-9)
    assert ed.a_px == pytest.approx(70, abs=SUBSET / 12 + 1e-9)     # nearest candidate
    ed.move_point("a", *w.at(180, 60))                     # to the wrong side: stops at half a subset
    assert ed.a_px == SUBSET // 2 + 1


def test_a_shorter_gauge_cannot_pass_by_ending_the_search_early(w):
    """The row that is checked keeps its full length after every kind of move."""
    ed = w.editor()
    ed.move_point("b", *w.at(180, -10))
    ed.move_along(*w.at(220, -SEP / 2))
    assert ed.gauge.b.status == "short"
    ed.unlock()
    ed.move_point("b", *w.at(222, -5))
    assert ed.gauge.b.status == "short"
    assert ed.candidates.offsets_px[-1] == w.placed.candidates.offsets_px[-1]


def test_curve_of_one_side_passes_through_the_gauge(w):
    ed = w.editor()
    ed.move_point("b", *w.at(180, 0))
    for side in "ab":
        length, opening = ed.gauge.side_curve(side)
        j = np.argmin(np.abs(length - ed.gauge.length_px))
        assert length[j] == pytest.approx(ed.gauge.length_px)
        assert opening[j] == pytest.approx(ed.values_px()["opening"])
    assert np.nanmax(ed.gauge.side_curve("b")[1]) == pytest.approx(6, abs=0.05)


# --- direction -----------------------------------------------------------------------------
def test_direction_set_by_hand_is_never_confirmed(w):
    ed = w.editor()
    ed.move_point("b", *w.at(180, SEP / 2 + 40))
    ed.unlock()
    assert ed.gauge.ok                                     # nothing has moved yet
    ed.move_point("b", *w.at(210, SEP / 2 + 40))
    g, v = ed.gauge, ed.values_px()
    assert g.a.status == g.b.status == "ok" and not g.ok
    assert "set by hand" in g.message
    delta = np.radians(g.deviation_deg)
    assert 5 < g.deviation_deg < 15
    # 6 px opening and 1.8 px slip, seen at an angle; the slip decides the difference
    assert v["opening"] == pytest.approx(6 * np.cos(delta) + 6 * SLIP * np.sin(delta), abs=0.02)
    assert v["across_trace"] == pytest.approx(6, abs=0.02)
    ed.lock()
    assert ed.gauge.ok and ed.gauge.deviation_deg == pytest.approx(0, abs=1e-6)


def test_impossible_moves_change_nothing(w):
    ed = w.editor()
    ed.unlock()
    before = ed.points
    with pytest.raises(ValueError, match="no longer cross"):
        ed.move_point("b", *w.at(180, -SEP / 2 - 60))
    with pytest.raises(ValueError, match="half a subset"):
        ed.move_point("b", *w.at(180, -SEP / 2 + 8))
    with pytest.raises(ValueError, match="outside the specimen"):
        w.editor(roi=(0, 0, 420, 330)).move_along(*w.at(230, -SEP / 2))
    np.testing.assert_array_equal(ed.points["b"], before["b"])
    assert ed.gauge.ok


# --- accepting -------------------------------------------------------------------------------
def test_accepting_does_not_confirm(w):
    ed = w.editor()
    ed.move_point("b", *w.at(180, 0))
    with pytest.raises(ValueError, match="Give a reason"):
        ed.accept("  ")
    r = ed.accept("branch 2 belongs to another crack")
    assert (r.status, r.accepted, r.placement) == ("not confirmed", True, "manual")
    assert r.status_reasons and "side b" in r.status_reasons[0]
    # a good reason does not help, and a confirmed gauge is not "accepted unconfirmed"
    ed.move_point("b", *w.at(180, SEP / 2 + 40))
    r = ed.accept("moved past branch 2")
    assert (r.status, r.accepted) == ("confirmed", False)


def test_unchanged_automatic_gauge_stays_automatic(w):
    ed = w.editor()
    ed.move_point("b", *w.at(180, 0))
    ed.reset()
    r = ed.accept()
    assert (r.placement, r.status) == ("automatic", "confirmed")


def test_quick_check_is_repeated_on_all_images(w):
    """The quick images here stop at 2 px opening; the point is lost only at 6 px."""
    images = [im.copy() for im in w.images]
    x, y = np.round(w.at(230, SEP / 2 + 60)).astype(int)
    images[-1][y - 60:y + 60, x - 60:x + 120] = 128.0      # something covers side b at the end
    ed = GaugeEditor(ENGINE, images, w.path, w.placed, "C", quick_images=[0, 1, 2])
    ed.move_along(*w.at(230, -SEP / 2))
    assert ed.gauge.ok and not ed.complete and ed.gauge.check_image == 2
    with pytest.raises(ValueError, match="Look at it again"):
        ed.accept("other place")
    assert ed.complete and not ed.gauge.ok
    assert ed.accept("other place").status == "not confirmed"


# --- the file ----------------------------------------------------------------------------------
def saved_wedge(w, folder):
    ed = w.editor()
    ed.move_point("b", *w.at(180, 0))
    file = folder / "mērījumi ā" / "gauges.json"
    file.parent.mkdir()
    save_gauges({"C": ed.accept("īss mērījums")}, file, "img0.JPG", lambda p: p + [1000, 500])
    return ed, file


def test_file_gives_the_same_gauge_again_without_an_editor(w, tmp_path):
    ed, file = saved_wedge(w, tmp_path)
    d = json.loads(file.read_text("utf-8"))["gauges"]["C"]
    assert d["placement"] == "manual" and d["reason"] == "īss mērījums"
    assert d["direction"] == "traced" and d["status"] == "not confirmed"
    np.testing.assert_allclose(d["adjusted"]["b"], ed.points["b"] + [1000, 500], atol=1e-3)
    assert d["original"]["b"] != d["adjusted"]["b"] and d["original"]["status"] == "confirmed"

    saved = load_gauges(file, "img0.JPG", lambda p: p - [1000, 500])
    again = w.place(saved)
    g = again.gauges["C"]
    # nothing is lost in the file, so results kept for these points can be found again
    for side in "ab":
        assert getattr(g, side).offset_px == pytest.approx(getattr(ed.gauge, side).offset_px, abs=1e-6)
    assert g.status == "not confirmed" and g.manual
    assert again.records["C"].accepted and again.records["C"].reason == "īss mērījums"
    np.testing.assert_allclose(g.series(again.tracks, allow_unconfirmed=True)["opening_mm"],
                               ed.gauge.series(ed.tracks, allow_unconfirmed=True)["opening_mm"],
                               atol=0.002)


@pytest.mark.parametrize("change", ["status", "direction"])
def test_editing_the_file_does_not_confirm(w, tmp_path, change):
    if change == "status":
        _, file = saved_wedge(w, tmp_path)
    else:
        ed = w.editor()
        ed.unlock()
        ed.move_point("b", *w.at(215, SEP / 2 + 40))
        file = tmp_path / "g.json"
        save_gauges({"C": ed.accept("dodges a stain")}, file, "img0.JPG")
    d = json.loads(file.read_text("utf-8"))
    d["gauges"]["C"].update(status="confirmed", status_reasons=[], accepted_unconfirmed=False,
                            direction="traced", deviation_deg=0)
    file.write_text(json.dumps(d), "utf-8")
    crop = (lambda p: p - [1000, 500]) if change == "status" else (lambda p: p)
    with pytest.warns(UserWarning, match="saved as confirmed, but is now not confirmed"):
        again = w.place(load_gauges(file, "img0.JPG", crop))
    assert again.records["C"].status == "not confirmed"


def test_file_is_refused_where_it_does_not_fit(w, tmp_path):
    _, file = saved_wedge(w, tmp_path)
    crop = lambda p: p - [1000, 500]                       # noqa: E731
    with pytest.raises(ValueError, match="belongs to reference image"):
        load_gauges(file, "img1.JPG", crop)
    saved = load_gauges(file, "img0.JPG", crop)
    with pytest.raises(ValueError, match="could miss a branch"):
        w.place(saved, reach=80)
    with pytest.raises(ValueError, match="saved with subset"):
        w.place(saved, subset=41)
    d = json.loads(file.read_text("utf-8"))
    d["gauges"]["C"]["adjusted"]["b"][1] += 10             # a point moved in a text editor
    file.write_text(json.dumps(d), "utf-8")
    with pytest.raises(ValueError, match="does not lie on the line"):
        load_gauges(file, "img0.JPG", crop)


def test_saved_gauge_can_be_adjusted_again(w, tmp_path):
    """The original stays the automatic one, however often the gauge is changed."""
    _, file = saved_wedge(w, tmp_path)
    again = w.place(load_gauges(file, "img0.JPG", lambda p: p - [1000, 500]))
    ed = w.editor(again)
    ed.move_point("b", *w.at(180, SEP / 2 + 40))
    r = ed.accept("past branch 2 now")
    assert r.placement == "manual" and r.status == "confirmed"
    assert r.original_b_px == pytest.approx(w.placed.records["C"].b_px, abs=0.002)


def test_images_that_are_not_required_do_not_mark_points_as_bad(w):
    """Points lost after the last required image are still good points."""
    placed = w.place(required_images=[0, 1, 2])
    placed.tracks.quality[4] = 0.2
    ed = w.editor(placed, required_images=[0, 1, 2])
    assert ed.gauge.ok
    assert ed.row_quality()[f"C:a{0:03d}"] > 0.9
    placed.tracks.quality[2] = 0.2
    assert ed.row_quality()[f"C:a{0:03d}"] == pytest.approx(0.2)


def test_only_the_row_of_this_gauge_is_shown(w):
    """Several gauges are tracked together; the window shows the row of the open one."""
    other = GaugeStation("C_2", *w.at(230, -SEP / 2), *w.true.normal)
    placed = place_gauges(ENGINE, w.images, [w.station, other], REACH, w.path)
    names = w.editor(placed).row_quality()
    assert names and all(n.startswith("C:") for n in names)
