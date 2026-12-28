"""The window passes the mouse on to the editor and shows what it says. Runs without a display."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.backend_bases import MouseButton, MouseEvent

from concrete_dic import GaugeEditor, GaugeStation, Scale, SubsetEngine, compute_strain, place_gauges
from concrete_dic.gauge_window import GaugeWindow, adjust_gauge
from concrete_dic.post.cracks import CrackPath
from concrete_dic.synthetic import branched_crack_sequence

SEP = 90.0


@pytest.fixture(scope="module")
def world():
    images, true = branched_crack_sequence((0, 2, 4, 6), share=0.4, separation_px=SEP, slip_ratio=0.3)
    s = np.arange(60.0, 281.0, 10.0)
    path = CrackPath(s, np.array([true.point(i, -SEP / 2) for i in s]),
                     np.tile(true.normal, (len(s), 1)), np.zeros((len(s), 2)))
    engine = SubsetEngine(subset=31, step=14)
    strain = compute_strain(engine.field([images[0], images[1], images[3]], roi=(40, 200, 400, 400)))
    st = GaugeStation.on_path("C", path, true.point(180, -SEP / 2))
    return images, true, path, engine, strain, place_gauges(engine, images, [st], 150, path, strain=strain)


@pytest.fixture
def win(world):
    images, _, path, engine, strain, placed = world
    w = GaugeWindow(GaugeEditor(engine, images, path, placed, "C", strain=strain), Scale(0.3))
    w.fig.canvas.draw()
    yield w
    plt.close(w.fig)


def drag(w, ax, start, end):
    for name, xy in (("button_press_event", start), ("motion_notify_event", end),
                     ("button_release_event", end)):
        x, y = ax.transData.transform(xy)
        MouseEvent(name, w.fig.canvas, x, y, MouseButton.LEFT)._process()
        w.fig.canvas.draw()


@pytest.mark.parametrize("panel", ["photo", "map"])
def test_dragging_a_point_onto_the_wedge(world, win, panel):
    """On the photo the points are drawn where they have moved to, 6 px further for b."""
    true, ed = world[1], win.editor
    ax = win.ax_photo if panel == "photo" else win.ax_map
    b = win._handles(ax)["b"]
    goal = np.array(true.point(180, 0)) + (b - ed.points["b"])
    drag(win, ax, b, goal)
    assert ed.b_px == pytest.approx(SEP / 2, abs=31 / 12 + 0.5)     # nearest candidate, 1 screen px
    assert "not confirmed" in win.text[0].get_text()
    assert "Opening 0.72 mm" in win.text[1].get_text()              # 0.4 x 6 px x 0.3 mm/px


def test_moving_along_the_crack_and_unlocking(world, win):
    true, ed = world[1], win.editor
    drag(win, win.ax_map, win._handles(win.ax_map)["middle"], true.point(220, -SEP / 2))
    assert (ed.station.x, ed.station.y) == pytest.approx(true.point(220, -SEP / 2), abs=5)
    assert ed.gauge.ok and not ed.by_hand
    win.toggle_direction()
    b = win._handles(win.ax_map)["b"]
    drag(win, win.ax_map, b, b + [0, -30])
    assert ed.by_hand and "perpendicular to the traced crack 1.80 mm" in win.text[1].get_text()
    assert win.buttons["Unlock direction"].label.get_text() == "Lock direction"


def test_click_beside_the_points_does_nothing(win):
    before = win.editor.points
    p = win._handles(win.ax_map)["b"] + [0, 60]
    drag(win, win.ax_map, p, p + [40, 0])
    np.testing.assert_array_equal(win.editor.points["b"], before["b"])


def test_accept_needs_a_reason_and_keeps_the_status(world, win):
    drag(win, win.ax_map, win._handles(win.ax_map)["b"], world[1].point(180, 0))
    win.accept()
    assert win.records == {} and "Give a reason" in win.text[2].get_text()
    win.reason.set_val("only branch 1 is wanted")
    win.accept()
    assert win.records["C"].status == "not confirmed" and win.records["C"].accepted
    assert not plt.fignum_exists(win.fig.number)


def scroll(w, ax, xy, step):
    x, y = ax.transData.transform(xy)
    MouseEvent("scroll_event", w.fig.canvas, x, y, step=step)._process()


@pytest.mark.parametrize("panel", ["photo", "map"])
def test_zoom_keeps_the_point_under_the_cursor_and_both_pictures_together(win, panel):
    ax = win.ax_photo if panel == "photo" else win.ax_map
    p, before = np.array(win._handles(win.ax_map)["b"]), win.view[2]
    screen = ax.transData.transform(p)
    scroll(win, ax, p, 3)
    assert win.view[2] == pytest.approx(before / 1.25 ** 3)
    np.testing.assert_allclose(ax.transData.transform(p), screen, atol=1e-6)
    assert win.ax_photo.get_xlim() == win.ax_map.get_xlim()
    assert win.ax_photo.get_ylim() == win.ax_map.get_ylim()


def test_dragging_beside_the_gauge_moves_the_picture_only(win):
    p = win._handles(win.ax_map)["b"] + [0, 60]
    before = win.editor.points
    screen = win.ax_map.transData.transform(p + [30, -20])
    drag(win, win.ax_map, p, p + [30, -20])
    # matplotlib gives the position of the mouse in whole screen pixels
    np.testing.assert_allclose(win.ax_map.transData.transform(p), screen, rtol=0, atol=1)
    np.testing.assert_array_equal(win.editor.points["b"], before["b"])


def test_zoomed_picture_is_drawn_in_the_right_place(win):
    """A picture reduced to the screen must not be shifted against the gauges."""
    img = np.asarray(win.editor.images[0], float)
    for width in (150, 400):
        win._set_view(200, 220, width)
        shown = win._shown[win.ax_photo]
        x0, x1, y1, y0 = shown.get_extent()
        assert (y1 - y0) / (x1 - x0) == pytest.approx(shown.get_array().shape[0] / shown.get_array().shape[1],
                                                      rel=0.01)
        assert x0 >= -0.5 and x1 <= img.shape[1] - 0.5 and y0 >= -0.5 and y1 <= img.shape[0] - 0.5


@pytest.mark.parametrize("side, sign", [("a", -1), ("b", 1)])
def test_dragging_in_the_diagram(win, side, sign):
    """The axis is the distance from the crack in mm, with a on the left."""
    ed, ax = win.editor, win.ax_profile[0]
    other = "b" if side == "a" else "a"
    start, still = sign * 0.3 * getattr(ed, side + "_px"), getattr(ed, other + "_px")
    drag(win, ax, (start, 0), (sign * 0.3 * 30, 0))
    assert getattr(ed, side + "_px") == pytest.approx(30, abs=31 / 12 + 1)      # nearest candidate
    assert getattr(ed, other + "_px") == still


@pytest.fixture
def two(world):
    """Both branches, each with its own gauge."""
    images, true, lower, engine, strain, _ = world
    upper = CrackPath(lower.s, lower.xy + SEP * np.array(true.normal), lower.normal, lower.band_px)
    st = GaugeStation.on_path("C-1", lower, true.point(180, -SEP / 2))
    stations = [st, GaugeStation.on_path("C-2", upper, true.point(180, SEP / 2))]
    paths, near = {"C-1": lower, "C-2": upper}, {"C-1": [upper], "C-2": [lower]}
    placed = place_gauges(engine, images, stations, 150, paths, strain=strain, neighbours=near)
    saved = []
    w = GaugeWindow([GaugeEditor(engine, images, paths[n], placed, n, neighbours=near[n], strain=strain)
                     for n in paths], Scale(0.3), on_accept=saved.append)
    w.fig.canvas.draw()
    yield w, true, saved
    plt.close(w.fig)


def test_two_branches_are_shown_with_their_sum(two):
    """0.4 and 0.6 of 6 px at 0.3 mm/px, and a rigid wedge."""
    w, true, _ = two
    assert all(ax.get_visible() for ax in w.ax_profile)
    text = w.text[1].get_text()
    assert "Across both branches 1.80 = C-1 0.72 + C-2 1.08" in text, text
    assert "between them 0.00" in text or "between them -0.00" in text, text


def test_second_diagram_moves_the_second_gauge(two):
    w, _, _ = two
    first, second = w.editors["C-1"], w.editors["C-2"]
    before = first.a_px, first.b_px
    drag(w, w.ax_profile[1], (-0.3 * second.a_px, 0), (-0.3 * 25, 0))
    assert w.active == "C-2" and second.a_px == pytest.approx(25, abs=31 / 12 + 1)
    assert (first.a_px, first.b_px) == before


def test_the_second_gauge_follows_the_first_along_the_crack(two):
    w, true, _ = two
    drag(w, w.ax_map, w._handles(w.ax_map)["middle"], true.point(220, -SEP / 2))
    s = w.editors["C-2"].station
    assert (s.x, s.y) == pytest.approx(true.point(220, SEP / 2), abs=5)


def test_accept_saves_and_the_window_stays_open(two):
    w, _, saved = two
    w.editor.slide("a", 40)
    w.reason.set_val("test")
    w.accept()
    assert [r.name for r in saved] == ["C-1"] and plt.fignum_exists(w.fig.number)
    assert not w.editor.changed
    w.editor.slide("a", 25)
    w.close()                                              # the first click only warns
    assert plt.fignum_exists(w.fig.number) and "not accepted" in w.text[2].get_text()
    w.close()
    assert not plt.fignum_exists(w.fig.number)


@pytest.fixture
def near_another_crack(world):
    """A search of 65 px: branch 2, 90 px away, is an unknown crack just beyond it."""
    images, true, path, engine, strain, _ = world
    stations = [GaugeStation.on_path(n, path, true.point(s, -SEP / 2)) for n, s in (("C-1", 180), ("C-2", 220))]
    placed = place_gauges(engine, images, stations, 65, path, strain=strain)
    saved = []
    w = GaugeWindow([GaugeEditor(engine, images, path, placed, n, strain=strain) for n in placed.gauges],
                    Scale(0.3), on_accept=saved.append)
    w.fig.canvas.draw()
    yield w, saved
    plt.close(w.fig)


def test_the_comments_say_what_to_do_about_another_crack(near_another_crack):
    w, _ = near_another_crack
    text = " ".join(w.text[2].get_text().split())
    assert "What to do" in text and "another crack about" in text
    assert "dragging does not change that" in text and "press Accept" in text
    assert "drag" not in w.ax_profile[0].get_title(loc="left")


def test_every_problem_is_named_not_only_the_first(near_another_crack):
    """Moving a badly placed point must not bring up a problem that was hidden before."""
    w, _ = near_another_crack
    g = w.editor.gauge
    g.b.status, g.b.missed_px = "short", 0.5               # as for a point inside the constant part
    todo = w.instructions()
    assert "Drag b further" in todo[0] and "another crack" in todo[1]
    assert len([r for r in g.reasons if r.startswith("side b")]) == 2


def test_accept_is_visible_and_saves_once(near_another_crack):
    w, saved = near_another_crack
    w.reason.set_val("a separate crack")
    w.accept()
    w.accept()
    w.accept()
    assert len(saved) == 1 and saved[0].status == "not confirmed" and saved[0].accepted
    assert "accepted by you" in w.text[0].get_text() and "(saved)" in w.text[0].get_text()
    assert "already saved" in w.text[2].get_text() and "Nothing more to do" in w.text[2].get_text()
    w.reason.set_val("a separate crack, older than this one")
    w.accept()                                             # a new reason is a change
    assert len(saved) == 2 and saved[1].reason.endswith("than this one")


def test_no_window_without_a_display(world):
    images, _, path, engine, strain, placed = world
    with pytest.raises(RuntimeError, match="cannot open a window"):
        adjust_gauge(GaugeEditor(engine, images, path, placed, "C", strain=strain))
