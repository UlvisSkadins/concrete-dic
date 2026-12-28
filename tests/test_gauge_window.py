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
    assert win.record is None and "Give a reason" in win.text[2].get_text()
    win.reason.set_val("only branch 1 is wanted")
    win.accept()
    assert win.record.status == "not confirmed" and win.record.accepted
    assert not plt.fignum_exists(win.fig.number)


def test_no_window_without_a_display(world):
    images, _, path, engine, strain, placed = world
    with pytest.raises(RuntimeError, match="cannot open a window"):
        adjust_gauge(GaugeEditor(engine, images, path, placed, "C", strain=strain))
