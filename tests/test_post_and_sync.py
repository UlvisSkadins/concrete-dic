"""Strain field, crack map, scale, image I/O and time sync."""

from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from concrete_dic import (Scale, SubsetEngine, compute_strain, crack_map, load_external,
                          load_sequence, merge_on_time)
from concrete_dic.engine.base import DisplacementField
from concrete_dic.synthetic.speckle import beam_with_crack_sequence


def test_strain_of_uniform_stretch():
    x = np.arange(0, 200, 10.0)
    y = np.arange(0, 100, 10.0)
    X, Y = np.meshgrid(x, y)
    u = np.stack([0 * X, 1e-3 * X])
    v = np.stack([0 * Y, -0.3e-3 * Y])
    f = DisplacementField(x, y, u, v, np.ones_like(u))
    s = compute_strain(f)
    assert np.allclose(s.exx[1], 1e-3)
    assert np.allclose(s.eyy[1], -0.3e-3)
    assert np.allclose(s.e1[1], 1e-3)
    assert np.allclose(s.e2[1], -0.3e-3)


def test_crack_map_finds_the_crack():
    images, _ = beam_with_crack_sequence((0, 3.0), crack_x=400)
    f = SubsetEngine(subset=31, step=10).field(images, roi=(250, 150, 550, 300))
    s = compute_strain(f.masked(0.5))
    m = crack_map(s, -1, threshold=5e-3)
    cols = f.x[m.any(axis=0)]
    assert cols.size > 0
    assert cols.min() > 400 - 40 and cols.max() < 400 + 40  # only near the crack


def test_scale_from_points():
    s = Scale.from_points((0, 0), (300, 400), 250.0)
    assert s.mm_per_px == pytest.approx(0.5)
    assert s.to_mm(10) == pytest.approx(5)


def test_load_sequence_natural_order_and_interval(tmp_path):
    for n in (1, 2, 10):
        Image.fromarray(np.zeros((10, 10), np.uint8)).save(tmp_path / f"img_{n}.png")
    seq = load_sequence(tmp_path, interval_s=5)
    assert seq.names == ["img_1.png", "img_2.png", "img_10.png"]
    assert list(seq.times_s) == [0, 5, 10]
    assert seq.time_source == "interval"


def test_merge_with_absolute_times(tmp_path):
    start_img = datetime(2026, 12, 15, 10, 0, 10)
    t_log = [start_img - timedelta(seconds=10) + timedelta(seconds=i) for i in range(60)]
    pd.DataFrame({"Time": [t.strftime("%Y-%m-%d %H:%M:%S") for t in t_log],
                  "Force": np.arange(60.0)}).to_csv(tmp_path / "log.csv", index=False)
    ext = load_external(tmp_path / "log.csv", time_col="Time")
    dic = pd.DataFrame({"time_s": [0.0, 20.0, 100.0]})
    out = merge_on_time(dic, ext, ["Force"], image_start=start_img)
    assert out["Force"][0] == pytest.approx(10.0)  # image 0 is 10 s into the log
    assert out["Force"][1] == pytest.approx(30.0)
    assert np.isnan(out["Force"][2])               # after the log ended
