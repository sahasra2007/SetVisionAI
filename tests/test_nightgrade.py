"""Torch-free tests for the night grading: python tests/test_nightgrade.py"""
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from setd.nightgrade import grade_time, window_mask  # noqa: E402
from setd.presets import RenderSpec  # noqa: E402


def room_with_window(w=400, h=300):
    im = Image.new("RGB", (w, h), (70, 55, 45))                       # dim room
    d = ImageDraw.Draw(im)
    d.rectangle([250, 40, 370, 200], fill=(245, 245, 240))            # bright colourless window
    d.line([310, 40, 310, 200], fill=(60, 50, 40), width=5)           # window bar
    d.ellipse([90, 60, 110, 74], fill=(255, 170, 60))                 # small warm lamp
    return im


def test_window_becomes_dark_night_sky_and_lamp_survives():
    im = room_with_window()
    out = grade_time(im, "night")
    a, b = np.asarray(im, float), np.asarray(out, float)
    win_before, win_after = a[80:180, 265:300].mean(), b[80:180, 265:300].mean()
    assert win_before > 200 and win_after < 70, (win_before, win_after)
    assert b[80:180, 265:300, 2].mean() > b[80:180, 265:300, 0].mean()          # sky is bluish
    assert b[67, 100, 0] > 150                                                   # the lamp is still bright
    assert out.size == im.size


def test_no_window_means_only_gentle_darkening_and_day_is_untouched():
    flat = Image.new("RGB", (200, 150), (120, 100, 90))
    out = grade_time(flat, "night")
    assert np.asarray(out).mean() < np.asarray(flat).mean()
    assert window_mask(flat).max() == 0
    im = room_with_window()
    assert grade_time(im, "day") is im and grade_time(im, None) is im


def test_dusk_is_lighter_than_night():
    im = room_with_window()
    assert np.asarray(grade_time(im, "dusk"), float).mean() > np.asarray(grade_time(im, "night"), float).mean()


def test_env_switch_and_prompt_still_night():
    import os
    os.environ["SETD_NO_GRADE"] = "1"
    try:
        im = room_with_window()
        assert grade_time(im, "night") is im
    finally:
        del os.environ["SETD_NO_GRADE"]
    assert RenderSpec("room", time="night").prompt().startswith("night time")


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("PASS", n)
