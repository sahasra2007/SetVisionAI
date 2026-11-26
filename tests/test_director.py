"""Director assistant, sketch intelligence, camera angles, sign-off workflow. CPU only. Run: python tests/test_director.py"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from setd import angles, director, sketch_intel as SI  # noqa: E402
from setd.history import VersionStore  # noqa: E402
from setd.presets import ANGLES, LIGHTING, MOODS, RenderSpec  # noqa: E402


def test_director_understands_several_changes_at_once():
    d = director.interpret_rules("Make it night and raining, low angle, much creepier, and add candlelight")
    assert (d.time, d.weather, d.angle, d.mood, d.lighting) == ("night", "rain", "low_angle", "eerie", "candlelight")
    assert all(v in LIGHTING for v in [d.lighting]) and d.angle in ANGLES and d.mood in MOODS


def test_director_keeps_add_requests_next_to_presets():
    d = director.interpret_rules("make it night, add a brass chandelier and candlelight")
    assert d.time == "night" and d.lighting == "candlelight" and d.extra == ["a brass chandelier"]


def test_director_keeps_unknown_text_as_prompt_phrase():
    d = director.interpret_rules("add a stuffed owl on the mantel")
    assert d.extra == ["a stuffed owl on the mantel"] and not d.mood


def test_director_only_returns_valid_presets():
    for text in ["horror night fog", "dutch angle moonlight", "joyful sunny high key", "top-down view, neon, snow"]:
        d = director.interpret_rules(text)
        assert d.mood in (None, *MOODS) and d.lighting in (None, *LIGHTING) and d.angle in (None, *ANGLES)


def test_prompt_contains_lighting_and_angle():
    p = RenderSpec("parlor", lighting="low_key", angle="dutch").prompt()
    assert "low-key" in p and "dutch angle" in p


def test_merge_extra_dedupes():
    assert director.merge_extra("a, b", "B, c") == "a, b, c"


def _masks():
    h, w = 120, 180
    L = np.zeros((h, w), bool); L[60:110, 5:50] = True       # near, left
    C = np.zeros((h, w), bool); C[40:80, 70:110] = True      # mid, centre
    depth = np.zeros((h, w), np.float32); depth[L] = 0.9; depth[C] = 0.5
    return [L, C], depth


def test_sketch_intelligence_positions_and_phrase():
    masks, depth = _masks()
    items = SI.describe_elements(masks, ["armchair", "sofa"], depth)
    assert (items[0]["side"], items[0]["zone"]) == ("left", "foreground")
    assert (items[1]["side"], items[1]["zone"]) == ("centre", "midground")
    ph = SI.prompt_phrase(items)
    assert "armchair on the left foreground" in ph and "sofa in the centre midground" in ph
    assert "element" not in SI.prompt_phrase(SI.describe_elements(masks, ["element 1", "element 2"], depth))
    assert "armchair" in SI.report_md(items)


def test_angles_identity_and_moves():
    h, w = 120, 160
    yy, xx = np.mgrid[0:h, 0:w]
    img = Image.fromarray(np.stack([xx * 255 // w, yy * 255 // h, (xx + yy) % 255], -1).astype(np.uint8))
    depth = (yy / h).astype(np.float32)
    same = np.array(angles.render_view(img, depth, max_side=160)).astype(int)
    assert np.abs(same - np.array(img).astype(int)).mean() < 0.5
    sheet = angles.standard_views(img, depth, max_side=160)
    assert [c for _, c in sheet] == ["Original"] + list(angles.VIEWS)
    left = np.array(sheet[1][0]).astype(int)
    assert np.abs(left - same).mean() > 1.0                 # the viewpoint really changed


def test_signoff_needs_all_rules():
    with tempfile.TemporaryDirectory() as d:
        s = VersionStore(d)
        im = Image.new("RGB", (16, 16))
        v = s.add(im, im, {})
        assert s.sign_off(v, "Dana", "approved", required=2) == "in_review"
        assert s.sign_off(v, "Lee", "approved", required=2) == "approved"
        assert s.sign_off(v, "Sam", "changes_requested", "warmer", required=2) == "changes_requested"
        assert s.sign_off(v, "Sam", "approved", required=2) == "approved"       # a reviewer can change their mind
        assert s.sign_off(v, "Kim", "rejected", required=2) == "rejected"
        assert "Kim: rejected" in s.review_summary(v)
        try:
            s.sign_off(v, "", "approved")
            raise AssertionError("empty reviewer accepted")
        except ValueError:
            pass


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
