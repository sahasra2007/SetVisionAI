"""Torch-free tests: python tests/test_core.py   (or pytest)"""
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from setd.evaluate import layout_fidelity  # noqa: E402
from setd.history import VersionStore  # noqa: E402
from setd.presets import RenderSpec, apply_instruction, day_night_variants, script_to_spec  # noqa: E402
from setd.sketch import augment_sketch, photo_to_lines, prepare_conditioning  # noqa: E402


def fake_room(w=320, h=240):
    im = Image.new("RGB", (w, h), (200, 180, 150))
    d = ImageDraw.Draw(im)
    d.rectangle([40, 30, 280, 200], outline=(20, 20, 20), width=4)       # back wall
    d.polygon([(40, 200), (280, 200), (320, 240), (0, 240)], fill=(90, 60, 40))  # floor
    d.rectangle([120, 120, 200, 200], fill=(60, 80, 120), outline=(0, 0, 0), width=3)  # sofa
    return im


def test_photo_to_lines_has_structure():
    for m in ("canny", "xdog", "mixed"):
        lines = photo_to_lines(fake_room(), m)
        frac = (lines > 0).mean()
        assert 0.002 < frac < 0.5, (m, frac)


def test_augment_changes_but_keeps_lines():
    base = photo_to_lines(fake_room(), "mixed")
    aug = augment_sketch(base, np.random.default_rng(0))
    assert aug.shape == base.shape and (aug > 0).sum() > 0.3 * (base > 0).sum()
    assert (aug != base).any()


def test_prepare_conditioning_inverts_paper_sketch():
    paper = Image.new("RGB", (400, 300), "white")
    ImageDraw.Draw(paper).line([(20, 20), (380, 280)], fill="black", width=3)
    cond = prepare_conditioning(paper, max_side=256)
    a = np.array(cond.convert("L"))
    assert cond.width % 8 == 0 and cond.height % 8 == 0
    assert a.mean() < 60 and a.max() == 255          # mostly black, white lines


def test_layout_fidelity_perfect_and_bad():
    room = fake_room()
    lines = photo_to_lines(room, "canny")
    good = layout_fidelity(lines, room)
    assert good["recall"] > 0.95
    other = Image.new("RGB", room.size, (128, 128, 128))
    assert layout_fidelity(lines, other)["recall"] < 0.05


def test_script_and_variants():
    spec = script_to_spec("INT. DETECTIVE OFFICE - NIGHT\nRain hammers the window.")
    assert spec.time == "night" and spec.weather == "rain" and "Detective Office" in spec.scene
    assert len({v.prompt() for v in day_night_variants(spec)}) == 4
    cramped = apply_instruction(RenderSpec(scene="room"), "make it feel more cramped")
    assert cramped.mood == "tense" and "narrow" in cramped.prompt()


def test_version_store_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        s = VersionStore(d)
        im = Image.new("RGB", (32, 32))
        a, b = s.add(im, im, {"p": 1}), None
        b = s.add(im, im, {"p": 2}, parent=a)
        s.comment(a, "director", "warmer please")
        s.set_status(b, "approved")
        assert s.get(a)["comments"][0]["text"] == "warmer please"
        assert [r["id"] for r in s.list("approved")] == [b]
        assert s.side_by_side(a, b).width == 64


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("PASS", name)
