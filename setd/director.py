"""AI Director Assistant: a director types what they want in plain words ("make it night, rain, low-angle, creepier,
add a chandelier") and gets back concrete render settings plus a list of what was understood.

Works offline with keyword rules; if the `anthropic` package and ANTHROPIC_API_KEY exist, the LLM reads the instruction
first and the keyword rules are the fallback. The result is ALWAYS limited to valid preset names (no free-form control).
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from .presets import ANGLES, LIGHTING, MOODS, STYLES, TIMES, WEATHER

# phrase -> preset key. Longer phrases are tried first, so "low key" beats "low".
_LIGHTING = {
    "high key": "high_key", "bright and even": "high_key", "brighter": "high_key", "lighter": "high_key",
    "low key": "low_key", "darker": "low_key", "moodier": "low_key", "more shadow": "low_key", "contrast": "low_key",
    "chiaroscuro": "chiaroscuro", "dramatic light": "chiaroscuro", "rembrandt": "rembrandt",
    "backlit": "backlit", "backlight": "backlit", "silhouette": "backlit", "rim light": "backlit",
    "practical": "practicals", "lamps only": "practicals", "candle": "candlelight", "candles": "candlelight", "candlelight": "candlelight", "candlelit": "candlelight", "firelight": "candlelight",
    "moonlight": "moonlight", "moonlit": "moonlight", "neon": "neon", "window light": "window_light",
    "harsh": "harsh_overhead", "interrogation": "harsh_overhead", "overhead light": "harsh_overhead",
    "golden light": "golden", "warm light": "golden",
}
_ANGLES = {
    "low angle": "low_angle", "from below": "low_angle", "looking up": "low_angle", "hero shot": "low_angle",
    "high angle": "high_angle", "from above": "high_angle", "looking down": "high_angle",
    "dutch": "dutch", "tilted": "dutch", "close up": "close_up", "close-up": "close_up", "closer": "close_up",
    "over the shoulder": "over_shoulder", "over-the-shoulder": "over_shoulder",
    "top down": "overhead", "top-down": "overhead", "overhead view": "overhead", "bird's eye": "overhead",
    "wide": "wide", "establishing": "wide", "eye level": "eye_level", "eye-level": "eye_level",
}
_MOODS = {
    "horror": "horror", "scary": "horror", "scarier": "horror", "terrifying": "horror", "creepy": "eerie", "creepier": "eerie", "spooky": "eerie", "spookier": "eerie", "eerie": "eerie", "haunted": "eerie",
    "thriller": "thriller", "suspense": "thriller", "tense": "tense", "tension": "tense",
    "sad": "melancholic", "melancholy": "melancholic", "melancholic": "melancholic", "gloomy": "melancholic",
    "happy": "joyful", "cheerful": "joyful", "joyful": "joyful", "ominous": "ominous", "menacing": "ominous",
    "calm": "serene", "peaceful": "serene", "serene": "serene", "dream": "dreamlike", "surreal": "dreamlike",
    "epic": "epic", "grand": "epic", "lonely": "lonely", "isolated": "lonely",
    "romantic": "romantic", "romance": "romantic", "warm mood": "warm", "inviting": "warm", "cozy": "warm", "cosy": "warm",
}
_TIMES = {"dawn": "dawn", "sunrise": "dawn", "daylight": "day", "midday": "day", "noon": "day", "daytime": "day",
          "golden hour": "golden_hour", "sunset": "golden_hour", "dusk": "dusk", "evening": "dusk", "twilight": "dusk",
          "night": "night", "midnight": "night"}
_WEATHER = {"rain": "rain", "raining": "rain", "storm": "rain", "fog": "fog", "misty": "fog", "mist": "fog",
            "snow": "snow", "overcast": "overcast", "cloudy": "overcast", "clear sky": "clear", "sunny": "clear"}
_STYLES = {"art deco": "art_deco", "noir": "noir_1940s", "brutalist": "brutalist", "sci-fi": "scifi_corridor",
           "scifi": "scifi_corridor", "spaceship": "scifi_corridor", "victorian": "victorian", "modern": "modern_minimal",
           "minimal": "modern_minimal", "rustic": "rustic", "farmhouse": "rustic"}
_EXTRAS = [  # phrase -> text appended to the prompt
    (("cramped", "claustrophobic", "tighter"), "cluttered, narrow, low ceiling feeling"),
    (("spacious", "airy", "roomier"), "spacious, airy, high ceiling, uncluttered"),
    (("cluttered", "messy", "lived in", "lived-in"), "cluttered, lived-in, objects everywhere"),
    (("empty", "bare", "sparse"), "sparse, nearly empty, bare surfaces"),
    (("dusty", "abandoned", "decayed"), "dust, cobwebs, peeling paint, abandoned"),
    (("luxurious", "opulent", "rich"), "opulent, gilded details, rich fabrics"),
    (("smoke", "smoky", "haze"), "drifting smoke, atmospheric haze"),
]
_VERBS = re.compile(r"^(?:please\s+)?(?:can you\s+)?(?:add|put|place|include|with|show)\s+(.+)$", re.I)


@dataclass
class Direction:
    """What the assistant understood. `style/mood/time/weather` replace the matching Render-tab dropdown;
    `lighting/angle` are new spec fields; `extra` is appended to the prompt."""
    style: str | None = None
    mood: str | None = None
    time: str | None = None
    weather: str | None = None
    lighting: str | None = None
    angle: str | None = None
    extra: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)   # plain-language "I understood ..." lines
    source: str = "rules"


def _find(low: str, table: dict) -> tuple[str | None, str | None]:
    for phrase in sorted(table, key=len, reverse=True):
        if re.search(r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])", low):
            return table[phrase], phrase
    return None, None


def interpret_rules(text: str) -> Direction:
    """Offline keyword understanding of a director's note. Several changes in one sentence are all applied."""
    low = " " + re.sub(r"\s+", " ", (text or "").lower()) + " "
    d = Direction()
    for field_, table, label in (("style", _STYLES, "style"), ("mood", _MOODS, "mood"), ("time", _TIMES, "time of day"),
                                 ("weather", _WEATHER, "weather"), ("lighting", _LIGHTING, "lighting"), ("angle", _ANGLES, "camera angle")):
        key, phrase = _find(low, table)
        if key:
            setattr(d, field_, key)
            d.notes.append(f"{label}: **{key.replace('_', ' ')}** (from “{phrase}”)")
    for phrases, extra in _EXTRAS:
        hit = next((p for p in phrases if p in low), None)
        if hit:
            d.extra.append(extra)
            d.notes.append(f"look: {extra} (from “{hit}”)")
    tables = (_STYLES, _MOODS, _TIMES, _WEATHER, _LIGHTING, _ANGLES)
    for clause in re.split(r"[,;.]|\band\b", text or "", flags=re.I):  # "…, add a chandelier" -> a prompt phrase, even next to presets
        m = _VERBS.match(clause.strip())
        if m and not any(_find(" " + m.group(1).lower() + " ", t)[0] for t in tables):
            phrase = m.group(1).strip()[:160]
            d.extra.append(phrase)
            d.notes.append(f"added to the prompt: “{phrase}”")
    if not d.notes and text.strip():  # nothing recognised: keep the director's own words as a prompt phrase
        phrase = text.strip().rstrip(". ")[:160]
        d.extra.append(phrase)
        d.notes.append(f"no preset matched, so your words are added to the prompt as they are: “{phrase}”")
    return d


def interpret_llm(text: str) -> Direction:
    """LLM reading of the note (optional). Falls back to rules on any problem."""
    from .llm import ask_json

    system = ("You translate a film director's note into render settings. Reply with ONLY a JSON object using any of: "
              f"style {list(STYLES)}, mood {list(MOODS)}, time {list(TIMES)}, weather {list(WEATHER)}, "
              f"lighting {list(LIGHTING)}, angle {list(ANGLES)}, extra (a short phrase to add to the image prompt). "
              "Omit keys that should not change. Use only the listed values.")
    got = ask_json(system, text, max_tokens=300)
    allowed = {"style": STYLES, "mood": MOODS, "time": TIMES, "weather": WEATHER, "lighting": LIGHTING, "angle": ANGLES}
    d = Direction(source="LLM")
    for k, table in allowed.items():
        if got.get(k) in table:
            setattr(d, k, got[k])
            d.notes.append(f"{k}: **{got[k].replace('_', ' ')}**")
    if isinstance(got.get("extra"), str) and got["extra"].strip():
        d.extra.append(got["extra"].strip()[:200])
        d.notes.append(f"added to the prompt: “{d.extra[-1]}”")
    if not d.notes:
        raise ValueError("LLM returned nothing usable")
    return d


def interpret(text: str) -> Direction:
    if os.environ.get("ANTHROPIC_API_KEY"):
        try:
            return interpret_llm(text)
        except Exception:  # noqa: BLE001
            pass
    return interpret_rules(text)


def merge_extra(*parts: str) -> str:
    """Join prompt phrases without duplicates, keeping order."""
    seen, out = set(), []
    for p in parts:
        for piece in (p or "").split(","):
            k = piece.strip().lower()
            if k and k not in seen:
                seen.add(k)
                out.append(piece.strip())
    return ", ".join(out)
