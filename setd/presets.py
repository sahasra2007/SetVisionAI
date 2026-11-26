"""Style / mood / lighting / weather presets, variation generation, script parsing,
and keyword-based text edits. Pure Python (no torch), so it is cheap to test."""
from __future__ import annotations

import re
from dataclasses import dataclass, replace

STYLES = {
    "art_deco": "1920s Art Deco interior, geometric brass inlays, lacquered wood, marble floor",
    "noir_1940s": "1940s film noir interior, worn wood paneling, venetian blind shadows",
    "brutalist": "brutalist interior, raw board-formed concrete, sparse furnishings",
    "scifi_corridor": "sci-fi spaceship corridor, brushed metal panels, recessed LED strips",
    "victorian": "Victorian interior, heavy drapes, patterned wallpaper, dark carved wood",
    "modern_minimal": "modern minimalist interior, clean surfaces, light oak, neutral palette",
    "rustic": "rustic farmhouse interior, reclaimed timber beams, stone, worn textiles",
}
MOODS = {
    "tense": "tense atmosphere, desaturated palette, hard contrast, shallow depth of field",
    "warm": "warm inviting atmosphere, amber tones, soft contrast",
    "eerie": "eerie unsettling atmosphere, cold green-blue cast, deep shadows, haze",
    "romantic": "romantic atmosphere, soft glow, rose and gold tones",
    "horror": "horror atmosphere, dread, sickly green-grey cast, long shadows, something unseen in the dark",
    "thriller": "suspenseful thriller atmosphere, cold desaturated tones, hard side light, uneasy stillness",
    "melancholic": "melancholic atmosphere, muted blue-grey palette, soft dim light, emptiness",
    "joyful": "joyful cheerful atmosphere, bright saturated colours, warm sunny light",
    "ominous": "ominous atmosphere, heavy shadows, dark red accents, oppressive mood",
    "serene": "serene calm atmosphere, soft diffused light, gentle pastel tones",
    "dreamlike": "dreamlike surreal atmosphere, soft bloom, hazy glow, pastel colour shifts",
    "epic": "epic grand atmosphere, dramatic scale, rich saturated colour, god-rays",
    "lonely": "lonely isolated atmosphere, a single warm light in a large dark room",
    "neutral": "",
}
LIGHTING = {
    "high_key": "bright high-key lighting, soft even fill, minimal shadows",
    "low_key": "low-key lighting, deep shadows, pools of light, strong contrast",
    "chiaroscuro": "dramatic chiaroscuro lighting, one hard key light, deep black shadows",
    "rembrandt": "Rembrandt lighting, warm side key with soft falloff",
    "backlit": "strong backlight, rim light, silhouettes, haze in the light beams",
    "practicals": "lit only by practical lamps and wall sconces, warm pools of light",
    "candlelight": "candlelight, flickering warm glow, dark corners",
    "moonlight": "cold blue moonlight through the windows, deep shadows",
    "neon": "neon lighting, magenta and cyan glow, reflective surfaces",
    "window_light": "soft window light, dust floating in the light beams",
    "harsh_overhead": "harsh overhead light, hard shadows under objects, interrogation-room feel",
    "golden": "warm golden light raking across the room, long soft shadows",
}
ANGLES = {  # prompt wording only: a ControlNet follows the sketch's own viewpoint, so for REAL new viewpoints use Director > Camera angles
    "wide": "wide establishing shot, 24mm lens, whole room visible",
    "eye_level": "eye-level camera",
    "low_angle": "low-angle shot looking up, heroic, ceiling visible",
    "high_angle": "high-angle shot looking down into the room",
    "dutch": "dutch angle, tilted horizon, unsettling",
    "close_up": "close-up of the key furniture, shallow depth of field",
    "over_shoulder": "over-the-shoulder view",
    "overhead": "top-down overhead view",
}
TIMES = {
    "dawn": "soft pink dawn light through the windows",
    "day": "bright natural daylight",
    "golden_hour": "low golden-hour sunlight, long shadows",
    "dusk": "blue-hour dusk, deep blue sky outside the windows, dim room lit by warm practical lamps",
    "night": "night time, dark room, black night sky outside the windows, lit only by lamps and moonlight, low-key lighting, deep shadows, underexposed",
}
WEATHER = {
    "clear": "",
    "rain": "rain streaking the windows, wet reflections outside",
    "fog": "dense fog outside the windows",
    "snow": "snow falling outside, cold light",
    "overcast": "flat overcast light",
}
QUALITY = "photorealistic, cinematic film still, set photography, 35mm, high detail, physically based materials"
NEGATIVE = "sketch, line drawing, cartoon, illustration, text, watermark, blurry, lowres, distorted perspective"
# Extra negative words per time of day: stops Stable Diffusion from drawing bright daylight through a sketched window.
NEGATIVE_BY_TIME = {
    "night": "daylight, sunlight, daytime, bright, well lit, overexposed, blue sky, sunny, white sky, glowing windows",
    "dusk": "midday, harsh sunlight, bright white sky, overexposed",
    "day": "dark, night, underexposed",
}


@dataclass(frozen=True)
class RenderSpec:
    scene: str
    style: str | None = None
    mood: str | None = None
    time: str | None = None
    weather: str | None = None
    lens_mm: int | None = None
    extra: str = ""
    lighting: str | None = None
    angle: str | None = None

    def negative(self) -> str:
        """Negative prompt, with daylight words added for night/dusk (and darkness words for day)."""
        extra = NEGATIVE_BY_TIME.get(self.time or "", "")
        return f"{NEGATIVE}, {extra}" if extra else NEGATIVE

    def prompt(self) -> str:
        # Stable Diffusion 1.5 listens most to the START of the prompt, so a dark time of day goes first.
        lead = self.time in ("night", "dusk")
        parts = [TIMES.get(self.time, self.time)] if (lead and self.time) else []
        parts.append(self.scene)
        if self.style:
            parts.append(STYLES.get(self.style, self.style))
        if self.time and not lead:
            parts.append(TIMES.get(self.time, self.time))
        if self.weather:
            parts.append(WEATHER.get(self.weather, self.weather))
        if self.mood:
            parts.append(MOODS.get(self.mood, self.mood))
        if self.lighting:
            parts.append(LIGHTING.get(self.lighting, self.lighting))
        if self.angle:
            parts.append(ANGLES.get(self.angle, self.angle))
        if self.lens_mm:
            parts.append(f"shot on a {self.lens_mm}mm lens")
        if self.extra:
            parts.append(self.extra)
        parts.append(QUALITY)
        return ", ".join(p for p in parts if p)


def day_night_variants(spec: RenderSpec) -> list[RenderSpec]:
    return [replace(spec, time=t) for t in ("day", "golden_hour", "dusk", "night")]


def mood_variants(spec: RenderSpec, moods=("tense", "warm", "eerie", "romantic")) -> list[RenderSpec]:
    return [replace(spec, mood=m) for m in moods]


_SLUG = re.compile(r"^\s*(INT|EXT)\.?\s+(.+?)\s*-\s*(DAWN|MORNING|DAY|AFTERNOON|DUSK|EVENING|NIGHT)\b", re.I | re.M)
_TIME_MAP = {"dawn": "dawn", "morning": "day", "day": "day", "afternoon": "golden_hour",
             "dusk": "dusk", "evening": "dusk", "night": "night"}


def script_to_spec(text: str) -> RenderSpec:
    """Scene text (with a standard slug line) -> starting RenderSpec."""
    m = _SLUG.search(text)
    lower = text.lower()
    weather = next((w for w in ("rain", "snow", "fog") if w in lower), None)
    if not m:
        first = text.strip().splitlines()[0] if text.strip() else "interior set"
        return RenderSpec(scene=first, weather=weather)
    place = "interior" if m.group(1).upper() == "INT" else "exterior"
    return RenderSpec(scene=f"{place} set: {m.group(2).title()}", time=_TIME_MAP[m.group(3).lower()], weather=weather)


# Keyword edits. Swap in an LLM call here for free-form instructions.
_EDITS = [
    (("cramped", "claustrophobic", "tighter"), dict(mood="tense", extra="cluttered, narrow, low ceiling feeling")),
    (("spacious", "airy"), dict(extra="spacious, airy, high ceiling, uncluttered")),
    (("cozy", "cosy"), dict(mood="warm", extra="cozy, soft furnishings")),
    (("creepy", "eerie", "haunted"), dict(mood="eerie")),
    (("darker", "night"), dict(time="night")),
    (("brighter", "sunny"), dict(time="day")),
    (("rain",), dict(weather="rain")),
    (("fog", "misty"), dict(weather="fog")),
]


def apply_instruction(spec: RenderSpec, instruction: str) -> RenderSpec:
    low = instruction.lower()
    for keys, changes in _EDITS:
        if any(k in low for k in keys):
            extra = changes.get("extra")
            plain = {k: v for k, v in changes.items() if k != "extra"}
            spec = replace(spec, **plain)
            if extra:
                spec = replace(spec, extra=f"{spec.extra}, {extra}".strip(", "))
    return spec
