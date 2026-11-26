"""Learn what a studio/director approves from the review history (approved vs rejected renders).

A deliberately simple, transparent model: smoothed approval rate per setting value (style, mood, time,
weather, lens, ControlNet, strictness bucket), averaged, plus an exploration bonus so rarely tried
options still get suggested. Needs `params["spec"]` in the records (the app and CLI store it)."""
from __future__ import annotations

import itertools
import math
from collections import defaultdict
from dataclasses import replace

from .presets import MOODS, STYLES, TIMES, WEATHER, RenderSpec

FIELDS = ("style", "mood", "time", "weather", "lens_mm")
LABEL = {"approved": 1, "rejected": 0, "changes_requested": 0}


def _features(params: dict) -> dict:
    spec = params.get("spec") or {}
    feats = {f: str(spec.get(f)) for f in FIELDS}
    feats["model"] = str(params.get("model"))
    cs = params.get("control_scale")
    feats["strictness"] = "none" if cs is None else ("loose" if cs < 0.8 else "strict" if cs > 1.2 else "normal")
    return feats


class PreferenceModel:
    def __init__(self, prior_strength: float = 2.0, explore: float = 0.1):
        self.k, self.c = prior_strength, explore
        self.counts: dict = defaultdict(lambda: defaultdict(lambda: [0, 0]))  # field -> value -> [pos, neg]
        self.n = self.pos = 0

    def fit(self, records) -> "PreferenceModel":
        for r in records:
            y = LABEL.get(r.get("status"))
            if y is None:
                continue
            self.n += 1
            self.pos += y
            for f, v in _features(r.get("params", {})).items():
                self.counts[f][v][0 if y else 1] += 1
        return self

    @property
    def global_rate(self) -> float:
        return self.pos / self.n if self.n else 0.5

    def rate(self, field: str, value) -> tuple[float, int]:
        pos, neg = self.counts[field][str(value)]
        return (pos + self.k * self.global_rate) / (pos + neg + self.k), pos + neg

    def score(self, spec: RenderSpec, extra: dict | None = None) -> float:
        feats = {f: getattr(spec, f) for f in FIELDS} | (extra or {})
        vals, bonus = [], 0.0
        for f, v in feats.items():
            r, n = self.rate(f, v)
            vals.append(r)
            bonus += self.c * math.sqrt(math.log(self.n + 2) / (n + 1))
        return sum(vals) / len(vals) + bonus / len(vals)

    def recommend(self, base: RenderSpec, top: int = 3, lock=()) -> list[tuple[RenderSpec, float]]:
        opts = {"style": list(STYLES), "mood": list(MOODS), "time": list(TIMES), "weather": list(WEATHER)}
        names = [f for f in opts if f not in lock]
        pools = [opts[f] for f in names]
        cands = []
        for combo in itertools.product(*pools):
            spec = replace(base, **dict(zip(names, combo)))
            cands.append((spec, self.score(spec)))
        return sorted(cands, key=lambda t: -t[1])[:top]

    def summary(self) -> dict:
        return {f: {v: {"approval": round(self.rate(f, v)[0], 3), "n": self.rate(f, v)[1]} for v in vals}
                for f, vals in self.counts.items()}
