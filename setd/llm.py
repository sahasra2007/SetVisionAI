"""Optional LLM helpers (Anthropic API). Everything falls back to the keyword logic if the
`anthropic` package or ANTHROPIC_API_KEY is missing, so the project works without it.

  pip install anthropic ; export ANTHROPIC_API_KEY=...   (optionally SETD_LLM_MODEL=<model id>)
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import replace

from .presets import MOODS, STYLES, TIMES, WEATHER, RenderSpec, apply_instruction

DEFAULT_MODEL = "claude-sonnet-5-5"  # change with SETD_LLM_MODEL if your account uses another id


def parse_json_block(text: str) -> dict:
    """Pull the first JSON object out of a model reply (handles ``` fences and chatter)."""
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        raise ValueError("no JSON object in reply")
    return json.loads(m.group(0))


def ask_json(system: str, user: str, max_tokens: int = 400) -> dict:
    import anthropic

    client = anthropic.Anthropic()
    msg = client.messages.create(model=os.environ.get("SETD_LLM_MODEL", DEFAULT_MODEL), max_tokens=max_tokens,
                                 system=system, messages=[{"role": "user", "content": user}])
    return parse_json_block("".join(b.text for b in msg.content if getattr(b, "type", "") == "text"))


def sanitize_changes(changes: dict) -> dict:
    """Keep only valid preset names; `extra` is free text (length-limited)."""
    allowed = {"style": STYLES, "mood": MOODS, "time": TIMES, "weather": WEATHER}
    out = {k: v for k, v in changes.items() if k in allowed and v in allowed[k]}
    if isinstance(changes.get("extra"), str):
        out["extra"] = changes["extra"][:200]
    return out


def apply_instruction_llm(spec: RenderSpec, instruction: str) -> RenderSpec:
    system = ("You edit a film-set render spec. Reply with ONLY a JSON object using any of these keys: "
              f"style {list(STYLES)}, mood {list(MOODS)}, time {list(TIMES)}, weather {list(WEATHER)}, "
              "extra (short free-text phrase to append to the image prompt). Omit keys that should not change.")
    try:
        changes = sanitize_changes(ask_json(system, f"Current spec: {json.dumps(spec.__dict__)}\nInstruction: {instruction}"))
        if changes.get("extra"):
            changes["extra"] = f"{spec.extra}, {changes['extra']}".strip(", ")
        return replace(spec, **changes)
    except Exception:
        return apply_instruction(spec, instruction)
