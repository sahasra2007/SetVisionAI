"""Shared finding/report types for safety, continuity and budget checks."""
from __future__ import annotations

from dataclasses import dataclass

ORDER = {"error": 0, "warning": 1, "info": 2}


@dataclass
class Finding:
    level: str  # error | warning | info
    code: str
    message: str
    where: str = ""


def sort_findings(findings):
    return sorted(findings, key=lambda f: ORDER.get(f.level, 3))


def counts(findings) -> dict:
    return {lvl: sum(1 for f in findings if f.level == lvl) for lvl in ORDER}


def to_markdown(findings, title: str, note: str = "") -> str:
    lines = [f"# {title}", ""]
    if note:
        lines += [f"_{note}_", ""]
    c = counts(findings)
    lines.append(f"**{c['error']} errors, {c['warning']} warnings, {c['info']} notes**\n")
    if not findings:
        lines.append("No issues found.")
    for f in sort_findings(findings):
        where = f" ({f.where})" if f.where else ""
        lines.append(f"- **{f.level.upper()}** `{f.code}`{where}: {f.message}")
    return "\n".join(lines) + "\n"
