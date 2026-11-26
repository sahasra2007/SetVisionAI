"""Version history + review workflow. Plain files on disk, so it works offline and diffs well.

store/
  versions.jsonl     one JSON record per version (params, parent, status, comments)
  images/<id>.png    render
  sketches/<id>.png  conditioning sketch
"""
from __future__ import annotations

import contextlib
import json
import time
import uuid
from pathlib import Path

try:
    import fcntl  # POSIX; on Windows locking is skipped
except ImportError:  # pragma: no cover
    fcntl = None

from PIL import Image

STATUSES = {"draft", "in_review", "approved", "rejected", "changes_requested"}
DECISIONS = {"approved", "rejected", "changes_requested"}


class VersionStore:
    def __init__(self, root: str = "store"):
        self.root = Path(root)
        (self.root / "images").mkdir(parents=True, exist_ok=True)
        (self.root / "sketches").mkdir(parents=True, exist_ok=True)
        self.log = self.root / "versions.jsonl"

    @contextlib.contextmanager
    def _locked(self):
        """Exclusive lock around read-modify-write so concurrent users do not clobber each other."""
        lock = (self.root / ".lock").open("a")
        try:
            if fcntl:
                fcntl.flock(lock, fcntl.LOCK_EX)
            yield
        finally:
            if fcntl:
                fcntl.flock(lock, fcntl.LOCK_UN)
            lock.close()

    def _all(self) -> list[dict]:
        if not self.log.exists():
            return []
        return [json.loads(l) for l in self.log.read_text().splitlines() if l.strip()]

    def _write(self, records: list[dict]) -> None:
        self.log.write_text("".join(json.dumps(r) + "\n" for r in records))

    def add(self, render: Image.Image, sketch: Image.Image, params: dict, parent: str | None = None, author: str = "designer") -> str:
        vid = uuid.uuid4().hex[:8]
        render.save(self.root / "images" / f"{vid}.png")
        sketch.save(self.root / "sketches" / f"{vid}.png")
        rec = {"id": vid, "parent": parent, "author": author, "time": time.time(),
               "params": params, "status": "draft", "comments": []}
        with self._locked(), self.log.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        return vid

    def get(self, vid: str) -> dict:
        return next(r for r in self._all() if r["id"] == vid)

    def list(self, status: str | None = None) -> list[dict]:
        return [r for r in self._all() if status in (None, r["status"])]

    def comment(self, vid: str, author: str, text: str) -> None:
        with self._locked():
            recs = self._all()
            for r in recs:
                if r["id"] == vid:
                    r["comments"].append({"author": author, "text": text, "time": time.time()})
            self._write(recs)

    def set_status(self, vid: str, status: str) -> None:
        if status not in STATUSES:
            raise ValueError(status)
        with self._locked():
            recs = self._all()
            for r in recs:
                if r["id"] == vid:
                    r["status"] = status
            self._write(recs)

    def image(self, vid: str) -> Image.Image:
        return Image.open(self.root / "images" / f"{vid}.png")

    def side_by_side(self, a: str, b: str) -> Image.Image:
        ia, ib = self.image(a), self.image(b)
        h = min(ia.height, ib.height)
        ia, ib = ia.resize((int(ia.width * h / ia.height), h)), ib.resize((int(ib.width * h / ib.height), h))
        out = Image.new("RGB", (ia.width + ib.width, h))
        out.paste(ia, (0, 0))
        out.paste(ib, (ia.width, 0))
        return out

    # ---------------- sign-off workflow: several reviewers, a required number of approvals, an audit trail
    def sign_off(self, vid: str, reviewer: str, decision: str, note: str = "", required: int = 1) -> str:
        """Record one reviewer's decision and return the version's resulting status.

        Rules: any "rejected" -> rejected; else any "changes_requested" -> changes_requested; else once `required`
        different reviewers approved -> approved; otherwise in_review. A reviewer's newest decision replaces their older one."""
        reviewer = (reviewer or "").strip()
        if not reviewer:
            raise ValueError("reviewer name is required")
        if decision not in DECISIONS:
            raise ValueError(decision)
        with self._locked():
            recs = self._all()
            for r in recs:
                if r["id"] != vid:
                    continue
                rv = r.setdefault("review", {"required": 1, "votes": {}})
                rv["required"] = max(1, int(required))
                rv["votes"][reviewer] = {"decision": decision, "note": note, "time": time.time()}
                r.setdefault("audit", []).append({"time": time.time(), "who": reviewer, "what": f"{decision}" + (f": {note}" if note else "")})
                r["status"] = resolve_status(rv)
            self._write(recs)
        return self.get(vid)["status"]

    def review_summary(self, vid: str) -> str:
        r = self.get(vid)
        rv = r.get("review")
        if not rv:
            return f"No sign-offs yet · status **{r['status']}**."
        ok = sum(1 for v in rv["votes"].values() if v["decision"] == "approved")
        lines = [f"Status **{r['status']}** · {ok} of {rv['required']} required approvals."]
        lines += [f"- {t['who']}: {t['what']}" for t in r.get("audit", [])]
        return "  \n".join(lines)


def resolve_status(review: dict) -> str:
    votes = [v["decision"] for v in review["votes"].values()]
    if "rejected" in votes:
        return "rejected"
    if "changes_requested" in votes:
        return "changes_requested"
    return "approved" if votes.count("approved") >= review["required"] else "in_review"
