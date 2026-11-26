"""Real-time collaboration server: a thin FastAPI wrapper over the VersionStore.

  pip install fastapi uvicorn
  uvicorn setd.collab_server:app --host 0.0.0.0 --port 8000     (STORE_DIR=store)

REST:      GET /versions[?status=]   GET /versions/{id}   GET /image/{id}
           POST /versions/{id}/comment {"author","text"}   POST /versions/{id}/status {"status"}
WebSocket: /ws  -> every connected client receives {"type": "changed", "versions": N} within ~1 s of ANY
           change to the store (new renders from the app/CLI, comments, approvals), so teammates'
           screens can refresh live. A browser client only needs: new WebSocket(".../ws").
No authentication is included: put it behind your studio VPN / reverse proxy with auth.
"""
from __future__ import annotations

import asyncio
import os

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .history import VersionStore

store = VersionStore(os.environ.get("STORE_DIR", "store"))
app = FastAPI(title="setd collaboration")
clients: set[WebSocket] = set()


class Comment(BaseModel):
    author: str
    text: str


class Status(BaseModel):
    status: str


async def _broadcast(event: dict) -> None:
    for ws in list(clients):
        try:
            await ws.send_json(event)
        except Exception:
            clients.discard(ws)


@app.on_event("startup")
async def _watch() -> None:
    async def loop():
        last = None
        while True:
            sig = (store.log.stat().st_mtime_ns, store.log.stat().st_size) if store.log.exists() else None
            if sig != last:
                last = sig
                await _broadcast({"type": "changed", "versions": len(store.list())})
            await asyncio.sleep(1.0)

    asyncio.create_task(loop())


@app.get("/versions")
def versions(status: str | None = None):
    return store.list(status)


@app.get("/versions/{vid}")
def version(vid: str):
    try:
        return store.get(vid)
    except StopIteration:
        raise HTTPException(404, "unknown version")


@app.get("/image/{vid}")
def image(vid: str):
    p = store.root / "images" / f"{vid}.png"
    if not p.exists():
        raise HTTPException(404, "unknown version")
    return FileResponse(p)


@app.post("/versions/{vid}/comment")
def comment(vid: str, c: Comment):
    store.comment(vid, c.author, c.text)
    return store.get(vid)


@app.post("/versions/{vid}/status")
def status(vid: str, s: Status):
    try:
        store.set_status(vid, s.status)
    except ValueError:
        raise HTTPException(400, "status must be draft, approved, rejected or changes_requested")
    return store.get(vid)


@app.websocket("/ws")
async def ws(socket: WebSocket):
    await socket.accept()
    clients.add(socket)
    try:
        while True:
            await socket.receive_text()  # keep-alive; clients need not send anything
    except WebSocketDisconnect:
        clients.discard(socket)
