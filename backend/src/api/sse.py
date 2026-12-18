"""Server-Sent Events (SSE) cursor parsing, formatting, and DB/bus streaming helpers."""
from __future__ import annotations

import asyncio
import json
from collections.abc import Iterator
from typing import Any

from fastapi import HTTPException, Request
from fastapi.responses import StreamingResponse

from blockquant.db import TERMINAL_JOB_STATUSES


def _parse_after_id(request: Request, after_id_param: int | None) -> int:
    raw = request.headers.get("last-event-id")
    if raw is not None and raw.strip():
        try:
            val = int(raw.strip())
            return max(0, val)
        except ValueError:
            return 0
    if after_id_param is not None:
        return max(0, int(after_id_param))
    return 0


def _format_sse(ev: dict[str, Any]) -> str:
    ev_id = ev["id"]
    ev_kind = str(ev.get("kind") or "message").replace("\n", "").replace("\r", "")
    data = json.dumps(ev, separators=(",", ":"), ensure_ascii=False)
    return f"id: {ev_id}\nevent: {ev_kind}\ndata: {data}\n\n"


def _iter_db_events(
    db: Any,
    job_id: str,
    after_id: int,
    *,
    page_size: int = 500,
) -> Iterator[dict[str, Any]]:
    cursor = max(0, int(after_id))
    step = max(1, int(page_size))
    while True:
        batch = db.list_events(job_id, after_id=cursor, limit=step)
        if not batch:
            return
        for ev in batch:
            yield ev
        cursor = int(batch[-1]["id"])
        if len(batch) < step:
            return


async def _stream_job_events(job_id: str, request: Request, after_id: int) -> StreamingResponse:
    db = request.app.state.db
    bus = request.app.state.event_bus
    keepalive_s = float(request.app.state.sse_keepalive_s)

    job = db.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found")

    async def _gen():
        # Subscribe BEFORE replaying DB history so no live event is missed across the handoff.
        with bus.subscribe(job_id) as queue:
            last_sent = after_id
            for ev in _iter_db_events(db, job_id, after_id):
                if ev["id"] > last_sent:
                    last_sent = ev["id"]
                    yield _format_sse(ev)

            current = db.get_job(job_id)
            if current is None or current["status"] in TERMINAL_JOB_STATUSES:
                for tail_ev in _iter_db_events(db, job_id, last_sent):
                    if tail_ev["id"] > last_sent:
                        last_sent = tail_ev["id"]
                        yield _format_sse(tail_ev)
                return

            while True:
                if await request.is_disconnected():
                    return
                try:
                    ev = await asyncio.wait_for(queue.get(), timeout=keepalive_s)
                except asyncio.TimeoutError:
                    current = db.get_job(job_id)
                    if current is None or current["status"] in TERMINAL_JOB_STATUSES:
                        # Drain any final persisted events before closing.
                        for tail_ev in _iter_db_events(db, job_id, last_sent):
                            if tail_ev["id"] > last_sent:
                                last_sent = tail_ev["id"]
                                yield _format_sse(tail_ev)
                        return
                    yield ": ping\n\n"
                    continue

                if ev["id"] <= last_sent:
                    continue
                last_sent = ev["id"]
                yield _format_sse(ev)
                if ev.get("kind") == "status" and (ev.get("payload") or {}).get("status") in TERMINAL_JOB_STATUSES:
                    return

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
