"""In-process per-job async pub/sub bus bridging worker threads to SSE streams."""
from __future__ import annotations

import asyncio
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any


class EventBus:
    """Thread-safe pub/sub fan-out for persisted job events."""

    def __init__(self, max_queue_size: int = 512) -> None:
        self._max_queue_size = max_queue_size
        self._lock = threading.Lock()
        self._subs: dict[str, list[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]]] = {}

    @contextmanager
    def subscribe(self, job_id: str) -> Iterator[asyncio.Queue[dict[str, Any]]]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=self._max_queue_size)
        entry = (loop, queue)
        with self._lock:
            self._subs.setdefault(job_id, []).append(entry)
        try:
            yield queue
        finally:
            with self._lock:
                listeners = self._subs.get(job_id)
                if listeners and entry in listeners:
                    listeners.remove(entry)
                if listeners is not None and not listeners:
                    self._subs.pop(job_id, None)

    @staticmethod
    def _enqueue(queue: asyncio.Queue[dict[str, Any]], event: dict[str, Any]) -> None:
        if queue.full():
            try:
                queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
        try:
            queue.put_nowait(event)
        except asyncio.QueueFull:
            pass

    def subscriber_count(self, job_id: str) -> int:
        with self._lock:
            return len(self._subs.get(job_id) or ())

    def publish_threadsafe(self, job_id: str, event: dict[str, Any]) -> None:
        with self._lock:
            listeners = list(self._subs.get(job_id) or ())
        for loop, queue in listeners:
            if loop.is_closed():
                continue
            try:
                loop.call_soon_threadsafe(self._enqueue, queue, event)
            except RuntimeError:
                pass
