"""FastAPI control plane app factory and module-level ASGI entrypoint."""
from __future__ import annotations

import os
import tempfile
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI

from api.events import EventBus
from api.executor import JobExecutor
from api.routes_admin import API_VERSION, router as admin_router
from api.routes_jobs import router as jobs_router
from blockquant.db import Database
from blockquant.providers.base import ComputeBackend


def _default_backends() -> dict[str, ComputeBackend]:
    out: dict[str, ComputeBackend] = {}
    rp_key = (os.environ.get("RUNPOD_API_KEY") or "").strip()
    if rp_key:
        from blockquant.providers.runpod.backend import RunPodBackend

        out["runpod"] = RunPodBackend(
            api_key=rp_key,
            ssh_key_path=os.environ.get("RUNPOD_SSH_KEY_PATH", ""),
            default_image=os.environ.get("RUNPOD_IMAGE", ""),
        )
    return out


def create_app(
    *,
    db_path: str | Path | None = None,
    db: Database | None = None,
    api_token: str | None = None,
    admin_token: str | None = None,
    backends: dict[str, ComputeBackend] | None = None,
    runner_factory: Callable[..., Any] | None = None,
    preflight_fn: Callable[..., dict[str, Any]] | None = None,
    quote_fn: Callable[..., dict[str, Any]] | None = None,
    colab_eligibility_fn: Callable[..., dict[str, Any]] | None = None,
    sse_keepalive_s: float = 15.0,
) -> FastAPI:
    """Construct the FastAPI control plane with injectable storage, auth, and backends."""
    owns_db = db is None
    if db is None:
        resolved_db = (
            str(db_path)
            if db_path is not None
            else (
                os.environ.get("BLOCKQUANT_DB_PATH")
                or str(Path(tempfile.gettempdir()) / "blockquant-control-plane.db")
            )
        )
        db = Database(resolved_db)

    owns_backends = backends is None
    backend_map = dict(backends) if backends is not None else _default_backends()
    event_bus = EventBus()
    executor = JobExecutor(
        db=db,
        event_bus=event_bus,
        backends=backend_map,
        runner_factory=runner_factory,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            if owns_backends:
                for b in backend_map.values():
                    try:
                        b.close()
                    except Exception:
                        pass
            if owns_db:
                db.close()

    fastapi_app = FastAPI(title="BlockQuant Control Plane", version=API_VERSION, lifespan=lifespan)
    fastapi_app.state.db = db
    fastapi_app.state.event_bus = event_bus
    fastapi_app.state.executor = executor
    fastapi_app.state.backends = backend_map
    fastapi_app.state.api_token = (
        os.environ.get("BLOCKQUANT_API_TOKEN", "") if api_token is None else api_token
    )
    fastapi_app.state.admin_token = (
        os.environ.get("BLOCKQUANT_ADMIN_TOKEN", "") if admin_token is None else admin_token
    )
    fastapi_app.state.preflight_fn = preflight_fn
    fastapi_app.state.quote_fn = quote_fn
    fastapi_app.state.colab_eligibility_fn = colab_eligibility_fn
    fastapi_app.state.sse_keepalive_s = float(sse_keepalive_s)

    fastapi_app.include_router(admin_router)
    fastapi_app.include_router(jobs_router)
    return fastapi_app


app = create_app()
