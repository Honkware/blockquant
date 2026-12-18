"""FastAPI control plane app factory and module-level ASGI entrypoint."""
from __future__ import annotations

import math
import os
import tempfile
from collections.abc import Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from api.events import EventBus
from api.executor import JobExecutor
from api.routes_admin import API_VERSION, router as admin_router
from api.routes_catbench import router as catbench_router
from api.routes_colab import DEFAULT_OAUTH_STATE_TTL_S, router as colab_router
from api.routes_jobs import router as jobs_router
from blockquant.db import Database
from blockquant.planner import evaluate_colab_eligibility
from blockquant.providers.base import ComputeBackend
from blockquant.providers.colab.backend import ColabBackend
from blockquant.providers.colab.pool import ColabAccountPool


def _default_backends(colab_pool: ColabAccountPool) -> dict[str, ComputeBackend]:
    transport = (os.environ.get("BLOCKQUANT_COLAB_TRANSPORT") or "api").strip().lower()
    if transport == "cli":
        from blockquant.providers.colab.cli_backend import ColabCliBackend

        colab: ComputeBackend = ColabCliBackend()
    elif transport == "api":
        colab = ColabBackend(pool=colab_pool)
    else:
        raise ValueError(f"BLOCKQUANT_COLAB_TRANSPORT must be 'api' or 'cli', got {transport!r}")
    out: dict[str, ComputeBackend] = {"colab": colab}
    rp_key = (os.environ.get("RUNPOD_API_KEY") or "").strip()
    if rp_key:
        from blockquant.providers.runpod.backend import RunPodBackend

        out["runpod"] = RunPodBackend(
            api_key=rp_key,
            ssh_key_path=os.environ.get("RUNPOD_SSH_KEY_PATH", ""),
            default_image=os.environ.get("RUNPOD_IMAGE", ""),
        )
    return out


def _sanitize_validation_errors(value: Any) -> Any:
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, dict):
        return {
            _sanitize_validation_errors(k): _sanitize_validation_errors(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_sanitize_validation_errors(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_sanitize_validation_errors(v) for v in value)
    return value


def create_app(
    *,
    db_path: str | Path | None = None,
    db: Database | None = None,
    api_token: str | None = None,
    admin_token: str | None = None,
    secret_key: str | None = None,
    colab_pool: ColabAccountPool | None = None,
    oauth_client: httpx.Client | None = None,
    colab_oauth_client_id: str | None = None,
    colab_oauth_client_secret: str | None = None,
    colab_oauth_auth_url: str | None = None,
    colab_oauth_token_url: str | None = None,
    colab_oauth_redirect_uri: str | None = None,
    colab_oauth_state_ttl_s: float = DEFAULT_OAUTH_STATE_TTL_S,
    backends: dict[str, ComputeBackend] | None = None,
    runner_factory: Callable[..., Any] | None = None,
    preflight_fn: Callable[..., dict[str, Any]] | None = None,
    quote_fn: Callable[..., dict[str, Any]] | None = None,
    catbench_preflight_fn: Callable[..., dict[str, Any]] | None = None,
    catbench_quote_fn: Callable[..., dict[str, Any]] | None = None,
    catbench_store_fn: Callable[..., dict[str, Any]] | None = None,
    catbench_mirror_dir: str | Path | None = None,
    catbench_dataset: str | None = None,
    colab_eligibility_fn: Callable[..., dict[str, Any]] | None = None,
    max_preemption_resumes: int | None = None,
    preemption_cooldown_s: float | None = None,
    preemption_backoff_s: float | None = None,
    checkpoint_repo: str | None = None,
    sse_keepalive_s: float = 15.0,
) -> FastAPI:
    """Construct the FastAPI control plane with injectable storage, auth, and backends."""
    owns_db = db is None
    resolved_db: str | None = None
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

    if catbench_mirror_dir is not None:
        resolved_cb_mirror = Path(catbench_mirror_dir)
    elif os.environ.get("CATBENCH_MIRROR_DIR"):
        resolved_cb_mirror = Path(os.environ["CATBENCH_MIRROR_DIR"])
    elif resolved_db and resolved_db != ":memory:":
        resolved_cb_mirror = Path(resolved_db).resolve().parent / "catbench"
    else:
        resolved_cb_mirror = Path("data") / "catbench"

    resolved_cb_dataset = (
        catbench_dataset
        if catbench_dataset is not None
        else (os.environ.get("CATBENCH_DATASET") or "").strip()
    )

    owns_pool = colab_pool is None
    pool = colab_pool or ColabAccountPool(
        db=db,
        secret_key=secret_key,
        allow_missing_key=True,
        oauth_token_url=colab_oauth_token_url,
        oauth_client_id=colab_oauth_client_id,
        oauth_client_secret=colab_oauth_client_secret,
        http_client=oauth_client,
    )

    owns_backends = backends is None
    backend_map = dict(backends) if backends is not None else _default_backends(pool)
    event_bus = EventBus()
    executor = JobExecutor(
        db=db,
        event_bus=event_bus,
        backends=backend_map,
        runner_factory=runner_factory,
        max_preemption_resumes=max_preemption_resumes,
        preemption_cooldown_s=preemption_cooldown_s,
        preemption_backoff_s=preemption_backoff_s,
        checkpoint_repo=checkpoint_repo,
        catbench_store_fn=catbench_store_fn,
        catbench_mirror_dir=resolved_cb_mirror,
        catbench_dataset=resolved_cb_dataset,
    )

    resolved_colab_elig = colab_eligibility_fn
    if resolved_colab_elig is None and "colab" in backend_map:
        colab_be = backend_map["colab"]
        elig_pool = None if (owns_pool and not owns_backends) else pool
        resolved_colab_elig = lambda **kw: evaluate_colab_eligibility(
            colab_pool=elig_pool,
            colab_backend=colab_be,
            **kw,
        )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        executor.reconcile_orphaned_jobs()
        try:
            yield
        finally:
            if owns_backends:
                for b in backend_map.values():
                    try:
                        b.close()
                    except Exception:
                        pass
            if owns_pool:
                try:
                    pool.close()
                except Exception:
                    pass
            if owns_db:
                db.close()

    fastapi_app = FastAPI(title="BlockQuant Control Plane", version=API_VERSION, lifespan=lifespan)
    fastapi_app.state.db = db
    fastapi_app.state.colab_pool = pool
    fastapi_app.state.oauth_client = oauth_client
    fastapi_app.state.colab_oauth_client_id = colab_oauth_client_id
    fastapi_app.state.colab_oauth_client_secret = colab_oauth_client_secret
    fastapi_app.state.colab_oauth_auth_url = colab_oauth_auth_url
    fastapi_app.state.colab_oauth_token_url = colab_oauth_token_url
    fastapi_app.state.colab_oauth_redirect_uri = colab_oauth_redirect_uri
    fastapi_app.state.colab_oauth_state_ttl_s = float(colab_oauth_state_ttl_s)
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
    fastapi_app.state.catbench_preflight_fn = catbench_preflight_fn
    fastapi_app.state.catbench_quote_fn = catbench_quote_fn
    fastapi_app.state.catbench_store_fn = catbench_store_fn
    fastapi_app.state.catbench_mirror_dir = resolved_cb_mirror
    fastapi_app.state.catbench_dataset = resolved_cb_dataset
    fastapi_app.state.colab_eligibility_fn = resolved_colab_elig
    fastapi_app.state.sse_keepalive_s = float(sse_keepalive_s)

    @fastapi_app.exception_handler(RequestValidationError)
    async def _validation_exception_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        # Starlette's JSONResponse serializes with allow_nan=False, so non-finite
        # floats from overflowing JSON literals (e.g. 1e309) must be stringified.
        encoded = jsonable_encoder(_sanitize_validation_errors(exc.errors()))
        return JSONResponse(
            status_code=422,
            content={"detail": _sanitize_validation_errors(encoded)},
        )

    fastapi_app.include_router(admin_router)
    fastapi_app.include_router(colab_router)
    fastapi_app.include_router(jobs_router)
    fastapi_app.include_router(catbench_router)
    return fastapi_app


app = create_app()
