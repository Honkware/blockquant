"""CatBench preflight, job creation, lifecycle, event stream, and dataset store routes."""
from __future__ import annotations

import os
import time
import uuid
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import StreamingResponse

from api.auth import require_api_token
from api.executor import LEASE_TTL_S, _safe_positive_float
from api.routes_jobs import _runpod_catalog_and_balance, stop_job
from api.schemas import (
    CatBenchPreflightRequest,
    CreateCatBenchRequest,
    StopJobRequest,
    StoreCatBenchRequest,
)
from api.sse import _parse_after_id, _stream_job_events
from blockquant.catbench_store import persist_catbench_result
from blockquant.planner import MIN_VRAM_GB, quote_catbench
from blockquant.preflight import preflight_catbench

router = APIRouter()


@router.post("/api/v1/catbench/preflight", dependencies=[Depends(require_api_token)])
def catbench_preflight_endpoint(
    payload: CatBenchPreflightRequest,
    request: Request,
) -> dict[str, Any]:
    fn = request.app.state.catbench_preflight_fn or preflight_catbench
    return fn(
        payload.model_id,
        revision=payload.revision,
        hf_token=os.environ.get("HF_TOKEN", ""),
        max_gb=payload.max_gb,
    )


def _create_catbench_job_impl(payload: CreateCatBenchRequest, request: Request) -> dict[str, Any]:
    db = request.app.state.db
    executor = request.app.state.executor
    settings = db.get_settings()

    if settings.get("paused"):
        raise HTTPException(status_code=409, detail="Job submissions are currently paused")

    size_gb = _safe_positive_float(payload.size_gb) or None
    fmt = payload.format or "bf16"
    if request.app.state.catbench_preflight_fn is not None or size_gb is None:
        pf_fn = request.app.state.catbench_preflight_fn or preflight_catbench
        gate = pf_fn(
            payload.model_id,
            revision=payload.revision,
            hf_token=os.environ.get("HF_TOKEN", ""),
            max_gb=payload.max_gb,
        )
        if not gate.get("ok"):
            raise HTTPException(
                status_code=422,
                detail=gate.get("error") or f"CatBench preflight failed for {payload.model_id}",
            )
        if gate.get("gb") is not None:
            size_gb = float(gate["gb"])
        fmt = str(gate.get("format") or fmt)
    elif size_gb > payload.max_gb:
        raise HTTPException(
            status_code=422,
            detail=f"`{payload.model_id}` is ~{size_gb:.0f} GB, above the {payload.max_gb:.0f} GB CatBench limit",
        )

    eff_size_gb = float(size_gb or 0.0)
    gpus, balance = _runpod_catalog_and_balance(request, 1)
    cb_qfn = request.app.state.catbench_quote_fn or quote_catbench
    quote = cb_qfn(
        model_id=payload.model_id,
        size_gb=eff_size_gb,
        min_vram=payload.min_vram,
        max_price=payload.max_price,
        provider=payload.provider,
        runpod_gpus=gpus,
        runpod_balance=balance,
        colab_eligibility_fn=request.app.state.colab_eligibility_fn,
    )

    if payload.provider == "colab":
        if not quote.get("eligible", False) or quote.get("provider_selected") != "colab":
            raise HTTPException(
                status_code=503,
                detail=quote.get("fallback_reason") or quote.get("error") or "Colab backend is unavailable",
            )

    needs_spend_ack = bool(quote.get("requires_runpod_spend_ack")) or (
        payload.provider == "auto" and quote.get("provider_selected") == "runpod"
    )
    if needs_spend_ack and not payload.ack_runpod_spend:
        reason = quote.get("fallback_reason") or "Colab unavailable"
        raise HTTPException(
            status_code=409,
            detail=(
                f"CatBench fell back from Colab to RunPod ({reason}); "
                "ack_runpod_spend=true is required to start"
            ),
        )

    job_id = uuid.uuid4().hex[:16]
    if not db.acquire_lease("catbench:global", job_id, "catbench", LEASE_TTL_S):
        raise HTTPException(status_code=409, detail="Another CatBench job is already active")

    created_job = False
    try:
        job_cfg = {
            "model_id": payload.model_id,
            "revision": payload.revision,
            "size_gb": eff_size_gb,
            "format": fmt,
            "max_gb": payload.max_gb,
            "min_vram": payload.min_vram or quote.get("min_vram_gb") or MIN_VRAM_GB,
            "max_price": payload.max_price,
            "min_ram_gb": quote.get("min_ram_gb"),
        }
        job = db.create_job(
            {
                "id": job_id,
                "kind": "catbench",
                "status": "queued",
                "model_id": payload.model_id,
                "subfolder": "",
                "requester_id": payload.requester_id.strip(),
                "requester_name": payload.requester_name,
                "provider_requested": payload.provider,
                "provider_selected": quote.get("provider_selected"),
                "config": job_cfg,
                "quote": quote,
                "metadata": dict(payload.metadata),
            }
        )
        created_job = True
        executor.emit_and_persist(job_id, "status", {"status": "queued", "kind": "catbench"}, stage="init")
        executor.start_job(job_id)
    except Exception as exc:
        try:
            if created_job:
                db.transition_job_status(
                    job_id,
                    {"queued"},
                    "failed",
                    error=str(exc),
                    failed_at=time.time(),
                )
        finally:
            db.release_lease("catbench:global", owner_id=job_id)
        raise
    return job


@router.post("/api/v1/catbench", status_code=201, dependencies=[Depends(require_api_token)])
def create_catbench_job(payload: CreateCatBenchRequest, request: Request) -> dict[str, Any]:
    return _create_catbench_job_impl(payload, request)


@router.get("/api/v1/catbench/{job_id}", dependencies=[Depends(require_api_token)])
def get_catbench_job(job_id: str, request: Request) -> dict[str, Any]:
    job = request.app.state.db.get_job(job_id, include_runs=True)
    if job is None or job.get("kind") != "catbench":
        raise HTTPException(status_code=404, detail=f"CatBench job {job_id!r} not found")
    return job


@router.get("/api/v1/catbench/{job_id}/events", dependencies=[Depends(require_api_token)])
async def catbench_events(
    job_id: str,
    request: Request,
    after_id: int | None = Query(default=None),
) -> StreamingResponse:
    job = request.app.state.db.get_job(job_id)
    if job is None or job.get("kind") != "catbench":
        raise HTTPException(status_code=404, detail=f"CatBench job {job_id!r} not found")
    cursor = _parse_after_id(request, after_id)
    return await _stream_job_events(job_id, request, cursor)


@router.post("/api/v1/catbench/{job_id}/stop", dependencies=[Depends(require_api_token)])
def stop_catbench_job(
    job_id: str,
    request: Request,
    payload: StopJobRequest | None = None,
) -> dict[str, Any]:
    job = request.app.state.db.get_job(job_id)
    if job is None or job.get("kind") != "catbench":
        raise HTTPException(status_code=404, detail=f"CatBench job {job_id!r} not found")
    return stop_job(job_id, request, payload)


@router.post("/api/v1/catbench/{job_id}/store", dependencies=[Depends(require_api_token)])
def store_catbench_job(
    job_id: str,
    payload: StoreCatBenchRequest,
    request: Request,
) -> dict[str, Any]:
    db = request.app.state.db
    job = db.get_job(job_id)
    if job is None or job.get("kind") != "catbench":
        raise HTTPException(status_code=404, detail=f"CatBench job {job_id!r} not found")
    if job.get("status") != "completed" or not isinstance(job.get("result"), dict):
        raise HTTPException(
            status_code=409,
            detail=f"CatBench job {job_id!r} is not completed (status={job.get('status')!r})",
        )

    store_fn = request.app.state.catbench_store_fn or persist_catbench_result
    receipt = store_fn(
        job["result"],
        svg_png_b64=payload.svg_png_b64,
        python_png_b64=payload.python_png_b64,
        display_name=payload.display_name,
        mirror_dir=request.app.state.catbench_mirror_dir,
        repo=request.app.state.catbench_dataset,
        hf_token=os.environ.get("HF_TOKEN", ""),
        dry_run=payload.dry_run,
    )
    if not receipt.get("ok"):
        raise HTTPException(
            status_code=422,
            detail=receipt.get("error") or "CatBench result failed store validation",
        )

    updated_result = dict(job["result"])
    updated_result["store_receipt"] = receipt
    db.update_job(job_id, result=updated_result)
    return receipt
