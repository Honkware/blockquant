"""Preflight, quoting, job lifecycle, CatBench wrappers, and SSE event stream routes."""
from __future__ import annotations

import asyncio
import functools
import json
import os
import time
import uuid
from collections.abc import Iterator
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import ValidationError

from api.auth import require_admin_token, require_api_token
from api.executor import LEASE_TTL_S, _safe_positive_float, _safe_positive_int
from api.schemas import (
    ApproveJobRequest,
    CancelJobRequest,
    CatBenchPreflightRequest,
    CreateCatBenchRequest,
    CreateJobRequest,
    DenyJobRequest,
    JobMetadataPatch,
    PreflightRequest,
    QuoteRequest,
    RetryJobRequest,
    StopJobRequest,
    StoreCatBenchRequest,
)
from blockquant.catbench_store import persist_catbench_result
from blockquant.db import TERMINAL_JOB_STATUSES
from blockquant.planner import (
    MIN_VRAM_GB,
    expand_variants,
    plan_exl3_targets,
    quote_catbench,
    quote_job,
    retry_min_vram,
)
from blockquant.preflight import (
    DEFAULT_CATBENCH_MAX_GB,
    default_codebook_for_model,
    inspect_existing_repo,
    preflight_catbench,
    preflight_model,
)

router = APIRouter()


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


def _runpod_catalog_and_balance(request: Request, gpu_count: int) -> tuple[list[dict[str, Any]], float | None]:
    rp = request.app.state.backends.get("runpod")
    if rp is None:
        return [], None
    gpus: list[dict[str, Any]] = []
    balance: float | None = None
    if hasattr(rp, "list_gpu_types"):
        try:
            gpus = rp.list_gpu_types(gpu_count=gpu_count)
        except Exception:
            gpus = []
    try:
        q = rp.quota_status()
        balance = q.balance
    except Exception:
        balance = None
    return gpus, balance


@router.post("/api/v1/preflight", dependencies=[Depends(require_api_token)])
def preflight_endpoint(payload: PreflightRequest, request: Request) -> dict[str, Any]:
    fn = request.app.state.preflight_fn or preflight_model
    hf_token = os.environ.get("HF_TOKEN", "")
    hf_org = payload.hf_org or os.environ.get("HF_ORG", "")
    return fn(
        payload.model_id,
        subfolder=payload.subfolder,
        revision=payload.revision,
        hf_token=hf_token,
        hf_org=hf_org,
        variants=payload.variants,
        sc=payload.sc,
    )


@router.post("/api/v1/quote", dependencies=[Depends(require_api_token)])
def quote_endpoint(payload: QuoteRequest, request: Request) -> Any:
    settings = request.app.state.db.get_settings()
    max_v = int(settings.get("max_variants", 12))
    if len(payload.variants) > max_v:
        raise HTTPException(status_code=422, detail=f"Too many variants ({len(payload.variants)}); max is {max_v}")

    size_gb = float(payload.size_gb or 0.0)
    params_b = payload.params_b
    is_moe = bool(payload.is_moe) if payload.is_moe is not None else False
    has_vision = False
    default_vb = None
    vocab_size = None
    if payload.size_gb is None:
        pf_fn = request.app.state.preflight_fn or preflight_model
        pf = pf_fn(
            payload.model_id,
            subfolder=payload.subfolder,
            hf_token=os.environ.get("HF_TOKEN", ""),
            hf_org=payload.hf_org or os.environ.get("HF_ORG", ""),
            variants=payload.variants,
            sc=payload.sc,
        )
        size_gb = float(pf.get("size_gb") or 0.0)
        if params_b is None and pf.get("params_b") is not None:
            params_b = pf.get("params_b")
        is_moe = bool(pf.get("is_moe", is_moe))
        has_vision = bool(pf.get("has_vision", False))
        default_vb = pf.get("default_vision_bits")
        vocab_size = pf.get("vocab_size")

    variants_to_run = list(payload.variants)
    already_uploaded: list[str] = []
    conflicts: list[dict[str, Any]] = []
    owner = payload.hf_org or os.environ.get("HF_ORG", "")
    should_check_existing = (
        payload.check_existing
        if payload.check_existing is not None
        else (payload.size_gb is None and request.app.state.preflight_fn is None and bool(owner))
    )
    if should_check_existing:
        inspect_fn = (
            functools.partial(inspect_existing_repo, hf_token=os.environ.get("HF_TOKEN", ""))
            if owner
            else None
        )
        plan = plan_exl3_targets(
            payload.model_id,
            payload.variants,
            owner=owner,
            sc=payload.sc,
            sc_lite=payload.sc_lite,
            head_bits=payload.head_bits,
            vision_bits=payload.vision_bits,
            default_vision_bits_val=default_vb,
            has_vision=has_vision,
            mtp_bits=payload.mtp_bits,
            ngram_bits=payload.ngram_bits,
            hq=payload.hq,
            inspect_fn=inspect_fn,
        )
        variants_to_run = plan["variants_to_run"]
        already_uploaded = plan["already_uploaded"]
        conflicts = list(plan.get("conflicts") or [])

    gpus, balance = _runpod_catalog_and_balance(request, payload.gpu_count)
    kl_eval = settings.get("kl_eval", True) if payload.kl_eval is None else payload.kl_eval
    kl_split = settings.get("kl_split", True) if payload.kl_split is None else payload.kl_split

    max_price = payload.resolved_max_price()
    qfn = request.app.state.quote_fn or quote_job
    result = qfn(
        model_id=payload.model_id,
        variants=payload.variants,
        size_gb=size_gb,
        params_b=params_b,
        is_moe=is_moe,
        sc=payload.sc,
        sc_lite=payload.sc_lite,
        needs_donor=payload.needs_donor,
        donor_bpw=payload.donor_bpw,
        gpu_count=payload.gpu_count,
        min_vram=payload.min_vram,
        kl=bool(kl_eval),
        kl_split_enabled=bool(kl_split),
        provider=payload.provider,
        runpod_gpus=gpus,
        runpod_balance=balance,
        colab_eligibility_fn=request.app.state.colab_eligibility_fn,
        variants_to_run=variants_to_run,
        already_uploaded=already_uploaded,
        vocab_size=vocab_size,
        max_price_per_hour=max_price,
    )
    out = dict(result)
    out["conflicts"] = conflicts
    if payload.provider == "colab":
        if not out.get("eligible", False) or out.get("provider_selected") != "colab":
            reason = out.get("fallback_reason") or out.get("error") or "Colab backend is unavailable"
            return JSONResponse(status_code=503, content={**out, "detail": reason})
    return out


def _create_job_impl(payload: CreateJobRequest, request: Request) -> dict[str, Any]:
    if payload.kind == "catbench":
        try:
            cb_payload = CreateCatBenchRequest(
                model_id=payload.model_id,
                revision=payload.revision,
                provider=payload.provider,
                requester_id=payload.requester_id,
                requester_name=payload.requester_name,
                is_admin=payload.is_admin,
                ack_runpod_spend=payload.ack_runpod_spend,
                max_gb=DEFAULT_CATBENCH_MAX_GB,
                min_vram=payload.min_vram if "min_vram" in payload.model_fields_set else None,
                max_price=payload.resolved_max_price(),
                size_gb=_safe_positive_float(payload.size_gb) or None,
                metadata=dict(payload.metadata),
            )
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return _create_catbench_job_impl(cb_payload, request)

    db = request.app.state.db
    executor = request.app.state.executor
    settings = db.get_settings()

    if settings.get("paused"):
        raise HTTPException(status_code=409, detail="Job submissions are currently paused")

    max_v = int(settings.get("max_variants", 12))
    if len(payload.variants) > max_v:
        raise HTTPException(status_code=422, detail=f"Too many variants ({len(payload.variants)}); max is {max_v}")

    # Always compute the authoritative quote server-side; never trust client routing or spend-ack fields.
    size_gb = _safe_positive_float(payload.size_gb)
    if size_gb <= 0.0 and isinstance(payload.quote, dict):
        size_gb = _safe_positive_float(payload.quote.get("size_gb"))
    params_b = payload.params_b
    is_moe = bool(payload.is_moe)
    vocab_size = None
    if size_gb <= 0.0 and params_b is None:
        pf_fn = request.app.state.preflight_fn
        if pf_fn is None and (os.environ.get("HF_ENDPOINT") or os.environ.get("HF_TOKEN")):
            pf_fn = preflight_model
        if pf_fn is not None:
            try:
                pf = pf_fn(
                    payload.model_id,
                    subfolder=payload.subfolder,
                    hf_token=os.environ.get("HF_TOKEN", ""),
                    hf_org=payload.hf_org or os.environ.get("HF_ORG", ""),
                    variants=list(payload.variants),
                    sc=payload.sc,
                )
                if isinstance(pf, dict):
                    pf_size = _safe_positive_float(pf.get("size_gb"))
                    if pf_size > 0.0:
                        size_gb = pf_size
                    if pf.get("params_b") is not None:
                        params_b = pf.get("params_b")
                    if "is_moe" in pf and "is_moe" not in payload.model_fields_set:
                        is_moe = bool(pf.get("is_moe"))
                    vocab_size = pf.get("vocab_size")
            except Exception:
                pass

    donor_repo = (payload.donor_repo or "").strip() or None
    donor_bpw = (payload.donor_bpw or "").strip() or None
    eff_needs_donor = bool(
        payload.sc
        and not donor_repo
        and (
            payload.needs_donor
            if payload.needs_donor is not None
            else bool(donor_bpw)
        )
    )
    eff_donor_bpw = donor_bpw if eff_needs_donor else None

    max_price = payload.resolved_max_price()
    gpus, balance = _runpod_catalog_and_balance(request, payload.gpu_count)
    qfn = request.app.state.quote_fn or quote_job
    kl_eval = settings.get("kl_eval", True) if payload.kl_eval is None else payload.kl_eval
    quote = qfn(
        model_id=payload.model_id,
        variants=list(payload.variants),
        size_gb=size_gb,
        params_b=params_b,
        is_moe=is_moe,
        sc=payload.sc,
        sc_lite=payload.sc_lite,
        needs_donor=eff_needs_donor,
        donor_bpw=eff_donor_bpw,
        gpu_count=payload.gpu_count,
        min_vram=payload.min_vram,
        kl=bool(kl_eval),
        kl_split_enabled=bool(settings.get("kl_split", True)),
        provider=payload.provider,
        runpod_gpus=gpus,
        runpod_balance=balance,
        colab_eligibility_fn=request.app.state.colab_eligibility_fn,
        already_uploaded=list(payload.already_uploaded),
        vocab_size=vocab_size,
        max_price_per_hour=max_price,
    )

    if payload.provider == "colab":
        if not quote.get("eligible", False) or quote.get("provider_selected") != "colab":
            raise HTTPException(
                status_code=503,
                detail=quote.get("fallback_reason") or quote.get("error") or "Colab backend is unavailable",
            )

    immediate_start = bool(payload.auto_start or payload.is_quanter)
    quanter_scoped = bool((payload.is_quanter or payload.role == "quanter") and not payload.is_admin)
    needs_spend_ack = bool(quote.get("requires_runpod_spend_ack")) or (
        payload.provider == "auto" and quote.get("provider_selected") == "runpod"
    )
    if immediate_start and needs_spend_ack and not payload.ack_runpod_spend:
        raise HTTPException(
            status_code=409,
            detail="Job fell back from Colab to RunPod; ack_runpod_spend=true is required to start",
        )

    job_id = uuid.uuid4().hex[:16]
    acquired_leases: list[str] = []
    created_job = False
    requester_id = payload.requester_id.strip()

    try:
        if quanter_scoped:
            if not requester_id:
                raise HTTPException(status_code=422, detail="requester_id is required for quanter jobs")
            lease_key = f"quanter:{requester_id}"
            if db.count_active_jobs_for_requester(requester_id) > 0:
                raise HTTPException(status_code=409, detail="Quanter already has an active job")
            if immediate_start:
                if not db.acquire_lease(lease_key, job_id, "quanter", LEASE_TTL_S):
                    raise HTTPException(status_code=409, detail="Quanter active job slot is already held")
                acquired_leases.append(lease_key)
            elif db.get_lease(lease_key) is not None:
                raise HTTPException(status_code=409, detail="Quanter active job slot is already held")

        status = "queued" if immediate_start else "pending_approval"
        variants_to_run = [v for v in payload.variants if v not in set(payload.already_uploaded)]
        if not variants_to_run:
            variants_to_run = list(payload.variants)

        resolved_codebook = (
            default_codebook_for_model(is_moe)
            if payload.codebook == "auto"
            else payload.codebook
        )

        job_cfg = {
            "model_id": payload.model_id,
            "variants": variants_to_run,
            "variants_requested": list(payload.variants),
            "already_uploaded": list(payload.already_uploaded),
            "subfolder": payload.subfolder,
            "revision": payload.revision,
            "hf_org": payload.hf_org,
            "codebook": resolved_codebook,
            "sc": payload.sc,
            "sc_lite": payload.sc_lite,
            "head_bits": payload.head_bits,
            "vision_bits": payload.vision_bits,
            "mtp_bits": payload.mtp_bits,
            "ngram_bits": payload.ngram_bits,
            "hq": payload.hq,
            "draft_model": payload.draft_model,
            "needs_donor": eff_needs_donor,
            "donor_repo": donor_repo,
            "donor_bpw": eff_donor_bpw,
            "gpu_count": payload.gpu_count,
            "min_vram": payload.min_vram,
            "max_price": max_price,
            "min_ram_gb": quote.get("min_ram_gb"),
            "size_gb": size_gb,
            "params_b": params_b,
            "is_moe": is_moe,
            "kl_eval": settings.get("kl_eval", True) if payload.kl_eval is None else payload.kl_eval,
            "kl_rows": payload.kl_rows,
            "backfill_kl": payload.backfill_kl,
            "test_prompt": payload.test_prompt,
            "cal_rows": payload.cal_rows,
            "cal_cols": payload.cal_cols,
            "requester_role": payload.role,
            "quanter_slot": quanter_scoped,
        }

        job = db.create_job(
            {
                "id": job_id,
                "kind": payload.kind,
                "status": status,
                "model_id": payload.model_id,
                "subfolder": payload.subfolder,
                "requester_id": requester_id,
                "requester_name": payload.requester_name,
                "provider_requested": payload.provider,
                "provider_selected": quote.get("provider_selected"),
                "config": job_cfg,
                "quote": quote,
                "metadata": dict(payload.metadata),
            }
        )
        created_job = True
        executor.emit_and_persist(job_id, "status", {"status": status, "kind": payload.kind}, stage="init")
        if status == "queued":
            executor.start_job(job_id)
    except Exception as exc:
        try:
            if created_job and immediate_start:
                db.transition_job_status(
                    job_id,
                    {"queued"},
                    "failed",
                    error=str(exc),
                    failed_at=time.time(),
                )
        finally:
            for lk in acquired_leases:
                db.release_lease(lk, owner_id=job_id)
        raise
    return job


@router.post("/api/v1/jobs", status_code=201, dependencies=[Depends(require_api_token)])
def create_job(payload: CreateJobRequest, request: Request) -> dict[str, Any]:
    return _create_job_impl(payload, request)


@router.get("/api/v1/jobs", dependencies=[Depends(require_api_token)])
def list_jobs(
    request: Request,
    status: str | None = None,
    kind: str | None = None,
    model_id: str | None = None,
    requester_id: str | None = None,
    stale: bool = False,
    stale_older_than_s: int | None = Query(default=None, ge=0),
    remind_every_s: int | None = Query(default=None, ge=0),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
) -> dict[str, Any]:
    db = request.app.state.db
    if stale_older_than_s is None or remind_every_s is None:
        settings = db.get_settings()
        if stale_older_than_s is None:
            stale_older_than_s = int(settings.get("stale_pending_hours", 6)) * 3600
        if remind_every_s is None:
            remind_every_s = int(settings.get("reminder_interval_hours", 12)) * 3600
    jobs, total = db.list_jobs(
        status=status,
        kind=kind,
        model_id=model_id,
        requester_id=requester_id,
        stale=stale,
        stale_older_than_s=float(stale_older_than_s),
        remind_every_s=float(remind_every_s),
        limit=limit,
        offset=offset,
    )
    return {"jobs": jobs, "total": total, "limit": limit, "offset": offset}


@router.get("/api/v1/jobs/{job_id}", dependencies=[Depends(require_api_token)])
def get_job(job_id: str, request: Request) -> dict[str, Any]:
    job = request.app.state.db.get_job(job_id, include_runs=True)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found")
    return job


@router.patch("/api/v1/jobs/{job_id}/metadata", dependencies=[Depends(require_api_token)])
def patch_metadata(job_id: str, payload: JobMetadataPatch, request: Request) -> dict[str, Any]:
    patch = payload.model_dump(exclude_unset=True)
    updated = request.app.state.db.patch_job_metadata(job_id, patch)
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found")
    return updated


@router.post("/api/v1/jobs/{job_id}/approve", dependencies=[Depends(require_admin_token)])
def approve_job(
    job_id: str,
    request: Request,
    payload: ApproveJobRequest | None = None,
) -> dict[str, Any]:
    body = payload or ApproveJobRequest()
    db = request.app.state.db
    executor = request.app.state.executor
    if db.get_settings().get("paused"):
        raise HTTPException(status_code=409, detail="Job execution is currently paused")

    job = db.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found")
    if job["status"] != "pending_approval":
        raise HTTPException(
            status_code=409,
            detail=f"Job {job_id!r} cannot be approved from status {job['status']!r}",
        )
    quote = job.get("quote") or {}
    provider_req = (job.get("provider_requested") or "auto").lower()
    provider_sel = (job.get("provider_selected") or quote.get("provider_selected") or "").lower()
    if provider_req == "colab":
        if provider_sel != "colab" or not quote.get("eligible", False):
            raise HTTPException(
                status_code=503,
                detail=quote.get("fallback_reason") or "Colab backend is unavailable; explicit provider=colab cannot run on RunPod",
            )
    needs_spend_ack = bool(quote.get("requires_runpod_spend_ack")) or (
        provider_req == "auto" and provider_sel == "runpod"
    )
    if needs_spend_ack and not body.ack_runpod_spend:
        raise HTTPException(
            status_code=409,
            detail="Approval requires ack_runpod_spend=true because this job fell back to RunPod",
        )

    is_catbench = job.get("kind") == "catbench"
    requester_id = str(job.get("requester_id") or "").strip()
    is_quanter_slot = (not is_catbench) and bool((job.get("config") or {}).get("quanter_slot")) and bool(requester_id)
    acquired_catbench_lease = False
    acquired_quanter_lease: str | None = None
    now = time.time()

    if is_catbench:
        with db.transaction() as conn:
            row = conn.execute("SELECT status FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found")
            if row["status"] != "pending_approval":
                raise HTTPException(
                    status_code=409,
                    detail=f"Job {job_id!r} cannot be approved from status {row['status']!r}",
                )
            conn.execute(
                "DELETE FROM leases WHERE lease_key = 'catbench:global' AND expires_at <= ?",
                (now,),
            )
            existing_lease = conn.execute(
                "SELECT owner_id FROM leases WHERE lease_key = 'catbench:global' AND expires_at > ?",
                (now,),
            ).fetchone()
            if existing_lease is not None:
                raise HTTPException(status_code=409, detail="Another CatBench job is already active")
            conn.execute(
                """
                INSERT INTO leases (lease_key, owner_id, kind, expires_at, acquired_at, updated_at, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                ("catbench:global", job_id, "catbench", now + float(LEASE_TTL_S), now, now, "{}"),
            )
            cur = conn.execute(
                """
                UPDATE jobs
                SET status = 'queued', approved_by = ?, approved_at = ?, updated_at = ?
                WHERE id = ? AND status = 'pending_approval'
                """,
                (body.approved_by or None, now, now, job_id),
            )
            if cur.rowcount != 1:
                raise HTTPException(
                    status_code=409,
                    detail=f"Job {job_id!r} cannot be approved from status {row['status']!r}",
                )
            updated_row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        assert updated_row is not None
        updated = db._row_to_job(updated_row)
        acquired_catbench_lease = True
    elif is_quanter_slot:
        lease_key = f"quanter:{requester_id}"
        with db.transaction() as conn:
            row = conn.execute("SELECT status FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found")
            if row["status"] != "pending_approval":
                raise HTTPException(
                    status_code=409,
                    detail=f"Job {job_id!r} cannot be approved from status {row['status']!r}",
                )
            conn.execute(
                "DELETE FROM leases WHERE lease_key = ? AND expires_at <= ?",
                (lease_key, now),
            )
            existing_lease = conn.execute(
                "SELECT owner_id FROM leases WHERE lease_key = ? AND expires_at > ?",
                (lease_key, now),
            ).fetchone()
            active_row = conn.execute(
                "SELECT COUNT(*) AS c FROM jobs WHERE requester_id = ? AND status IN ('queued', 'running')",
                (requester_id,),
            ).fetchone()
            if existing_lease is not None or (active_row is not None and int(active_row["c"]) > 0):
                raise HTTPException(status_code=409, detail="Quanter already has an active job")
            conn.execute(
                """
                INSERT INTO leases (lease_key, owner_id, kind, expires_at, acquired_at, updated_at, metadata_json)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (lease_key, job_id, "quanter", now + float(LEASE_TTL_S), now, now, "{}"),
            )
            cur = conn.execute(
                """
                UPDATE jobs
                SET status = 'queued', approved_by = ?, approved_at = ?, updated_at = ?
                WHERE id = ? AND status = 'pending_approval'
                """,
                (body.approved_by or None, now, now, job_id),
            )
            if cur.rowcount != 1:
                raise HTTPException(
                    status_code=409,
                    detail=f"Job {job_id!r} cannot be approved from status {row['status']!r}",
                )
            updated_row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        assert updated_row is not None
        updated = db._row_to_job(updated_row)
        acquired_quanter_lease = lease_key
    else:
        ok, updated = db.transition_job_status(
            job_id,
            {"pending_approval"},
            "queued",
            approved_by=body.approved_by or None,
            approved_at=now,
        )
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found")
        if not ok:
            raise HTTPException(
                status_code=409,
                detail=f"Job {job_id!r} cannot be approved from status {updated['status']!r}",
            )

    try:
        executor.emit_and_persist(
            job_id,
            "status",
            {"status": "queued", "approved_by": body.approved_by},
            stage="approved",
        )
        executor.start_job(job_id)
    except Exception:
        try:
            db.transition_job_status(
                job_id,
                {"queued"},
                "pending_approval",
                approved_by=None,
                approved_at=None,
            )
        finally:
            if acquired_catbench_lease:
                db.release_lease("catbench:global", owner_id=job_id)
            if acquired_quanter_lease:
                db.release_lease(acquired_quanter_lease, owner_id=job_id)
        raise
    return updated


@router.post("/api/v1/jobs/{job_id}/deny", dependencies=[Depends(require_admin_token)])
def deny_job(
    job_id: str,
    request: Request,
    payload: DenyJobRequest | None = None,
) -> dict[str, Any]:
    body = payload or DenyJobRequest()
    db = request.app.state.db
    ok, updated, ev = db.transition_job_status_with_event(
        job_id,
        {"pending_approval"},
        "rejected",
        event_kind="status",
        event_payload={"status": "rejected", "rejected_by": body.rejected_by, "reason": body.reason},
        stage="done",
        rejected_by=body.rejected_by or None,
        rejected_at=time.time(),
        error=body.reason or None,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found")
    if not ok:
        raise HTTPException(status_code=409, detail=f"Job {job_id!r} cannot be denied from status {updated['status']!r}")
    if ev is not None:
        request.app.state.event_bus.publish_threadsafe(job_id, ev)
    return updated


@router.post("/api/v1/jobs/{job_id}/cancel", dependencies=[Depends(require_api_token)])
def cancel_job(
    job_id: str,
    request: Request,
    payload: CancelJobRequest | None = None,
) -> dict[str, Any]:
    body = payload or CancelJobRequest()
    db = request.app.state.db
    ok, updated, ev = db.transition_job_status_with_event(
        job_id,
        {"pending_approval"},
        "cancelled",
        event_kind="status",
        event_payload={"status": "cancelled", "cancelled_by": body.cancelled_by, "reason": body.reason},
        stage="done",
        stopped_by=body.cancelled_by or None,
        stopped_at=time.time(),
        error=body.reason or "Cancelled before approval",
    )
    if updated is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found")
    if not ok:
        raise HTTPException(status_code=409, detail=f"Job {job_id!r} cannot be cancelled from status {updated['status']!r}")
    if ev is not None:
        request.app.state.event_bus.publish_threadsafe(job_id, ev)
    return updated


@router.post("/api/v1/jobs/{job_id}/stop", dependencies=[Depends(require_api_token)])
def stop_job(
    job_id: str,
    request: Request,
    payload: StopJobRequest | None = None,
) -> dict[str, Any]:
    body = payload or StopJobRequest()
    db = request.app.state.db
    job = db.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found")
    if job["status"] not in ("queued", "running", "interrupted"):
        raise HTTPException(status_code=409, detail=f"Job {job_id!r} is not active (status={job['status']!r})")
    updated, terminated, failed = request.app.state.executor.stop_job(
        job_id,
        stopped_by=body.stopped_by,
        reason=body.reason,
    )
    return {
        "job": updated,
        "terminated_instances": terminated,
        "failed_instances": failed,
    }


@router.post("/api/v1/jobs/{job_id}/retry", status_code=201, dependencies=[Depends(require_api_token)])
def retry_job(
    job_id: str,
    request: Request,
    payload: RetryJobRequest | None = None,
) -> dict[str, Any]:
    body = payload or RetryJobRequest()
    db = request.app.state.db
    executor = request.app.state.executor
    new_id = uuid.uuid4().hex[:16]

    old = db.get_job(job_id, include_runs=True)
    if old is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found")
    if old.get("kind") == "catbench":
        raise HTTPException(
            status_code=409,
            detail="CatBench jobs cannot be retried via /jobs/{id}/retry; submit a new run via POST /api/v1/catbench",
        )
    if old.get("retried_as"):
        raise HTTPException(status_code=409, detail=f"Job {job_id!r} was already retried as {old['retried_as']!r}")
    if old["status"] in ("pending_approval", "queued", "running"):
        raise HTTPException(status_code=409, detail=f"Job {job_id!r} cannot be retried while {old['status']!r}")

    old_cfg = dict(old.get("config") or {})
    old_quote = old.get("quote") if isinstance(old.get("quote"), dict) else {}
    all_variants = list(old_cfg.get("variants") or ["4.0"])
    completed_outputs = (old.get("result") or {}).get("outputs") or []
    succeeded = {
        str(o["variant"]).strip()
        for o in completed_outputs
        if isinstance(o, dict)
        and str(o.get("hf_repo_id") or "").strip()
        and o.get("variant") is not None
        and str(o.get("variant")).strip()
    }
    remaining = [v for v in all_variants if str(v).strip() not in succeeded] or all_variants

    errors = [e for e in (old.get("error"),) if e]
    bumped_vram: int | None = None
    if retry_min_vram(errors, prev=None) is not None:
        old_runs = old.get("runs") if isinstance(old.get("runs"), list) else []
        last_run_vram = 0
        for run in reversed(old_runs):
            if isinstance(run, dict):
                rv = _safe_positive_int(run.get("vram_gb"))
                if rv:
                    last_run_vram = rv
                    break
        effective_prev = max(
            _safe_positive_int(old_cfg.get("min_vram")),
            _safe_positive_int(old_quote.get("min_vram_gb")),
            _safe_positive_int(old_quote.get("vram_gb")),
            last_run_vram,
        )
        bumped_vram = retry_min_vram(errors, prev=effective_prev or None)
    new_cfg = dict(old_cfg)
    new_cfg["variants"] = remaining
    if bumped_vram is not None:
        new_cfg["min_vram"] = bumped_vram

    prior_uploaded = [
        str(v).strip()
        for v in (old_cfg.get("already_uploaded") or [])
        if v is not None and str(v).strip()
    ]
    already_uploaded = list(dict.fromkeys([*prior_uploaded, *sorted(succeeded)]))
    if already_uploaded:
        new_cfg["already_uploaded"] = already_uploaded
    else:
        new_cfg.pop("already_uploaded", None)

    existing_donor_repo = str(new_cfg.get("donor_repo") or "").strip()
    if existing_donor_repo:
        new_cfg["donor_repo"] = existing_donor_repo
    else:
        new_cfg["donor_repo"] = None
        for out_item in completed_outputs:
            if isinstance(out_item, dict) and out_item.get("donor"):
                uploaded_repo = str(out_item.get("hf_repo_id") or "").strip()
                if uploaded_repo:
                    new_cfg["donor_repo"] = uploaded_repo
                    break

    # Recompute quote outside the SQLite write transaction so catalog/balance I/O never holds BEGIN IMMEDIATE.
    settings = db.get_settings()
    size_gb = _safe_positive_float(old_cfg.get("size_gb")) or _safe_positive_float(old_quote.get("size_gb"))
    gpu_count = _safe_positive_int(old_cfg.get("gpu_count")) or _safe_positive_int(old_quote.get("gpu_count")) or 1
    min_vram = _safe_positive_int(new_cfg.get("min_vram")) or MIN_VRAM_GB
    new_cfg["min_vram"] = min_vram
    new_cfg["gpu_count"] = gpu_count
    new_cfg["size_gb"] = size_gb
    kl_eval = settings.get("kl_eval", True) if old_cfg.get("kl_eval") is None else old_cfg.get("kl_eval")
    kl_split = bool(settings.get("kl_split", True))
    has_donor_repo = bool(str(new_cfg.get("donor_repo") or "").strip())
    if not new_cfg.get("sc") or has_donor_repo:
        needs_donor = False
        donor_bpw = None
        new_cfg["donor_bpw"] = None
        new_cfg.pop("needs_donor", None)
    else:
        raw_needs_donor = old_cfg.get("needs_donor")
        needs_donor = bool(
            old_quote.get("needs_donor", False)
            if raw_needs_donor is None
            else raw_needs_donor
        )
        if raw_needs_donor is None and "needs_donor" in new_cfg:
            new_cfg["needs_donor"] = needs_donor
        raw_donor_bpw = old_cfg.get("donor_bpw")
        if isinstance(raw_donor_bpw, str):
            raw_donor_bpw = raw_donor_bpw.strip() or None
        if not raw_donor_bpw:
            raw_donor_bpw = old_quote.get("donor_bpw")
            if isinstance(raw_donor_bpw, str):
                raw_donor_bpw = raw_donor_bpw.strip() or None
        donor_bpw = raw_donor_bpw
        new_cfg["donor_bpw"] = donor_bpw
    provider_req = (old.get("provider_requested") or "auto").strip().lower()

    max_price = _safe_positive_float(old_cfg.get("max_price")) or None
    gpus, balance = _runpod_catalog_and_balance(request, gpu_count)
    qfn = request.app.state.quote_fn or quote_job
    new_quote = qfn(
        model_id=old["model_id"],
        variants=remaining,
        size_gb=size_gb,
        params_b=old_cfg.get("params_b"),
        is_moe=bool(old_cfg.get("is_moe", False)),
        sc=bool(old_cfg.get("sc", False)),
        sc_lite=bool(old_cfg.get("sc_lite", False)),
        needs_donor=needs_donor,
        donor_bpw=donor_bpw,
        gpu_count=gpu_count,
        min_vram=min_vram,
        kl=bool(kl_eval),
        kl_split_enabled=kl_split,
        provider=provider_req,
        runpod_gpus=gpus,
        runpod_balance=balance,
        colab_eligibility_fn=request.app.state.colab_eligibility_fn,
        already_uploaded=already_uploaded,
        max_price_per_hour=max_price,
    )

    if provider_req == "colab":
        if not new_quote.get("eligible", False) or new_quote.get("provider_selected") != "colab":
            raise HTTPException(
                status_code=503,
                detail=new_quote.get("fallback_reason") or new_quote.get("error") or "Colab backend is unavailable",
            )

    with db.transaction() as conn:
        row = conn.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if row is None:
            raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found")
        cur = db._row_to_job(row)
        if cur.get("kind") == "catbench":
            raise HTTPException(
                status_code=409,
                detail="CatBench jobs cannot be retried via /jobs/{id}/retry; submit a new run via POST /api/v1/catbench",
            )
        if cur.get("retried_as"):
            raise HTTPException(status_code=409, detail=f"Job {job_id!r} was already retried as {cur['retried_as']!r}")
        if cur["status"] in ("pending_approval", "queued", "running"):
            raise HTTPException(status_code=409, detail=f"Job {job_id!r} cannot be retried while {cur['status']!r}")

        now = time.time()
        conn.execute(
            """
            INSERT INTO jobs (
                id, kind, status, model_id, subfolder, requester_id, requester_name,
                provider_requested, provider_selected, config_json, quote_json,
                metadata_json, retry_of, created_at, updated_at
            ) VALUES (?, ?, 'pending_approval', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                new_id,
                cur["kind"],
                cur["model_id"],
                cur["subfolder"],
                body.requester_id or cur["requester_id"],
                body.requester_name or cur["requester_name"],
                cur["provider_requested"],
                new_quote.get("provider_selected"),
                json.dumps(new_cfg, separators=(",", ":")),
                json.dumps(new_quote, separators=(",", ":")),
                json.dumps({}, separators=(",", ":")),
                job_id,
                now,
                now,
            ),
        )
        conn.execute("UPDATE jobs SET retried_as = ?, updated_at = ? WHERE id = ?", (new_id, now, job_id))
        created_row = conn.execute("SELECT * FROM jobs WHERE id = ?", (new_id,)).fetchone()

    assert created_row is not None
    new_job = db._row_to_job(created_row)
    executor.emit_and_persist(new_id, "status", {"status": "pending_approval", "retry_of": job_id}, stage="init")
    return new_job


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


@router.get("/api/v1/jobs/{job_id}/events", dependencies=[Depends(require_api_token)])
async def job_events(
    job_id: str,
    request: Request,
    after_id: int | None = Query(default=None),
) -> StreamingResponse:
    cursor = _parse_after_id(request, after_id)
    return await _stream_job_events(job_id, request, cursor)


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
