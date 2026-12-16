"""Background job executor bridging FastAPI job lifecycle to RemoteJobRunner."""
from __future__ import annotations

import logging
import math
import os
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from api.events import EventBus
from blockquant.catbench_store import persist_catbench_result
from blockquant.db import TERMINAL_JOB_STATUSES, Database
from blockquant.orchestrator import JobRunSpec, RemoteJobRunner
from blockquant.planner import pod_price_cap
from blockquant.preflight import default_codebook_for_model
from blockquant.providers.base import (
    ComputeBackend,
    ComputeSpec,
    InstanceHandle,
    PreemptedRun,
    QuotaExhaustedError,
)
from blockquant.runner.checkpoint import normalize_checkpoint_prefix

log = logging.getLogger(__name__)

LEASE_TTL_S = 300.0
DEFAULT_MAX_PREEMPTION_RESUMES = 5
DEFAULT_PREEMPTION_COOLDOWN_S = 900.0
DEFAULT_PREEMPTION_BACKOFF_S = 2.0
_SECRET_METADATA_TOKENS = ("token", "secret", "password", "credential", "key")


def _sanitize_handle_metadata(meta: dict[str, Any] | None) -> dict[str, Any]:
    """Strip secret keys before persisting handle metadata to SQLite or SSE."""
    out: dict[str, Any] = {}
    for k, v in (meta or {}).items():
        low = str(k).lower()
        if any(tok in low for tok in _SECRET_METADATA_TOKENS):
            continue
        out[str(k)] = v
    return out


def _safe_positive_int(value: Any, default: int = 0) -> int:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        if math.isfinite(value):
            ival = int(value)
            if ival > 0:
                return ival
        return default
    if isinstance(value, str):
        try:
            parsed = float(value.strip())
        except ValueError:
            return default
        if math.isfinite(parsed):
            ival = int(parsed)
            if ival > 0:
                return ival
        return default
    return default


def _safe_positive_float(value: Any, default: float = 0.0) -> float:
    if isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(value) and value > 0 else default
    if isinstance(value, str):
        try:
            parsed = float(value.strip())
            return parsed if math.isfinite(parsed) and parsed > 0 else default
        except ValueError:
            return default
    return default


class JobExecutor:
    """Runs queued/approved jobs in background threads with cancellation and preemption resume."""

    def __init__(
        self,
        *,
        db: Database,
        event_bus: EventBus,
        backends: dict[str, ComputeBackend],
        runner_factory: Callable[..., Any] | None = None,
        max_preemption_resumes: int | None = None,
        preemption_cooldown_s: float | None = None,
        preemption_backoff_s: float | None = None,
        checkpoint_repo: str | None = None,
        catbench_store_fn: Callable[..., dict[str, Any]] | None = None,
        catbench_mirror_dir: str | Path | None = None,
        catbench_dataset: str = "",
        stop_join_timeout_s: float = 0.5,
    ) -> None:
        self._db = db
        self._bus = event_bus
        self._backends = backends
        self._runner_factory = runner_factory or self._default_runner_factory
        self._max_preemption_resumes = (
            int(os.environ.get("BLOCKQUANT_MAX_PREEMPTION_RESUMES", DEFAULT_MAX_PREEMPTION_RESUMES))
            if max_preemption_resumes is None
            else max(0, int(max_preemption_resumes))
        )
        self._preemption_cooldown_s = (
            float(os.environ.get("BLOCKQUANT_COLAB_COOLDOWN_S", DEFAULT_PREEMPTION_COOLDOWN_S))
            if preemption_cooldown_s is None
            else max(0.0, float(preemption_cooldown_s))
        )
        self._preemption_backoff_s = (
            float(os.environ.get("BLOCKQUANT_PREEMPTION_BACKOFF_S", DEFAULT_PREEMPTION_BACKOFF_S))
            if preemption_backoff_s is None
            else max(0.0, float(preemption_backoff_s))
        )
        self._checkpoint_repo = (
            (checkpoint_repo or "").strip()
            if checkpoint_repo is not None
            else (
                os.environ.get("BLOCKQUANT_CHECKPOINT_REPO")
                or os.environ.get("BQ_CHECKPOINT_REPO")
                or ""
            ).strip()
        )
        self._catbench_store_fn = catbench_store_fn
        self._catbench_mirror_dir = Path(catbench_mirror_dir) if catbench_mirror_dir is not None else (Path("data") / "catbench")
        self._catbench_dataset = (catbench_dataset or "").strip()
        self._stop_join_timeout_s = max(0.0, float(stop_join_timeout_s))
        self._lock = threading.Lock()
        self._cancels: dict[str, threading.Event] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._handles: dict[str, InstanceHandle] = {}
        self._stopping_counts: dict[str, int] = {}

    @staticmethod
    def _default_runner_factory(**kwargs) -> RemoteJobRunner:
        return RemoteJobRunner(**kwargs)

    def reconcile_orphaned_jobs(self) -> dict[str, Any]:
        return self._db.reconcile_orphaned_jobs()

    def emit_and_persist(
        self,
        job_id: str,
        kind: str,
        payload: dict[str, Any] | None = None,
        *,
        run_id: str | None = None,
        stage: str | None = None,
    ) -> dict[str, Any]:
        ev = self._db.append_event(job_id, kind, payload or {}, run_id=run_id, stage=stage)
        self._bus.publish_threadsafe(job_id, ev)
        return ev

    def update_status_atomic(
        self,
        job_id: str,
        *,
        status: str,
        payload: dict[str, Any] | None = None,
        run_id: str | None = None,
        stage: str | None = None,
        **job_fields: Any,
    ) -> dict[str, Any] | None:
        ev_payload = {"status": status, **(payload or {})}
        updated, ev = self._db.update_job_with_event(
            job_id,
            kind="status",
            payload=ev_payload,
            run_id=run_id,
            stage=stage,
            status=status,
            **job_fields,
        )
        if ev is not None:
            self._bus.publish_threadsafe(job_id, ev)
        return updated

    def _release_job_leases(self, job: dict[str, Any]) -> None:
        job_id = job["id"]
        if job.get("kind") == "catbench":
            self._db.release_lease("catbench:global", owner_id=job_id)
        requester_id = job.get("requester_id") or ""
        if requester_id:
            self._db.release_lease(f"quanter:{requester_id}", owner_id=job_id)

    def _renew_job_leases(self, job: dict[str, Any]) -> None:
        job_id = job["id"]
        if job.get("kind") == "catbench":
            self._db.renew_lease("catbench:global", job_id, LEASE_TTL_S)
        requester_id = job.get("requester_id") or ""
        if requester_id:
            self._db.renew_lease(f"quanter:{requester_id}", job_id, LEASE_TTL_S)

    def start_job(self, job_id: str) -> None:
        with self._lock:
            existing = self._threads.get(job_id)
            if existing is not None and existing.is_alive():
                return
            cancel_ev = threading.Event()
            self._cancels[job_id] = cancel_ev
            t = threading.Thread(
                target=self._run_worker,
                args=(job_id, cancel_ev),
                name=f"bq-job-{job_id}",
                daemon=True,
            )
            self._threads[job_id] = t
            t.start()

    def stop_job(
        self,
        job_id: str,
        *,
        stopped_by: str = "",
        reason: str = "",
    ) -> tuple[dict[str, Any] | None, list[str], list[str]]:
        job = self._db.get_job(job_id)
        if job is None:
            return None, [], []

        with self._lock:
            self._stopping_counts[job_id] = self._stopping_counts.get(job_id, 0) + 1
            cancel_ev = self._cancels.get(job_id)
            if cancel_ev is not None:
                cancel_ev.set()
            live_handle = self._handles.get(job_id)
            worker_thread = self._threads.get(job_id)

        try:
            terminated: list[str] = []
            failed: list[str] = []
            active_runs = self._db.get_active_runs(job_id)
            now = time.time()

            handles_to_kill: list[tuple[str, InstanceHandle]] = []
            if live_handle is not None:
                handles_to_kill.append((live_handle.backend, live_handle))
            seen_ids = {h.instance_id for _, h in handles_to_kill}
            for run in active_runs:
                inst_id = run.get("instance_id")
                if inst_id and inst_id not in seen_ids:
                    seen_ids.add(inst_id)
                    handles_to_kill.append(
                        (
                            run["provider"],
                            InstanceHandle(
                                backend=run["provider"],
                                instance_id=inst_id,
                                gpu_type=run.get("gpu_type") or "",
                                gpu_count=int(run.get("gpu_count") or 1),
                                vram_gb=int(run.get("vram_gb") or 0),
                                cost_per_hour=float(run.get("cost_per_hour") or 0.0),
                                account_id=run.get("account_id"),
                                metadata=dict(run.get("metadata") or {}),
                            ),
                        )
                    )

            def _terminate_targets(targets: list[tuple[str, InstanceHandle]]) -> None:
                for provider_name, handle in targets:
                    backend = self._backends.get(provider_name)
                    if backend is None:
                        failed.append(handle.instance_id)
                        continue
                    try:
                        ok = backend.terminate(handle)
                        if ok:
                            terminated.append(handle.instance_id)
                        else:
                            failed.append(handle.instance_id)
                    except Exception:
                        failed.append(handle.instance_id)

            _terminate_targets(handles_to_kill)

            if (
                not handles_to_kill
                and worker_thread is not None
                and worker_thread.is_alive()
                and self._stop_join_timeout_s > 0
            ):
                worker_thread.join(timeout=self._stop_join_timeout_s)
                with self._lock:
                    late_handle = self._handles.get(job_id)
                late_targets: list[tuple[str, InstanceHandle]] = []
                if late_handle is not None and late_handle.instance_id not in seen_ids:
                    seen_ids.add(late_handle.instance_id)
                    late_targets.append((late_handle.backend, late_handle))
                seen_run_ids = {r["id"] for r in active_runs}
                for run in self._db.get_active_runs(job_id):
                    if run["id"] not in seen_run_ids:
                        active_runs.append(run)
                        seen_run_ids.add(run["id"])
                    inst_id = run.get("instance_id")
                    if inst_id and inst_id not in seen_ids:
                        seen_ids.add(inst_id)
                        late_targets.append(
                            (
                                run["provider"],
                                InstanceHandle(
                                    backend=run["provider"],
                                    instance_id=inst_id,
                                    gpu_type=run.get("gpu_type") or "",
                                    gpu_count=int(run.get("gpu_count") or 1),
                                    vram_gb=int(run.get("vram_gb") or 0),
                                    cost_per_hour=float(run.get("cost_per_hour") or 0.0),
                                    account_id=run.get("account_id"),
                                    metadata=dict(run.get("metadata") or {}),
                                ),
                            )
                        )
                _terminate_targets(late_targets)

            ok, updated, ev = self._db.transition_job_status_with_event(
                job_id,
                ("queued", "running", "interrupted"),
                "stopped",
                event_kind="status",
                event_payload={
                    "status": "stopped",
                    "stopped_by": stopped_by,
                    "reason": reason,
                },
                stage="done",
                stopped_by=stopped_by or None,
                stopped_at=now,
                error=reason or "Stopped by operator",
            )
            final_job = updated or self._db.get_job(job_id)
            if ok or (final_job is not None and final_job.get("status") == "stopped"):
                for run in active_runs:
                    self._finalize_run_if_active(run["id"], status="stopped", ended_at=now)
            if ok and ev is not None:
                self._bus.publish_threadsafe(job_id, ev)
            if final_job is not None:
                self._release_job_leases(final_job)
            return final_job, terminated, failed
        finally:
            with self._lock:
                remaining = self._stopping_counts.get(job_id, 0) - 1
                if remaining > 0:
                    self._stopping_counts[job_id] = remaining
                else:
                    self._stopping_counts.pop(job_id, None)

    def _is_stopping(self, job_id: str) -> bool:
        with self._lock:
            return self._stopping_counts.get(job_id, 0) > 0

    def _finalize_run_if_active(
        self,
        run_id: str,
        *,
        status: str = "stopped",
        ended_at: float | None = None,
        actual_cost_usd: float | None = None,
    ) -> None:
        cur_run = self._db.update_run(run_id)
        if not cur_run:
            return
        if cur_run.get("status") in ("provisioning", "bootstrapping", "running"):
            updates: dict[str, Any] = {
                "status": status,
                "error": None,
                "ended_at": ended_at or time.time(),
            }
            if actual_cost_usd is not None:
                updates["actual_cost_usd"] = actual_cost_usd
            self._db.update_run(run_id, **updates)
        elif (
            status == "stopped"
            and cur_run.get("status") == "stopped"
            and actual_cost_usd is not None
            and cur_run.get("actual_cost_usd") is None
        ):
            self._db.update_run(run_id, actual_cost_usd=actual_cost_usd)

    def _finalize_cancelled_attempt(
        self,
        job_id: str,
        run_id: str | None,
        *,
        end_ts: float,
        actual_cost_usd: float | None = None,
    ) -> None:
        if run_id is not None:
            self._finalize_run_if_active(
                run_id,
                status="stopped",
                ended_at=end_ts,
                actual_cost_usd=actual_cost_usd,
            )
        # Defer job status transition to stop_job while it is active so operator attribution stays intact.
        if self._is_stopping(job_id):
            return
        ok, _, ev = self._db.transition_job_status_with_event(
            job_id,
            ("queued", "running", "interrupted"),
            "stopped",
            event_kind="status",
            event_payload={"status": "stopped"},
            run_id=run_id,
            stage="done",
            stopped_at=end_ts,
        )
        if ok and ev is not None:
            self._bus.publish_threadsafe(job_id, ev)

    def _fail_pre_run_if_queued(self, job_id: str, err: str) -> None:
        now = time.time()
        ok, _, ev = self._db.transition_job_status_with_event(
            job_id,
            ("queued",),
            "failed",
            event_kind="status",
            event_payload={"status": "failed", "error": err},
            stage="fatal",
            error=err,
            failed_at=now,
        )
        if ok and ev is not None:
            self._bus.publish_threadsafe(job_id, ev)

    def _run_worker(self, job_id: str, cancel_ev: threading.Event) -> None:
        job: dict[str, Any] | None = None
        run_id: str | None = None
        resumes = 0
        try:
            job = self._db.get_job(job_id)
            if job is None:
                return
            provider_req = (job.get("provider_requested") or "").lower()
            provider_name = (job.get("provider_selected") or provider_req or "runpod").lower()
            if provider_req == "colab":
                # Hard invariant: explicit provider=colab can never execute on another backend.
                if provider_name != "colab":
                    self._fail_pre_run_if_queued(
                        job_id,
                        "Explicit provider='colab' cannot execute on RunPod",
                    )
                    return
            elif provider_name == "auto":
                provider_name = "runpod"

            backend = self._backends.get(provider_name)
            if backend is None:
                self._fail_pre_run_if_queued(
                    job_id,
                    f"Compute backend {provider_name!r} is not configured",
                )
                return

            if cancel_ev.is_set():
                self._finalize_cancelled_attempt(job_id, None, end_ts=time.time())
                return

            now = time.time()
            ok, _, ev_run = self._db.transition_job_status_with_event(
                job_id,
                ("queued",),
                "running",
                event_kind="status",
                event_payload={"status": "running", "provider": provider_name},
                stage="init",
                started_at=now,
            )
            if not ok:
                return
            if ev_run is not None:
                self._bus.publish_threadsafe(job_id, ev_run)
            if cancel_ev.is_set():
                self._finalize_cancelled_attempt(job_id, None, end_ts=time.time())
                return

            quote = job.get("quote") or {}
            cfg = job.get("config") or {}
            gpu_count = _safe_positive_int(cfg.get("gpu_count")) or _safe_positive_int(quote.get("gpu_count")) or 1
            supports_resume = bool(backend.capabilities().supports_spot_resume)

            ckpt_repo = (
                str(cfg.get("checkpoint_repo") or "").strip()
                or self._checkpoint_repo
                or (os.environ.get("BLOCKQUANT_CHECKPOINT_REPO") or os.environ.get("BQ_CHECKPOINT_REPO") or "").strip()
            )
            ckpt_prefix = next(
                (
                    p
                    for p in (
                        normalize_checkpoint_prefix(cfg.get("checkpoint_prefix")),
                        normalize_checkpoint_prefix(os.environ.get("BQ_CHECKPOINT_PREFIX")),
                        normalize_checkpoint_prefix(f"jobs/{job_id}"),
                    )
                    if p
                ),
                "",
            )

            while True:
                cur_job = self._db.get_job(job_id)
                if cancel_ev.is_set():
                    self._finalize_cancelled_attempt(job_id, None, end_ts=time.time())
                    return
                if cur_job is not None and cur_job["status"] in TERMINAL_JOB_STATUSES:
                    return

                self._renew_job_leases(job)
                existing_runs = self._db.list_runs(job_id)
                attempt = len(existing_runs) + 1
                run_id = uuid.uuid4().hex[:16]
                self._db.create_run(
                    {
                        "id": run_id,
                        "job_id": job_id,
                        "attempt": attempt,
                        "provider": provider_name,
                        "gpu_type": quote.get("gpu_type"),
                        "gpu_count": gpu_count,
                        "vram_gb": quote.get("vram_gb"),
                        "cloud_type": quote.get("cloud_type") or "ALL",
                        "estimated_cost_usd": quote.get("high_usd"),
                        "status": "provisioning",
                    }
                )

                attempt_state: dict[str, Any] = {
                    "handle": None,
                    "preempted_emitted": False,
                }
                cur_run_id = run_id

                def _on_handle(handle: InstanceHandle, _rid: str = cur_run_id, _st: dict[str, Any] = attempt_state) -> None:
                    _st["handle"] = handle
                    with self._lock:
                        self._handles[job_id] = handle
                    cur = self._db.get_job(job_id)
                    is_terminal = cancel_ev.is_set() or (cur is not None and cur["status"] in TERMINAL_JOB_STATUSES)
                    run_updates: dict[str, Any] = {
                        "instance_id": handle.instance_id,
                        "gpu_type": handle.gpu_type,
                        "gpu_count": handle.gpu_count,
                        "vram_gb": handle.vram_gb,
                        "cost_per_hour": handle.cost_per_hour,
                        "account_id": handle.account_id,
                        "cloud_type": handle.metadata.get("cloud_type"),
                        "metadata": _sanitize_handle_metadata(handle.metadata),
                    }
                    if not is_terminal:
                        run_updates["status"] = "running"
                    self._db.update_run(_rid, **run_updates)

                def _on_event(evt: dict[str, Any], _rid: str = cur_run_id, _st: dict[str, Any] = attempt_state) -> None:
                    kind = str(evt.get("kind") or "log")
                    stage = evt.get("stage")
                    if stage == "preempted":
                        _st["preempted_emitted"] = True
                    self.emit_and_persist(job_id, kind, evt, run_id=_rid, stage=stage)

                is_catbench = job.get("kind") == "catbench"
                gpu_type_ids = list(dict.fromkeys(g for g in (quote.get("gpu_type"), quote.get("fallback_gpu_type")) if g))
                spec_metadata: dict[str, Any] = {
                    "resume_attempt": resumes,
                }
                if gpu_type_ids:
                    spec_metadata["gpu_type_ids"] = gpu_type_ids
                if quote.get("colab_tier"):
                    spec_metadata["colab_tier"] = quote.get("colab_tier")

                if is_catbench:
                    runner_cfg: dict[str, Any] = {
                        "job_id": job_id,
                        "model_id": job["model_id"],
                        "revision": str(cfg.get("revision") or ""),
                        "hf_token": str(cfg.get("hf_token") or os.environ.get("HF_TOKEN") or ""),
                    }
                    extra_env: dict[str, str] = {}
                    if cfg.get("size_gb") is not None:
                        spec_metadata["size_gb"] = cfg.get("size_gb")
                    max_price = _safe_positive_float(cfg.get("max_price"), 2.60)
                    compute_spec = ComputeSpec(
                        job_id=job_id,
                        run_id=cur_run_id,
                        gpu_type=quote.get("gpu_type"),
                        gpu_count=1,
                        min_vram_gb=max(_safe_positive_int(cfg.get("min_vram"), 24), _safe_positive_int(quote.get("min_vram_gb"), 24)),
                        min_disk_gb=_safe_positive_int(quote.get("container_disk_gb"), 60),
                        min_ram_gb=_safe_positive_int(quote.get("min_ram_gb")) or _safe_positive_int(cfg.get("min_ram_gb")) or 16,
                        cloud_type=str(quote.get("cloud_type") or "ALL"),
                        max_price_per_hour=max_price,
                        metadata=spec_metadata,
                    )
                    run_spec = JobRunSpec(
                        job_id=job_id,
                        run_id=cur_run_id,
                        workload="catbench",
                        entrypoint_module="blockquant.runner.catbench",
                        compute=compute_spec,
                        runner_config=runner_cfg,
                        extra_env=extra_env,
                        max_runtime_s=3600,
                        stall_timeout_s=1200,
                    )
                else:
                    runner_cfg = dict(cfg)
                    runner_cfg.setdefault("model_id", job["model_id"])
                    runner_cfg.setdefault("variants", cfg.get("variants") or ["4.0"])
                    cb = str(runner_cfg.get("codebook") or "").strip().lower()
                    if not cb or cb == "auto":
                        runner_cfg["codebook"] = default_codebook_for_model(bool(runner_cfg.get("is_moe", False)))
                    if quote.get("shard_streaming") and not runner_cfg.get("shard_streaming"):
                        runner_cfg["shard_streaming"] = True
                    if quote.get("compact_compile") and not runner_cfg.get("compact_compile"):
                        runner_cfg["compact_compile"] = True
                    if not runner_cfg.get("hf_token") and os.environ.get("HF_TOKEN"):
                        runner_cfg["hf_token"] = os.environ["HF_TOKEN"]
                    extra_env = {}
                    if ckpt_repo:
                        runner_cfg["checkpoint_repo"] = ckpt_repo
                        runner_cfg["checkpoint_prefix"] = ckpt_prefix
                        extra_env["BQ_CHECKPOINT_REPO"] = ckpt_repo
                        extra_env["BQ_CHECKPOINT_PREFIX"] = ckpt_prefix

                    for meta_k in ("params_b", "size_gb", "sc", "is_moe"):
                        if cfg.get(meta_k) is not None:
                            spec_metadata[meta_k] = cfg.get(meta_k)

                    max_price = pod_price_cap(
                        _safe_positive_float(cfg.get("max_price")) or None,
                        _safe_positive_float(cfg.get("size_gb")) or None,
                        gpu_count=gpu_count,
                        sc=bool(cfg.get("sc")),
                    )

                    compute_spec = ComputeSpec(
                        job_id=job_id,
                        run_id=cur_run_id,
                        gpu_type=quote.get("gpu_type"),
                        gpu_count=gpu_count,
                        min_vram_gb=max(_safe_positive_int(cfg.get("min_vram"), 24), _safe_positive_int(quote.get("min_vram_gb"), 0)),
                        min_disk_gb=_safe_positive_int(quote.get("container_disk_gb"), 120),
                        min_ram_gb=_safe_positive_int(quote.get("min_ram_gb")) or _safe_positive_int(cfg.get("min_ram_gb")) or 16,
                        cloud_type=str(quote.get("cloud_type") or "ALL"),
                        max_price_per_hour=max_price,
                        metadata=spec_metadata,
                    )
                    run_spec = JobRunSpec(
                        job_id=job_id,
                        run_id=cur_run_id,
                        workload=job.get("kind") or "quant",
                        compute=compute_spec,
                        runner_config=runner_cfg,
                        extra_env=extra_env,
                    )

                runner = self._runner_factory(
                    on_event=_on_event,
                    on_handle=_on_handle,
                    on_lease_renew=lambda: self._renew_job_leases(job),
                    cancel_event=cancel_ev,
                )

                try:
                    outcome = runner.run(backend, run_spec)
                except PreemptedRun as exc:
                    end_ts = time.time()
                    with self._lock:
                        self._handles.pop(job_id, None)
                    if cancel_ev.is_set():
                        self._finalize_cancelled_attempt(job_id, cur_run_id, end_ts=end_ts)
                        return
                    preempted_handle = exc.handle or attempt_state["handle"]
                    acct_id = preempted_handle.account_id if preempted_handle is not None else None
                    inst_id = preempted_handle.instance_id if preempted_handle is not None else None

                    self._db.update_run(
                        cur_run_id,
                        status="preempted",
                        error=str(exc),
                        ended_at=end_ts,
                    )

                    cur_after = self._db.get_job(job_id)
                    if cancel_ev.is_set():
                        self._finalize_cancelled_attempt(job_id, None, end_ts=time.time())
                        return
                    if cur_after is not None and cur_after["status"] in TERMINAL_JOB_STATUSES:
                        return

                    if acct_id:
                        try:
                            backend.cooldown_account(
                                acct_id,
                                self._preemption_cooldown_s,
                                reason=str(exc),
                            )
                        except Exception:
                            log.warning("Failed to set cooldown for account %s", acct_id, exc_info=True)

                    if not attempt_state["preempted_emitted"]:
                        self.emit_and_persist(
                            job_id,
                            "lifecycle",
                            {
                                "kind": "lifecycle",
                                "stage": "preempted",
                                "run_id": cur_run_id,
                                "attempt": attempt,
                                "account_id": acct_id,
                                "instance_id": inst_id,
                                "msg": str(exc),
                            },
                            run_id=cur_run_id,
                            stage="preempted",
                        )

                    can_resume = supports_resume and resumes < self._max_preemption_resumes
                    pool_has_quota = False
                    if can_resume:
                        try:
                            pool_has_quota = bool(backend.quota_status().available)
                        except Exception:
                            pool_has_quota = False

                    if not can_resume or not pool_has_quota:
                        if not supports_resume:
                            reason = str(exc)
                        elif resumes >= self._max_preemption_resumes:
                            reason = f"Preempted after exhausting max resume attempts ({self._max_preemption_resumes})"
                        else:
                            reason = "Preempted and no eligible Colab accounts remain in pool"
                        ok_i, _, ev_i = self._db.transition_job_status_with_event(
                            job_id,
                            ("queued", "running", "interrupted"),
                            "interrupted",
                            event_kind="status",
                            event_payload={"status": "interrupted", "error": reason},
                            run_id=cur_run_id,
                            stage="preempted",
                            error=reason,
                        )
                        if ok_i and ev_i is not None:
                            self._bus.publish_threadsafe(job_id, ev_i)
                        return

                    resumes += 1
                    self.emit_and_persist(
                        job_id,
                        "lifecycle",
                        {
                            "kind": "lifecycle",
                            "stage": "resuming",
                            "attempt": attempt + 1,
                            "prev_run_id": cur_run_id,
                            "prev_account_id": acct_id,
                            "checkpoint_repo": ckpt_repo or None,
                            "checkpoint_prefix": ckpt_prefix if ckpt_repo else None,
                            "msg": f"Preempted on attempt {attempt}; resuming on next eligible account",
                        },
                        run_id=cur_run_id,
                        stage="resuming",
                    )
                    if self._preemption_backoff_s > 0:
                        if cancel_ev.wait(self._preemption_backoff_s):
                            self._finalize_cancelled_attempt(job_id, None, end_ts=time.time())
                            return
                    continue
                except QuotaExhaustedError as exc:
                    if cancel_ev.is_set():
                        self._finalize_cancelled_attempt(job_id, cur_run_id, end_ts=time.time())
                        return
                    if resumes > 0:
                        end_ts = time.time()
                        reason = f"Resumed attempt failed due to exhausted quota: {exc}"
                        self._db.update_run(cur_run_id, status="failed", error=str(exc), ended_at=end_ts)
                        ok_q, _, ev_q = self._db.transition_job_status_with_event(
                            job_id,
                            ("queued", "running", "interrupted"),
                            "interrupted",
                            event_kind="status",
                            event_payload={"status": "interrupted", "error": reason},
                            run_id=cur_run_id,
                            stage="preempted",
                            error=reason,
                        )
                        if ok_q and ev_q is not None:
                            self._bus.publish_threadsafe(job_id, ev_q)
                        return
                    raise

                end_ts = time.time()
                # Do not overwrite an explicit operator stop that already finalized the job.
                cur_job = self._db.get_job(job_id)
                if cur_job and cur_job["status"] in TERMINAL_JOB_STATUSES:
                    self._finalize_run_if_active(cur_run_id, status="stopped", ended_at=end_ts)
                    return

                if outcome.status == "complete":
                    final_result = outcome.result
                    event_payload: dict[str, Any] = {
                        "status": "completed",
                        "cost_usd": round(outcome.estimated_cost_usd, 4),
                        "provider": provider_name,
                    }
                    if is_catbench:
                        enriched = dict(outcome.result or {})
                        enriched["wall_seconds"] = round(outcome.wall_time_s)
                        enriched["cost_usd"] = round(outcome.estimated_cost_usd, 4)
                        enriched["provider"] = provider_name
                        if outcome.handle is not None and outcome.handle.gpu_type:
                            enriched["gpu_type"] = outcome.handle.gpu_type
                        has_all_artifacts = bool(
                            enriched.get("svg")
                            and enriched.get("python_source")
                            and enriched.get("svg_png_b64")
                            and enriched.get("python_png_b64")
                            and not enriched.get("python_error")
                        )
                        if self._catbench_store_fn is not None or has_all_artifacts:
                            store_fn = self._catbench_store_fn or persist_catbench_result
                            try:
                                receipt = store_fn(
                                    enriched,
                                    mirror_dir=self._catbench_mirror_dir,
                                    repo=self._catbench_dataset,
                                    hf_token=os.environ.get("HF_TOKEN", ""),
                                )
                                enriched["store_receipt"] = receipt
                            except Exception:
                                log.warning("Auto-store failed for CatBench job %s", job_id, exc_info=True)
                        final_result = enriched
                        event_payload["wall_seconds"] = enriched["wall_seconds"]

                    ok, _, ev = self._db.transition_job_status_with_event(
                        job_id,
                        ("queued", "running", "interrupted"),
                        "completed",
                        event_kind="status",
                        event_payload=event_payload,
                        run_id=cur_run_id,
                        stage="done",
                        result=final_result,
                        completed_at=end_ts,
                    )
                    if ok:
                        self._db.update_run(
                            cur_run_id,
                            status="completed",
                            actual_cost_usd=outcome.estimated_cost_usd,
                            result=final_result,
                            ended_at=end_ts,
                        )
                        if ev is not None:
                            self._bus.publish_threadsafe(job_id, ev)
                    else:
                        self._finalize_run_if_active(cur_run_id, status="stopped", ended_at=end_ts)
                elif outcome.status == "cancelled" or cancel_ev.is_set():
                    self._finalize_cancelled_attempt(
                        job_id,
                        cur_run_id,
                        end_ts=end_ts,
                        actual_cost_usd=outcome.estimated_cost_usd,
                    )
                else:
                    err_msg = outcome.error or f"Run ended with status {outcome.status}"
                    ok, _, ev = self._db.transition_job_status_with_event(
                        job_id,
                        ("queued", "running", "interrupted"),
                        "failed",
                        event_kind="status",
                        event_payload={"status": "failed", "error": err_msg},
                        run_id=cur_run_id,
                        stage="fatal",
                        error=err_msg,
                        result=outcome.result,
                        failed_at=end_ts,
                    )
                    if ok:
                        self._db.update_run(
                            cur_run_id,
                            status="failed",
                            error=err_msg,
                            actual_cost_usd=outcome.estimated_cost_usd,
                            result=outcome.result,
                            ended_at=end_ts,
                        )
                        if ev is not None:
                            self._bus.publish_threadsafe(job_id, ev)
                    else:
                        self._finalize_run_if_active(cur_run_id, status="stopped", ended_at=end_ts)
                break
        except Exception as exc:
            end_ts = time.time()
            if cancel_ev.is_set():
                self._finalize_cancelled_attempt(job_id, run_id, end_ts=end_ts)
                return
            err_msg = f"{type(exc).__name__}: {exc}"
            ok, _, ev = self._db.transition_job_status_with_event(
                job_id,
                ("queued", "running", "interrupted"),
                "failed",
                event_kind="status",
                event_payload={"status": "failed", "error": err_msg},
                run_id=run_id,
                stage="fatal",
                error=err_msg,
                failed_at=end_ts,
            )
            if ok:
                if run_id is not None:
                    self._db.update_run(run_id, status="failed", error=err_msg, ended_at=end_ts)
                if ev is not None:
                    self._bus.publish_threadsafe(job_id, ev)
            elif run_id is not None:
                self._finalize_run_if_active(run_id, status="stopped", ended_at=end_ts)
        finally:
            if run_id is not None:
                self._finalize_run_if_active(run_id, status="stopped")
            if job is not None:
                self._release_job_leases(job)
            with self._lock:
                self._handles.pop(job_id, None)
                self._cancels.pop(job_id, None)
                self._threads.pop(job_id, None)

    def wait_for_idle(self, timeout_s: float = 5.0) -> None:
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            with self._lock:
                threads = list(self._threads.values())
            alive = [t for t in threads if t.is_alive()]
            if not alive:
                return
            for t in alive:
                t.join(timeout=max(0.01, deadline - time.monotonic()))
