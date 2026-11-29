"""Background job executor bridging FastAPI job lifecycle to RemoteJobRunner."""
from __future__ import annotations

import logging
import os
import threading
import time
import uuid
from collections.abc import Callable
from typing import Any

from api.events import EventBus
from blockquant.db import TERMINAL_JOB_STATUSES, Database
from blockquant.orchestrator import JobRunSpec, RemoteJobRunner
from blockquant.planner import pod_price_cap
from blockquant.preflight import default_codebook_for_model
from blockquant.providers.base import ComputeBackend, ComputeSpec, InstanceHandle, PreemptedRun

log = logging.getLogger(__name__)

LEASE_TTL_S = 300.0


class JobExecutor:
    """Runs queued/approved jobs in background threads with cancellation and lease cleanup."""

    def __init__(
        self,
        *,
        db: Database,
        event_bus: EventBus,
        backends: dict[str, ComputeBackend],
        runner_factory: Callable[..., Any] | None = None,
    ) -> None:
        self._db = db
        self._bus = event_bus
        self._backends = backends
        self._runner_factory = runner_factory or self._default_runner_factory
        self._lock = threading.Lock()
        self._cancels: dict[str, threading.Event] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._handles: dict[str, InstanceHandle] = {}

    @staticmethod
    def _default_runner_factory(**kwargs) -> RemoteJobRunner:
        return RemoteJobRunner(**kwargs)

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
            cancel_ev = self._cancels.get(job_id)
            if cancel_ev is not None:
                cancel_ev.set()
            live_handle = self._handles.get(job_id)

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
                        ),
                    )
                )

        for provider_name, handle in handles_to_kill:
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
                cur_run = self._db.update_run(run["id"])
                if cur_run and cur_run.get("status") in ("provisioning", "bootstrapping", "running"):
                    self._db.update_run(
                        run["id"],
                        status="stopped",
                        error=reason or "Stopped by operator",
                        ended_at=now,
                    )
        if ok and ev is not None:
            self._bus.publish_threadsafe(job_id, ev)
        if final_job is not None:
            self._release_job_leases(final_job)
        return final_job, terminated, failed

    def _finalize_run_if_active(
        self,
        run_id: str,
        *,
        status: str = "stopped",
        ended_at: float | None = None,
    ) -> None:
        cur_run = self._db.update_run(run_id)
        if cur_run and cur_run.get("status") in ("provisioning", "bootstrapping", "running"):
            self._db.update_run(run_id, status=status, ended_at=ended_at or time.time())

    def _run_worker(self, job_id: str, cancel_ev: threading.Event) -> None:
        job: dict[str, Any] | None = None
        run_id: str | None = None
        try:
            job = self._db.get_job(job_id)
            if job is None:
                return
            provider_req = (job.get("provider_requested") or "").lower()
            provider_name = (job.get("provider_selected") or provider_req or "runpod").lower()
            if provider_req == "colab":
                # Hard invariant: explicit provider=colab can never execute on another backend.
                if provider_name != "colab":
                    now = time.time()
                    err = "Explicit provider='colab' cannot execute on RunPod"
                    self.update_status_atomic(
                        job_id,
                        status="failed",
                        payload={"error": err},
                        stage="fatal",
                        error=err,
                        failed_at=now,
                    )
                    return
            elif provider_name == "auto":
                provider_name = "runpod"

            backend = self._backends.get(provider_name)
            if backend is None:
                now = time.time()
                err = f"Compute backend {provider_name!r} is not configured"
                self.update_status_atomic(
                    job_id,
                    status="failed",
                    payload={"error": err},
                    stage="fatal",
                    error=err,
                    failed_at=now,
                )
                return

            if cancel_ev.is_set():
                return

            now = time.time()
            ok, _ = self._db.transition_job_status(job_id, {"queued"}, "running", started_at=now)
            if not ok or cancel_ev.is_set():
                return
            self.emit_and_persist(job_id, "status", {"status": "running", "provider": provider_name}, stage="init")

            existing_runs = self._db.list_runs(job_id)
            run_id = uuid.uuid4().hex[:16]
            quote = job.get("quote") or {}
            cfg = job.get("config") or {}
            gpu_count = int(cfg.get("gpu_count") or quote.get("gpu_count") or 1)
            self._db.create_run(
                {
                    "id": run_id,
                    "job_id": job_id,
                    "attempt": len(existing_runs) + 1,
                    "provider": provider_name,
                    "gpu_type": quote.get("gpu_type"),
                    "gpu_count": gpu_count,
                    "vram_gb": quote.get("vram_gb"),
                    "cloud_type": quote.get("cloud_type") or "ALL",
                    "estimated_cost_usd": quote.get("high_usd"),
                    "status": "provisioning",
                }
            )

            def _on_handle(handle: InstanceHandle) -> None:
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
                }
                if not is_terminal:
                    run_updates["status"] = "running"
                self._db.update_run(run_id, **run_updates)

            def _on_event(evt: dict[str, Any]) -> None:
                kind = str(evt.get("kind") or "log")
                stage = evt.get("stage")
                self.emit_and_persist(job_id, kind, evt, run_id=run_id, stage=stage)

            runner_cfg = dict(cfg)
            runner_cfg.setdefault("model_id", job["model_id"])
            runner_cfg.setdefault("variants", cfg.get("variants") or ["4.0"])
            cb = str(runner_cfg.get("codebook") or "").strip().lower()
            if not cb or cb == "auto":
                runner_cfg["codebook"] = default_codebook_for_model(bool(runner_cfg.get("is_moe", False)))
            if not runner_cfg.get("hf_token") and os.environ.get("HF_TOKEN"):
                runner_cfg["hf_token"] = os.environ["HF_TOKEN"]

            gpu_type_ids = list(dict.fromkeys(g for g in (quote.get("gpu_type"), quote.get("fallback_gpu_type")) if g))
            spec_metadata: dict[str, Any] = {}
            if gpu_type_ids:
                spec_metadata["gpu_type_ids"] = gpu_type_ids
            max_price = pod_price_cap(
                cfg.get("max_price"),
                cfg.get("size_gb"),
                gpu_count=gpu_count,
                sc=bool(cfg.get("sc")),
            )

            compute_spec = ComputeSpec(
                job_id=job_id,
                run_id=run_id,
                gpu_type=quote.get("gpu_type"),
                gpu_count=gpu_count,
                min_vram_gb=int(cfg.get("min_vram") or 24),
                min_disk_gb=int(quote.get("container_disk_gb") or 120),
                cloud_type=str(quote.get("cloud_type") or "ALL"),
                max_price_per_hour=max_price,
                metadata=spec_metadata,
            )
            run_spec = JobRunSpec(
                job_id=job_id,
                run_id=run_id,
                workload=job.get("kind") or "quant",
                compute=compute_spec,
                runner_config=runner_cfg,
            )

            runner = self._runner_factory(
                on_event=_on_event,
                on_handle=_on_handle,
                on_lease_renew=lambda: self._renew_job_leases(job),
                cancel_event=cancel_ev,
            )
            outcome = runner.run(backend, run_spec)
            end_ts = time.time()
            # Do not overwrite an explicit operator stop that already finalized the job.
            cur_job = self._db.get_job(job_id)
            if cur_job and cur_job["status"] in TERMINAL_JOB_STATUSES:
                self._finalize_run_if_active(run_id, status="stopped", ended_at=end_ts)
                return

            if outcome.status == "complete":
                ok, _, ev = self._db.transition_job_status_with_event(
                    job_id,
                    ("queued", "running", "interrupted"),
                    "completed",
                    event_kind="status",
                    event_payload={"status": "completed", "cost_usd": outcome.estimated_cost_usd},
                    run_id=run_id,
                    stage="done",
                    result=outcome.result,
                    completed_at=end_ts,
                )
                if ok:
                    self._db.update_run(
                        run_id,
                        status="completed",
                        actual_cost_usd=outcome.estimated_cost_usd,
                        result=outcome.result,
                        ended_at=end_ts,
                    )
                    if ev is not None:
                        self._bus.publish_threadsafe(job_id, ev)
                else:
                    self._finalize_run_if_active(run_id, status="stopped", ended_at=end_ts)
            elif outcome.status == "cancelled":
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
                self._finalize_run_if_active(run_id, status="stopped", ended_at=end_ts)
                if ok:
                    self._db.update_run(run_id, actual_cost_usd=outcome.estimated_cost_usd)
                    if ev is not None:
                        self._bus.publish_threadsafe(job_id, ev)
            else:
                err_msg = outcome.error or f"Run ended with status {outcome.status}"
                ok, _, ev = self._db.transition_job_status_with_event(
                    job_id,
                    ("queued", "running", "interrupted"),
                    "failed",
                    event_kind="status",
                    event_payload={"status": "failed", "error": err_msg},
                    run_id=run_id,
                    stage="fatal",
                    error=err_msg,
                    result=outcome.result,
                    failed_at=end_ts,
                )
                if ok:
                    self._db.update_run(
                        run_id,
                        status="failed",
                        error=err_msg,
                        actual_cost_usd=outcome.estimated_cost_usd,
                        result=outcome.result,
                        ended_at=end_ts,
                    )
                    if ev is not None:
                        self._bus.publish_threadsafe(job_id, ev)
                else:
                    self._finalize_run_if_active(run_id, status="stopped", ended_at=end_ts)
        except PreemptedRun as exc:
            end_ts = time.time()
            ok, _, ev = self._db.transition_job_status_with_event(
                job_id,
                ("queued", "running", "interrupted"),
                "interrupted",
                event_kind="status",
                event_payload={"status": "interrupted", "error": str(exc)},
                run_id=run_id,
                stage="preempted",
                error=str(exc),
            )
            if ok:
                if run_id is not None:
                    self._db.update_run(run_id, status="preempted", error=str(exc), ended_at=end_ts)
                if ev is not None:
                    self._bus.publish_threadsafe(job_id, ev)
            elif run_id is not None:
                self._finalize_run_if_active(run_id, status="stopped", ended_at=end_ts)
        except Exception as exc:
            end_ts = time.time()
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
