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

        for run in active_runs:
            self._db.update_run(run["id"], status="stopped", error=reason or "Stopped by operator", ended_at=now)

        updated = self.update_status_atomic(
            job_id,
            status="stopped",
            payload={"stopped_by": stopped_by, "reason": reason},
            stage="done",
            stopped_by=stopped_by or None,
            stopped_at=now,
            error=reason or "Stopped by operator",
        )
        assert updated is not None
        self._release_job_leases(updated)
        return updated, terminated, failed

    def _run_worker(self, job_id: str, cancel_ev: threading.Event) -> None:
        job = self._db.get_job(job_id)
        if job is None:
            return
        provider_name = (job.get("provider_selected") or job.get("provider_requested") or "runpod").lower()
        if provider_name == "auto":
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
            self._release_job_leases(job)
            return

        now = time.time()
        self._db.transition_job_status(job_id, {"queued"}, "running", started_at=now)
        self.emit_and_persist(job_id, "status", {"status": "running", "provider": provider_name}, stage="init")

        existing_runs = self._db.list_runs(job_id)
        run_id = uuid.uuid4().hex[:16]
        quote = job.get("quote") or {}
        cfg = job.get("config") or {}
        run = self._db.create_run(
            {
                "id": run_id,
                "job_id": job_id,
                "attempt": len(existing_runs) + 1,
                "provider": provider_name,
                "gpu_type": quote.get("gpu_type"),
                "gpu_count": int(cfg.get("gpu_count") or quote.get("gpu_count") or 1),
                "vram_gb": quote.get("vram_gb"),
                "cloud_type": quote.get("cloud_type") or "ALL",
                "estimated_cost_usd": quote.get("high_usd"),
                "status": "provisioning",
            }
        )

        def _on_handle(handle: InstanceHandle) -> None:
            with self._lock:
                self._handles[job_id] = handle
            self._db.update_run(
                run_id,
                instance_id=handle.instance_id,
                gpu_type=handle.gpu_type,
                gpu_count=handle.gpu_count,
                vram_gb=handle.vram_gb,
                cost_per_hour=handle.cost_per_hour,
                account_id=handle.account_id,
                cloud_type=handle.metadata.get("cloud_type"),
                status="running",
            )

        def _on_event(evt: dict[str, Any]) -> None:
            kind = str(evt.get("kind") or "log")
            stage = evt.get("stage")
            self.emit_and_persist(job_id, kind, evt, run_id=run_id, stage=stage)

        runner_cfg = dict(cfg)
        runner_cfg.setdefault("model_id", job["model_id"])
        runner_cfg.setdefault("variants", cfg.get("variants") or ["4.0"])
        if not runner_cfg.get("hf_token") and os.environ.get("HF_TOKEN"):
            runner_cfg["hf_token"] = os.environ["HF_TOKEN"]

        compute_spec = ComputeSpec(
            job_id=job_id,
            run_id=run_id,
            gpu_type=quote.get("gpu_type"),
            gpu_count=int(cfg.get("gpu_count") or 1),
            min_vram_gb=int(cfg.get("min_vram") or 24),
            min_disk_gb=int(quote.get("container_disk_gb") or 120),
            cloud_type=str(quote.get("cloud_type") or "ALL"),
        )
        run_spec = JobRunSpec(
            job_id=job_id,
            run_id=run_id,
            workload=job.get("kind") or "quant",
            compute=compute_spec,
            runner_config=runner_cfg,
        )

        try:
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
                return

            if outcome.status == "complete":
                self._db.update_run(
                    run_id,
                    status="completed",
                    actual_cost_usd=outcome.estimated_cost_usd,
                    result=outcome.result,
                    ended_at=end_ts,
                )
                self.update_status_atomic(
                    job_id,
                    status="completed",
                    payload={"cost_usd": outcome.estimated_cost_usd},
                    run_id=run_id,
                    stage="done",
                    result=outcome.result,
                    completed_at=end_ts,
                )
            elif outcome.status == "cancelled":
                self._db.update_run(run_id, status="stopped", actual_cost_usd=outcome.estimated_cost_usd, ended_at=end_ts)
                self.update_status_atomic(
                    job_id,
                    status="stopped",
                    run_id=run_id,
                    stage="done",
                    stopped_at=end_ts,
                )
            else:
                err_msg = outcome.error or f"Run ended with status {outcome.status}"
                self._db.update_run(
                    run_id,
                    status="failed",
                    error=err_msg,
                    actual_cost_usd=outcome.estimated_cost_usd,
                    result=outcome.result,
                    ended_at=end_ts,
                )
                self.update_status_atomic(
                    job_id,
                    status="failed",
                    payload={"error": err_msg},
                    run_id=run_id,
                    stage="fatal",
                    error=err_msg,
                    result=outcome.result,
                    failed_at=end_ts,
                )
        except PreemptedRun as exc:
            end_ts = time.time()
            self._db.update_run(run_id, status="preempted", error=str(exc), ended_at=end_ts)
            self.update_status_atomic(
                job_id,
                status="interrupted",
                payload={"error": str(exc)},
                run_id=run_id,
                stage="preempted",
                error=str(exc),
            )
        except Exception as exc:
            end_ts = time.time()
            cur_job = self._db.get_job(job_id)
            if cur_job and cur_job["status"] not in TERMINAL_JOB_STATUSES:
                err_msg = f"{type(exc).__name__}: {exc}"
                self._db.update_run(run_id, status="failed", error=err_msg, ended_at=end_ts)
                self.update_status_atomic(
                    job_id,
                    status="failed",
                    payload={"error": err_msg},
                    run_id=run_id,
                    stage="fatal",
                    error=err_msg,
                    failed_at=end_ts,
                )
        finally:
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
