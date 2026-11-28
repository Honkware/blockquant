"""Integration tests for the BlockQuant FastAPI control plane."""
from __future__ import annotations

import json
import threading
import time
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from api.main import app as module_app
from api.main import create_app
from blockquant.orchestrator import RunOutcome
from blockquant.providers.base import (
    BackendCapabilities,
    ComputeBackend,
    ComputeSpec,
    ExecResult,
    InstanceHandle,
    LogChunk,
    QuotaStatus,
)


class _FakeControlBackend(ComputeBackend):
    name = "runpod"

    def __init__(self, balance: float = 25.0):
        self.balance = balance
        self.terminated: list[str] = []

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name="runpod",
            max_gpu_count=4,
            supports_ssh=True,
            supports_spot_resume=False,
            supports_disk_sizing=True,
            gpu_tiers=("24GB", "48GB"),
            billing_unit="usd",
        )

    def quota_status(self) -> QuotaStatus:
        return QuotaStatus(
            provider="runpod",
            available=True,
            unit="usd",
            balance=self.balance,
            rate_per_hour=0.45,
            details={"current_spend_per_hr": 0.45, "region": "us"},
        )

    def list_gpu_types(self, gpu_count: int = 1) -> list[dict[str, Any]]:
        return [
            {
                "id": "NVIDIA GeForce RTX 4090",
                "displayName": "RTX 4090",
                "memoryInGb": 24,
                "communityPrice": 0.59,
                "securePrice": 0.69,
                "lowestPrice": {"stockStatus": "High"},
            }
        ]

    def provision(self, spec: ComputeSpec) -> InstanceHandle:
        return InstanceHandle(backend="runpod", instance_id="pod-fake-1", gpu_type="NVIDIA GeForce RTX 4090", vram_gb=24, cost_per_hour=0.59)

    def wait_ready(self, handle: InstanceHandle, timeout_s: int = 600) -> InstanceHandle:
        return handle

    def is_alive(self, handle: InstanceHandle) -> bool:
        return True

    def heartbeat(self, handle: InstanceHandle) -> None:
        return None

    def exec(self, handle: InstanceHandle, cmd: str, timeout_s: int = 300, env=None) -> ExecResult:
        return ExecResult(stdout="", stderr="", code=0)

    def spawn_detached(self, handle: InstanceHandle, cmd: str, log_path: str, pid_path: str, env=None) -> int | None:
        return 1234

    def upload_bytes(self, handle: InstanceHandle, data: bytes, remote_path: str, mode=None) -> None:
        return None

    def download_bytes(self, handle: InstanceHandle, remote_path: str) -> bytes:
        return b"{}"

    def tail_log(self, handle: InstanceHandle, log_path: str, offset_bytes: int = 0) -> LogChunk:
        return LogChunk(text="", next_offset=offset_bytes)

    def terminate(self, handle: InstanceHandle) -> bool:
        self.terminated.append(handle.instance_id)
        return True


def _make_fake_runner_factory(*, hold_event: threading.Event | None = None, fail_oom: bool = False):
    def _factory(*, on_event=None, on_handle=None, on_lease_renew=None, cancel_event=None):
        class _Runner:
            def run(self, backend, spec):
                h = backend.provision(spec.compute)
                if on_handle:
                    on_handle(h)
                if on_event:
                    on_event({"kind": "progress", "stage": "quantize", "variant": "4.0", "pct": 50})
                if hold_event is not None:
                    while not hold_event.is_set() and not (cancel_event and cancel_event.is_set()):
                        time.sleep(0.01)
                if cancel_event is not None and cancel_event.is_set():
                    return RunOutcome(status="cancelled", handle=h)
                if fail_oom:
                    return RunOutcome(
                        status="failed",
                        handle=h,
                        error="CUDA out of memory",
                        result={"status": "failed", "outputs": [{"variant": "4.0", "hf_repo_id": "Honkware/M-exl3-4.0bpw"}]},
                    )
                return RunOutcome(
                    status="complete",
                    handle=h,
                    result={"status": "complete", "outputs": [{"variant": "4.0", "hf_repo_id": "Honkware/M-exl3-4.0bpw"}]},
                    estimated_cost_usd=0.12,
                )

        return _Runner()

    return _factory


def _auth(tok: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {tok}"}


def test_module_level_app_liveness():
    with TestClient(module_app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"


def test_auth_fail_closed_role_separation_and_health_balance_redaction():
    backend = _FakeControlBackend(balance=77.25)

    # Empty tokens fail closed with 503 on protected routes.
    unconfigured = create_app(db_path=":memory:", api_token="", admin_token="", backends={"runpod": backend})
    with TestClient(unconfigured) as client:
        assert client.get("/api/v1/settings").status_code == 503
        assert client.patch("/api/v1/settings", json={"paused": True}).status_code == 503

    app = create_app(
        db_path=":memory:",
        api_token="api-secret-token",
        admin_token="admin-secret-token",
        backends={"runpod": backend},
    )
    with TestClient(app) as client:
        # Missing/wrong token rejected with 401.
        assert client.get("/api/v1/settings").status_code == 401
        assert client.get("/api/v1/settings", headers=_auth("wrong")).status_code == 401

        # Regular API token reads settings, rejected with 403 on admin PATCH.
        assert client.get("/api/v1/settings", headers=_auth("api-secret-token")).status_code == 200
        assert client.patch(
            "/api/v1/settings",
            headers=_auth("api-secret-token"),
            json={"paused": True},
        ).status_code == 403

        # Admin token succeeds on PATCH and rejects unknown fields with 422.
        r = client.patch(
            "/api/v1/settings",
            headers=_auth("admin-secret-token"),
            json={"paused": True, "max_variants": 10},
        )
        assert r.status_code == 200
        assert r.json()["paused"] is True and r.json()["max_variants"] == 10
        assert client.patch(
            "/api/v1/settings",
            headers=_auth("admin-secret-token"),
            json={"unknown_key": 1},
        ).status_code == 422

        # Health redacts financial balances for anonymous and regular API callers, exposes for admin.
        h_anon = client.get("/api/v1/health").json()
        assert h_anon["providers"]["runpod"]["available"] is True
        assert h_anon["providers"]["runpod"]["balance"] is None
        assert h_anon["providers"]["runpod"]["rate_per_hour"] is None
        assert "current_spend_per_hr" not in h_anon["providers"]["runpod"]["details"]

        h_api = client.get("/api/v1/health", headers=_auth("api-secret-token")).json()
        assert h_api["providers"]["runpod"]["balance"] is None

        h_admin = client.get("/api/v1/health", headers=_auth("admin-secret-token")).json()
        assert h_admin["providers"]["runpod"]["balance"] == 77.25
        assert h_admin["providers"]["runpod"]["rate_per_hour"] == 0.45


def test_preflight_and_quote_endpoints():
    backend = _FakeControlBackend(balance=25.0)
    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"runpod": backend},
        preflight_fn=lambda model_id, **kw: {
            "model_id": model_id,
            "exists": True,
            "arch": "Qwen2ForCausalLM",
            "arch_supported": True,
            "size_gb": 15.2,
            "is_moe": False,
        },
    )
    with TestClient(app) as client:
        pf = client.post(
            "/api/v1/preflight",
            headers=_auth("api-tok"),
            json={"model_id": "Qwen/Qwen2.5-7B-Instruct"},
        )
        assert pf.status_code == 200
        assert pf.json()["size_gb"] == 15.2

        q_auto = client.post(
            "/api/v1/quote",
            headers=_auth("api-tok"),
            json={"model_id": "Qwen/Qwen2.5-7B-Instruct", "variants": ["4.0", "5.0"], "provider": "auto"},
        )
        assert q_auto.status_code == 200
        body = q_auto.json()
        assert body["provider_selected"] == "runpod"
        assert body["fallback_to_runpod"] is True
        assert body["requires_runpod_spend_ack"] is True
        assert body["gpu_type"] == "NVIDIA GeForce RTX 4090"

        q_colab = client.post(
            "/api/v1/quote",
            headers=_auth("api-tok"),
            json={"model_id": "Qwen/Qwen2.5-7B-Instruct", "variants": "4.0", "provider": "colab", "size_gb": 15.2},
        )
        assert q_colab.status_code == 200
        assert q_colab.json()["eligible"] is False
        assert q_colab.json()["provider_selected"] is None


def test_job_lifecycle_approve_run_metadata_deny_cancel_stop_retry_and_leases():
    backend = _FakeControlBackend()
    hold = threading.Event()
    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"runpod": backend},
        runner_factory=_make_fake_runner_factory(hold_event=hold),
    )
    with TestClient(app) as client:
        # Variant cap > 12 rejected with 422.
        too_many = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={"model_id": "Qwen/Qwen2.5-7B-Instruct", "variants": [f"{1.0 + i * 0.25:.2f}" for i in range(13)]},
        )
        assert too_many.status_code == 422

        # Explicit provider=colab returns 503 when unavailable.
        colab_req = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={"model_id": "Qwen/Qwen2.5-7B-Instruct", "variants": ["4.0"], "provider": "colab"},
        )
        assert colab_req.status_code == 503

        # Create pending job with provider=auto (falls back to RunPod, requires ack on approve).
        created = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "provider": "auto",
                "requester_id": "user-1",
                "size_gb": 15.2,
            },
        )
        assert created.status_code == 201
        job_id = created.json()["id"]
        assert created.json()["status"] == "pending_approval"

        # Patch Discord metadata + check stale query.
        pm = client.patch(
            f"/api/v1/jobs/{job_id}/metadata",
            headers=_auth("api-tok"),
            json={"channel_id": "ch-9", "card_message_id": "msg-1"},
        )
        assert pm.status_code == 200
        assert pm.json()["metadata"]["channel_id"] == "ch-9"

        # Approve without ack_runpod_spend rejected (409), and API token rejected (403).
        assert client.post(f"/api/v1/jobs/{job_id}/approve", headers=_auth("api-tok")).status_code == 403
        assert client.post(f"/api/v1/jobs/{job_id}/approve", headers=_auth("adm-tok"), json={}).status_code == 409

        # Approve with ack_runpod_spend starts execution; second approve gets 409.
        ok_app = client.post(
            f"/api/v1/jobs/{job_id}/approve",
            headers=_auth("adm-tok"),
            json={"approved_by": "admin-1", "ack_runpod_spend": True},
        )
        assert ok_app.status_code == 200
        assert ok_app.json()["status"] == "queued"
        assert client.post(
            f"/api/v1/jobs/{job_id}/approve",
            headers=_auth("adm-tok"),
            json={"ack_runpod_spend": True},
        ).status_code == 409

        # Release runner and wait for completion.
        hold.set()
        app.state.executor.wait_for_idle(timeout_s=5.0)
        done = client.get(f"/api/v1/jobs/{job_id}", headers=_auth("api-tok")).json()
        assert done["status"] == "completed"
        assert len(done["runs"]) == 1
        assert done["runs"][0]["instance_id"] == "pod-fake-1"

        # Cancel & Deny on pending jobs.
        j_cancel = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={"model_id": "Qwen/Qwen2.5-7B-Instruct", "variants": ["4.0"], "provider": "runpod"},
        ).json()["id"]
        assert client.post(f"/api/v1/jobs/{j_cancel}/cancel", headers=_auth("api-tok")).json()["status"] == "cancelled"

        j_deny = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={"model_id": "Qwen/Qwen2.5-7B-Instruct", "variants": ["4.0"], "provider": "runpod"},
        ).json()["id"]
        assert client.post(f"/api/v1/jobs/{j_deny}/deny", headers=_auth("adm-tok")).json()["status"] == "rejected"

        # Quanter single-slot lease + Stop terminating active instance.
        hold.clear()
        q1 = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "provider": "runpod",
                "requester_id": "quanter-7",
                "is_quanter": True,
            },
        )
        assert q1.status_code == 201
        q1_id = q1.json()["id"]

        # Second concurrent job by same quanter blocked with 409.
        q2 = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["5.0"],
                "provider": "runpod",
                "requester_id": "quanter-7",
                "is_quanter": True,
            },
        )
        assert q2.status_code == 409

        # Wait briefly for worker to record handle, then stop.
        for _ in range(50):
            if client.get(f"/api/v1/jobs/{q1_id}", headers=_auth("api-tok")).json()["runs"]:
                break
            time.sleep(0.01)
        stopped = client.post(f"/api/v1/jobs/{q1_id}/stop", headers=_auth("api-tok"), json={"stopped_by": "op"})
        assert stopped.status_code == 200
        assert stopped.json()["job"]["status"] == "stopped"
        assert "pod-fake-1" in stopped.json()["terminated_instances"]
        app.state.executor.wait_for_idle(timeout_s=5.0)

        # Paused setting blocks new job submissions with 409.
        client.patch("/api/v1/settings", headers=_auth("adm-tok"), json={"paused": True})
        assert client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={"model_id": "Qwen/Qwen2.5-7B-Instruct", "variants": ["4.0"], "provider": "runpod"},
        ).status_code == 409


def test_retry_bumps_vram_on_oom_and_keeps_only_failed_variants():
    backend = _FakeControlBackend()
    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"runpod": backend},
        runner_factory=_make_fake_runner_factory(fail_oom=True),
    )
    with TestClient(app) as client:
        j = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0", "5.0"],
                "provider": "runpod",
                "auto_start": True,
                "min_vram": 24,
            },
        )
        assert j.status_code == 201
        job_id = j.json()["id"]
        app.state.executor.wait_for_idle(timeout_s=5.0)

        retried = client.post(f"/api/v1/jobs/{job_id}/retry", headers=_auth("api-tok"))
        assert retried.status_code == 201
        rbody = retried.json()
        assert rbody["retry_of"] == job_id
        assert rbody["config"]["variants"] == ["5.0"]
        assert rbody["config"]["min_vram"] == 32  # bumped from 24 -> 32 on OOM

        # Second retry on same parent rejected with 409.
        assert client.post(f"/api/v1/jobs/{job_id}/retry", headers=_auth("api-tok")).status_code == 409


@pytest.mark.asyncio
async def test_sse_events_last_event_id_replay_live_push_and_terminal_close():
    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={},
        sse_keepalive_s=0.03,
    )
    db = app.state.db
    executor = app.state.executor
    db.create_job({"id": "job-sse", "model_id": "Qwen/Qwen2.5-7B-Instruct", "status": "running"})
    e1 = executor.emit_and_persist("job-sse", "progress", {"pct": 10}, stage="quantize")
    e2 = executor.emit_and_persist("job-sse", "progress", {"pct": 40}, stage="quantize")

    # Schedule a live progress event and terminal status event after at least one keepalive ping.
    def _push_later():
        time.sleep(0.15)
        executor.emit_and_persist("job-sse", "progress", {"pct": 90}, stage="quantize")
        db.update_job("job-sse", status="completed")
        executor.emit_and_persist("job-sse", "status", {"status": "completed"}, stage="done")

    t = threading.Thread(target=_push_later, daemon=True)
    t.start()

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        async with client.stream(
            "GET",
            "/api/v1/jobs/job-sse/events",
            headers={**_auth("api-tok"), "Last-Event-ID": str(e1["id"])},
        ) as resp:
            assert resp.status_code == 200
            assert resp.headers["content-type"].startswith("text/event-stream")
            raw_lines = [line async for line in resp.aiter_lines()]

    t.join(timeout=2.0)
    data_events = [json.loads(line[6:]) for line in raw_lines if line.startswith("data: ")]
    ids = [ev["id"] for ev in data_events]
    # Replayed strictly after e1 (so e2 onward), plus live progress & terminal status, deduplicated.
    assert e1["id"] not in ids
    assert e2["id"] in ids
    assert ids == sorted(set(ids))
    assert data_events[-1]["payload"]["status"] == "completed"
    # Keepalive ping fired during the 80ms gap with 50ms keepalive.
    assert any(line == ": ping" for line in raw_lines)
