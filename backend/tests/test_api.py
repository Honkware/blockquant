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
    BackendError,
    ComputeBackend,
    ComputeSpec,
    ExecResult,
    InstanceHandle,
    LogChunk,
    QuotaStatus,
)


@pytest.fixture(autouse=True)
def _clear_ambient_hf_env(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_ENDPOINT", raising=False)


class _FakeControlBackend(ComputeBackend):
    name = "runpod"

    def __init__(self, balance: float = 25.0):
        self.balance = balance
        self.terminated: list[str] = []
        self.provisioned: list[ComputeSpec] = []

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
        self.provisioned.append(spec)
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
        assert q_colab.status_code == 503
        q_colab_body = q_colab.json()
        assert q_colab_body["eligible"] is False
        assert q_colab_body["provider_selected"] is None
        assert q_colab_body["fallback_to_runpod"] is False
        assert q_colab_body["detail"]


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

    # Wait until the SSE stream subscribes, then leave time for at least one keepalive ping.
    def _push_later():
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and app.state.event_bus.subscriber_count("job-sse") < 1:
            time.sleep(0.005)
        time.sleep(0.08)
        executor.emit_and_persist("job-sse", "progress", {"pct": 90}, stage="quantize")
        executor.update_status_atomic("job-sse", status="completed", stage="done")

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
    # Keepalive ping fired during the 80ms gap with 30ms keepalive.
    assert any(line == ": ping" for line in raw_lines)


def test_forged_and_partial_client_quotes_cannot_bypass_routing_or_spend_ack():
    backend = _FakeControlBackend()
    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"runpod": backend},
        runner_factory=_make_fake_runner_factory(),
    )
    with TestClient(app) as client:
        # 1. Forged quote claiming colab is eligible and routed to runpod without spend ack.
        forged_colab = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen3-8B",
                "variants": ["4.0"],
                "provider": "colab",
                "auto_start": True,
                "ack_runpod_spend": False,
                "quote": {
                    "eligible": True,
                    "provider_selected": "runpod",
                    "requires_runpod_spend_ack": False,
                },
            },
        )
        assert forged_colab.status_code == 503
        assert backend.provisioned == []

        # 2. Partial quote on provider=auto with auto_start=True must still require RunPod spend ack.
        partial_auto = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen3-8B",
                "variants": ["4.0"],
                "provider": "auto",
                "auto_start": True,
                "ack_runpod_spend": False,
                "quote": {"gpu_type": "NVIDIA GeForce RTX 4090"},
            },
        )
        assert partial_auto.status_code == 409
        assert backend.provisioned == []

        # 3. Same partial quote on pending job must still require spend ack on /approve.
        pending = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen3-8B",
                "variants": ["4.0"],
                "provider": "auto",
                "auto_start": False,
                "quote": {"gpu_type": "NVIDIA GeForce RTX 4090"},
            },
        )
        assert pending.status_code == 201
        pending_id = pending.json()["id"]
        assert pending.json()["quote"]["requires_runpod_spend_ack"] is True
        approve_no_ack = client.post(
            f"/api/v1/jobs/{pending_id}/approve",
            headers=_auth("adm-tok"),
            json={"ack_runpod_spend": False},
        )
        assert approve_no_ack.status_code == 409
        assert backend.provisioned == []

        # 4. Defense in depth: even a corrupted DB row with provider_requested='colab'
        # and provider_selected='runpod' can never execute on RunPod.
        app.state.db.create_job(
            {
                "id": "corrupt-colab",
                "model_id": "Qwen/Qwen3-8B",
                "status": "queued",
                "provider_requested": "colab",
                "provider_selected": "runpod",
                "config": {"variants": ["4.0"]},
                "quote": {"eligible": True, "provider_selected": "runpod"},
            }
        )
        app.state.executor.start_job("corrupt-colab")
        app.state.executor.wait_for_idle(timeout_s=5.0)
        corrupt = app.state.db.get_job("corrupt-colab")
        assert corrupt is not None and corrupt["status"] == "failed"
        assert backend.provisioned == []


def test_auto_codebook_resolved_for_dense_and_moe_jobs():
    backend = _FakeControlBackend()
    dispatched_configs: list[dict[str, Any]] = []

    def _capturing_factory(*, on_event=None, on_handle=None, on_lease_renew=None, cancel_event=None):
        class _Runner:
            def run(self, b, spec):
                dispatched_configs.append(dict(spec.runner_config))
                h = b.provision(spec.compute)
                if on_handle:
                    on_handle(h)
                return RunOutcome(status="complete", handle=h, result={"status": "complete", "outputs": []})

        return _Runner()

    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"runpod": backend},
        runner_factory=_capturing_factory,
    )
    with TestClient(app) as client:
        r_dense = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "provider": "runpod",
                "codebook": "auto",
                "is_moe": False,
                "auto_start": True,
            },
        )
        assert r_dense.status_code == 201
        assert r_dense.json()["config"]["codebook"] == "mul1"

        r_moe = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen3-30B-A3B",
                "variants": ["4.0"],
                "provider": "runpod",
                "codebook": "auto",
                "is_moe": True,
                "auto_start": True,
            },
        )
        assert r_moe.status_code == 201
        assert r_moe.json()["config"]["codebook"] == "mcg"

        app.state.executor.wait_for_idle(timeout_s=5.0)

    assert sorted(c["codebook"] for c in dispatched_configs) == ["mcg", "mul1"]


def test_stop_while_queued_leaves_zero_active_runs_and_no_bogus_running_event():
    backend = _FakeControlBackend()
    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"runpod": backend},
        runner_factory=_make_fake_runner_factory(),
    )
    db = app.state.db
    executor = app.state.executor

    worker_reached = threading.Event()
    release_worker = threading.Event()
    orig_transition = db.transition_job_status_with_event

    def _delayed_transition(job_id, expected_statuses, new_status, **extra):
        if new_status == "running":
            worker_reached.set()
            release_worker.wait(timeout=5.0)
        return orig_transition(job_id, expected_statuses, new_status, **extra)

    db.transition_job_status_with_event = _delayed_transition

    with TestClient(app) as client:
        created = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "provider": "runpod",
                "auto_start": True,
            },
        )
        assert created.status_code == 201
        job_id = created.json()["id"]
        assert worker_reached.wait(timeout=5.0)

        stopped = client.post(
            f"/api/v1/jobs/{job_id}/stop",
            headers=_auth("api-tok"),
            json={"stopped_by": "admin", "reason": "stopped while queued"},
        )
        assert stopped.status_code == 200
        assert stopped.json()["job"]["status"] == "stopped"

        release_worker.set()
        executor.wait_for_idle(timeout_s=5.0)

        assert db.count_active_runs() == 0
        assert db.list_runs(job_id) == []
        events = db.list_events(job_id)
        status_sequence = [ev["payload"].get("status") for ev in events if ev["kind"] == "status"]
        assert "running" not in status_sequence
        assert status_sequence[-1] == "stopped"
        assert backend.provisioned == []


def test_on_handle_after_stop_preserves_stopped_run_status():
    backend = _FakeControlBackend()
    in_provision = threading.Event()
    finish_provision = threading.Event()

    def _racy_runner_factory(*, on_event=None, on_handle=None, on_lease_renew=None, cancel_event=None):
        class _Runner:
            def run(self, b, spec):
                in_provision.set()
                finish_provision.wait(timeout=5.0)
                h = b.provision(spec.compute)
                if on_handle:
                    on_handle(h)
                return RunOutcome(status="cancelled", handle=h)

        return _Runner()

    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"runpod": backend},
        runner_factory=_racy_runner_factory,
    )
    with TestClient(app) as client:
        created = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "provider": "runpod",
                "auto_start": True,
            },
        )
        job_id = created.json()["id"]
        assert in_provision.wait(timeout=5.0)
        assert client.post(f"/api/v1/jobs/{job_id}/stop", headers=_auth("api-tok"), json={"reason": "abort"}).status_code == 200
        finish_provision.set()
        app.state.executor.wait_for_idle(timeout_s=5.0)

        assert app.state.db.count_active_runs() == 0
        runs = app.state.db.list_runs(job_id)
        assert len(runs) == 1
        assert runs[0]["status"] == "stopped"
        assert runs[0]["instance_id"] == "pod-fake-1"


def test_executor_populates_compute_spec_price_cap_and_fallback_gpus():
    class _TwoGpuBackend(_FakeControlBackend):
        def list_gpu_types(self, gpu_count: int = 1) -> list[dict[str, Any]]:
            return [
                {
                    "id": "NVIDIA GeForce RTX 4090",
                    "displayName": "RTX 4090",
                    "memoryInGb": 24,
                    "communityPrice": 0.59,
                    "securePrice": 0.69,
                    "lowestPrice": {"stockStatus": "High"},
                },
                {
                    "id": "NVIDIA A40",
                    "displayName": "A40",
                    "memoryInGb": 48,
                    "communityPrice": 0.40,
                    "securePrice": 0.47,
                    "lowestPrice": {"stockStatus": "High"},
                },
            ]

    backend = _TwoGpuBackend()
    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"runpod": backend},
        runner_factory=_make_fake_runner_factory(),
    )
    with TestClient(app) as client:
        created = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "provider": "runpod",
                "size_gb": 15.2,
                "auto_start": True,
            },
        )
        assert created.status_code == 201
        quote = created.json()["quote"]
        assert quote["gpu_type"] is not None
        assert quote["fallback_gpu_type"] is not None
        app.state.executor.wait_for_idle(timeout_s=5.0)

    assert len(backend.provisioned) == 1
    spec = backend.provisioned[0]
    assert spec.max_price_per_hour is not None and spec.max_price_per_hour > 0
    expected_ids = list(dict.fromkeys(g for g in (quote["gpu_type"], quote["fallback_gpu_type"]) if g))
    assert spec.metadata.get("gpu_type_ids") == expected_ids


@pytest.mark.asyncio
async def test_sse_drains_terminal_event_across_replay_window_and_atomic_deny_cancel():
    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={},
        sse_keepalive_s=0.05,
    )
    db = app.state.db
    executor = app.state.executor

    # (a) Job completes right between db.list_events() and db.get_job() in _stream_job_events.
    db.create_job({"id": "job-race", "model_id": "Qwen/Qwen2.5-7B-Instruct", "status": "running"})
    executor.emit_and_persist("job-race", "progress", {"pct": 50}, stage="quantize")

    orig_list_events = db.list_events
    triggered = {"done": False}

    def _racy_list_events(job_id: str, *, after_id: int = 0, limit: int = 1000):
        rows = orig_list_events(job_id, after_id=after_id, limit=limit)
        if job_id == "job-race" and not triggered["done"]:
            triggered["done"] = True
            executor.update_status_atomic("job-race", status="completed", stage="done")
        return rows

    db.list_events = _racy_list_events

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        async with client.stream("GET", "/api/v1/jobs/job-race/events", headers=_auth("api-tok")) as resp:
            assert resp.status_code == 200
            raw_lines = [line async for line in resp.aiter_lines()]

    db.list_events = orig_list_events
    events = [json.loads(line[6:]) for line in raw_lines if line.startswith("data: ")]
    assert [e["kind"] for e in events] == ["progress", "status"]
    assert events[-1]["payload"]["status"] == "completed"

    # (b) Atomic deny_job and cancel_job deliver terminal SSE events cleanly.
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r_deny_job = await client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={"model_id": "Qwen/Qwen2.5-7B-Instruct", "variants": ["4.0"], "provider": "runpod"},
        )
        deny_id = r_deny_job.json()["id"]
        assert (await client.post(f"/api/v1/jobs/{deny_id}/deny", headers=_auth("adm-tok"), json={"reason": "no"})).status_code == 200
        async with client.stream("GET", f"/api/v1/jobs/{deny_id}/events", headers=_auth("api-tok")) as resp:
            deny_lines = [line async for line in resp.aiter_lines()]
        deny_events = [json.loads(line[6:]) for line in deny_lines if line.startswith("data: ")]
        assert deny_events[-1]["payload"]["status"] == "rejected"

        r_cancel_job = await client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={"model_id": "Qwen/Qwen2.5-7B-Instruct", "variants": ["4.0"], "provider": "runpod"},
        )
        cancel_id = r_cancel_job.json()["id"]
        assert (await client.post(f"/api/v1/jobs/{cancel_id}/cancel", headers=_auth("api-tok"), json={"reason": "changed mind"})).status_code == 200
        async with client.stream("GET", f"/api/v1/jobs/{cancel_id}/events", headers=_auth("api-tok")) as resp:
            cancel_lines = [line async for line in resp.aiter_lines()]
        cancel_events = [json.loads(line[6:]) for line in cancel_lines if line.startswith("data: ")]
        assert cancel_events[-1]["payload"]["status"] == "cancelled"


def test_health_handles_backend_quota_status_exception():
    class _BrokenQuotaBackend(_FakeControlBackend):
        def quota_status(self) -> QuotaStatus:
            raise RuntimeError("upstream down with secret_token_xyz")

    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"runpod": _BrokenQuotaBackend()},
    )
    with TestClient(app) as client:
        r_anon = client.get("/api/v1/health")
        assert r_anon.status_code == 200
        rp_anon = r_anon.json()["providers"]["runpod"]
        assert rp_anon["available"] is False
        assert rp_anon["balance"] is None
        assert "secret_token_xyz" not in json.dumps(rp_anon)

        r_admin = client.get("/api/v1/health", headers=_auth("adm-tok"))
        assert r_admin.status_code == 200
        rp_admin = r_admin.json()["providers"]["runpod"]
        assert rp_admin["available"] is False
        assert rp_admin["details"]["configured"] is True
        assert "upstream down" in rp_admin["details"]["error"]


def test_settings_max_variants_rejects_above_12_and_quote_preflight_fallback(monkeypatch):
    import api.routes_jobs as routes_jobs

    called = []

    def _fake_preflight(model_id, **kw):
        called.append(model_id)
        return {"model_id": model_id, "size_gb": 15.2, "is_moe": False, "has_vision": False}

    monkeypatch.setattr(routes_jobs, "preflight_model", _fake_preflight)

    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"runpod": _FakeControlBackend()},
    )
    with TestClient(app) as client:
        assert (
            client.patch(
                "/api/v1/settings",
                headers=_auth("adm-tok"),
                json={"max_variants": 13},
            ).status_code
            == 422
        )
        q = client.post(
            "/api/v1/quote",
            headers=_auth("api-tok"),
            json={"model_id": "Qwen/Qwen2.5-7B-Instruct", "variants": ["4.0"], "provider": "runpod"},
        )
        assert q.status_code == 200
        assert called == ["Qwen/Qwen2.5-7B-Instruct"]
        assert q.json()["gpu_type"] == "NVIDIA GeForce RTX 4090"


def test_oom_retry_recomputes_quote_and_provisions_higher_vram_gpu():
    class _MultiTierBackend(_FakeControlBackend):
        def list_gpu_types(self, gpu_count: int = 1) -> list[dict[str, Any]]:
            return [
                {
                    "id": "NVIDIA GeForce RTX 4090",
                    "displayName": "RTX 4090",
                    "memoryInGb": 24,
                    "communityPrice": 0.59,
                    "securePrice": 0.69,
                    "lowestPrice": {"stockStatus": "High"},
                },
                {
                    "id": "NVIDIA RTX A6000",
                    "displayName": "RTX A6000",
                    "memoryInGb": 48,
                    "communityPrice": 0.79,
                    "securePrice": 0.89,
                    "lowestPrice": {"stockStatus": "High"},
                },
            ]

    backend = _MultiTierBackend()
    attempts = {"count": 0}

    def _runner_factory(*, on_event=None, on_handle=None, on_lease_renew=None, cancel_event=None):
        class _Runner:
            def run(self, b, spec):
                attempts["count"] += 1
                h = b.provision(spec.compute)
                if on_handle:
                    on_handle(h)
                if attempts["count"] == 1:
                    return RunOutcome(
                        status="failed",
                        handle=h,
                        error="CUDA out of memory",
                        result={"status": "failed", "outputs": [{"variant": "4.0", "hf_repo_id": "Honkware/M-exl3-4.0bpw"}]},
                    )
                return RunOutcome(
                    status="complete",
                    handle=h,
                    result={"status": "complete", "outputs": [{"variant": "5.0", "hf_repo_id": "Honkware/M-exl3-5.0bpw"}]},
                    estimated_cost_usd=0.25,
                )

        return _Runner()

    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"runpod": backend},
        runner_factory=_runner_factory,
    )
    with TestClient(app) as client:
        # Boolean quote size_gb hint must be ignored (not coerced to 1.0).
        bool_hint = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "provider": "runpod",
                "quote": {"size_gb": True},
            },
        )
        assert bool_hint.status_code == 201
        assert bool_hint.json()["config"]["size_gb"] == 0.0

        j = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0", "5.0"],
                "size_gb": 15.0,
                "provider": "runpod",
                "auto_start": True,
                "min_vram": 24,
            },
        )
        assert j.status_code == 201
        parent = j.json()
        assert parent["quote"]["gpu_type"] == "NVIDIA GeForce RTX 4090"
        assert parent["quote"]["vram_gb"] == 24
        app.state.executor.wait_for_idle(timeout_s=5.0)
        assert len(backend.provisioned) == 1
        assert backend.provisioned[0].min_vram_gb == 24

        # Concurrent retries on the same failed job must still serialize to 1 winner + 9 HTTP 409s.
        statuses: list[int] = []
        winners: list[dict[str, Any]] = []
        lock = threading.Lock()
        barrier = threading.Barrier(10)

        def _call_retry():
            barrier.wait()
            resp = client.post(f"/api/v1/jobs/{parent['id']}/retry", headers=_auth("api-tok"))
            with lock:
                statuses.append(resp.status_code)
                if resp.status_code == 201:
                    winners.append(resp.json())

        threads = [threading.Thread(target=_call_retry) for _ in range(10)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)

        assert statuses.count(201) == 1
        assert statuses.count(409) == 9
        new_job = winners[0]
        assert new_job["config"]["min_vram"] == 32
        assert new_job["config"]["variants"] == ["5.0"]
        assert new_job["quote"]["vram_gb"] >= 32
        assert new_job["quote"]["gpu_type"] != "NVIDIA GeForce RTX 4090"
        assert new_job["quote"]["gpu_type"] == "NVIDIA RTX A6000"

        approved = client.post(
            f"/api/v1/jobs/{new_job['id']}/approve",
            headers=_auth("adm-tok"),
            json={"approved_by": "admin-1"},
        )
        assert approved.status_code == 200
        app.state.executor.wait_for_idle(timeout_s=5.0)

        assert len(backend.provisioned) == 2
        retry_spec = backend.provisioned[1]
        assert retry_spec.min_vram_gb == 32
        assert retry_spec.gpu_type == "NVIDIA RTX A6000"
        assert retry_spec.metadata["gpu_type_ids"] == ["NVIDIA RTX A6000"]
        assert "NVIDIA GeForce RTX 4090" not in retry_spec.metadata["gpu_type_ids"]


def test_stop_job_does_not_overwrite_terminal_completed_status():
    hold = threading.Event()
    executor_ref: dict[str, Any] = {}

    class _RaceCompleteOnTerminateBackend(_FakeControlBackend):
        def terminate(self, handle: InstanceHandle) -> bool:
            super().terminate(handle)
            # Simulate the worker completing the job just before stop_job commits its transition.
            executor_ref["executor"].update_status_atomic(
                executor_ref["job_id"],
                status="completed",
                stage="done",
            )
            return True

    backend = _RaceCompleteOnTerminateBackend()
    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"runpod": backend},
        runner_factory=_make_fake_runner_factory(hold_event=hold),
    )
    executor_ref["executor"] = app.state.executor

    with TestClient(app) as client:
        r = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "provider": "runpod",
                "requester_id": "quanter-race",
                "is_quanter": True,
            },
        )
        assert r.status_code == 201
        job_id = r.json()["id"]
        executor_ref["job_id"] = job_id

        for _ in range(100):
            cur = app.state.db.get_job(job_id, include_runs=True)
            if cur and cur["status"] == "running" and cur["runs"] and cur["runs"][0].get("instance_id"):
                break
            time.sleep(0.01)

        updated, terminated, failed = app.state.executor.stop_job(
            job_id,
            stopped_by="op-1",
            reason="late stop",
        )
        hold.set()
        app.state.executor.wait_for_idle(timeout_s=5.0)

        assert updated is not None
        assert updated["status"] == "completed"
        assert "pod-fake-1" in terminated
        assert failed == []

        final_job = app.state.db.get_job(job_id, include_runs=True)
        assert final_job is not None
        assert final_job["status"] == "completed"

        events = app.state.db.list_events(job_id)
        status_events = [
            ev["payload"].get("status")
            for ev in events
            if ev["kind"] == "status"
        ]
        assert "completed" in status_events
        assert "stopped" not in status_events

        # Quanter lease must have been released even though stop_job did not overwrite completed.
        assert app.state.db.acquire_lease("quanter:quanter-race", "other-job", "quanter", 60.0) is True


def test_colab_oauth_start_callback_csrf_and_admin_accounts_crud():
    def _oauth_handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "access_token": "oauth-at-secret-1",
                "refresh_token": "oauth-rt-secret-1",
                "expires_in": 3600,
                "email": "colab-ops@example.com",
            },
        )

    oauth_http = httpx.Client(transport=httpx.MockTransport(_oauth_handler))
    try:
        app = create_app(
            db_path=":memory:",
            api_token="api-tok",
            admin_token="adm-tok",
            secret_key="oauth-api-secret-key",
            oauth_client=oauth_http,
            colab_oauth_client_id="google-cid-123",
            colab_oauth_client_secret="google-csec-456",
            colab_oauth_token_url="https://oauth.test/token",
            colab_oauth_state_ttl_s=60.0,
            backends={},
        )
        with TestClient(app) as client:
            # Non-admin token rejected on /auth/colab/start and /api/v1/colab/accounts.
            assert client.get("/auth/colab/start", headers=_auth("api-tok")).status_code == 403
            assert client.get("/api/v1/colab/accounts", headers=_auth("api-tok")).status_code == 403
            assert client.post(
                "/api/v1/colab/accounts",
                headers=_auth("api-tok"),
                json={"label": "nope", "refresh_token": "rt-x"},
            ).status_code == 403

            # Admin starts OAuth flow -> returns auth_url with offline/consent/state.
            start = client.get(
                "/auth/colab/start",
                headers=_auth("adm-tok"),
                params={"label": "oauth-acc", "tier": "pro_plus"},
            )
            assert start.status_code == 200
            start_body = start.json()
            state = start_body["state"]
            assert "access_type=offline" in start_body["auth_url"]
            assert "prompt=consent" in start_body["auth_url"]
            assert f"state={state}" in start_body["auth_url"]

            # Missing or forged state fails with HTTP 400.
            assert client.get("/auth/colab/callback", params={"code": "abc"}).status_code == 400
            assert client.get("/auth/colab/callback", params={"state": "forged", "code": "abc"}).status_code == 400

            # Valid callback enrolls encrypted account and never echoes tokens or ciphertext.
            cb = client.get("/auth/colab/callback", params={"state": state, "code": "auth-code-1"})
            assert cb.status_code == 200
            cb_text = cb.text
            assert "oauth-rt-secret-1" not in cb_text
            assert "oauth-at-secret-1" not in cb_text
            assert "encrypted_credentials" not in cb_text
            cb_acc = cb.json()["account"]
            assert cb_acc["label"] == "oauth-acc"
            assert cb_acc["tier"] == "pro_plus"

            # Replaying the exact same state fails with HTTP 400 (single-use CSRF token).
            replay = client.get("/auth/colab/callback", params={"state": state, "code": "auth-code-2"})
            assert replay.status_code == 400

            # Expired state fails with HTTP 400.
            app.state.db.acquire_lease(
                "colab:oauth_state:expired-state",
                owner_id="oauth",
                kind="colab_oauth_state",
                ttl_s=1.0,
                now=1.0,
            )
            assert client.get("/auth/colab/callback", params={"state": "expired-state", "code": "c"}).status_code == 400

            # Admin account CRUD returns sanitized metadata only.
            created = client.post(
                "/api/v1/colab/accounts",
                headers=_auth("adm-tok"),
                json={"label": "manual-acc", "refresh_token": "manual-rt-secret", "tier": "enterprise", "cu_balance": 150.0},
            )
            assert created.status_code == 201
            assert "manual-rt-secret" not in created.text
            assert "encrypted_credentials" not in created.text
            manual_id = created.json()["id"]

            listed = client.get("/api/v1/colab/accounts", headers=_auth("adm-tok"))
            assert listed.status_code == 200
            assert "manual-rt-secret" not in listed.text
            assert "oauth-rt-secret-1" not in listed.text
            assert len(listed.json()["accounts"]) == 2

            deleted = client.delete(f"/api/v1/colab/accounts/{manual_id}", headers=_auth("adm-tok"))
            assert deleted.status_code == 200
            assert deleted.json()["deleted"] is True
            assert client.delete(f"/api/v1/colab/accounts/{manual_id}", headers=_auth("adm-tok")).status_code == 404
    finally:
        oauth_http.close()


def test_cross_account_colab_preemption_resume_and_pool_exhaustion():
    from blockquant.db import Database
    from blockquant.providers.base import PreemptedRun
    from blockquant.providers.colab.backend import ColabBackend
    from blockquant.providers.colab.pool import ColabAccountPool

    db = Database(":memory:")
    pool = ColabAccountPool(db, secret_key="resume-secret-key")
    acc_a = pool.enroll_account(
        label="acct-a",
        refresh_token="rt-a",
        access_token="at-a",
        token_expiry=time.time() + 3600,
        tier="pro_plus",
        cu_balance=100.0,
    )
    acc_b = pool.enroll_account(
        label="acct-b",
        refresh_token="rt-b",
        access_token="at-b",
        token_expiry=time.time() + 3600,
        tier="pro",
        cu_balance=80.0,
    )

    class _FakeColabResumeBackend(ColabBackend):
        def __init__(self, p: ColabAccountPool) -> None:
            super().__init__(p, refresh_quota_on_status=False)
            self.seq = 0

        def provision(self, spec: ComputeSpec) -> InstanceHandle:
            self.seq += 1
            account, lease_key = self._pool.acquire_account(owner_id=spec.run_id, ttl_s=120.0)
            return InstanceHandle(
                backend="colab",
                instance_id=f"ep-{self.seq}",
                gpu_type="NVIDIA A100-SXM4-40GB",
                gpu_count=1,
                vram_gb=40,
                account_id=account["id"],
                metadata={
                    "cloud_type": "COLAB",
                    "lease_owner": spec.run_id,
                    "lease_key": lease_key,
                    "proxy_token": "secret-proxy-tok-never-store",
                },
            )

        def terminate(self, handle: InstanceHandle) -> bool:
            owner = str((handle.metadata or {}).get("lease_owner") or "")
            if handle.account_id and owner:
                self._pool.release_account(handle.account_id, owner)
            return True

    backend = _FakeColabResumeBackend(pool)
    seen_specs: list[Any] = []
    attempt_counter = [0]

    def _preempt_then_succeed(*, on_event=None, on_handle=None, on_lease_renew=None, cancel_event=None):
        class _Runner:
            def run(self, b, spec):
                attempt_counter[0] += 1
                seen_specs.append(spec)
                h = b.provision(spec.compute)
                if on_handle:
                    on_handle(h)
                try:
                    if attempt_counter[0] == 1:
                        raise PreemptedRun("Colab runtime reclaimed", handle=h)
                    return RunOutcome(
                        status="complete",
                        handle=h,
                        result={"status": "complete", "outputs": [{"variant": "4.0", "hf_repo_id": "honkware/m-4.0bpw"}]},
                    )
                finally:
                    b.terminate(h)

        return _Runner()

    app = create_app(
        db=db,
        colab_pool=pool,
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"colab": backend, "runpod": _FakeControlBackend()},
        runner_factory=_preempt_then_succeed,
        preemption_backoff_s=0.0,
        preemption_cooldown_s=600.0,
        checkpoint_repo="honkware/bq-checkpoints",
    )

    with TestClient(app) as client:
        # provider=auto selects Colab with zero RunPod spend ack required.
        r = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "size_gb": 14.0,
                "params_b": 7.0,
                "provider": "auto",
                "auto_start": True,
            },
        )
        assert r.status_code == 201
        job = r.json()
        assert job["provider_selected"] == "colab"
        assert job["quote"]["fallback_to_runpod"] is False

        app.state.executor.wait_for_idle(timeout_s=5.0)

        final = db.get_job(job["id"], include_runs=True)
        assert final["status"] == "completed"
        assert len(final["runs"]) == 2
        assert final["runs"][0]["status"] == "preempted"
        assert final["runs"][0]["account_id"] == acc_a["id"]
        assert final["runs"][1]["status"] == "completed"
        assert final["runs"][1]["account_id"] == acc_b["id"]

        # Secret proxy_token must NEVER be persisted into job_runs.metadata.
        for run in final["runs"]:
            assert "secret-proxy-tok-never-store" not in json.dumps(run)
            assert "proxy_token" not in (run.get("metadata") or {})

        # Account A was cooled down after preemption.
        assert pool.get_account(acc_a["id"])["cooldown_until"] is not None

        # Checkpoint coordinates forwarded to both attempts.
        assert len(seen_specs) == 2
        assert seen_specs[0].extra_env["BQ_CHECKPOINT_REPO"] == "honkware/bq-checkpoints"
        assert seen_specs[1].extra_env["BQ_CHECKPOINT_PREFIX"] == f"jobs/{job['id']}"

        # SSE events contain both preempted and resuming lifecycle stages.
        stages = [ev.get("stage") for ev in db.list_events(job["id"])]
        assert "preempted" in stages
        assert "resuming" in stages

    # Exhausted pool after preemption transitions cleanly to interrupted (no tight loop).
    db2 = Database(":memory:")
    pool2 = ColabAccountPool(db2, secret_key="resume-exhaust-key")
    pool2.enroll_account(
        label="only-acct",
        refresh_token="rt-only",
        access_token="at-only",
        token_expiry=time.time() + 3600,
        tier="pro",
        cu_balance=50.0,
    )
    be2 = _FakeColabResumeBackend(pool2)
    always_preempt_calls = [0]

    def _always_preempt(*, on_event=None, on_handle=None, on_lease_renew=None, cancel_event=None):
        class _Runner:
            def run(self, b, spec):
                always_preempt_calls[0] += 1
                h = b.provision(spec.compute)
                if on_handle:
                    on_handle(h)
                try:
                    raise PreemptedRun("Colab preempted", handle=h)
                finally:
                    b.terminate(h)

        return _Runner()

    app2 = create_app(
        db=db2,
        colab_pool=pool2,
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"colab": be2},
        runner_factory=_always_preempt,
        preemption_backoff_s=0.0,
        preemption_cooldown_s=600.0,
    )
    with TestClient(app2) as client2:
        r2 = client2.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "size_gb": 14.0,
                "provider": "colab",
                "auto_start": True,
            },
        )
        assert r2.status_code == 201
        app2.state.executor.wait_for_idle(timeout_s=5.0)
        j2 = db2.get_job(r2.json()["id"], include_runs=True)
        assert j2["status"] == "interrupted"
        assert always_preempt_calls[0] == 1
        assert j2["runs"][0]["status"] == "preempted"
    db2.close()
    db.close()


def test_executor_pre_run_fast_fail_guard_does_not_clobber_stopped_job():
    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={},
    )
    db = app.state.db
    executor = app.state.executor
    try:
        db.create_job(
            {
                "id": "job-already-stopped",
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "status": "stopped",
                "provider_requested": "runpod",
                "provider_selected": "runpod",
            }
        )
        # Missing backend fast-fail guard must be conditional on ('queued',) and leave 'stopped' intact.
        executor._run_worker("job-already-stopped", threading.Event())
        after = db.get_job("job-already-stopped")
        assert after is not None
        assert after["status"] == "stopped"
        assert db.list_events("job-already-stopped") == []
    finally:
        db.close()


def test_health_redacts_colab_cu_balance_and_burn_rate_for_non_admin():
    from blockquant.db import Database
    from blockquant.providers.colab.backend import ColabBackend
    from blockquant.providers.colab.pool import ColabAccountPool

    db = Database(":memory:")
    try:
        pool = ColabAccountPool(db, secret_key="health-redact-key")
        pool.enroll_account(
            label="ops-colab",
            refresh_token="rt-health",
            access_token="at-health",
            token_expiry=time.time() + 3600.0,
            tier="pro_plus",
            cu_balance=88.5,
            cu_burn_rate=4.2,
        )
        app = create_app(
            db=db,
            colab_pool=pool,
            api_token="api-tok",
            admin_token="adm-tok",
            backends={"colab": ColabBackend(pool, refresh_quota_on_status=False)},
        )
        with TestClient(app) as client:
            for headers in ({}, _auth("api-tok")):
                resp = client.get("/api/v1/health", headers=headers)
                assert resp.status_code == 200
                colab = resp.json()["providers"]["colab"]
                assert colab["available"] is True
                assert colab["balance"] is None
                assert colab["rate_per_hour"] is None
                assert "total_cu_balance" not in colab["details"]
                assert "burn_rate" not in colab["details"]

            resp_admin = client.get("/api/v1/health", headers=_auth("adm-tok"))
            assert resp_admin.status_code == 200
            colab_admin = resp_admin.json()["providers"]["colab"]
            assert colab_admin["balance"] == 88.5
            assert colab_admin["rate_per_hour"] == 4.2
            assert colab_admin["details"]["total_cu_balance"] == 88.5
            assert colab_admin["details"]["burn_rate"] == 4.2
    finally:
        db.close()


def test_create_app_custom_colab_backend_consults_quota_status():
    class _CustomColabBackend(_FakeControlBackend):
        name = "colab"

        def __init__(self) -> None:
            super().__init__()
            self.quota_calls = 0

        def capabilities(self) -> BackendCapabilities:
            return BackendCapabilities(
                name="colab",
                max_gpu_count=1,
                supports_ssh=False,
                supports_spot_resume=True,
                supports_disk_sizing=False,
                gpu_tiers=("L4", "A100", "H100"),
                billing_unit="cu",
            )

        def quota_status(self) -> QuotaStatus:
            self.quota_calls += 1
            return QuotaStatus(
                provider="colab",
                available=True,
                unit="cu",
                balance=50.0,
                rate_per_hour=2.0,
                details={"available": True, "total_cu_balance": 50.0, "burn_rate": 2.0},
            )

    custom_colab = _CustomColabBackend()
    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"colab": custom_colab, "runpod": _FakeControlBackend()},
    )
    with TestClient(app) as client:
        r = client.post(
            "/api/v1/quote",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "size_gb": 14.0,
                "params_b": 7.0,
                "provider": "auto",
            },
        )
        assert r.status_code == 200
        q = r.json()
        assert q["provider_selected"] == "colab"
        assert q["fallback_to_runpod"] is False
        assert custom_colab.quota_calls >= 1


def test_executor_propagates_planner_vram_floor_and_rejects_silent_colab_downgrades():
    from blockquant.db import Database
    from blockquant.providers.colab.backend import ColabBackend
    from blockquant.providers.colab.client import ColabAssignment
    from blockquant.providers.colab.pool import ColabAccountPool

    for case_name, size_gb, params_b, expected_floor, assigned_accel, gpu_line in (
        ("30b_sc_l4_downgrade", 60.0, 30.0, 31, "L4", "NVIDIA L4, 23034"),
        ("70b_sc_a100_downgrade", 140.0, 70.0, 67, "A100", "NVIDIA A100-SXM4-40GB, 40960"),
    ):
        db = Database(":memory:")
        try:
            pool = ColabAccountPool(db, secret_key=f"vram-dg-{case_name}")
            acc = pool.enroll_account(
                label="acct",
                refresh_token="rt",
                access_token="at",
                token_expiry=time.time() + 3600.0,
                tier="pro_plus",
                cu_balance=100.0,
            )
            unassigned: list[str] = []

            class _FakeDowngradeClient:
                def assign(self, token, *, accelerator, notebook_hash, high_ram=True, refresh_token_cb=None):
                    return ColabAssignment(
                        endpoint=f"ep-{case_name}",
                        proxy_url="https://proxy.local",
                        proxy_token="ptok",
                        proxy_token_expires_at=time.time() + 3600.0,
                        accelerator=assigned_accel,
                    )

                def unassign(self, endpoint, access_token, refresh_token_cb=None):
                    unassigned.append(endpoint)
                    return True

                def proxy_status(self, proxy_url, proxy_token):
                    return {"ok": True}

                def create_kernel(self, proxy_url, proxy_token, name="python3"):
                    return "k-1"

                def delete_kernel(self, proxy_url, proxy_token, kernel_id):
                    return None

                def execute_shell_bytes(self, proxy_url, proxy_token, kernel_id, cmd, timeout_s=300.0, env=None):
                    if "nvidia-smi" in cmd:
                        return (gpu_line + "\n").encode("utf-8"), b"", 0
                    if "df -BG" in cmd:
                        return b" 200G\n", b"", 0
                    if "/proc/meminfo" in cmd:
                        return f"{83 * 1024 * 1024}\n".encode("utf-8"), b"", 0
                    return b"", b"", 0

            backend = ColabBackend(pool, client=_FakeDowngradeClient(), _sleep=lambda _: None)
            seen_min_vram: list[int] = []

            def _runner_factory(*, on_event=None, on_handle=None, on_lease_renew=None, cancel_event=None):
                class _Runner:
                    def run(self, b, spec):
                        seen_min_vram.append(spec.compute.min_vram_gb)
                        h = b.provision(spec.compute)
                        try:
                            b.wait_ready(h, timeout_s=10)
                        finally:
                            b.terminate(h)
                        return RunOutcome(status="complete", handle=h)

                return _Runner()

            app = create_app(
                db=db,
                colab_pool=pool,
                api_token="api-tok",
                admin_token="adm-tok",
                backends={"colab": backend},
                runner_factory=_runner_factory,
            )
            with TestClient(app) as client:
                created = client.post(
                    "/api/v1/jobs",
                    headers=_auth("api-tok"),
                    json={
                        "model_id": f"org/{case_name}",
                        "variants": ["4.0"],
                        "provider": "auto",
                        "size_gb": size_gb,
                        "params_b": params_b,
                        "sc": True,
                        "head_bits": 6,
                        "kl_eval": True,
                        "auto_start": True,
                    },
                )
                assert created.status_code == 201
                body = created.json()
                assert body["provider_selected"] == "colab"
                assert body["quote"]["min_vram_gb"] == expected_floor
                app.state.executor.wait_for_idle(timeout_s=5.0)

                final = db.get_job(body["id"])
                assert final is not None
                assert final["status"] == "failed"
                assert seen_min_vram == [expected_floor]
                assert pool.get_account(acc["id"])["active_count"] == 0
                assert f"ep-{case_name}" in unassigned
        finally:
            db.close()


def test_oom_retry_bumps_from_planner_vram_floor_and_actual_tier():
    from blockquant.db import Database
    from blockquant.providers.colab.pool import ColabAccountPool

    class _MultiTierRunPod(_FakeControlBackend):
        def list_gpu_types(self, gpu_count: int = 1) -> list[dict[str, Any]]:
            return [
                {
                    "id": "NVIDIA H100 80GB HBM3",
                    "displayName": "H100 80GB",
                    "memoryInGb": 80,
                    "communityPrice": 2.19,
                    "securePrice": 2.49,
                    "lowestPrice": {"stockStatus": "High"},
                },
                {
                    "id": "NVIDIA RTX PRO 6000 Blackwell",
                    "displayName": "RTX PRO 6000 96GB",
                    "memoryInGb": 96,
                    "communityPrice": 1.89,
                    "securePrice": 2.19,
                    "lowestPrice": {"stockStatus": "High"},
                },
            ]

    class _FakeColabTierBackend(_FakeControlBackend):
        name = "colab"

        def capabilities(self) -> BackendCapabilities:
            return BackendCapabilities(
                name="colab",
                max_gpu_count=1,
                supports_ssh=False,
                supports_spot_resume=True,
                supports_disk_sizing=False,
                gpu_tiers=("L4", "A100", "H100"),
                billing_unit="cu",
            )

        def provision(self, spec: ComputeSpec) -> InstanceHandle:
            self.provisioned.append(spec)
            tier = str(spec.metadata.get("colab_tier") or "L4").upper()
            vram = {"L4": 24, "A100": 40, "H100": 80}.get(tier, 24)
            return InstanceHandle(
                backend="colab",
                instance_id=f"colab-{tier}-{len(self.provisioned)}",
                gpu_type=spec.gpu_type or tier,
                vram_gb=vram,
                cost_per_hour=0.0,
            )

    fail_message = {"error": "CUDA out of memory during remote run"}

    def _runner_factory(*, on_event=None, on_handle=None, on_lease_renew=None, cancel_event=None):
        class _Runner:
            def run(self, b, spec):
                h = b.provision(spec.compute)
                if on_handle:
                    on_handle(h)
                return RunOutcome(
                    status="failed",
                    handle=h,
                    error=fail_message["error"],
                    result={"status": "failed", "outputs": []},
                )

        return _Runner()

    db = Database(":memory:")
    try:
        pool = ColabAccountPool(db, secret_key="oom-retry-floor-key")
        pool.enroll_account(
            label="pro-acct",
            refresh_token="rt-1",
            access_token="at-1",
            token_expiry=time.time() + 3600.0,
            tier="pro_plus",
            cu_balance=100.0,
        )
        app = create_app(
            db=db,
            colab_pool=pool,
            api_token="api-tok",
            admin_token="adm-tok",
            backends={"colab": _FakeColabTierBackend(), "runpod": _MultiTierRunPod()},
            runner_factory=_runner_factory,
        )
        with TestClient(app) as client:
            # 20B + KL OOM on Colab A100 (40GB) bumps 40 -> 48 and upgrades to H100 (80GB).
            j20 = client.post(
                "/api/v1/jobs",
                headers=_auth("api-tok"),
                json={
                    "model_id": "org/Dense-20B",
                    "variants": ["4.0"],
                    "size_gb": 40.0,
                    "params_b": 20.0,
                    "kl_eval": True,
                    "min_vram": 24,
                    "provider": "auto",
                    "auto_start": True,
                },
            )
            assert j20.status_code == 201
            assert j20.json()["quote"]["colab_tier"] == "A100"
            assert j20.json()["quote"]["vram_gb"] == 40
            assert j20.json()["quote"]["min_vram_gb"] == 24
            app.state.executor.wait_for_idle(timeout_s=5.0)

            r20 = client.post(f"/api/v1/jobs/{j20.json()['id']}/retry", headers=_auth("api-tok"))
            assert r20.status_code == 201
            b20 = r20.json()
            assert b20["config"]["min_vram"] == 48
            assert b20["provider_selected"] == "colab"
            assert b20["quote"]["colab_tier"] == "H100"
            assert b20["quote"]["vram_gb"] == 80
            assert b20["quote"]["min_vram_gb"] == 48

            # 70B + KL OOM on Colab H100 (80GB) bumps 80 -> 96 and falls back to RunPod with spend ack.
            j70 = client.post(
                "/api/v1/jobs",
                headers=_auth("api-tok"),
                json={
                    "model_id": "meta-llama/Llama-3.3-70B-Instruct",
                    "variants": ["4.0"],
                    "size_gb": 140.0,
                    "params_b": 70.0,
                    "kl_eval": True,
                    "min_vram": 24,
                    "provider": "auto",
                    "auto_start": True,
                },
            )
            assert j70.status_code == 201
            assert j70.json()["quote"]["colab_tier"] == "H100"
            assert j70.json()["quote"]["vram_gb"] == 80
            assert j70.json()["quote"]["min_vram_gb"] == 24
            app.state.executor.wait_for_idle(timeout_s=5.0)

            r70 = client.post(f"/api/v1/jobs/{j70.json()['id']}/retry", headers=_auth("api-tok"))
            assert r70.status_code == 201
            b70 = r70.json()
            assert b70["config"]["min_vram"] == 96
            assert b70["provider_selected"] == "runpod"
            assert b70["quote"]["fallback_to_runpod"] is True
            assert b70["quote"]["requires_runpod_spend_ack"] is True
            assert b70["quote"]["min_vram_gb"] == 96

            # Explicit provider=colab fails cleanly with 503 when OOM bumps past 80GB cap.
            j70_colab = client.post(
                "/api/v1/jobs",
                headers=_auth("api-tok"),
                json={
                    "model_id": "meta-llama/Llama-3.3-70B-Instruct",
                    "variants": ["4.0"],
                    "size_gb": 140.0,
                    "params_b": 70.0,
                    "kl_eval": True,
                    "min_vram": 24,
                    "provider": "colab",
                    "auto_start": True,
                },
            )
            assert j70_colab.status_code == 201
            app.state.executor.wait_for_idle(timeout_s=5.0)

            r70_colab = client.post(f"/api/v1/jobs/{j70_colab.json()['id']}/retry", headers=_auth("api-tok"))
            assert r70_colab.status_code == 503
            assert "96 GB" in r70_colab.json()["detail"]
            assert db.get_job(j70_colab.json()["id"])["retried_as"] is None

            # 7B OOM on Colab L4 (24GB) still bumps 24 -> 32 and upgrades to A100 (40GB).
            j7 = client.post(
                "/api/v1/jobs",
                headers=_auth("api-tok"),
                json={
                    "model_id": "Qwen/Qwen2.5-7B-Instruct",
                    "variants": ["4.0"],
                    "size_gb": 14.0,
                    "params_b": 7.0,
                    "kl_eval": True,
                    "min_vram": 24,
                    "provider": "auto",
                    "auto_start": True,
                },
            )
            assert j7.status_code == 201
            assert j7.json()["quote"]["colab_tier"] == "L4"
            app.state.executor.wait_for_idle(timeout_s=5.0)

            r7 = client.post(f"/api/v1/jobs/{j7.json()['id']}/retry", headers=_auth("api-tok"))
            assert r7.status_code == 201
            assert r7.json()["config"]["min_vram"] == 32
            assert r7.json()["quote"]["colab_tier"] == "A100"

            # Non-OOM failure preserves min_vram unchanged while retaining elevated planner floor.
            fail_message["error"] = "HF upload failed: HTTP 500"
            j_non_oom = client.post(
                "/api/v1/jobs",
                headers=_auth("api-tok"),
                json={
                    "model_id": "org/Dense-30B-SC",
                    "variants": ["4.0"],
                    "size_gb": 60.0,
                    "params_b": 30.0,
                    "sc": True,
                    "head_bits": 6,
                    "kl_eval": True,
                    "min_vram": 24,
                    "provider": "auto",
                    "auto_start": True,
                },
            )
            assert j_non_oom.status_code == 201
            app.state.executor.wait_for_idle(timeout_s=5.0)

            r_non_oom = client.post(f"/api/v1/jobs/{j_non_oom.json()['id']}/retry", headers=_auth("api-tok"))
            assert r_non_oom.status_code == 201
            assert r_non_oom.json()["config"]["min_vram"] == 24
            assert r_non_oom.json()["quote"]["min_vram_gb"] == 31
            assert r_non_oom.json()["quote"]["colab_tier"] == "A100"
    finally:
        db.close()


def test_catbench_preflight_create_events_stop_store_and_executor(tmp_path):
    import base64
    from PIL import Image

    seen_specs: list[Any] = []
    hold_stop = threading.Event()
    stop_mode = {"hold": False}

    def _runner_factory(*, on_event=None, on_handle=None, on_lease_renew=None, cancel_event=None):
        class _Runner:
            def run(self, backend, spec):
                seen_specs.append((backend.name, spec))
                handle = backend.provision(spec.compute)
                if on_handle:
                    on_handle(handle)
                if on_event:
                    on_event({"kind": "stage_start", "stage": "download", "pct": 10, "msg": "Downloading"})
                    on_event({"kind": "progress", "stage": "generate", "pct": 65, "msg": "Prompt 1/2 (SVG)"})
                if stop_mode["hold"]:
                    while not (cancel_event and cancel_event.is_set()) and not hold_stop.is_set():
                        time.sleep(0.01)
                    return RunOutcome(status="cancelled", handle=handle)
                png_path = tmp_path / "py.png"
                Image.new("RGB", (24, 24), (20, 120, 200)).save(png_path, "PNG")
                return RunOutcome(
                    status="complete",
                    handle=handle,
                    result={
                        "status": "complete",
                        "model_id": spec.runner_config["model_id"],
                        "svg": "<svg viewBox='0 0 10 10'><circle r='4'/></svg>",
                        "python_source": "import matplotlib.pyplot as plt\nplt.plot([0, 1])",
                        "python_png_b64": base64.b64encode(png_path.read_bytes()).decode("ascii"),
                        "loader": "transformers",
                        "engine": "4.57.0",
                        "format": "bf16",
                    },
                    wall_time_s=42.0,
                    estimated_cost_usd=0.0 if backend.name == "colab" else 0.12,
                )

        return _Runner()

    colab_ok = {"eligible": True}

    def _colab_elig(**kw):
        if colab_ok["eligible"]:
            return {
                "eligible": True,
                "gpu_type": "NVIDIA L4",
                "gpu_name": "L4",
                "colab_tier": "L4",
                "vram_gb": 24,
                "min_vram_gb": 24,
                "min_disk_gb": 60,
                "min_ram_gb": 20,
            }
        return {"eligible": False, "reason": "No Colab accounts configured"}

    def _cb_preflight(model_id, *, revision="", hf_token="", max_gb=64.0):
        if "gguf" in model_id.lower():
            return {"ok": False, "model_id": model_id, "revision": revision, "gb": None, "format": "gguf", "error": "GGUF unsupported"}
        if "huge" in model_id.lower():
            return {"ok": False, "model_id": model_id, "revision": revision, "gb": 95.0, "format": "bf16", "error": "Too big to bench"}
        return {"ok": True, "model_id": model_id, "revision": revision, "gb": 16.0, "format": "bf16", "error": None}

    colab_be = _FakeControlBackend()
    colab_be.name = "colab"
    runpod_be = _FakeControlBackend()
    runpod_be.name = "runpod"
    runpod_be.api_key = "rpa_secret_never_to_catbench"

    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"colab": colab_be, "runpod": runpod_be},
        runner_factory=_runner_factory,
        catbench_preflight_fn=_cb_preflight,
        catbench_mirror_dir=tmp_path / "cb-mirror",
        colab_eligibility_fn=_colab_elig,
        checkpoint_repo="honkware/private-ckpts",
    )

    with TestClient(app) as client:
        # Preflight pass + reject.
        ok_pf = client.post(
            "/api/v1/catbench/preflight",
            headers=_auth("api-tok"),
            json={"model_id": "Qwen/Qwen3-8B"},
        )
        assert ok_pf.status_code == 200
        assert ok_pf.json()["ok"] is True

        bad_pf = client.post(
            "/api/v1/catbench/preflight",
            headers=_auth("api-tok"),
            json={"model_id": "org/Model-GGUF"},
        )
        assert bad_pf.status_code == 200
        assert bad_pf.json()["ok"] is False

        # Reject oversized model at create time.
        huge = client.post(
            "/api/v1/catbench",
            headers=_auth("api-tok"),
            json={"model_id": "org/Huge-70B"},
        )
        assert huge.status_code == 422

        # provider=auto -> Colab when eligible.
        created = client.post(
            "/api/v1/catbench",
            headers=_auth("api-tok"),
            json={"model_id": "Qwen/Qwen3-8B", "provider": "auto", "requester_id": "u-1"},
        )
        assert created.status_code == 201
        job = created.json()
        assert job["kind"] == "catbench"
        assert job["provider_selected"] == "colab"
        app.state.executor.wait_for_idle(timeout_s=5.0)

        # Executor dispatched blockquant.runner.catbench with zero checkpoint env or runpod key.
        assert len(seen_specs) == 1
        bname, spec = seen_specs[0]
        assert bname == "colab"
        assert spec.workload == "catbench"
        assert spec.entrypoint_module == "blockquant.runner.catbench"
        assert spec.extra_env == {}
        assert "runpod_api_key" not in spec.runner_config
        assert "variants" not in spec.runner_config
        assert "checkpoint_repo" not in spec.runner_config

        # Fetch completed job + check enrichment + SSE replay.
        fetched = client.get(f"/api/v1/catbench/{job['id']}", headers=_auth("api-tok"))
        assert fetched.status_code == 200
        body = fetched.json()
        assert body["status"] == "completed"
        assert body["result"]["wall_seconds"] == 42
        assert body["result"]["provider"] == "colab"

        sse = client.get(f"/api/v1/catbench/{job['id']}/events", headers=_auth("api-tok"))
        assert sse.status_code == 200
        assert "event: status" in sse.text
        assert "Prompt 1/2 (SVG)" in sse.text
        assert "python_png_b64" not in sse.text

        # Store endpoint writes local mirror and attaches store_receipt.
        svg_png = tmp_path / "svg.png"
        Image.new("RGBA", (24, 24), (255, 0, 0, 255)).save(svg_png, "PNG")
        stored = client.post(
            f"/api/v1/catbench/{job['id']}/store",
            headers=_auth("api-tok"),
            json={
                "svg_png_b64": base64.b64encode(svg_png.read_bytes()).decode("ascii"),
                "dry_run": True,
            },
        )
        assert stored.status_code == 200
        assert stored.json()["ok"] is True
        assert (tmp_path / "cb-mirror" / "manifest.json").is_file()

        # When Colab is unavailable: provider=colab -> 503, provider=auto -> 409 without ack, 201 with ack.
        colab_ok["eligible"] = False
        assert client.post(
            "/api/v1/catbench",
            headers=_auth("api-tok"),
            json={"model_id": "Qwen/Qwen3-8B", "provider": "colab"},
        ).status_code == 503
        fb409 = client.post(
            "/api/v1/catbench",
            headers=_auth("api-tok"),
            json={"model_id": "Qwen/Qwen3-8B", "provider": "auto"},
        )
        assert fb409.status_code == 409
        assert "ack_runpod_spend" in fb409.json()["detail"]

        # Hold active run to test global lease 409 and /catbench/{id}/stop.
        stop_mode["hold"] = True
        active = client.post(
            "/api/v1/catbench",
            headers=_auth("api-tok"),
            json={"model_id": "Qwen/Qwen3-8B", "provider": "auto", "ack_runpod_spend": True, "requester_id": "u-2"},
        )
        assert active.status_code == 201
        active_id = active.json()["id"]
        assert active.json()["provider_selected"] == "runpod"

        dup = client.post(
            "/api/v1/catbench",
            headers=_auth("api-tok"),
            json={"model_id": "Qwen/Qwen3-4B", "provider": "runpod"},
        )
        assert dup.status_code == 409
        assert "already active" in dup.json()["detail"]

        stopped = client.post(
            f"/api/v1/catbench/{active_id}/stop",
            headers=_auth("api-tok"),
            json={"stopped_by": "u-2", "reason": "user stop"},
        )
        assert stopped.status_code == 200
        assert stopped.json()["job"]["status"] == "stopped"
        hold_stop.set()
        app.state.executor.wait_for_idle(timeout_s=5.0)
        # Global lease released after stop.
        assert app.state.db.acquire_lease("catbench:global", "probe", "catbench", 30.0) is True


def test_retry_handles_corrupted_min_vram_and_alignment_fixes(monkeypatch):
    monkeypatch.setenv("DEFAULT_PROVIDER", "runpod")
    backend = _FakeControlBackend()
    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"runpod": backend},
    )
    with TestClient(app) as client:
        # DEFAULT_PROVIDER env var honored in settings.
        settings_resp = client.get("/api/v1/settings", headers=_auth("api-tok"))
        assert settings_resp.status_code == 200
        assert settings_resp.json()["default_provider"] == "runpod"

        # head_bits=1 and mtp_bits=16.0 accepted by schema.
        j = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "provider": "runpod",
                "head_bits": 1,
                "vision_bits": 1,
                "mtp_bits": 16.0,
            },
        )
        assert j.status_code == 201
        job_id = j.json()["id"]

        # Corrupt min_vram and gpu_count in DB directly to verify defensive fallback on retry.
        app.state.db.update_job(
            job_id,
            status="failed",
            error="network hiccup",
            config={"variants": ["4.0"], "min_vram": "bad", "gpu_count": -3, "size_gb": 14.0},
        )
        retried = client.post(f"/api/v1/jobs/{job_id}/retry", headers=_auth("api-tok"))
        assert retried.status_code == 201
        assert retried.json()["quote"]["min_vram_gb"] >= 24
        assert retried.json()["quote"]["gpu_count"] == 1

        # Quote exposes conflicts key.
        q = client.post(
            "/api/v1/quote",
            headers=_auth("api-tok"),
            json={"model_id": "Qwen/Qwen2.5-7B-Instruct", "variants": ["4.0"], "size_gb": 14.0, "provider": "runpod"},
        )
        assert q.status_code == 200
        assert q.json()["conflicts"] == []

        # GET /api/v1/jobs?stale=true defaults stale_older_than_s from settings.stale_pending_hours.
        assert client.patch(
            "/api/v1/settings",
            headers=_auth("adm-tok"),
            json={"stale_pending_hours": 1},
        ).status_code == 200
        old_job = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={"model_id": "Qwen/Qwen2.5-3B", "variants": ["4.0"], "provider": "runpod"},
        ).json()
        with app.state.db.transaction() as conn:
            conn.execute("UPDATE jobs SET created_at = ? WHERE id = ?", (time.time() - 7200, old_job["id"]))
        stale_list = client.get(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            params={"status": "pending_approval", "stale": "true"},
        )
        assert stale_list.status_code == 200
        assert any(item["id"] == old_job["id"] for item in stale_list.json()["jobs"])


def test_non_oom_retry_persists_sanitized_config_and_executor_handles_corrupt_rows():
    backend = _FakeControlBackend()
    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"runpod": backend},
        runner_factory=_make_fake_runner_factory(),
    )
    with TestClient(app) as client:
        # 1) Non-OOM failed job with corrupted min_vram / gpu_count / size_gb in DB.
        app.state.db.create_job(
            {
                "id": "corrupt-retry-1",
                "kind": "quant",
                "status": "failed",
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "provider_requested": "runpod",
                "provider_selected": "runpod",
                "config": {
                    "variants": ["4.0"],
                    "min_vram": "bad",
                    "gpu_count": -2,
                    "size_gb": "nan-text",
                },
                "quote": {"provider_selected": "runpod", "size_gb": 14.0, "gpu_count": 1},
                "error": "transient network error",
            }
        )
        retried = client.post("/api/v1/jobs/corrupt-retry-1/retry", headers=_auth("api-tok"))
        assert retried.status_code == 201
        new_job = retried.json()
        assert new_job["config"]["min_vram"] == 24
        assert new_job["config"]["gpu_count"] == 1
        assert new_job["config"]["size_gb"] == 14.0

        approved = client.post(
            f"/api/v1/jobs/{new_job['id']}/approve",
            headers=_auth("adm-tok"),
            json={"approved_by": "admin-1"},
        )
        assert approved.status_code == 200
        app.state.executor.wait_for_idle(timeout_s=5.0)

        done_retry = client.get(f"/api/v1/jobs/{new_job['id']}", headers=_auth("api-tok")).json()
        assert done_retry["status"] == "completed"
        assert backend.provisioned[0].min_vram_gb == 24
        assert backend.provisioned[0].gpu_count == 1

        # 2) Direct approval of a pre-existing corrupted row must not crash JobExecutor with ValueError.
        app.state.db.create_job(
            {
                "id": "corrupt-direct-1",
                "kind": "quant",
                "status": "pending_approval",
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "provider_requested": "runpod",
                "provider_selected": "runpod",
                "config": {
                    "variants": ["4.0"],
                    "min_vram": "bad",
                    "gpu_count": "nope",
                    "max_price": "invalid",
                    "size_gb": "bad",
                },
                "quote": {"provider_selected": "runpod", "min_vram_gb": "bad", "gpu_count": "bad"},
            }
        )
        approved_direct = client.post(
            "/api/v1/jobs/corrupt-direct-1/approve",
            headers=_auth("adm-tok"),
            json={"approved_by": "admin-1"},
        )
        assert approved_direct.status_code == 200
        app.state.executor.wait_for_idle(timeout_s=5.0)

        done_direct = client.get("/api/v1/jobs/corrupt-direct-1", headers=_auth("api-tok")).json()
        assert done_direct["status"] == "completed"
        assert backend.provisioned[1].min_vram_gb == 24
        assert backend.provisioned[1].gpu_count == 1


def test_catbench_rejects_zero_size_gb_and_enforces_preflight(monkeypatch):
    import api.routes_catbench as routes_catbench

    pf_calls: list[str] = []

    def _mock_preflight(model_id: str, *, revision: str = "", hf_token: str = "", max_gb: float = 64.0):
        pf_calls.append(model_id)
        return {
            "ok": False,
            "model_id": model_id,
            "revision": revision,
            "gb": 200.0,
            "format": "bf16",
            "error": f"{model_id} exceeds {max_gb} GB limit",
        }

    monkeypatch.setattr(routes_catbench, "preflight_catbench", _mock_preflight)

    backend = _FakeControlBackend()
    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"runpod": backend},
        runner_factory=_make_fake_runner_factory(),
    )
    with TestClient(app) as client:
        # size_gb=0 and negative values must be rejected by schema validation (HTTP 422).
        for bad_size in (0, 0.0, -4.0):
            resp = client.post(
                "/api/v1/catbench",
                headers=_auth("api-tok"),
                json={"model_id": "Org/Huge200GBModel", "size_gb": bad_size, "provider": "runpod"},
            )
            assert resp.status_code == 422

        # Omitting size_gb must always invoke preflight_catbench and fail closed on oversized model.
        omitted = client.post(
            "/api/v1/catbench",
            headers=_auth("api-tok"),
            json={"model_id": "Org/Huge200GBModel", "provider": "runpod"},
        )
        assert omitted.status_code == 422
        assert pf_calls == ["Org/Huge200GBModel"]


def test_catbench_retry_rejected_and_approve_enforces_global_lease():
    backend = _FakeControlBackend()
    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"runpod": backend},
        runner_factory=_make_fake_runner_factory(),
    )
    with TestClient(app) as client:
        # Retrying a failed CatBench job via /jobs/{id}/retry must return HTTP 409.
        app.state.db.create_job(
            {
                "id": "cb-failed-1",
                "kind": "catbench",
                "status": "failed",
                "model_id": "Qwen/Qwen3-8B",
                "provider_requested": "runpod",
                "provider_selected": "runpod",
                "config": {"model_id": "Qwen/Qwen3-8B", "size_gb": 16.0},
                "error": "boom",
            }
        )
        retry_resp = client.post("/api/v1/jobs/cb-failed-1/retry", headers=_auth("api-tok"))
        assert retry_resp.status_code == 409
        assert "POST /api/v1/catbench" in retry_resp.json()["detail"]

        # Approving a pending CatBench job must fail with 409 while catbench:global is held.
        app.state.db.create_job(
            {
                "id": "cb-pending-1",
                "kind": "catbench",
                "status": "pending_approval",
                "model_id": "Qwen/Qwen3-8B",
                "provider_requested": "runpod",
                "provider_selected": "runpod",
                "config": {"model_id": "Qwen/Qwen3-8B", "size_gb": 16.0},
                "quote": {"provider_selected": "runpod", "min_vram_gb": 24},
            }
        )
        assert app.state.db.acquire_lease("catbench:global", "active-cb", "catbench", 300.0) is True
        blocked = client.post(
            "/api/v1/jobs/cb-pending-1/approve",
            headers=_auth("adm-tok"),
            json={"approved_by": "admin-1"},
        )
        assert blocked.status_code == 409
        assert "already active" in blocked.json()["detail"]
        assert app.state.db.get_job("cb-pending-1")["status"] == "pending_approval"

        # Approving a non-pending CatBench job after releasing lease must not leak catbench:global.
        app.state.db.release_lease("catbench:global", owner_id="active-cb")
        bad_approve = client.post(
            "/api/v1/jobs/cb-failed-1/approve",
            headers=_auth("adm-tok"),
            json={"approved_by": "admin-1"},
        )
        assert bad_approve.status_code == 409

        # Now approving the pending CatBench job succeeds and releases the lease on completion.
        ok_approve = client.post(
            "/api/v1/jobs/cb-pending-1/approve",
            headers=_auth("adm-tok"),
            json={"approved_by": "admin-1"},
        )
        assert ok_approve.status_code == 200
        app.state.executor.wait_for_idle(timeout_s=5.0)
        assert app.state.db.get_job("cb-pending-1")["status"] == "completed"
        assert app.state.db.acquire_lease("catbench:global", "probe-after", "catbench", 60.0) is True


def test_approve_active_catbench_and_concurrent_approve_preserve_global_lease(tmp_path):
    started = threading.Event()
    release_run = threading.Event()

    def _blocking_runner_factory(*, on_event=None, on_handle=None, on_lease_renew=None, cancel_event=None):
        class _Runner:
            def run(self, backend, spec):
                handle = backend.provision(spec.compute)
                if on_handle:
                    on_handle(handle)
                started.set()
                release_run.wait(timeout=5.0)
                return RunOutcome(
                    status="complete",
                    handle=handle,
                    result={"status": "complete", "model_id": spec.runner_config["model_id"]},
                )

        return _Runner()

    backend = _FakeControlBackend()
    app = create_app(
        db_path=tmp_path / "approve_race.sqlite",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"runpod": backend},
        runner_factory=_blocking_runner_factory,
        catbench_preflight_fn=lambda m, **kw: {"ok": True, "model_id": m, "revision": "", "gb": 16.0, "format": "bf16"},
    )
    try:
        with TestClient(app) as client:
            # 1) Active CatBench job receiving /approve must return 409 and keep catbench:global held.
            created = client.post(
                "/api/v1/catbench",
                headers=_auth("api-tok"),
                json={"model_id": "Qwen/Qwen3-8B", "provider": "runpod"},
            )
            assert created.status_code == 201
            active_id = created.json()["id"]
            assert started.wait(timeout=3.0)

            dup_approve = client.post(
                f"/api/v1/jobs/{active_id}/approve",
                headers=_auth("adm-tok"),
                json={"approved_by": "admin-1"},
            )
            assert dup_approve.status_code == 409
            lease = app.state.db.get_lease("catbench:global")
            assert lease is not None
            assert lease["owner_id"] == active_id

            blocked_new = client.post(
                "/api/v1/catbench",
                headers=_auth("api-tok"),
                json={"model_id": "Qwen/Qwen3-4B", "provider": "runpod"},
            )
            assert blocked_new.status_code == 409

            release_run.set()
            app.state.executor.wait_for_idle(timeout_s=5.0)

            # 2) Two concurrent /approve calls on one pending_approval CatBench job: 1x 200, 1x 409, lease kept.
            started.clear()
            release_run.clear()
            app.state.db.create_job(
                {
                    "id": "cb-race-1",
                    "kind": "catbench",
                    "status": "pending_approval",
                    "model_id": "Qwen/Qwen3-8B",
                    "provider_requested": "runpod",
                    "provider_selected": "runpod",
                    "config": {"model_id": "Qwen/Qwen3-8B", "size_gb": 16.0},
                    "quote": {"provider_selected": "runpod", "min_vram_gb": 24},
                }
            )
            barrier = threading.Barrier(2)
            statuses: list[int] = []
            lock = threading.Lock()

            def _do_approve() -> None:
                barrier.wait(timeout=3.0)
                resp = client.post(
                    "/api/v1/jobs/cb-race-1/approve",
                    headers=_auth("adm-tok"),
                    json={"approved_by": "admin-race"},
                )
                with lock:
                    statuses.append(resp.status_code)

            t1 = threading.Thread(target=_do_approve)
            t2 = threading.Thread(target=_do_approve)
            t1.start()
            t2.start()
            t1.join(timeout=5.0)
            t2.join(timeout=5.0)

            assert sorted(statuses) == [200, 409]
            assert started.wait(timeout=3.0)
            held = app.state.db.get_lease("catbench:global")
            assert held is not None
            assert held["owner_id"] == "cb-race-1"

            release_run.set()
            app.state.executor.wait_for_idle(timeout_s=5.0)
            assert app.state.db.get_job("cb-race-1")["status"] == "completed"
            assert app.state.db.get_lease("catbench:global") is None
    finally:
        release_run.set()


def test_jobs_endpoint_catbench_enforces_preflight_and_size_cap(monkeypatch):
    import api.routes_catbench as routes_catbench

    pf_calls: list[tuple[str, float]] = []

    def _mock_preflight(model_id: str, *, revision: str = "", hf_token: str = "", max_gb: float = 64.0):
        pf_calls.append((model_id, max_gb))
        if "huge" in model_id.lower() or "gguf" in model_id.lower():
            return {
                "ok": False,
                "model_id": model_id,
                "revision": revision,
                "gb": 200.0,
                "format": "gguf" if "gguf" in model_id.lower() else "bf16",
                "error": f"{model_id} rejected by CatBench preflight",
            }
        return {"ok": True, "model_id": model_id, "revision": revision, "gb": 16.0, "format": "bf16", "error": None}

    monkeypatch.setattr(routes_catbench, "preflight_catbench", _mock_preflight)

    backend = _FakeControlBackend()
    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"runpod": backend},
        runner_factory=_make_fake_runner_factory(),
    )
    with TestClient(app) as client:
        # size_gb=0 must invoke preflight_catbench and reject oversized model with 422.
        zero_resp = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={"kind": "catbench", "model_id": "Org/Huge200GBModel", "size_gb": 0, "provider": "runpod"},
        )
        assert zero_resp.status_code == 422

        # Omitting size_gb must also invoke preflight_catbench and reject unsupported format with 422.
        omitted_resp = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={"kind": "catbench", "model_id": "Org/Model-GGUF", "provider": "runpod"},
        )
        assert omitted_resp.status_code == 422

        # Explicit size_gb above 64 GB cap must be rejected with 422 without launching a GPU.
        cap_resp = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={"kind": "catbench", "model_id": "Org/ValidName", "size_gb": 96.0, "provider": "runpod"},
        )
        assert cap_resp.status_code == 422
        assert pf_calls == [("Org/Huge200GBModel", 64.0), ("Org/Model-GGUF", 64.0)]
        assert backend.provisioned == []

        # Valid model passes preflight via POST /api/v1/jobs kind="catbench".
        ok_resp = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={"kind": "catbench", "model_id": "Qwen/Qwen3-8B", "provider": "runpod"},
        )
        assert ok_resp.status_code == 201
        assert ok_resp.json()["kind"] == "catbench"
        assert ok_resp.json()["config"]["size_gb"] == 16.0
        app.state.executor.wait_for_idle(timeout_s=5.0)
        assert len(backend.provisioned) == 1


def test_safe_positive_int_rejects_fractional_sub_unit_values():
    import api.executor as executor_mod
    import api.routes_jobs as routes_jobs

    for fn in (executor_mod._safe_positive_int, routes_jobs._safe_positive_int):
        assert fn(0.5, 24) == 24
        assert fn("0.5", 24) == 24
        assert fn(0.999, 24) == 24
        assert fn("0.999", 24) == 24
        assert fn(1.9, 24) == 1
        assert fn("1.9", 24) == 1
        assert fn(True, 24) == 24
        assert fn(False, 24) == 24
        assert fn(float("nan"), 24) == 24
        assert fn(float("inf"), 24) == 24
        assert fn("inf", 24) == 24
        assert fn(0, 24) == 24
        assert fn(-4, 24) == 24


def test_colab_oauth_google_env_fallbacks_and_userinfo_email(monkeypatch):
    import httpx

    seen_urls: list[str] = []

    def _oauth_handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        if str(request.url) == "https://oauth.custom.test/token":
            return httpx.Response(
                200,
                json={
                    "access_token": "at-userinfo-secret",
                    "refresh_token": "rt-userinfo-secret",
                    "expires_in": 3600,
                },
            )
        if str(request.url) == "https://oauth.custom.test/userinfo":
            assert request.headers.get("Authorization") == "Bearer at-userinfo-secret"
            return httpx.Response(200, json={"email": "ops-custom@honkware.test"})
        return httpx.Response(404)

    monkeypatch.delenv("COLAB_OAUTH_AUTH_URL", raising=False)
    monkeypatch.delenv("COLAB_OAUTH_TOKEN_URL", raising=False)
    monkeypatch.delenv("COLAB_OAUTH_USERINFO_URL", raising=False)
    monkeypatch.setenv("GOOGLE_OAUTH_AUTH_URL", "https://oauth.custom.test/authorize")
    monkeypatch.setenv("GOOGLE_OAUTH_TOKEN_URL", "https://oauth.custom.test/token")
    monkeypatch.setenv("GOOGLE_OAUTH_USERINFO_URL", "https://oauth.custom.test/userinfo")

    oauth_http = httpx.Client(transport=httpx.MockTransport(_oauth_handler))
    try:
        app = create_app(
            db_path=":memory:",
            api_token="api-tok",
            admin_token="adm-tok",
            secret_key="oauth-fallback-key",
            backends={},
        )
        app.state.colab_oauth_client_id = "cid-custom"
        app.state.colab_oauth_client_secret = "csec-custom"
        app.state.oauth_client = oauth_http

        with TestClient(app) as client:
            start = client.get(
                "/auth/colab/start",
                headers=_auth("adm-tok"),
                params={"label": "ops-custom"},
            )
            assert start.status_code == 200
            start_body = start.json()
            assert start_body["url"] == start_body["auth_url"]
            assert start_body["url"].startswith("https://oauth.custom.test/authorize?")

            cb = client.get(
                "/auth/colab/callback",
                params={"state": start_body["state"], "code": "code-123"},
            )
            assert cb.status_code == 200
            body = cb.json()
            assert body["enrolled"] is True
            assert body["id"] == body["account"]["id"]
            assert body["label"] == "ops-custom"
            assert body["email"] == "ops-custom@honkware.test"
            assert body["account"]["email"] == "ops-custom@honkware.test"
            assert "at-userinfo-secret" not in cb.text
            assert "rt-userinfo-secret" not in cb.text
            assert "https://oauth.custom.test/token" in seen_urls
            assert "https://oauth.custom.test/userinfo" in seen_urls
    finally:
        oauth_http.close()


def test_quote_explicit_colab_returns_503_on_hardware_cap_and_empty_pool():
    from blockquant.db import Database
    from blockquant.providers.colab.backend import ColabBackend
    from blockquant.providers.colab.pool import ColabAccountPool

    db_with_pool = Database(":memory:")
    pool_ready = ColabAccountPool(db_with_pool, secret_key="colab-quote-cap-key")
    pool_ready.enroll_account(
        label="pro-plus-cap",
        refresh_token="rt-cap-1",
        tier="pro_plus",
        cu_balance=100.0,
    )
    app_with_pool = create_app(
        db=db_with_pool,
        colab_pool=pool_ready,
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"colab": ColabBackend(pool=pool_ready, refresh_quota_on_status=False), "runpod": _FakeControlBackend()},
    )
    try:
        with TestClient(app_with_pool) as client:
            r_70b = client.post(
                "/api/v1/quote",
                headers=_auth("api-tok"),
                json={
                    "model_id": "meta-llama/Llama-3.3-70B-Instruct",
                    "variants": ["4.0"],
                    "provider": "colab",
                    "size_gb": 140.0,
                    "params_b": 70.0,
                },
            )
            assert r_70b.status_code == 200
            body_70b = r_70b.json()
            assert body_70b["eligible"] is True
            assert body_70b["provider_selected"] == "colab"
            assert body_70b["colab_tier"] == "H100"
            assert body_70b["shard_streaming"] is True
            assert body_70b["compact_compile"] is True

            r_405b = client.post(
                "/api/v1/quote",
                headers=_auth("api-tok"),
                json={
                    "model_id": "meta-llama/Llama-3.1-405B-Instruct",
                    "variants": ["4.0"],
                    "provider": "colab",
                    "size_gb": 810.0,
                    "params_b": 405.0,
                },
            )
            assert r_405b.status_code == 503
            body_405b = r_405b.json()
            assert body_405b["eligible"] is False
            assert body_405b["provider_selected"] is None
            assert body_405b["fallback_to_runpod"] is False
            assert body_405b["fallback_reason"]
            assert body_405b["error"] == body_405b["fallback_reason"]
            assert body_405b["detail"] == body_405b["fallback_reason"]
            assert isinstance(body_405b["conflicts"], list)
    finally:
        pool_ready.close()
        db_with_pool.close()

    db_empty = Database(":memory:")
    pool_empty = ColabAccountPool(db_empty, secret_key="colab-quote-empty-key")
    app_empty = create_app(
        db=db_empty,
        colab_pool=pool_empty,
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"colab": ColabBackend(pool=pool_empty), "runpod": _FakeControlBackend()},
    )
    try:
        with TestClient(app_empty) as client:
            r_7b = client.post(
                "/api/v1/quote",
                headers=_auth("api-tok"),
                json={
                    "model_id": "Qwen/Qwen2.5-7B-Instruct",
                    "variants": ["4.0"],
                    "provider": "colab",
                    "size_gb": 15.2,
                    "params_b": 7.0,
                },
            )
            assert r_7b.status_code == 503
            body_7b = r_7b.json()
            assert body_7b["eligible"] is False
            assert body_7b["provider_selected"] is None
            assert body_7b["fallback_to_runpod"] is False
            assert body_7b["fallback_reason"]
            assert body_7b["detail"] == body_7b["fallback_reason"]
    finally:
        pool_empty.close()
        db_empty.close()


def test_quanter_role_pending_cancel_and_atomic_slot_lease_enforcement():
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
        missing_req = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "provider": "runpod",
                "role": "quanter",
            },
        )
        assert missing_req.status_code == 422

        # role=quanter stays pending_approval and can be cancelled before approval.
        j_cancel = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "provider": "runpod",
                "requester_id": "quanter-role-1",
                "role": "quanter",
            },
        )
        assert j_cancel.status_code == 201
        assert j_cancel.json()["status"] == "pending_approval"
        assert j_cancel.json()["config"]["quanter_slot"] is True
        assert j_cancel.json()["config"]["requester_role"] == "quanter"
        cancelled = client.post(
            f"/api/v1/jobs/{j_cancel.json()['id']}/cancel",
            headers=_auth("api-tok"),
        )
        assert cancelled.status_code == 200
        assert cancelled.json()["status"] == "cancelled"

        # Two pending quanter jobs: approving the first blocks creating a third and approving the second.
        j1 = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "provider": "runpod",
                "requester_id": "quanter-role-1",
                "role": "quanter",
            },
        )
        assert j1.status_code == 201
        j1_id = j1.json()["id"]

        j2 = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["5.0"],
                "provider": "runpod",
                "requester_id": "quanter-role-1",
                "role": "quanter",
            },
        )
        assert j2.status_code == 201
        j2_id = j2.json()["id"]

        app1 = client.post(
            f"/api/v1/jobs/{j1_id}/approve",
            headers=_auth("adm-tok"),
            json={"approved_by": "admin-1"},
        )
        assert app1.status_code == 200
        assert app1.json()["status"] == "queued"

        j3 = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["6.0"],
                "provider": "runpod",
                "requester_id": "quanter-role-1",
                "role": "quanter",
            },
        )
        assert j3.status_code == 409

        app2 = client.post(
            f"/api/v1/jobs/{j2_id}/approve",
            headers=_auth("adm-tok"),
            json={"approved_by": "admin-1"},
        )
        assert app2.status_code == 409

        # Stopping j1 releases the quanter lease so j2 can be approved.
        for _ in range(50):
            if client.get(f"/api/v1/jobs/{j1_id}", headers=_auth("api-tok")).json()["runs"]:
                break
            time.sleep(0.01)
        stopped = client.post(
            f"/api/v1/jobs/{j1_id}/stop",
            headers=_auth("api-tok"),
            json={"stopped_by": "admin-1"},
        )
        assert stopped.status_code == 200
        assert stopped.json()["job"]["status"] == "stopped"
        app.state.executor.wait_for_idle(timeout_s=5.0)

        app2_retry = client.post(
            f"/api/v1/jobs/{j2_id}/approve",
            headers=_auth("adm-tok"),
            json={"approved_by": "admin-1"},
        )
        assert app2_retry.status_code == 200
        assert app2_retry.json()["status"] == "queued"

        # role=admin promotes is_admin=True and bypasses single-slot quanter limits.
        adm_job = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "provider": "runpod",
                "requester_id": "quanter-role-1",
                "role": "admin",
                "is_quanter": True,
            },
        )
        assert adm_job.status_code == 201
        assert adm_job.json()["config"]["quanter_slot"] is False

        hold.set()
        app.state.executor.wait_for_idle(timeout_s=5.0)


def test_approve_job_rolls_back_status_and_releases_lease_on_start_failure():
    backend = _FakeControlBackend()
    hold = threading.Event()
    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"runpod": backend},
        runner_factory=_make_fake_runner_factory(hold_event=hold),
    )
    with TestClient(app, raise_server_exceptions=False) as client:
        j1 = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "provider": "runpod",
                "requester_id": "quanter-rb-1",
                "role": "quanter",
            },
        )
        assert j1.status_code == 201
        j1_id = j1.json()["id"]

        j2 = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["5.0"],
                "provider": "runpod",
                "requester_id": "quanter-rb-1",
                "role": "quanter",
            },
        )
        assert j2.status_code == 201
        j2_id = j2.json()["id"]

        orig_start = app.state.executor.start_job

        def _boom(_job_id: str) -> None:
            raise RuntimeError("executor startup error")

        app.state.executor.start_job = _boom
        try:
            r_fail = client.post(
                f"/api/v1/jobs/{j1_id}/approve",
                headers=_auth("adm-tok"),
                json={"approved_by": "admin-rb"},
            )
            assert r_fail.status_code == 500
        finally:
            app.state.executor.start_job = orig_start

        assert app.state.db.get_lease("quanter:quanter-rb-1") is None
        j1_after = app.state.db.get_job(j1_id)
        assert j1_after is not None
        assert j1_after["status"] == "pending_approval"
        assert j1_after["approved_by"] is None
        assert j1_after["approved_at"] is None
        assert app.state.db.count_active_jobs_for_requester("quanter-rb-1") == 0

        r_j2 = client.post(
            f"/api/v1/jobs/{j2_id}/approve",
            headers=_auth("adm-tok"),
            json={"approved_by": "admin-rb"},
        )
        assert r_j2.status_code == 200
        assert r_j2.json()["status"] == "queued"

        hold.set()
        app.state.executor.wait_for_idle(timeout_s=5.0)


def test_create_job_and_catbench_release_lease_and_mark_failed_on_start_error():
    backend = _FakeControlBackend()
    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"runpod": backend},
        runner_factory=_make_fake_runner_factory(),
        catbench_preflight_fn=lambda model_id, revision="", hf_token="", max_gb=64.0: {
            "ok": True,
            "model_id": model_id,
            "revision": revision,
            "gb": 12.0,
            "format": "fp16",
        },
    )
    with TestClient(app, raise_server_exceptions=False) as client:
        orig_start = app.state.executor.start_job

        def _boom(_job_id: str) -> None:
            raise RuntimeError("start_job exploded")

        app.state.executor.start_job = _boom
        try:
            r_fail = client.post(
                "/api/v1/jobs",
                headers=_auth("api-tok"),
                json={
                    "model_id": "Qwen/Qwen2.5-7B-Instruct",
                    "variants": ["4.0"],
                    "provider": "runpod",
                    "requester_id": "quanter-create-fail",
                    "is_quanter": True,
                },
            )
            assert r_fail.status_code == 500

            r_cb_fail = client.post(
                "/api/v1/catbench",
                headers=_auth("api-tok"),
                json={
                    "model_id": "Qwen/Qwen2.5-7B-Instruct",
                    "provider": "runpod",
                    "requester_id": "cb-create-fail",
                    "size_gb": 12.0,
                },
            )
            assert r_cb_fail.status_code == 500
        finally:
            app.state.executor.start_job = orig_start

        assert app.state.db.get_lease("quanter:quanter-create-fail") is None
        assert app.state.db.count_active_jobs_for_requester("quanter-create-fail") == 0
        q_jobs, _ = app.state.db.list_jobs(requester_id="quanter-create-fail")
        assert len(q_jobs) == 1
        assert q_jobs[0]["status"] == "failed"
        assert "start_job exploded" in (q_jobs[0]["error"] or "")
        assert q_jobs[0]["failed_at"] is not None

        assert app.state.db.get_lease("catbench:global") is None
        cb_jobs, _ = app.state.db.list_jobs(kind="catbench")
        assert len(cb_jobs) == 1
        assert cb_jobs[0]["status"] == "failed"
        assert "start_job exploded" in (cb_jobs[0]["error"] or "")
        assert cb_jobs[0]["failed_at"] is not None

        # Subsequent creation succeeds once startup is healthy again.
        r_ok = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "provider": "runpod",
                "requester_id": "quanter-create-fail",
                "is_quanter": True,
            },
        )
        assert r_ok.status_code == 201
        app.state.executor.wait_for_idle(timeout_s=5.0)


def test_quanter_requester_id_is_trimmed_and_rejects_whitespace_only():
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
        r_ws = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "provider": "runpod",
                "requester_id": "   ",
                "role": "quanter",
            },
        )
        assert r_ws.status_code == 422

        r_j1 = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "provider": "runpod",
                "requester_id": " q-pad ",
                "role": "quanter",
            },
        )
        assert r_j1.status_code == 201
        assert r_j1.json()["requester_id"] == "q-pad"

        r_app = client.post(
            f"/api/v1/jobs/{r_j1.json()['id']}/approve",
            headers=_auth("adm-tok"),
            json={"approved_by": "admin-pad"},
        )
        assert r_app.status_code == 200

        r_j2 = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["5.0"],
                "provider": "runpod",
                "requester_id": " q-pad ",
                "role": "quanter",
            },
        )
        assert r_j2.status_code == 409

        hold.set()
        app.state.executor.wait_for_idle(timeout_s=5.0)


def test_create_app_boots_without_secret_key_and_colab_routes_fail_closed(monkeypatch):
    monkeypatch.delenv("BLOCKQUANT_SECRET_KEY", raising=False)
    oauth_calls: list[str] = []

    def _oauth_handler(request: httpx.Request) -> httpx.Response:
        oauth_calls.append(f"{request.method} {request.url}")
        return httpx.Response(200, json={"refresh_token": "rt-unexpected", "access_token": "at-unexpected"})

    oauth_client = httpx.Client(transport=httpx.MockTransport(_oauth_handler))
    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"runpod": _FakeControlBackend()},
        oauth_client=oauth_client,
        colab_oauth_token_url="https://oauth.test/token",
    )
    try:
        with TestClient(app) as client:
            health = client.get("/api/v1/health", headers=_auth("api-tok"))
            assert health.status_code == 200

            oauth_start = client.get("/auth/colab/start", headers=_auth("adm-tok"))
            assert oauth_start.status_code == 503

            cb_no_state = client.get("/auth/colab/callback")
            assert cb_no_state.status_code == 503

            assert app.state.db.acquire_lease(
                "colab:oauth_state:valid-state-nokey",
                owner_id="oauth",
                kind="colab_oauth_state",
                ttl_s=600.0,
                metadata={"label": "acct-1", "tier": "pro", "max_concurrency": 1},
            )
            cb_valid_state = client.get(
                "/auth/colab/callback",
                params={"state": "valid-state-nokey", "code": "auth-code-1"},
            )
            assert cb_valid_state.status_code == 503
            assert oauth_calls == []
            assert app.state.db.get_lease("colab:oauth_state:valid-state-nokey") is not None

            enroll = client.post(
                "/api/v1/colab/accounts",
                headers=_auth("adm-tok"),
                json={"label": "no-key", "refresh_token": "rt-no-key"},
            )
            assert enroll.status_code == 503
    finally:
        oauth_client.close()


def test_seeded_colab_db_without_secret_key_reports_colab_unavailable(tmp_path, monkeypatch):
    from cryptography.fernet import Fernet

    from blockquant.db import Database
    from blockquant.providers.colab.pool import ColabAccountPool

    db_file = tmp_path / "seeded_colab.sqlite3"
    seed_db = Database(db_file)
    seed_pool = ColabAccountPool(seed_db, secret_key=Fernet.generate_key().decode("ascii"))
    try:
        seed_pool.enroll_account(
            label="seeded-pro-plus",
            refresh_token="rt-seeded-1",
            tier="pro_plus",
            cu_balance=100.0,
        )
    finally:
        seed_pool.close()
        seed_db.close()

    monkeypatch.setenv("BLOCKQUANT_SECRET_KEY", "")
    app = create_app(
        db_path=db_file,
        api_token="api-tok",
        admin_token="adm-tok",
    )
    with TestClient(app) as client:
        status = app.state.colab_pool.pool_status()
        assert status["available"] is False
        assert status["total_accounts"] == 1
        assert status["enabled_accounts"] == 1
        assert status["eligible_accounts"] == 0
        assert status["reason"] == "BLOCKQUANT_SECRET_KEY is not configured"

        health = client.get("/api/v1/health", headers=_auth("adm-tok"))
        assert health.status_code == 200
        colab_health = health.json()["providers"]["colab"]
        assert colab_health["available"] is False
        assert colab_health["details"]["reason"] == "BLOCKQUANT_SECRET_KEY is not configured"

        quote = client.post(
            "/api/v1/quote",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "provider": "colab",
                "size_gb": 15.2,
                "params_b": 7.0,
            },
        )
        assert quote.status_code == 503
        qbody = quote.json()
        assert qbody["eligible"] is False
        assert qbody["provider_selected"] is None
        assert qbody["fallback_reason"] == "BLOCKQUANT_SECRET_KEY is not configured"
        assert qbody["detail"] == "BLOCKQUANT_SECRET_KEY is not configured"


def test_health_and_auto_quote_reflect_live_colab_ccu_info_and_exhaustion():
    import json

    import httpx

    from blockquant.db import Database
    from blockquant.providers.colab.backend import ColabBackend
    from blockquant.providers.colab.client import ColabClient
    from blockquant.providers.colab.pool import ColabAccountPool

    db = Database(":memory:")
    pool = ColabAccountPool(db, secret_key="live-api-ccu-key")
    pool.enroll_account(
        label="live-pro",
        refresh_token="rt-live-api",
        access_token="at-live-api",
        token_expiry=time.time() + 3600.0,
        tier="pro",
    )
    balance_state = {"cu": 140.0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/tun/m/ccu-info"):
            body = {
                "currentBalance": balance_state["cu"],
                "consumptionRateHourly": 6.5,
                "proTier": "pro_plus",
            }
            return httpx.Response(200, text=")]}'\n" + json.dumps(body))
        return httpx.Response(404)

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    colab_client = ColabClient(http_client=http_client, api_base_url="https://colab.test")
    colab_be = ColabBackend(pool, client=colab_client, _sleep=lambda _: None)
    app = create_app(
        db=db,
        colab_pool=pool,
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"colab": colab_be, "runpod": _FakeControlBackend()},
    )
    try:
        with TestClient(app) as client:
            h_admin = client.get("/api/v1/health", headers=_auth("adm-tok"))
            assert h_admin.status_code == 200
            colab_h = h_admin.json()["providers"]["colab"]
            assert colab_h["available"] is True
            assert colab_h["balance"] == pytest.approx(140.0)
            assert colab_h["rate_per_hour"] == pytest.approx(6.5)

            q1 = client.post(
                "/api/v1/quote",
                headers=_auth("api-tok"),
                json={
                    "model_id": "Qwen/Qwen2.5-7B-Instruct",
                    "variants": ["4.0"],
                    "provider": "auto",
                    "size_gb": 15.2,
                    "params_b": 7.0,
                },
            )
            assert q1.status_code == 200
            assert q1.json()["provider_selected"] == "colab"
            assert q1.json()["fallback_to_runpod"] is False

            # Exhaust live CU balance; auto quote must flip to RunPod with explicit spend ack.
            balance_state["cu"] = 0.0
            q2 = client.post(
                "/api/v1/quote",
                headers=_auth("api-tok"),
                json={
                    "model_id": "Qwen/Qwen2.5-7B-Instruct",
                    "variants": ["4.0"],
                    "provider": "auto",
                    "size_gb": 15.2,
                    "params_b": 7.0,
                },
            )
            assert q2.status_code == 200
            body2 = q2.json()
            assert body2["provider_selected"] == "runpod"
            assert body2["fallback_to_runpod"] is True
            assert body2["requires_runpod_spend_ack"] is True
            assert "out of compute units" in (body2["fallback_reason"] or "")
    finally:
        colab_client.close()
        http_client.close()
        pool.close()
        db.close()


def test_job_record_exposes_fallback_fields_and_preflights_omitted_size_gb():
    from blockquant.db import Database
    from blockquant.providers.colab.backend import ColabBackend
    from blockquant.providers.colab.pool import ColabAccountPool

    db = Database(":memory:")
    pool = ColabAccountPool(db, secret_key="job-fallback-test-key")
    pool.enroll_account(
        label="pro-plus-1",
        refresh_token="rt-fb-1",
        access_token="at-fb-1",
        token_expiry=time.time() + 3600.0,
        tier="pro_plus",
        cu_balance=120.0,
    )

    preflight_calls: list[str] = []

    def fake_preflight(model_id: str, **_kwargs):
        preflight_calls.append(model_id)
        if "405B" in model_id:
            return {"size_gb": 810.0, "params_b": 405.0, "is_moe": False, "vocab_size": 128256, "layers": 126, "hidden_size": 16384}
        if "70B" in model_id:
            return {"size_gb": 140.0, "params_b": 70.0, "is_moe": False, "vocab_size": 128256, "layers": 80, "hidden_size": 8192}
        return {"size_gb": 15.2, "params_b": 7.0, "is_moe": False, "vocab_size": 152064}

    app = create_app(
        db=db,
        colab_pool=pool,
        api_token="api-tok",
        admin_token="adm-tok",
        preflight_fn=fake_preflight,
        backends={
            "colab": ColabBackend(pool, refresh_quota_on_status=False),
            "runpod": _FakeControlBackend(),
        },
    )
    try:
        with TestClient(app) as client:
            # 7B model with omitted size_gb routes to Colab with False fallback fields.
            r_7b = client.post(
                "/api/v1/jobs",
                headers=_auth("api-tok"),
                json={
                    "model_id": "Qwen/Qwen2.5-7B-Instruct",
                    "variants": ["4.0"],
                    "provider": "auto",
                },
            )
            assert r_7b.status_code == 201
            j_7b = r_7b.json()
            assert j_7b["provider_selected"] == "colab"
            assert j_7b["fallback_to_runpod"] is False
            assert j_7b["fallback_reason"] is None
            assert j_7b["requires_runpod_spend_ack"] is False
            assert j_7b["quote"]["fallback_to_runpod"] is False

            # 70B model with omitted size_gb preflights and routes to Colab H100 with shard streaming.
            r_70b = client.post(
                "/api/v1/jobs",
                headers=_auth("api-tok"),
                json={
                    "model_id": "meta-llama/Llama-3.3-70B-Instruct",
                    "variants": ["4.0"],
                    "provider": "auto",
                },
            )
            assert r_70b.status_code == 201
            j_70b = r_70b.json()
            assert j_70b["provider_selected"] == "colab"
            assert j_70b["quote"]["colab_tier"] == "H100"
            assert j_70b["config"]["shard_streaming"] is True
            assert j_70b["config"]["compact_compile"] is True
            assert j_70b["config"]["layers"] == 80
            assert j_70b["config"]["hidden_size"] == 8192

            # 405B model with omitted size_gb must preflight and fall back to RunPod with top-level visibility.
            r_405b = client.post(
                "/api/v1/jobs",
                headers=_auth("api-tok"),
                json={
                    "model_id": "meta-llama/Llama-3.1-405B-Instruct",
                    "variants": ["4.0"],
                    "provider": "auto",
                },
            )
            assert r_405b.status_code == 201
            j_405b = r_405b.json()
            assert j_405b["provider_selected"] == "runpod"
            assert j_405b["fallback_to_runpod"] is True
            assert j_405b["requires_runpod_spend_ack"] is True
            assert j_405b["fallback_reason"]
            assert j_405b["fallback_reason"] == j_405b["quote"]["fallback_reason"]
            assert j_405b["config"]["size_gb"] == pytest.approx(810.0)
            assert j_405b["config"]["params_b"] == pytest.approx(405.0)

            fetched = client.get(f"/api/v1/jobs/{j_405b['id']}", headers=_auth("api-tok"))
            assert fetched.status_code == 200
            fbody = fetched.json()
            assert fbody["fallback_to_runpod"] is True
            assert fbody["requires_runpod_spend_ack"] is True
            assert fbody["fallback_reason"] == j_405b["quote"]["fallback_reason"]
            assert preflight_calls == [
                "Qwen/Qwen2.5-7B-Instruct",
                "meta-llama/Llama-3.3-70B-Instruct",
                "meta-llama/Llama-3.1-405B-Instruct",
            ]
    finally:
        pool.close()
        db.close()


def test_quote_auto_checks_existing_variants_and_binds_hf_token(monkeypatch):
    import api.routes_jobs as routes_jobs

    monkeypatch.setenv("HF_ORG", "Honkware")
    monkeypatch.setenv("HF_TOKEN", "hf_quote_test_token")

    monkeypatch.setattr(
        routes_jobs,
        "preflight_model",
        lambda *_a, **_kw: {
            "size_gb": 15.2,
            "params_b": 7.0,
            "is_moe": False,
            "has_vision": False,
            "default_vision_bits": None,
            "vocab_size": 152064,
        },
    )

    inspected: list[tuple[str, str, str]] = []

    def fake_inspect(owner, repo_name, *, hf_token="", **_kw):
        inspected.append((owner, repo_name, hf_token))
        if "6.0bpw" in repo_name:
            return {
                "exists": True,
                "settings_match": True,
                "reason": None,
                "quant_config": {"bits": 6.0},
                "repo_id": f"{owner}/{repo_name}",
                "url": f"https://huggingface.co/{owner}/{repo_name}",
            }
        return {
            "exists": False,
            "settings_match": False,
            "reason": None,
            "quant_config": None,
            "repo_id": f"{owner}/{repo_name}",
            "url": f"https://huggingface.co/{owner}/{repo_name}",
        }

    monkeypatch.setattr(routes_jobs, "inspect_existing_repo", fake_inspect)

    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"runpod": _FakeControlBackend()},
    )
    with TestClient(app) as client:
        # check_existing omitted + size_gb omitted + HF_ORG set -> auto-filters existing 6.0 variant.
        resp = client.post(
            "/api/v1/quote",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0bpw", "6.0bpw"],
                "provider": "runpod",
            },
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["already_uploaded"] == ["6.0"]
        assert body["variants_to_run"] == ["4.0"]
        assert len(inspected) == 2
        assert all(tok == "hf_quote_test_token" for _, _, tok in inspected)

        # Explicit check_existing=False skips existing repo inspection.
        inspected.clear()
        resp_skip = client.post(
            "/api/v1/quote",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0bpw", "6.0bpw"],
                "provider": "runpod",
                "check_existing": False,
            },
        )
        assert resp_skip.status_code == 200
        body_skip = resp_skip.json()
        assert body_skip["already_uploaded"] == []
        assert body_skip["variants_to_run"] == ["4.0", "6.0"]
        assert inspected == []


def test_stop_during_inflight_provision_waits_for_pod_cleanup():
    entered_provision = threading.Event()
    running_pods: set[str] = set()

    class _SlowProvisionBackend(_FakeControlBackend):
        def provision(self, spec: ComputeSpec) -> InstanceHandle:
            entered_provision.set()
            time.sleep(0.04)
            h = super().provision(spec)
            running_pods.add(h.instance_id)
            return h

        def terminate(self, handle: InstanceHandle) -> bool:
            running_pods.discard(handle.instance_id)
            return super().terminate(handle)

    backend = _SlowProvisionBackend()

    def _runner_factory(*, on_event=None, on_handle=None, on_lease_renew=None, cancel_event=None):
        class _Runner:
            def run(self, b, spec):
                h = None
                try:
                    h = b.provision(spec.compute)
                    if on_handle:
                        on_handle(h)
                    if cancel_event is not None and cancel_event.is_set():
                        return RunOutcome(status="cancelled", handle=h)
                    return RunOutcome(status="complete", handle=h, result={"outputs": []})
                finally:
                    if h is not None:
                        b.terminate(h)

        return _Runner()

    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"runpod": backend},
        runner_factory=_runner_factory,
    )
    with TestClient(app) as client:
        created = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "provider": "runpod",
                "auto_start": True,
            },
        )
        assert created.status_code == 201
        job_id = created.json()["id"]
        assert entered_provision.wait(timeout=2.0)

        stopped = client.post(
            f"/api/v1/jobs/{job_id}/stop",
            headers=_auth("api-tok"),
            json={"reason": "stop during provision"},
        )
        assert stopped.status_code == 200
        assert stopped.json()["job"]["status"] == "stopped"
        assert running_pods == set()
        assert len(backend.provisioned) == 1
        assert backend.terminated == ["pod-fake-1"]


def test_retry_promotes_uploaded_donor_and_clears_stale_needs_donor():
    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"runpod": _FakeControlBackend()},
    )
    db = app.state.db
    with TestClient(app) as client:
        # Case 1: SC job uploaded its 6.0 donor before failing on target 4.0.
        sc_job = db.create_job(
            {
                "id": "job-sc-donor-retry",
                "kind": "quant",
                "status": "failed",
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "provider_requested": "runpod",
                "provider_selected": "runpod",
                "config": {
                    "model_id": "Qwen/Qwen2.5-7B-Instruct",
                    "variants": ["4.0"],
                    "sc": True,
                    "needs_donor": True,
                    "donor_bpw": "6.0",
                    "donor_repo": None,
                    "size_gb": 15.2,
                },
                "quote": {"needs_donor": True, "donor_bpw": "6.0", "size_gb": 15.2},
                "result": {
                    "outputs": [
                        {
                            "variant": "6.0",
                            "donor": True,
                            "hf_repo_id": "Honkware/Qwen2.5-7B-Instruct-exl3-6.0bpw",
                        }
                    ]
                },
                "error": "interrupted after donor",
            }
        )
        r1 = client.post(f"/api/v1/jobs/{sc_job['id']}/retry", headers=_auth("api-tok"))
        assert r1.status_code == 201
        retried_sc = r1.json()
        assert retried_sc["config"]["donor_repo"] == "Honkware/Qwen2.5-7B-Instruct-exl3-6.0bpw"
        assert retried_sc["config"]["donor_bpw"] is None
        assert retried_sc["config"].get("needs_donor") is not True
        assert retried_sc["quote"]["needs_donor"] is False

        # Case 2: Non-SC job with stale needs_donor/donor_bpw in config and quote.
        plain_job = db.create_job(
            {
                "id": "job-plain-stale-donor",
                "kind": "quant",
                "status": "stopped",
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "provider_requested": "runpod",
                "provider_selected": "runpod",
                "config": {
                    "model_id": "Qwen/Qwen2.5-7B-Instruct",
                    "variants": ["4.0"],
                    "sc": False,
                    "needs_donor": True,
                    "donor_bpw": "6.0",
                    "size_gb": 15.2,
                },
                "quote": {"needs_donor": True, "donor_bpw": "6.0", "size_gb": 15.2},
            }
        )
        r2 = client.post(f"/api/v1/jobs/{plain_job['id']}/retry", headers=_auth("api-tok"))
        assert r2.status_code == 201
        retried_plain = r2.json()
        assert retried_plain["config"]["donor_bpw"] is None
        assert retried_plain["config"].get("needs_donor") is not True
        assert retried_plain["quote"]["needs_donor"] is False


def test_retry_donor_edge_cases_variant_whitespace_and_none_fallback():
    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"runpod": _FakeControlBackend()},
    )
    db = app.state.db
    with TestClient(app) as client:
        # Donor output without a variant key alongside a completed variant must not inject "None".
        j_no_var = db.create_job(
            {
                "id": "job-sc-donor-no-variant",
                "kind": "quant",
                "status": "failed",
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "provider_requested": "runpod",
                "provider_selected": "runpod",
                "config": {
                    "model_id": "Qwen/Qwen2.5-7B-Instruct",
                    "variants": ["3.0", "4.0"],
                    "sc": True,
                    "needs_donor": True,
                    "donor_bpw": "6.0",
                    "donor_repo": None,
                    "size_gb": 15.2,
                },
                "quote": {"needs_donor": True, "donor_bpw": "6.0", "size_gb": 15.2},
                "result": {
                    "outputs": [
                        {
                            "donor": True,
                            "hf_repo_id": "  Honkware/Qwen2.5-7B-Instruct-exl3-6.0bpw  ",
                        },
                        {
                            "variant": None,
                            "donor": False,
                            "hf_repo_id": "Honkware/Qwen2.5-7B-Instruct-exl3-extra",
                        },
                        {
                            "variant": "3.0",
                            "hf_repo_id": "Honkware/Qwen2.5-7B-Instruct-exl3-3.0bpw",
                        },
                    ]
                },
            }
        )
        r1 = client.post(f"/api/v1/jobs/{j_no_var['id']}/retry", headers=_auth("api-tok"))
        assert r1.status_code == 201
        b1 = r1.json()
        assert b1["config"]["donor_repo"] == "Honkware/Qwen2.5-7B-Instruct-exl3-6.0bpw"
        assert b1["config"]["donor_bpw"] is None
        assert b1["config"].get("needs_donor") is not True
        assert b1["quote"]["needs_donor"] is False
        assert b1["quote"]["donor_bpw"] is None
        assert b1["config"]["variants"] == ["4.0"]
        assert b1["config"]["already_uploaded"] == ["3.0"]
        assert b1["quote"]["already_uploaded"] == ["3.0"]

        # Whitespace-only donor_repo and donor hf_repo_id must neither promote nor clear needs_donor.
        j_ws = db.create_job(
            {
                "id": "job-sc-donor-whitespace",
                "kind": "quant",
                "status": "failed",
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "provider_requested": "runpod",
                "provider_selected": "runpod",
                "config": {
                    "model_id": "Qwen/Qwen2.5-7B-Instruct",
                    "variants": ["4.0"],
                    "sc": True,
                    "needs_donor": True,
                    "donor_bpw": "6.0",
                    "donor_repo": "   ",
                    "size_gb": 15.2,
                },
                "quote": {"needs_donor": True, "donor_bpw": "6.0", "size_gb": 15.2},
                "result": {
                    "outputs": [
                        {
                            "variant": "6.0",
                            "donor": True,
                            "hf_repo_id": "   ",
                        }
                    ]
                },
            }
        )
        r2 = client.post(f"/api/v1/jobs/{j_ws['id']}/retry", headers=_auth("api-tok"))
        assert r2.status_code == 201
        b2 = r2.json()
        assert b2["config"]["donor_repo"] is None
        assert b2["config"]["donor_bpw"] == "6.0"
        assert b2["config"].get("already_uploaded", []) == []
        assert b2["quote"]["already_uploaded"] == []
        assert b2["quote"]["needs_donor"] is True
        assert b2["quote"]["donor_bpw"] == "6.0"

        # Explicit None needs_donor and blank donor_bpw in config fall back to the parent quote.
        j_none = db.create_job(
            {
                "id": "job-sc-needs-donor-none",
                "kind": "quant",
                "status": "failed",
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "provider_requested": "runpod",
                "provider_selected": "runpod",
                "config": {
                    "model_id": "Qwen/Qwen2.5-7B-Instruct",
                    "variants": ["4.0"],
                    "sc": True,
                    "needs_donor": None,
                    "donor_bpw": "   ",
                    "donor_repo": None,
                    "size_gb": 15.2,
                },
                "quote": {"needs_donor": True, "donor_bpw": "6.0", "size_gb": 15.2},
            }
        )
        r3 = client.post(f"/api/v1/jobs/{j_none['id']}/retry", headers=_auth("api-tok"))
        assert r3.status_code == 201
        b3 = r3.json()
        assert b3["config"]["donor_repo"] is None
        assert b3["config"]["donor_bpw"] == "6.0"
        assert b3["quote"]["needs_donor"] is True
        assert b3["quote"]["donor_bpw"] == "6.0"


def test_stop_race_with_fast_eviction_preserves_stopped_status_and_attribution():
    def _run_case(*, custom_raising_runner: bool) -> None:
        in_wait_ready = threading.Event()
        evicted = threading.Event()
        term_calls = {"n": 0}
        term_lock = threading.Lock()

        class _EvictionRaceBackend(_FakeControlBackend):
            def provision(self, spec: ComputeSpec) -> InstanceHandle:
                self.provisioned.append(spec)
                return InstanceHandle(
                    backend="runpod",
                    instance_id="pod-race-1",
                    gpu_type=spec.gpu_type or "NVIDIA GeForce RTX 4090",
                    gpu_count=spec.gpu_count,
                    vram_gb=24,
                    cost_per_hour=0.45,
                )

            def wait_ready(self, handle: InstanceHandle, timeout_s: int = 600) -> InstanceHandle:
                in_wait_ready.set()
                evicted.wait(timeout=5.0)
                raise BackendError(f"Pod {handle.instance_id} was terminated")

            def terminate(self, handle: InstanceHandle) -> bool:
                with term_lock:
                    term_calls["n"] += 1
                    call_num = term_calls["n"]
                evicted.set()
                if call_num == 1:
                    time.sleep(0.08)
                self.terminated.append(handle.instance_id)
                return True

        runner_factory = None
        if custom_raising_runner:
            def _raising_factory(*, on_event=None, on_handle=None, on_lease_renew=None, cancel_event=None):
                class _RaisingRunner:
                    def run(self, b, spec):
                        h = b.provision(spec.compute)
                        if on_handle:
                            on_handle(h)
                        try:
                            b.wait_ready(h, timeout_s=spec.ready_timeout_s)
                        finally:
                            b.terminate(h)

                return _RaisingRunner()

            runner_factory = _raising_factory

        backend = _EvictionRaceBackend()
        app = create_app(
            db_path=":memory:",
            api_token="api-tok",
            admin_token="adm-tok",
            backends={"runpod": backend},
            runner_factory=runner_factory,
        )
        with TestClient(app) as client:
            created = client.post(
                "/api/v1/jobs",
                headers=_auth("api-tok"),
                json={
                    "model_id": "Qwen/Qwen2.5-7B-Instruct",
                    "variants": ["4.0"],
                    "provider": "runpod",
                    "auto_start": True,
                },
            )
            assert created.status_code == 201
            job_id = created.json()["id"]
            assert in_wait_ready.wait(timeout=5.0)

            stopped = client.post(
                f"/api/v1/jobs/{job_id}/stop",
                headers=_auth("api-tok"),
                json={"stopped_by": "ops-race", "reason": "operator abort"},
            )
            assert stopped.status_code == 200
            stop_body = stopped.json()
            assert "pod-race-1" in stop_body["terminated_instances"]
            job = stop_body["job"]
            assert job["status"] == "stopped"
            assert job["stopped_by"] == "ops-race"
            assert "BackendError" not in (job.get("error") or "")
            assert job["failed_at"] is None
            assert job["stopped_at"] is not None

            app.state.executor.wait_for_idle(timeout_s=5.0)

            settled = client.get(f"/api/v1/jobs/{job_id}", headers=_auth("api-tok")).json()
            assert settled["status"] == "stopped"
            assert settled["stopped_by"] == "ops-race"
            assert "BackendError" not in (settled.get("error") or "")
            assert settled["failed_at"] is None
            assert settled["stopped_at"] is not None
            assert len(settled["runs"]) == 1
            for run in settled["runs"]:
                assert run["status"] == "stopped"
                assert run["error"] is None

    _run_case(custom_raising_runner=False)
    _run_case(custom_raising_runner=True)


def test_concurrent_double_stop_returns_stopped_without_duplicate_events():
    in_wait = threading.Event()
    evicted = threading.Event()

    class _SlowStopBackend(_FakeControlBackend):
        def wait_ready(self, handle: InstanceHandle, timeout_s: int = 600) -> InstanceHandle:
            in_wait.set()
            evicted.wait(timeout=5.0)
            raise BackendError(f"Pod {handle.instance_id} was terminated")

        def terminate(self, handle: InstanceHandle) -> bool:
            evicted.set()
            time.sleep(0.05)
            return super().terminate(handle)

    backend = _SlowStopBackend()
    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"runpod": backend},
    )
    with TestClient(app) as client:
        created = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "provider": "runpod",
                "auto_start": True,
            },
        )
        assert created.status_code == 201
        job_id = created.json()["id"]
        assert in_wait.wait(timeout=5.0)

        results: list[tuple[int, dict[str, Any]]] = []
        barrier = threading.Barrier(2)

        def _do_stop(who: str) -> None:
            barrier.wait(timeout=5.0)
            resp = client.post(
                f"/api/v1/jobs/{job_id}/stop",
                headers=_auth("api-tok"),
                json={"stopped_by": who, "reason": "concurrent stop"},
            )
            results.append((resp.status_code, resp.json()))

        t1 = threading.Thread(target=_do_stop, args=("op-a",))
        t2 = threading.Thread(target=_do_stop, args=("op-b",))
        t1.start()
        t2.start()
        t1.join(timeout=5.0)
        t2.join(timeout=5.0)
        app.state.executor.wait_for_idle(timeout_s=5.0)

        codes = sorted(code for code, _ in results)
        assert codes in ([200, 200], [200, 409])
        for code, body in results:
            if code == 200:
                assert body["job"]["status"] == "stopped"
        final = app.state.db.get_job(job_id, include_runs=True)
        assert final is not None
        assert final["status"] == "stopped"
        assert final["stopped_by"] in ("op-a", "op-b")
        assert final["failed_at"] is None
        stopped_events = [
            ev for ev in app.state.db.list_events(job_id)
            if ev["kind"] == "status" and ev["payload"].get("status") == "stopped"
        ]
        assert len(stopped_events) == 1


def test_create_job_preserves_needs_donor_and_donor_bpw_through_quote_and_retry():
    hold = threading.Event()
    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"runpod": _FakeControlBackend()},
        runner_factory=_make_fake_runner_factory(hold_event=hold),
    )
    with TestClient(app) as client:
        quote_resp = client.post(
            "/api/v1/quote",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["3.0", "4.0"],
                "provider": "runpod",
                "sc": True,
                "head_bits": 6,
                "needs_donor": True,
                "donor_bpw": "6.0",
                "size_gb": 15.2,
                "params_b": 7.6,
            },
        )
        assert quote_resp.status_code == 200
        baseline = quote_resp.json()
        assert baseline["needs_donor"] is True
        assert baseline["donor_bpw"] == "6.0"

        # Case 1: explicit needs_donor=True + donor_bpw="6.0".
        c1 = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["3.0", "4.0"],
                "provider": "runpod",
                "sc": True,
                "head_bits": 6,
                "needs_donor": True,
                "donor_bpw": "6.0",
                "size_gb": 15.2,
                "params_b": 7.6,
            },
        )
        assert c1.status_code == 201
        j1 = c1.json()
        assert j1["config"]["needs_donor"] is True
        assert j1["config"]["donor_bpw"] == "6.0"
        assert j1["config"]["donor_repo"] is None
        assert j1["quote"]["needs_donor"] is True
        assert j1["quote"]["donor_bpw"] == "6.0"
        assert j1["quote"]["low_hours"] == baseline["low_hours"]
        assert j1["quote"]["high_hours"] == baseline["high_hours"]
        assert j1["quote"]["low_usd"] == baseline["low_usd"]
        assert j1["quote"]["high_usd"] == baseline["high_usd"]

        # Case 2: needs_donor omitted + donor_bpw="6.0" infers needs_donor=True and survives approve -> stop -> retry.
        c2 = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["3.0", "4.0"],
                "provider": "runpod",
                "sc": True,
                "head_bits": 6,
                "donor_bpw": "6.0",
                "size_gb": 15.2,
                "params_b": 7.6,
            },
        )
        assert c2.status_code == 201
        j2 = c2.json()
        assert j2["config"]["needs_donor"] is True
        assert j2["config"]["donor_bpw"] == "6.0"
        assert j2["quote"]["needs_donor"] is True
        assert j2["quote"]["donor_bpw"] == "6.0"
        assert j2["quote"]["low_hours"] == baseline["low_hours"]
        assert j2["quote"]["low_usd"] == baseline["low_usd"]

        app_resp = client.post(
            f"/api/v1/jobs/{j2['id']}/approve",
            headers=_auth("adm-tok"),
            json={"approved_by": "admin"},
        )
        assert app_resp.status_code == 200
        stop_resp = client.post(
            f"/api/v1/jobs/{j2['id']}/stop",
            headers=_auth("api-tok"),
            json={"stopped_by": "admin", "reason": "stop before donor"},
        )
        assert stop_resp.status_code == 200
        hold.set()
        app.state.executor.wait_for_idle(timeout_s=5.0)

        retry_resp = client.post(f"/api/v1/jobs/{j2['id']}/retry", headers=_auth("api-tok"))
        assert retry_resp.status_code == 201
        retried = retry_resp.json()
        assert retried["config"]["needs_donor"] is True
        assert retried["config"]["donor_bpw"] == "6.0"
        assert retried["quote"]["needs_donor"] is True
        assert retried["quote"]["donor_bpw"] == "6.0"
        assert retried["quote"]["low_hours"] == baseline["low_hours"]
        assert retried["quote"]["low_usd"] == baseline["low_usd"]

        # Case 3: sc=False forces needs_donor=False and donor_bpw=None.
        c3 = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "provider": "runpod",
                "sc": False,
                "needs_donor": True,
                "donor_bpw": "6.0",
                "size_gb": 15.2,
            },
        )
        assert c3.status_code == 201
        j3 = c3.json()
        assert j3["config"]["needs_donor"] is False
        assert j3["config"]["donor_bpw"] is None
        assert j3["quote"]["needs_donor"] is False
        assert j3["quote"]["donor_bpw"] is None

        # Case 4: non-empty donor_repo forces needs_donor=False and donor_bpw=None.
        c4 = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "provider": "runpod",
                "sc": True,
                "head_bits": 6,
                "needs_donor": True,
                "donor_repo": "  Honkware/existing-donor  ",
                "donor_bpw": "6.0",
                "size_gb": 15.2,
            },
        )
        assert c4.status_code == 201
        j4 = c4.json()
        assert j4["config"]["donor_repo"] == "Honkware/existing-donor"
        assert j4["config"]["needs_donor"] is False
        assert j4["config"]["donor_bpw"] is None
        assert j4["quote"]["needs_donor"] is False
        assert j4["quote"]["donor_bpw"] is None


def test_retry_strips_and_filters_blank_already_uploaded_entries():
    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"runpod": _FakeControlBackend()},
    )
    db = app.state.db
    with TestClient(app) as client:
        dirty = db.create_job(
            {
                "id": "job-dirty-already-uploaded",
                "kind": "quant",
                "status": "failed",
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "provider_requested": "runpod",
                "provider_selected": "runpod",
                "config": {
                    "model_id": "Qwen/Qwen2.5-7B-Instruct",
                    "variants": ["3.0", "4.0"],
                    "already_uploaded": ["", "   ", None, " 3.0 "],
                    "size_gb": 15.2,
                },
                "quote": {"size_gb": 15.2},
                "result": {
                    "outputs": [
                        {
                            "variant": "3.0",
                            "hf_repo_id": "Honkware/Qwen2.5-7B-Instruct-exl3-3.0bpw",
                        }
                    ]
                },
            }
        )
        r1 = client.post(f"/api/v1/jobs/{dirty['id']}/retry", headers=_auth("api-tok"))
        assert r1.status_code == 201
        b1 = r1.json()
        assert b1["config"]["already_uploaded"] == ["3.0"]
        assert b1["quote"]["already_uploaded"] == ["3.0"]
        assert b1["config"]["variants"] == ["4.0"]

        all_blank = db.create_job(
            {
                "id": "job-all-blank-already-uploaded",
                "kind": "quant",
                "status": "stopped",
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "provider_requested": "runpod",
                "provider_selected": "runpod",
                "config": {
                    "model_id": "Qwen/Qwen2.5-7B-Instruct",
                    "variants": ["4.0"],
                    "already_uploaded": ["", "   ", None],
                    "size_gb": 15.2,
                },
                "quote": {"size_gb": 15.2},
            }
        )
        r2 = client.post(f"/api/v1/jobs/{all_blank['id']}/retry", headers=_auth("api-tok"))
        assert r2.status_code == 201
        b2 = r2.json()
        assert b2["config"].get("already_uploaded", []) == []
        assert b2["quote"]["already_uploaded"] == []


def test_catbench_store_rejects_path_traversal_and_corrupt_images(tmp_path):
    import base64
    from io import BytesIO
    from PIL import Image

    buf = BytesIO()
    Image.new("RGBA", (16, 16), (120, 180, 220, 255)).save(buf, "PNG")
    valid_png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    corrupt_png_b64 = base64.b64encode(b"not-a-valid-png").decode("ascii")

    mirror_dir = tmp_path / "mirror"
    app = create_app(
        db_path=tmp_path / "control.db",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={},
        catbench_mirror_dir=mirror_dir,
    )
    with TestClient(app) as client:
        app.state.db.create_job(
            {
                "id": "cb-store-sec",
                "kind": "catbench",
                "status": "completed",
                "model_id": "Qwen/Qwen3-8B",
                "provider_requested": "runpod",
                "provider_selected": "runpod",
                "result": {
                    "model_id": "Qwen/Qwen3-8B",
                    "svg": "<svg><circle r='5'/></svg>",
                    "python_source": "import matplotlib.pyplot as plt\n",
                    "python_png_b64": valid_png_b64,
                },
            }
        )

        for bad_name in ("../../escaped_pwn", "/etc/passwd", "a/b", "..\\x", ".hidden"):
            resp = client.post(
                "/api/v1/catbench/cb-store-sec/store",
                headers=_auth("api-tok"),
                json={"svg_png_b64": valid_png_b64, "display_name": bad_name, "dry_run": True},
            )
            assert resp.status_code == 422, f"Expected 422 for {bad_name!r}, got {resp.status_code}"

        assert not list(tmp_path.glob("escaped*"))

        bad_img = client.post(
            "/api/v1/catbench/cb-store-sec/store",
            headers=_auth("api-tok"),
            json={"svg_png_b64": corrupt_png_b64, "display_name": "Qwen3-8B", "dry_run": True},
        )
        assert bad_img.status_code == 422
        assert "invalid" in bad_img.json()["detail"].lower()


def test_startup_reconciliation_unblocks_orphaned_quanter_and_catbench_jobs(tmp_path):
    from blockquant.db import Database

    db_file = tmp_path / "restart.db"
    seed_db = Database(db_file)
    try:
        seed_db.create_job(
            {
                "id": "job-orphan-q1",
                "kind": "quant",
                "status": "running",
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "requester_id": "quanter-42",
                "provider_requested": "runpod",
                "provider_selected": "runpod",
                "config": {"variants": ["4.0"], "size_gb": 14.0},
            }
        )
        seed_db.create_run(
            {"id": "run-orphan-1", "job_id": "job-orphan-q1", "provider": "runpod", "status": "running"}
        )
        seed_db.acquire_lease("quanter:quanter-42", "job-orphan-q1", "quanter", ttl_s=1.0, now=1.0)

        seed_db.create_job(
            {
                "id": "job-orphan-cb1",
                "kind": "catbench",
                "status": "running",
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "requester_id": "user-9",
                "provider_requested": "runpod",
                "provider_selected": "runpod",
                "config": {"model_id": "Qwen/Qwen2.5-7B-Instruct", "size_gb": 14.0},
            }
        )
        seed_db.create_run(
            {"id": "run-orphan-2", "job_id": "job-orphan-cb1", "provider": "runpod", "status": "provisioning"}
        )
        seed_db.acquire_lease("catbench:global", "job-orphan-cb1", "catbench", ttl_s=600.0)

        seed_db.create_job(
            {
                "id": "job-pending-keep",
                "kind": "quant",
                "status": "pending_approval",
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "requester_id": "user-10",
                "provider_requested": "runpod",
                "provider_selected": "runpod",
                "config": {"variants": ["4.0"], "size_gb": 14.0},
            }
        )
    finally:
        seed_db.close()

    backend = _FakeControlBackend()
    app = create_app(
        db_path=db_file,
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"runpod": backend},
        runner_factory=_make_fake_runner_factory(),
        catbench_preflight_fn=lambda model_id, **kw: {"ok": True, "gb": 14.0, "format": "bf16"},
    )
    with TestClient(app) as client:
        health = client.get("/api/v1/health").json()
        assert health["active_runs"] == 0

        q1 = client.get("/api/v1/jobs/job-orphan-q1", headers=_auth("api-tok")).json()
        assert q1["status"] == "interrupted"
        assert q1["runs"][0]["status"] == "failed"

        cb1 = client.get("/api/v1/catbench/job-orphan-cb1", headers=_auth("api-tok")).json()
        assert cb1["status"] == "interrupted"

        pending = client.get("/api/v1/jobs/job-pending-keep", headers=_auth("api-tok")).json()
        assert pending["status"] == "pending_approval"

        # Quanter is unblocked and can submit a new job.
        new_q = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "size_gb": 14.0,
                "provider": "runpod",
                "requester_id": "quanter-42",
                "is_quanter": True,
            },
        )
        assert new_q.status_code == 201
        app.state.executor.wait_for_idle(timeout_s=5.0)

        # Retrying the interrupted job succeeds.
        retried = client.post("/api/v1/jobs/job-orphan-q1/retry", headers=_auth("api-tok"))
        assert retried.status_code == 201

        # CatBench is unblocked.
        new_cb = client.post(
            "/api/v1/catbench",
            headers=_auth("api-tok"),
            json={"model_id": "Qwen/Qwen2.5-7B-Instruct", "provider": "runpod", "requester_id": "user-9"},
        )
        assert new_cb.status_code == 201
        app.state.executor.wait_for_idle(timeout_s=5.0)


@pytest.mark.asyncio
async def test_sse_paginates_over_2000_terminal_and_running_events_losslessly():
    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={},
        sse_keepalive_s=0.05,
    )
    db = app.state.db
    executor = app.state.executor

    # 1) Terminal job with 2,250 persisted events (including final status=completed).
    db.create_job({"id": "job-term-2250", "model_id": "Qwen/Qwen2.5-7B-Instruct", "status": "completed"})
    for idx in range(1, 2250):
        db.append_event("job-term-2250", "progress", {"seq": idx}, stage="quantize")
    db.append_event("job-term-2250", "status", {"status": "completed", "seq": 2250}, stage="done")

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        async with client.stream(
            "GET",
            "/api/v1/jobs/job-term-2250/events",
            headers={**_auth("api-tok"), "Last-Event-ID": "0"},
        ) as resp:
            assert resp.status_code == 200
            lines = [line async for line in resp.aiter_lines()]

    events = [json.loads(line[6:]) for line in lines if line.startswith("data: ")]
    assert len(events) == 2250
    assert [e["payload"]["seq"] for e in events] == list(range(1, 2251))
    assert events[-1]["kind"] == "status"
    assert events[-1]["payload"]["status"] == "completed"

    # 2) Running job with 1,250 persisted events + live completion event pushed after subscribe.
    db.create_job({"id": "job-run-1250", "model_id": "Qwen/Qwen2.5-7B-Instruct", "status": "running"})
    for idx in range(1, 1251):
        db.append_event("job-run-1250", "progress", {"seq": idx}, stage="quantize")

    def _finish_live():
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and app.state.event_bus.subscriber_count("job-run-1250") < 1:
            time.sleep(0.005)
        time.sleep(0.05)
        executor.update_status_atomic("job-run-1250", status="completed", payload={"seq": 1251}, stage="done")

    t = threading.Thread(target=_finish_live, daemon=True)
    t.start()
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        async with client.stream(
            "GET",
            "/api/v1/jobs/job-run-1250/events",
            headers={**_auth("api-tok"), "Last-Event-ID": "0"},
        ) as resp:
            assert resp.status_code == 200
            lines2 = [line async for line in resp.aiter_lines()]
    t.join(timeout=2.0)

    events2 = [json.loads(line[6:]) for line in lines2 if line.startswith("data: ")]
    assert len(events2) == 1251
    assert [e["payload"]["seq"] for e in events2] == list(range(1, 1252))
    assert events2[-1]["payload"]["status"] == "completed"
    db.close()


def test_quote_and_create_job_validate_donor_bpw_and_honor_max_price_per_hour():
    class _PricedRunPodBackend(_FakeControlBackend):
        def list_gpus(self, *, gpu_count: int = 1):
            return [
                {
                    "id": "NVIDIA RTX A6000",
                    "displayName": "RTX A6000",
                    "memoryInGb": 48,
                    "communityPrice": 0.79,
                    "securePrice": 0.99,
                    "lowestPrice": {"stockStatus": "High"},
                },
                {
                    "id": "NVIDIA GeForce RTX 4090",
                    "displayName": "RTX 4090",
                    "memoryInGb": 24,
                    "communityPrice": 0.44,
                    "securePrice": 0.69,
                    "lowestPrice": {"stockStatus": "High"},
                },
            ]

    backend = _PricedRunPodBackend()
    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"runpod": backend},
        runner_factory=_make_fake_runner_factory(),
    )
    with TestClient(app) as client:
        r_ws = client.post(
            "/api/v1/quote",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "size_gb": 14.0,
                "sc": True,
                "donor_bpw": "   ",
                "provider": "runpod",
            },
        )
        assert r_ws.status_code == 200

        r_bad_q = client.post(
            "/api/v1/quote",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "size_gb": 14.0,
                "sc": True,
                "donor_bpw": "not-a-number",
                "provider": "runpod",
            },
        )
        assert r_bad_q.status_code == 422

        r_bad_j = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "size_gb": 14.0,
                "sc": True,
                "head_bits": 6,
                "needs_donor": True,
                "donor_bpw": "not-a-number",
                "provider": "runpod",
            },
        )
        assert r_bad_j.status_code == 422

        r_cap = client.post(
            "/api/v1/quote",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "size_gb": 14.0,
                "provider": "runpod",
                "max_price_per_hour": 0.20,
            },
        )
        assert r_cap.status_code == 200
        assert r_cap.json()["live_pricing"] is False
        assert r_cap.json()["hourly_usd"] is None

        r_job = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "size_gb": 14.0,
                "provider": "runpod",
                "max_price_per_hour": 0.50,
                "auto_start": True,
            },
        )
        assert r_job.status_code == 201
        assert r_job.json()["config"]["max_price"] == 0.50
        app.state.executor.wait_for_idle(timeout_s=5.0)
        assert backend.provisioned[0].max_price_per_hour == 0.50


def test_executor_cancel_ev_during_preemption_backoff_finalizes_stopped_status():
    from blockquant.providers.base import BackendCapabilities, PreemptedRun

    class _PreemptingColabBackend(_FakeControlBackend):
        def capabilities(self):
            return BackendCapabilities(
                name="colab",
                max_gpu_count=1,
                supports_ssh=False,
                supports_spot_resume=True,
                supports_disk_sizing=False,
                gpu_tiers=("A100",),
                billing_unit="cu",
            )

        def cooldown_account(self, account_id, seconds, *, reason=""):
            pass

    entered_backoff = threading.Event()

    def _runner_factory(*, on_event=None, on_handle=None, on_lease_renew=None, cancel_event=None):
        class _Runner:
            def run(self, backend, spec):
                h = backend.provision(spec.compute)
                if on_handle:
                    on_handle(h)
                entered_backoff.set()
                raise PreemptedRun("Colab preempted", handle=h)

        return _Runner()

    backend = _PreemptingColabBackend()
    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"colab": backend},
        runner_factory=_runner_factory,
        colab_eligibility_fn=lambda **kw: {"eligible": True, "gpu_type": "A100", "vram_gb": 80, "colab_tier": "pro_plus"},
        preemption_backoff_s=5.0,
    )
    with TestClient(app) as client:
        r = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "size_gb": 14.0,
                "provider": "colab",
                "requester_id": "q-99",
                "is_quanter": True,
            },
        )
        assert r.status_code == 201
        job_id = r.json()["id"]
        assert entered_backoff.wait(timeout=5.0)
        # Wait briefly until worker enters cancel_ev.wait(backoff), then trigger cancel_ev directly.
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            evs = app.state.db.list_events(job_id)
            if any(ev.get("stage") == "resuming" for ev in evs):
                break
            time.sleep(0.01)
        with app.state.executor._lock:
            ev_obj = app.state.executor._cancels.get(job_id)
        assert ev_obj is not None
        ev_obj.set()
        app.state.executor.wait_for_idle(timeout_s=5.0)

        final_job = app.state.db.get_job(job_id)
        assert final_job is not None
        assert final_job["status"] == "stopped"
        assert app.state.db.get_lease("quanter:q-99") is None


def test_retry_enforces_persisted_max_price_on_recomputed_quote():
    class _SingleTierBackend(_FakeControlBackend):
        def list_gpu_types(self, gpu_count: int = 1) -> list[dict[str, Any]]:
            return [
                {
                    "id": "NVIDIA RTX A6000",
                    "displayName": "RTX A6000",
                    "memoryInGb": 48,
                    "communityPrice": 0.79,
                    "securePrice": 0.89,
                    "lowestPrice": {"stockStatus": "High"},
                }
            ]

    backend = _SingleTierBackend()
    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"runpod": backend},
        runner_factory=_make_fake_runner_factory(),
    )
    with TestClient(app) as client:
        created = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "size_gb": 14.0,
                "provider": "runpod",
                "max_price_per_hour": 0.20,
            },
        )
        assert created.status_code == 201
        job = created.json()
        assert job["config"]["max_price"] == 0.20
        assert job["quote"]["gpu_type"] is None

        app.state.db.update_job(job["id"], status="failed", error="transient error")
        retried = client.post(f"/api/v1/jobs/{job['id']}/retry", headers=_auth("api-tok"))
        assert retried.status_code == 201
        rbody = retried.json()
        assert rbody["config"]["max_price"] == 0.20
        assert rbody["quote"]["gpu_type"] is None
        assert rbody["quote"]["hourly_usd"] is None

        # Higher cap allows the $0.79/hr GPU on retry as well.
        created_ok = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "model_id": "Qwen/Qwen2.5-7B-Instruct",
                "variants": ["4.0"],
                "size_gb": 14.0,
                "provider": "runpod",
                "max_price_per_hour": 0.90,
            },
        )
        assert created_ok.status_code == 201
        job_ok = created_ok.json()
        assert job_ok["quote"]["gpu_type"] == "NVIDIA RTX A6000"
        app.state.db.update_job(job_ok["id"], status="failed", error="transient error")
        retried_ok = client.post(f"/api/v1/jobs/{job_ok['id']}/retry", headers=_auth("api-tok"))
        assert retried_ok.status_code == 201
        assert retried_ok.json()["quote"]["gpu_type"] == "NVIDIA RTX A6000"


def test_catbench_via_jobs_endpoint_rejects_max_price_above_20_with_422():
    backend = _FakeControlBackend()
    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"runpod": backend},
        runner_factory=_make_fake_runner_factory(),
        catbench_preflight_fn=lambda model_id, **kw: {
            "ok": True,
            "model_id": model_id,
            "revision": "",
            "gb": 8.0,
            "format": "bf16",
            "error": None,
        },
    )
    with TestClient(app) as client:
        for field in ("max_price", "max_price_per_hour"):
            resp = client.post(
                "/api/v1/jobs",
                headers=_auth("api-tok"),
                json={
                    "kind": "catbench",
                    "model_id": "org/cat-model",
                    "provider": "runpod",
                    "size_gb": 8.0,
                    field: 25.0,
                },
            )
            assert resp.status_code == 422

        ok_resp = client.post(
            "/api/v1/jobs",
            headers=_auth("api-tok"),
            json={
                "kind": "catbench",
                "model_id": "org/cat-model",
                "provider": "runpod",
                "size_gb": 8.0,
                "max_price": 15.0,
            },
        )
        assert ok_resp.status_code == 201
        app.state.executor.wait_for_idle(timeout_s=5.0)


def test_preflight_endpoint_expands_variant_presets_and_rejects_invalid_variants():
    seen_variants: list[Any] = []

    def _pf(model_id, **kw):
        seen_variants.append(kw.get("variants"))
        return {"exists": True, "model_id": model_id, "variants": kw.get("variants")}

    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        backends={"runpod": _FakeControlBackend()},
        preflight_fn=_pf,
    )
    with TestClient(app) as client:
        ok_preset = client.post(
            "/api/v1/preflight",
            headers=_auth("api-tok"),
            json={"model_id": "org/m1", "hf_org": "Honkware", "variants": ["ladder"]},
        )
        assert ok_preset.status_code == 200
        assert seen_variants[-1] == ["2.0", "2.5", "3.0", "3.5", "4.0", "5.0", "6.0"]

        bad_variant = client.post(
            "/api/v1/preflight",
            headers=_auth("api-tok"),
            json={"model_id": "org/m1", "hf_org": "Honkware", "variants": ["not-a-number"]},
        )
        assert bad_variant.status_code == 422


def test_non_finite_json_floats_return_422_across_endpoints():
    app = create_app(
        db_path=":memory:",
        api_token="api-tok",
        admin_token="adm-tok",
        secret_key="non-finite-test-secret",
        backends={"runpod": _FakeControlBackend()},
        runner_factory=_make_fake_runner_factory(),
    )
    json_headers_api = {**_auth("api-tok"), "Content-Type": "application/json"}
    json_headers_admin = {**_auth("adm-tok"), "Content-Type": "application/json"}
    cases = [
        ("/api/v1/quote", json_headers_api, b'{"model_id":"org/m1","size_gb":1e309}', "inf"),
        ("/api/v1/quote", json_headers_api, b'{"model_id":"org/m1","size_gb":-1e309}', "-inf"),
        ("/api/v1/quote", json_headers_api, b'{"model_id":"org/m1","size_gb":NaN}', "nan"),
        ("/api/v1/quote", json_headers_api, b'{"model_id":"org/m1","size_gb":Infinity}', "inf"),
        ("/api/v1/jobs", json_headers_api, b'{"model_id":"org/m1","size_gb":1e309}', "inf"),
        ("/api/v1/jobs", json_headers_api, b'{"model_id":"org/m1","size_gb":10.0,"max_price":1e309}', "inf"),
        ("/api/v1/catbench/preflight", json_headers_api, b'{"model_id":"org/m1","max_gb":1e309}', "inf"),
        ("/api/v1/catbench", json_headers_api, b'{"model_id":"org/m1","max_price":1e309}', "inf"),
        (
            "/api/v1/colab/accounts",
            json_headers_admin,
            b'{"label":"a","refresh_token":"rt","cu_balance":1e309}',
            "inf",
        ),
    ]
    with TestClient(app, raise_server_exceptions=False) as client:
        for path, headers, payload, expected_input in cases:
            resp = client.post(path, headers=headers, content=payload)
            assert resp.status_code == 422, f"{path} with {payload!r} returned {resp.status_code}: {resp.text}"
            body = resp.json()
            assert isinstance(body.get("detail"), list) and body["detail"]
            assert body["detail"][0]["input"] == expected_input
