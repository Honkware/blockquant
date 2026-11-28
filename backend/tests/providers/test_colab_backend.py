"""Unit tests for ColabClient and ColabBackend (F16)."""
from __future__ import annotations

import base64
import json
import threading
import time
from typing import Any

import httpx
import pytest
from websockets.sync.server import serve as ws_serve

from blockquant import runtime_pins
from blockquant.db import Database
from blockquant.providers import get_backend
from blockquant.providers.base import (
    BackendTimeoutError,
    BootstrapError,
    CapacityError,
    ComputeSpec,
    ExecResult,
    InstanceHandle,
    QuotaExhaustedError,
)
from blockquant.providers.colab.backend import ColabBackend
from blockquant.providers.colab.client import ColabClient, normalize_contents_path, strip_xssi_prefix
from blockquant.providers.colab.pool import ColabAccountPool


def _make_pool(db: Database, *, cu_balance: float = 100.0) -> tuple[ColabAccountPool, dict[str, Any]]:
    pool = ColabAccountPool(db, secret_key="colab-backend-test-key")
    acc = pool.enroll_account(
        label="primary-colab",
        refresh_token="rt-primary",
        access_token="at-primary",
        token_expiry=time.time() + 3600.0,
        tier="pro_plus",
        cu_balance=cu_balance,
    )
    return pool, acc


def test_xssi_stripping_and_contents_path_validation():
    assert strip_xssi_prefix(")]}'\n{\"ok\":true}") == '{"ok":true}'
    assert strip_xssi_prefix(")]}'\r\n{\"ok\":true}") == '{"ok":true}'
    assert strip_xssi_prefix('{"ok":true}') == '{"ok":true}'

    assert normalize_contents_path("/content/bq/bq-config.json") == "content/bq/bq-config.json"
    assert normalize_contents_path("content//bq/./sub/file.bin") == "content/bq/sub/file.bin"

    for bad in ("", "/", "../etc/passwd", "/content/../etc/shadow", "a\\b", "bad\x00path"):
        with pytest.raises(ValueError):
            normalize_contents_path(bad)


def test_colab_client_xsrf_assign_unassign_keepalive_ccu_and_contents():
    requests_seen: list[tuple[str, str, dict[str, str]]] = []
    contents_store: dict[str, bytes] = {}
    dirs_created: list[str] = []
    auth_refreshed = [False]

    def _handler(req: httpx.Request) -> httpx.Response:
        path = req.url.path
        headers = {k.lower(): v for k, v in req.headers.items()}
        requests_seen.append((req.method, path, headers))

        if path == "/tun/m/ccu-info":
            if headers.get("authorization") == "Bearer expired-tok":
                return httpx.Response(401, text=")]}'\n{\"error\":\"unauthorized\"}")
            return httpx.Response(
                200,
                text=")]}'\n"
                + json.dumps(
                    {
                        "currentBalance": 74.25,
                        "consumptionRateHourly": 5.4,
                        "eligibleGpus": ["L4", "A100", "H100"],
                    }
                ),
            )

        if path == "/tun/m/assign":
            if req.method == "GET":
                return httpx.Response(200, text=")]}'\n{\"token\":\"xsrf-123\"}")
            assert headers.get("x-goog-colab-token") == "xsrf-123"
            return httpx.Response(
                200,
                text=")]}'\n"
                + json.dumps(
                    {
                        "endpoint": "m-s-abc123",
                        "accelerator": "A100",
                        "runtimeProxyInfo": {
                            "url": "https://proxy.colab.test",
                            "token": "proxy-tok-99",
                            "tokenExpiresInSeconds": 3600,
                        },
                    }
                ),
            )

        if path == "/tun/m/keep-alive":
            if req.url.params.get("endpoint") == "m-s-gone":
                return httpx.Response(404, text=")]}'\n{}")
            return httpx.Response(200, text=")]}'\n{\"status\":\"ok\"}")

        if path == "/tun/m/unassign/m-s-abc123":
            if req.method == "GET":
                return httpx.Response(200, text=")]}'\n{\"token\":\"xsrf-unassign\"}")
            assert headers.get("x-goog-colab-token") == "xsrf-unassign"
            return httpx.Response(200, text=")]}'\n{}")

        if path.startswith("/api/contents/"):
            assert headers.get("x-colab-runtime-proxy-token") == "proxy-tok-99"
            rel = path[len("/api/contents/") :]
            if req.method == "PUT":
                body = json.loads(req.content.decode("utf-8"))
                if body.get("type") == "directory":
                    dirs_created.append(rel)
                    return httpx.Response(201, json={"type": "directory"})
                contents_store[rel] = base64.b64decode(body["content"])
                return httpx.Response(200, json={"type": "file"})
            if req.method == "GET":
                if rel not in contents_store:
                    return httpx.Response(404, json={"message": "Not Found"})
                return httpx.Response(
                    200,
                    json={
                        "type": "file",
                        "format": "base64",
                        "content": base64.b64encode(contents_store[rel]).decode("ascii"),
                    },
                )

        return httpx.Response(404, json={"error": "unhandled"})

    http_client = httpx.Client(transport=httpx.MockTransport(_handler))
    client = ColabClient(api_base_url="https://colab.test", http_client=http_client)
    try:
        def _refresh() -> str:
            auth_refreshed[0] = True
            return "fresh-tok"

        ccu = client.ccu_info("expired-tok", refresh_token_cb=_refresh)
        assert auth_refreshed[0] is True
        assert ccu["cu_balance"] == 74.25
        assert ccu["cu_burn_rate"] == 5.4
        assert "A100" in ccu["eligible_gpus"]

        assignment = client.assign("fresh-tok", accelerator="A100", notebook_hash="nbh-1", high_ram=True)
        assert assignment.endpoint == "m-s-abc123"
        assert assignment.proxy_url == "https://proxy.colab.test"
        assert assignment.proxy_token == "proxy-tok-99"

        assert client.keep_alive("m-s-abc123", "fresh-tok") is True
        assert client.keep_alive("m-s-gone", "fresh-tok") is False

        payload = b"\x00\x01binary-payload-\xff"
        client.contents_put(assignment.proxy_url, assignment.proxy_token, "/content/bq/sub/data.bin", payload)
        assert "content" in dirs_created
        assert "content/bq" in dirs_created
        assert "content/bq/sub" in dirs_created
        assert client.contents_get(assignment.proxy_url, assignment.proxy_token, "/content/bq/sub/data.bin") == payload

        with pytest.raises(FileNotFoundError):
            client.contents_get(assignment.proxy_url, assignment.proxy_token, "/content/bq/missing.json")

        assert client.unassign("m-s-abc123", "fresh-tok") is True
    finally:
        client.close()
        http_client.close()


def test_colab_client_real_websocket_execute_shell_and_timeout():
    interrupted = threading.Event()
    received_headers: dict[str, str] = {}

    def _ws_handler(websocket) -> None:
        received_headers.update({k.lower(): v for k, v in websocket.request.headers.items()})
        raw = websocket.recv()
        msg = json.loads(raw)
        msg_id = msg["header"]["msg_id"]
        code = msg["content"]["code"]

        if "SLEEP_HANG" in code:
            time.sleep(2.0)
            return

        # Execute the generated Python wrapper locally to verify real JSON sentinel framing.
        import io
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with redirect_stdout(buf):
            exec(code, {})
        websocket.send(
            json.dumps(
                {
                    "header": {"msg_type": "stream"},
                    "parent_header": {"msg_id": msg_id},
                    "msg_type": "stream",
                    "content": {"name": "stdout", "text": buf.getvalue()},
                }
            )
        )
        websocket.send(
            json.dumps(
                {
                    "header": {"msg_type": "execute_reply"},
                    "parent_header": {"msg_id": msg_id},
                    "msg_type": "execute_reply",
                    "content": {"status": "ok"},
                }
            )
        )
        websocket.send(
            json.dumps(
                {
                    "header": {"msg_type": "status"},
                    "parent_header": {"msg_id": msg_id},
                    "msg_type": "status",
                    "content": {"execution_state": "idle"},
                }
            )
        )

    def _http_handler(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/interrupt"):
            interrupted.set()
            return httpx.Response(204)
        return httpx.Response(200, json={})

    http_client = httpx.Client(transport=httpx.MockTransport(_http_handler))
    with ws_serve(_ws_handler, "127.0.0.1", 0) as server:
        port = server.socket.getsockname()[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        client = ColabClient(http_client=http_client)
        try:
            out_b, err_b, code = client.execute_shell_bytes(
                f"http://127.0.0.1:{port}",
                "ws-proxy-token",
                "k-1",
                'printf "hello-%s" "$BQ_TEST_VAR"; printf "warn" >&2',
                env={"BQ_TEST_VAR": "colab"},
                timeout_s=10.0,
            )
            assert code == 0
            assert out_b == b"hello-colab"
            assert err_b == b"warn"
            assert received_headers.get("x-colab-runtime-proxy-token") == "ws-proxy-token"

            with pytest.raises(BackendTimeoutError):
                client.execute_python(
                    f"http://127.0.0.1:{port}",
                    "ws-proxy-token",
                    "k-1",
                    "# SLEEP_HANG",
                    timeout_s=0.15,
                )
            assert interrupted.is_set()
        finally:
            server.shutdown()
            client.close()
            http_client.close()


def test_pre_provision_rejects_t4_multi_gpu_and_l4_over_14b():
    db = Database(":memory:")
    try:
        pool, _ = _make_pool(db)
        backend = get_backend("colab", pool=pool)
        assert isinstance(backend, ColabBackend)
        caps = backend.capabilities()
        assert caps.max_gpu_count == 1
        assert caps.supports_ssh is False
        assert caps.supports_spot_resume is True
        assert caps.gpu_tiers == ("L4", "A100", "H100")
        assert backend.work_root(InstanceHandle("colab", "e1", "A100")) == "/content/bq"

        with pytest.raises(CapacityError, match="T4"):
            backend.provision(ComputeSpec(job_id="j1", run_id="r1", gpu_type="T4"))

        with pytest.raises(CapacityError, match="single-GPU"):
            backend.provision(ComputeSpec(job_id="j1", run_id="r2", gpu_type="A100", gpu_count=2))

        with pytest.raises(CapacityError, match="14B"):
            backend.provision(
                ComputeSpec(
                    job_id="j1",
                    run_id="r3",
                    gpu_type="L4",
                    min_vram_gb=24,
                    metadata={"params_b": 32.0},
                )
            )

        with pytest.raises(CapacityError, match="80GB"):
            backend.provision(ComputeSpec(job_id="j1", run_id="r4", gpu_type=None, min_vram_gb=96))
    finally:
        db.close()


def test_wait_ready_hardware_gates_pass_real_driver_vram_and_terminate_on_failure():
    db = Database(":memory:")
    try:
        pool, acc = _make_pool(db)
        unassigned_eps: list[str] = []

        class _FakeClient:
            def __init__(self, *, gpu_line: str, disk_gb: int, ram_kb: int, assigned_accel: str = "L4"):
                self.gpu_line = gpu_line
                self.disk_gb = disk_gb
                self.ram_kb = ram_kb
                self.assigned_accel = assigned_accel
                self.ep_seq = 0

            def assign(self, token, *, accelerator, notebook_hash, high_ram=True, refresh_token_cb=None):
                self.ep_seq += 1
                from blockquant.providers.colab.client import ColabAssignment

                return ColabAssignment(
                    endpoint=f"ep-{self.ep_seq}",
                    proxy_url="https://proxy.local",
                    proxy_token="ptok",
                    proxy_token_expires_at=time.time() + 3600,
                    accelerator=self.assigned_accel,
                )

            def proxy_status(self, proxy_url, proxy_token):
                return {"ok": True}

            def create_kernel(self, proxy_url, proxy_token, name="python3"):
                return "kern-1"

            def delete_kernel(self, proxy_url, proxy_token, kernel_id):
                return None

            def unassign(self, endpoint, access_token, refresh_token_cb=None):
                unassigned_eps.append(endpoint)
                return True

            def execute_shell_bytes(self, proxy_url, proxy_token, kernel_id, cmd, timeout_s=300.0, env=None):
                if "nvidia-smi" in cmd:
                    return (self.gpu_line + "\n").encode("utf-8"), b"", 0
                if "df -BG" in cmd:
                    return f" {self.disk_gb}G\n".encode("utf-8"), b"", 0
                if "/proc/meminfo" in cmd:
                    return f"{self.ram_kb}\n".encode("utf-8"), b"", 0
                return b"", b"", 0

        # Real L4 driver reservation (23034 MiB = 22.49 GiB) passes min_vram_gb=24 for 7B model.
        fake_ok = _FakeClient(gpu_line="NVIDIA L4, 23034", disk_gb=120, ram_kb=53 * 1024 * 1024)
        backend = ColabBackend(pool, client=fake_ok, _sleep=lambda _: None)
        spec_ok = ComputeSpec(
            job_id="j-l4",
            run_id="r-l4",
            gpu_type="L4",
            min_vram_gb=24,
            min_disk_gb=60,
            min_ram_gb=32,
            metadata={"params_b": 7.0},
        )
        handle = backend.provision(spec_ok)
        assert pool.get_account(acc["id"])["active_count"] == 1
        ready = backend.wait_ready(handle, timeout_s=10)
        assert ready.gpu_type == "NVIDIA L4"
        assert ready.vram_gb == 24
        # Idempotent double terminate releases lease strictly once.
        assert backend.terminate(ready) is True
        assert backend.terminate(ready) is True
        assert pool.get_account(acc["id"])["active_count"] == 0
        assert unassigned_eps == ["ep-1"]

        # Real H100 driver reservation (81559 MiB) passes min_vram_gb=80.
        fake_h100 = _FakeClient(
            gpu_line="NVIDIA H100 80GB HBM3, 81559",
            disk_gb=200,
            ram_kb=83 * 1024 * 1024,
            assigned_accel="H100",
        )
        backend_h100 = ColabBackend(pool, client=fake_h100, _sleep=lambda _: None)
        h_h100 = backend_h100.provision(
            ComputeSpec(job_id="j-h100", run_id="r-h100", gpu_type="H100", min_vram_gb=80, min_disk_gb=160, min_ram_gb=64)
        )
        ready_h100 = backend_h100.wait_ready(h_h100, timeout_s=10)
        assert ready_h100.vram_gb == 80
        backend_h100.terminate(ready_h100)

        # Silent downgrade to T4 during nvidia-smi gate -> rejects + unassigns + releases lease.
        fake_t4 = _FakeClient(gpu_line="Tesla T4, 15360", disk_gb=120, ram_kb=53 * 1024 * 1024, assigned_accel="A100")
        backend_t4 = ColabBackend(pool, client=fake_t4, _sleep=lambda _: None)
        h_t4 = backend_t4.provision(ComputeSpec(job_id="j-t4", run_id="r-t4", gpu_type="A100", min_vram_gb=40))
        with pytest.raises(CapacityError, match="T4"):
            backend_t4.wait_ready(h_t4, timeout_s=10)
        assert pool.get_account(acc["id"])["active_count"] == 0
        assert h_t4.instance_id in unassigned_eps

        # Insufficient disk gate -> rejects + unassigns + releases lease.
        fake_disk = _FakeClient(gpu_line="NVIDIA A100-SXM4-40GB, 40960", disk_gb=40, ram_kb=83 * 1024 * 1024, assigned_accel="A100")
        backend_disk = ColabBackend(pool, client=fake_disk, _sleep=lambda _: None)
        h_disk = backend_disk.provision(
            ComputeSpec(job_id="j-disk", run_id="r-disk", gpu_type="A100", min_vram_gb=40, min_disk_gb=100, min_ram_gb=32)
        )
        with pytest.raises(CapacityError, match="free disk"):
            backend_disk.wait_ready(h_disk, timeout_s=10)
        assert pool.get_account(acc["id"])["active_count"] == 0
        assert h_disk.instance_id in unassigned_eps

        # Insufficient RAM gate -> rejects + unassigns + releases lease.
        fake_ram = _FakeClient(gpu_line="NVIDIA A100-SXM4-40GB, 40960", disk_gb=180, ram_kb=12 * 1024 * 1024, assigned_accel="A100")
        backend_ram = ColabBackend(pool, client=fake_ram, _sleep=lambda _: None)
        h_ram = backend_ram.provision(
            ComputeSpec(job_id="j-ram", run_id="r-ram", gpu_type="A100", min_vram_gb=40, min_disk_gb=80, min_ram_gb=32)
        )
        with pytest.raises(CapacityError, match="system RAM"):
            backend_ram.wait_ready(h_ram, timeout_s=10)
        assert pool.get_account(acc["id"])["active_count"] == 0
        assert h_ram.instance_id in unassigned_eps
    finally:
        db.close()


def test_bootstrap_host_reuse_uv_venv_and_sha256_fail_closed():
    db = Database(":memory:")
    try:
        pool, acc = _make_pool(db)
        handle_base = lambda: InstanceHandle(
            backend="colab",
            instance_id="ep-boot",
            gpu_type="NVIDIA A100-SXM4-40GB",
            account_id=acc["id"],
            metadata={"proxy_url": "https://proxy.local", "proxy_token": "ptok", "kernel_id": "k1"},
        )

        # Case 1: Host Python matches ABI + packages + cal data -> reuses host Python without uv.
        cmds_host: list[str] = []
        backend_host = ColabBackend(pool)
        backend_host.exec = lambda h, cmd, timeout_s=300, env=None: (  # type: ignore[method-assign]
            cmds_host.append(cmd),
            ExecResult(stdout='{"ok": true, "python": "/usr/bin/python3.12"}\n', stderr="", code=0),
        )[1]
        h1 = handle_base()
        assert backend_host.bootstrap(h1) is True
        assert h1.metadata["remote_python"] == "/usr/bin/python3.12"
        assert h1.metadata["bootstrap_mode"] == "host"
        assert not any("uv venv" in c for c in cmds_host)

        # Case 2: Host ABI mismatch -> runs uv Python 3.12 venv + SHA-256 verified wheel + cal data.
        cmds_venv: list[str] = []

        def _exec_venv(h, cmd, timeout_s=300, env=None):
            cmds_venv.append(cmd)
            if "python_abi" in cmd:
                return ExecResult(stdout='{"ok": false, "reason": "python_abi"}\n', stderr="", code=0)
            if "sha256sum" in cmd:
                return ExecResult(stdout=runtime_pins.EXLLAMAV3_WHEEL_SHA256 + "\n", stderr="", code=0)
            return ExecResult(stdout="ok\n", stderr="", code=0)

        backend_venv = ColabBackend(pool)
        backend_venv.exec = _exec_venv  # type: ignore[method-assign]
        h2 = handle_base()
        assert backend_venv.bootstrap(h2) is True
        assert h2.metadata["remote_python"] == "/content/.bq-venv/bin/python"
        assert h2.metadata["bootstrap_mode"] == "uv-venv"
        joined = "\n".join(cmds_venv)
        assert "uv venv --python 3.12 /content/.bq-venv" in joined
        assert f"torch=={runtime_pins.TORCH_VERSION}" in joined
        assert runtime_pins.TORCH_INDEX_URL in joined
        assert runtime_pins.EXLLAMAV3_WHEEL in joined
        assert "--no-deps" in joined
        assert "flash-linear-attention>=0.5.0" in joined
        assert runtime_pins.EXLLAMAV3_REF in joined

        # Case 3: SHA-256 mismatch FAILS CLOSED, deletes wheel, and never installs it.
        cmds_bad: list[str] = []

        def _exec_bad_sha(h, cmd, timeout_s=300, env=None):
            cmds_bad.append(cmd)
            if "python_abi" in cmd:
                return ExecResult(stdout='{"ok": false, "reason": "torch_version"}\n', stderr="", code=0)
            if "sha256sum" in cmd:
                return ExecResult(stdout="0" * 64 + "\n", stderr="", code=0)
            return ExecResult(stdout="ok\n", stderr="", code=0)

        backend_bad = ColabBackend(pool)
        backend_bad.exec = _exec_bad_sha  # type: ignore[method-assign]
        with pytest.raises(BootstrapError, match="SHA-256"):
            backend_bad.bootstrap(handle_base())
        assert any("rm -f" in c and runtime_pins.EXLLAMAV3_WHEEL_FILENAME in c for c in cmds_bad)
        assert not any("--no-deps" in c for c in cmds_bad)
    finally:
        db.close()


def test_tail_log_utf8_boundaries_spawn_detached_heartbeat_and_is_alive():
    db = Database(":memory:")
    try:
        pool, acc = _make_pool(db)
        _, _ = pool.acquire_account("run-hb", ttl_s=60.0)
        keepalive_state = [True]
        kernel_noops: list[str] = []
        uploaded: dict[str, bytes] = {}
        chmod_cmds: list[str] = []

        class _FakeClient:
            def keep_alive(self, ep, tok, refresh_token_cb=None):
                return keepalive_state[0]

            def execute_python(self, proxy_url, proxy_token, kernel_id, code, timeout_s=300.0):
                kernel_noops.append(code)
                return "", "", {"status": "ok"}

            def contents_put(self, proxy_url, proxy_token, remote_path, data):
                uploaded[remote_path] = data

            def contents_get(self, proxy_url, proxy_token, remote_path):
                if remote_path not in uploaded:
                    raise FileNotFoundError(remote_path)
                return uploaded[remote_path]

            def execute_shell_bytes(self, proxy_url, proxy_token, kernel_id, cmd, timeout_s=300.0, env=None):
                if cmd.startswith("chmod "):
                    chmod_cmds.append(cmd)
                    return b"", b"", 0
                if "nohup setsid" in cmd:
                    return b"4242\n", b"", 0
                if "tail -c +1 " in cmd:
                    # 3-byte UTF-8 char split after first 2 bytes.
                    return b"hi " + "\u2603".encode("utf-8")[:2], b"", 0
                if "tail -c +4 " in cmd:
                    return "\u2603\n".encode("utf-8"), b"", 0
                return b"", b"", 0

        backend = ColabBackend(pool, client=_FakeClient())
        h = InstanceHandle(
            backend="colab",
            instance_id="ep-live",
            gpu_type="NVIDIA A100-SXM4-40GB",
            account_id=acc["id"],
            metadata={
                "proxy_url": "https://proxy.local",
                "proxy_token": "ptok",
                "kernel_id": "k1",
                "lease_owner": "run-hb",
            },
        )

        backend.upload_bytes(h, b"cfg", "/content/bq/bq-config.json", mode=0o600)
        assert backend.download_bytes(h, "/content/bq/bq-config.json") == b"cfg"
        assert any("chmod 600" in c for c in chmod_cmds)

        pid = backend.spawn_detached(h, "python -m blockquant.runner.cli", "/content/bq/run.log", "/content/bq/run.pid")
        assert pid == 4242

        c1 = backend.tail_log(h, "/content/bq/run.log", offset_bytes=0)
        assert c1.text == "hi "
        assert c1.next_offset == 3
        c2 = backend.tail_log(h, "/content/bq/run.log", offset_bytes=c1.next_offset)
        assert c2.text == "\u2603\n"
        assert c2.next_offset == 7

        assert backend.is_alive(h) is True
        backend.heartbeat(h)
        assert kernel_noops == ["pass"]

        keepalive_state[0] = False
        assert backend.is_alive(h) is False
    finally:
        db.close()
