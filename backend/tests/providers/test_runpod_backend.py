"""Unit tests for RunPodBackend (REST v1, GraphQL, pooled Paramiko SSH/SFTP, tail_log)."""
from __future__ import annotations

import errno
import io
import json
import socket
import sys
import threading
import types
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest

from blockquant.providers import get_backend
from blockquant.providers.base import (
    BackendError,
    BackendTimeoutError,
    CapacityError,
    ComputeSpec,
    InstanceHandle,
    QuotaExhaustedError,
)
from blockquant.providers.runpod.backend import RunPodBackend, _trim_incomplete_utf8


def _make_ssh_key(tmp_path: Path) -> Path:
    key = tmp_path / "id_test_rsa"
    key.write_text("private-key-placeholder", encoding="utf-8")
    Path(f"{key}.pub").write_text("ssh-rsa AAAAB3NzaC1yc2EAAAADAQABAAABAQ test@bq\n", encoding="utf-8")
    return key


class _FakeChannel:
    def __init__(self, exit_code: int = 0):
        self.exit_code = exit_code
        self.timeout: float | None = None
        self.closed = False

    def settimeout(self, t):
        self.timeout = t

    def recv_exit_status(self) -> int:
        return self.exit_code

    def close(self) -> None:
        self.closed = True


class _FakeStream:
    def __init__(self, data: bytes, channel: _FakeChannel, *, raise_on_read: BaseException | None = None):
        self._buf = io.BytesIO(data)
        self.channel = channel
        self._raise = raise_on_read

    def read(self) -> bytes:
        if self._raise is not None:
            raise self._raise
        return self._buf.read()

    def readline(self) -> bytes:
        if self._raise is not None:
            raise self._raise
        return self._buf.readline()


class _FakeTransport:
    def __init__(self, active: bool = True):
        self._active = active
        self.keepalive: int | None = None
        self.ignores = 0

    def is_active(self) -> bool:
        return self._active

    def set_keepalive(self, seconds: int) -> None:
        self.keepalive = seconds

    def send_ignore(self) -> None:
        self.ignores += 1


class _FakeSFTP:
    def __init__(self):
        self.files: dict[str, bytes] = {}
        self.modes: dict[str, int] = {}
        self.mode_before_write: dict[str, bool] = {}
        self.dirs: set[str] = {"/"}
        self.closed = False

    def stat(self, path: str):
        if path in self.dirs or path in self.files:
            return types.SimpleNamespace(st_mode=0o755)
        err = OSError("missing")
        err.errno = errno.ENOENT
        raise err

    def mkdir(self, path: str):
        self.dirs.add(path)

    def chmod(self, path: str, mode: int):
        self.modes[path] = mode

    def open(self, path: str, mode: str = "rb"):
        sftp = self
        if "w" in mode:
            sftp.files.setdefault(path, b"")

            class _Writer:
                def __enter__(self_w):
                    return self_w

                def __exit__(self_w, *a):
                    return False

                def write(self_w, data: bytes):
                    # Record whether chmod was already invoked before write().
                    sftp.mode_before_write[path] = path in sftp.modes
                    sftp.files[path] = data

            return _Writer()

        if path not in sftp.files:
            err = OSError("No such file")
            err.errno = errno.ENOENT
            raise err
        return io.BytesIO(sftp.files[path])

    def close(self):
        self.closed = True


class _FakeSSHClient:
    def __init__(self, exec_handler=None, sftp: _FakeSFTP | None = None):
        self.connected_to: tuple[str, int] | None = None
        self.transport = _FakeTransport(active=True)
        self.closed = False
        self.commands: list[str] = []
        self._exec_handler = exec_handler
        self._sftp = sftp or _FakeSFTP()

    def set_missing_host_key_policy(self, policy):
        pass

    def connect(self, hostname, port, username, key_filename, timeout, banner_timeout):
        self.connected_to = (hostname, port)

    def get_transport(self):
        return self.transport

    def exec_command(self, cmd: str, timeout=None):
        self.commands.append(cmd)
        if self._exec_handler is not None:
            return self._exec_handler(cmd, timeout)
        ch = _FakeChannel(0)
        return None, _FakeStream(b"ok\n", ch), _FakeStream(b"", ch)

    def open_sftp(self):
        return self._sftp

    def close(self):
        self.closed = True
        self.transport._active = False


def test_get_backend_and_zero_runpod_sdk_usage(tmp_path):
    backend_src = (
        Path(__file__).resolve().parents[2]
        / "src/blockquant/providers/runpod/backend.py"
    ).read_text(encoding="utf-8")
    assert "import runpod" not in backend_src
    assert "runpod.api_key" not in backend_src

    b = get_backend("runpod", api_key="rpa_key_one", ssh_key_path=_make_ssh_key(tmp_path))
    assert isinstance(b, RunPodBackend)
    assert b.capabilities().supports_ssh is True
    assert b.capabilities().billing_unit == "usd"
    b.close()

    with pytest.raises(ValueError, match="Unknown compute backend"):
        get_backend("unknown_provider")


def test_concurrent_instances_keep_bearer_auth_isolated(tmp_path):
    seen_headers: list[str] = []
    lock = threading.Lock()

    def handler(request: httpx.Request) -> httpx.Response:
        with lock:
            seen_headers.append(request.headers["Authorization"])
        key = request.headers["Authorization"].split()[-1]
        bal = 10.5 if key == "rpa_alpha" else 42.0
        return httpx.Response(200, json={"data": {"myself": {"clientBalance": bal, "currentSpendPerHr": 0.5}}})

    b1 = RunPodBackend(
        api_key="rpa_alpha",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    b2 = RunPodBackend(
        api_key="rpa_beta",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    results: dict[str, float | None] = {}

    def _call(name, backend):
        results[name] = backend.quota_status().balance

    t1 = threading.Thread(target=_call, args=("b1", b1))
    t2 = threading.Thread(target=_call, args=("b2", b2))
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    assert results == {"b1": 10.5, "b2": 42.0}
    assert set(seen_headers) == {"Bearer rpa_alpha", "Bearer rpa_beta"}


def test_quota_status_fails_closed_on_http_error():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, text="internal error")

    b = RunPodBackend(
        api_key="rpa_test",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        _sleep=lambda _: None,
    )
    q = b.quota_status()
    assert q.available is False
    assert q.balance is None
    assert "error" in q.details


def test_provision_community_then_secure_and_price_cap(tmp_path):
    key = _make_ssh_key(tmp_path)
    attempts: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.runpod.io":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "gpuTypes": [
                            {
                                "id": "NVIDIA RTX A6000",
                                "displayName": "RTX A6000",
                                "memoryInGb": 48,
                                "maxGpuCount": 4,
                                "communityPrice": 0.55,
                                "securePrice": 0.79,
                                "lowestPrice": {"uninterruptablePrice": 0.55, "stockStatus": "High"},
                            }
                        ]
                    }
                },
            )
        body = json.loads(request.content.decode("utf-8"))
        attempts.append(body)
        if body["cloudType"] == "COMMUNITY":
            return httpx.Response(400, text="no instances available in community cloud")
        return httpx.Response(
            201,
            json={"id": "pod-sec-1", "costPerHr": 0.79, "gpuTypeId": "NVIDIA RTX A6000"},
        )

    b = RunPodBackend(
        api_key="rpa_test",
        ssh_key_path=key,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        _sleep=lambda _: None,
    )
    spec = ComputeSpec(
        job_id="job-1",
        run_id="run-1",
        gpu_type="NVIDIA RTX A6000",
        gpu_count=1,
        min_vram_gb=48,
        min_disk_gb=160,
        cloud_type="ALL",
        max_price_per_hour=1.0,
    )
    handle = b.provision(spec)
    assert handle.instance_id == "pod-sec-1"
    assert handle.metadata["cloud_type"] == "SECURE"
    assert [a["cloudType"] for a in attempts] == ["COMMUNITY", "SECURE"]
    assert "PUBLIC_KEY" in attempts[0]["env"]

    # Price cap scales by gpu_count and fails closed on unknown GPU (UNKNOWN_PRICE = 9.99).
    with pytest.raises(CapacityError):
        b.provision(
            ComputeSpec(
                job_id="job-2",
                run_id="run-2",
                gpu_type="NVIDIA RTX A6000",
                gpu_count=2,
                cloud_type="SECURE",
                max_price_per_hour=1.0,  # 2 * 0.79 = 1.58 > 1.0
            )
        )
    with pytest.raises(CapacityError):
        b.provision(
            ComputeSpec(
                job_id="job-3",
                run_id="run-3",
                gpu_type="NVIDIA Unlisted Experimental",
                gpu_count=1,
                cloud_type="ALL",
                max_price_per_hour=5.0,
            )
        )


def test_provision_402_raises_quota_exhausted(tmp_path):
    key = _make_ssh_key(tmp_path)

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.runpod.io":
            return httpx.Response(200, json={"data": {"gpuTypes": []}})
        return httpx.Response(402, text="insufficient funds")

    b = RunPodBackend(
        api_key="rpa_test",
        ssh_key_path=key,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        _sleep=lambda _: None,
    )
    with pytest.raises(QuotaExhaustedError):
        b.provision(ComputeSpec(job_id="j1", run_id="r1", gpu_type="NVIDIA A40", cloud_type="ALL"))


def test_wait_ready_handles_rest_and_graphql_shapes_and_terminal_errors(tmp_path):
    key = _make_ssh_key(tmp_path)
    pod_payloads = [
        {"id": "p1", "desiredStatus": "RUNNING", "publicIp": "203.0.113.10", "portMappings": {"22": 22022}, "costPerHr": 0.65},
        {"id": "p2", "desiredStatus": "RUNNING", "runtime": {"ports": [{"privatePort": 22, "isIpPublic": True, "ip": "203.0.113.11", "publicPort": 22023}]}},
        {"id": "p3", "desiredStatus": "EXITED"},
    ]
    idx = {"i": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        p = pod_payloads[idx["i"]]
        idx["i"] += 1
        return httpx.Response(200, json=p)

    b = RunPodBackend(
        api_key="rpa_test",
        ssh_key_path=key,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        _sleep=lambda _: None,
    )
    fake_client = _FakeSSHClient()
    b._paramiko = types.SimpleNamespace(
        SSHClient=lambda: fake_client,
        AutoAddPolicy=lambda: object(),
        SSHException=RuntimeError,
    )

    h1 = b.wait_ready(InstanceHandle(backend="runpod", instance_id="p1", gpu_type="NVIDIA A40"))
    assert h1.metadata["ssh_host"] == "203.0.113.10"
    assert h1.metadata["ssh_port"] == 22022
    assert h1.cost_per_hour == 0.65

    h2 = b.wait_ready(InstanceHandle(backend="runpod", instance_id="p2", gpu_type="NVIDIA A40"))
    assert h2.metadata["ssh_host"] == "203.0.113.11"
    assert h2.metadata["ssh_port"] == 22023

    with pytest.raises(BackendError, match="terminal state: EXITED"):
        b.wait_ready(InstanceHandle(backend="runpod", instance_id="p3", gpu_type="NVIDIA A40"))


def test_is_alive_and_terminate_404_and_verification(tmp_path):
    calls: list[tuple[str, str]] = []
    mode = {"state": "running"}

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, str(request.url)))
        if request.method == "DELETE":
            if mode["state"] == "gone404":
                return httpx.Response(404, text="not found")
            mode["state"] = "exited"
            return httpx.Response(200, json={"ok": True})
        if mode["state"] == "network_err":
            raise httpx.ConnectError("flaky")
        if mode["state"] == "exited":
            return httpx.Response(200, json={"id": "p1", "desiredStatus": "EXITED"})
        return httpx.Response(200, json={"id": "p1", "desiredStatus": "RUNNING"})

    b = RunPodBackend(
        api_key="rpa_test",
        ssh_key_path=_make_ssh_key(tmp_path),
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        _sleep=lambda _: None,
    )
    h = InstanceHandle(backend="runpod", instance_id="p1", gpu_type="NVIDIA A40")
    assert b.is_alive(h) is True

    mode["state"] = "network_err"
    assert b.is_alive(h) is True  # fail-open on transient error

    mode["state"] = "gone404"
    calls.clear()
    assert b.terminate(h) is True
    assert calls == [("DELETE", "https://rest.runpod.io/v1/pods/p1")]

    mode["state"] = "running"
    calls.clear()
    assert b.terminate(h) is True
    assert any(m == "DELETE" for m, _ in calls)
    assert any(m == "GET" for m, _ in calls)


def test_pooled_ssh_reuse_reconnect_heartbeat_and_timeout(tmp_path):
    key = _make_ssh_key(tmp_path)
    created: list[_FakeSSHClient] = []

    def _new_client():
        c = _FakeSSHClient()
        created.append(c)
        return c

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"id": "p1", "desiredStatus": "RUNNING", "publicIp": "203.0.113.5", "portMappings": {"22": 2222}},
        )

    b = RunPodBackend(
        api_key="rpa_test",
        ssh_key_path=key,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        _sleep=lambda _: None,
    )
    b._paramiko = types.SimpleNamespace(
        SSHClient=_new_client,
        AutoAddPolicy=lambda: object(),
        SSHException=RuntimeError,
    )
    h = InstanceHandle(
        backend="runpod",
        instance_id="p1",
        gpu_type="NVIDIA A40",
        metadata={"ssh_host": "203.0.113.5", "ssh_port": 2222},
    )

    r1 = b.exec(h, "echo one")
    r2 = b.exec(h, "echo two")
    assert r1.code == 0 and r2.code == 0
    assert len(created) == 1  # pooled client reused
    assert "HF_DATASETS_CACHE=/opt/blockquant/datasets" in created[0].commands[0]

    b.heartbeat(h)
    assert created[0].transport.ignores == 1

    # Drop transport -> reconnects cleanly and invalidates cached endpoint.
    created[0].transport._active = False
    r3 = b.exec(h, "echo three")
    assert r3.code == 0
    assert len(created) == 2

    # Timeout raises BackendTimeoutError without blind retry and closes channel.
    timed_channel = _FakeChannel()
    created[1]._exec_handler = lambda cmd, timeout: (
        None,
        _FakeStream(b"", timed_channel, raise_on_read=socket.timeout("timed out")),
        _FakeStream(b"", timed_channel),
    )
    with pytest.raises(BackendTimeoutError):
        b.exec(h, "sleep 999", timeout_s=2)
    assert timed_channel.closed is True

    b.close()
    assert created[1].closed is True


def test_sftp_upload_mode_0600_download_enoent_and_spawn_detached(tmp_path):
    key = _make_ssh_key(tmp_path)
    sftp = _FakeSFTP()

    def _exec_handler(cmd, timeout):
        ch = _FakeChannel(0)
        if "nohup setsid" in cmd:
            return None, _FakeStream(b"4242\n", ch), _FakeStream(b"", ch)
        return None, _FakeStream(b"", ch), _FakeStream(b"", ch)

    client = _FakeSSHClient(exec_handler=_exec_handler, sftp=sftp)
    b = RunPodBackend(
        api_key="rpa_test",
        ssh_key_path=key,
        http_client=httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, json={}))),
        _sleep=lambda _: None,
    )
    b._paramiko = types.SimpleNamespace(
        SSHClient=lambda: client,
        AutoAddPolicy=lambda: object(),
        SSHException=RuntimeError,
    )
    h = InstanceHandle(
        backend="runpod",
        instance_id="p1",
        gpu_type="NVIDIA A40",
        metadata={"ssh_host": "203.0.113.5", "ssh_port": 2222},
    )

    b.upload_bytes(h, b'{"secret":"val"}', "/quant/sub/bq-config.json", mode=0o600)
    assert sftp.modes["/quant/sub/bq-config.json"] == 0o600
    assert sftp.mode_before_write["/quant/sub/bq-config.json"] is True
    assert "/quant/sub" in sftp.dirs
    assert b.download_bytes(h, "/quant/sub/bq-config.json") == b'{"secret":"val"}'

    with pytest.raises(FileNotFoundError):
        b.download_bytes(h, "/quant/does-not-exist.json")

    pid = b.spawn_detached(
        h,
        "python -m blockquant.runner.cli",
        "/quant/bq.log",
        "/quant/bq.pid",
        env={"BQ_PROVIDER": "runpod"},
    )
    assert pid == 4242
    assert client.closed is False  # channel closed, pooled client stays open
    assert "BQ_PROVIDER=runpod" in client.commands[-1]


def test_tail_log_utf8_multibyte_boundary_safety(tmp_path):
    # "café€" -> b"caf\xc3\xa9\xe2\x82\xac" (3 + 2 + 3 = 8 bytes)
    full = "café€\n".encode("utf-8")
    assert _trim_incomplete_utf8(full[:4]) == full[:3]  # holds back 0xc3
    assert _trim_incomplete_utf8(full[:7]) == full[:5]  # holds back 0xe2 0x82
    assert _trim_incomplete_utf8(full) == full

    key = _make_ssh_key(tmp_path)

    def _exec_handler(cmd, timeout):
        # Parse tail -c +{offset+1}
        ch = _FakeChannel(0)
        marker = "tail -c +"
        start_1based = int(cmd.split(marker, 1)[1].split(" ", 1)[0])
        offset = start_1based - 1
        # Simulate first read cutting inside the 3-byte euro sign (byte 7 of 9).
        chunk = full[offset:7] if offset == 0 else full[offset:]
        return None, _FakeStream(chunk, ch), _FakeStream(b"", ch)

    client = _FakeSSHClient(exec_handler=_exec_handler)
    b = RunPodBackend(
        api_key="rpa_test",
        ssh_key_path=key,
        http_client=httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(200, json={}))),
        _sleep=lambda _: None,
    )
    b._paramiko = types.SimpleNamespace(
        SSHClient=lambda: client,
        AutoAddPolicy=lambda: object(),
        SSHException=RuntimeError,
    )
    h = InstanceHandle(
        backend="runpod",
        instance_id="p1",
        gpu_type="NVIDIA A40",
        metadata={"ssh_host": "203.0.113.5", "ssh_port": 2222},
    )

    c1 = b.tail_log(h, "/quant/bq-events.jsonl", offset_bytes=0)
    assert c1.text == "café"
    assert c1.next_offset == 5  # raw byte offset right before €

    c2 = b.tail_log(h, "/quant/bq-events.jsonl", offset_bytes=c1.next_offset)
    assert c2.text == "€\n"
    assert c2.next_offset == len(full)
    assert c1.text + c2.text == "café€\n"


def test_dead_ssh_transport_invalidates_endpoint_and_requeries_pod(tmp_path):
    key = _make_ssh_key(tmp_path)
    created: list[_FakeSSHClient] = []
    pod_gets: list[str] = []

    def _new_client():
        c = _FakeSSHClient()
        created.append(c)
        return c

    def handler(request: httpx.Request) -> httpx.Response:
        pod_gets.append(str(request.url))
        return httpx.Response(
            200,
            json={
                "id": "p1",
                "desiredStatus": "RUNNING",
                "publicIp": "198.51.100.99",
                "portMappings": {"22": 33333},
            },
        )

    b = RunPodBackend(
        api_key="rpa_test",
        ssh_key_path=key,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        _sleep=lambda _: None,
    )
    b._paramiko = types.SimpleNamespace(
        SSHClient=_new_client,
        AutoAddPolicy=lambda: object(),
        SSHException=RuntimeError,
    )
    h = InstanceHandle(
        backend="runpod",
        instance_id="p1",
        gpu_type="NVIDIA A40",
        metadata={"ssh_host": "203.0.113.5", "ssh_port": 2222},
    )

    assert b.exec(h, "echo one").code == 0
    assert created[0].connected_to == ("203.0.113.5", 2222)
    assert pod_gets == []

    # Drop the pooled transport: reconnect must clear cached endpoint and query GET /v1/pods/p1.
    created[0].transport._active = False
    assert b.exec(h, "echo two").code == 0
    assert len(created) == 2
    assert pod_gets == ["https://rest.runpod.io/v1/pods/p1"]
    assert created[1].connected_to == ("198.51.100.99", 33333)
    assert h.metadata["ssh_host"] == "198.51.100.99"
    assert h.metadata["ssh_port"] == 33333


def test_provision_enforces_price_cap_across_all_gpu_type_ids(tmp_path):
    key = _make_ssh_key(tmp_path)
    post_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.runpod.io":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "gpuTypes": [
                            {
                                "id": "NVIDIA GeForce RTX 3090",
                                "displayName": "RTX 3090",
                                "memoryInGb": 24,
                                "communityPrice": 0.44,
                                "securePrice": 0.59,
                            },
                            {
                                "id": "NVIDIA H200",
                                "displayName": "H200",
                                "memoryInGb": 141,
                                "communityPrice": 3.99,
                                "securePrice": 4.49,
                            },
                        ]
                    }
                },
            )
        body = json.loads(request.content.decode("utf-8"))
        post_payloads.append(body)
        return httpx.Response(201, json={"id": "pod-capped", "costPerHr": 0.44, "gpuTypeId": "NVIDIA GeForce RTX 3090"})

    b = RunPodBackend(
        api_key="rpa_test",
        ssh_key_path=key,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        _sleep=lambda _: None,
    )
    h = b.provision(
        ComputeSpec(
            job_id="job-cap",
            run_id="run-cap",
            gpu_type="NVIDIA GeForce RTX 3090",
            gpu_count=1,
            cloud_type="ALL",
            max_price_per_hour=1.0,
            metadata={"gpu_type_ids": ["NVIDIA GeForce RTX 3090", "NVIDIA H200"]},
        )
    )
    assert h.instance_id == "pod-capped"
    assert len(post_payloads) == 1
    assert post_payloads[0]["gpuTypeIds"] == ["NVIDIA GeForce RTX 3090"]
    assert "NVIDIA H200" not in post_payloads[0]["gpuTypeIds"]

    # If every candidate exceeds the cap, fail closed with CapacityError without calling POST /pods.
    post_payloads.clear()
    with pytest.raises(CapacityError):
        b.provision(
            ComputeSpec(
                job_id="job-cap2",
                run_id="run-cap2",
                gpu_type="NVIDIA H200",
                gpu_count=1,
                cloud_type="ALL",
                max_price_per_hour=0.20,
                metadata={"gpu_type_ids": ["NVIDIA GeForce RTX 3090", "NVIDIA H200"]},
            )
        )
    assert post_payloads == []


def test_provision_filters_gpus_below_min_vram_gb(tmp_path):
    key = _make_ssh_key(tmp_path)
    post_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "api.runpod.io":
            return httpx.Response(
                200,
                json={
                    "data": {
                        "gpuTypes": [
                            {
                                "id": "NVIDIA GeForce RTX 4090",
                                "displayName": "RTX 4090",
                                "memoryInGb": 24,
                                "communityPrice": 0.59,
                                "securePrice": 0.69,
                            },
                            {
                                "id": "NVIDIA RTX A6000",
                                "displayName": "RTX A6000",
                                "memoryInGb": 48,
                                "communityPrice": 0.79,
                                "securePrice": 0.89,
                            },
                        ]
                    }
                },
            )
        body = json.loads(request.content.decode("utf-8"))
        post_payloads.append(body)
        return httpx.Response(201, json={"id": "pod-vram-ok", "costPerHr": 0.79, "gpuTypeId": "NVIDIA RTX A6000"})

    b = RunPodBackend(
        api_key="rpa_test",
        ssh_key_path=key,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        _sleep=lambda _: None,
    )
    h = b.provision(
        ComputeSpec(
            job_id="job-vram",
            run_id="run-vram",
            gpu_type="NVIDIA GeForce RTX 4090",
            gpu_count=1,
            min_vram_gb=32,
            cloud_type="ALL",
            max_price_per_hour=1.50,
            metadata={"gpu_type_ids": ["NVIDIA GeForce RTX 4090", "NVIDIA RTX A6000"]},
        )
    )
    assert h.instance_id == "pod-vram-ok"
    assert len(post_payloads) == 1
    assert post_payloads[0]["gpuTypeIds"] == ["NVIDIA RTX A6000"]

    # When every candidate has less VRAM than min_vram_gb, fail closed with CapacityError and 0 POST calls.
    post_payloads.clear()
    with pytest.raises(CapacityError, match="min_vram 64GB"):
        b.provision(
            ComputeSpec(
                job_id="job-vram-fail",
                run_id="run-vram-fail",
                gpu_type="NVIDIA GeForce RTX 4090",
                gpu_count=1,
                min_vram_gb=64,
                cloud_type="ALL",
                max_price_per_hour=2.00,
                metadata={"gpu_type_ids": ["NVIDIA GeForce RTX 4090", "NVIDIA RTX A6000"]},
            )
        )
    assert post_payloads == []


def test_endpoint_url_overrides_from_kwargs_and_env(monkeypatch, tmp_path):
    key = _make_ssh_key(tmp_path)
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, str(request.url)))
        if str(request.url).endswith("/graphql"):
            return httpx.Response(200, json={"data": {"myself": {"clientBalance": 42.5, "currentSpendPerHr": 1.2}}})
        if request.method == "POST":
            return httpx.Response(201, json={"id": "pod-custom", "costPerHr": 0.59, "gpuTypeId": "NVIDIA A40"})
        if request.method == "DELETE":
            return httpx.Response(200, json={"deleted": True})
        return httpx.Response(404)

    monkeypatch.setenv("RUNPOD_API_BASE_URL", "http://127.0.0.1:9911/")
    monkeypatch.delenv("RUNPOD_REST_URL", raising=False)
    monkeypatch.delenv("RUNPOD_GRAPHQL_URL", raising=False)
    b_base = RunPodBackend(
        api_key="rpa_test",
        ssh_key_path=key,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        _sleep=lambda _: None,
    )
    assert b_base.rest_url == "http://127.0.0.1:9911/v1"
    assert b_base.graphql_url == "http://127.0.0.1:9911/graphql"
    qs = b_base.quota_status()
    assert qs.balance == 42.5
    assert ("POST", "http://127.0.0.1:9911/graphql") in seen

    monkeypatch.setenv("RUNPOD_REST_URL", "http://127.0.0.1:9922/custom-v1/")
    monkeypatch.setenv("RUNPOD_GRAPHQL_URL", "http://127.0.0.1:9922/custom-gql/")
    b_env = RunPodBackend(
        api_key="rpa_test",
        ssh_key_path=key,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        _sleep=lambda _: None,
    )
    assert b_env.rest_url == "http://127.0.0.1:9922/custom-v1"
    assert b_env.graphql_url == "http://127.0.0.1:9922/custom-gql"

    seen.clear()
    b_kw = RunPodBackend(
        api_key="rpa_test",
        ssh_key_path=key,
        rest_url="http://127.0.0.1:9933/v1/",
        graphql_url="http://127.0.0.1:9933/graphql/",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        _sleep=lambda _: None,
    )
    h = b_kw.provision(
        ComputeSpec(job_id="j1", run_id="r1", gpu_type="NVIDIA A40", gpu_count=1, cloud_type="COMMUNITY")
    )
    assert b_kw.terminate(h, verify=False) is True
    assert ("POST", "http://127.0.0.1:9933/v1/pods") in seen
    assert ("DELETE", "http://127.0.0.1:9933/v1/pods/pod-custom") in seen


def test_provision_without_default_ssh_key_omits_public_key_but_explicit_missing_fails(monkeypatch, tmp_path):
    missing_default = tmp_path / "missing_default_id_rsa"
    monkeypatch.setattr(RunPodBackend, "DEFAULT_SSH_KEY", missing_default)
    monkeypatch.delenv("RUNPOD_SSH_KEY_PATH", raising=False)
    post_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url).endswith("/graphql"):
            return httpx.Response(200, json={"data": {"gpuTypes": []}})
        body = json.loads(request.content.decode("utf-8"))
        post_payloads.append(body)
        return httpx.Response(201, json={"id": "pod-nokey", "costPerHr": 0.44, "gpuTypeId": "NVIDIA A40"})

    b_default = RunPodBackend(
        api_key="rpa_test",
        rest_url="http://127.0.0.1:9944/v1",
        graphql_url="http://127.0.0.1:9944/graphql",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        _sleep=lambda _: None,
    )
    h = b_default.provision(
        ComputeSpec(job_id="j1", run_id="r1", gpu_type="NVIDIA A40", gpu_count=1, cloud_type="COMMUNITY")
    )
    assert h.instance_id == "pod-nokey"
    assert "PUBLIC_KEY" not in post_payloads[0]["env"]

    b_explicit = RunPodBackend(
        api_key="rpa_test",
        ssh_key_path=tmp_path / "explicit_missing_key",
        rest_url="http://127.0.0.1:9944/v1",
        graphql_url="http://127.0.0.1:9944/graphql",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
        _sleep=lambda _: None,
    )
    with pytest.raises(BackendError, match="SSH private key not found"):
        b_explicit.provision(
            ComputeSpec(job_id="j2", run_id="r2", gpu_type="NVIDIA A40", gpu_count=1, cloud_type="COMMUNITY")
        )


def test_terminate_does_not_block_on_ssh_connect_retry_and_aborts_wait(tmp_path):
    import threading
    import time

    key = _make_ssh_key(tmp_path)
    delete_requests: list[str] = []
    first_connect_failed = threading.Event()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            delete_requests.append(str(request.url))
            return httpx.Response(200, json={"ok": True})
        if request.method == "GET":
            if delete_requests:
                return httpx.Response(404)
            return httpx.Response(
                200,
                json={
                    "id": "pod-race",
                    "desiredStatus": "RUNNING",
                    "publicIp": "203.0.113.5",
                    "portMappings": {"22": 2222},
                },
            )
        return httpx.Response(404)

    class _FailingSSHClient:
        def set_missing_host_key_policy(self, _policy):
            pass

        def connect(self, **_kwargs):
            first_connect_failed.set()
            raise OSError("Connection refused")

        def close(self):
            pass

    b = RunPodBackend(
        api_key="rpa_test",
        ssh_key_path=key,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    b._paramiko = types.SimpleNamespace(
        SSHClient=_FailingSSHClient,
        AutoAddPolicy=lambda: object(),
        SSHException=RuntimeError,
    )
    h = InstanceHandle(
        backend="runpod",
        instance_id="pod-race",
        gpu_type="NVIDIA A40",
        metadata={"ssh_host": "203.0.113.5", "ssh_port": 2222},
    )

    worker_error: list[BaseException] = []

    def _worker():
        try:
            b._acquire_ssh_client(h, connect_retries=5)
        except BaseException as exc:
            worker_error.append(exc)

    t = threading.Thread(target=_worker, daemon=True)
    t.start()
    assert first_connect_failed.wait(timeout=2.0)

    t0 = time.monotonic()
    ok = b.terminate(h, verify=True, poll_interval_s=0.05)
    term_elapsed = time.monotonic() - t0
    assert ok is True
    assert term_elapsed < 1.0, f"terminate() blocked for {term_elapsed:.2f}s"
    assert delete_requests == ["https://rest.runpod.io/v1/pods/pod-race"]

    t.join(timeout=1.0)
    assert not t.is_alive(), "SSH connect retry thread did not wake and abort on terminate()"
    assert len(worker_error) == 1
    assert isinstance(worker_error[0], BackendError)
    assert "terminated" in str(worker_error[0]).lower()

