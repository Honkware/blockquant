import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from blockquant.providers.base import (
    BackendTimeoutError,
    ComputeSpec,
    PreemptedRun,
    QuotaExhaustedError,
)
from blockquant.providers.colab.cli_backend import (
    ColabCliBackend,
    parse_sessions,
    parse_usage,
)

USAGE_OK = "Current balance: 412.50 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n"


class FakeColab:
    """Stands in for the `colab` binary. exec really runs the piped code with
    local Python, so the wrapper, env file and sentinel parsing are exercised
    end to end rather than mocked."""

    def __init__(self, usage=USAGE_OK):
        self.usage = usage
        self.sessions: dict[str, dict] = {}
        self.orphans: list[str] = []
        self.calls: list[tuple[list[str], str | None]] = []
        self.new_behavior = "ok"

    def _lines(self):
        rows = [f"[{n}] {s['endpoint']} | Hardware: {s['hw']} | Shape: Standard | Variant: GPU" for n, s in self.sessions.items()]
        rows += [f"[?] {ep} | Hardware: A100 | Shape: Standard | Variant: GPU" for ep in self.orphans]
        return "\n".join(rows) + "\n"

    def __call__(self, argv, input=None, timeout=None, **_kw):
        self.calls.append((list(argv), input))
        args = argv[1:]
        while args and args[0] in ("--auth", "-c"):
            args = args[2:]
        cmd, rest = args[0], args[1:]
        name = rest[rest.index("-s") + 1] if "-s" in rest else None

        def done(out="", err="", rc=0):
            return subprocess.CompletedProcess(argv, rc, out, err)

        missing = done(f"[colab] Session '{name}' not found.\n", rc=1)
        if cmd == "usage":
            return done(self.usage)
        if cmd == "sessions":
            return done(self._lines())
        if cmd == "new":
            gpu = rest[rest.index("--gpu") + 1]
            if self.new_behavior == "timeout":
                self.orphans.append("gpu-a100-orphan")
                raise subprocess.TimeoutExpired(argv, timeout)
            if self.new_behavior == "quota":
                return done("", "[colab] Error: insufficient compute units\n", 1)
            self.sessions[name] = {"endpoint": f"gpu-{gpu.lower()}-{name}", "hw": gpu}
            return done("[colab] Session READY.\n")
        if cmd == "stop":
            if name in self.sessions:
                del self.sessions[name]
            elif name in self.orphans:
                self.orphans.remove(name)
            else:
                return missing
            return done("[colab] Session terminated.\n")
        if name not in self.sessions:
            return missing
        if cmd == "status":
            return done(self._lines())
        if cmd == "exec":
            p = subprocess.run([sys.executable, "-c", input], capture_output=True, text=True, check=False)
            return done("[colab] noise before\n" + p.stdout, p.stderr, p.returncode)
        if cmd == "upload":
            Path(rest[-1]).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(rest[-2], rest[-1])
            return done()
        if cmd == "download":
            shutil.copyfile(rest[-2], rest[-1])
            return done()
        raise AssertionError(f"unexpected colab call {argv}")


@pytest.fixture
def fake():
    return FakeColab()


@pytest.fixture
def backend(fake, tmp_path):
    be = ColabCliBackend(colab_bin="colab", auth="oauth2", _run=fake, _sleep=lambda _s: None)
    be.ENV_DIR = str(tmp_path / "env")
    return be


def _spec(run_id="run-1", vram=40):
    return ComputeSpec(job_id="job-1", run_id=run_id, min_vram_gb=vram, metadata={"params_b": 32.0, "size_gb": 64.0})


def test_parsers_read_cli_output():
    assert parse_usage(USAGE_OK) == {"balance": 412.5, "rate_per_hour": 0.0, "active": 0.0}
    rows = parse_sessions("[bq-x] gpu-a100-s-1 | Hardware: A100 | Shape: High-RAM | Variant: GPU | Status: IDLE\nnoise\n")
    assert rows == [{"name": "bq-x", "endpoint": "gpu-a100-s-1", "hw": "A100"}]


def test_quota_gates_on_balance_and_active_runtimes(fake, backend):
    assert backend.quota_status().available
    backend.refresh_pool_quotas()
    fake.usage = USAGE_OK.replace("Active assignments: 0", "Active assignments: 1")
    qs = backend.quota_status()
    assert not qs.available and "active runtime" in qs.details["reason"]
    backend.refresh_pool_quotas()
    fake.usage = "Current balance: 0.00 compute units\nUsage rate: 0.00/hr\nActive assignments: 0\n"
    assert "below" in backend.quota_status().details["reason"]
    backend.refresh_pool_quotas()
    fake.usage = ""
    assert "not signed in" in backend.quota_status().details["reason"]


def test_provision_exec_and_files_round_trip(fake, backend, tmp_path):
    handle = backend.provision(_spec())
    new_call = next(argv for argv, _ in fake.calls if "new" in argv)
    assert new_call == ["colab", "--auth", "oauth2", "new", "-s", "bq-run-1", "--gpu", "A100"]
    assert handle.instance_id == "bq-run-1" and handle.gpu_type == "A100" and handle.vram_gb == 40
    assert handle.account_id == ColabCliBackend.ACCOUNT_ID

    res = backend.exec(handle, "echo out; echo err >&2; printf %s \"$HF_TOKEN\"; exit 3", env={"HF_TOKEN": "hf_secret"})
    assert (res.stdout, res.stderr, res.code) == ("out\nhf_secret", "err\n", 3)
    for argv, stdin in fake.calls:
        assert "hf_secret" not in " ".join(argv) and "hf_secret" not in (stdin or "")
    assert not any((tmp_path / "env").iterdir()), "env file must be removed after use"

    remote = str(tmp_path / "remote" / "sub" / "log.txt")
    backend.upload_bytes(handle, "héllo wörld\n".encode(), remote)
    assert backend.download_bytes(handle, remote) == "héllo wörld\n".encode()
    first = backend.tail_log(handle, remote, 0)
    assert first.text == "héllo wörld\n" and first.next_offset == len("héllo wörld\n".encode())
    assert backend.tail_log(handle, remote, first.next_offset).text == ""

    assert backend.is_alive(handle)
    assert backend.terminate(handle) and backend.terminate(handle)
    assert not fake.sessions and not backend.is_alive(handle)


def test_exec_timeout_raises(backend):
    handle = backend.provision(_spec())
    with pytest.raises(BackendTimeoutError):
        backend.exec(handle, "sleep 5", timeout_s=1)


def test_lost_session_is_preempted(fake, backend):
    handle = backend.provision(_spec())
    fake.sessions.clear()
    with pytest.raises(PreemptedRun):
        backend.exec(handle, "true")
    assert not backend.is_alive(handle)


def test_failed_new_reaps_orphan_assignment(fake, backend):
    fake.orphans.append("gpu-l4-joes-own")
    fake.sessions["mine"] = {"endpoint": "gpu-l4-mine", "hw": "L4"}
    fake.new_behavior = "timeout"
    with pytest.raises(BackendTimeoutError):
        backend.provision(_spec())
    # Only the assignment that appeared during our `new` is released.
    assert fake.orphans == ["gpu-l4-joes-own"] and "mine" in fake.sessions


def test_quota_refusal_maps_to_quota_error(fake, backend):
    fake.new_behavior = "quota"
    with pytest.raises(QuotaExhaustedError):
        backend.provision(_spec())


def test_default_backends_pick_cli_transport(monkeypatch):
    from api.main import _default_backends

    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)
    monkeypatch.setenv("BLOCKQUANT_COLAB_TRANSPORT", "cli")
    assert isinstance(_default_backends(None)["colab"], ColabCliBackend)
    monkeypatch.setenv("BLOCKQUANT_COLAB_TRANSPORT", "bogus")
    with pytest.raises(ValueError):
        _default_backends(None)
