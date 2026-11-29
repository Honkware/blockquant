"""Unit tests for RemoteJobRunner orchestrator and runner bundle staging."""
from __future__ import annotations

import io
import json
import subprocess
import sys
import tarfile
import threading
from typing import Any

import pytest

from blockquant.orchestrator import (
    OOM_RUNNER_SCRIPT,
    JobRunSpec,
    RemoteJobRunner,
    _diagnose_failure,
    build_runner_bundle,
)
from blockquant.providers.base import (
    BackendCapabilities,
    BackendError,
    BackendTimeoutError,
    BootstrapError,
    ComputeBackend,
    ComputeSpec,
    ExecResult,
    InstanceHandle,
    LogChunk,
    PreemptedRun,
    QuotaStatus,
)


class FakeBackend(ComputeBackend):
    name = "runpod"

    def __init__(self, *, work_root_path: str = "/quant"):
        self._work_root = work_root_path
        self.api_key = "rpa_backend_secret"
        self.provisioned: list[ComputeSpec] = []
        self.terminated: list[str] = []
        self.heartbeats: list[str] = []
        self.uploaded: dict[str, tuple[bytes, int | None]] = {}
        self.spawned: list[dict[str, Any]] = []
        self.files: dict[str, bytes] = {}
        self.alive = True
        self.process_running = True
        self.bootstrap_ok = True
        self.fail_wait_ready: Exception | None = None
        self.fail_spawn: Exception | None = None
        self.event_chunks: list[str] = []
        self.log_chunks: list[str] = []
        self._event_idx = 0
        self._log_idx = 0
        self.on_poll_tick = None

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name=self.name,
            max_gpu_count=4,
            supports_ssh=True,
            supports_spot_resume=False,
            supports_disk_sizing=True,
            gpu_tiers=("24GB", "48GB"),
            billing_unit="usd",
        )

    def quota_status(self) -> QuotaStatus:
        return QuotaStatus(provider=self.name, available=True, unit="usd", balance=50.0, rate_per_hour=0.0)

    def provision(self, spec: ComputeSpec) -> InstanceHandle:
        self.provisioned.append(spec)
        return InstanceHandle(
            backend=self.name,
            instance_id="inst-1",
            gpu_type=spec.gpu_type or "NVIDIA A40",
            gpu_count=spec.gpu_count,
            vram_gb=48,
            cost_per_hour=0.8,
        )

    def wait_ready(self, handle: InstanceHandle, timeout_s: int = 600) -> InstanceHandle:
        if self.fail_wait_ready is not None:
            raise self.fail_wait_ready
        handle.metadata["ssh_host"] = "198.51.100.2"
        handle.metadata["ssh_port"] = 22022
        return handle

    def bootstrap(self, handle: InstanceHandle) -> bool:
        return self.bootstrap_ok

    def is_alive(self, handle: InstanceHandle) -> bool:
        return self.alive

    def heartbeat(self, handle: InstanceHandle) -> None:
        self.heartbeats.append(handle.instance_id)

    def exec(self, handle: InstanceHandle, cmd: str, timeout_s: int = 300, env=None) -> ExecResult:
        if "kill -0" in cmd:
            return ExecResult(stdout="running\n" if self.process_running else "done\n", stderr="", code=0)
        return ExecResult(stdout="", stderr="", code=0)

    def spawn_detached(self, handle: InstanceHandle, cmd: str, log_path: str, pid_path: str, env=None) -> int | None:
        if self.fail_spawn is not None:
            raise self.fail_spawn
        self.spawned.append({"cmd": cmd, "log_path": log_path, "pid_path": pid_path, "env": dict(env or {})})
        return 777

    def upload_bytes(self, handle: InstanceHandle, data: bytes, remote_path: str, mode: int | None = None) -> None:
        self.uploaded[remote_path] = (data, mode)
        self.files[remote_path] = data

    def download_bytes(self, handle: InstanceHandle, remote_path: str) -> bytes:
        if remote_path not in self.files:
            raise FileNotFoundError(remote_path)
        return self.files[remote_path]

    def tail_log(self, handle: InstanceHandle, log_path: str, offset_bytes: int = 0) -> LogChunk:
        if log_path.endswith("bq-events.jsonl"):
            if self.on_poll_tick is not None:
                self.on_poll_tick()
            if self._event_idx < len(self.event_chunks):
                text = self.event_chunks[self._event_idx]
                self._event_idx += 1
                return LogChunk(text=text, next_offset=offset_bytes + len(text.encode("utf-8")))
            return LogChunk(text="", next_offset=offset_bytes)
        if self._log_idx < len(self.log_chunks):
            text = self.log_chunks[self._log_idx]
            self._log_idx += 1
            return LogChunk(text=text, next_offset=offset_bytes + len(text.encode("utf-8")))
        return LogChunk(text="", next_offset=offset_bytes)

    def terminate(self, handle: InstanceHandle) -> bool:
        self.terminated.append(handle.instance_id)
        self.alive = False
        return True

    def work_root(self, handle: InstanceHandle) -> str:
        return self._work_root


def _spec(**overrides) -> JobRunSpec:
    base = dict(
        job_id="job-100",
        run_id="run-1",
        workload="quant",
        compute=ComputeSpec(job_id="job-100", run_id="run-1", gpu_type="NVIDIA A40"),
        runner_config={
            "model_id": "Qwen/Qwen2.5-7B-Instruct",
            "variants": ["4.0"],
            "hf_token": "hf_secret_token",
        },
        poll_interval_s=1.0,
        heartbeat_interval_s=5.0,
        lease_renew_interval_s=3.0,
    )
    base.update(overrides)
    return JobRunSpec(**base)


def test_build_runner_bundle_contains_runtime_and_vendored_selfcal():
    raw = build_runner_bundle()
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as tf:
        names = set(tf.getnames())
    assert "blockquant/__init__.py" in names
    assert "blockquant/cards.py" in names
    assert "blockquant/card_template.md" in names
    assert "blockquant/weights.py" in names
    assert "blockquant/runner/cli.py" in names
    assert "blockquant/selfcal/VENDOR_MANIFEST.json" in names


def test_happy_path_partial_jsonl_events_0600_config_and_secret_hygiene():
    clock = {"t": 0.0}
    backend = FakeBackend()
    # Split a single JSONL line across two ticks, then emit terminal complete.
    half1 = '{"kind":"progress","stage":"quantize","variant":"4.0","pct":'
    half2 = '50,"layer":16,"layers":32}\n{"kind":"complete","stage":"done","pct":100}\n'
    backend.event_chunks = [half1, half2]
    backend.files["/quant/bq-result.json"] = json.dumps(
        {"status": "complete", "outputs": [{"variant": "4.0", "hf_repo_id": "Honkware/Qwen2.5-7B-exl3-4.0bpw"}]}
    ).encode("utf-8")

    events: list[dict] = []
    handles: list[InstanceHandle] = []
    leases = []

    def _sleep(sec: float) -> None:
        clock["t"] += sec

    runner = RemoteJobRunner(
        on_event=events.append,
        on_handle=handles.append,
        on_lease_renew=lambda: leases.append(clock["t"]),
        _now=lambda: clock["t"],
        _sleep=_sleep,
    )
    outcome = runner.run(backend, _spec())

    assert outcome.status == "complete"
    assert outcome.result["outputs"][0]["variant"] == "4.0"
    assert backend.terminated == ["inst-1"]
    assert len(handles) == 2  # once right after provision, once after wait_ready

    # Config uploaded with 0600 and carries secrets; spawn_detached env/cmd has ZERO secrets.
    cfg_bytes, cfg_mode = backend.uploaded["/quant/bq-config.json"]
    assert cfg_mode == 0o600
    cfg_obj = json.loads(cfg_bytes.decode("utf-8"))
    assert cfg_obj["hf_token"] == "hf_secret_token"
    assert cfg_obj["pod_id"] == "inst-1"

    spawn = backend.spawned[0]
    assert spawn["env"]["BQ_WORK_ROOT"] == "/quant"
    assert spawn["env"]["BQ_CONFIG_PATH"] == "/quant/bq-config.json"
    assert spawn["env"]["BQ_RESULT_PATH"] == "/quant/bq-result.json"
    assert spawn["env"]["BQ_EVENTS_PATH"] == "/quant/bq-events.jsonl"
    assert spawn["env"]["BQ_PROVIDER"] == "runpod"
    assert "hf_secret_token" not in json.dumps(spawn)
    assert "rpa_backend_secret" not in json.dumps(spawn)

    # Partial line reassembled cleanly into 1 progress event + 1 complete event.
    progress_events = [e for e in events if e.get("kind") == "progress"]
    assert len(progress_events) == 1
    assert progress_events[0]["pct"] == 50
    assert progress_events[0]["layer"] == 16
    assert len(leases) >= 1


def test_guaranteed_finally_terminate_on_errors_and_keep_instance():
    # Failure in wait_ready must still terminate.
    b1 = FakeBackend()
    b1.fail_wait_ready = BackendTimeoutError("ssh timeout")
    with pytest.raises(BackendTimeoutError):
        RemoteJobRunner(_sleep=lambda _: None).run(b1, _spec())
    assert b1.terminated == ["inst-1"]

    # Failure in bootstrap must still terminate.
    b2 = FakeBackend()
    b2.bootstrap_ok = False
    with pytest.raises(BootstrapError):
        RemoteJobRunner(_sleep=lambda _: None).run(b2, _spec())
    assert b2.terminated == ["inst-1"]

    # Failure in spawn_detached must still terminate.
    b3 = FakeBackend()
    b3.fail_spawn = RuntimeError("ssh drop")
    with pytest.raises(RuntimeError, match="ssh drop"):
        RemoteJobRunner(_sleep=lambda _: None).run(b3, _spec())
    assert b3.terminated == ["inst-1"]

    # keep_instance=True skips termination even on error/completion.
    b4 = FakeBackend()
    b4.event_chunks = ['{"kind":"complete","stage":"done"}\n']
    b4.files["/quant/bq-result.json"] = b'{"status":"complete","outputs":[]}'
    out = RemoteJobRunner(_sleep=lambda _: None).run(b4, _spec(keep_instance=True))
    assert out.status == "complete"
    assert b4.terminated == []


def test_preemption_raises_preempted_run_while_clean_self_terminate_completes():
    # Preempted before any terminal event -> raises PreemptedRun and still calls terminate().
    b1 = FakeBackend()
    ticks = {"n": 0}

    def _kill_on_tick2():
        ticks["n"] += 1
        if ticks["n"] >= 2:
            b1.alive = False

    b1.event_chunks = ['{"kind":"progress","stage":"quantize","pct":20}\n']
    b1.on_poll_tick = _kill_on_tick2
    with pytest.raises(PreemptedRun) as exc_info:
        RemoteJobRunner(_sleep=lambda _: None).run(b1, _spec())
    assert exc_info.value.handle.instance_id == "inst-1"
    assert exc_info.value.last_offset > 0
    assert b1.terminated == ["inst-1"]

    # Instance dies AFTER terminal complete event -> completes cleanly, no PreemptedRun.
    b2 = FakeBackend()
    b2.event_chunks = ['{"kind":"complete","stage":"done"}\n']
    b2.on_poll_tick = lambda: setattr(b2, "alive", False)
    out = RemoteJobRunner(_sleep=lambda _: None).run(b2, _spec())
    assert out.status == "complete"


def test_cancellation_before_provision_and_mid_run():
    # Cancelled before provision -> zero cloud resources created.
    cancel_pre = threading.Event()
    cancel_pre.set()
    b1 = FakeBackend()
    out1 = RemoteJobRunner(cancel_event=cancel_pre, _sleep=lambda _: None).run(b1, _spec())
    assert out1.status == "cancelled"
    assert b1.provisioned == []
    assert b1.terminated == []

    # Cancelled mid-run -> stops immediately and terminates instance.
    cancel_mid = threading.Event()
    b2 = FakeBackend()
    ticks = {"n": 0}

    def _sleep_and_cancel(sec: float) -> None:
        ticks["n"] += 1
        if ticks["n"] == 2:
            cancel_mid.set()

    out2 = RemoteJobRunner(cancel_event=cancel_mid, _sleep=_sleep_and_cancel).run(b2, _spec())
    assert out2.status == "cancelled"
    assert b2.terminated == ["inst-1"]


def test_periodic_heartbeats_lease_renewals_and_bounds():
    clock = {"t": 0.0}
    leases = []

    def _advance(sec: float) -> None:
        clock["t"] += sec

    # Stall timeout trips while heartbeats & leases fire on schedule.
    b_stall = FakeBackend()
    out_stall = RemoteJobRunner(
        on_lease_renew=lambda: leases.append(clock["t"]),
        _now=lambda: clock["t"],
        _sleep=_advance,
    ).run(
        b_stall,
        _spec(
            poll_interval_s=2.0,
            heartbeat_interval_s=4.0,
            lease_renew_interval_s=3.0,
            stall_timeout_s=10,
            max_runtime_s=100,
        ),
    )
    assert out_stall.status == "stalled"
    assert len(b_stall.heartbeats) >= 2
    assert len(leases) >= 3
    assert b_stall.terminated == ["inst-1"]

    # Max runtime trips even when activity keeps arriving.
    clock["t"] = 0.0
    b_max = FakeBackend()
    b_max.event_chunks = ['{"kind":"heartbeat","stage":"quantize"}\n'] * 20
    out_max = RemoteJobRunner(_now=lambda: clock["t"], _sleep=_advance).run(
        b_max,
        _spec(poll_interval_s=3.0, stall_timeout_s=100, max_runtime_s=8),
    )
    assert out_max.status == "max_runtime"
    assert b_max.terminated == ["inst-1"]


def test_fatal_error_event_with_dead_instance_returns_failed():
    backend = FakeBackend()
    backend.event_chunks = [
        '{"kind":"error","stage":"fatal","msg":"CUDA out of memory during convert"}\n'
    ]
    # Instance exits right after emitting the fatal event before result download can happen.
    backend.on_poll_tick = lambda: setattr(backend, "alive", False)

    out = RemoteJobRunner(_sleep=lambda _: None).run(backend, _spec())
    assert out.status == "failed"
    assert out.error is not None
    assert "CUDA out of memory during convert" in out.error
    assert backend.terminated == ["inst-1"]


def test_jsonl_preserves_unicode_line_and_paragraph_separators():
    backend = FakeBackend()
    msg_with_seps = "step 1\u2028step 2\u2029done"
    progress_line = json.dumps(
        {"kind": "progress", "stage": "quantize", "variant": "4.0", "pct": 42, "msg": msg_with_seps},
        separators=(",", ":"),
        ensure_ascii=False,
    )
    backend.event_chunks = [
        progress_line + "\n",
        '{"kind":"complete","stage":"done","pct":100}\n',
    ]
    backend.files["/quant/bq-result.json"] = b'{"status":"complete","outputs":[]}'

    events: list[dict[str, Any]] = []
    out = RemoteJobRunner(on_event=events.append, _sleep=lambda _: None).run(backend, _spec())

    assert out.status == "complete"
    progress_events = [e for e in events if e.get("kind") == "progress"]
    assert len(progress_events) == 1
    assert progress_events[0]["msg"] == msg_with_seps
    assert not any(e.get("kind") == "log" for e in events)


def test_remote_job_runner_uses_colab_venv_python_and_forwards_checkpoint_env():
    class _ColabLikeBackend(FakeBackend):
        name = "colab"

        def work_root(self, handle: InstanceHandle) -> str:
            return "/content/bq"

        def bootstrap(self, handle: InstanceHandle) -> bool:
            handle.metadata["remote_python"] = "/content/.bq-venv/bin/python"
            return True

    backend = _ColabLikeBackend()
    backend.event_chunks = ['{"kind":"complete","stage":"done","pct":100}\n']
    backend.files["/content/bq/bq-result.json"] = b'{"status":"complete","outputs":[]}'

    spec = _spec(
        extra_env={
            "BQ_CHECKPOINT_REPO": "honkware/bq-checkpoints",
            "BQ_CHECKPOINT_PREFIX": "jobs/job-1",
        }
    )
    out = RemoteJobRunner(_sleep=lambda _: None).run(backend, spec)
    assert out.status == "complete"
    assert len(backend.spawned) == 1
    spawned = backend.spawned[0]
    cmd = spawned["cmd"]
    log_path = spawned["log_path"]
    pid_path = spawned["pid_path"]
    env = spawned["env"]
    assert "/content/.bq-venv/bin/python -X faulthandler -m blockquant.runner.cli" in cmd
    assert log_path == "/content/bq/bq.log"
    assert pid_path == "/content/bq/bq-runner.pid"
    assert env["BQ_WORK_ROOT"] == "/content/bq"
    assert env["BQ_PROVIDER"] == "colab"
    assert env["BQ_CHECKPOINT_REPO"] == "honkware/bq-checkpoints"
    assert env["BQ_CHECKPOINT_PREFIX"] == "jobs/job-1"
    assert "HF_TOKEN" not in env
    assert "hf-test-secret" not in json.dumps(env)


def test_catbench_workload_routes_to_catbench_runner_without_runpod_key():
    import io
    import tarfile

    from blockquant.orchestrator import build_runner_bundle

    tar_bytes = build_runner_bundle()
    with tarfile.open(fileobj=io.BytesIO(tar_bytes), mode="r:gz") as tf:
        names = set(tf.getnames())
    assert "blockquant/runner/catbench.py" in names

    backend = FakeBackend()
    backend.api_key = "rpa_must_never_enter_catbench"
    backend.event_chunks = ['{"kind":"complete","stage":"done","pct":100}\n']
    backend.files["/quant/bq-result.json"] = b'{"status":"complete","model_id":"Qwen/Qwen3-8B"}'

    spec = JobRunSpec(
        job_id="cb-job-1",
        run_id="cb-run-1",
        workload="catbench",
        compute=ComputeSpec(job_id="cb-job-1", run_id="cb-run-1", gpu_count=1, min_vram_gb=24),
        runner_config={
            "model_id": "Qwen/Qwen3-8B",
            "hf_token": "hf_cb_tok",
            "runpod_api_key": "rpa_caller_injected",
            "backstop_seconds": 1800,
        },
        extra_env={"RUNPOD_API_KEY": "rpa_env_injected"},
        poll_interval_s=0.01,
    )
    assert spec.entrypoint_module == "blockquant.runner.catbench"

    out = RemoteJobRunner(_sleep=lambda _: None).run(backend, spec)
    assert out.status == "complete"
    assert len(backend.spawned) == 1
    spawned = backend.spawned[0]
    assert "-m blockquant.runner.catbench" in spawned["cmd"]
    assert "RUNPOD_API_KEY" not in spawned["env"]
    assert "rpa_must_never_enter_catbench" not in json.dumps(spawned)

    uploaded_cfg = json.loads(backend.files["/quant/bq-config.json"].decode("utf-8"))
    assert "runpod_api_key" not in uploaded_cfg
    assert "pod_id" not in uploaded_cfg
    assert "backstop_seconds" not in uploaded_cfg
    assert "rpa_must_never_enter_catbench" not in json.dumps(uploaded_cfg)


def test_bound_backend_runs_compute_spec_and_cleans_up_on_spawn_error():
    events: list[dict] = []
    backend = FakeBackend()
    backend.event_chunks = [
        '{"kind":"progress","stage":"convert","pct":50}\n'
        '{"kind":"done","stage":"done","pct":100}\n'
    ]
    backend.files["/quant/bq-result.json"] = b'{"status":"complete","variants":["4.0"]}'

    runner = RemoteJobRunner(backend=backend, on_event=events.append, _sleep=lambda _: None)
    spec = ComputeSpec(job_id="j-bound", run_id="r-bound", gpu_count=1, min_vram_gb=24)
    out = runner.run(
        spec=spec,
        job_config={"model_id": "Qwen/Qwen2.5-7B-Instruct", "variants": ["4.0"], "kind": "quant"},
        poll_interval_s=0.01,
        heartbeat_interval_s=0.05,
    )
    assert out.status == "complete"
    assert len(backend.terminated) == 1
    assert any(ev.get("stage") == "convert" for ev in events)

    failing_backend = FakeBackend()

    def _boom(*args, **kwargs):
        raise RuntimeError("spawn exploded")

    failing_backend.spawn_detached = _boom
    failing_runner = RemoteJobRunner(backend=failing_backend, _sleep=lambda _: None)
    with pytest.raises(RuntimeError, match="spawn exploded"):
        failing_runner.run(spec=spec, job_config={"kind": "quant"}, poll_interval_s=0.01)
    assert len(failing_backend.terminated) == 1


def test_cancellation_during_wait_ready_exception_returns_cancelled_and_terminates():
    cancel_ev = threading.Event()
    events: list[dict[str, Any]] = []

    class _EvictedWaitReadyBackend(FakeBackend):
        def wait_ready(self, handle: InstanceHandle, timeout_s: int = 600) -> InstanceHandle:
            cancel_ev.set()
            raise BackendError(f"Pod {handle.instance_id} was terminated")

    backend = _EvictedWaitReadyBackend()
    out = RemoteJobRunner(
        on_event=events.append,
        cancel_event=cancel_ev,
        _sleep=lambda _: None,
    ).run(backend, _spec())

    assert out.status == "cancelled"
    assert out.error is None
    assert backend.terminated == ["inst-1"]
    assert any(ev.get("stage") == "cancelled" for ev in events)


def test_wrapper_exit_nonzero_breaks_on_first_poll_and_fails():
    backend = FakeBackend()
    backend.log_chunks = ["ModuleNotFoundError: No module named 'torch'\n[exit] code=1 oom_kills=0 mem_limit=max\n"]
    backend.process_running = False
    polls: list[float] = []

    out = RemoteJobRunner(_sleep=polls.append).run(backend, _spec())

    assert len(polls) == 1
    assert out.status == "failed"
    assert out.error is not None
    assert "code 1" in out.error
    assert backend.terminated == ["inst-1"]


def test_wrapper_exit_oom_breaks_on_first_poll_and_classifies_oom():
    backend = FakeBackend()
    backend.log_chunks = ["[exit] code=137 oom_kills=1 mem_limit=42949672960\n"]
    backend.process_running = False
    polls: list[float] = []

    out = RemoteJobRunner(_sleep=polls.append).run(backend, _spec())

    assert len(polls) == 1
    assert out.status == "failed"
    assert out.error is not None
    assert "OOM-killed" in out.error
    assert "exit 137" in out.error
    assert "oom_kills=1" in out.error
    assert backend.terminated == ["inst-1"]


def test_wrapper_exit_zero_with_result_breaks_on_first_poll_and_completes():
    backend = FakeBackend()
    backend.log_chunks = ["finished\n[exit] code=0 oom_kills=0 mem_limit=max\n"]
    backend.process_running = False
    backend.files["/quant/bq-result.json"] = json.dumps(
        {"status": "complete", "outputs": [{"variant": "4.0"}]}
    ).encode("utf-8")
    polls: list[float] = []

    out = RemoteJobRunner(_sleep=polls.append).run(backend, _spec())

    assert len(polls) == 1
    assert out.status == "complete"
    assert out.result is not None
    assert out.result["outputs"][0]["variant"] == "4.0"
    assert backend.terminated == ["inst-1"]


class _SeqProcessBackend(FakeBackend):
    def __init__(self, alive_seq: list[bool]):
        super().__init__()
        self._alive_seq = list(alive_seq)
        self._alive_idx = 0

    def exec(self, handle: InstanceHandle, cmd: str, timeout_s: int = 300, env=None) -> ExecResult:
        if "kill -0" in cmd:
            running = self._alive_seq[min(self._alive_idx, len(self._alive_seq) - 1)]
            self._alive_idx += 1
            return ExecResult(stdout="running\n" if running else "done\n", stderr="", code=0)
        return super().exec(handle, cmd, timeout_s=timeout_s, env=env)


def test_spurious_exit_zero_while_alive_then_real_exit_one_reports_code_one():
    backend = _SeqProcessBackend([True, True, False])
    backend.log_chunks = [
        "[exit] code=0 oom_kills=0\n",
        "still working\n",
        "[exit] code=1 oom_kills=0 mem_limit=max\n",
    ]
    polls: list[float] = []

    out = RemoteJobRunner(_sleep=polls.append).run(backend, _spec())

    assert len(polls) == 3
    assert out.status == "failed"
    assert out.error == "Remote process exited with code 1"
    assert backend.terminated == ["inst-1"]


def test_spurious_exit_two_while_alive_then_real_oom_reports_oom_kill():
    backend = _SeqProcessBackend([True, False])
    backend.log_chunks = [
        "[exit] code=2 oom_kills=0\n",
        "[exit] code=137 oom_kills=1 mem_limit=42949672960\n",
    ]
    polls: list[float] = []

    out = RemoteJobRunner(_sleep=polls.append).run(backend, _spec())

    assert len(polls) == 2
    assert out.status == "failed"
    assert out.error == "Remote process OOM-killed (exit 137, oom_kills=1)"
    assert backend.terminated == ["inst-1"]


def test_diagnose_failure_prefers_explicit_exit_code_or_last_anchored_sentinel():
    assert (
        _diagnose_failure(["[exit] code=0 oom_kills=0", "[exit] code=1 oom_kills=0"])
        == "Remote process exited with code 1"
    )
    assert (
        _diagnose_failure(["[exit] code=2 oom_kills=0", "[exit] code=137 oom_kills=1"])
        == "Remote process OOM-killed (exit 137, oom_kills=1)"
    )
    assert (
        _diagnose_failure(["[exit] code=2 oom_kills=0", "[exit] code=0 oom_kills=0"])
        == "Remote workload exited without producing a result file"
    )
    assert (
        _diagnose_failure(["printed docs: [exit] code=1 oom_kills=0"])
        == "Remote workload exited without producing a result file"
    )
    assert (
        _diagnose_failure(["[exit] code=0 oom_kills=0"], exit_code=1, oom_kills=0)
        == "Remote process exited with code 1"
    )
    assert (
        _diagnose_failure(["[exit] code=2 oom_kills=0"], exit_code=137, oom_kills=1)
        == "Remote process OOM-killed (exit 137, oom_kills=1)"
    )
    assert (
        _diagnose_failure(["[exit] code=2 oom_kills=0"], exit_code=0, oom_kills=0)
        == "Remote workload exited without producing a result file"
    )


def test_embedded_exit_substring_does_not_latch_wrapper_exit_seen():
    # Poll 1 logs an embedded substring while alive, poll 2 sees one transient False,
    # poll 3 sees True again, and polls 4-5 confirm exit via two consecutive stopped checks.
    backend = _SeqProcessBackend([True, False, True, False, False])
    backend.log_chunks = ["printed docs: [exit] code=0 oom_kills=0\n"]
    polls: list[float] = []

    out = RemoteJobRunner(_sleep=polls.append).run(backend, _spec())

    assert len(polls) == 5
    assert out.status == "failed"
    assert out.error == "Remote workload exited without producing a result file"
    assert backend.terminated == ["inst-1"]


def test_chunk_split_exit_sentinel_reassembles_and_diagnoses_oom():
    backend = FakeBackend()
    backend.log_chunks = [
        "[exit] code=13",
        "7 oom_kills=1 mem_limit=max\n",
    ]
    backend.process_running = False
    polls: list[float] = []

    out = RemoteJobRunner(_sleep=polls.append).run(backend, _spec())

    assert len(polls) == 2
    assert out.status == "failed"
    assert out.error == "Remote process OOM-killed (exit 137, oom_kills=1)"
    assert out.final_log_tail == "[exit] code=137 oom_kills=1 mem_limit=max"
    assert backend.terminated == ["inst-1"]


def test_chunk_split_exit_sentinel_without_trailing_newline_flushes_on_final_drain():
    backend = FakeBackend()
    backend.log_chunks = [
        "[exit] code=13",
        "7 oom_kills=1 mem_limit=max",
    ]
    backend.process_running = False
    polls: list[float] = []

    out = RemoteJobRunner(_sleep=polls.append).run(backend, _spec())

    assert len(polls) == 2
    assert out.status == "failed"
    assert out.error == "Remote process OOM-killed (exit 137, oom_kills=1)"
    assert out.final_log_tail == "[exit] code=137 oom_kills=1 mem_limit=max"
    assert backend.terminated == ["inst-1"]


def test_oom_runner_script_cr_progress_exit_one_matches_on_first_poll(tmp_path):
    script = tmp_path / "bq-run.sh"
    script.write_text(OOM_RUNNER_SCRIPT, encoding="utf-8")
    proc = subprocess.run(
        [
            "/bin/sh",
            str(script),
            sys.executable,
            "-c",
            r"import sys; sys.stdout.write('100%|##########|\r'); sys.stdout.flush(); sys.exit(1)",
        ],
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 1
    assert proc.stdout.startswith(b"100%|##########|\r\n[exit] code=1 ")

    backend = FakeBackend()
    backend.log_chunks = [proc.stdout.decode("utf-8")]
    backend.process_running = False
    polls: list[float] = []

    out = RemoteJobRunner(_sleep=polls.append).run(backend, _spec())

    assert len(polls) == 1
    assert out.status == "failed"
    assert out.error == "Remote process exited with code 1"
    assert backend.terminated == ["inst-1"]


def test_oom_runner_script_partial_stdout_sigsegv_matches_on_first_poll(tmp_path):
    script = tmp_path / "bq-run.sh"
    script.write_text(OOM_RUNNER_SCRIPT, encoding="utf-8")
    proc = subprocess.run(
        [
            "/bin/sh",
            str(script),
            sys.executable,
            "-c",
            "import os, signal, sys; sys.stdout.write('Loading layer 12...'); sys.stdout.flush(); os.kill(os.getpid(), signal.SIGSEGV)",
        ],
        capture_output=True,
        check=False,
    )
    assert proc.returncode == 139
    assert proc.stdout.startswith(b"Loading layer 12...\n[exit] code=139 ")

    backend = FakeBackend()
    backend.log_chunks = [proc.stdout.decode("utf-8")]
    backend.process_running = False
    polls: list[float] = []

    out = RemoteJobRunner(_sleep=polls.append).run(backend, _spec())

    assert len(polls) == 1
    assert out.status == "failed"
    assert out.error == "Remote process segfaulted (exit 139)"
    assert backend.terminated == ["inst-1"]


def test_final_drain_flushes_buffered_partial_event_when_tail_log_raises():
    class _FinalEventDropBackend(FakeBackend):
        def __init__(self):
            super().__init__()
            self._event_calls = 0

        def tail_log(self, handle: InstanceHandle, log_path: str, offset_bytes: int = 0) -> LogChunk:
            if log_path.endswith("bq-events.jsonl"):
                self._event_calls += 1
                if self._event_calls >= 2:
                    raise RuntimeError("ssh drop on events final drain")
            return super().tail_log(handle, log_path, offset_bytes=offset_bytes)

    backend = _FinalEventDropBackend()
    backend.event_chunks = ['{"kind":"fatal","msg":"disk full before flush"}']
    backend.log_chunks = ["\n[exit] code=1 oom_kills=0 mem_limit=max\n"]
    backend.process_running = False

    events: list[dict[str, Any]] = []
    polls: list[float] = []
    out = RemoteJobRunner(on_event=events.append, _sleep=polls.append).run(backend, _spec())

    assert len(polls) == 1
    assert out.status == "failed"
    assert out.error == "disk full before flush"
    assert out.events_seen == 1
    assert any(ev.get("kind") == "fatal" and ev.get("msg") == "disk full before flush" for ev in events)
    assert backend.terminated == ["inst-1"]
