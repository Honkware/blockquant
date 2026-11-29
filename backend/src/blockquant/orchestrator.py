"""Workload-agnostic RemoteJobRunner orchestrating ComputeBackend lifecycles."""
from __future__ import annotations

import io
import json
import logging
import re
import shlex
import tarfile
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from blockquant.providers.base import (
    BootstrapError,
    ComputeBackend,
    ComputeSpec,
    InstanceHandle,
    PreemptedRun,
)

log = logging.getLogger(__name__)

DEFAULT_MAX_RUNTIME_S = 8 * 3600
DEFAULT_STALL_TIMEOUT_S = 60 * 60

_TERMINAL_SUCCESS_KINDS = frozenset({"done", "complete"})
_TERMINAL_ERROR_KINDS = frozenset({"failed", "error", "fatal"})

# Shell wrapper recording child exit status and container cgroup OOM counter.
OOM_RUNNER_SCRIPT = r"""#!/bin/sh
# Run the remote workload and record its exit status + cgroup OOM counter.
oom_count() {
    if [ -r /sys/fs/cgroup/memory.events ]; then
        awk '$1=="oom_kill"{print $2}' /sys/fs/cgroup/memory.events 2>/dev/null
    elif [ -r /sys/fs/cgroup/memory/memory.oom_control ]; then
        awk '$1=="oom_kill"{print $2}' /sys/fs/cgroup/memory/memory.oom_control 2>/dev/null
    fi
}
mem_limit() {
    for p in /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory/memory.limit_in_bytes; do
        [ -r "$p" ] && { cat "$p" 2>/dev/null; return; }
    done
}
before=$(oom_count); before=${before:-0}
"$@"
rc=$?
after=$(oom_count); after=${after:-0}
delta=$((after - before))
printf '\n[exit] code=%s oom_kills=%s mem_limit=%s\n' "$rc" "$delta" "$(mem_limit)"
exit $rc
"""


WORKLOAD_ENTRYPOINTS: dict[str, str] = {
    "quant": "blockquant.runner.cli",
    "catbench": "blockquant.runner.catbench",
}


@dataclass
class JobRunSpec:
    job_id: str
    run_id: str
    workload: str
    compute: ComputeSpec
    runner_config: dict[str, Any]
    keep_instance: bool = False
    max_runtime_s: int = DEFAULT_MAX_RUNTIME_S
    stall_timeout_s: int = DEFAULT_STALL_TIMEOUT_S
    poll_interval_s: float = 10.0
    heartbeat_interval_s: float = 60.0
    lease_renew_interval_s: float = 30.0
    ready_timeout_s: int = 600
    extra_env: dict[str, str] = field(default_factory=dict)
    entrypoint_module: str | None = None
    stage_runner: bool = True
    wrap_with_oom_runner: bool = True

    def __post_init__(self) -> None:
        if not self.entrypoint_module:
            self.entrypoint_module = WORKLOAD_ENTRYPOINTS.get(
                self.workload, "blockquant.runner.cli"
            )


@dataclass
class RunOutcome:
    status: str  # "complete" | "failed" | "cancelled" | "stalled" | "max_runtime"
    handle: InstanceHandle | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    events_seen: int = 0
    wall_time_s: float = 0.0
    estimated_cost_usd: float = 0.0
    final_log_tail: str = ""


def build_runner_bundle() -> bytes:
    """Build a deterministic in-memory .tar.gz carrying blockquant.runner and runtime dependencies."""
    pkg_dir = Path(__file__).resolve().parent
    templates_dir = pkg_dir.parents[1] / "templates"
    buf = io.BytesIO()

    def _add_file(tf: tarfile.TarFile, src: Path, arcname: str) -> None:
        data = src.read_bytes()
        info = tarfile.TarInfo(name=arcname)
        info.size = len(data)
        info.mtime = 0
        info.mode = 0o644
        tf.addfile(info, io.BytesIO(data))

    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for fname in ("__init__.py", "cards.py", "weights.py"):
            src = pkg_dir / fname
            if src.is_file():
                _add_file(tf, src, f"blockquant/{fname}")

        card_tpl = templates_dir / "card_template.md"
        if card_tpl.is_file():
            _add_file(tf, card_tpl, "blockquant/card_template.md")

        for sub in ("runner", "selfcal"):
            sub_dir = pkg_dir / sub
            if not sub_dir.is_dir():
                continue
            for f in sorted(sub_dir.rglob("*")):
                if not f.is_file():
                    continue
                if "__pycache__" in f.parts or f.suffix == ".pyc":
                    continue
                rel = f.relative_to(pkg_dir).as_posix()
                _add_file(tf, f, f"blockquant/{rel}")

    return buf.getvalue()


_EXIT_SENTINEL_RE = re.compile(r"^\[exit\]\s+code=(-?\d+)\s+oom_kills=(\d+)(?:\s|$)")


def _format_exit_failure(code: int, kills: int) -> str | None:
    if kills > 0:
        return f"Remote process OOM-killed (exit {code}, oom_kills={kills})"
    if code == 139:
        return "Remote process segfaulted (exit 139)"
    if code != 0:
        return f"Remote process exited with code {code}"
    return None


def _diagnose_failure(
    log_lines: list[str],
    *,
    exit_code: int | None = None,
    oom_kills: int = 0,
) -> str:
    """Extract a concise failure reason from the tail of the remote log."""
    if exit_code is not None:
        msg = _format_exit_failure(exit_code, oom_kills)
        if msg:
            return msg
    else:
        for line in reversed(log_lines):
            m = _EXIT_SENTINEL_RE.search(line)
            if m:
                msg = _format_exit_failure(int(m.group(1)), int(m.group(2)))
                if msg:
                    return msg
                break
    text = "\n".join(log_lines)
    if "cuda out of memory" in text.lower() or "outofmemoryerror" in text.lower():
        return "CUDA out of memory during remote run"
    for line in reversed(log_lines):
        s = line.strip()
        if s.startswith(("[fatal]", "[joberror]")):
            return s
    for line in reversed(log_lines):
        s = line.strip()
        if re.match(r"^[A-Za-z_][A-Za-z0-9_.]*(?:Error|Exception):", s):
            return s
    return "Remote workload exited without producing a result file"


class RemoteJobRunner:
    """Lifecycle orchestrator executing blockquant.runner workloads on any ComputeBackend."""

    def __init__(
        self,
        *,
        backend: ComputeBackend | None = None,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        on_handle: Callable[[InstanceHandle], None] | None = None,
        on_lease_renew: Callable[[], None] | None = None,
        cancel_event: threading.Event | None = None,
        is_cancelled: Callable[[], bool] | None = None,
        _now: Callable[[], float] = time.monotonic,
        _wall: Callable[[], float] = time.time,
        _sleep: Callable[[float], None] | None = None,
    ) -> None:
        self._backend = backend
        self._on_event = on_event
        self._on_handle = on_handle
        self._on_lease_renew = on_lease_renew
        self._cancel_event = cancel_event
        self._is_cancelled_cb = is_cancelled
        self._now = _now
        self._wall = _wall
        self._custom_sleep = _sleep

    def _cancelled(self) -> bool:
        if self._cancel_event is not None and self._cancel_event.is_set():
            return True
        if self._is_cancelled_cb is not None and self._is_cancelled_cb():
            return True
        return False

    def _wait(self, seconds: float) -> None:
        if seconds <= 0:
            return
        if self._custom_sleep is not None:
            self._custom_sleep(seconds)
        elif self._cancel_event is not None:
            self._cancel_event.wait(seconds)
        else:
            time.sleep(seconds)

    def _emit(self, event: dict[str, Any]) -> None:
        if self._on_event is not None:
            try:
                self._on_event(event)
            except Exception:
                log.exception("on_event callback failed")

    def _lifecycle_event(self, stage: str, msg: str = "", **extra: Any) -> dict[str, Any]:
        ev = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self._wall())),
            "kind": "lifecycle",
            "stage": stage,
            "msg": msg,
        }
        ev.update(extra)
        return ev

    def run(
        self,
        backend: ComputeBackend | None = None,
        spec: JobRunSpec | ComputeSpec | None = None,
        *,
        job_config: dict[str, Any] | None = None,
        poll_interval_s: float | None = None,
        heartbeat_interval_s: float | None = None,
    ) -> RunOutcome:
        resolved_backend = backend if backend is not None else self._backend
        if resolved_backend is None:
            raise TypeError("backend must be provided to RemoteJobRunner.__init__ or run()")
        if spec is None:
            raise TypeError("spec is required")
        if isinstance(spec, ComputeSpec):
            cfg = dict(job_config or {})
            workload = str(cfg.get("kind") or cfg.get("workload") or "quant")
            spec = JobRunSpec(
                job_id=spec.job_id,
                run_id=spec.run_id,
                workload=workload,
                compute=spec,
                runner_config=cfg,
                poll_interval_s=poll_interval_s if poll_interval_s is not None else 10.0,
                heartbeat_interval_s=heartbeat_interval_s if heartbeat_interval_s is not None else 60.0,
            )
        elif poll_interval_s is not None or heartbeat_interval_s is not None:
            updates: dict[str, Any] = {}
            if poll_interval_s is not None:
                updates["poll_interval_s"] = poll_interval_s
            if heartbeat_interval_s is not None:
                updates["heartbeat_interval_s"] = heartbeat_interval_s
            spec = replace(spec, **updates)
        backend = resolved_backend

        if self._cancelled():
            self._emit(self._lifecycle_event("cancelled", "Cancelled before provisioning"))
            return RunOutcome(status="cancelled")

        handle: InstanceHandle | None = None
        t_provisioned = self._now()
        events_seen = 0
        recent_logs: deque[str] = deque(maxlen=300)

        try:
            self._emit(self._lifecycle_event("provisioning", f"Provisioning on {backend.name}"))
            handle = backend.provision(spec.compute)
            t_provisioned = self._now()
            if self._on_handle is not None:
                self._on_handle(handle)

            if self._cancelled():
                self._emit(self._lifecycle_event("cancelled", "Cancelled after provisioning"))
                return RunOutcome(status="cancelled", handle=handle)

            handle = backend.wait_ready(handle, timeout_s=spec.ready_timeout_s)
            if self._on_handle is not None:
                self._on_handle(handle)

            if self._cancelled():
                self._emit(self._lifecycle_event("cancelled", "Cancelled before bootstrap"))
                return RunOutcome(status="cancelled", handle=handle)

            self._emit(self._lifecycle_event("bootstrapping", f"Bootstrapping {handle.instance_id}"))
            if not backend.bootstrap(handle):
                raise BootstrapError(f"Bootstrap failed on {backend.name}:{handle.instance_id}")

            if self._on_lease_renew is not None:
                self._on_lease_renew()

            if self._cancelled():
                self._emit(self._lifecycle_event("cancelled", "Cancelled before launch"))
                return RunOutcome(status="cancelled", handle=handle)

            work_root = backend.work_root(handle).rstrip("/") or "/quant"
            config_path = f"{work_root}/bq-config.json"
            result_path = f"{work_root}/bq-result.json"
            events_path = f"{work_root}/bq-events.jsonl"
            log_path = f"{work_root}/bq.log"
            pid_path = f"{work_root}/bq-runner.pid"
            wrapper_path = f"{work_root}/bq-run.sh"
            bundle_dir = f"{work_root}/bq-pkg"
            bundle_tar = f"{work_root}/bq-bundle.tar.gz"

            backend.exec(
                handle,
                f"mkdir -p {shlex.quote(work_root)} && "
                f"rm -f {shlex.quote(result_path)} {shlex.quote(events_path)} "
                f"{shlex.quote(log_path)} {shlex.quote(pid_path)}",
                timeout_s=60,
            )

            if spec.stage_runner:
                bundle_bytes = build_runner_bundle()
                backend.upload_bytes(handle, bundle_bytes, bundle_tar, mode=0o600)
                ex = backend.exec(
                    handle,
                    f"rm -rf {shlex.quote(bundle_dir)} && mkdir -p {shlex.quote(bundle_dir)} && "
                    f"tar -xzf {shlex.quote(bundle_tar)} -C {shlex.quote(bundle_dir)} && "
                    f"rm -f {shlex.quote(bundle_tar)}",
                    timeout_s=120,
                )
                if ex.code != 0:
                    raise BootstrapError(f"Failed to stage runner bundle: {ex.stderr[:240]}")
                pythonpath = f"{bundle_dir}:/opt/blockquant"
            else:
                pythonpath = "/opt/blockquant"

            # Keep secrets inside the 0600 JSON config only, never in spawn_detached env or argv.
            # CatBench executes untrusted model-written Python, so never inject RunPod API keys into it.
            payload_cfg = dict(spec.runner_config)
            payload_cfg.setdefault("job_id", spec.job_id)
            if backend.name == "runpod" and not spec.keep_instance and spec.workload != "catbench":
                payload_cfg.setdefault("pod_id", handle.instance_id)
                if getattr(backend, "api_key", None):
                    payload_cfg.setdefault("runpod_api_key", backend.api_key)
            else:
                payload_cfg.pop("pod_id", None)
                payload_cfg.pop("runpod_api_key", None)
                payload_cfg.pop("backstop_seconds", None)
            if spec.keep_instance:
                payload_cfg["keep_pod"] = True

            backend.upload_bytes(
                handle,
                json.dumps(payload_cfg).encode("utf-8"),
                config_path,
                mode=0o600,
            )

            remote_py = str(handle.metadata.get("remote_python") or "python")
            entry_mod = spec.entrypoint_module or WORKLOAD_ENTRYPOINTS.get(
                spec.workload, "blockquant.runner.cli"
            )
            inner_cmd = f"{shlex.quote(remote_py)} -X faulthandler -m {shlex.quote(entry_mod)}"
            if spec.wrap_with_oom_runner:
                backend.upload_bytes(
                    handle,
                    OOM_RUNNER_SCRIPT.encode("utf-8"),
                    wrapper_path,
                    mode=0o700,
                )
                launch_cmd = f"sh {shlex.quote(wrapper_path)} {inner_cmd}"
            else:
                launch_cmd = inner_cmd

            run_env = {
                "BQ_WORK_ROOT": work_root,
                "BQ_CONFIG_PATH": config_path,
                "BQ_RESULT_PATH": result_path,
                "BQ_EVENTS_PATH": events_path,
                "BQ_PROVIDER": backend.name,
                "PYTHONPATH": pythonpath,
                "PYTHONUNBUFFERED": "1",
            }
            for k, v in spec.extra_env.items():
                run_env[str(k)] = str(v)
            if spec.workload == "catbench":
                run_env.pop("RUNPOD_API_KEY", None)

            pid = backend.spawn_detached(
                handle,
                launch_cmd,
                log_path,
                pid_path,
                env=run_env,
            )
            self._emit(
                self._lifecycle_event(
                    "running",
                    f"Launched {spec.workload} on {handle.instance_id}",
                    instance_id=handle.instance_id,
                    pid=pid,
                )
            )

            events_offset = 0
            events_partial = ""
            log_offset = 0
            log_partial = ""
            t_start = self._now()
            last_activity = t_start
            last_heartbeat = t_start
            last_lease = t_start
            terminal_success_seen = False
            terminal_error_msg: str | None = None
            wrapper_exit_seen = False
            wrapper_exit_code: int | None = None
            wrapper_oom_kills = 0
            consecutive_stopped = 0

            def _record_terminal(evt: dict[str, Any]) -> None:
                nonlocal terminal_success_seen, terminal_error_msg
                kind = evt.get("kind")
                stage = evt.get("stage")
                if kind in _TERMINAL_ERROR_KINDS or stage == "fatal":
                    terminal_error_msg = str(evt.get("msg") or "Remote runner reported fatal error")
                elif kind in _TERMINAL_SUCCESS_KINDS or stage == "done":
                    terminal_success_seen = True

            def _drain_events(*, flush_partial: bool = False) -> None:
                nonlocal events_offset, events_partial, events_seen, last_activity
                try:
                    chunk = backend.tail_log(handle, events_path, offset_bytes=events_offset)
                except Exception:
                    chunk = None
                text = ""
                if chunk is not None:
                    if chunk.next_offset > events_offset or chunk.text:
                        events_offset = chunk.next_offset
                        last_activity = self._now()
                    text = chunk.text
                buf = events_partial + text
                if buf:
                    # Split strictly on LF so RFC-8259 JSON strings containing U+2028/U+2029 stay intact.
                    parts = buf.split("\n")
                    lines = parts[:-1]
                    events_partial = parts[-1]
                    for line in lines:
                        s = line.rstrip("\r").strip()
                        if not s:
                            continue
                        try:
                            evt = json.loads(s)
                            if not isinstance(evt, dict):
                                evt = {"ts": self._wall(), "kind": "log", "stage": "runner", "msg": s}
                        except json.JSONDecodeError:
                            evt = {"ts": self._wall(), "kind": "log", "stage": "runner", "msg": s}
                        events_seen += 1
                        self._emit(evt)
                        _record_terminal(evt)
                if flush_partial and events_partial.strip():
                    s = events_partial.rstrip("\r").strip()
                    events_partial = ""
                    try:
                        evt = json.loads(s)
                        if isinstance(evt, dict):
                            events_seen += 1
                            self._emit(evt)
                            _record_terminal(evt)
                    except json.JSONDecodeError:
                        pass

            def _process_raw_log_line(raw_line: str) -> None:
                nonlocal terminal_success_seen
                nonlocal wrapper_exit_seen, wrapper_exit_code, wrapper_oom_kills
                line = raw_line.rstrip("\r")
                recent_logs.append(line)
                if "[done]" in line:
                    terminal_success_seen = True
                m = _EXIT_SENTINEL_RE.search(line)
                if m:
                    wrapper_exit_seen = True
                    wrapper_exit_code = int(m.group(1))
                    wrapper_oom_kills = int(m.group(2))

            def _drain_raw_log(*, flush_partial: bool = False) -> None:
                nonlocal log_offset, log_partial, last_activity
                try:
                    chunk = backend.tail_log(handle, log_path, offset_bytes=log_offset)
                except Exception:
                    chunk = None
                text = ""
                if chunk is not None:
                    if chunk.next_offset > log_offset or chunk.text:
                        log_offset = chunk.next_offset
                        last_activity = self._now()
                    text = chunk.text
                buf = log_partial + text
                if buf:
                    parts = buf.split("\n")
                    for raw_line in parts[:-1]:
                        _process_raw_log_line(raw_line)
                    log_partial = parts[-1]
                if flush_partial and log_partial:
                    tail = log_partial
                    log_partial = ""
                    if tail.rstrip("\r"):
                        _process_raw_log_line(tail)

            def _process_alive() -> bool:
                if pid is not None:
                    check_cmd = f"kill -0 {int(pid)} 2>/dev/null && echo running || echo done"
                else:
                    check_cmd = (
                        f"p=$(cat {shlex.quote(pid_path)} 2>/dev/null); "
                        '[ -n "$p" ] && kill -0 "$p" 2>/dev/null && echo running || echo done'
                    )
                try:
                    res = backend.exec(handle, check_cmd, timeout_s=30)
                    return "running" in res.stdout
                except Exception:
                    # Treat transient exec errors as still running to tolerate transport blips.
                    return True

            while True:
                self._wait(spec.poll_interval_s)
                now = self._now()

                if self._cancelled():
                    self._emit(self._lifecycle_event("cancelled", "Run cancelled by caller"))
                    return self._finalize_outcome(
                        "cancelled", handle, t_provisioned, events_seen, recent_logs
                    )

                _drain_events()
                _drain_raw_log()

                if self._on_lease_renew is not None and (now - last_lease) >= spec.lease_renew_interval_s:
                    self._on_lease_renew()
                    last_lease = now

                if (now - last_heartbeat) >= spec.heartbeat_interval_s:
                    try:
                        backend.heartbeat(handle)
                    except Exception:
                        log.debug("heartbeat failed for %s", handle.instance_id, exc_info=True)
                    last_heartbeat = now

                if not backend.is_alive(handle):
                    if self._cancelled():
                        self._emit(self._lifecycle_event("cancelled", "Run cancelled by caller"))
                        return self._finalize_outcome(
                            "cancelled", handle, t_provisioned, events_seen, recent_logs
                        )
                    if terminal_success_seen or terminal_error_msg is not None:
                        break
                    self._emit(
                        self._lifecycle_event(
                            "preempted",
                            f"Instance {handle.instance_id} terminated before completion",
                            instance_id=handle.instance_id,
                            last_offset=events_offset,
                        )
                    )
                    raise PreemptedRun(
                        f"Instance {handle.instance_id} terminated before completion",
                        handle=handle,
                        last_offset=events_offset,
                    )

                if terminal_success_seen or terminal_error_msg is not None:
                    break

                if _process_alive():
                    consecutive_stopped = 0
                else:
                    consecutive_stopped += 1
                    if wrapper_exit_seen or consecutive_stopped >= 2:
                        break

                if (now - t_start) > spec.max_runtime_s:
                    self._emit(self._lifecycle_event("max_runtime", "Run exceeded max runtime"))
                    return self._finalize_outcome(
                        "max_runtime",
                        handle,
                        t_provisioned,
                        events_seen,
                        recent_logs,
                        error=f"Exceeded max runtime of {spec.max_runtime_s}s",
                    )

                if (now - last_activity) > spec.stall_timeout_s:
                    self._emit(self._lifecycle_event("stalled", "Run stalled with no output"))
                    return self._finalize_outcome(
                        "stalled",
                        handle,
                        t_provisioned,
                        events_seen,
                        recent_logs,
                        error=f"Stalled for more than {spec.stall_timeout_s}s",
                    )

            # Final drain and result fetch.
            alive_at_end = backend.is_alive(handle)
            if alive_at_end:
                _drain_events(flush_partial=True)
                _drain_raw_log(flush_partial=True)

            result_obj: dict[str, Any] | None = None
            if alive_at_end:
                try:
                    raw_result = backend.download_bytes(handle, result_path)
                    parsed = json.loads(raw_result.decode("utf-8"))
                    if isinstance(parsed, dict):
                        result_obj = parsed
                except FileNotFoundError:
                    result_obj = None
                except Exception as exc:
                    log.warning("Could not read result file %s: %s", result_path, exc)

            if result_obj is not None:
                st = str(result_obj.get("status") or "").lower()
                if st in ("complete", "ok", "success"):
                    return self._finalize_outcome(
                        "complete",
                        handle,
                        t_provisioned,
                        events_seen,
                        recent_logs,
                        result=result_obj,
                    )
                return self._finalize_outcome(
                    "failed",
                    handle,
                    t_provisioned,
                    events_seen,
                    recent_logs,
                    result=result_obj,
                    error=str(result_obj.get("error") or "Remote run reported failure"),
                )

            if not alive_at_end:
                if self._cancelled():
                    self._emit(self._lifecycle_event("cancelled", "Run cancelled by caller"))
                    return self._finalize_outcome(
                        "cancelled", handle, t_provisioned, events_seen, recent_logs
                    )
                if terminal_error_msg is not None:
                    return self._finalize_outcome(
                        "failed",
                        handle,
                        t_provisioned,
                        events_seen,
                        recent_logs,
                        error=terminal_error_msg,
                    )
                if terminal_success_seen:
                    return self._finalize_outcome(
                        "complete",
                        handle,
                        t_provisioned,
                        events_seen,
                        recent_logs,
                    )
                self._emit(
                    self._lifecycle_event(
                        "preempted",
                        f"Instance {handle.instance_id} terminated without result file",
                        instance_id=handle.instance_id,
                        last_offset=events_offset,
                    )
                )
                raise PreemptedRun(
                    f"Instance {handle.instance_id} terminated without result file",
                    handle=handle,
                    last_offset=events_offset,
                )

            if self._cancelled():
                self._emit(self._lifecycle_event("cancelled", "Run cancelled by caller"))
                return self._finalize_outcome(
                    "cancelled", handle, t_provisioned, events_seen, recent_logs
                )

            return self._finalize_outcome(
                "failed",
                handle,
                t_provisioned,
                events_seen,
                recent_logs,
                error=terminal_error_msg
                or _diagnose_failure(
                    list(recent_logs),
                    exit_code=wrapper_exit_code,
                    oom_kills=wrapper_oom_kills,
                ),
            )
        except PreemptedRun as exc:
            if self._cancelled():
                self._emit(self._lifecycle_event("cancelled", "Run cancelled by caller"))
                return self._finalize_outcome(
                    "cancelled", handle, t_provisioned, events_seen, recent_logs
                )
            if handle is not None and exc.handle is None:
                exc.handle = handle
            raise
        except Exception:
            if self._cancelled():
                self._emit(self._lifecycle_event("cancelled", "Run cancelled by caller"))
                return self._finalize_outcome(
                    "cancelled", handle, t_provisioned, events_seen, recent_logs
                )
            raise
        finally:
            if handle is not None:
                wall_s = max(0.0, self._now() - t_provisioned)
                cost_usd = round((wall_s / 3600.0) * float(handle.cost_per_hour or 0.0), 4)
                if not spec.keep_instance:
                    try:
                        backend.terminate(handle)
                    except Exception:
                        log.exception("Failed to terminate instance %s", handle.instance_id)
                    self._emit(
                        self._lifecycle_event(
                            "terminated",
                            f"Terminated {handle.instance_id}",
                            instance_id=handle.instance_id,
                            cost_usd=cost_usd,
                        )
                    )
                else:
                    self._emit(
                        self._lifecycle_event(
                            "kept",
                            f"Kept instance {handle.instance_id}",
                            instance_id=handle.instance_id,
                            cost_usd=cost_usd,
                        )
                    )

    def _finalize_outcome(
        self,
        status: str,
        handle: InstanceHandle | None,
        t_provisioned: float,
        events_seen: int,
        recent_logs: deque[str],
        *,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> RunOutcome:
        wall_s = max(0.0, self._now() - t_provisioned)
        rate = float(handle.cost_per_hour or 0.0) if handle is not None else 0.0
        cost = round((wall_s / 3600.0) * rate, 4)
        return RunOutcome(
            status=status,
            handle=handle,
            result=result,
            error=error,
            events_seen=events_seen,
            wall_time_s=round(wall_s, 2),
            estimated_cost_usd=cost,
            final_log_tail="\n".join(recent_logs),
        )
