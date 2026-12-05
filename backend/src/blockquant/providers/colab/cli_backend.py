"""Colab backend driven through Google's `colab` CLI (google-colab-cli).

Same runtime contract as ColabBackend (hardware gates, uv bootstrap, detached
runner, log tailing), but every call to Colab goes through the CLI binary, so
the CLI owns sign-in and token refresh and there is no OAuth client or account
pool to enroll. One CLI sign-in is one account.

The CLI is run as a subprocess rather than imported: it pins its own
jupyter-kernel-client and pydantic, and keeps its token in a keyring that is
easier to reason about from a separate tool venv.
"""
from __future__ import annotations

import base64
import contextlib
import json
import os
import re
import shlex
import subprocess
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from pathlib import Path

from blockquant.providers.base import (
    BackendError,
    BackendTimeoutError,
    CapacityError,
    ComputeSpec,
    InstanceHandle,
    PreemptedRun,
    QuotaExhaustedError,
    QuotaStatus,
)
from blockquant.providers.colab.backend import ACCELERATOR_VRAM_GB, ColabBackend

_SENTINEL = "__BQ_CLI_RESULT_5e2c__:"
_SESSION_LINE_RE = re.compile(r"^\[(?P<name>[^\]]*)\] (?P<endpoint>\S+) \| Hardware: (?P<hw>[^|]+?)\s*(?:\||$)")
_LOST_MARKERS = ("appears to be lost", "not found")
_QUOTA_MARKERS = ("quota", "compute units", "insufficient", "too many sessions", "exceeded")
_CAPACITY_MARKERS = ("unavailable", "not available", "no backend", "capacity", "resource_exhausted")

# Runs inside the Colab kernel. Prints exactly one sentinel line so CLI chatter,
# warnings and the kernel's own prelude never get mixed into the result.
_WRAPPER = """\
import base64 as _b, json as _j, os as _o, subprocess as _s
_env = dict(_o.environ)
_ef = {env_file!r}
if _ef:
    try:
        with open(_ef) as _f:
            _env.update(_j.load(_f))
    finally:
        try:
            _o.remove(_ef)
        except OSError:
            pass
try:
    _p = _s.run(["/bin/bash", "-c", {cmd!r}], capture_output=True, env=_env, timeout={timeout})
    _r = {{"o": _b.b64encode(_p.stdout).decode(), "e": _b.b64encode(_p.stderr).decode(), "c": _p.returncode}}
except _s.TimeoutExpired as _x:
    _r = {{"o": _b.b64encode(_x.stdout or b"").decode(), "e": _b.b64encode(_x.stderr or b"").decode(), "c": None}}
print({sentinel!r} + _b.b64encode(_j.dumps(_r).encode()).decode(), flush=True)
"""


def _session_name(run_id: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (run_id or "").lower()).strip("-")[:24]
    return f"bq-{slug or uuid.uuid4().hex[:8]}"


def parse_usage(text: str) -> dict[str, float]:
    """Pull balance, hourly rate and active assignment count out of `colab usage`."""
    out: dict[str, float] = {}
    for key, pat in (
        ("balance", r"Current balance:\s*([-\d.]+)"),
        ("rate_per_hour", r"Usage rate:\s*([-\d.]+)"),
        ("active", r"Active assignments:\s*(\d+)"),
    ):
        m = re.search(pat, text or "")
        if m:
            out[key] = float(m.group(1))
    return out


def parse_sessions(text: str) -> list[dict[str, str]]:
    """`colab sessions` lines -> [{name, endpoint, hw}]; name is "?" for orphans."""
    rows = []
    for line in (text or "").splitlines():
        m = _SESSION_LINE_RE.match(line.strip())
        if m:
            rows.append({k: v.strip() for k, v in m.groupdict().items()})
    return rows


class ColabCliBackend(ColabBackend):
    """ColabBackend whose transport is the `colab` CLI instead of ColabClient."""

    ACCOUNT_ID = "colab-cli"
    ENV_DIR = "/content/.bq-env"

    def __init__(
        self,
        *,
        colab_bin: str | None = None,
        auth: str | None = None,
        oauth_config: str | None = None,
        max_sessions: int | None = None,
        min_balance: float | None = None,
        high_mem: bool | None = None,
        new_timeout_s: float = 600.0,
        usage_ttl_s: float = 60.0,
        _run: Callable[..., subprocess.CompletedProcess] = subprocess.run,
        _sleep: Callable[[float], None] = time.sleep,
        _now: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(pool=None, _sleep=_sleep, _now=_now)  # type: ignore[arg-type]
        env = os.environ
        self._bin = colab_bin or env.get("BLOCKQUANT_COLAB_CLI_BIN") or "colab"
        self._auth = (auth or env.get("BLOCKQUANT_COLAB_CLI_AUTH") or "").strip()
        self._oauth_config = (oauth_config or env.get("BLOCKQUANT_COLAB_CLI_OAUTH_CONFIG") or "").strip()
        self._max_sessions = int(max_sessions if max_sessions is not None else env.get("BLOCKQUANT_COLAB_CLI_MAX_SESSIONS") or 1)
        self._min_balance = float(min_balance if min_balance is not None else env.get("BLOCKQUANT_COLAB_CLI_MIN_BALANCE") or 1.0)
        if high_mem is None:
            high_mem = env.get("BLOCKQUANT_COLAB_CLI_HIGH_MEM", "").strip().lower() in ("1", "true", "yes")
        self._high_mem = bool(high_mem)
        self._new_timeout_s = float(new_timeout_s)
        self._usage_ttl_s = float(usage_ttl_s)
        self._run = _run
        self._usage_cache: tuple[float, QuotaStatus] | None = None
        self._provision_lock = threading.Lock()

    # -- CLI plumbing ---------------------------------------------------

    def _cli(self, *args: str, timeout_s: float = 120.0, stdin: str | None = None) -> subprocess.CompletedProcess:
        argv = [self._bin]
        if self._auth:
            argv += ["--auth", self._auth]
        if self._oauth_config:
            argv += ["-c", self._oauth_config]
        argv += list(args)
        try:
            return self._run(
                argv,
                input=stdin,
                stdin=None if stdin is not None else subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired as exc:
            raise BackendTimeoutError(f"`colab {args[0]}` timed out after {timeout_s:.0f}s") from exc
        except FileNotFoundError as exc:
            raise BackendError(f"Colab CLI not found at {self._bin!r}; install google-colab-cli") from exc

    @staticmethod
    def _output(res: subprocess.CompletedProcess) -> str:
        return f"{res.stdout or ''}\n{res.stderr or ''}".strip()

    def _sessions(self) -> list[dict[str, str]]:
        res = self._cli("sessions", timeout_s=60)
        if res.returncode != 0:
            raise BackendError(f"`colab sessions` failed: {self._output(res)[-300:]}")
        return parse_sessions(res.stdout)

    def _session(self, handle: InstanceHandle) -> str:
        return str((handle.metadata or {}).get("session") or handle.instance_id)

    # -- quota ----------------------------------------------------------

    def refresh_pool_quotas(self) -> None:
        self._usage_cache = None

    def quota_status(self) -> QuotaStatus:
        cached = self._usage_cache
        if cached is not None and self._now() - cached[0] < self._usage_ttl_s:
            return cached[1]

        def _status(available: bool, reason: str = "", **usage: float) -> QuotaStatus:
            details: dict = {"transport": "cli", "max_sessions": self._max_sessions}
            if reason:
                details["reason"] = reason
            details.update(usage)
            return QuotaStatus(
                provider=self.name,
                available=available,
                unit="cu",
                balance=usage.get("balance"),
                rate_per_hour=usage.get("rate_per_hour"),
                details=details,
            )

        try:
            res = self._cli("usage", timeout_s=60)
        except BackendError as exc:
            qs = _status(False, str(exc))
        else:
            usage = parse_usage(res.stdout)
            if res.returncode != 0 or "balance" not in usage:
                qs = _status(False, "Colab CLI is not signed in or `colab usage` failed: " + self._output(res)[-200:])
            elif usage["balance"] < self._min_balance:
                qs = _status(False, f"Colab balance {usage['balance']:.2f} CU below {self._min_balance:.2f}", **usage)
            elif usage.get("active", 0) >= self._max_sessions:
                qs = _status(False, f"Colab already has {int(usage['active'])} active runtime(s)", **usage)
            else:
                qs = _status(True, **usage)
        self._usage_cache = (self._now(), qs)
        return qs

    def cooldown_account(self, account_id: str, duration_s: float, *, reason: str = "") -> None:
        # One CLI sign-in is the whole pool; parking it would only fail the resume.
        self._usage_cache = None

    # -- lifecycle ------------------------------------------------------

    def provision(self, spec: ComputeSpec) -> InstanceHandle:
        accel = self._resolve_accelerator(spec)
        name = _session_name(spec.run_id)
        args = ["new", "-s", name, "--gpu", accel]
        if self._high_mem:
            args.append("--high-mem")

        with self._provision_lock:
            self._usage_cache = None
            try:
                before = {s["endpoint"] for s in self._sessions()}
            except BackendError:
                before = None
            try:
                res = self._cli(*args, timeout_s=self._new_timeout_s)
            except BackendTimeoutError:
                self._reap_orphans(before, name)
                raise
            if res.returncode != 0:
                self._reap_orphans(before, name)
                text = self._output(res)
                low = text.lower()
                if any(m in low for m in _QUOTA_MARKERS):
                    raise QuotaExhaustedError(f"Colab refused a {accel} runtime: {text[-300:]}")
                if any(m in low for m in _CAPACITY_MARKERS):
                    raise CapacityError(f"No Colab {accel} capacity: {text[-300:]}")
                raise BackendError(f"`colab new` failed: {text[-300:]}")

            row = next((s for s in self._sessions() if s["name"] == name), None)
            if row is None:
                raise BackendError(f"`colab new` reported success but session {name!r} is not listed")

        params_b = spec.metadata.get("params_b")
        size_gb = spec.metadata.get("size_gb")
        return InstanceHandle(
            backend=self.name,
            instance_id=name,
            gpu_type=row["hw"] or accel,
            gpu_count=1,
            vram_gb=ACCELERATOR_VRAM_GB.get(row["hw"].upper(), 0),
            cost_per_hour=0.0,
            account_id=self.ACCOUNT_ID,
            metadata={
                "session": name,
                "endpoint": row["endpoint"],
                "transport": "cli",
                "requested_accelerator": accel,
                "cloud_type": "COLAB",
                "job_id": spec.job_id,
                "run_id": spec.run_id,
                "min_vram_gb": int(spec.min_vram_gb or 0),
                "min_disk_gb": int(spec.min_disk_gb or 0),
                "min_ram_gb": int(spec.min_ram_gb or 0),
                "params_b": params_b,
                "size_gb": size_gb,
            },
        )

    def _reap_orphans(self, before: set[str] | None, name: str) -> None:
        """Unassign whatever a failed `colab new` left behind.

        A client-side timeout can still end with Colab allocating the VM and
        billing it, without the CLI ever recording the session locally.
        Anything that appeared since `before` with no local name, or under the
        name we asked for, is ours.
        """
        try:
            rows = self._sessions() if before is not None else []
        except BackendError:
            rows = []
        if not rows:
            rows = [{"name": name, "endpoint": ""}]
            before = set()
        for row in rows:
            if row["endpoint"] in before or row["name"] not in ("?", name):
                continue
            try:
                self._cli("stop", "-s", row["endpoint"] if row["name"] == "?" else name, timeout_s=120)
            except BackendError:
                pass

    def wait_ready(self, handle: InstanceHandle, timeout_s: int = 600) -> InstanceHandle:
        deadline = self._now() + max(1.0, float(timeout_s))
        delay = 2.0
        try:
            while True:
                try:
                    if self.exec(handle, "true", timeout_s=60).code == 0:
                        break
                except PreemptedRun:
                    raise
                except BackendError:
                    pass
                if self._now() >= deadline:
                    raise BackendTimeoutError(f"Colab session {handle.instance_id} not ready after {timeout_s}s")
                self._sleep(min(delay, max(0.05, deadline - self._now())))
                delay = min(delay * 1.5, 15.0)
            self._probe_hardware_gates(handle)
            return handle
        except BaseException:
            # Release the runtime, but never let cleanup mask why we got here.
            with contextlib.suppress(BackendError, OSError):
                self.terminate(handle)
            raise

    def _exec_bytes(
        self,
        handle: InstanceHandle,
        cmd: str,
        *,
        timeout_s: int = 300,
        env: dict[str, str] | None = None,
    ) -> tuple[bytes, bytes, int]:
        name = self._session(handle)
        with self._lock_for(handle.instance_id):
            env_file = ""
            if env:
                # Values go up as a file, not inline: the CLI logs executed code
                # to its history, and argv is visible in ps.
                env_file = f"{self.ENV_DIR}/{uuid.uuid4().hex}.json"
                self._put(name, json.dumps({str(k): str(v) for k, v in env.items()}).encode(), env_file)
            code = _WRAPPER.format(env_file=env_file, cmd=cmd, timeout=int(timeout_s), sentinel=_SENTINEL)
            res = self._cli(
                "exec", "-s", name, "--timeout", str(int(timeout_s) + 60),
                stdin=code,
                timeout_s=float(timeout_s) + 180.0,
            )

        for line in reversed((res.stdout or "").splitlines()):
            if line.startswith(_SENTINEL):
                payload = json.loads(base64.b64decode(line[len(_SENTINEL):]))
                if payload["c"] is None:
                    raise BackendTimeoutError(f"Command timed out after {timeout_s}s on {name}")
                return base64.b64decode(payload["o"]), base64.b64decode(payload["e"]), int(payload["c"])

        text = self._output(res)
        if any(m in text.lower() for m in _LOST_MARKERS):
            with self._term_lock:
                self._dead_ids.add(handle.instance_id)
            raise PreemptedRun(f"Colab session {name} is gone: {text[-200:]}", handle=handle)
        raise BackendError(f"`colab exec` on {name} returned no result (exit {res.returncode}): {text[-300:]}")

    def _put(self, name: str, data: bytes, remote_path: str) -> None:
        mkdir = _WRAPPER.format(
            env_file="", cmd=f"mkdir -p {shlex.quote(os.path.dirname(remote_path) or '.')}", timeout=60, sentinel=_SENTINEL
        )
        self._cli("exec", "-s", name, "--timeout", "120", stdin=mkdir, timeout_s=240)
        fd, tmp = tempfile.mkstemp(prefix="bq-up-")
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            res = self._cli("upload", "-s", name, tmp, remote_path, timeout_s=600)
        finally:
            Path(tmp).unlink(missing_ok=True)
        if res.returncode != 0:
            raise BackendError(f"`colab upload` to {remote_path} failed: {self._output(res)[-300:]}")

    def upload_bytes(self, handle: InstanceHandle, data: bytes, remote_path: str, mode: int | None = None) -> None:
        name = self._session(handle)
        with self._lock_for(handle.instance_id):
            self._put(name, data, remote_path)
        if mode is not None:
            res = self.exec(handle, f"chmod {int(mode):o} {shlex.quote(remote_path)}", timeout_s=30)
            if res.code != 0:
                raise BackendError(f"Failed to chmod {remote_path!r} on Colab: {res.stderr[:200]}")

    def download_bytes(self, handle: InstanceHandle, remote_path: str) -> bytes:
        name = self._session(handle)
        with tempfile.TemporaryDirectory(prefix="bq-down-") as td:
            local = os.path.join(td, "blob")
            with self._lock_for(handle.instance_id):
                res = self._cli("download", "-s", name, remote_path, local, timeout_s=600)
            if res.returncode != 0 or not os.path.exists(local):
                raise BackendError(f"`colab download` of {remote_path} failed: {self._output(res)[-300:]}")
            return Path(local).read_bytes()

    def is_alive(self, handle: InstanceHandle) -> bool:
        inst_id = handle.instance_id
        with self._term_lock:
            if inst_id in self._terminated_ids or inst_id in self._dead_ids:
                return False
        try:
            res = self._cli("status", "-s", self._session(handle), timeout_s=60)
        except BackendError:
            res = None
        if res is not None and res.returncode == 0:
            with self._term_lock:
                self._alive_failures.pop(inst_id, None)
            return True
        if res is not None and "not found" in self._output(res).lower():
            with self._term_lock:
                self._dead_ids.add(inst_id)
            return False
        with self._term_lock:
            fails = self._alive_failures.get(inst_id, 0) + 1
            self._alive_failures[inst_id] = fails
            if fails >= 3:
                self._dead_ids.add(inst_id)
                return False
        return True

    def heartbeat(self, handle: InstanceHandle) -> None:
        # The CLI has no keep-alive call; a short kernel execution is what
        # keeps the runtime from being reclaimed as idle.
        with self._term_lock:
            if handle.instance_id in self._terminated_ids:
                return
        try:
            self.exec(handle, "true", timeout_s=30)
        except BackendError:
            # A lost session is already marked dead by _exec_bytes; is_alive reports it.
            return

    def terminate(self, handle: InstanceHandle) -> bool:
        inst_id = handle.instance_id
        with self._term_lock:
            if inst_id in self._terminated_ids:
                return True
            self._terminated_ids.add(inst_id)
            self._dead_ids.add(inst_id)
        name = self._session(handle)
        self._usage_cache = None
        try:
            res = self._cli("stop", "-s", name, timeout_s=180)
            stopped = res.returncode == 0 or "not found" in self._output(res).lower()
        except BackendError:
            stopped = False
        finally:
            # Per-session execution log the CLI keeps; it holds every tail_log chunk.
            Path(os.path.expanduser(f"~/.config/colab-cli/history/{name}.jsonl")).unlink(missing_ok=True)
            with self._term_lock:
                self._alive_failures.pop(inst_id, None)
            with self._exec_locks_guard:
                self._exec_locks.pop(inst_id, None)
        return stopped
