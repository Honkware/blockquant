"""Google Colab ComputeBackend implementation."""
from __future__ import annotations

import hashlib
import json
import posixpath
import re
import shlex
import threading
import time
from collections.abc import Callable
from typing import Any

from blockquant import runtime_pins
from blockquant.providers.base import (
    BackendCapabilities,
    BackendError,
    BackendTimeoutError,
    BootstrapError,
    CapacityError,
    ComputeBackend,
    ComputeSpec,
    ExecResult,
    InstanceHandle,
    LogChunk,
    PreemptedRun,
    QuotaExhaustedError,
    QuotaStatus,
)
from blockquant.providers.colab.client import ColabClient
from blockquant.providers.colab.pool import AccountAuthError, AccountRefreshError, ColabAccountPool

SUPPORTED_ACCELERATORS = ("L4", "A100", "H100")
L4_MAX_PARAMS_B = 14.0
ACCELERATOR_VRAM_GB = {
    "L4": 24,
    "A100": 40,
    "H100": 80,
}
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_T4_RE = re.compile(r"(?:^|[^A-Z0-9])T4(?:$|[^A-Z0-9])", re.IGNORECASE)
_L4_RE = re.compile(r"(?:^|[^A-Z0-9])L4(?:$|[^A-Z0-9])", re.IGNORECASE)
_VRAM_TOLERANCE_GIB = 1.6
_RAM_TOLERANCE_GIB = 0.5


def _trim_incomplete_utf8(raw: bytes) -> bytes:
    """Hold back an incomplete trailing UTF-8 sequence so byte-offset tailing never splits a character."""
    if not raw:
        return raw
    n = len(raw)
    tail_start = max(0, n - 4)
    idx = n - 1
    while idx >= tail_start and (raw[idx] & 0xC0) == 0x80:
        idx -= 1
    if idx < tail_start:
        return raw
    lead = raw[idx]
    if lead < 0x80:
        expected = 1
    elif (lead & 0xE0) == 0xC0:
        expected = 2
    elif (lead & 0xF0) == 0xE0:
        expected = 3
    elif (lead & 0xF8) == 0xF0:
        expected = 4
    else:
        return raw
    if n - idx < expected:
        return raw[:idx]
    return raw


def _exceeds_l4_model_cap(params_b: Any, size_gb: Any) -> bool:
    if params_b is not None:
        try:
            pb = float(params_b)
            if pb > 0:
                return pb > L4_MAX_PARAMS_B
        except (TypeError, ValueError):
            pass
    if size_gb is not None:
        try:
            if float(size_gb) > L4_MAX_PARAMS_B * 2.0:
                return True
        except (TypeError, ValueError):
            pass
    return False


def _nominal_vram_gb(gpu_name: str, vram_mib: int) -> int:
    vram_gib = vram_mib / 1024.0
    upper = gpu_name.upper()
    if _L4_RE.search(upper) and 22.0 <= vram_gib <= 24.5:
        return 24
    if ("H100" in upper or "A100" in upper) and 79.0 <= vram_gib <= 81.5:
        return 80
    if "A100" in upper and 39.0 <= vram_gib <= 41.5:
        return 40
    return max(0, int(round(vram_gib)))


def _known_assigned_vram_gb(assigned_upper: str) -> int:
    if _L4_RE.search(assigned_upper):
        return 24
    if "H100" in assigned_upper:
        return 80
    if "A100" in assigned_upper:
        return 80 if "80" in assigned_upper else 40
    return ACCELERATOR_VRAM_GB.get(assigned_upper, 0)


def _notebook_hash(job_id: str, run_id: str) -> str:
    return hashlib.sha256(f"blockquant:{job_id}:{run_id}".encode("utf-8")).hexdigest()[:32]


class ColabBackend(ComputeBackend):
    """Google Colab compute backend over OAuth pool + Colab/Jupyter proxy APIs."""

    name = "colab"
    WORK_ROOT = "/content/bq"
    VENV_DIR = "/content/.bq-venv"
    VENV_PYTHON = "/content/.bq-venv/bin/python"

    def __init__(
        self,
        pool: ColabAccountPool,
        *,
        client: ColabClient | None = None,
        cooldown_on_quota_s: float = 1800.0,
        cooldown_on_preempt_s: float = 300.0,
        lease_ttl_s: float = 600.0,
        refresh_quota_on_status: bool = True,
        _sleep: Callable[[float], None] = time.sleep,
        _now: Callable[[], float] = time.monotonic,
    ) -> None:
        self._pool = pool
        self._owns_client = client is None
        self._client = client or ColabClient(_now=_now, _sleep=_sleep)
        self._cooldown_on_quota_s = float(cooldown_on_quota_s)
        self._cooldown_on_preempt_s = float(cooldown_on_preempt_s)
        self._lease_ttl_s = float(lease_ttl_s)
        self._refresh_quota_on_status = bool(refresh_quota_on_status)
        self._sleep = _sleep
        self._now = _now

        self._exec_locks_guard = threading.Lock()
        self._exec_locks: dict[str, threading.RLock] = {}
        self._term_lock = threading.Lock()
        self._terminated_ids: set[str] = set()
        self._dead_ids: set[str] = set()
        self._alive_failures: dict[str, int] = {}
        self._runtime_proxy: dict[str, dict[str, str]] = {}

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    def _lock_for(self, instance_id: str) -> threading.RLock:
        with self._exec_locks_guard:
            lock = self._exec_locks.get(instance_id)
            if lock is None:
                lock = threading.RLock()
                self._exec_locks[instance_id] = lock
            return lock

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name=self.name,
            max_gpu_count=1,
            supports_ssh=False,
            supports_spot_resume=True,
            supports_disk_sizing=False,
            gpu_tiers=SUPPORTED_ACCELERATORS,
            billing_unit="cu",
        )

    def work_root(self, handle: InstanceHandle) -> str:
        return self.WORK_ROOT

    def refresh_pool_quotas(self) -> None:
        if not self._refresh_quota_on_status or not hasattr(self._client, "ccu_info"):
            return
        if not self._pool._resolve_secret_key().strip():
            return
        now = self._pool._now()
        for acc in self._pool.list_accounts(include_disabled=False):
            cd = acc.get("cooldown_until")
            if cd is not None and float(cd) > now:
                continue
            acc_id = str(acc.get("id") or "")
            if not acc_id:
                continue
            try:
                token = self._pool.refresh_access_token(acc_id)
                info = self._client.ccu_info(
                    token,
                    refresh_token_cb=lambda aid=acc_id: self._pool.refresh_access_token(aid, force=True),
                )
                if isinstance(info, dict):
                    self._pool.update_quota(
                        acc_id,
                        cu_balance=info.get("cu_balance"),
                        cu_burn_rate=info.get("cu_burn_rate"),
                        tier=info.get("tier"),
                    )
            except Exception:
                continue

    def quota_status(self) -> QuotaStatus:
        self.refresh_pool_quotas()
        summary = self._pool.pool_status()
        return QuotaStatus(
            provider=self.name,
            available=bool(summary.get("available")),
            unit="cu",
            balance=summary.get("total_cu_balance"),
            rate_per_hour=summary.get("burn_rate"),
            details=summary,
        )

    def cooldown_account(
        self,
        account_id: str,
        duration_s: float,
        *,
        reason: str = "",
    ) -> None:
        if not account_id:
            return
        self._pool.set_cooldown(account_id, float(duration_s), error=reason or None)

    def _resolve_accelerator(self, spec: ComputeSpec) -> str:
        if int(spec.gpu_count) < 1:
            raise ValueError(f"gpu_count must be >= 1, got {spec.gpu_count}")
        if int(spec.gpu_count) > 1:
            raise CapacityError(
                f"Colab supports single-GPU runtimes only (requested gpu_count={spec.gpu_count})"
            )

        params_b = spec.metadata.get("params_b")
        size_gb = spec.metadata.get("size_gb")
        over_l4_cap = _exceeds_l4_model_cap(params_b, size_gb)
        min_vram = int(spec.min_vram_gb or 0)

        if spec.gpu_type:
            raw = spec.gpu_type.strip().upper()
            if _T4_RE.search(raw):
                raise CapacityError("Colab T4 GPUs are unsupported and rejected")
            if "H100" in raw:
                accel = "H100"
            elif "A100" in raw:
                accel = "A100"
            elif _L4_RE.search(raw):
                accel = "L4"
            else:
                raise CapacityError(f"Unsupported Colab GPU tier: {spec.gpu_type!r}")

            if accel == "L4" and (over_l4_cap or min_vram > 24):
                raise CapacityError("Colab L4 is only allowed for models <= 14B and <= 24GB VRAM")
            if min_vram > 80:
                raise CapacityError(
                    f"Requested min_vram_gb={min_vram} exceeds single Colab GPU cap (80GB)"
                )
            return accel

        if min_vram > 80:
            raise CapacityError(
                f"Requested min_vram_gb={min_vram} exceeds single Colab GPU cap (80GB)"
            )
        if min_vram > 40:
            return "H100"
        if min_vram <= 24 and not over_l4_cap:
            preferred = str(spec.metadata.get("colab_tier") or spec.metadata.get("preferred_gpu") or "").upper()
            if preferred in SUPPORTED_ACCELERATORS:
                return preferred
            return "L4"
        return "A100"

    def _proxy_coords(self, handle: InstanceHandle) -> tuple[str, str]:
        meta = handle.metadata or {}
        cached = self._runtime_proxy.get(handle.instance_id, {})
        proxy_url = str(meta.get("proxy_url") or cached.get("proxy_url") or "").strip()
        proxy_token = str(meta.get("proxy_token") or cached.get("proxy_token") or "").strip()
        if not proxy_url or not proxy_token:
            raise BackendError(f"Colab handle {handle.instance_id!r} is missing runtime proxy credentials")
        return proxy_url, proxy_token

    def _kernel_id(self, handle: InstanceHandle) -> str:
        meta = handle.metadata or {}
        kid = str(meta.get("kernel_id") or "").strip()
        if not kid:
            proxy_url, proxy_token = self._proxy_coords(handle)
            kid = self._client.create_kernel(proxy_url, proxy_token)
            handle.metadata["kernel_id"] = kid
        return kid

    def provision(self, spec: ComputeSpec) -> InstanceHandle:
        accel = self._resolve_accelerator(spec)
        params_b = spec.metadata.get("params_b")
        size_gb = spec.metadata.get("size_gb")
        over_l4_cap = _exceeds_l4_model_cap(params_b, size_gb)
        high_ram = int(spec.min_ram_gb or 16) > 16 or accel in ("A100", "H100")
        nbh = _notebook_hash(spec.job_id, spec.run_id)

        tried: set[str] = set()
        last_err: Exception | None = None

        while True:
            try:
                account, lease_key = self._pool.acquire_account(
                    owner_id=spec.run_id,
                    ttl_s=self._lease_ttl_s,
                    exclude_account_ids=tried,
                )
            except QuotaExhaustedError:
                if last_err is not None:
                    raise last_err
                raise

            acc_id = account["id"]
            tried.add(acc_id)

            try:
                token = self._pool.refresh_access_token(acc_id)
            except (AccountAuthError, AccountRefreshError) as exc:
                self._pool.release_account(acc_id, spec.run_id)
                last_err = exc
                continue
            except Exception:
                self._pool.release_account(acc_id, spec.run_id)
                raise

            def _refresh(account_id: str = acc_id) -> str:
                return self._pool.refresh_access_token(account_id, force=True)

            try:
                assignment = self._client.assign(
                    token,
                    accelerator=accel,
                    notebook_hash=nbh,
                    high_ram=high_ram,
                    refresh_token_cb=_refresh,
                )
            except (AccountAuthError, AccountRefreshError) as exc:
                self._pool.release_account(acc_id, spec.run_id)
                last_err = exc
                continue
            except QuotaExhaustedError as exc:
                self._pool.release_account(
                    acc_id,
                    spec.run_id,
                    cooldown_s=self._cooldown_on_quota_s,
                    error=str(exc),
                )
                last_err = exc
                continue
            except Exception:
                self._pool.release_account(acc_id, spec.run_id)
                raise

            assigned_accel = (assignment.accelerator or accel).strip()
            assigned_upper = assigned_accel.upper()
            min_vram = int(spec.min_vram_gb or 0)
            downgrade_reason = ""
            if _T4_RE.search(assigned_upper):
                downgrade_reason = f"Colab silently downgraded requested {accel} to unsupported T4"
            elif _L4_RE.search(assigned_upper) and (over_l4_cap or min_vram > 24):
                downgrade_reason = f"Colab silently downgraded requested {accel} to L4"
            elif "A100" in assigned_upper and (
                ("80" not in assigned_upper and accel == "H100")
                or ("40GB" in assigned_upper and min_vram > 40)
                or ("80" not in assigned_upper and min_vram > 40)
            ):
                downgrade_reason = (
                    f"Colab silently downgraded requested {accel} to {assigned_accel} "
                    f"(insufficient for required {min_vram}GB VRAM)"
                )
            else:
                known_vram = _known_assigned_vram_gb(assigned_upper)
                if known_vram > 0 and min_vram > known_vram:
                    downgrade_reason = (
                        f"Colab assigned {assigned_accel} ({known_vram}GB) < required {min_vram}GB VRAM"
                    )

            if downgrade_reason:
                try:
                    self._client.unassign(assignment.endpoint, token, refresh_token_cb=_refresh)
                except Exception:
                    pass
                self._pool.release_account(acc_id, spec.run_id, error=downgrade_reason)
                raise CapacityError(downgrade_reason)

            self._runtime_proxy[assignment.endpoint] = {
                "proxy_url": assignment.proxy_url,
                "proxy_token": assignment.proxy_token,
            }
            return InstanceHandle(
                backend=self.name,
                instance_id=assignment.endpoint,
                gpu_type=assigned_accel or accel,
                gpu_count=1,
                vram_gb=_known_assigned_vram_gb(assigned_upper),
                cost_per_hour=0.0,
                account_id=acc_id,
                metadata={
                    "endpoint": assignment.endpoint,
                    "proxy_url": assignment.proxy_url,
                    "proxy_token": assignment.proxy_token,
                    "proxy_token_expires_at": assignment.proxy_token_expires_at,
                    "requested_accelerator": accel,
                    "cloud_type": "COLAB",
                    "job_id": spec.job_id,
                    "run_id": spec.run_id,
                    "lease_owner": spec.run_id,
                    "lease_key": lease_key,
                    "min_vram_gb": int(spec.min_vram_gb or 0),
                    "min_disk_gb": int(spec.min_disk_gb or 0),
                    "min_ram_gb": int(spec.min_ram_gb or 0),
                    "params_b": params_b,
                    "size_gb": size_gb,
                },
            )

    def _probe_hardware_gates(self, handle: InstanceHandle) -> None:
        meta = handle.metadata or {}
        min_vram_gb = int(meta.get("min_vram_gb") or 0)
        min_disk_gb = int(meta.get("min_disk_gb") or 0)
        min_ram_gb = int(meta.get("min_ram_gb") or 0)
        params_b = meta.get("params_b")
        size_gb = meta.get("size_gb")

        gpu_res = self.exec(
            handle,
            "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits",
            timeout_s=60,
        )
        if gpu_res.code != 0 or not gpu_res.stdout.strip():
            raise CapacityError("nvidia-smi hardware probe failed on Colab runtime")
        first_line = gpu_res.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 2:
            raise CapacityError(f"Unparseable nvidia-smi output on Colab runtime: {first_line!r}")
        gpu_name = parts[0]
        try:
            vram_mib = int(float(parts[1]))
        except ValueError as exc:
            raise CapacityError(f"Unparseable GPU VRAM from nvidia-smi: {first_line!r}") from exc

        if _T4_RE.search(gpu_name):
            raise CapacityError(f"Colab downgraded runtime to unsupported GPU: {gpu_name}")
        if _L4_RE.search(gpu_name) and _exceeds_l4_model_cap(params_b, size_gb):
            raise CapacityError(f"Colab assigned {gpu_name} for model exceeding 14B L4 limit")

        # Real drivers reserve ~0.5-1.5 GiB (L4 reports 23034 MiB, H100 reports 81559 MiB).
        vram_gib = vram_mib / 1024.0
        if min_vram_gb > 0 and (vram_gib + _VRAM_TOLERANCE_GIB) < float(min_vram_gb):
            raise CapacityError(
                f"Colab GPU {gpu_name} VRAM {vram_gib:.1f}GB ({vram_mib} MiB) < required {min_vram_gb}GB"
            )

        disk_res = self.exec(
            handle,
            "df -BG --output=avail /content 2>/dev/null | tail -n 1 || df -BG /content | awk 'NR==2 {print $4}'",
            timeout_s=30,
        )
        disk_lines = [ln.strip() for ln in (disk_res.stdout or "").splitlines() if ln.strip()]
        disk_target = ""
        if disk_lines:
            last_cols = disk_lines[-1].split()
            disk_target = last_cols[3] if len(last_cols) >= 4 else disk_lines[-1]
        disk_match = re.search(r"(\d+)", disk_target)
        if disk_res.code != 0 or not disk_match:
            raise CapacityError("Disk free-space probe failed on Colab runtime")
        free_disk_gb = int(disk_match.group(1))
        if min_disk_gb > 0 and free_disk_gb < min_disk_gb:
            raise CapacityError(f"Colab free disk {free_disk_gb}GB < required {min_disk_gb}GB")

        ram_res = self.exec(handle, "awk '/^MemTotal:/ {print $2}' /proc/meminfo", timeout_s=30)
        ram_match = re.search(r"(\d+)", ram_res.stdout or "")
        if ram_res.code != 0 or not ram_match:
            raise CapacityError("System RAM probe failed on Colab runtime")
        ram_gb = int(ram_match.group(1)) / (1024.0 * 1024.0)
        if min_ram_gb > 0 and (ram_gb + _RAM_TOLERANCE_GIB) < float(min_ram_gb):
            raise CapacityError(f"Colab system RAM {ram_gb:.1f}GB < required {min_ram_gb}GB")

        handle.gpu_type = gpu_name
        handle.vram_gb = _nominal_vram_gb(gpu_name, vram_mib)
        handle.metadata["hw_probe"] = {
            "gpu_name": gpu_name,
            "vram_mib": vram_mib,
            "disk_free_gb": free_disk_gb,
            "ram_total_gb": round(ram_gb, 2),
        }

    def wait_ready(self, handle: InstanceHandle, timeout_s: int = 600) -> InstanceHandle:
        proxy_url, proxy_token = self._proxy_coords(handle)
        deadline = self._now() + max(1.0, float(timeout_s))
        delay = 0.5

        try:
            while True:
                try:
                    self._client.proxy_status(proxy_url, proxy_token)
                    break
                except PreemptedRun:
                    raise
                except BackendError:
                    if self._now() >= deadline:
                        raise BackendTimeoutError(
                            f"Colab runtime {handle.instance_id} proxy not ready after {timeout_s}s"
                        )
                    self._sleep(min(delay, max(0.05, deadline - self._now())))
                    delay = min(delay * 1.5, 5.0)

            if not handle.metadata.get("kernel_id"):
                handle.metadata["kernel_id"] = self._client.create_kernel(proxy_url, proxy_token)

            self._probe_hardware_gates(handle)
            return handle
        except BaseException:
            try:
                self.terminate(handle)
            except Exception:
                pass
            raise

    def bootstrap(self, handle: InstanceHandle) -> bool:
        torch_major_minor = ".".join(runtime_pins.TORCH_VERSION.split(".")[:2]) + "."
        min_exl = list(runtime_pins.MIN_EXLLAMAV3)
        cal_files = list(runtime_pins.STANDARD_CAL_DATA_FILES)
        ref = runtime_pins.EXLLAMAV3_REF

        probe_script = (
            "import importlib.metadata as m, importlib.util as u, json, os, sys\n"
            "res = {'ok': False, 'abi_match': False, 'python': sys.executable}\n"
            "try:\n"
            "    if sys.version_info[:2] != (3, 12):\n"
            "        raise RuntimeError('python_abi')\n"
            "    import torch\n"
            "    res['torch'] = str(torch.__version__)\n"
            f"    if not torch.__version__.startswith({torch_major_minor!r}):\n"
            "        raise RuntimeError('torch_version')\n"
            "    cuda_v = str(getattr(torch.version, 'cuda', None) or '')\n"
            "    res['cuda'] = cuda_v\n"
            f"    if not (cuda_v.startswith({runtime_pins.TORCH_CUDA_VERSION!r}) or {runtime_pins.TORCH_CUDA_TAG!r} in torch.__version__):\n"
            "        raise RuntimeError('cuda_abi')\n"
            "    res['abi_match'] = True\n"
            "    for mod in ('exllamav3', 'exllamav3_ext', 'fla', 'hf_transfer', 'datasets'):\n"
            "        if u.find_spec(mod) is None:\n"
            "            raise RuntimeError('missing_' + mod)\n"
            "    exl_ver = tuple(int(x) for x in m.version('exllamav3').split('+')[0].split('.')[:3])\n"
            f"    if exl_ver < tuple({min_exl!r}):\n"
            "        raise RuntimeError('exl_version')\n"
            "    spec = u.find_spec('exllamav3')\n"
            "    cal_dir = os.path.join(os.path.dirname(spec.origin), 'conversion', 'standard_cal_data')\n"
            f"    for fname in {cal_files!r}:\n"
            "        p = os.path.join(cal_dir, fname)\n"
            "        if not (os.path.isfile(p) and os.path.getsize(p) > 0):\n"
            "            raise RuntimeError('missing_cal_' + fname)\n"
            "    res['ok'] = True\n"
            "except Exception as exc:\n"
            "    res['reason'] = str(exc)\n"
            "print(json.dumps(res))\n"
        )

        probe_data: dict[str, Any] = {}
        probe_res = self.exec(handle, f"python3 -c {shlex.quote(probe_script)}", timeout_s=60)
        if probe_res.code == 0 and probe_res.stdout.strip():
            try:
                parsed_probe = json.loads(probe_res.stdout.strip().splitlines()[-1])
                if isinstance(parsed_probe, dict):
                    probe_data = parsed_probe
            except ValueError:
                probe_data = {}
            if probe_data.get("ok"):
                self.exec(
                    handle,
                    f"mkdir -p /opt/blockquant 2>/dev/null && printf '%s\\n' {shlex.quote(ref)} > /opt/blockquant/exllamav3_ref || true",
                    timeout_s=15,
                )
                raw_py = str(probe_data.get("python") or "").strip()
                host_py = "python3" if (not raw_py or re.match(r"^\d+\.\d+", raw_py)) else raw_py
                handle.metadata["remote_python"] = host_py
                handle.metadata["bootstrap_mode"] = "host"
                return True

        abi_match = bool(probe_data.get("abi_match"))
        if not abi_match and probe_data:
            py_val = str(probe_data.get("python") or "").strip()
            torch_val = str(probe_data.get("torch") or "").strip()
            cuda_val = str(probe_data.get("cuda") or "").strip()
            py_ok = py_val == runtime_pins.PYTHON_VERSION or py_val.startswith(f"{runtime_pins.PYTHON_VERSION}.")
            torch_ok = torch_val.startswith(torch_major_minor)
            cuda_short = runtime_pins.TORCH_CUDA_VERSION.replace(".", "")
            cuda_ok = (
                cuda_val.startswith(runtime_pins.TORCH_CUDA_VERSION)
                or cuda_val == cuda_short
                or runtime_pins.TORCH_CUDA_TAG in torch_val
            )
            abi_match = py_ok and torch_ok and cuda_ok

        uv_prefix = 'export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"; '
        if abi_match:
            raw_py = str(probe_data.get("python") or "").strip()
            target_python = "python3" if (not raw_py or re.match(r"^\d+\.\d+", raw_py)) else raw_py
            bootstrap_mode = "host"
            pip_install_prefix = f"{shlex.quote(target_python)} -m pip install"
        else:
            uv_res = self.exec(
                handle,
                uv_prefix + "command -v uv >/dev/null 2>&1 || (curl -LsSf https://astral.sh/uv/install.sh | sh) && command -v uv >/dev/null 2>&1",
                timeout_s=180,
            )
            if uv_res.code != 0:
                raise BootstrapError(f"Colab bootstrap failed installing uv: {uv_res.stderr[:300]}")

            venv_res = self.exec(
                handle,
                uv_prefix + f"uv venv --python {shlex.quote(runtime_pins.PYTHON_VERSION)} {shlex.quote(self.VENV_DIR)}",
                timeout_s=180,
            )
            if venv_res.code != 0:
                raise BootstrapError(f"Colab bootstrap failed creating Python 3.12 venv: {venv_res.stderr[:300]}")

            torch_res = self.exec(
                handle,
                uv_prefix
                + f"uv pip install --python {shlex.quote(self.VENV_PYTHON)} "
                + shlex.quote(f"torch=={runtime_pins.TORCH_VERSION}")
                + f" --index-url {shlex.quote(runtime_pins.TORCH_INDEX_URL)}",
                timeout_s=600,
            )
            if torch_res.code != 0:
                raise BootstrapError(f"Colab bootstrap failed installing torch: {torch_res.stderr[:300]}")

            target_python = self.VENV_PYTHON
            bootstrap_mode = "uv-venv"
            pip_install_prefix = uv_prefix + f"uv pip install --python {shlex.quote(target_python)}"

        wheel_path = f"/tmp/{runtime_pins.EXLLAMAV3_WHEEL_FILENAME}"
        dl_and_hash_cmd = (
            f"curl -fsSL -o {shlex.quote(wheel_path)} {shlex.quote(runtime_pins.EXLLAMAV3_WHEEL)} "
            f"&& sha256sum {shlex.quote(wheel_path)} | awk '{{print $1}}'"
        )
        dl_res = self.exec(handle, dl_and_hash_cmd, timeout_s=300)
        if dl_res.code != 0:
            self.exec(handle, f"rm -f {shlex.quote(wheel_path)}", timeout_s=15)
            raise BootstrapError(f"Colab bootstrap failed downloading exllamav3 wheel: {dl_res.stderr[:300]}")

        actual_sha = dl_res.stdout.strip().splitlines()[-1].strip().lower() if dl_res.stdout.strip() else ""
        if actual_sha != runtime_pins.EXLLAMAV3_WHEEL_SHA256.lower():
            self.exec(handle, f"rm -f {shlex.quote(wheel_path)}", timeout_s=15)
            raise BootstrapError(
                f"EXLLAMAV3_WHEEL SHA-256 verification failed (expected {runtime_pins.EXLLAMAV3_WHEEL_SHA256}, got {actual_sha or 'empty'})"
            )

        exl_res = self.exec(
            handle,
            f"{pip_install_prefix} --no-deps {shlex.quote(wheel_path)} && rm -f {shlex.quote(wheel_path)}",
            timeout_s=180,
        )
        if exl_res.code != 0:
            raise BootstrapError(f"Colab bootstrap failed installing exllamav3 wheel: {exl_res.stderr[:300]}")

        deps_quoted = " ".join(shlex.quote(dep) for dep in runtime_pins.RUNTIME_PIP_DEPS)
        deps_res = self.exec(
            handle,
            f"{pip_install_prefix} {deps_quoted}",
            timeout_s=600,
        )
        if deps_res.code != 0:
            raise BootstrapError(f"Colab bootstrap failed installing runtime dependencies: {deps_res.stderr[:300]}")

        base_cal_url = runtime_pins.STANDARD_CAL_DATA_URL_TEMPLATE.format(ref=ref)
        fetch_cal_script = (
            "import importlib.util as u, os, urllib.request\n"
            "spec = u.find_spec('exllamav3')\n"
            "assert spec and spec.origin, 'exllamav3 not installed'\n"
            "d = os.path.join(os.path.dirname(spec.origin), 'conversion', 'standard_cal_data')\n"
            "os.makedirs(d, exist_ok=True)\n"
            "open(os.path.join(d, '__init__.py'), 'a').close()\n"
            f"base = {base_cal_url!r}\n"
            f"for name in {cal_files!r}:\n"
            "    dst = os.path.join(d, name)\n"
            "    if not (os.path.isfile(dst) and os.path.getsize(dst) > 0):\n"
            "        urllib.request.urlretrieve(base + name, dst)\n"
            "    assert os.path.isfile(dst) and os.path.getsize(dst) > 0, f'empty {name}'\n"
            "print('cal_data_ok')\n"
        )
        cal_res = self.exec(
            handle,
            f"{shlex.quote(target_python)} -c {shlex.quote(fetch_cal_script)}",
            timeout_s=300,
        )
        if cal_res.code != 0:
            raise BootstrapError(f"Colab bootstrap failed fetching standard_cal_data: {cal_res.stderr[:300]}")

        self.exec(
            handle,
            f"mkdir -p /opt/blockquant 2>/dev/null && printf '%s\\n' {shlex.quote(ref)} > /opt/blockquant/exllamav3_ref || true",
            timeout_s=15,
        )

        verify_script = (
            "import importlib.util as u, os, sys, torch\n"
            "assert sys.version_info[:2] == (3, 12)\n"
            f"assert torch.__version__.startswith({torch_major_minor!r})\n"
            "assert u.find_spec('exllamav3_ext') is not None\n"
            "import exllamav3, hf_transfer, datasets\n"
            "spec = u.find_spec('exllamav3')\n"
            "c4 = os.path.join(os.path.dirname(spec.origin), 'conversion', 'standard_cal_data', 'c4.utf8')\n"
            "assert os.path.isfile(c4) and os.path.getsize(c4) > 0\n"
            "print('venv_ok')\n"
        )
        verify_res = self.exec(
            handle,
            f"{shlex.quote(target_python)} -c {shlex.quote(verify_script)}",
            timeout_s=120,
        )
        if verify_res.code != 0:
            raise BootstrapError(f"Colab bootstrap verification failed: {verify_res.stderr[:300]}")

        handle.metadata["remote_python"] = target_python
        handle.metadata["bootstrap_mode"] = bootstrap_mode
        return True

    def _exec_bytes(
        self,
        handle: InstanceHandle,
        cmd: str,
        *,
        timeout_s: int = 300,
        env: dict[str, str] | None = None,
    ) -> tuple[bytes, bytes, int]:
        proxy_url, proxy_token = self._proxy_coords(handle)
        with self._lock_for(handle.instance_id):
            kernel_id = self._kernel_id(handle)
            return self._client.execute_shell_bytes(
                proxy_url,
                proxy_token,
                kernel_id,
                cmd,
                timeout_s=float(timeout_s),
                env=env,
            )

    def exec(
        self,
        handle: InstanceHandle,
        cmd: str,
        timeout_s: int = 300,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        out_b, err_b, code = self._exec_bytes(handle, cmd, timeout_s=timeout_s, env=env)
        return ExecResult(
            stdout=out_b.decode("utf-8", errors="replace"),
            stderr=err_b.decode("utf-8", errors="replace"),
            code=code,
        )

    def spawn_detached(
        self,
        handle: InstanceHandle,
        cmd: str,
        log_path: str,
        pid_path: str,
        env: dict[str, str] | None = None,
    ) -> int | None:
        for k in (env or {}):
            if not _ENV_KEY_RE.match(str(k)):
                raise ValueError(f"Invalid environment variable name: {k!r}")
        log_dir = posixpath.dirname(log_path) or "."
        pid_dir = posixpath.dirname(pid_path) or "."
        launch = (
            f"mkdir -p {shlex.quote(log_dir)} {shlex.quote(pid_dir)} && "
            f"nohup setsid sh -c {shlex.quote(cmd)} > {shlex.quote(log_path)} 2>&1 < /dev/null & "
            f"pid=$!; printf '%s\\n' \"$pid\" > {shlex.quote(pid_path)}; printf '%s\\n' \"$pid\""
        )
        res = self.exec(handle, launch, timeout_s=30, env=env)
        if res.code != 0:
            raise BackendError(f"Failed to spawn detached process on Colab: {res.stderr[:200]}")
        raw_pid = res.stdout.strip().splitlines()[-1].strip() if res.stdout.strip() else ""
        return int(raw_pid) if raw_pid.isdigit() else None

    def upload_bytes(
        self,
        handle: InstanceHandle,
        data: bytes,
        remote_path: str,
        mode: int | None = None,
    ) -> None:
        proxy_url, proxy_token = self._proxy_coords(handle)
        self._client.contents_put(proxy_url, proxy_token, remote_path, data)
        if mode is not None:
            res = self.exec(handle, f"chmod {int(mode):o} {shlex.quote(remote_path)}", timeout_s=30)
            if res.code != 0:
                raise BackendError(f"Failed to chmod {remote_path!r} on Colab: {res.stderr[:200]}")

    def download_bytes(self, handle: InstanceHandle, remote_path: str) -> bytes:
        proxy_url, proxy_token = self._proxy_coords(handle)
        return self._client.contents_get(proxy_url, proxy_token, remote_path)

    def tail_log(
        self,
        handle: InstanceHandle,
        log_path: str,
        offset_bytes: int = 0,
        *,
        max_bytes: int = 1_048_576,
    ) -> LogChunk:
        offset = max(0, int(offset_bytes))
        cmd = (
            f"tail -c +{offset + 1} {shlex.quote(log_path)} 2>/dev/null "
            f"| head -c {int(max_bytes)} || true"
        )
        raw, _, _ = self._exec_bytes(handle, cmd, timeout_s=30)
        if not raw:
            return LogChunk(text="", next_offset=offset)
        emit_raw = _trim_incomplete_utf8(raw)
        if not emit_raw:
            return LogChunk(text="", next_offset=offset)
        return LogChunk(
            text=emit_raw.decode("utf-8", errors="replace"),
            next_offset=offset + len(emit_raw),
        )

    def _access_token_for_handle(self, handle: InstanceHandle) -> tuple[str, Callable[[], str]]:
        acc_id = handle.account_id
        if not acc_id:
            raise BackendError(f"Colab handle {handle.instance_id!r} has no account_id")
        token = self._pool.refresh_access_token(acc_id)
        return token, (lambda: self._pool.refresh_access_token(acc_id, force=True))

    def is_alive(self, handle: InstanceHandle) -> bool:
        inst_id = handle.instance_id
        with self._term_lock:
            if inst_id in self._terminated_ids or inst_id in self._dead_ids:
                return False
        if not handle.account_id:
            return False

        try:
            token, refresh_cb = self._access_token_for_handle(handle)
            alive = self._client.keep_alive(inst_id, token, refresh_token_cb=refresh_cb)
        except (AccountAuthError, PreemptedRun):
            with self._term_lock:
                self._dead_ids.add(inst_id)
            return False
        except BackendError:
            with self._term_lock:
                fails = self._alive_failures.get(inst_id, 0) + 1
                self._alive_failures[inst_id] = fails
                if fails >= 3:
                    self._dead_ids.add(inst_id)
                    return False
            return True

        if not alive:
            with self._term_lock:
                self._dead_ids.add(inst_id)
            return False
        with self._term_lock:
            self._alive_failures.pop(inst_id, None)
        return True

    def heartbeat(self, handle: InstanceHandle) -> None:
        inst_id = handle.instance_id
        with self._term_lock:
            if inst_id in self._terminated_ids:
                return

        if handle.account_id:
            token, refresh_cb = self._access_token_for_handle(handle)
            alive = self._client.keep_alive(inst_id, token, refresh_token_cb=refresh_cb)
            if not alive:
                with self._term_lock:
                    self._dead_ids.add(inst_id)
                return

        meta = handle.metadata or {}
        if meta.get("proxy_url") and meta.get("proxy_token") and meta.get("kernel_id"):
            try:
                with self._lock_for(inst_id):
                    self._client.execute_python(
                        str(meta["proxy_url"]),
                        str(meta["proxy_token"]),
                        str(meta["kernel_id"]),
                        "pass",
                        timeout_s=15.0,
                    )
            except PreemptedRun:
                with self._term_lock:
                    self._dead_ids.add(inst_id)
                return
            except BackendError:
                pass

        owner = str(meta.get("lease_owner") or meta.get("run_id") or "")
        if handle.account_id and owner:
            self._pool.renew_lease(handle.account_id, owner, ttl_s=self._lease_ttl_s)

    def terminate(self, handle: InstanceHandle) -> bool:
        inst_id = handle.instance_id
        with self._term_lock:
            if inst_id in self._terminated_ids:
                return True
            self._terminated_ids.add(inst_id)
            self._dead_ids.add(inst_id)

        unassigned = False
        meta = handle.metadata or {}
        cached = self._runtime_proxy.pop(inst_id, {})
        proxy_url = str(meta.get("proxy_url") or cached.get("proxy_url") or "")
        proxy_token = str(meta.get("proxy_token") or cached.get("proxy_token") or "")
        kernel_id = str(meta.get("kernel_id") or "")

        try:
            if proxy_url and proxy_token and kernel_id:
                try:
                    self._client.delete_kernel(proxy_url, proxy_token, kernel_id)
                except Exception:
                    pass
            if handle.account_id:
                try:
                    token, refresh_cb = self._access_token_for_handle(handle)
                    unassigned = bool(
                        self._client.unassign(inst_id, token, refresh_token_cb=refresh_cb)
                    )
                except Exception:
                    unassigned = False
        finally:
            owner = str(meta.get("lease_owner") or meta.get("run_id") or "")
            if handle.account_id and owner:
                try:
                    self._pool.release_account(handle.account_id, owner)
                except Exception:
                    pass
            with self._term_lock:
                self._alive_failures.pop(inst_id, None)
            with self._exec_locks_guard:
                self._exec_locks.pop(inst_id, None)

        return unassigned
