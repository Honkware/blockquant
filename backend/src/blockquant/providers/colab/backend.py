"""Google Colab ComputeBackend implementation over OAuth pool + Colab/Jupyter proxy APIs."""
from __future__ import annotations

import hashlib
import shlex
import time
from collections.abc import Callable
from typing import Any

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
from blockquant.providers.colab.client import ColabClient
from blockquant.providers.colab.pool import AccountAuthError, AccountRefreshError, ColabAccountPool
from blockquant.providers.colab.runtime import (
    ACCELERATOR_VRAM_GB,
    A100_MAX_MOE_PARAMS_B,
    A100_MAX_PARAMS_B,
    L4_MAX_PARAMS_B,
    SUPPORTED_ACCELERATORS,
    ColabRuntimeBase,
    _L4_RE,
    _T4_RE,
    _exceeds_a100_model_cap,
    _exceeds_l4_model_cap,
    _known_assigned_vram_gb,
    _nominal_vram_gb,
    _trim_incomplete_utf8,
)

__all__ = [
    "ACCELERATOR_VRAM_GB",
    "A100_MAX_MOE_PARAMS_B",
    "A100_MAX_PARAMS_B",
    "ColabBackend",
    "ColabRuntimeBase",
    "L4_MAX_PARAMS_B",
    "SUPPORTED_ACCELERATORS",
    "_exceeds_a100_model_cap",
    "_exceeds_l4_model_cap",
    "_known_assigned_vram_gb",
    "_nominal_vram_gb",
    "_trim_incomplete_utf8",
]


def _notebook_hash(job_id: str, run_id: str) -> str:
    return hashlib.sha256(f"blockquant:{job_id}:{run_id}".encode("utf-8")).hexdigest()[:32]


class ColabBackend(ColabRuntimeBase):
    """Google Colab compute backend over OAuth pool + Colab/Jupyter proxy APIs."""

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
        super().__init__(_sleep=_sleep, _now=_now)
        self._pool = pool
        self._owns_client = client is None
        self._client = client or ColabClient(_now=_now, _sleep=_sleep)
        self._cooldown_on_quota_s = float(cooldown_on_quota_s)
        self._cooldown_on_preempt_s = float(cooldown_on_preempt_s)
        self._lease_ttl_s = float(lease_ttl_s)
        self._refresh_quota_on_status = bool(refresh_quota_on_status)
        self._runtime_proxy: dict[str, dict[str, str]] = {}

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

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
        is_moe = bool(spec.metadata.get("is_moe", False))
        over_l4_cap = _exceeds_l4_model_cap(params_b, size_gb)
        over_a100_cap = _exceeds_a100_model_cap(params_b, size_gb, is_moe=is_moe)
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
                over_a100_cap
                or ("80" not in assigned_upper and accel == "H100")
                or ("40GB" in assigned_upper and min_vram > 40)
                or ("80" not in assigned_upper and min_vram > 40)
            ):
                downgrade_reason = (
                    f"Colab silently downgraded requested {accel} to {assigned_accel} "
                    f"(exceeds A100 param cap or insufficient for required {min_vram}GB VRAM)"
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
                    "is_moe": is_moe,
                },
            )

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
