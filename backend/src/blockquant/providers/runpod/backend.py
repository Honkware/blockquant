"""RunPod ComputeBackend implementation over REST v1, GraphQL, and pooled Paramiko SSH."""
from __future__ import annotations

import errno
import logging
import os
import posixpath
import re
import shlex
import socket
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from blockquant.providers.base import (
    BackendCapabilities,
    BackendError,
    BackendTimeoutError,
    CapacityError,
    ComputeBackend,
    ComputeSpec,
    ExecResult,
    InstanceHandle,
    LogChunk,
    QuotaExhaustedError,
    QuotaStatus,
)
from blockquant.providers.runpod.constants import (
    BAKED_OPT_DIR,
    BOOTSTRAP_MARKER,
    CONSOLE_URL,
    DEFAULT_IMAGE,
    GRAPHQL_URL,
    MIN_EXLLAMAV3,
    POD_ENV,
    REMOTE_WORK_ROOT,
    REST_BASE_URL,
    TERMINAL_POD_STATES,
)
from blockquant.providers.runpod.pricing import (
    extract_gpu_price,
    static_price,
)

log = logging.getLogger(__name__)

_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_TRANSIENT_HTTP_STATUS = frozenset({408, 429, 500, 502, 503, 504})
_DETERMINISTIC_ERRNOS = frozenset({errno.ENOENT, errno.EACCES, errno.EISDIR, errno.ENOTDIR})
_CAPACITY_PHRASES = (
    "no instances",
    "capacity",
    "does not have the resources",
    "insufficient",
    "unavailable",
    "stock",
    "supply",
)
_QUOTA_PHRASES = ("insufficient funds", "balance", "payment required", "billing")


@dataclass
class _SSHSlot:
    lock: threading.RLock = field(default_factory=threading.RLock)
    client: Any | None = None
    endpoint: tuple[str, int] | None = None
    evicted: bool = False
    evicted_event: threading.Event = field(default_factory=threading.Event)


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
        # Four or more continuation bytes in a row is malformed data, not a split sequence.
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


class RunPodBackend(ComputeBackend):
    """Thread-safe RunPod backend using per-instance httpx and pooled Paramiko SSH."""

    name = "runpod"
    DEFAULT_SSH_KEY = Path.home() / ".ssh" / "id_rsa"
    POD_ENV: dict[str, str] = dict(POD_ENV)

    def __init__(
        self,
        api_key: str = "",
        *,
        ssh_key_path: str | Path = "",
        rest_url: str | None = None,
        graphql_url: str | None = None,
        default_image: str = "",
        default_volume_gb: int = 10,
        default_container_disk_gb: int = 150,
        network_volume_id: str = "",
        data_center_id: str = "",
        install_flash_attn: bool = False,
        name_prefix: str = "bq",
        http_client: httpx.Client | None = None,
        ssh_connect_timeout_s: int = 60,
        ssh_keepalive_s: int = 30,
        gpu_cache_ttl_s: float = 300.0,
        _sleep: Callable[[float], None] = time.sleep,
        _now: Callable[[], float] = time.monotonic,
    ) -> None:
        resolved_key = (api_key or os.environ.get("RUNPOD_API_KEY", "")).strip()
        if not resolved_key:
            raise ValueError("RunPod API key required (pass api_key or set RUNPOD_API_KEY)")
        self.api_key = resolved_key

        base_url = (os.environ.get("RUNPOD_API_BASE_URL") or "").strip().rstrip("/")
        self.rest_url = (
            (rest_url or "").strip()
            or (os.environ.get("RUNPOD_REST_URL") or "").strip()
            or (f"{base_url}/v1" if base_url else REST_BASE_URL)
        ).rstrip("/")
        self.graphql_url = (
            (graphql_url or "").strip()
            or (os.environ.get("RUNPOD_GRAPHQL_URL") or "").strip()
            or (f"{base_url}/graphql" if base_url else GRAPHQL_URL)
        ).rstrip("/")

        raw_ssh = str(ssh_key_path).strip() if ssh_key_path else os.environ.get("RUNPOD_SSH_KEY_PATH", "").strip()
        self._ssh_key_explicit = bool(raw_ssh)
        self._ssh_key_path = Path(raw_ssh) if raw_ssh else self.DEFAULT_SSH_KEY
        self._pubkey: str | None = None
        self._key_lock = threading.Lock()

        self.default_image = default_image or os.environ.get("RUNPOD_IMAGE") or DEFAULT_IMAGE
        self.default_volume_gb = int(default_volume_gb)
        self.default_container_disk_gb = int(default_container_disk_gb)
        self.network_volume_id = network_volume_id
        self.data_center_id = data_center_id
        self.install_flash_attn = bool(install_flash_attn)
        self.name_prefix = name_prefix
        self._ssh_connect_timeout_s = int(ssh_connect_timeout_s)
        self._ssh_keepalive_s = int(ssh_keepalive_s)
        self._gpu_cache_ttl_s = float(gpu_cache_ttl_s)
        self._sleep = _sleep
        self._now = _now

        if http_client is not None:
            self._http = http_client
            self._owns_http_client = False
        else:
            self._http = httpx.Client(timeout=httpx.Timeout(30.0, connect=15.0))
            self._owns_http_client = True

        self._gpu_cache_lock = threading.Lock()
        self._gpu_cache: dict[int, tuple[float, list[dict[str, Any]]]] = {}
        self._pool_guard = threading.Lock()
        self._ssh_pool: dict[str, _SSHSlot] = {}
        self._terminated_ids: set[str] = set()
        self._paramiko: Any | None = None

        logging.getLogger("paramiko.transport").setLevel(logging.ERROR)

    def _auth_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "User-Agent": "blockquant/0.2",
        }

    def _ensure_paramiko(self):
        if self._paramiko is None:
            import paramiko

            self._paramiko = paramiko
        return self._paramiko

    def _ensure_ssh_key(self) -> tuple[Path, str]:
        with self._key_lock:
            if self._pubkey is not None:
                return self._ssh_key_path, self._pubkey
            key_path = self._ssh_key_path
            pub_path = Path(f"{key_path}.pub")
            if not key_path.is_file():
                raise BackendError(
                    f"SSH private key not found at {key_path}. "
                    f"Generate one with: ssh-keygen -t rsa -b 4096 -f {key_path} -N ''"
                )
            if not pub_path.is_file():
                raise BackendError(
                    f"SSH public key not found at {pub_path}. "
                    f"Create it from your private key with: ssh-keygen -y -f {key_path} > {pub_path}"
                )
            pubkey = pub_path.read_text(encoding="utf-8").strip()
            if not pubkey:
                raise BackendError(f"SSH public key at {pub_path} is empty")
            self._pubkey = pubkey
            return key_path, pubkey

    @classmethod
    def _with_pod_env(cls, command: str, env: dict[str, str] | None = None) -> str:
        merged = dict(cls.POD_ENV)
        if env:
            merged.update(env)
        if not merged:
            return command
        parts = []
        for k, v in merged.items():
            if not _ENV_KEY_RE.match(k):
                raise ValueError(f"Unsafe environment variable name: {k!r}")
            parts.append(f"{k}={shlex.quote(str(v))}")
        return f"export {' '.join(parts)}; {command}"

    def _graphql(self, query: str, variables: dict[str, Any] | None = None, retries: int = 3) -> dict[str, Any]:
        payload: dict[str, Any] = {"query": query}
        if variables:
            payload["variables"] = variables
        last_exc: Exception | None = None
        for attempt in range(retries):
            try:
                resp = self._http.post(
                    self.graphql_url,
                    json=payload,
                    headers=self._auth_headers(),
                )
                if resp.status_code in _TRANSIENT_HTTP_STATUS and attempt < retries - 1:
                    self._sleep(min(2**attempt, 10))
                    continue
                resp.raise_for_status()
                body = resp.json()
                if body.get("errors"):
                    msgs = "; ".join(str(e.get("message", e)) for e in body["errors"])
                    raise BackendError(f"RunPod GraphQL error: {msgs}")
                return body.get("data") or {}
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last_exc = exc
                if attempt < retries - 1:
                    self._sleep(min(2**attempt, 10))
                    continue
                raise BackendError(f"RunPod GraphQL transport error: {exc}") from exc
            except httpx.HTTPStatusError as exc:
                raise BackendError(
                    f"RunPod GraphQL HTTP {exc.response.status_code}: {exc.response.text[:200]}"
                ) from exc
        raise BackendError(f"RunPod GraphQL failed: {last_exc}")

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            name=self.name,
            max_gpu_count=8,
            supports_ssh=True,
            supports_spot_resume=False,
            supports_disk_sizing=True,
            gpu_tiers=("24GB", "32GB", "48GB", "80GB", "94GB", "96GB", "141GB"),
            billing_unit="usd",
        )

    def quota_status(self) -> QuotaStatus:
        try:
            data = self._graphql("query { myself { clientBalance currentSpendPerHr } }")
            me = data.get("myself") or {}
            balance = float(me.get("clientBalance") or 0.0)
            spend = float(me.get("currentSpendPerHr") or 0.0)
            return QuotaStatus(
                provider=self.name,
                available=balance > 0.0,
                unit="usd",
                balance=balance,
                rate_per_hour=spend,
                details={"current_spend_per_hr": spend},
            )
        except Exception as exc:
            return QuotaStatus(
                provider=self.name,
                available=False,
                unit="usd",
                balance=None,
                rate_per_hour=None,
                details={"error": str(exc)},
            )

    def list_gpu_types(self, gpu_count: int = 1, *, force_refresh: bool = False) -> list[dict[str, Any]]:
        count = max(1, int(gpu_count))
        now = self._now()
        with self._gpu_cache_lock:
            cached = self._gpu_cache.get(count)
            if not force_refresh and cached is not None and (now - cached[0]) < self._gpu_cache_ttl_s:
                return list(cached[1])
        query = (
            "query { gpuTypes { id displayName memoryInGb maxGpuCount securePrice communityPrice "
            f"lowestPrice(input: {{ gpuCount: {count} }}) {{ minimumBidPrice uninterruptablePrice stockStatus }} }} }}"
        )
        data = self._graphql(query)
        gpus = list(data.get("gpuTypes") or [])
        with self._gpu_cache_lock:
            self._gpu_cache[count] = (self._now(), gpus)
        return list(gpus)

    def get_gpu_rate(self, gpu_type: str, cloud_type: str, gpu_count: int = 1) -> tuple[float, int]:
        """Return (pod_hourly_usd, vram_gb) with fail-closed UNKNOWN_PRICE fallback."""
        count = max(1, int(gpu_count))
        gpu_rec: dict[str, Any] | None = None
        try:
            for item in self.list_gpu_types(count):
                if item.get("id") == gpu_type or item.get("displayName") == gpu_type:
                    gpu_rec = item
                    break
        except Exception:
            gpu_rec = None
        per_card = extract_gpu_price(gpu_rec, cloud_type)
        if per_card is None:
            per_card = static_price(gpu_type)
        vram_gb = int((gpu_rec or {}).get("memoryInGb") or 0)
        return round(float(per_card) * count, 6), vram_gb

    def provision(self, spec: ComputeSpec) -> InstanceHandle:
        if spec.gpu_count < 1:
            raise ValueError(f"gpu_count must be >= 1, got {spec.gpu_count}")
        pubkey: str | None = None
        if self._ssh_key_explicit or self._ssh_key_path.is_file():
            _, pubkey = self._ensure_ssh_key()

        gpu_type_ids = list(spec.metadata.get("gpu_type_ids") or [])
        if not gpu_type_ids:
            if not spec.gpu_type:
                raise BackendError("ComputeSpec.gpu_type (or metadata['gpu_type_ids']) is required")
            gpu_type_ids = [spec.gpu_type]
        primary_gpu = gpu_type_ids[0]

        ct = (spec.cloud_type or "ALL").strip().upper()
        if ct in ("COMMUNITY", "SECURE"):
            clouds_to_try = [ct]
        elif ct == "ALL":
            clouds_to_try = ["COMMUNITY", "SECURE"]
        else:
            raise ValueError(f"Unsupported cloud_type: {spec.cloud_type!r}")

        image = spec.image or self.default_image
        pod_name = f"{self.name_prefix}-{os.getpid()}-{int(time.time())}"
        disk_gb = int(spec.min_disk_gb or self.default_container_disk_gb)
        volume_gb = int(spec.metadata.get("volume_gb", self.default_volume_gb))
        net_vol = spec.metadata.get("network_volume_id", self.network_volume_id)
        dc_id = spec.metadata.get("data_center_id", self.data_center_id)

        reasons: list[str] = []
        for cloud in clouds_to_try:
            eligible_gpu_ids: list[str] = []
            rates_by_gpu: dict[str, tuple[float, int]] = {}
            for gid in gpu_type_ids:
                g_rate, g_vram = self.get_gpu_rate(gid, cloud, spec.gpu_count)
                if spec.min_vram_gb > 0 and g_vram > 0 and g_vram < spec.min_vram_gb:
                    reasons.append(
                        f"{cloud}/{gid}: {g_vram}GB < min_vram {spec.min_vram_gb}GB"
                    )
                    continue
                if (
                    spec.max_price_per_hour is not None
                    and spec.max_price_per_hour > 0
                    and g_rate > spec.max_price_per_hour
                ):
                    reasons.append(
                        f"{cloud}/{gid}: ${g_rate:.2f}/hr exceeds cap ${spec.max_price_per_hour:.2f}/hr"
                    )
                    continue
                eligible_gpu_ids.append(gid)
                rates_by_gpu[gid] = (g_rate, g_vram)

            if not eligible_gpu_ids:
                continue

            cloud_primary_gpu = eligible_gpu_ids[0]
            rate, vram_gb = rates_by_gpu[cloud_primary_gpu]

            env_map = {str(k): str(v) for k, v in spec.env.items()}
            if pubkey is not None:
                env_map = {"PUBLIC_KEY": pubkey, **env_map}
            payload: dict[str, Any] = {
                "name": pod_name,
                "imageName": image,
                "gpuTypeIds": eligible_gpu_ids,
                "gpuCount": int(spec.gpu_count),
                "cloudType": cloud,
                "containerDiskInGb": disk_gb,
                "volumeInGb": volume_gb,
                "volumeMountPath": "/workspace",
                "supportPublicIp": True,
                "ports": ["22/tcp"],
                "env": env_map,
            }
            if net_vol:
                payload["networkVolumeId"] = net_vol
            if dc_id:
                payload["dataCenterIds"] = [dc_id]

            try:
                resp = self._http.post(
                    f"{self.rest_url}/pods",
                    json=payload,
                    headers=self._auth_headers(),
                )
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                raise BackendError(f"RunPod provision transport error: {exc}") from exc

            if resp.status_code in (200, 201):
                data = resp.json()
                pod_id = data.get("id")
                if not pod_id:
                    raise BackendError(f"RunPod provision returned no pod id: {data!r}")
                resolved_gpu = (
                    (data.get("machine") or {}).get("gpuDisplayName")
                    or data.get("gpuTypeId")
                    or cloud_primary_gpu
                )
                resolved_rate, resolved_vram = rates_by_gpu.get(str(resolved_gpu), (rate, vram_gb))
                cost_hr = float(data.get("costPerHr") or resolved_rate or 0.0)
                with self._pool_guard:
                    self._terminated_ids.discard(str(pod_id))
                return InstanceHandle(
                    backend=self.name,
                    instance_id=str(pod_id),
                    gpu_type=str(resolved_gpu),
                    gpu_count=int(spec.gpu_count),
                    vram_gb=resolved_vram or int(spec.min_vram_gb),
                    cost_per_hour=cost_hr,
                    account_id=None,
                    metadata={
                        "cloud_type": cloud,
                        "image": image,
                        "pod_name": pod_name,
                        "job_id": spec.job_id,
                        "run_id": spec.run_id,
                    },
                )

            text = resp.text or ""
            lower = text.lower()
            if resp.status_code == 402 or any(p in lower for p in _QUOTA_PHRASES):
                raise QuotaExhaustedError(f"RunPod quota/balance error ({resp.status_code}): {text[:240]}")
            if resp.status_code in (400, 404, 409, 422, 500) and any(p in lower for p in _CAPACITY_PHRASES):
                reasons.append(f"{cloud}: {text[:160]}")
                continue
            raise BackendError(f"RunPod provision HTTP {resp.status_code}: {text[:240]}")

        raise CapacityError(
            f"No RunPod capacity for {primary_gpu} x{spec.gpu_count} ({'; '.join(reasons) or 'no stock'})"
        )

    def _get_pod(self, pod_id: str, retries: int = 5) -> dict[str, Any] | None:
        last_exc: Exception | None = None
        for attempt in range(retries):
            try:
                resp = self._http.get(
                    f"{self.rest_url}/pods/{pod_id}",
                    headers=self._auth_headers(),
                )
                if resp.status_code == 404:
                    return None
                if resp.status_code == 200:
                    return resp.json()
                if resp.status_code in _TRANSIENT_HTTP_STATUS and attempt < retries - 1:
                    self._sleep(min(2**attempt, 15))
                    continue
                raise BackendError(f"RunPod GET /pods/{pod_id} HTTP {resp.status_code}: {resp.text[:200]}")
            except (httpx.TransportError, httpx.TimeoutException) as exc:
                last_exc = exc
                if attempt < retries - 1:
                    self._sleep(min(2**attempt, 15))
                    continue
                raise BackendError(f"RunPod GET /pods/{pod_id} failed: {exc}") from exc
        raise BackendError(f"RunPod GET /pods/{pod_id} failed: {last_exc}")

    @staticmethod
    def _extract_ssh_endpoint(pod: dict[str, Any]) -> tuple[str, int] | None:
        ip = pod.get("publicIp")
        pm = pod.get("portMappings")
        if ip and isinstance(pm, dict):
            port = pm.get("22") or pm.get(22)
            if port:
                return str(ip), int(port)
        runtime = pod.get("runtime")
        if isinstance(runtime, dict):
            for p in runtime.get("ports") or []:
                if (
                    isinstance(p, dict)
                    and p.get("privatePort") == 22
                    and p.get("isIpPublic")
                    and p.get("ip")
                    and p.get("publicPort")
                ):
                    return str(p["ip"]), int(p["publicPort"])
        return None

    @staticmethod
    def _pod_status(pod: dict[str, Any] | None) -> str:
        if pod is None:
            return "GONE"
        return str(pod.get("desiredStatus") or pod.get("status") or "UNKNOWN").upper()

    def _is_terminated(self, instance_id: str) -> bool:
        with self._pool_guard:
            return instance_id in self._terminated_ids

    def _wait_or_evicted(self, slot: _SSHSlot, seconds: float) -> bool:
        if seconds <= 0:
            return slot.evicted
        if self._sleep is time.sleep:
            return slot.evicted_event.wait(seconds)
        self._sleep(seconds)
        return slot.evicted

    def _slot_for(self, instance_id: str) -> _SSHSlot:
        with self._pool_guard:
            slot = self._ssh_pool.get(instance_id)
            if slot is None:
                slot = _SSHSlot()
                if instance_id in self._terminated_ids:
                    slot.evicted = True
                    slot.evicted_event.set()
                else:
                    self._ssh_pool[instance_id] = slot
            return slot

    def _evict_ssh_slot(self, instance_id: str) -> None:
        with self._pool_guard:
            if len(self._terminated_ids) >= 4096:
                self._terminated_ids.clear()
            self._terminated_ids.add(instance_id)
            slot = self._ssh_pool.pop(instance_id, None)
        if slot is None:
            return
        slot.evicted = True
        slot.evicted_event.set()
        if slot.lock.acquire(blocking=False):
            try:
                if slot.client is not None:
                    try:
                        slot.client.close()
                    except Exception:
                        pass
                    slot.client = None
                slot.endpoint = None
            finally:
                slot.lock.release()

    def _invalidate_ssh_client(self, handle: InstanceHandle, failed_client: Any) -> None:
        slot = self._slot_for(handle.instance_id)
        with slot.lock:
            if slot.client is failed_client:
                try:
                    failed_client.close()
                except Exception:
                    pass
                slot.client = None
                slot.endpoint = None
                handle.metadata.pop("ssh_host", None)
                handle.metadata.pop("ssh_port", None)

    def _acquire_ssh_client(
        self,
        handle: InstanceHandle,
        *,
        connect_retries: int = 10,
        deadline: float | None = None,
    ):
        paramiko = self._ensure_paramiko()
        key_path, _ = self._ensure_ssh_key()
        slot = self._slot_for(handle.instance_id)
        with slot.lock:
            if slot.evicted or self._is_terminated(handle.instance_id):
                raise BackendError(f"Pod {handle.instance_id} was terminated")
            if slot.client is not None:
                transport = slot.client.get_transport()
                if transport is not None and transport.is_active():
                    return slot.client
                try:
                    slot.client.close()
                except Exception:
                    pass
                slot.client = None
                slot.endpoint = None
                handle.metadata.pop("ssh_host", None)
                handle.metadata.pop("ssh_port", None)

            last_exc: Exception | None = None
            for attempt in range(max(1, connect_retries)):
                if slot.evicted or self._is_terminated(handle.instance_id):
                    raise BackendError(f"Pod {handle.instance_id} was terminated")
                if deadline is not None and self._now() >= deadline:
                    raise BackendTimeoutError(f"Timed out connecting SSH to pod {handle.instance_id}")
                endpoint = slot.endpoint
                if endpoint is None:
                    h = handle.metadata.get("ssh_host")
                    p = handle.metadata.get("ssh_port")
                    if h and p:
                        endpoint = (str(h), int(p))
                if endpoint is None:
                    pod = self._get_pod(handle.instance_id)
                    if pod is None:
                        raise BackendError(f"Pod {handle.instance_id} no longer exists")
                    endpoint = self._extract_ssh_endpoint(pod)
                    if endpoint is None:
                        last_exc = BackendError(f"Pod {handle.instance_id} has no public SSH port yet")
                        if attempt < connect_retries - 1:
                            if self._wait_or_evicted(slot, min(2**attempt, 10)):
                                raise BackendError(f"Pod {handle.instance_id} was terminated")
                            continue
                        raise last_exc

                host, port = endpoint
                client = paramiko.SSHClient()
                client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
                connected = False
                try:
                    client.connect(
                        hostname=host,
                        port=port,
                        username="root",
                        key_filename=str(key_path),
                        timeout=self._ssh_connect_timeout_s,
                        banner_timeout=self._ssh_connect_timeout_s,
                    )
                    connected = True
                except Exception as exc:
                    last_exc = exc
                    try:
                        client.close()
                    except Exception:
                        pass
                    slot.endpoint = None
                    handle.metadata.pop("ssh_host", None)
                    handle.metadata.pop("ssh_port", None)
                    if slot.evicted or self._is_terminated(handle.instance_id):
                        raise BackendError(f"Pod {handle.instance_id} was terminated") from exc
                    if attempt < connect_retries - 1:
                        wait = min(2**attempt, 10)
                        if deadline is not None:
                            wait = min(wait, max(0.0, deadline - self._now()))
                        if wait > 0 and self._wait_or_evicted(slot, wait):
                            raise BackendError(f"Pod {handle.instance_id} was terminated") from exc
                        continue

                if connected:
                    if slot.evicted or self._is_terminated(handle.instance_id):
                        try:
                            client.close()
                        except Exception:
                            pass
                        raise BackendError(f"Pod {handle.instance_id} was terminated")
                    transport = client.get_transport()
                    if transport is not None:
                        transport.set_keepalive(self._ssh_keepalive_s)
                    slot.client = client
                    slot.endpoint = (host, port)
                    handle.metadata["ssh_host"] = host
                    handle.metadata["ssh_port"] = port
                    return client
            raise BackendError(f"SSH connect failed for pod {handle.instance_id}: {last_exc}") from last_exc

    def wait_ready(
        self,
        handle: InstanceHandle,
        timeout_s: int = 600,
        poll_interval_s: float = 5.0,
    ) -> InstanceHandle:
        deadline = self._now() + float(timeout_s)
        slot = self._slot_for(handle.instance_id)
        while self._now() < deadline:
            if slot.evicted or self._is_terminated(handle.instance_id):
                raise BackendError(f"Pod {handle.instance_id} was terminated")
            pod = self._get_pod(handle.instance_id)
            if pod is None:
                raise BackendError(f"Pod {handle.instance_id} not found")
            status = self._pod_status(pod)
            if status in TERMINAL_POD_STATES:
                raise BackendError(f"Pod {handle.instance_id} reached terminal state: {status}")
            endpoint = self._extract_ssh_endpoint(pod)
            if endpoint is not None:
                if slot.evicted or self._is_terminated(handle.instance_id):
                    raise BackendError(f"Pod {handle.instance_id} was terminated")
                host, port = endpoint
                with slot.lock:
                    slot.endpoint = (host, port)
                handle.metadata["ssh_host"] = host
                handle.metadata["ssh_port"] = port
                cost_hr = pod.get("costPerHr")
                if isinstance(cost_hr, (int, float)) and cost_hr > 0:
                    handle.cost_per_hour = float(cost_hr)
                self._acquire_ssh_client(handle, connect_retries=5, deadline=deadline)
                return handle
            remaining = deadline - self._now()
            if remaining <= 0:
                break
            if self._wait_or_evicted(slot, min(poll_interval_s, remaining)):
                raise BackendError(f"Pod {handle.instance_id} was terminated")
        raise BackendTimeoutError(f"Pod {handle.instance_id} did not become SSH-ready within {timeout_s}s")

    def is_alive(self, handle: InstanceHandle) -> bool:
        try:
            pod = self._get_pod(handle.instance_id, retries=2)
        except Exception:
            # Fail open on transient network blips so live pods are not falsely declared preempted.
            return True
        if pod is None:
            return False
        return self._pod_status(pod) not in TERMINAL_POD_STATES

    def heartbeat(self, handle: InstanceHandle) -> None:
        with self._pool_guard:
            slot = self._ssh_pool.get(handle.instance_id)
        if slot is None:
            return
        client = slot.client
        if client is None:
            return
        try:
            transport = client.get_transport()
            if transport is not None and transport.is_active():
                transport.send_ignore()
        except Exception:
            pass

    def _exec_bytes(
        self,
        handle: InstanceHandle,
        cmd: str,
        *,
        timeout_s: int = 300,
        env: dict[str, str] | None = None,
        retries: int = 4,
    ) -> tuple[bytes, bytes, int]:
        paramiko = self._ensure_paramiko()
        wrapped = self._with_pod_env(cmd, env=env)
        last_exc: Exception | None = None

        for attempt in range(max(1, retries)):
            client = self._acquire_ssh_client(handle)
            try:
                _, stdout, stderr = client.exec_command(wrapped, timeout=timeout_s)
                stdout.channel.settimeout(timeout_s)
                stderr.channel.settimeout(timeout_s)

                err_chunks: list[bytes] = []
                err_exc: list[BaseException] = []

                def _drain_stderr() -> None:
                    try:
                        err_chunks.append(stderr.read())
                    except BaseException as exc:
                        err_exc.append(exc)

                t = threading.Thread(target=_drain_stderr, daemon=True)
                t.start()
                try:
                    out_bytes = stdout.read()
                except (TimeoutError, socket.timeout) as exc:
                    try:
                        stdout.channel.close()
                    except Exception:
                        pass
                    t.join(timeout=5)
                    raise BackendTimeoutError(f"Command timed out after {timeout_s}s on {handle.instance_id}") from exc
                except BaseException:
                    try:
                        stdout.channel.close()
                    except Exception:
                        pass
                    t.join(timeout=5)
                    raise

                t.join(timeout=5)
                if err_exc:
                    exc0 = err_exc[0]
                    if isinstance(exc0, (TimeoutError, socket.timeout)):
                        raise BackendTimeoutError(
                            f"Command stderr timed out after {timeout_s}s on {handle.instance_id}"
                        ) from exc0
                    raise exc0

                exit_code = int(stdout.channel.recv_exit_status())
                return out_bytes, b"".join(err_chunks), exit_code
            except BackendTimeoutError:
                raise
            except (
                paramiko.SSHException,
                EOFError,
                ConnectionResetError,
                BrokenPipeError,
                OSError,
            ) as exc:
                if isinstance(exc, (TimeoutError, socket.timeout)):
                    raise BackendTimeoutError(
                        f"Command timed out after {timeout_s}s on {handle.instance_id}"
                    ) from exc
                last_exc = exc
                self._invalidate_ssh_client(handle, client)
                if attempt < retries - 1:
                    self._sleep(min(2**attempt, 10))
                    continue
                raise BackendError(f"SSH exec failed on {handle.instance_id}: {exc}") from exc

        raise BackendError(f"SSH exec failed on {handle.instance_id}: {last_exc}")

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
        *,
        read_timeout_s: int = 20,
    ) -> int | None:
        paramiko = self._ensure_paramiko()
        log_dir = posixpath.dirname(log_path) or "."
        pid_dir = posixpath.dirname(pid_path) or "."
        launch = (
            f"mkdir -p {shlex.quote(log_dir)} {shlex.quote(pid_dir)} && "
            f"nohup setsid sh -c {shlex.quote(cmd)} "
            f"> {shlex.quote(log_path)} 2>&1 < /dev/null & "
            f"pid=$!; printf '%s\\n' \"$pid\" > {shlex.quote(pid_path)}; printf '%s\\n' \"$pid\""
        )
        wrapped = self._with_pod_env(launch, env=env)
        last_exc: Exception | None = None
        for attempt in range(2):
            client = self._acquire_ssh_client(handle)
            try:
                _, stdout, _ = client.exec_command(wrapped, timeout=read_timeout_s)
                stdout.channel.settimeout(read_timeout_s)
                try:
                    line = stdout.readline()
                finally:
                    try:
                        stdout.channel.close()
                    except Exception:
                        pass
                raw_pid = line.decode("utf-8", errors="replace").strip() if isinstance(line, bytes) else str(line).strip()
                return int(raw_pid) if raw_pid.isdigit() else None
            except (paramiko.SSHException, EOFError, ConnectionResetError, BrokenPipeError, OSError) as exc:
                last_exc = exc
                self._invalidate_ssh_client(handle, client)
                if attempt == 0:
                    self._sleep(1.0)
                    continue
                raise BackendError(f"spawn_detached failed on {handle.instance_id}: {exc}") from exc
        raise BackendError(f"spawn_detached failed on {handle.instance_id}: {last_exc}")

    @staticmethod
    def _sftp_mkdir_p(sftp, remote_dir: str) -> None:
        if not remote_dir or remote_dir in ("/", "."):
            return
        parts = remote_dir.split("/")
        cur = "/" if remote_dir.startswith("/") else ""
        for part in parts:
            if not part:
                continue
            cur = posixpath.join(cur, part) if cur else part
            try:
                sftp.stat(cur)
            except OSError:
                try:
                    sftp.mkdir(cur)
                except OSError:
                    # Directory may have been created concurrently.
                    pass

    def upload_bytes(
        self,
        handle: InstanceHandle,
        data: bytes,
        remote_path: str,
        mode: int | None = None,
        *,
        retries: int = 5,
    ) -> None:
        paramiko = self._ensure_paramiko()
        last_exc: Exception | None = None
        for attempt in range(max(1, retries)):
            client = self._acquire_ssh_client(handle)
            sftp = None
            try:
                sftp = client.open_sftp()
                parent = posixpath.dirname(remote_path)
                if parent:
                    self._sftp_mkdir_p(sftp, parent)
                with sftp.open(remote_path, "wb") as fh:
                    # Set restrictive permissions before writing secret bytes.
                    if mode is not None:
                        sftp.chmod(remote_path, mode)
                    fh.write(data)
                if mode is not None:
                    sftp.chmod(remote_path, mode)
                return
            except OSError as exc:
                if getattr(exc, "errno", None) in _DETERMINISTIC_ERRNOS:
                    raise
                last_exc = exc
                self._invalidate_ssh_client(handle, client)
                if attempt < retries - 1:
                    self._sleep(min(2**attempt, 10))
                    continue
                raise BackendError(f"SFTP upload failed for {remote_path}: {exc}") from exc
            except (paramiko.SSHException, EOFError) as exc:
                last_exc = exc
                self._invalidate_ssh_client(handle, client)
                if attempt < retries - 1:
                    self._sleep(min(2**attempt, 10))
                    continue
                raise BackendError(f"SFTP upload failed for {remote_path}: {exc}") from exc
            finally:
                if sftp is not None:
                    try:
                        sftp.close()
                    except Exception:
                        pass
        raise BackendError(f"SFTP upload failed for {remote_path}: {last_exc}")

    def download_bytes(
        self,
        handle: InstanceHandle,
        remote_path: str,
        *,
        retries: int = 5,
    ) -> bytes:
        paramiko = self._ensure_paramiko()
        last_exc: Exception | None = None
        for attempt in range(max(1, retries)):
            client = self._acquire_ssh_client(handle)
            sftp = None
            try:
                sftp = client.open_sftp()
                with sftp.open(remote_path, "rb") as fh:
                    return fh.read()
            except FileNotFoundError:
                raise
            except OSError as exc:
                err_no = getattr(exc, "errno", None)
                if err_no == errno.ENOENT:
                    raise FileNotFoundError(remote_path) from exc
                if err_no in _DETERMINISTIC_ERRNOS:
                    raise
                last_exc = exc
                self._invalidate_ssh_client(handle, client)
                if attempt < retries - 1:
                    self._sleep(min(2**attempt, 10))
                    continue
                raise BackendError(f"SFTP download failed for {remote_path}: {exc}") from exc
            except (paramiko.SSHException, EOFError) as exc:
                last_exc = exc
                self._invalidate_ssh_client(handle, client)
                if attempt < retries - 1:
                    self._sleep(min(2**attempt, 10))
                    continue
                raise BackendError(f"SFTP download failed for {remote_path}: {exc}") from exc
            finally:
                if sftp is not None:
                    try:
                        sftp.close()
                    except Exception:
                        pass
        raise BackendError(f"SFTP download failed for {remote_path}: {last_exc}")

    def tail_log(
        self,
        handle: InstanceHandle,
        log_path: str,
        offset_bytes: int = 0,
        *,
        max_bytes: int = 1_048_576,
    ) -> LogChunk:
        offset = max(0, int(offset_bytes))
        cmd = f"tail -c +{offset + 1} {shlex.quote(log_path)} 2>/dev/null | head -c {int(max_bytes)} || true"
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

    def terminate(
        self,
        handle: InstanceHandle,
        *,
        retries: int = 5,
        verify: bool = True,
        verify_timeout_s: float = 120.0,
        poll_interval_s: float = 5.0,
    ) -> bool:
        self._evict_ssh_slot(handle.instance_id)
        pod_id = handle.instance_id

        delete_sent = False
        for attempt in range(max(1, retries)):
            try:
                resp = self._http.delete(
                    f"{self.rest_url}/pods/{pod_id}",
                    headers=self._auth_headers(),
                )
                if resp.status_code == 404:
                    return True
                if 200 <= resp.status_code < 300:
                    delete_sent = True
                    break
                log.warning("RunPod DELETE /pods/%s returned %s", pod_id, resp.status_code)
            except Exception as exc:
                log.warning("RunPod DELETE /pods/%s error: %s", pod_id, exc)
            if attempt < retries - 1:
                self._sleep(min(2**attempt, 30))

        if not verify:
            return delete_sent

        deadline = self._now() + float(verify_timeout_s)
        while self._now() < deadline:
            try:
                pod = self._get_pod(pod_id, retries=1)
                if pod is None or self._pod_status(pod) in TERMINAL_POD_STATES:
                    return True
            except Exception:
                pass
            try:
                resp = self._http.delete(
                    f"{self.rest_url}/pods/{pod_id}",
                    headers=self._auth_headers(),
                )
                if resp.status_code == 404:
                    return True
            except Exception:
                pass
            remaining = deadline - self._now()
            if remaining <= 0:
                break
            self._sleep(min(poll_interval_s, remaining))

        log.error("Could not confirm termination of RunPod pod %s. Check %s", pod_id, CONSOLE_URL)
        return False

    def work_root(self, handle: InstanceHandle) -> str:
        return REMOTE_WORK_ROOT

    def bootstrap(self, handle: InstanceHandle) -> bool:
        probe = (
            "for p in python python3 python3.12 python3.11 python3.10; do "
            "if command -v $p >/dev/null 2>&1 && $p -c 'import torch' >/dev/null 2>&1; then "
            "command -v $p; exit 0; fi; done; command -v python3 || command -v python"
        )
        py_res = self.exec(handle, probe, timeout_s=60)
        py = (py_res.stdout.strip().splitlines() or ["python"])[-1].strip() or "python"
        handle.metadata["remote_python"] = py

        baked_check = self.exec(handle, f"test -d {BAKED_OPT_DIR}", timeout_s=30)
        is_baked = baked_check.code == 0 or "blockquant" in (handle.metadata.get("image") or "").lower()

        min_ver = repr(MIN_EXLLAMAV3)
        health_cmd = (
            f"{shlex.quote(py)} -c \""
            "import sys, importlib.metadata as md, torch, exllamav3; "
            "v = md.version('exllamav3'); "
            "parts = tuple(int(x) for x in v.split('+')[0].split('.')[:3] if x.isdigit()); "
            f"sys.exit(7) if parts < {min_ver} else None; "
            "print(torch.cuda.get_device_name(0))\""
        )

        if is_baked:
            chk = self.exec(handle, health_cmd, timeout_s=90)
            if chk.code != 0:
                return False
            self.exec(
                handle,
                f"{shlex.quote(py)} -c 'import hf_transfer' >/dev/null 2>&1 || "
                f"{shlex.quote(py)} -m pip install -q hf_transfer",
                timeout_s=180,
            )
            return True

        marker_res = self.exec(handle, f"test -f {BOOTSTRAP_MARKER}", timeout_s=30)
        if marker_res.code != 0:
            install_cmd = (
                f"{shlex.quote(py)} -m pip install -q --upgrade pip huggingface_hub hf_transfer datasets && "
                f"touch {BOOTSTRAP_MARKER}"
            )
            inst = self.exec(handle, install_cmd, timeout_s=600)
            if inst.code != 0:
                return False

        chk = self.exec(handle, health_cmd, timeout_s=90)
        return chk.code == 0

    def close(self) -> None:
        with self._pool_guard:
            slots = list(self._ssh_pool.values())
            self._ssh_pool.clear()
        for slot in slots:
            with slot.lock:
                if slot.client is not None:
                    try:
                        slot.client.close()
                    except Exception:
                        pass
                    slot.client = None
                slot.endpoint = None
        if self._owns_http_client:
            try:
                self._http.close()
            except Exception:
                pass
