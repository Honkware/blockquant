"""Provider and ComputeBackend abstract base classes.

Defines both the legacy ``Provider`` surface (retained for compatibility until
legacy launchers are retired) and the transport-agnostic ``ComputeBackend``
contract shared by RunPod, Google Colab, and orchestrator services.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


class Provider(ABC):
    name: str = ""

    # Lifecycle: every backend must implement these three.

    @abstractmethod
    def launch(self, config: dict) -> str:
        """Launch the compute instance. Returns an instance_id."""
        ...

    @abstractmethod
    def terminate(self, instance_id: str) -> None:
        """Release the instance. Must be safe to call on a dead instance."""
        ...

    @abstractmethod
    def run(self, instance_id: str, command: str) -> dict:
        """Execute a shell command on the instance.

        Returns a dict with keys ``stdout``, ``stderr``, ``code``.
        """
        ...

    # Optional hooks: defaults are safe no-ops regardless of backend.

    def wait_for_active(self, instance_id: str) -> dict:
        """Block until the instance is reachable. Default: assume ready."""
        return {"status": "active", "id": instance_id}

    def bootstrap(self, instance_id: str) -> bool:
        """Install dependencies on the instance. Default: nothing to do."""
        return True

    def run_pipeline(
        self,
        instance_id: str,
        model_id: str,
        format: str,
        variants: list[str],
        hf_token: str = "",
        hf_org: str = "",
        head_bits: int | None = None,
        subfolder: str = "",
        codebook: str = "mul1",
    ) -> dict:
        """Kick off the remote quantization. Default: not supported."""
        raise NotImplementedError(
            f"{self.__class__.__name__} does not support run_pipeline()"
        )

    def get_progress(self, instance_id: str, lines: int = 15, raw: bool = False) -> str:
        """Return the tail of the remote progress log. Default: empty."""
        return ""

    def pod_is_gone(self, instance_id: str) -> bool:
        """True when the instance no longer exists or reached a terminal state."""
        return False

    def is_pipeline_running(self, instance_id: str) -> bool:
        """True while the remote pipeline process is alive. Default: False."""
        return False

    def sync_outputs(
        self,
        instance_id: str,
        local_dir: Path,
        remote_rel_path: str = "",
    ) -> list[Path]:
        """Pull outputs back to the local workspace. Default: no-op."""
        return []

    def get_result(self) -> dict | None:
        """Return parsed result metadata from the most recent run_pipeline."""
        return None

    def get_cost_per_hour(self) -> float:
        """Hourly USD rate for the whole instance (all attached GPUs). Default: 0.0."""
        return 0.0


class BackendError(RuntimeError):
    """Base error for compute backend control-plane and transport failures."""


class QuotaExhaustedError(BackendError):
    """Raised when account balance, compute units, or pool capacity is exhausted."""


class CapacityError(BackendError):
    """Raised when the requested GPU type, count, or cloud pool has no stock or exceeds caps."""


class BackendTimeoutError(BackendError, TimeoutError):
    """Raised when provisioning readiness or remote execution times out."""


class BootstrapError(BackendError):
    """Raised when remote runtime bootstrap or health checks fail."""


class PreemptedRun(BackendError):
    """Raised when an instance terminates or vanishes before workload completion."""

    def __init__(
        self,
        message: str = "Compute instance preempted before completion",
        *,
        handle: InstanceHandle | None = None,
        last_offset: int = 0,
    ) -> None:
        super().__init__(message)
        self.handle = handle
        self.last_offset = last_offset


class CancelledRun(BackendError):
    """Raised when a run is stopped due to user or control-plane cancellation."""


@dataclass(frozen=True)
class BackendCapabilities:
    name: str
    max_gpu_count: int
    supports_ssh: bool
    supports_spot_resume: bool
    supports_disk_sizing: bool
    gpu_tiers: tuple[str, ...]
    billing_unit: str


@dataclass(frozen=True)
class QuotaStatus:
    provider: str
    available: bool
    unit: str
    balance: float | None = None
    rate_per_hour: float | None = None
    details: dict[str, Any] = field(default_factory=dict)


@dataclass
class ComputeSpec:
    job_id: str
    run_id: str
    gpu_type: str | None = None
    gpu_count: int = 1
    min_vram_gb: int = 24
    min_disk_gb: int = 120
    min_ram_gb: int = 16
    cloud_type: str = "ALL"
    max_price_per_hour: float | None = None
    image: str | None = None
    env: dict[str, str] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class InstanceHandle:
    backend: str
    instance_id: str
    gpu_type: str
    gpu_count: int = 1
    vram_gb: int = 0
    cost_per_hour: float = 0.0
    account_id: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExecResult:
    stdout: str
    stderr: str
    code: int


@dataclass(frozen=True)
class LogChunk:
    text: str
    next_offset: int


class ComputeBackend(ABC):
    name: str = ""

    @abstractmethod
    def capabilities(self) -> BackendCapabilities:
        ...

    @abstractmethod
    def quota_status(self) -> QuotaStatus:
        ...

    @abstractmethod
    def provision(self, spec: ComputeSpec) -> InstanceHandle:
        ...

    @abstractmethod
    def wait_ready(self, handle: InstanceHandle, timeout_s: int = 600) -> InstanceHandle:
        ...

    @abstractmethod
    def is_alive(self, handle: InstanceHandle) -> bool:
        ...

    @abstractmethod
    def heartbeat(self, handle: InstanceHandle) -> None:
        ...

    @abstractmethod
    def exec(
        self,
        handle: InstanceHandle,
        cmd: str,
        timeout_s: int = 300,
        env: dict[str, str] | None = None,
    ) -> ExecResult:
        ...

    @abstractmethod
    def spawn_detached(
        self,
        handle: InstanceHandle,
        cmd: str,
        log_path: str,
        pid_path: str,
        env: dict[str, str] | None = None,
    ) -> int | None:
        ...

    @abstractmethod
    def upload_bytes(
        self,
        handle: InstanceHandle,
        data: bytes,
        remote_path: str,
        mode: int | None = None,
    ) -> None:
        ...

    @abstractmethod
    def download_bytes(self, handle: InstanceHandle, remote_path: str) -> bytes:
        ...

    @abstractmethod
    def tail_log(
        self,
        handle: InstanceHandle,
        log_path: str,
        offset_bytes: int = 0,
    ) -> LogChunk:
        ...

    @abstractmethod
    def terminate(self, handle: InstanceHandle) -> bool:
        ...

    def bootstrap(self, handle: InstanceHandle) -> bool:
        """Prepare runtime dependencies on the instance. Default: ready as-is."""
        return True

    def work_root(self, handle: InstanceHandle) -> str:
        """Return default working root directory for this backend."""
        return "/quant"

    def cooldown_account(
        self,
        account_id: str,
        duration_s: float,
        *,
        reason: str = "",
    ) -> None:
        """Place a provider pool account in cooldown after preemption or quota loss."""
        return None

    def close(self) -> None:
        """Release any backend-owned HTTP or transport pools."""
        return None

    def __enter__(self) -> ComputeBackend:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

