"""ComputeBackend registry."""
from __future__ import annotations

from blockquant.providers.base import (
    BackendCapabilities,
    BackendError,
    BackendTimeoutError,
    BootstrapError,
    CancelledRun,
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


def get_backend(name: str, **kwargs) -> ComputeBackend:
    """Instantiate a ComputeBackend by name."""
    norm = (name or "").strip().lower()
    if norm == "runpod":
        from blockquant.providers.runpod.backend import RunPodBackend

        return RunPodBackend(**kwargs)
    if norm == "colab":
        from blockquant.providers.colab.backend import ColabBackend

        return ColabBackend(**kwargs)
    if norm == "colab_cli":
        from blockquant.providers.colab.cli_backend import ColabCliBackend

        return ColabCliBackend(**kwargs)
    raise ValueError(f"Unknown compute backend: {name!r}. Available: runpod, colab, colab_cli")


__all__ = [
    "BackendCapabilities",
    "BackendError",
    "BackendTimeoutError",
    "BootstrapError",
    "CancelledRun",
    "CapacityError",
    "ComputeBackend",
    "ComputeSpec",
    "ExecResult",
    "InstanceHandle",
    "LogChunk",
    "PreemptedRun",
    "QuotaExhaustedError",
    "QuotaStatus",
    "get_backend",
]
