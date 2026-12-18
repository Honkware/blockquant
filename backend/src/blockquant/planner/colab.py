"""Single source of truth for Google Colab hardware caps and job eligibility."""
from __future__ import annotations

from typing import Any

from blockquant.planner.sizing import (
    DEFAULT_DONOR_BPW,
    MIN_VRAM_GB,
    estimate_params_b_from_size,
    recommend_container_disk_gb,
    recommend_min_ram_gb,
    vram_floor,
)

COLAB_MAX_GPU_COUNT = 1
COLAB_L4_MAX_PARAMS_B = 14.0
COLAB_A100_MAX_PARAMS_B = 40.0
COLAB_A100_MAX_MOE_PARAMS_B = 20.0
COLAB_MAX_VRAM_GB = 80
COLAB_MAX_DISK_GB = 200
COLAB_MAX_RAM_GB = 83
COLAB_GPU_PROFILES: dict[str, dict[str, Any]] = {
    "L4": {
        "gpu_type": "NVIDIA L4",
        "gpu_name": "NVIDIA L4",
        "vram_gb": 24,
        "max_disk_gb": 170,
        "max_ram_gb": 53,
        "speed": 0.7,
        "max_params_b": COLAB_L4_MAX_PARAMS_B,
        "max_moe_params_b": COLAB_L4_MAX_PARAMS_B,
    },
    "A100": {
        "gpu_type": "NVIDIA A100-SXM4-40GB",
        "gpu_name": "NVIDIA A100 40GB",
        "vram_gb": 40,
        "max_disk_gb": 200,
        "max_ram_gb": 83,
        "speed": 1.1,
        "max_params_b": COLAB_A100_MAX_PARAMS_B,
        "max_moe_params_b": COLAB_A100_MAX_MOE_PARAMS_B,
    },
    "H100": {
        "gpu_type": "NVIDIA H100 80GB HBM3",
        "gpu_name": "NVIDIA H100 80GB",
        "vram_gb": 80,
        "max_disk_gb": 200,
        "max_ram_gb": 83,
        "speed": 2.5,
        "max_params_b": None,
        "max_moe_params_b": None,
    },
}


def exceeds_l4_model_cap(params_b: Any, size_gb: Any) -> bool:
    if params_b is not None:
        try:
            pb = float(params_b)
            if pb > 0:
                return pb > COLAB_L4_MAX_PARAMS_B
        except (TypeError, ValueError):
            pass
    if size_gb is not None:
        try:
            if float(size_gb) > COLAB_L4_MAX_PARAMS_B * 2.0:
                return True
        except (TypeError, ValueError):
            pass
    return False


def exceeds_a100_model_cap(params_b: Any, size_gb: Any, *, is_moe: bool = False) -> bool:
    cap = COLAB_A100_MAX_MOE_PARAMS_B if is_moe else COLAB_A100_MAX_PARAMS_B
    if params_b is not None:
        try:
            pb = float(params_b)
            if pb > 0:
                return pb > cap
        except (TypeError, ValueError):
            pass
    if size_gb is not None:
        try:
            if float(size_gb) > cap * 2.0:
                return True
        except (TypeError, ValueError):
            pass
    return False


def evaluate_colab_eligibility(
    *,
    model_id: str = "",
    size_gb: float = 0.0,
    params_b: float | None = None,
    gpu_count: int = 1,
    min_vram: int = MIN_VRAM_GB,
    min_disk_gb: int | None = None,
    min_ram_gb: int | None = None,
    sc: bool = False,
    kl: bool = True,
    variants: list[str] | None = None,
    is_moe: bool = False,
    layers: int | None = None,
    hidden_size: int | None = None,
    vocab_size: int | None = None,
    donor_bpw: float = DEFAULT_DONOR_BPW,
    colab_pool: Any | None = None,
    colab_backend: Any | None = None,
) -> dict[str, Any]:
    """Determine whether a job fits Google Colab hardware caps and has an eligible pool account."""
    if int(gpu_count) > COLAB_MAX_GPU_COUNT:
        return {
            "eligible": False,
            "reason": f"Colab supports single-GPU runtimes only (requested gpu_count={gpu_count})",
        }

    req_vram = vram_floor(
        size_gb=size_gb,
        sc=sc,
        kl=kl,
        gpu_count=1,
        min_vram=min_vram,
        layers=layers,
        hidden_size=hidden_size,
        is_moe=is_moe,
        donor_bpw=donor_bpw,
        streaming_kl=True,
    )
    eff_variants = list(variants or ["4.0"])
    if min_disk_gb is not None:
        req_disk = int(min_disk_gb)
        shard_streaming = False
        compact_compile = False
    else:
        full_disk = recommend_container_disk_gb(
            size_gb,
            eff_variants,
            vocab_size=vocab_size,
            sc=sc,
            floor_gb=50,
            shard_streaming=False,
            compact_compile=False,
        )
        if full_disk <= COLAB_MAX_DISK_GB:
            req_disk = full_disk
            shard_streaming = False
            compact_compile = False
        else:
            req_disk = recommend_container_disk_gb(
                size_gb,
                eff_variants,
                vocab_size=vocab_size,
                sc=sc,
                floor_gb=50,
                shard_streaming=True,
                compact_compile=True,
            )
            shard_streaming = True
            compact_compile = True

    req_ram = (
        int(min_ram_gb)
        if min_ram_gb is not None
        else recommend_min_ram_gb(
            size_gb,
            sc=sc,
            layers=layers,
            hidden_size=hidden_size,
            is_moe=is_moe,
        )
    )
    eff_params_b = estimate_params_b_from_size(size_gb, params_b)

    if req_vram > COLAB_MAX_VRAM_GB:
        return {
            "eligible": False,
            "reason": f"Required VRAM ({req_vram} GB) exceeds Colab single-GPU cap ({COLAB_MAX_VRAM_GB} GB)",
        }
    if req_disk > COLAB_MAX_DISK_GB:
        return {
            "eligible": False,
            "reason": f"Required disk ({req_disk} GB) exceeds Colab disk cap ({COLAB_MAX_DISK_GB} GB)",
        }
    if req_ram > COLAB_MAX_RAM_GB:
        return {
            "eligible": False,
            "reason": f"Required host RAM ({req_ram} GB) exceeds Colab High-RAM cap ({COLAB_MAX_RAM_GB} GB)",
        }

    chosen_tier: str | None = None
    for tier_name in ("L4", "A100", "H100"):
        prof = COLAB_GPU_PROFILES[tier_name]
        if req_vram > prof["vram_gb"]:
            continue
        if req_disk > prof["max_disk_gb"]:
            continue
        if req_ram > prof["max_ram_gb"]:
            continue
        cap_b = prof.get("max_moe_params_b") if is_moe else prof.get("max_params_b")
        if cap_b is not None and eff_params_b is not None and eff_params_b > cap_b:
            continue
        chosen_tier = tier_name
        break

    if chosen_tier is None:
        return {
            "eligible": False,
            "reason": "Model requirements exceed all supported Colab GPU profiles (L4, A100, H100)",
        }

    pool_available = False
    pool_reason = "No Colab accounts configured"
    if colab_backend is not None:
        qs = colab_backend.quota_status()
        pool_available = bool(qs.available)
        pool_reason = str((qs.details or {}).get("reason") or "Colab quota unavailable")
    elif colab_pool is not None:
        st = colab_pool.pool_status()
        pool_available = bool(st.get("available"))
        pool_reason = st.get("reason") or pool_reason

    if not pool_available:
        return {"eligible": False, "reason": pool_reason}

    prof = COLAB_GPU_PROFILES[chosen_tier]
    return {
        "eligible": True,
        "colab_tier": chosen_tier,
        "gpu_type": prof["gpu_type"],
        "gpu_name": prof["gpu_name"],
        "vram_gb": prof["vram_gb"],
        "min_vram_gb": req_vram,
        "speed": prof["speed"],
        "min_disk_gb": req_disk,
        "min_ram_gb": req_ram,
        "params_b": eff_params_b,
        "shard_streaming": shard_streaming,
        "compact_compile": compact_compile,
    }
