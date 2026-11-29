"""RunPod GPU catalogue lookups: price and max cards per pod."""
from __future__ import annotations

import json
from pathlib import Path

_TABLE = json.loads((Path(__file__).resolve().parents[4] / "gpu_table.json").read_text())
STATIC_PRICES = {g: c["price"] for g, c in _TABLE["cards"].items() if "price" in c}

# Fail-closed hourly fallback for unlisted GPUs so price caps never admit an expensive unknown card.
UNKNOWN_PRICE = 9.99


def extract_gpu_price(gpu: dict | None, cloud_type: str) -> float | None:
    """Extract hourly per-GPU USD price from a RunPod GPU record without SDK state."""
    if not isinstance(gpu, dict):
        return None
    ct = (cloud_type or "ALL").strip().upper()
    if ct == "SECURE":
        price = gpu.get("securePrice")
    elif ct == "COMMUNITY":
        price = gpu.get("communityPrice")
    else:
        price = gpu.get("communityPrice") or gpu.get("securePrice")
        if not price:
            lowest_price = gpu.get("lowestPrice")
            if isinstance(lowest_price, dict):
                price = lowest_price.get("uninterruptablePrice")
    if isinstance(price, (int, float)) and price > 0:
        return float(price)
    return None


def extract_max_gpu_count(gpu: dict | None) -> int | None:
    """Extract maxGpuCount from a RunPod GPU record without SDK state."""
    if not isinstance(gpu, dict):
        return None
    n = gpu.get("maxGpuCount")
    return int(n) if isinstance(n, int) and n > 0 else None


def lookup_live_price(runpod_sdk, api_key: str, gpu_type: str, cloud_type: str) -> float | None:
    runpod_sdk.api_key = api_key
    gpu = runpod_sdk.get_gpu(gpu_type)
    return extract_gpu_price(gpu, cloud_type)


def static_price(gpu_type: str) -> float:
    return STATIC_PRICES.get(gpu_type, UNKNOWN_PRICE)


def lookup_max_gpu_count(runpod_sdk, api_key: str, gpu_type: str) -> int | None:
    """Most of this card RunPod will put in a single pod, or None when the lookup fails."""
    runpod_sdk.api_key = api_key
    gpu = runpod_sdk.get_gpu(gpu_type)
    return extract_max_gpu_count(gpu)
