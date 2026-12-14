"""GPU catalog loading, RunPod card ranking, KL-split planning, and pod selection."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

from blockquant.planner.sizing import (
    DEFAULT_DONOR_BPW,
    MIN_VRAM_GB,
    kl_min_vram,
    vram_floor,
)
from blockquant.providers.runpod.pricing import UNKNOWN_PRICE

GPU_TABLE_PATH = Path(__file__).resolve().parents[3] / "gpu_table.json"

FALLBACK_DEPTH = 4
DEFAULT_CATBENCH_MAX_PRICE_USD = 2.60


@lru_cache(maxsize=4)
def load_gpu_table(path: Path | None = None) -> dict[str, Any]:
    target = Path(path) if path is not None else GPU_TABLE_PATH
    return json.loads(target.read_text(encoding="utf-8"))


def is_excluded_gpu(gpu_id: str) -> bool:
    if not gpu_id or gpu_id == "unknown" or "MIG" in gpu_id:
        return True
    table = load_gpu_table()
    exc = table.get("exclude") or {}
    substrings = list(exc.get("no_kernels") or []) + list(exc.get("non_cuda") or [])
    if any(s in gpu_id for s in substrings):
        return True
    if gpu_id in set(exc.get("weak") or []):
        return True
    return False


def static_price(gpu_id: str) -> float:
    card = (load_gpu_table().get("cards") or {}).get(gpu_id) or {}
    price = card.get("price")
    return float(price) if isinstance(price, (int, float)) and price > 0 else UNKNOWN_PRICE


def convert_speed(gpu_id: str) -> float:
    card = (load_gpu_table().get("cards") or {}).get(gpu_id) or {}
    speed = card.get("speed")
    return float(speed) if isinstance(speed, (int, float)) and speed > 0 else 1.0


def recommend_max_price_per_gpu(size_gb: float | None, sc: bool = False) -> float:
    gb = float(size_gb or 0.0)
    if sc:
        if gb > 40:
            return 4.20
        if gb > 20:
            return 2.65
        return 1.25
    if gb > 40:
        return 2.65
    if gb > 20:
        return 1.50
    return 1.00


def pod_price_cap(
    max_price: float | None,
    size_gb: float | None,
    gpu_count: int = 1,
    sc: bool = False,
) -> float:
    if max_price is not None and max_price > 0:
        return float(max_price)
    return round(recommend_max_price_per_gpu(size_gb, sc=sc) * max(1, int(gpu_count)), 4)


def rank_cards(gpus: list[dict[str, Any]], min_vram_gb: int) -> list[dict[str, Any]]:
    eligible = [
        g
        for g in gpus
        if not is_excluded_gpu(str(g.get("id") or ""))
        and int(g.get("memoryInGb") or 0) >= int(min_vram_gb)
    ]
    return sorted(
        eligible,
        key=lambda g: (
            static_price(str(g.get("id") or "")) / convert_speed(str(g.get("id") or "")),
            -int(g.get("memoryInGb") or 0),
        ),
    )


def kl_split_saving(
    gpus: list[dict[str, Any]],
    size_gb: float | None,
    kl_floor: int,
    min_vram: int,
    is_moe: bool,
    n_variants: int = 1,
) -> float:
    """Estimated USD saved by converting on the cheapest card and running KL on a big card."""
    gb = float(size_gb or 0.0)
    if gb <= 0 or kl_floor <= min_vram:
        return 0.0
    small_cards = rank_cards(gpus, min_vram)
    big_cards = rank_cards(gpus, kl_floor)
    if not small_cards or not big_cards:
        return 0.0
    small_id = str(small_cards[0]["id"])
    big_id = str(big_cards[0]["id"])
    if small_id == big_id:
        return 0.0

    table = load_gpu_table()
    n = max(1, int(n_variants))
    convert = gb * float(table["base_min_per_gb"]) / 60.0 * (float(table["moe_factor"]) if is_moe else 1.0)
    overhead = 0.08 + gb / 3600.0
    kl = 0.03 * n
    whole = (overhead + n * convert / convert_speed(big_id) + kl) * static_price(big_id)
    split = (overhead + n * convert / convert_speed(small_id)) * static_price(small_id) + (
        overhead + kl
    ) * static_price(big_id)
    return whole - split


def plan_kl_split(
    gpus: list[dict[str, Any]],
    *,
    size_gb: float = 0.0,
    is_moe: bool = False,
    sc: bool = False,
    kl: bool = True,
    gpu_count: int = 1,
    split_enabled: bool = True,
    min_vram: int = MIN_VRAM_GB,
    n_variants: int = 1,
    streaming_kl: bool = True,
) -> dict[str, Any] | None:
    if streaming_kl or not split_enabled or sc or not kl or gpu_count != 1 or not size_gb:
        return None
    floor = kl_min_vram(size_gb, MIN_VRAM_GB, gpu_count=1)
    if floor <= min_vram:
        return None
    saving = kl_split_saving(gpus, size_gb, floor, min_vram, is_moe, n_variants=n_variants)
    min_saving = float(load_gpu_table().get("kl_split_min_saving", 0.5))
    if saving >= min_saving:
        return {"floor": floor, "saving": round(saving, 4)}
    return None


def plan_pods(
    gpus: list[dict[str, Any]],
    *,
    size_gb: float = 0.0,
    sc: bool = False,
    kl: bool = True,
    gpu_count: int = 1,
    min_vram: int = MIN_VRAM_GB,
    layers: int | None = None,
    hidden_size: int | None = None,
    is_moe: bool = False,
    donor_bpw: float = DEFAULT_DONOR_BPW,
    streaming_kl: bool = True,
    max_price_per_hour: float | None = None,
) -> list[dict[str, Any]]:
    """Rank RunPod (gpu, cloud, hourly_price) candidates within VRAM and hourly price caps."""
    floor = max(
        int(min_vram),
        vram_floor(
            size_gb=size_gb,
            sc=sc,
            kl=kl,
            gpu_count=gpu_count,
            min_vram=min_vram,
            layers=layers,
            hidden_size=hidden_size,
            is_moe=is_moe,
            donor_bpw=donor_bpw,
            streaming_kl=streaming_kl,
        ),
    )
    cards_ranked = rank_cards(gpus, floor)
    if not cards_ranked and floor > min_vram:
        cards_ranked = rank_cards(gpus, min_vram)
    if max_price_per_hour is not None and float(max_price_per_hour) > 0:
        cap = float(max_price_per_hour)
    else:
        cap = recommend_max_price_per_gpu(size_gb, sc=sc) * max(1, int(gpu_count))

    candidates: list[dict[str, Any]] = []
    for gpu in cards_ranked:
        gid = str(gpu.get("id") or "")
        mem = int(gpu.get("memoryInGb") or 0)
        stock = str((gpu.get("lowestPrice") or {}).get("stockStatus") or "").lower()
        in_stock = stock in ("high", "medium", "low")
        for cloud, field in (("COMMUNITY", "communityPrice"), ("SECURE", "securePrice")):
            raw_price = gpu.get(field)
            if not isinstance(raw_price, (int, float)) or raw_price <= 0:
                continue
            pod_price = round(float(raw_price) * max(1, int(gpu_count)), 4)
            if pod_price > cap:
                continue
            candidates.append(
                {
                    "gpu_type": gid,
                    "gpu_name": str(gpu.get("displayName") or gid),
                    "cloud_type": cloud,
                    "vram_gb": mem,
                    "hourly_usd": pod_price,
                    "speed": convert_speed(gid),
                    "in_stock": in_stock,
                }
            )
    # Stable sort: in-stock candidates first while preserving price/speed rank.
    candidates.sort(key=lambda c: 0 if c["in_stock"] else 1)
    return candidates


def plan_catbench_pods(
    gpus: list[dict[str, Any]],
    *,
    min_vram_gb: int = MIN_VRAM_GB,
    max_price: float = DEFAULT_CATBENCH_MAX_PRICE_USD,
) -> list[dict[str, Any]]:
    """Rank single-GPU RunPod candidates cheapest-first for bandwidth-bound CatBench runs."""
    cap = float(max_price or DEFAULT_CATBENCH_MAX_PRICE_USD)
    candidates: list[dict[str, Any]] = []
    for gpu in gpus:
        gid = str(gpu.get("id") or "")
        mem = int(gpu.get("memoryInGb") or 0)
        if is_excluded_gpu(gid) or mem < int(min_vram_gb):
            continue
        stock = str((gpu.get("lowestPrice") or {}).get("stockStatus") or "").lower()
        in_stock = stock in ("high", "medium", "low")
        for cloud, field in (("COMMUNITY", "communityPrice"), ("SECURE", "securePrice")):
            raw_price = gpu.get(field)
            if not isinstance(raw_price, (int, float)) or raw_price <= 0:
                continue
            hourly = round(float(raw_price), 4)
            if hourly > cap:
                continue
            candidates.append(
                {
                    "gpu_type": gid,
                    "gpu_name": str(gpu.get("displayName") or gid),
                    "cloud_type": cloud,
                    "vram_gb": mem,
                    "hourly_usd": hourly,
                    "speed": convert_speed(gid),
                    "in_stock": in_stock,
                }
            )
    candidates.sort(
        key=lambda c: (
            0 if c["in_stock"] else 1,
            c["hourly_usd"],
            0 if c["cloud_type"] == "COMMUNITY" else 1,
            -c["vram_gb"],
        )
    )
    return candidates
