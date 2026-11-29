"""Unified GPU ranking, VRAM/disk sizing, KL-split planning, cost quoting, and provider routing."""
from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

from blockquant import cards
from blockquant.providers.runpod.pricing import UNKNOWN_PRICE

GPU_TABLE_PATH = Path(__file__).resolve().parents[2] / "gpu_table.json"

MIN_VRAM_GB = 24
MAX_VARIANTS = 12
DONOR_FLOOR_BPW = 6.0
FALLBACK_DEPTH = 4
VRAM_TIERS = (24, 32, 48, 80, 96)

BPW_PRESETS: dict[str, list[str]] = {
    "low": ["2.0", "2.5", "3.0", "3.5"],
    "mid": ["4.0", "4.5", "5.0"],
    "high": ["6.0", "8.0"],
    "ladder": ["2.0", "2.5", "3.0", "3.5", "4.0", "5.0", "6.0"],
}

# Static fallback anchors for offline RunPod duration estimates.
CONVERT_MIN_PER_GB = 31.0 / 15.26
FAST_CARD = {"big": 4.5, "small": 2.0}
SLOW_CARD = {"big": 0.95, "small": 1.0}
CONVERT_H_AT_72GB = 3.7
TRACE_H_REF = 132.7 / 60.0
TRACE_REF_GB = 51.75
TRACE_REF_DONOR_BPW = 4.0
DEFAULT_DONOR_BPW = 6.0


def _parse_donor_bpw(donor_bpw: Any) -> float:
    if donor_bpw is None:
        return DEFAULT_DONOR_BPW
    if isinstance(donor_bpw, str):
        clean = donor_bpw.strip()
        if not clean:
            return DEFAULT_DONOR_BPW
        raw: Any = clean
    else:
        raw = donor_bpw
    try:
        parsed = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid donor_bpw: {donor_bpw!r}") from exc
    if not math.isfinite(parsed) or parsed < 1.0 or parsed > 8.0:
        raise ValueError(f"donor_bpw must be between 1.0 and 8.0, got {donor_bpw!r}")
    return parsed


@lru_cache(maxsize=4)
def load_gpu_table(path: Path | None = None) -> dict[str, Any]:
    target = Path(path) if path is not None else GPU_TABLE_PATH
    return json.loads(target.read_text(encoding="utf-8"))


def expand_variants(raw: str | list[str], *, max_variants: int = MAX_VARIANTS) -> list[str]:
    """Expand preset names or comma-separated bitrates into validated EXL3 variant strings."""
    tokens: list[str] = []
    if isinstance(raw, str):
        parts = [p.strip() for p in raw.split(",") if p.strip()]
    else:
        parts = []
        for item in raw:
            parts.extend(p.strip() for p in str(item).split(",") if p.strip())

    for part in parts:
        preset = BPW_PRESETS.get(part.lower())
        if preset:
            tokens.extend(preset)
        else:
            tokens.append(part)

    if not tokens:
        raise ValueError("variants must contain at least one value")

    seen: set[float] = set()
    out: list[str] = []
    for tok in tokens:
        cleaned = re.sub(r"(?i)\s*bpw$", "", tok.strip()).strip()
        try:
            val = float(cleaned)
        except ValueError as exc:
            raise ValueError(f"Invalid bitrate variant: {tok!r}") from exc
        if not math.isfinite(val) or val < 1.0 or val > 8.0:
            raise ValueError(f"Bitrate variant out of range [1.0, 8.0]: {tok!r}")
        if val not in seen:
            seen.add(val)
            out.append(cards.exl3_variant(val))

    if len(out) > max_variants:
        raise ValueError(f"Too many variants ({len(out)}); maximum allowed is {max_variants}")
    return out


def donor_bitrate_for(target_bpw: float) -> str:
    half = math.ceil(float(target_bpw) * 2.0) / 2.0
    return f"{min(8.0, max(DONOR_FLOOR_BPW, half)):.1f}"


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


def sc_min_vram(size_gb: float | None, floor: int = MIN_VRAM_GB) -> int:
    gb = float(size_gb or 0.0)
    if gb <= 0:
        return int(floor)
    return max(int(floor), int(gb * 1.25) + 1)


def kl_min_vram(size_gb: float | None, floor: int = MIN_VRAM_GB, gpu_count: int = 1) -> int:
    gb = float(size_gb or 0.0)
    if gb <= 0:
        return int(floor)
    need = math.ceil((gb * 1.1 + 3.0) / max(1, int(gpu_count)))
    return max(int(floor), int(need)) if need <= 96 else int(floor)


def vram_floor(
    *,
    size_gb: float = 0.0,
    sc: bool = False,
    kl: bool = True,
    gpu_count: int = 1,
    min_vram: int = MIN_VRAM_GB,
) -> int:
    floor = int(min_vram)
    if sc:
        floor = sc_min_vram(size_gb, floor)
    elif kl:
        floor = kl_min_vram(size_gb, floor, gpu_count=gpu_count)
    return floor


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
) -> dict[str, Any] | None:
    if not split_enabled or sc or not kl or gpu_count != 1 or not size_gb:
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
    max_price_per_hour: float | None = None,
) -> list[dict[str, Any]]:
    """Rank RunPod (gpu, cloud, hourly_price) candidates within VRAM and hourly price caps."""
    floor = max(int(min_vram), vram_floor(size_gb=size_gb, sc=sc, kl=kl, gpu_count=gpu_count, min_vram=min_vram))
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


def convert_hours_on(
    speed: float,
    *,
    size_gb: float = 0.0,
    is_moe: bool = False,
    gpu_count: int = 1,
    kl: bool = True,
) -> dict[str, float]:
    table = load_gpu_table()
    gb = float(size_gb or 16.0)
    scaling = max(1, int(gpu_count)) ** float(table.get("gpu_scaling", 0.79))
    eff_speed = max(0.1, float(speed) * scaling)
    base_h = gb * float(table.get("base_min_per_gb", 1.89)) / 60.0 / eff_speed
    if is_moe:
        base_h *= float(table.get("moe_factor", 3.45))
    overhead = 0.08 + gb / 3600.0 + (0.03 if kl else 0.0)
    mid = base_h + overhead
    return {
        "low": round(max(0.08, mid * 0.75), 2),
        "high": round(max(0.15, mid * 1.35), 2),
    }


def calibration_hours(
    size_gb: float = 0.0,
    *,
    donor_bpw: float = DEFAULT_DONOR_BPW,
    trace_only: bool = False,
) -> dict[str, float]:
    gb = float(size_gb or 16.0)
    trace_h = TRACE_H_REF * (gb / TRACE_REF_GB) * (float(donor_bpw) / TRACE_REF_DONOR_BPW)
    measure_h = 0.0 if trace_only else (trace_h * 0.65)
    total = trace_h + measure_h
    return {
        "low": round(max(0.1, total * 0.7), 2),
        "high": round(max(0.2, total * 1.4), 2),
    }


def pod_runtime_hours(
    *,
    sc: bool = False,
    sc_lite: bool = False,
    size_gb: float = 0.0,
    is_moe: bool = False,
    n_variants: int = 1,
) -> int:
    conv = convert_hours_on(1.0, size_gb=size_gb, is_moe=is_moe)
    total = conv["high"] * max(1, int(n_variants))
    if sc:
        cal = calibration_hours(size_gb, trace_only=sc_lite)
        total += cal["high"]
    return max(4, min(24, int(math.ceil(total * 1.5))))


def recommend_container_disk_gb(
    size_gb: float | None,
    variants: list[str],
    *,
    vocab_size: int | None = None,
    sc: bool = False,
    floor_gb: int = 120,
) -> int:
    """Size local container disk to hold fp16 weights, peak work dir, one output, and optional SC donor."""
    gb = float(size_gb or 0.0)
    if gb <= 0:
        return int(floor_gb)
    max_bpw = max((float(v) for v in variants), default=4.0)
    quant_gb = gb * (max_bpw / 16.0)
    donor_gb = gb * (max(DONOR_FLOOR_BPW, max_bpw) / 16.0) if sc else 0.0
    # Calibration/head overhead grows with vocab size.
    vocab_extra = 10.0 if (vocab_size or 0) > 150_000 else 0.0
    needed = (gb * 1.2) + quant_gb + (gb * 0.35) + donor_gb + 25.0 + vocab_extra
    return max(int(floor_gb), int(math.ceil(needed / 10.0) * 10))


COLAB_MAX_GPU_COUNT = 1
COLAB_L4_MAX_PARAMS_B = 14.0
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
    },
    "A100": {
        "gpu_type": "NVIDIA A100-SXM4-40GB",
        "gpu_name": "NVIDIA A100 40GB",
        "vram_gb": 40,
        "max_disk_gb": 200,
        "max_ram_gb": 83,
        "speed": 1.1,
        "max_params_b": None,
    },
    "H100": {
        "gpu_type": "NVIDIA H100 80GB HBM3",
        "gpu_name": "NVIDIA H100 80GB",
        "vram_gb": 80,
        "max_disk_gb": 200,
        "max_ram_gb": 83,
        "speed": 2.5,
        "max_params_b": None,
    },
}


def recommend_min_ram_gb(size_gb: float | None, *, sc: bool = False) -> int:
    """Estimate minimum host system RAM needed to hold model weights and conversion buffers."""
    gb = float(size_gb or 0.0)
    if gb <= 0:
        return 24 if sc else 16
    if sc:
        return max(24, int(math.ceil(gb * 1.35 + 12.0)))
    return max(16, int(math.ceil(gb * 1.15 + 8.0)))


def estimate_params_b_from_size(
    size_gb: float | None,
    params_b: float | None = None,
) -> float | None:
    """Return explicit params_b when positive, else infer approximate FP16 parameter count."""
    if params_b is not None:
        try:
            val = float(params_b)
            if val > 0:
                return val
        except (TypeError, ValueError):
            pass
    gb = float(size_gb or 0.0)
    if gb > 0:
        return round(gb / 2.0, 2)
    return None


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
    colab_pool: Any | None = None,
    colab_backend: Any | None = None,
) -> dict[str, Any]:
    """Determine whether a job fits Google Colab hardware caps and has an eligible pool account."""
    if int(gpu_count) > COLAB_MAX_GPU_COUNT:
        return {
            "eligible": False,
            "reason": f"Colab supports single-GPU runtimes only (requested gpu_count={gpu_count})",
        }

    req_vram = vram_floor(size_gb=size_gb, sc=sc, kl=kl, gpu_count=1, min_vram=min_vram)
    req_disk = (
        int(min_disk_gb)
        if min_disk_gb is not None
        else recommend_container_disk_gb(size_gb, ["4.0"], sc=sc, floor_gb=50)
    )
    req_ram = int(min_ram_gb) if min_ram_gb is not None else recommend_min_ram_gb(size_gb, sc=sc)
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
        cap_b = prof["max_params_b"]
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
    }



def retry_min_vram(errors: list[str], prev: int | None = None) -> int | None:
    """Bump min_vram to the next VRAM tier when a previous failure indicates OOM."""
    joined = " ".join(errors or []).lower()
    if "out of memory" not in joined and "oom" not in joined:
        return prev
    cur = int(prev or MIN_VRAM_GB)
    for tier in VRAM_TIERS:
        if tier > cur:
            return tier
    return cur


def plan_exl3_targets(
    model_id: str,
    variants: list[str],
    *,
    owner: str = "",
    sc: bool = False,
    sc_lite: bool = False,
    head_bits: int | None = None,
    vision_bits: int | None = None,
    default_vision_bits_val: int | None = None,
    has_vision: bool = False,
    mtp_bits: float | None = None,
    ngram_bits: int | None = None,
    hq: int | None = None,
    inspect_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Resolve target HF repos for each variant and detect already-uploaded repos or conflicts."""
    base_name = model_id.split("/")[-1]
    effective_hq = 2 if (sc_lite and hq is None) else hq
    targets: list[dict[str, Any]] = []
    variants_to_run: list[str] = []
    already_uploaded: list[str] = []
    conflicts: list[dict[str, Any]] = []
    prechecked_repos: dict[str, dict[str, Any]] = {}

    for v in variants:
        eff_hb = head_bits if head_bits is not None else (6 if sc else None)
        eff_vb = vision_bits if vision_bits is not None else (default_vision_bits_val if sc else None)
        name_kw: dict[str, Any] = {}
        if sc:
            name_kw["sc_lite" if sc_lite else "sc"] = True
            name_kw["head_bits"] = eff_hb
            if cards.quantized_vision_bits(eff_vb):
                name_kw["vision_bits"] = cards.quantized_vision_bits(eff_vb)
        elif cards.quantized_vision_bits(vision_bits):
            name_kw["vision_bits"] = cards.quantized_vision_bits(vision_bits)
        if mtp_bits is not None:
            name_kw["mtp_bits"] = mtp_bits
        if ngram_bits is not None:
            name_kw["ngram_bits"] = ngram_bits
        if effective_hq is not None:
            name_kw["hq"] = effective_hq

        slug = cards.exl3_repo_slug(base_name, v, **name_kw)
        repo_id = f"{owner}/{slug}" if owner else slug
        target = {"variant": v, "slug": slug, "repo_id": repo_id, "name_parts": name_kw}
        targets.append(target)

        if inspect_fn is not None and owner:
            chk = inspect_fn(
                owner,
                slug,
                source_model=model_id,
                bpw=v,
                has_vision=has_vision,
                quant_options={"head_bits": eff_hb, "vision_bits": vision_bits},
            )
            prechecked_repos[v] = chk
            if chk.get("exists") and chk.get("settings_match"):
                already_uploaded.append(v)
            elif chk.get("exists"):
                conflicts.append({"variant": v, "repo_id": repo_id, "reason": chk.get("reason")})
                variants_to_run.append(v)
            else:
                variants_to_run.append(v)
        else:
            variants_to_run.append(v)

    return {
        "targets": targets,
        "variants_to_run": variants_to_run,
        "already_uploaded": already_uploaded,
        "conflicts": conflicts,
        "prechecked_repos": prechecked_repos,
    }


def quote_job(
    *,
    model_id: str,
    variants: list[str],
    size_gb: float = 0.0,
    params_b: float | None = None,
    is_moe: bool = False,
    sc: bool = False,
    sc_lite: bool = False,
    needs_donor: bool = False,
    donor_bpw: str | None = None,
    gpu_count: int = 1,
    min_vram: int = MIN_VRAM_GB,
    kl: bool = True,
    kl_split_enabled: bool = True,
    provider: str = "auto",
    runpod_gpus: list[dict[str, Any]] | None = None,
    runpod_balance: float | None = None,
    colab_eligibility_fn: Callable[..., dict[str, Any]] | None = None,
    colab_pool: Any | None = None,
    variants_to_run: list[str] | None = None,
    already_uploaded: list[str] | None = None,
    vocab_size: int | None = None,
    max_price_per_hour: float | None = None,
) -> dict[str, Any]:
    """Compute provider routing, GPU recommendation, runtime band, and USD quote for a quant job."""
    norm_provider = (provider or "auto").strip().lower()
    if norm_provider not in ("auto", "colab", "runpod"):
        raise ValueError(f"Unsupported provider: {provider!r}")
    resolved_donor_bpw = _parse_donor_bpw(donor_bpw) if sc else DEFAULT_DONOR_BPW
    clean_donor_bpw = (donor_bpw.strip() or None) if isinstance(donor_bpw, str) else donor_bpw

    req_variants = list(variants)
    run_variants = list(req_variants if variants_to_run is None else variants_to_run)
    done_variants = list(already_uploaded or [])
    n_run = max(1, len(run_variants))
    disk_gb = recommend_container_disk_gb(size_gb, run_variants or req_variants, vocab_size=vocab_size, sc=sc)
    colab_disk_gb = recommend_container_disk_gb(
        size_gb,
        run_variants or req_variants,
        vocab_size=vocab_size,
        sc=sc,
        floor_gb=50,
    )
    min_ram_gb = recommend_min_ram_gb(size_gb, sc=sc)
    runtime_h = pod_runtime_hours(
        sc=sc,
        sc_lite=sc_lite,
        size_gb=size_gb,
        is_moe=is_moe,
        n_variants=n_run,
    )

    provider_selected: str | None = None
    fallback_to_runpod = False
    fallback_reason: str | None = None
    requires_runpod_spend_ack = False
    colab_info: dict[str, Any] | None = None

    if norm_provider in ("auto", "colab"):
        if colab_eligibility_fn is not None:
            colab_info = colab_eligibility_fn(
                model_id=model_id,
                size_gb=size_gb,
                params_b=params_b,
                gpu_count=gpu_count,
                min_vram=min_vram,
                min_disk_gb=colab_disk_gb,
                min_ram_gb=min_ram_gb,
                sc=sc,
                kl=kl,
            )
        elif colab_pool is not None:
            colab_info = evaluate_colab_eligibility(
                model_id=model_id,
                size_gb=size_gb,
                params_b=params_b,
                gpu_count=gpu_count,
                min_vram=min_vram,
                min_disk_gb=colab_disk_gb,
                min_ram_gb=min_ram_gb,
                sc=sc,
                kl=kl,
                colab_pool=colab_pool,
            )
        else:
            colab_info = {"eligible": False, "reason": "No Colab accounts configured"}

        if colab_info.get("eligible"):
            provider_selected = "colab"
        elif norm_provider == "colab":
            return {
                "model_id": model_id,
                "eligible": False,
                "provider_requested": "colab",
                "provider_selected": None,
                "fallback_to_runpod": False,
                "fallback_reason": colab_info.get("reason") or "Colab unavailable",
                "requires_runpod_spend_ack": False,
                "gpu_type": None,
                "gpu_name": None,
                "cloud_type": None,
                "gpu_count": int(gpu_count),
                "vram_gb": None,
                "min_vram_gb": vram_floor(
                    size_gb=size_gb,
                    sc=sc,
                    kl=kl,
                    gpu_count=gpu_count,
                    min_vram=min_vram,
                ),
                "hourly_usd": None,
                "fallback_gpu_type": None,
                "fallback_cloud_type": None,
                "low_usd": 0.0,
                "high_usd": 0.0,
                "low_hours": 0.0,
                "high_hours": 0.0,
                "live_pricing": False,
                "kl_split": False,
                "kl_gpu_type": None,
                "kl_vram_floor": None,
                "container_disk_gb": colab_disk_gb,
                "min_ram_gb": min_ram_gb,
                "pod_runtime_hours": runtime_h,
                "variants_requested": req_variants,
                "variants_to_run": run_variants,
                "already_uploaded": done_variants,
                "needs_donor": bool(needs_donor),
                "donor_bpw": donor_bpw,
                "insufficient_balance": False,
                "error": colab_info.get("reason") or "Colab unavailable",
            }
        else:
            provider_selected = "runpod"
            fallback_to_runpod = True
            fallback_reason = colab_info.get("reason") or "No Colab accounts configured"
            requires_runpod_spend_ack = True
    else:
        provider_selected = "runpod"

    if provider_selected == "colab":
        assert colab_info is not None
        speed = float(colab_info.get("speed") or 1.1)
        conv = convert_hours_on(speed, size_gb=size_gb, is_moe=is_moe, gpu_count=1, kl=kl)
        low_h = conv["low"] * n_run
        high_h = conv["high"] * n_run
        if sc:
            cal = calibration_hours(size_gb, donor_bpw=resolved_donor_bpw, trace_only=sc_lite)
            low_h += cal["low"]
            high_h += cal["high"]
        if needs_donor:
            low_h += conv["low"]
            high_h += conv["high"]
        low_h = round(low_h, 2)
        high_h = round(high_h, 2)
        return {
            "model_id": model_id,
            "eligible": True,
            "provider_requested": norm_provider,
            "provider_selected": "colab",
            "fallback_to_runpod": False,
            "fallback_reason": None,
            "requires_runpod_spend_ack": False,
            "gpu_type": colab_info.get("gpu_type"),
            "gpu_name": colab_info.get("gpu_name") or colab_info.get("gpu_type"),
            "colab_tier": colab_info.get("colab_tier"),
            "cloud_type": "COLAB",
            "gpu_count": 1,
            "vram_gb": colab_info.get("vram_gb"),
            "min_vram_gb": int(
                colab_info.get("min_vram_gb")
                or vram_floor(size_gb=size_gb, sc=sc, kl=kl, gpu_count=1, min_vram=min_vram)
            ),
            "hourly_usd": 0.0,
            "fallback_gpu_type": None,
            "fallback_cloud_type": None,
            "low_usd": 0.0,
            "high_usd": 0.0,
            "low_hours": low_h,
            "high_hours": high_h,
            "live_pricing": False,
            "kl_split": False,
            "kl_gpu_type": None,
            "kl_vram_floor": None,
            "container_disk_gb": int(colab_info.get("min_disk_gb") or colab_disk_gb),
            "min_ram_gb": int(colab_info.get("min_ram_gb") or min_ram_gb),
            "pod_runtime_hours": runtime_h,
            "variants_requested": req_variants,
            "variants_to_run": run_variants,
            "already_uploaded": done_variants,
            "needs_donor": bool(needs_donor),
            "donor_bpw": clean_donor_bpw,
            "insufficient_balance": False,
            "error": None,
        }

    # RunPod quoting (live GPU catalog when available, else static fallback band).
    gpus = list(runpod_gpus or [])
    split = plan_kl_split(
        gpus,
        size_gb=size_gb,
        is_moe=is_moe,
        sc=sc,
        kl=kl,
        gpu_count=gpu_count,
        split_enabled=kl_split_enabled,
        min_vram=min_vram,
        n_variants=n_run,
    ) if gpus else None

    pods = plan_pods(
        gpus,
        size_gb=size_gb,
        sc=sc,
        kl=(kl and split is None),
        gpu_count=gpu_count,
        min_vram=min_vram,
        max_price_per_hour=max_price_per_hour,
    ) if gpus else []

    kl_gpu_type: str | None = None
    kl_vram_floor: int | None = None
    kl_extra_usd = 0.0
    if split is not None:
        kl_vram_floor = int(split["floor"])
        kl_candidates = plan_pods(
            gpus,
            size_gb=size_gb,
            sc=False,
            kl=True,
            gpu_count=1,
            min_vram=kl_vram_floor,
            max_price_per_hour=max_price_per_hour,
        )
        if kl_candidates:
            kl_gpu_type = kl_candidates[0]["gpu_type"]
            kl_extra_usd = (0.08 + float(size_gb or 0.0) / 3600.0 + 0.03 * n_run) * kl_candidates[0]["hourly_usd"]

    if pods:
        primary = pods[0]
        fallback = pods[1] if len(pods) > 1 else None
        conv = convert_hours_on(
            primary["speed"],
            size_gb=size_gb,
            is_moe=is_moe,
            gpu_count=gpu_count,
            kl=(kl and split is None),
        )
        low_h = conv["low"] * n_run
        high_h = conv["high"] * n_run
        if sc:
            cal = calibration_hours(size_gb, donor_bpw=resolved_donor_bpw, trace_only=sc_lite)
            low_h += cal["low"]
            high_h += cal["high"]
        if needs_donor:
            low_h += conv["low"]
            high_h += conv["high"]
        low_usd = round(low_h * primary["hourly_usd"] + kl_extra_usd, 2)
        high_usd = round(high_h * primary["hourly_usd"] + kl_extra_usd, 2)
        low_h = round(low_h, 2)
        high_h = round(high_h, 2)
        gpu_type = primary["gpu_type"]
        gpu_name = primary["gpu_name"]
        cloud_type = primary["cloud_type"]
        vram_gb = primary["vram_gb"]
        hourly_usd = primary["hourly_usd"]
        fallback_gpu_type = fallback["gpu_type"] if fallback else None
        fallback_cloud_type = fallback["cloud_type"] if fallback else None
        live_pricing = True
    else:
        big = float(size_gb or 0.0) > 40 or sc
        fast_spd = FAST_CARD["big" if big else "small"]
        slow_spd = SLOW_CARD["big" if big else "small"]
        low_rate = 0.69 if not big else 1.64
        high_rate = (
            float(max_price_per_hour)
            if max_price_per_hour is not None and float(max_price_per_hour) > 0
            else recommend_max_price_per_gpu(size_gb, sc=sc) * max(1, int(gpu_count))
        )
        low_rate = min(low_rate, high_rate)
        low_conv = convert_hours_on(fast_spd, size_gb=size_gb, is_moe=is_moe, gpu_count=gpu_count, kl=kl)
        high_conv = convert_hours_on(slow_spd, size_gb=size_gb, is_moe=is_moe, gpu_count=gpu_count, kl=kl)
        low_h = low_conv["low"] * n_run
        high_h = high_conv["high"] * n_run
        if sc:
            cal = calibration_hours(size_gb, donor_bpw=resolved_donor_bpw, trace_only=sc_lite)
            low_h += cal["low"]
            high_h += cal["high"]
        if needs_donor:
            low_h += low_conv["low"]
            high_h += high_conv["high"]
        low_usd = round(low_h * low_rate, 2)
        high_usd = round(high_h * high_rate, 2)
        low_h = round(low_h, 2)
        high_h = round(high_h, 2)
        gpu_type = None
        gpu_name = None
        cloud_type = "ALL"
        vram_gb = vram_floor(size_gb=size_gb, sc=sc, kl=kl, gpu_count=gpu_count, min_vram=min_vram)
        hourly_usd = None
        fallback_gpu_type = None
        fallback_cloud_type = None
        live_pricing = False

    insufficient_balance = bool(runpod_balance is not None and low_usd > float(runpod_balance))
    return {
        "model_id": model_id,
        "eligible": True,
        "provider_requested": norm_provider,
        "provider_selected": "runpod",
        "fallback_to_runpod": fallback_to_runpod,
        "fallback_reason": fallback_reason,
        "requires_runpod_spend_ack": requires_runpod_spend_ack,
        "gpu_type": gpu_type,
        "gpu_name": gpu_name,
        "cloud_type": cloud_type,
        "gpu_count": int(gpu_count),
        "vram_gb": vram_gb,
        "min_vram_gb": vram_floor(
            size_gb=size_gb,
            sc=sc,
            kl=(kl and split is None),
            gpu_count=gpu_count,
            min_vram=min_vram,
        ),
        "hourly_usd": hourly_usd,
        "fallback_gpu_type": fallback_gpu_type,
        "fallback_cloud_type": fallback_cloud_type,
        "low_usd": low_usd,
        "high_usd": high_usd,
        "low_hours": low_h,
        "high_hours": high_h,
        "live_pricing": live_pricing,
        "kl_split": split is not None,
        "kl_gpu_type": kl_gpu_type,
        "kl_vram_floor": kl_vram_floor,
        "container_disk_gb": disk_gb,
        "min_ram_gb": min_ram_gb,
        "pod_runtime_hours": runtime_h,
        "variants_requested": req_variants,
        "variants_to_run": run_variants,
        "already_uploaded": done_variants,
        "needs_donor": bool(needs_donor),
        "donor_bpw": clean_donor_bpw,
        "insufficient_balance": insufficient_balance,
        "error": None,
    }


DEFAULT_CATBENCH_MAX_PRICE_USD = 2.60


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


def quote_catbench(
    *,
    model_id: str,
    size_gb: float = 0.0,
    min_vram: int | None = None,
    max_price: float | None = None,
    provider: str = "auto",
    runpod_gpus: list[dict[str, Any]] | None = None,
    runpod_balance: float | None = None,
    colab_eligibility_fn: Callable[..., dict[str, Any]] | None = None,
    colab_pool: Any | None = None,
) -> dict[str, Any]:
    """Compute single-GPU sizing, provider routing, and cost band for a CatBench run."""
    norm_provider = (provider or "auto").strip().lower()
    if norm_provider not in ("auto", "colab", "runpod"):
        raise ValueError(f"Unsupported provider: {provider!r}")

    gb = max(0.0, float(size_gb or 0.0))
    req_vram = max(int(min_vram or MIN_VRAM_GB), min(80, math.ceil(gb + 8.0)))
    colab_disk_gb = max(50, int(gb * 2 + 30))
    runpod_disk_gb = max(60, int(gb * 2 + 30))
    min_ram_gb = max(16, int(math.ceil(gb * 0.5 + 12.0)))
    max_price_cap = float(max_price or DEFAULT_CATBENCH_MAX_PRICE_USD)
    low_h = round(max(0.10, 0.08 + gb / 180.0), 2)
    high_h = round(max(0.25, 0.18 + gb / 90.0), 2)

    provider_selected: str | None = None
    fallback_to_runpod = False
    fallback_reason: str | None = None
    requires_runpod_spend_ack = False
    colab_info: dict[str, Any] | None = None

    if norm_provider in ("auto", "colab"):
        if colab_eligibility_fn is not None:
            colab_info = colab_eligibility_fn(
                model_id=model_id,
                size_gb=gb,
                params_b=None,
                gpu_count=1,
                min_vram=req_vram,
                min_disk_gb=colab_disk_gb,
                min_ram_gb=min_ram_gb,
                sc=False,
                kl=False,
            )
        elif colab_pool is not None:
            colab_info = evaluate_colab_eligibility(
                model_id=model_id,
                size_gb=gb,
                params_b=None,
                gpu_count=1,
                min_vram=req_vram,
                min_disk_gb=colab_disk_gb,
                min_ram_gb=min_ram_gb,
                sc=False,
                kl=False,
                colab_pool=colab_pool,
            )
        else:
            colab_info = {"eligible": False, "reason": "No Colab accounts configured"}

        if colab_info.get("eligible"):
            provider_selected = "colab"
        elif norm_provider == "colab":
            return {
                "model_id": model_id,
                "eligible": False,
                "provider_requested": "colab",
                "provider_selected": None,
                "fallback_to_runpod": False,
                "fallback_reason": colab_info.get("reason") or "Colab unavailable",
                "requires_runpod_spend_ack": False,
                "gpu_type": None,
                "gpu_name": None,
                "cloud_type": None,
                "gpu_count": 1,
                "vram_gb": None,
                "min_vram_gb": req_vram,
                "hourly_usd": None,
                "fallback_gpu_type": None,
                "fallback_cloud_type": None,
                "low_usd": 0.0,
                "high_usd": 0.0,
                "low_hours": 0.0,
                "high_hours": 0.0,
                "live_pricing": False,
                "kl_split": False,
                "kl_gpu_type": None,
                "kl_vram_floor": None,
                "container_disk_gb": colab_disk_gb,
                "min_ram_gb": min_ram_gb,
                "pod_runtime_hours": 1.0,
                "variants_requested": [],
                "variants_to_run": [],
                "already_uploaded": [],
                "needs_donor": False,
                "donor_bpw": None,
                "insufficient_balance": False,
                "error": colab_info.get("reason") or "Colab unavailable",
            }
        else:
            provider_selected = "runpod"
            fallback_to_runpod = True
            fallback_reason = colab_info.get("reason") or "No Colab accounts configured"
            requires_runpod_spend_ack = True
    else:
        provider_selected = "runpod"

    if provider_selected == "colab":
        assert colab_info is not None
        return {
            "model_id": model_id,
            "eligible": True,
            "provider_requested": norm_provider,
            "provider_selected": "colab",
            "fallback_to_runpod": False,
            "fallback_reason": None,
            "requires_runpod_spend_ack": False,
            "gpu_type": colab_info.get("gpu_type"),
            "gpu_name": colab_info.get("gpu_name") or colab_info.get("gpu_type"),
            "colab_tier": colab_info.get("colab_tier"),
            "cloud_type": "COLAB",
            "gpu_count": 1,
            "vram_gb": colab_info.get("vram_gb"),
            "min_vram_gb": int(colab_info.get("min_vram_gb") or req_vram),
            "hourly_usd": 0.0,
            "fallback_gpu_type": None,
            "fallback_cloud_type": None,
            "low_usd": 0.0,
            "high_usd": 0.0,
            "low_hours": low_h,
            "high_hours": high_h,
            "live_pricing": False,
            "kl_split": False,
            "kl_gpu_type": None,
            "kl_vram_floor": None,
            "container_disk_gb": int(colab_info.get("min_disk_gb") or colab_disk_gb),
            "min_ram_gb": int(colab_info.get("min_ram_gb") or min_ram_gb),
            "pod_runtime_hours": 1.0,
            "variants_requested": [],
            "variants_to_run": [],
            "already_uploaded": [],
            "needs_donor": False,
            "donor_bpw": None,
            "insufficient_balance": False,
            "error": None,
        }

    gpus = list(runpod_gpus or [])
    pods = plan_catbench_pods(gpus, min_vram_gb=req_vram, max_price=max_price_cap) if gpus else []
    if pods:
        primary = pods[0]
        fallback = pods[1] if len(pods) > 1 else None
        gpu_type = primary["gpu_type"]
        gpu_name = primary["gpu_name"]
        cloud_type = primary["cloud_type"]
        vram_gb = primary["vram_gb"]
        hourly_usd = primary["hourly_usd"]
        fallback_gpu_type = fallback["gpu_type"] if fallback else None
        fallback_cloud_type = fallback["cloud_type"] if fallback else None
        low_usd = round(low_h * hourly_usd, 2)
        high_usd = round(high_h * hourly_usd, 2)
        live_pricing = True
    else:
        est_rate = min(max_price_cap, 1.64 if req_vram > 48 else 0.69)
        gpu_type = None
        gpu_name = None
        cloud_type = "ALL"
        vram_gb = req_vram
        hourly_usd = None
        fallback_gpu_type = None
        fallback_cloud_type = None
        low_usd = round(low_h * est_rate, 2)
        high_usd = round(high_h * max_price_cap, 2)
        live_pricing = False

    insufficient_balance = bool(runpod_balance is not None and low_usd > float(runpod_balance))
    return {
        "model_id": model_id,
        "eligible": True,
        "provider_requested": norm_provider,
        "provider_selected": "runpod",
        "fallback_to_runpod": fallback_to_runpod,
        "fallback_reason": fallback_reason,
        "requires_runpod_spend_ack": requires_runpod_spend_ack,
        "gpu_type": gpu_type,
        "gpu_name": gpu_name,
        "cloud_type": cloud_type,
        "gpu_count": 1,
        "vram_gb": vram_gb,
        "min_vram_gb": req_vram,
        "hourly_usd": hourly_usd,
        "fallback_gpu_type": fallback_gpu_type,
        "fallback_cloud_type": fallback_cloud_type,
        "low_usd": low_usd,
        "high_usd": high_usd,
        "low_hours": low_h,
        "high_hours": high_h,
        "live_pricing": live_pricing,
        "kl_split": False,
        "kl_gpu_type": None,
        "kl_vram_floor": None,
        "container_disk_gb": runpod_disk_gb,
        "min_ram_gb": min_ram_gb,
        "pod_runtime_hours": 1.0,
        "variants_requested": [],
        "variants_to_run": [],
        "already_uploaded": [],
        "needs_donor": False,
        "donor_bpw": None,
        "insufficient_balance": insufficient_balance,
        "error": None,
    }

