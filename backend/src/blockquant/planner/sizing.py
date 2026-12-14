"""Model/GPU sizing, bitrate expansion, VRAM/disk/RAM estimation, and duration models."""
from __future__ import annotations

import math
import re
from typing import Any

from blockquant import cards

MIN_VRAM_GB = 24
MAX_VARIANTS = 12
DONOR_FLOOR_BPW = 6.0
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


def estimate_layer_gb(
    size_gb: float | None,
    *,
    layers: int | None = None,
    is_moe: bool = False,
) -> float:
    """Estimate single transformer block FP16/BF16 size in GB."""
    gb = float(size_gb or 0.0)
    if gb <= 0:
        return 0.0
    if layers is not None and int(layers) > 0:
        n_layers = int(layers)
    elif gb <= 20.0:
        n_layers = 32
    elif gb <= 45.0:
        n_layers = 40
    elif gb <= 90.0:
        n_layers = 64
    elif gb <= 180.0:
        n_layers = 80
    else:
        n_layers = 96
    return gb / max(1, n_layers)


def convert_min_vram(
    size_gb: float | None,
    *,
    floor: int = MIN_VRAM_GB,
    layers: int | None = None,
    hidden_size: int | None = None,
    is_moe: bool = False,
) -> int:
    """Minimum single-GPU VRAM for layer-by-layer conversion (1 block + Hessian/workspace)."""
    gb = float(size_gb or 0.0)
    if gb <= 0:
        return int(floor)
    layer_gb = estimate_layer_gb(gb, layers=layers, is_moe=is_moe)
    mult = 3.0 if is_moe else 2.5
    overhead = 8.0 if ((hidden_size or 0) >= 6144 or gb >= 100.0) else 6.0
    return max(int(floor), int(math.ceil(layer_gb * mult + overhead)))


def sc_min_vram(
    size_gb: float | None,
    floor: int = MIN_VRAM_GB,
    *,
    donor_bpw: float = DEFAULT_DONOR_BPW,
    gpu_count: int = 1,
) -> int:
    """Minimum VRAM for SelfCal (resident quantized donor trace; sc_measure streams ref)."""
    gb = float(size_gb or 0.0)
    if gb <= 0:
        return int(floor)
    eff_bpw = float(donor_bpw or DEFAULT_DONOR_BPW)
    donor_gb = gb * (eff_bpw / 16.0)
    need = math.ceil((donor_gb * 1.2 + 4.0) / max(1, int(gpu_count)))
    return max(int(floor), int(need))


def kl_min_vram(size_gb: float | None, floor: int = MIN_VRAM_GB, gpu_count: int = 1) -> int:
    """Legacy resident-KL VRAM threshold (retained for explicit non-streaming KL splits)."""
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
    layers: int | None = None,
    hidden_size: int | None = None,
    is_moe: bool = False,
    donor_bpw: float = DEFAULT_DONOR_BPW,
    streaming_kl: bool = True,
) -> int:
    floor = convert_min_vram(
        size_gb,
        floor=int(min_vram),
        layers=layers,
        hidden_size=hidden_size,
        is_moe=is_moe,
    )
    if sc:
        floor = max(floor, sc_min_vram(size_gb, floor, donor_bpw=donor_bpw, gpu_count=gpu_count))
    elif kl and not streaming_kl:
        floor = max(floor, kl_min_vram(size_gb, floor, gpu_count=gpu_count))
    return floor


def convert_hours_on(
    speed: float,
    *,
    size_gb: float = 0.0,
    is_moe: bool = False,
    gpu_count: int = 1,
    kl: bool = True,
) -> dict[str, float]:
    from blockquant.planner.catalog import load_gpu_table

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
    shard_streaming: bool = False,
    compact_compile: bool = False,
) -> int:
    """Size container disk for weights (full or streamed cache), work dir, output, and SC donor."""
    gb = float(size_gb or 0.0)
    if gb <= 0:
        return int(floor_gb)
    parsed_v: list[float] = []
    for v in variants or ("4.0",):
        try:
            parsed_v.append(float(v))
        except (TypeError, ValueError):
            pass
    max_bpw = max(parsed_v, default=4.0)
    quant_gb = gb * (max_bpw / 16.0)
    donor_gb = gb * (max(DONOR_FLOOR_BPW, max_bpw) / 16.0) if sc else 0.0
    # Calibration/head overhead grows with vocab size.
    vocab_extra = 10.0 if (vocab_size or 0) > 150_000 else 0.0
    if shard_streaming:
        shard_cache_gb = min(gb, 15.0)
        compile_factor = 1.2 if compact_compile else 2.1
        needed = shard_cache_gb + compile_factor * quant_gb + donor_gb + 20.0 + vocab_extra
    elif compact_compile:
        needed = (gb * 1.1) + quant_gb + (gb * 0.15) + donor_gb + 20.0 + vocab_extra
    else:
        needed = (gb * 1.2) + quant_gb + (gb * 0.35) + donor_gb + 25.0 + vocab_extra
    return max(int(floor_gb), int(math.ceil(needed / 10.0) * 10))


def recommend_min_ram_gb(
    size_gb: float | None,
    *,
    sc: bool = False,
    layers: int | None = None,
    hidden_size: int | None = None,
    is_moe: bool = False,
) -> int:
    """Estimate host RAM for calibration hidden states + single swapped layer + Hessians."""
    gb = float(size_gb or 0.0)
    if gb <= 0:
        return 24 if sc else 16
    layer_gb = estimate_layer_gb(gb, layers=layers, is_moe=is_moe)
    h = int(hidden_size or 0) or (8192 if gb >= 100.0 else (5120 if gb >= 40.0 else 4096))
    cal_states_gb = (100 * 2048 * h * 2) / (1024**3) * 2.5
    if sc:
        return max(24, int(math.ceil(cal_states_gb * 1.5 + layer_gb * 3.5 + 14.0)))
    return max(16, int(math.ceil(cal_states_gb + layer_gb * 3.0 + 10.0)))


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
