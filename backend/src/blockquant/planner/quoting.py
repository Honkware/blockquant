"""EXL3 target resolution and unified cost/routing quoting for quant and CatBench jobs."""
from __future__ import annotations

import inspect
import math
from collections.abc import Callable
from typing import Any

from blockquant import cards
from blockquant.planner.catalog import (
    DEFAULT_CATBENCH_MAX_PRICE_USD,
    plan_catbench_pods,
    plan_kl_split,
    plan_pods,
    recommend_max_price_per_gpu,
)
from blockquant.planner.colab import evaluate_colab_eligibility
from blockquant.planner.sizing import (
    DEFAULT_DONOR_BPW,
    FAST_CARD,
    MIN_VRAM_GB,
    SLOW_CARD,
    _parse_donor_bpw,
    calibration_hours,
    convert_hours_on,
    pod_runtime_hours,
    recommend_container_disk_gb,
    recommend_min_ram_gb,
    vram_floor,
)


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


def _estimate_job_hours(
    *,
    speed: float,
    size_gb: float,
    is_moe: bool,
    gpu_count: int,
    kl: bool,
    n_variants: int,
    sc: bool = False,
    sc_lite: bool = False,
    donor_bpw: float = DEFAULT_DONOR_BPW,
    needs_donor: bool = False,
) -> tuple[float, float]:
    """Compute unrounded `(low_h, high_h)` hours for a given relative card speed."""
    conv = convert_hours_on(speed, size_gb=size_gb, is_moe=is_moe, gpu_count=gpu_count, kl=kl)
    low_h = conv["low"] * n_variants
    high_h = conv["high"] * n_variants
    if sc:
        cal = calibration_hours(size_gb, donor_bpw=donor_bpw, trace_only=sc_lite)
        low_h += cal["low"]
        high_h += cal["high"]
    if needs_donor:
        low_h += conv["low"]
        high_h += conv["high"]
    return low_h, high_h


def _build_quote_payload(
    *,
    model_id: str,
    eligible: bool,
    provider_requested: str,
    provider_selected: str | None,
    fallback_to_runpod: bool,
    fallback_reason: str | None,
    requires_runpod_spend_ack: bool,
    gpu_type: str | None,
    gpu_name: str | None,
    cloud_type: str | None,
    gpu_count: int,
    vram_gb: int | None,
    min_vram_gb: int,
    hourly_usd: float | None,
    fallback_gpu_type: str | None,
    fallback_cloud_type: str | None,
    low_usd: float,
    high_usd: float,
    low_hours: float,
    high_hours: float,
    live_pricing: bool,
    kl_split: bool,
    kl_gpu_type: str | None,
    kl_vram_floor: int | None,
    container_disk_gb: int,
    min_ram_gb: int,
    pod_runtime_hours_val: int | float,
    variants_requested: list[str],
    variants_to_run: list[str],
    already_uploaded: list[str],
    needs_donor: bool,
    donor_bpw: str | None,
    insufficient_balance: bool,
    error: str | None,
    include_colab_tier: bool = False,
    colab_tier: Any = None,
    shard_streaming: bool | None = None,
    compact_compile: bool | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "model_id": model_id,
        "eligible": eligible,
        "provider_requested": provider_requested,
        "provider_selected": provider_selected,
        "fallback_to_runpod": fallback_to_runpod,
        "fallback_reason": fallback_reason,
        "requires_runpod_spend_ack": requires_runpod_spend_ack,
        "gpu_type": gpu_type,
        "gpu_name": gpu_name,
    }
    if include_colab_tier:
        out["colab_tier"] = colab_tier
    out.update(
        {
            "cloud_type": cloud_type,
            "gpu_count": gpu_count,
            "vram_gb": vram_gb,
            "min_vram_gb": min_vram_gb,
            "hourly_usd": hourly_usd,
            "fallback_gpu_type": fallback_gpu_type,
            "fallback_cloud_type": fallback_cloud_type,
            "low_usd": low_usd,
            "high_usd": high_usd,
            "low_hours": low_hours,
            "high_hours": high_hours,
            "live_pricing": live_pricing,
            "kl_split": kl_split,
            "kl_gpu_type": kl_gpu_type,
            "kl_vram_floor": kl_vram_floor,
            "container_disk_gb": container_disk_gb,
            "min_ram_gb": min_ram_gb,
            "pod_runtime_hours": pod_runtime_hours_val,
        }
    )
    if shard_streaming is not None:
        out["shard_streaming"] = shard_streaming
    if compact_compile is not None:
        out["compact_compile"] = compact_compile
    out.update(
        {
            "variants_requested": variants_requested,
            "variants_to_run": variants_to_run,
            "already_uploaded": already_uploaded,
            "needs_donor": needs_donor,
            "donor_bpw": donor_bpw,
            "insufficient_balance": insufficient_balance,
            "error": error,
        }
    )
    return out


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
    layers: int | None = None,
    hidden_size: int | None = None,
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
    eff_variants = run_variants or req_variants
    disk_gb = recommend_container_disk_gb(size_gb, eff_variants, vocab_size=vocab_size, sc=sc)
    rp_shard_streaming = disk_gb > 500
    rp_compact_compile = rp_shard_streaming
    if rp_shard_streaming:
        disk_gb = recommend_container_disk_gb(
            size_gb,
            eff_variants,
            vocab_size=vocab_size,
            sc=sc,
            shard_streaming=True,
            compact_compile=True,
        )
    colab_disk_gb = recommend_container_disk_gb(
        size_gb,
        eff_variants,
        vocab_size=vocab_size,
        sc=sc,
        floor_gb=50,
    )
    min_ram_gb = recommend_min_ram_gb(
        size_gb,
        sc=sc,
        layers=layers,
        hidden_size=hidden_size,
        is_moe=is_moe,
    )
    runtime_h = pod_runtime_hours(
        sc=sc,
        sc_lite=sc_lite,
        size_gb=size_gb,
        is_moe=is_moe,
        n_variants=n_run,
    )
    eff_min_vram = vram_floor(
        size_gb=size_gb,
        sc=sc,
        kl=kl,
        gpu_count=gpu_count,
        min_vram=min_vram,
        layers=layers,
        hidden_size=hidden_size,
        is_moe=is_moe,
        donor_bpw=resolved_donor_bpw,
        streaming_kl=True,
    )

    provider_selected: str | None = None
    fallback_to_runpod = False
    fallback_reason: str | None = None
    requires_runpod_spend_ack = False
    colab_info: dict[str, Any] | None = None

    if norm_provider in ("auto", "colab"):
        if colab_eligibility_fn is not None:
            sig = inspect.signature(colab_eligibility_fn)
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            accepts_auto_disk = has_var_kw or "variants" in sig.parameters
            candidate_kw = {
                "model_id": model_id,
                "size_gb": size_gb,
                "params_b": params_b,
                "gpu_count": gpu_count,
                "min_vram": min_vram,
                "min_disk_gb": None if accepts_auto_disk else colab_disk_gb,
                "min_ram_gb": min_ram_gb,
                "sc": sc,
                "kl": kl,
                "variants": eff_variants,
                "is_moe": is_moe,
                "layers": layers,
                "hidden_size": hidden_size,
                "vocab_size": vocab_size,
                "donor_bpw": resolved_donor_bpw,
            }
            call_kw = candidate_kw if has_var_kw else {k: v for k, v in candidate_kw.items() if k in sig.parameters}
            colab_info = colab_eligibility_fn(**call_kw)
        elif colab_pool is not None:
            colab_info = evaluate_colab_eligibility(
                model_id=model_id,
                size_gb=size_gb,
                params_b=params_b,
                gpu_count=gpu_count,
                min_vram=min_vram,
                min_disk_gb=None,
                min_ram_gb=min_ram_gb,
                sc=sc,
                kl=kl,
                variants=eff_variants,
                is_moe=is_moe,
                layers=layers,
                hidden_size=hidden_size,
                vocab_size=vocab_size,
                donor_bpw=resolved_donor_bpw,
                colab_pool=colab_pool,
            )
        else:
            colab_info = {"eligible": False, "reason": "No Colab accounts configured"}

        if colab_info.get("eligible"):
            provider_selected = "colab"
        elif norm_provider == "colab":
            return _build_quote_payload(
                model_id=model_id,
                eligible=False,
                provider_requested="colab",
                provider_selected=None,
                fallback_to_runpod=False,
                fallback_reason=colab_info.get("reason") or "Colab unavailable",
                requires_runpod_spend_ack=False,
                gpu_type=None,
                gpu_name=None,
                cloud_type=None,
                gpu_count=int(gpu_count),
                vram_gb=None,
                min_vram_gb=int(colab_info.get("min_vram_gb") or eff_min_vram),
                hourly_usd=None,
                fallback_gpu_type=None,
                fallback_cloud_type=None,
                low_usd=0.0,
                high_usd=0.0,
                low_hours=0.0,
                high_hours=0.0,
                live_pricing=False,
                kl_split=False,
                kl_gpu_type=None,
                kl_vram_floor=None,
                container_disk_gb=int(colab_info.get("min_disk_gb") or colab_disk_gb),
                min_ram_gb=int(colab_info.get("min_ram_gb") or min_ram_gb),
                pod_runtime_hours_val=runtime_h,
                shard_streaming=bool(colab_info.get("shard_streaming", False)),
                compact_compile=bool(colab_info.get("compact_compile", False)),
                variants_requested=req_variants,
                variants_to_run=run_variants,
                already_uploaded=done_variants,
                needs_donor=bool(needs_donor),
                donor_bpw=donor_bpw,
                insufficient_balance=False,
                error=colab_info.get("reason") or "Colab unavailable",
            )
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
        low_h, high_h = _estimate_job_hours(
            speed=speed,
            size_gb=size_gb,
            is_moe=is_moe,
            gpu_count=1,
            kl=kl,
            n_variants=n_run,
            sc=sc,
            sc_lite=sc_lite,
            donor_bpw=resolved_donor_bpw,
            needs_donor=needs_donor,
        )
        return _build_quote_payload(
            model_id=model_id,
            eligible=True,
            provider_requested=norm_provider,
            provider_selected="colab",
            fallback_to_runpod=False,
            fallback_reason=None,
            requires_runpod_spend_ack=False,
            gpu_type=colab_info.get("gpu_type"),
            gpu_name=colab_info.get("gpu_name") or colab_info.get("gpu_type"),
            include_colab_tier=True,
            colab_tier=colab_info.get("colab_tier"),
            cloud_type="COLAB",
            gpu_count=1,
            vram_gb=colab_info.get("vram_gb"),
            min_vram_gb=int(colab_info.get("min_vram_gb") or eff_min_vram),
            hourly_usd=0.0,
            fallback_gpu_type=None,
            fallback_cloud_type=None,
            low_usd=0.0,
            high_usd=0.0,
            low_hours=round(low_h, 2),
            high_hours=round(high_h, 2),
            live_pricing=False,
            kl_split=False,
            kl_gpu_type=None,
            kl_vram_floor=None,
            container_disk_gb=int(colab_info.get("min_disk_gb") or colab_disk_gb),
            min_ram_gb=int(colab_info.get("min_ram_gb") or min_ram_gb),
            pod_runtime_hours_val=runtime_h,
            shard_streaming=bool(colab_info.get("shard_streaming", False)),
            compact_compile=bool(colab_info.get("compact_compile", False)),
            variants_requested=req_variants,
            variants_to_run=run_variants,
            already_uploaded=done_variants,
            needs_donor=bool(needs_donor),
            donor_bpw=clean_donor_bpw,
            insufficient_balance=False,
            error=None,
        )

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
        streaming_kl=True,
    ) if gpus else None

    pods = plan_pods(
        gpus,
        size_gb=size_gb,
        sc=sc,
        kl=(kl and split is None),
        gpu_count=gpu_count,
        min_vram=min_vram,
        layers=layers,
        hidden_size=hidden_size,
        is_moe=is_moe,
        donor_bpw=resolved_donor_bpw,
        streaming_kl=True,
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
            streaming_kl=False,
            max_price_per_hour=max_price_per_hour,
        )
        if kl_candidates:
            kl_gpu_type = kl_candidates[0]["gpu_type"]
            kl_extra_usd = (0.08 + float(size_gb or 0.0) / 3600.0 + 0.03 * n_run) * kl_candidates[0]["hourly_usd"]

    if pods:
        primary = pods[0]
        fallback = pods[1] if len(pods) > 1 else None
        raw_low_h, raw_high_h = _estimate_job_hours(
            speed=primary["speed"],
            size_gb=size_gb,
            is_moe=is_moe,
            gpu_count=gpu_count,
            kl=(kl and split is None),
            n_variants=n_run,
            sc=sc,
            sc_lite=sc_lite,
            donor_bpw=resolved_donor_bpw,
            needs_donor=needs_donor,
        )
        low_usd = round(raw_low_h * primary["hourly_usd"] + kl_extra_usd, 2)
        high_usd = round(raw_high_h * primary["hourly_usd"] + kl_extra_usd, 2)
        low_h = round(raw_low_h, 2)
        high_h = round(raw_high_h, 2)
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
        raw_low_h, _ = _estimate_job_hours(
            speed=fast_spd,
            size_gb=size_gb,
            is_moe=is_moe,
            gpu_count=gpu_count,
            kl=kl,
            n_variants=n_run,
            sc=sc,
            sc_lite=sc_lite,
            donor_bpw=resolved_donor_bpw,
            needs_donor=needs_donor,
        )
        _, raw_high_h = _estimate_job_hours(
            speed=slow_spd,
            size_gb=size_gb,
            is_moe=is_moe,
            gpu_count=gpu_count,
            kl=kl,
            n_variants=n_run,
            sc=sc,
            sc_lite=sc_lite,
            donor_bpw=resolved_donor_bpw,
            needs_donor=needs_donor,
        )
        low_usd = round(raw_low_h * low_rate, 2)
        high_usd = round(raw_high_h * high_rate, 2)
        low_h = round(raw_low_h, 2)
        high_h = round(raw_high_h, 2)
        gpu_type = None
        gpu_name = None
        cloud_type = "ALL"
        vram_gb = eff_min_vram
        hourly_usd = None
        fallback_gpu_type = None
        fallback_cloud_type = None
        live_pricing = False

    insufficient_balance = bool(runpod_balance is not None and low_usd > float(runpod_balance))
    return _build_quote_payload(
        model_id=model_id,
        eligible=True,
        provider_requested=norm_provider,
        provider_selected="runpod",
        fallback_to_runpod=fallback_to_runpod,
        fallback_reason=fallback_reason,
        requires_runpod_spend_ack=requires_runpod_spend_ack,
        gpu_type=gpu_type,
        gpu_name=gpu_name,
        cloud_type=cloud_type,
        gpu_count=int(gpu_count),
        vram_gb=vram_gb,
        min_vram_gb=eff_min_vram,
        hourly_usd=hourly_usd,
        fallback_gpu_type=fallback_gpu_type,
        fallback_cloud_type=fallback_cloud_type,
        low_usd=low_usd,
        high_usd=high_usd,
        low_hours=low_h,
        high_hours=high_h,
        live_pricing=live_pricing,
        kl_split=split is not None,
        kl_gpu_type=kl_gpu_type,
        kl_vram_floor=kl_vram_floor,
        container_disk_gb=disk_gb,
        min_ram_gb=min_ram_gb,
        pod_runtime_hours_val=runtime_h,
        shard_streaming=rp_shard_streaming,
        compact_compile=rp_compact_compile,
        variants_requested=req_variants,
        variants_to_run=run_variants,
        already_uploaded=done_variants,
        needs_donor=bool(needs_donor),
        donor_bpw=clean_donor_bpw,
        insufficient_balance=insufficient_balance,
        error=None,
    )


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
            return _build_quote_payload(
                model_id=model_id,
                eligible=False,
                provider_requested="colab",
                provider_selected=None,
                fallback_to_runpod=False,
                fallback_reason=colab_info.get("reason") or "Colab unavailable",
                requires_runpod_spend_ack=False,
                gpu_type=None,
                gpu_name=None,
                cloud_type=None,
                gpu_count=1,
                vram_gb=None,
                min_vram_gb=req_vram,
                hourly_usd=None,
                fallback_gpu_type=None,
                fallback_cloud_type=None,
                low_usd=0.0,
                high_usd=0.0,
                low_hours=0.0,
                high_hours=0.0,
                live_pricing=False,
                kl_split=False,
                kl_gpu_type=None,
                kl_vram_floor=None,
                container_disk_gb=colab_disk_gb,
                min_ram_gb=min_ram_gb,
                pod_runtime_hours_val=1.0,
                variants_requested=[],
                variants_to_run=[],
                already_uploaded=[],
                needs_donor=False,
                donor_bpw=None,
                insufficient_balance=False,
                error=colab_info.get("reason") or "Colab unavailable",
            )
        else:
            provider_selected = "runpod"
            fallback_to_runpod = True
            fallback_reason = colab_info.get("reason") or "No Colab accounts configured"
            requires_runpod_spend_ack = True
    else:
        provider_selected = "runpod"

    if provider_selected == "colab":
        assert colab_info is not None
        return _build_quote_payload(
            model_id=model_id,
            eligible=True,
            provider_requested=norm_provider,
            provider_selected="colab",
            fallback_to_runpod=False,
            fallback_reason=None,
            requires_runpod_spend_ack=False,
            gpu_type=colab_info.get("gpu_type"),
            gpu_name=colab_info.get("gpu_name") or colab_info.get("gpu_type"),
            include_colab_tier=True,
            colab_tier=colab_info.get("colab_tier"),
            cloud_type="COLAB",
            gpu_count=1,
            vram_gb=colab_info.get("vram_gb"),
            min_vram_gb=int(colab_info.get("min_vram_gb") or req_vram),
            hourly_usd=0.0,
            fallback_gpu_type=None,
            fallback_cloud_type=None,
            low_usd=0.0,
            high_usd=0.0,
            low_hours=low_h,
            high_hours=high_h,
            live_pricing=False,
            kl_split=False,
            kl_gpu_type=None,
            kl_vram_floor=None,
            container_disk_gb=int(colab_info.get("min_disk_gb") or colab_disk_gb),
            min_ram_gb=int(colab_info.get("min_ram_gb") or min_ram_gb),
            pod_runtime_hours_val=1.0,
            variants_requested=[],
            variants_to_run=[],
            already_uploaded=[],
            needs_donor=False,
            donor_bpw=None,
            insufficient_balance=False,
            error=None,
        )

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
    return _build_quote_payload(
        model_id=model_id,
        eligible=True,
        provider_requested=norm_provider,
        provider_selected="runpod",
        fallback_to_runpod=fallback_to_runpod,
        fallback_reason=fallback_reason,
        requires_runpod_spend_ack=requires_runpod_spend_ack,
        gpu_type=gpu_type,
        gpu_name=gpu_name,
        cloud_type=cloud_type,
        gpu_count=1,
        vram_gb=vram_gb,
        min_vram_gb=req_vram,
        hourly_usd=hourly_usd,
        fallback_gpu_type=fallback_gpu_type,
        fallback_cloud_type=fallback_cloud_type,
        low_usd=low_usd,
        high_usd=high_usd,
        low_hours=low_h,
        high_hours=high_h,
        live_pricing=live_pricing,
        kl_split=False,
        kl_gpu_type=None,
        kl_vram_floor=None,
        container_disk_gb=runpod_disk_gb,
        min_ram_gb=min_ram_gb,
        pod_runtime_hours_val=1.0,
        variants_requested=[],
        variants_to_run=[],
        already_uploaded=[],
        needs_donor=False,
        donor_bpw=None,
        insufficient_balance=insufficient_balance,
        error=None,
    )
