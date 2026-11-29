#!/usr/bin/env python3
"""Run CatBench for one model via ComputeBackend + RemoteJobRunner.

Usage:
    python backend/scripts/run_catbench_job.py --model Qwen/Qwen3-8B --out /tmp/cb.json
    python backend/scripts/run_catbench_job.py --model Qwen/Qwen3-8B --preflight
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import uuid
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

from dotenv import load_dotenv

from blockquant.orchestrator import JobRunSpec, RemoteJobRunner
from blockquant.planner import quote_catbench
from blockquant.preflight import DEFAULT_CATBENCH_MAX_GB, preflight_catbench
from blockquant.providers.base import ComputeSpec
from blockquant.providers.runpod.backend import RunPodBackend

load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env", override=False)


def _print_event(evt: dict) -> None:
    kind = evt.get("kind") or ""
    stage = evt.get("stage") or ""
    msg = evt.get("msg") or ""
    if msg:
        print(f"[{stage or kind or 'progress'}] {msg}", flush=True)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run CatBench for one model on Colab or RunPod")
    p.add_argument("--model", required=True, help="HuggingFace model ID")
    p.add_argument("--revision", default="", help="Branch, tag, or commit to bench")
    p.add_argument("--out", default="", help="Path to write the result JSON")
    p.add_argument("--preflight", action="store_true", help="Format and size check only; no compute")
    p.add_argument("--provider", choices=("auto", "colab", "runpod"), default="runpod")
    p.add_argument("--max-gb", type=float, default=DEFAULT_CATBENCH_MAX_GB)
    p.add_argument("--min-vram", type=int, default=0, help="Override VRAM floor derived from model size")
    p.add_argument("--max-price", type=float, default=2.60, help="RunPod $/hr ceiling")
    p.add_argument("--image", default=os.environ.get("RUNPOD_IMAGE", ""))
    p.add_argument("--hf-token", default=os.environ.get("HF_TOKEN", ""))
    p.add_argument("--runpod-api-key", default=os.environ.get("RUNPOD_API_KEY", ""))
    p.add_argument("--cloud", default="", help="SECURE or COMMUNITY (default: ALL)")
    p.add_argument("--poll-interval", type=int, default=15)
    p.add_argument("--max-runtime", type=int, default=3600)
    p.add_argument("--stall-timeout", type=int, default=1200)
    p.add_argument("--keep-pod", action="store_true")
    args = p.parse_args(argv)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))

    gate = preflight_catbench(
        args.model,
        revision=args.revision,
        hf_token=args.hf_token,
        max_gb=args.max_gb,
    )
    if args.preflight:
        print(json.dumps(gate), flush=True)
        return 0 if gate["ok"] else 1
    if not gate["ok"]:
        print(f"[joberror] {gate['error']}", flush=True)
        return 1

    base_gb = float(gate["gb"] or 0.0)
    backend = None
    colab_pool = None
    db = None
    try:
        if args.provider in ("auto", "colab"):
            from blockquant.db import Database
            from blockquant.providers.colab.backend import ColabBackend
            from blockquant.providers.colab.pool import ColabAccountPool

            db_path = os.environ.get("BLOCKQUANT_DB_PATH") or ""
            if db_path and os.environ.get("BLOCKQUANT_SECRET_KEY"):
                db = Database(db_path)
                colab_pool = ColabAccountPool(db=db)
                quote = quote_catbench(
                    model_id=gate["model_id"],
                    size_gb=base_gb,
                    min_vram=args.min_vram or None,
                    max_price=args.max_price,
                    provider=args.provider,
                    colab_pool=colab_pool,
                )
                if quote.get("provider_selected") == "colab":
                    backend = ColabBackend(pool=colab_pool)
                elif args.provider == "colab":
                    print(f"[joberror] {quote.get('fallback_reason') or 'Colab unavailable'}", flush=True)
                    return 1
            elif args.provider == "colab":
                print("[joberror] BLOCKQUANT_DB_PATH and BLOCKQUANT_SECRET_KEY are required for Colab", flush=True)
                return 1

        if backend is None:
            if not args.runpod_api_key:
                print("[joberror] RUNPOD_API_KEY is required for RunPod execution", flush=True)
                return 1
            backend = RunPodBackend(
                api_key=args.runpod_api_key,
                ssh_key_path=os.environ.get("RUNPOD_SSH_KEY_PATH", ""),
                default_image=args.image,
            )
            gpus = backend.list_gpu_types(gpu_count=1)
            quote = quote_catbench(
                model_id=gate["model_id"],
                size_gb=base_gb,
                min_vram=args.min_vram or None,
                max_price=args.max_price,
                provider="runpod",
                runpod_gpus=gpus,
            )

        job_id = uuid.uuid4().hex[:16]
        run_id = uuid.uuid4().hex[:16]
        spec = JobRunSpec(
            job_id=job_id,
            run_id=run_id,
            workload="catbench",
            entrypoint_module="blockquant.runner.catbench",
            compute=ComputeSpec(
                job_id=job_id,
                run_id=run_id,
                gpu_type=quote.get("gpu_type"),
                gpu_count=1,
                min_vram_gb=int(args.min_vram or quote.get("min_vram_gb") or 24),
                min_disk_gb=int(quote.get("container_disk_gb") or 60),
                min_ram_gb=int(quote.get("min_ram_gb") or 16),
                cloud_type=(args.cloud or str(quote.get("cloud_type") or "ALL")).upper(),
                max_price_per_hour=float(args.max_price),
                image=args.image or None,
            ),
            runner_config={
                "job_id": job_id,
                "model_id": gate["model_id"],
                "revision": gate["revision"],
                "hf_token": args.hf_token,
            },
            keep_instance=bool(args.keep_pod),
            max_runtime_s=int(args.max_runtime),
            stall_timeout_s=int(args.stall_timeout),
            poll_interval_s=float(args.poll_interval),
        )
        runner = RemoteJobRunner(on_event=_print_event)
        outcome = runner.run(backend, spec)
    finally:
        if backend is not None:
            try:
                backend.close()
            except Exception:
                pass
        if colab_pool is not None:
            try:
                colab_pool.close()
            except Exception:
                pass
        if db is not None:
            try:
                db.close()
            except Exception:
                pass

    if outcome.status != "complete" or not isinstance(outcome.result, dict):
        print(f"[joberror] {outcome.error or outcome.status}", flush=True)
        return 3
    if outcome.result.get("status") != "complete":
        print(f"[joberror] {outcome.result.get('error', 'unknown')}", flush=True)
        return 1

    result = dict(outcome.result)
    result["cost_usd"] = round(outcome.estimated_cost_usd, 3)
    result["wall_seconds"] = round(outcome.wall_time_s)
    if args.out:
        Path(args.out).write_text(json.dumps(result), encoding="utf-8")
        print(f"[catbench] result {args.out}", flush=True)
    else:
        print(json.dumps(result))
    print(f"[catbench] done in {outcome.wall_time_s:.0f}s ~ ${outcome.estimated_cost_usd:.2f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
