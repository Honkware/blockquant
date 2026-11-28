"""Thin local CLI entrypoint for running blockquant.runner directly on a local GPU.

Usage:
    python -m blockquant --model mistralai/Mistral-7B-Instruct-v0.3 --variants 4.0,5.0 --dry-run
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from blockquant.models import QuantConfig, QuantFormat
from blockquant.runner.cli import run_job
from blockquant.runner.config import RunnerConfig, RunnerPaths


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="BlockQuant local runner CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python -m blockquant --model mistralai/Mistral-7B-Instruct-v0.3 "
            "--variants 4.0 --dry-run\n"
            "  bq-pipeline --config ./job-config.json --workspace ./work\n"
        ),
    )
    parser.add_argument("--model", default="")
    parser.add_argument("--config", default="", help="Load runner config from an existing JSON file")
    parser.add_argument("--format", default="exl3", choices=["exl3"])
    parser.add_argument("--variants", default="4.0")
    parser.add_argument("--provider", default="local", choices=["local", "runpod", "colab"])
    parser.add_argument("--hf-org", default=os.environ.get("HF_ORG", ""))
    parser.add_argument(
        "--workspace",
        "--work-root",
        dest="workspace",
        default=os.environ.get("BQ_WORK_ROOT", "/tmp/blockquant-work"),
    )
    parser.add_argument("--result-path", default="")
    parser.add_argument("--events-path", default=os.environ.get("BQ_EVENTS_PATH", ""))
    parser.add_argument("--subfolder", default="")
    parser.add_argument("--codebook", default="mul1")
    parser.add_argument("--head-bits", type=int, default=None)
    parser.add_argument("--vision-bits", type=int, default=None)
    parser.add_argument("--cal-rows", type=int, default=None)
    parser.add_argument("--cal-cols", type=int, default=None)
    parser.add_argument("--sc", action="store_true")
    parser.add_argument("--sc-lite", action="store_true")
    parser.add_argument("--donor-repo", default="")
    parser.add_argument("--mtp-bits", type=float, default=None)
    parser.add_argument("--ngram-bits", type=int, default=None)
    parser.add_argument("--hq", type=int, default=None)
    parser.add_argument("--no-kl", action="store_true")
    parser.add_argument("--kl-rows", type=int, default=40)
    parser.add_argument("--backfill-kl", action="store_true")
    parser.add_argument("--test-prompt", default="")
    parser.add_argument("--draft-model", default="")
    parser.add_argument("--gpu-count", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    work_root = Path(args.workspace)
    result_path = Path(args.result_path) if args.result_path else (work_root / "bq-result.json")
    events_path = Path(args.events_path) if args.events_path else None

    if args.config:
        runner_cfg = RunnerConfig.load_and_unlink(args.config, unlink=False)
        if not runner_cfg.hf_token and os.environ.get("HF_TOKEN"):
            runner_cfg.hf_token = os.environ["HF_TOKEN"]
        config_path = Path(args.config)
    else:
        if not args.model:
            parser.error("--model is required unless --config is provided")
        variants = [v.strip() for v in args.variants.split(",") if v.strip()]
        # Validate core model/variant inputs using QuantConfig.
        qcfg = QuantConfig(
            model_id=args.model,
            format=QuantFormat(args.format),
            variants=variants,
            provider=args.provider,
            hf_org=args.hf_org,
            hf_token=os.environ.get("HF_TOKEN", ""),
            workspace_dir=work_root,
            head_bits=args.head_bits if args.head_bits is not None else 8,
            codebook=args.codebook,
        )
        runner_cfg = RunnerConfig.from_dict(
            {
                "model_id": qcfg.model_id,
                "variants": qcfg.variants,
                "hf_token": qcfg.hf_token,
                "hf_org": qcfg.hf_org,
                "head_bits": args.head_bits,
                "vision_bits": args.vision_bits,
                "gpu_count": args.gpu_count,
                "subfolder": args.subfolder,
                "sc": args.sc,
                "sc_lite": args.sc_lite,
                "donor_repo": args.donor_repo,
                "mtp_bits": args.mtp_bits,
                "ngram_bits": args.ngram_bits,
                "hq": args.hq,
                "cal_rows": args.cal_rows,
                "cal_cols": args.cal_cols,
                "codebook": qcfg.codebook,
                "kl_eval": not args.no_kl,
                "kl_rows": args.kl_rows,
                "backfill_kl": args.backfill_kl,
                "test_prompt": args.test_prompt,
                "draft_model": args.draft_model,
            }
        )
        config_path = work_root / "bq-config.json"

    paths = RunnerPaths(
        work_root=work_root,
        config_path=config_path,
        result_path=result_path,
        events_path=events_path,
        provider=args.provider,
    )

    if args.dry_run:
        print(f"DRY RUN: {runner_cfg.model_id}")
        print(f"  format={args.format} variants={runner_cfg.variants}")
        print(f"  provider={paths.provider} work_root={paths.work_root}")
        return 0

    return run_job(runner_cfg, paths)


if __name__ == "__main__":
    sys.exit(main())
