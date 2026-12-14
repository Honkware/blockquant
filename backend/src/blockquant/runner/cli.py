"""Portable quantization runner entrypoint (RunPod, Colab, and local execution)."""
from __future__ import annotations

import base64
import contextlib
import importlib.util
import json
import os
import shutil
import sys
import time
import traceback
from dataclasses import replace as dc_replace
from pathlib import Path
from typing import Any

from blockquant import cards
from blockquant.runner.checkpoint import CheckpointManager, normalize_checkpoint_prefix
from blockquant.runner.config import (
    RunnerConfig,
    RunnerPaths,
    _dir_size_gb,
    _finish,
    emit_event,
    emit_result,
)
from blockquant.runner.convert import (
    _quant_drafter,
    build_convert_argv,
    run_convert_variant,
)
from blockquant.runner.eval_kl import _kl_div_eval
from blockquant.runner.kl_backfill import _backfill_sibling_kl, _kl_only
from blockquant.runner.kl_stream import PiggybackKLCollector
from blockquant.runner.sample import _sample_generate
from blockquant.runner.hub import (
    _finalize_cards,
    _pin_heads,
    download_base_model,
    publish_variant,
)
from blockquant.runner.provenance import _exllamav3_source
from blockquant.runner.sanitize import sanitize_model_dir
from blockquant.runner.selfcal_runner import (
    _measured_all,
    _run_sc_stages,
    _sc_cache_key,
    _sc_cache_repo,
    _sc_cache_restore,
    _sc_cache_save,
)
from blockquant.runner.shard_stream import (
    MANIFEST_FILENAME,
    StreamingShardCache,
    activate_shard_streaming,
)


def _all_variants_verified_published(variants: list[str], outputs: list[dict[str, Any]]) -> bool:
    by_v = {str(o.get("variant")): o for o in outputs}
    return bool(variants) and all(
        str(v) in by_v
        and bool(by_v[str(v)].get("hf_repo_id"))
        and bool(by_v[str(v)].get("hf_pinned"))
        for v in variants
    )



def run_job(cfg: RunnerConfig, paths: RunnerPaths) -> int:
    """Execute a complete quantization or KL-only job using env-configured paths."""
    kl_ref_state: dict[str, Any] = {}
    stream_stack = contextlib.ExitStack()
    shard_cache: StreamingShardCache | None = None
    manifest_path: Path | None = None
    t0 = time.time()
    events_path = paths.events_path
    try:
        exllamav3_src = _exllamav3_source()
        emit_event(
            "job_start",
            "init",
            msg=f"{cfg.model_id} ({','.join(cfg.variants)})",
            extra={"provider": paths.provider, "model_id": cfg.model_id, "variants": cfg.variants},
            events_path=events_path,
        )

        import torch

        n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
        card_desc = " | ".join(
            f"{torch.cuda.get_device_name(i)} "
            f"{torch.cuda.get_device_properties(i).total_memory / 1e9:.0f}GB"
            for i in range(n_gpus)
        )
        print(f"[gpu] CUDA: {torch.cuda.is_available()} | {n_gpus} device(s) | {card_desc}", flush=True)
        if n_gpus < cfg.gpu_count:
            print(f"[gpu] WARN rented {cfg.gpu_count} GPUs but torch sees {n_gpus}", flush=True)

        from huggingface_hub import HfApi, snapshot_download

        quant_root = paths.work_root
        quant_root.mkdir(parents=True, exist_ok=True)
        workspace = paths.workspace
        workspace.mkdir(parents=True, exist_ok=True)
        hf_cache = paths.hf_cache
        hf_cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(hf_cache))
        os.environ.setdefault("HF_HUB_CACHE", str(hf_cache / "hub"))
        os.environ["HF_HUB_DISABLE_XET"] = "1"
        print(
            f"[disk] all on local container disk: model+cache -> {workspace} | "
            f"outputs+work -> {quant_root}",
            flush=True,
        )

        if cfg.hf_token:
            os.environ["HF_TOKEN"] = cfg.hf_token

        try:
            import hf_transfer  # noqa: F401

            os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
            print("[download] hf_transfer enabled (parallel download)", flush=True)
        except Exception:
            os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

        model_dir, base_revision = download_base_model(cfg, paths.model_dir, events_path=events_path)
        cand_manifest = workspace / MANIFEST_FILENAME
        if cand_manifest.is_file():
            manifest_path = cand_manifest
            shard_cache = StreamingShardCache.from_manifest(manifest_path, hf_token=cfg.hf_token)
            stream_stack.callback(shard_cache.close)
            if importlib.util.find_spec("exllamav3.loader.safetensors") is not None:
                stream_stack.enter_context(activate_shard_streaming(shard_cache))
            print(
                f"[download] on-demand shard cache active ({len(shard_cache.shard_order)} shards)",
                flush=True,
            )

        api = owner = model_name = None
        repo_ids: list[str] = []
        if cfg.hf_token:
            api = HfApi(token=cfg.hf_token)
            model_name = cfg.model_id.split("/")[-1]
            owner = cfg.hf_org or api.whoami()["name"]

        ckpt: CheckpointManager | None = None
        completed_by_variant: dict[str, dict[str, Any]] = {}
        ckpt_repo = (paths.checkpoint_repo or cfg.checkpoint_repo).strip()
        ckpt_prefix = next(
            (
                p
                for p in (
                    normalize_checkpoint_prefix(paths.checkpoint_prefix),
                    normalize_checkpoint_prefix(cfg.checkpoint_prefix),
                    normalize_checkpoint_prefix(f"jobs/{cfg.job_id}" if cfg.job_id else ""),
                )
                if p
            ),
            "",
        )
        if ckpt_repo and ckpt_prefix and api is not None:
            ckpt = CheckpointManager(
                api=api,
                repo_id=ckpt_repo,
                prefix=ckpt_prefix,
                token=cfg.hf_token,
                min_interval_s=cfg.checkpoint_interval_s,
                events_path=events_path,
            )
            completed_by_variant = ckpt.restore_job_state(
                model_id=cfg.model_id,
                base_revision=base_revision or "",
            )

        sc_work = paths.sc_work
        sc_cached = False
        sc_cache_repo = None
        sc_cache_key = None
        if cfg.sc and api and owner and model_name:
            sc_cache_repo = _sc_cache_repo(owner, model_name)
            sc_cache_key = _sc_cache_key(
                cfg.model_id,
                base_revision or "",
                cfg.donor_repo,
                cfg.sc_cal_rows,
                cfg.sc_cal_cols,
            )
            sc_cached = _sc_cache_restore(
                api,
                sc_cache_repo,
                sc_cache_key,
                sc_work,
                trace_only=cfg.sc_lite,
            )
        if cfg.sc and not sc_cached and ckpt is not None:
            if ckpt.restore_selfcal(
                sc_work,
                model_id=cfg.model_id,
                base_revision=base_revision or "",
            ):
                if cfg.sc_lite:
                    sc_cached = (sc_work / "cal.safetensors").exists() and (sc_work / "trace.json").exists()
                else:
                    sc_cached = (
                        (sc_work / "cal.safetensors").exists()
                        and (sc_work / "rfn.json").exists()
                        and _measured_all(sc_work / "measure.json", sc_work / "rfn.json")
                    )

        donor_dir = workspace / "donor" if cfg.sc else None
        if cfg.sc and not sc_cached:
            if not cfg.donor_repo:
                raise ValueError("self-calibration needs a donor quant; none was given")
            need_donor = not (
                (sc_work / "cal.safetensors").exists()
                and (cfg.sc_lite or (sc_work / "rfn.json").exists())
            )
            if need_donor:
                print(f"[sc] donor {cfg.donor_repo} ...", flush=True)
                snapshot_download(
                    repo_id=cfg.donor_repo,
                    local_dir=str(donor_dir),
                    token=cfg.hf_token or None,
                )
                print(f"[sc] donor ready ({(_dir_size_gb(donor_dir) or 0.0):.1f} GB)", flush=True)
            else:
                print("[sc] trace and rfn restored from checkpoint; skipping donor download", flush=True)
        elif cfg.sc:
            print("[sc] calibration restored from cache; donor not needed", flush=True)

        sanitize_model_dir(model_dir)

        if cfg.kl_only_repos:
            drafter_repo = cfg.drafter_repo
            outputs = _kl_only(
                cfg.kl_only_repos,
                cfg.variants,
                model_dir=model_dir,
                scratch=quant_root,
                model_id=cfg.model_id,
                model_name=model_name or cfg.model_id.split("/")[-1],
                owner=owner or "",
                hf_token=cfg.hf_token,
                head_bits=cfg.head_bits,
                cal_rows=cfg.cal_rows,
                codebook=cfg.codebook,
                kl_rows=cfg.kl_rows,
                drafter_repo=drafter_repo,
            )
            return _finish(cfg, outputs, drafter_repo, t0, paths=paths)

        from exllamav3.conversion.convert_model import main as exl_main
        from exllamav3.conversion.convert_model import parser, prepare

        outputs: list[dict[str, Any]] = []
        variants = cfg.variants
        for variant in variants:
            if variant in completed_by_variant:
                rec = dict(completed_by_variant[variant])
                if rec.get("hf_repo_id"):
                    repo_ids.append(str(rec["hf_repo_id"]))
                outputs.append(rec)
                print(
                    f"[checkpoint] skipping already-published variant {variant} ({rec.get('hf_repo_id')})",
                    flush=True,
                )
                continue

            bpw = float(variant)
            out_dir = quant_root / f"output-{bpw}bpw"
            work_dir = quant_root / f"work-{bpw}"
            if (out_dir / "config.json").exists():
                print(f"[skip] {variant} already quantized at {out_dir}", flush=True)
                rec: dict[str, Any] = {"variant": variant, "path": str(out_dir)}
                try:
                    q = json.loads((out_dir / "bq_quality.json").read_text(encoding="utf-8"))
                    if q.get("kl_div") is not None:
                        rec["kl_div"] = float(q["kl_div"])
                        rec["kl_method"] = q.get("kl_method")
                except Exception:
                    pass
                publish_variant(
                    variant,
                    out_dir,
                    work_dir,
                    rec,
                    cfg=cfg,
                    api=api,
                    owner=owner,
                    model_name=model_name,
                    base_revision=base_revision,
                    exllamav3_src=exllamav3_src,
                    model_dir=model_dir,
                    repo_ids=repo_ids,
                    events_path=events_path,
                )
                if ckpt is not None:
                    ckpt.record_published_variant(
                        rec,
                        model_id=cfg.model_id,
                        base_revision=base_revision or "",
                    )
                outputs.append(rec)
                continue

            sc_recipe = sc_cal = None
            sc_timings: dict[str, float] = {}
            if cfg.sc:
                _cache_repo = sc_cache_repo if (api and owner) else None
                _cache_key = sc_cache_key if (api and owner) else None
                _save = (
                    (
                        lambda _name: (
                            _sc_cache_save(api, _cache_repo, _cache_key, sc_work)
                            if _cache_repo
                            else None,
                            ckpt.sync_selfcal(
                                sc_work,
                                model_id=cfg.model_id,
                                base_revision=base_revision or "",
                                stage=_name,
                                force=True,
                            )
                            if ckpt is not None
                            else None,
                        )
                    )
                    if (_cache_repo or ckpt is not None)
                    else None
                )
                _sc_ckpt_cb = (
                    (
                        lambda _name: ckpt.sync_selfcal(
                            sc_work,
                            model_id=cfg.model_id,
                            base_revision=base_revision or "",
                            stage=_name,
                        )
                    )
                    if ckpt is not None
                    else None
                )
                sc_recipe, sc_cal = _run_sc_stages(
                    model_dir,
                    donor_dir,
                    work_root=sc_work,
                    bpw=bpw,
                    head_bits=cfg.head_bits,
                    cal_rows=cfg.sc_cal_rows,
                    cal_cols=cfg.sc_cal_cols,
                    timings=sc_timings,
                    on_built=_save,
                    on_checkpoint=_sc_ckpt_cb,
                    trace_only=cfg.sc_lite,
                    events_path=events_path,
                    shard_manifest=manifest_path if shard_cache is not None else None,
                )

            resumed_work = False
            if ckpt is not None:
                resumed_work = ckpt.restore_work_dir(
                    variant,
                    work_dir,
                    model_id=cfg.model_id,
                    base_revision=base_revision or "",
                )

            argv = build_convert_argv(
                model_dir=model_dir,
                out_dir=out_dir,
                work_dir=work_dir,
                bpw=bpw,
                codebook=cfg.codebook,
                gpu_count=cfg.gpu_count,
                head_bits=cfg.head_bits,
                vision_bits=cfg.vision_bits,
                mtp_bits=cfg.mtp_bits,
                ngram_bits=cfg.ngram_bits,
                hq=cfg.hq,
                cal_rows=cfg.cal_rows,
                cal_cols=cfg.cal_cols,
                sc=cfg.sc,
                sc_recipe=sc_recipe,
                sc_cal=sc_cal,
                sc_cal_rows=cfg.sc_cal_rows,
                sc_cal_cols=cfg.sc_cal_cols,
                resume=resumed_work,
            )
            _work_ckpt_cb = (
                (
                    lambda _layer, _v=variant, _wd=work_dir: ckpt.sync_work_dir(
                        _v,
                        _wd,
                        model_id=cfg.model_id,
                        base_revision=base_revision or "",
                        layer=_layer,
                    )
                )
                if ckpt is not None
                else None
            )
            kl_collector = None
            _has_ref_stage = bool(
                kl_ref_state.get("stage")
                and (Path(str(kl_ref_state["stage"])) / "conf.safetensors").is_file()
            )
            if cfg.kl_eval and not resumed_work and not _has_ref_stage:
                _trace = sc_work / "trace.json"
                kl_collector = PiggybackKLCollector(
                    fp16_dir=model_dir,
                    ref_state=kl_ref_state,
                    work_dir=quant_root,
                    rows=cfg.kl_rows,
                    trace_path=_trace if _trace.is_file() else None,
                )
            quant_secs = run_convert_variant(
                variant=variant,
                model_dir=model_dir,
                argv=argv,
                parser=parser,
                prepare=prepare,
                exl_main=exl_main,
                events_path=events_path,
                work_dir=work_dir,
                resume=resumed_work,
                on_checkpoint=_work_ckpt_cb,
                checkpoint_layer_interval=cfg.checkpoint_layer_interval,
                checkpoint_interval_s=cfg.checkpoint_interval_s,
                kl_collector=kl_collector,
                compact_compile=bool(cfg.compact_compile or shard_cache is not None),
                shard_cache=shard_cache,
            )

            rec = {"variant": variant, "path": str(out_dir)}
            if cfg.sc:
                rec["_sc_timings"] = dict(sc_timings)
                rec["_sc_cal"] = {"rows": cfg.sc_cal_rows, "cols": cfg.sc_cal_cols}
            rec["_quantize_secs"] = quant_secs

            if cfg.kl_eval:
                print(f"[kl] {variant} measuring KL vs fp16 ...", flush=True)
                emit_event("stage_start", "kl", variant=variant, msg="evaluating", events_path=events_path)
                _trace = sc_work / "trace.json"
                stats, kl_method = _kl_div_eval(
                    out_dir,
                    model_dir,
                    rows=cfg.kl_rows,
                    trace_path=_trace if _trace.is_file() else None,
                    ref_state=kl_ref_state,
                )
                if stats is not None:
                    kl = stats["kld_median"]
                    rec["kl_div"] = kl
                    rec["kl_stats"] = stats
                    rec["kl_method"] = kl_method
                    print(
                        f"[kl] {variant} KL(fp16||quant) median {kl:.6f} "
                        f"mean {stats['kld']:.6f}",
                        flush=True,
                    )
                    emit_event(
                        "stage_done",
                        "kl",
                        variant=variant,
                        msg=f"median {kl:.6f}",
                        extra={"kl_div": kl},
                        events_path=events_path,
                    )
                    payload = json.dumps(
                        {
                            "kl_div": kl,
                            "kl_rows": cfg.kl_rows,
                            "kl_method": kl_method,
                            "kl_stats": stats,
                            "metric": "KL(fp16||quant) median",
                        }
                    )
                    try:
                        (out_dir / "bq_quality.json").write_text(payload, encoding="utf-8")
                    except Exception as e:
                        print(f"[kl] {variant} could not write bq_quality.json: {e}", flush=True)

            if cfg.test_prompt:
                emit_event(
                    "stage_start",
                    "testing",
                    variant=variant,
                    msg="Running sample prompt",
                    events_path=events_path,
                )
                print(f"[sample] {variant} generating reply ...", flush=True)
                resp = _sample_generate(out_dir, cfg.test_prompt)
                if resp:
                    rec["sample"] = resp
                    b64 = base64.b64encode(resp.encode("utf-8")).decode("ascii")
                    print(f"[sample] {variant} b64 {b64}", flush=True)

            publish_variant(
                variant,
                out_dir,
                work_dir,
                rec,
                cfg=cfg,
                api=api,
                owner=owner,
                model_name=model_name,
                base_revision=base_revision,
                exllamav3_src=exllamav3_src,
                model_dir=model_dir,
                repo_ids=repo_ids,
                events_path=events_path,
            )
            if ckpt is not None:
                ckpt.record_published_variant(
                    rec,
                    model_id=cfg.model_id,
                    base_revision=base_revision or "",
                )
            outputs.append(rec)

        drafter_repo = None
        if cfg.draft_model and api and owner:
            drafter_repo = _quant_drafter(
                cfg.draft_model,
                base_model=cfg.model_id,
                api=api,
                owner=owner,
                hf_token=cfg.hf_token,
                quant_root=quant_root,
                parser=parser,
                prepare=prepare,
                exl_main=exl_main,
            )

        if cfg.hf_token and owner and model_name:
            try:
                _finalize_cards(
                    outputs,
                    cfg.model_id,
                    model_name,
                    owner,
                    cfg.hf_token,
                    cfg.head_bits,
                    cfg.cal_rows,
                    cfg.codebook,
                    model_dir,
                    name_parts=cfg.initial_name_parts,
                    donor_repo=cfg.donor_repo,
                    drafter_repo=drafter_repo,
                )
            except Exception:
                print("[card] WARN skipped:\n" + traceback.format_exc(), flush=True)

            try:
                cards.ensure_collection(
                    owner=owner,
                    base_name=model_name,
                    token=cfg.hf_token,
                    item_repo_ids=repo_ids,
                )
            except Exception as exc:
                print(f"[collection] WARN skipped ({type(exc).__name__}: {exc})", flush=True)

            if cfg.backfill_kl:
                try:
                    _backfill_sibling_kl(
                        outputs=outputs,
                        model_id=cfg.model_id,
                        model_name=model_name,
                        owner=owner,
                        hf_token=cfg.hf_token,
                        head_bits=cfg.head_bits,
                        cal_rows=cfg.cal_rows,
                        codebook=cfg.codebook,
                        kl_rows=cfg.kl_rows,
                        model_dir=model_dir,
                        scratch_dir=workspace,
                        sc_work=sc_work,
                        ref_state=kl_ref_state,
                        donor_repo=cfg.donor_repo,
                        drafter_repo=drafter_repo,
                    )
                except Exception:
                    print("[backfill] WARN skipped:\n" + traceback.format_exc(), flush=True)

            _pin_heads(api, outputs)
            print("[upload] complete", flush=True)
            if ckpt is not None:
                if _all_variants_verified_published(variants, outputs):
                    ckpt.prune()
                else:
                    print(
                        f"[checkpoint] retaining {ckpt.prefix} (publish not verified for all variants)",
                        flush=True,
                    )

        if kl_ref_state.get("stage"):
            shutil.rmtree(kl_ref_state["stage"], ignore_errors=True)
            kl_ref_state["stage"] = None
        return _finish(cfg, outputs, drafter_repo, t0, paths=paths)
    except Exception as e:
        traceback.print_exc()
        err_msg = f"{type(e).__name__}: {e}"
        emit_result({"status": "failed", "error": err_msg}, result_path=paths.result_path)
        emit_event("error", "fatal", msg=err_msg, events_path=events_path)
        return 1
    finally:
        stream_stack.close()
        if kl_ref_state.get("stage"):
            shutil.rmtree(kl_ref_state["stage"], ignore_errors=True)


def main(argv: list[str] | None = None) -> int:
    """Load config from BQ_CONFIG_PATH (or --config) and execute the runner."""
    paths = RunnerPaths.from_env()
    keep_config = False
    args = list(sys.argv[1:] if argv is None else argv)
    i = 0
    while i < len(args):
        if args[i] == "--config" and i + 1 < len(args):
            paths = dc_replace(paths, config_path=Path(args[i + 1]))
            i += 2
        elif args[i] == "--keep-config":
            keep_config = True
            i += 1
        else:
            i += 1
    try:
        cfg = RunnerConfig.load_and_unlink(paths.config_path, unlink=not keep_config)
    except Exception as e:
        traceback.print_exc()
        err_msg = f"{type(e).__name__}: {e}"
        emit_result({"status": "failed", "error": err_msg}, result_path=paths.result_path)
        emit_event("error", "fatal", msg=err_msg, events_path=paths.events_path)
        return 1
    return run_job(cfg, paths)


if __name__ == "__main__":
    sys.exit(main())
