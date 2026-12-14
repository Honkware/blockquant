"""Hugging Face Hub download, upload, card publishing, and commit pinning."""
from __future__ import annotations

import json
import shutil
import threading
import time
from pathlib import Path
from typing import Any

from blockquant import cards
from blockquant.runner.config import RunnerConfig, _dir_size_gb, emit_event
from blockquant.runner.provenance import (
    _coerce_quant_config,
    _name_parts_for,
    _provenance,
    _written_quant_config,
)
from blockquant.runner.shard_stream import MANIFEST_FILENAME, prepare_streaming_manifest

_UPLOAD_TRIES = 4
# Non-retryable HTTP status codes; 429/5xx and socket drops retry with backoff.
_UPLOAD_TERMINAL = {400, 401, 403, 404, 413}


def _pin_heads(api, outputs: list[dict[str, Any]]) -> None:
    """Record each published repo's final commit SHA after cards and charts land."""
    for o in outputs:
        repo_id = o.get("hf_repo_id")
        if not repo_id:
            continue
        try:
            sha = api.model_info(repo_id).sha
        except Exception as e:
            print(
                f"[upload] {o['variant']} WARN could not read the head ({type(e).__name__})",
                flush=True,
            )
            continue
        o["hf_pinned"] = sha
        print(f"[upload] {o['variant']} pinned {repo_id}@{sha}", flush=True)


def _upload_folder_hb(
    api,
    path: str,
    repo_id: str,
    variant: str,
    *,
    events_path: Path | None = None,
):
    """Upload a quant folder on a worker thread with 20s heartbeats and retries."""
    for attempt in range(1, _UPLOAD_TRIES + 1):
        done, err = threading.Event(), {}

        def _do():
            try:
                err["commit"] = api.upload_folder(
                    folder_path=path,
                    repo_id=repo_id,
                    repo_type="model",
                )
            except Exception as exc:
                err["exc"] = exc
            finally:
                done.set()

        t = threading.Thread(target=_do, daemon=True)
        t.start()
        secs = 0
        while not done.wait(20):
            secs += 20
            print(f"[upload] {variant} pushing... {secs}s", flush=True)
            emit_event(
                "heartbeat",
                "upload",
                variant=variant,
                msg=f"pushing {secs}s",
                events_path=events_path,
            )
        t.join()
        exc = err.get("exc")
        if exc is None:
            return err.get("commit")
        code = getattr(getattr(exc, "response", None), "status_code", None)
        if code in _UPLOAD_TERMINAL or attempt == _UPLOAD_TRIES:
            raise exc
        wait = 30 * 2 ** (attempt - 1)
        print(
            f"[upload] {variant} attempt {attempt}/{_UPLOAD_TRIES} failed "
            f"({code or type(exc).__name__}); resuming in {wait}s",
            flush=True,
        )
        time.sleep(wait)


def _repo_quant_config(repo_id: str, hf_token: str) -> dict[str, Any]:
    """Read a published quant's quantization_config, or {} if unreadable."""
    try:
        from huggingface_hub import hf_hub_download

        p = hf_hub_download(repo_id, "config.json", token=hf_token or None)
        return json.loads(Path(p).read_text(encoding="utf-8")).get("quantization_config") or {}
    except Exception:
        return {}


def _repo_codebook(repo_id: str, hf_token: str, default: str = "mcg") -> str:
    return str(_repo_quant_config(repo_id, hf_token).get("codebook") or default)


def _finalize_cards(
    outputs: list[dict[str, Any]],
    model_id: str,
    model_name: str,
    owner: str,
    hf_token: str,
    head_bits: int | None,
    cal_rows: int | None,
    codebook: str,
    model_dir: Path,
    name_parts: dict[str, Any] | None = None,
    donor_repo: str = "",
    drafter_repo: str | None = None,
    *,
    api=None,
) -> None:
    """Render each variant's card with the full cross-variant table and commit README + kl.svg atomically."""
    from huggingface_hub import CommitOperationAdd, HfApi

    api = api or HfApi(token=hf_token)
    try:
        model_config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    except Exception:
        model_config = {}

    quant_rows = [
        {
            "variant": o["variant"],
            "head_bits": o.get("_head_bits", head_bits),
            "cal_rows": o.get("_cal_rows", cal_rows),
            "vision_bits": o.get("_vision_bits"),
            "sc": bool((o.get("_name_parts") or {}).get("sc")),
            "sc_lite": bool((o.get("_name_parts") or {}).get("sc_lite")),
            "mtp_bits": (o.get("_name_parts") or {}).get("mtp_bits"),
            "ngram_bits": (o.get("_name_parts") or {}).get("ngram_bits"),
            "hq": (o.get("_name_parts") or {}).get("hq"),
            "repo_id": o.get("hf_repo_id")
            or cards.exl3_repo_id(owner, model_name, o["variant"], **(o.get("_name_parts") or {})),
            "size_gb": o.get("_size_gb"),
            "url": o.get("hf_url")
            or "https://huggingface.co/"
            + cards.exl3_repo_id(owner, model_name, o["variant"], **(o.get("_name_parts") or {})),
            "kl_div": o.get("kl_div"),
            "kl_method": o.get("kl_method"),
        }
        for o in outputs
    ]

    license_id = cards.fetch_license(model_id, hf_token or None)
    collection_url = cards.collection_url_for(owner=owner, base_name=model_name, token=hf_token)

    for o in outputs:
        _np = o.get("_name_parts") or name_parts or {}
        repo_id = o.get("hf_repo_id") or cards.exl3_repo_id(
            owner, model_name, o["variant"], **_np
        )
        card = cards.render_exl3_card(
            base_repo=model_id,
            repo_id=repo_id,
            variant=o["variant"],
            head_bits=o.get("_head_bits", head_bits),
            vision_bits=o.get("_vision_bits"),
            cal_rows=o.get("_cal_rows", cal_rows),
            size_gb=o.get("_size_gb"),
            model_config=model_config,
            quant_rows=quant_rows,
            collection_url=collection_url,
            license_id=license_id,
            quantized_by=owner,
            codebook=o.get("_codebook", codebook),
            donor_repo=donor_repo or None,
            drafter_repo=drafter_repo,
            **{
                k: _np.get(k)
                for k in ("sc", "sc_lite", "mtp_bits", "ngram_bits", "hq")
                if _np.get(k) is not None
            },
        )
        ops = [
            CommitOperationAdd(
                path_in_repo="README.md",
                path_or_fileobj=card.encode("utf-8"),
            )
        ]
        # Commit README.md and kl.svg together so the card never links a missing chart.
        svg = cards.build_kl_svg(quant_rows, repo_id)
        if svg:
            ops.append(
                CommitOperationAdd(
                    path_in_repo="kl.svg",
                    path_or_fileobj=svg.encode("utf-8"),
                )
            )
        api.create_commit(
            repo_id=repo_id,
            repo_type="model",
            operations=ops,
            commit_message="Update model card",
        )
        print(f"[card] {o['variant']} written", flush=True)


def download_base_model(
    cfg: RunnerConfig,
    model_dir: Path,
    *,
    events_path: Path | None = None,
) -> tuple[Path, str | None]:
    """Download the base model weights (pinned to a single revision) and return (model_dir, base_revision)."""
    from huggingface_hub import hf_hub_download, snapshot_download

    from blockquant.weights import repo_weights

    base_revision = None
    if cfg.kl_only_repos:
        # Pin to the base revision the quants were built from before main moves.
        try:
            _bq = json.loads(
                Path(
                    hf_hub_download(
                        cfg.kl_only_repos[0],
                        "blockquant.json",
                        token=cfg.hf_token or None,
                    )
                ).read_text(encoding="utf-8")
            )
            base_revision = (_bq.get("base_model") or {}).get("revision") or base_revision
        except Exception as e:
            print(
                f"[kl] WARN no blockquant.json to pin the base from ({type(e).__name__}); "
                "using main",
                flush=True,
            )

    _info = None
    _files = None
    _nbytes = 0
    try:
        _info, _files, _nbytes = repo_weights(
            cfg.model_id,
            cfg.hf_token,
            cfg.subfolder or "",
            base_revision,
        )
        _total_gb = _nbytes / 1e9
        base_revision = base_revision or getattr(_info, "sha", None)
    except Exception as e:
        print(
            f"[download] WARN could not list the weights ({type(e).__name__}); "
            "fetching the whole repo",
            flush=True,
        )
        _total_gb = 0.0

    _file_list = list(_files) if isinstance(_files, list) else []
    _size_by_path: dict[str, int] = {}
    for _sib in getattr(_info, "siblings", ()) or ():
        _rfn = getattr(_sib, "rfilename", None)
        _sz = getattr(_sib, "size", None)
        if isinstance(_rfn, str) and _sz is not None:
            try:
                if int(_sz) > 0:
                    _size_by_path[_rfn] = int(_sz)
            except (TypeError, ValueError):
                pass
    _shard_candidates = [f for f in _file_list if f.endswith(".safetensors")]
    _shard_files = [(f, _size_by_path[f]) for f in _shard_candidates if f in _size_by_path]
    _can_stream = bool(_shard_candidates) and len(_shard_files) == len(_shard_candidates)

    use_streaming = False
    if _can_stream:
        if cfg.shard_streaming:
            use_streaming = True
            print("[download] shard streaming enabled by config", flush=True)
        elif _total_gb > 0:
            try:
                model_dir.parent.mkdir(parents=True, exist_ok=True)
                free_gb = shutil.disk_usage(model_dir.parent).free / (1024**3)
                parsed_v = []
                for _v in cfg.variants or ("4.0",):
                    try:
                        parsed_v.append(float(_v))
                    except (TypeError, ValueError):
                        pass
                max_bpw = max(parsed_v, default=4.0)
                quant_gb = _total_gb * (max_bpw / 16.0)
                donor_gb = (
                    _total_gb * (max(6.0, max_bpw) / 16.0)
                    if (cfg.sc and not cfg.kl_only_repos)
                    else 0.0
                )
                full_needed_gb = _total_gb + (2.0 * quant_gb if not cfg.kl_only_repos else 0.0) + donor_gb + 15.0
                if full_needed_gb > free_gb:
                    use_streaming = True
                    print(
                        f"[download] disk tight ({free_gb:.1f} GB free < {full_needed_gb:.1f} GB needed) "
                        "-> enabling on-demand shard streaming",
                        flush=True,
                    )
            except Exception:  # ignore: shutil.disk_usage or size check failure falls back to non-streaming
                pass

    if not _files:
        _files = [f"{cfg.subfolder}/*"] if cfg.subfolder else None

    manifest_path = model_dir.parent / MANIFEST_FILENAME
    _what = f"{cfg.model_id}/{cfg.subfolder}" if cfg.subfolder else cfg.model_id
    print(f"[download] {_what} ({_total_gb:.1f} GB) at {base_revision or 'main'} ...", flush=True)
    emit_event(
        "stage_start",
        "download",
        pct=0,
        msg=f"{_what} ({_total_gb:.1f} GB)",
        events_path=events_path,
    )

    if use_streaming:
        _non_shard = [f for f in _file_list if not f.endswith(".safetensors")]
        if _non_shard:
            snapshot_download(
                repo_id=cfg.model_id,
                revision=base_revision,
                local_dir=str(model_dir),
                token=cfg.hf_token or None,
                allow_patterns=_non_shard,
            )
        prepare_streaming_manifest(
            model_id=cfg.model_id,
            revision=base_revision,
            subfolder=cfg.subfolder or "",
            hf_token=cfg.hf_token,
            model_dir=model_dir,
            manifest_path=manifest_path,
            cache_dir=model_dir.parent / "shard_cache",
            shard_files=_shard_files,
        )
        print(
            f"[download] streaming manifest ready ({len(_shard_files)} shard headers cached)",
            flush=True,
        )
        emit_event(
            "stage_done",
            "download",
            pct=100,
            msg=f"streaming manifest ({len(_shard_files)} shards)",
            events_path=events_path,
        )
    else:
        manifest_path.unlink(missing_ok=True)
        _dl_done = threading.Event()
        _dl_err: dict[str, Exception] = {}

        def _do_download() -> None:
            try:
                snapshot_download(
                    repo_id=cfg.model_id,
                    revision=base_revision,
                    local_dir=str(model_dir),
                    token=cfg.hf_token or None,
                    allow_patterns=_files,
                )
            except Exception as exc:
                _dl_err["exc"] = exc
            finally:
                _dl_done.set()

        _dl_thread = threading.Thread(target=_do_download, daemon=True)
        _dl_thread.start()
        while not _dl_done.wait(20):
            gb = _dir_size_gb(model_dir) or 0.0
            if _total_gb > 0:
                pct = min(99, int(gb / _total_gb * 100))
                print(f"[download] {pct}% ({gb:.1f}/{_total_gb:.1f} GB)", flush=True)
                emit_event(
                    "progress",
                    "download",
                    pct=pct,
                    msg=f"{gb:.1f}/{_total_gb:.1f} GB",
                    events_path=events_path,
                )
            else:
                print(f"[download] {gb:.1f} GB downloaded...", flush=True)
                emit_event(
                    "heartbeat",
                    "download",
                    msg=f"{gb:.1f} GB downloaded",
                    events_path=events_path,
                )
        _dl_thread.join()
        if "exc" in _dl_err:
            raise _dl_err["exc"]
        print("[download] complete", flush=True)
        emit_event("stage_done", "download", pct=100, msg="complete", events_path=events_path)

    resolved_dir = model_dir
    if cfg.subfolder:
        resolved_dir = model_dir / cfg.subfolder
        if not (resolved_dir / "config.json").exists():
            raise FileNotFoundError(
                f"no config.json under {cfg.subfolder}/ after download; "
                f"got {sorted(p.name for p in resolved_dir.parent.iterdir())[:10]}"
            )
        print(f"[download] model root -> {resolved_dir}", flush=True)
    return resolved_dir, base_revision


def publish_variant(
    variant: str,
    out_dir: Path,
    work_dir: Path,
    rec: dict[str, Any],
    *,
    cfg: RunnerConfig,
    api,
    owner: str | None,
    model_name: str | None,
    base_revision: str | None,
    exllamav3_src: dict[str, Any],
    model_dir: Path,
    repo_ids: list[str],
    events_path: Path | None = None,
) -> None:
    """Inspect written quant config, publish one variant to Hugging Face, and clean up disk."""
    rec["_size_gb"] = _dir_size_gb(out_dir)
    _qc = _written_quant_config(out_dir)
    rec["_head_bits"] = _qc.get("head_bits", cfg.head_bits)
    rec["_codebook"] = _qc.get("codebook", cfg.codebook)
    rec["_cal_rows"] = (_qc.get("calibration") or {}).get("rows", cfg.cal_rows)
    rec["_vision_bits"] = _qc.get("vision_bits")
    rec["_mtp_bits"] = _qc.get("mtp_bits")
    rec["_name_parts"] = _name_parts_for(
        rec,
        sc=cfg.sc,
        sc_lite=cfg.sc_lite,
        head_bits=cfg.head_bits,
        vision_bits=cfg.vision_bits,
        pinned=cfg.pinned,
        mtp_bits=cfg.mtp_bits,
        ngram_bits=cfg.ngram_bits,
        model_dir=model_dir,
    )
    if not cfg.hf_token:
        return

    repo_id = cards.exl3_repo_id(owner, model_name, variant, **rec["_name_parts"])
    (out_dir / "blockquant.json").write_text(
        json.dumps(
            _provenance(
                repo_id=repo_id,
                variant=variant,
                rec=rec,
                name_parts=rec["_name_parts"],
                base_repo=cfg.model_id,
                base_revision=base_revision,
                subfolder=cfg.subfolder,
                codebook=cfg.codebook,
                cal_rows=cfg.cal_rows,
                cal_cols=cfg.cal_cols,
                donor_repo=cfg.donor_repo,
                exllamav3=exllamav3_src,
                job_id=cfg.job_id,
            ),
            indent=2,
        ),
        encoding="utf-8",
    )
    _coerce_quant_config(out_dir, variant)
    print(f"[upload] {variant} -> {repo_id} ...", flush=True)
    emit_event("stage_start", "upload", variant=variant, msg=repo_id, events_path=events_path)
    api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
    commit = _upload_folder_hb(api, str(out_dir), repo_id, variant, events_path=events_path)
    rec["hf_repo_id"] = repo_id
    rec["hf_revision"] = getattr(commit, "oid", None)
    if rec["hf_revision"]:
        print(f"[upload] {variant} commit {rec['hf_revision']}", flush=True)
    else:
        print(f"[upload] {variant} WARN upload returned no commit id", flush=True)
    rec["hf_url"] = f"https://huggingface.co/{repo_id}"
    repo_ids.append(repo_id)
    _gb = _dir_size_gb(out_dir)
    if _gb:
        print(f"[upload] {variant} size {_gb:.1f} GB", flush=True)
    print(f"[upload] {variant} done -> {rec['hf_url']}", flush=True)
    emit_event(
        "stage_done",
        "upload",
        variant=variant,
        pct=100,
        msg=rec["hf_url"],
        events_path=events_path,
    )
    shutil.rmtree(out_dir, ignore_errors=True)
    shutil.rmtree(work_dir, ignore_errors=True)
