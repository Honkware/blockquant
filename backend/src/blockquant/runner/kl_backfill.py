"""Sibling KL backfilling and standalone KL-only scoring jobs."""
from __future__ import annotations

import json
import shutil
import traceback
from pathlib import Path
from typing import Any

from blockquant import cards
from blockquant.runner.config import _dir_size_gb
from blockquant.runner.eval_kl import _kl_div_eval
from blockquant.runner.hub import _finalize_cards, _pin_heads, _repo_quant_config
from blockquant.runner.provenance import _written_quant_config
from blockquant.runner.selfcal_runner import _sc_cache_repo


def _backfill_sibling_kl(
    *,
    outputs: list[dict[str, Any]],
    model_id: str,
    model_name: str,
    owner: str,
    hf_token: str,
    head_bits: int | None,
    cal_rows: int | None,
    codebook: str,
    kl_rows: int,
    model_dir: Path,
    scratch_dir: Path,
    max_eval: int = 8,
    sc_work: Path | None = None,
    ref_state: dict[str, Any] | None = None,
    donor_repo: str = "",
    drafter_repo: str | None = None,
) -> None:
    """Retroactively score KL on sibling EXL3 repos and atomically update their cards."""
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download, snapshot_download
    from huggingface_hub.utils import EntryNotFoundError

    api = HfApi(token=hf_token)

    def _repo_size_gb(repo_id: str):
        try:
            info = api.model_info(repo_id, files_metadata=True)
            total = sum((s.size or 0) for s in info.siblings if s.rfilename.endswith(".safetensors"))
            return (total / 1e9) or None
        except Exception:  # ignore: optional HF repo size lookup
            return None

    def _repo_prov(repo_id: str) -> dict:
        try:
            p = hf_hub_download(repo_id, "blockquant.json", token=hf_token or None)
            return json.loads(Path(p).read_text(encoding="utf-8"))
        except Exception:  # ignore: repo may lack blockquant.json
            return {}

    table: dict[str, dict[str, Any]] = {}
    for o in outputs:
        np_o = o.get("_name_parts") or {}
        repo = o.get("hf_repo_id") or cards.exl3_repo_id(owner, model_name, o["variant"], **np_o)
        table[repo] = {
            "repo": repo,
            "variant": o["variant"],
            "kl": o.get("kl_div"),
            "kl_method": o.get("kl_method"),
            "size_gb": o.get("_size_gb"),
            "codebook": o.get("_codebook", codebook),
            "head_bits": o.get("_head_bits", head_bits),
            "vision_bits": o.get("_vision_bits"),
            "cal_rows": o.get("_cal_rows", cal_rows),
            "sc": bool(np_o.get("sc")),
            "sc_lite": bool(np_o.get("sc_lite")),
            "mtp_bits": np_o.get("mtp_bits"),
            "ngram_bits": np_o.get("ngram_bits"),
            "hq": np_o.get("hq"),
            "donor_repo": donor_repo or None,
            "drafter_repo": drafter_repo,
        }
    new_repos = set(table)

    try:
        found = list(api.list_models(author=owner, search=f"{model_name}-exl3"))
    except Exception as e:
        print(f"[backfill] WARN repo list failed: {e}", flush=True)
        found = []
    siblings = []
    for m in found:
        slug = m.id.split("/")[-1]
        parsed = cards.parse_exl3_slug(slug, model_name)
        if parsed and m.id not in new_repos:
            siblings.append((parsed, m.id))

    if not siblings:
        print("[backfill] no existing siblings to fill", flush=True)
        return
    print(f"[backfill] siblings: {', '.join(r.split('/')[-1] for _, r in siblings)}", flush=True)

    _trace = (Path(sc_work) / "trace.json") if sc_work else Path("__no_trace__")
    own_ref_state = {} if ref_state is None else None
    active_ref = own_ref_state if ref_state is None else ref_state
    evaled = 0
    try:
        for parsed, repo in sorted(siblings, key=lambda x: (float(x[0]["variant"]), x[1])):
            v = parsed["variant"]
            size_gb = _repo_size_gb(repo)
            qcfg_v = _repo_quant_config(repo, hf_token)
            prov_v = _repo_prov(repo)
            q_v = prov_v.get("quant") or {}
            cb_v = str(qcfg_v.get("codebook") or q_v.get("codebook") or "mcg")
            hb_fallback = (
                parsed.get("head_bits")
                if parsed.get("head_bits") is not None
                else (q_v.get("head_bits") if q_v.get("head_bits") is not None else head_bits)
            )
            hb_v = qcfg_v.get("head_bits") if qcfg_v.get("head_bits") is not None else hb_fallback
            vb_fallback = (
                parsed.get("vision_bits")
                if parsed.get("vision_bits") is not None
                else q_v.get("vision_bits")
            )
            vb_v = (
                qcfg_v.get("vision_bits")
                if qcfg_v.get("vision_bits") is not None
                else vb_fallback
            )
            cr_v = (qcfg_v.get("calibration") or {}).get("rows") or q_v.get("cal_rows") or cal_rows
            cal_lbl = str(q_v.get("calibration") or "")
            sc_lite_v = bool(parsed.get("sc_lite") or cal_lbl == "self-sampled, trace only")
            sc_v = bool(parsed.get("sc") or cal_lbl == "self-sampled, measured") and not sc_lite_v
            mtp_v = (
                parsed.get("mtp_bits") if parsed.get("mtp_bits") is not None else q_v.get("mtp_bits")
            )
            ngram_v = (
                parsed.get("ngram_bits")
                if parsed.get("ngram_bits") is not None
                else q_v.get("ngram_bits")
            )
            hq_v = parsed.get("hq") if parsed.get("hq") is not None else q_v.get("hq")
            donor_v = q_v.get("donor_repo") or None
            drafter_v = q_v.get("drafter_repo") or prov_v.get("drafter_repo") or drafter_repo

            base_entry = {
                "repo": repo,
                "variant": v,
                "size_gb": size_gb,
                "codebook": cb_v,
                "head_bits": hb_v,
                "vision_bits": vb_v,
                "cal_rows": cr_v,
                "sc": sc_v,
                "sc_lite": sc_lite_v,
                "mtp_bits": mtp_v,
                "ngram_bits": ngram_v,
                "hq": hq_v,
                "donor_repo": donor_v,
                "drafter_repo": drafter_v,
            }

            existing = None
            existing_method = None
            try:
                qp = hf_hub_download(repo, "bq_quality.json", token=hf_token)
                qdata = json.loads(Path(qp).read_text(encoding="utf-8"))
                existing = qdata.get("kl_div")
                existing_method = qdata.get("kl_method")
            except EntryNotFoundError:
                existing = None
            except Exception:
                existing = None
            if existing is not None:
                table[repo] = {**base_entry, "kl": float(existing), "kl_method": existing_method}
                print(
                    f"[backfill] {repo.split('/')[-1]} already has KL={float(existing):.6f}",
                    flush=True,
                )
                continue
            if evaled >= max_eval:
                print(
                    f"[backfill] eval cap {max_eval} hit, leaving {repo.split('/')[-1]} for later",
                    flush=True,
                )
                table[repo] = {**base_entry, "kl": None, "kl_method": None}
                continue

            bdir = scratch_dir / f"backfill-{repo.split('/')[-1]}"
            kl = None
            _kl_method = None
            _stats = None
            try:
                print(f"[backfill] {repo.split('/')[-1]} downloading quant ...", flush=True)
                snapshot_download(
                    repo,
                    local_dir=str(bdir),
                    token=hf_token,
                    allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model", "tokenizer*"],
                )
                print(f"[backfill] {repo.split('/')[-1]} measuring KL vs fp16 ...", flush=True)
                _stats, _kl_method = _kl_div_eval(
                    bdir,
                    model_dir,
                    rows=kl_rows,
                    trace_path=_trace if _trace.is_file() else None,
                    ref_state=active_ref,
                )
                kl = _stats["kld_median"] if _stats else None
            except Exception as e:
                print(
                    f"[backfill] {repo.split('/')[-1]} eval failed: {type(e).__name__}: {e}",
                    flush=True,
                )
            finally:
                shutil.rmtree(bdir, ignore_errors=True)
            if kl is not None:
                evaled += 1
                try:
                    api.upload_file(
                        path_or_fileobj=json.dumps(
                            {
                                "kl_div": kl,
                                "kl_rows": kl_rows,
                                "kl_method": _kl_method,
                                "kl_stats": _stats,
                                "metric": "KL(fp16||quant) median",
                            }
                        ).encode("utf-8"),
                        path_in_repo="bq_quality.json",
                        repo_id=repo,
                    )
                    print(
                        f"[backfill] {repo.split('/')[-1]} KL={kl:.6f} -> bq_quality.json",
                        flush=True,
                    )
                except Exception as e:  # ignore: non-fatal quality upload failure; logged below
                    print(f"[backfill] {repo.split('/')[-1]} quality upload failed: {e}", flush=True)
            table[repo] = {**base_entry, "kl": kl, "kl_method": _kl_method}
    finally:
        if own_ref_state and own_ref_state.get("stage"):
            shutil.rmtree(own_ref_state["stage"], ignore_errors=True)

    try:
        model_config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    except Exception:
        model_config = {}
    default_rows_cal = int(cal_rows) if cal_rows else 250
    license_id = cards.fetch_license(model_id, hf_token or None)
    collection_url = cards.collection_url_for(owner=owner, base_name=model_name, token=hf_token)
    quant_rows = [
        {
            "variant": d["variant"],
            "head_bits": d.get("head_bits", head_bits),
            "cal_rows": int(d["cal_rows"]) if d.get("cal_rows") else default_rows_cal,
            "vision_bits": d.get("vision_bits"),
            "repo_id": d["repo"],
            "sc": bool(d.get("sc")),
            "sc_lite": bool(d.get("sc_lite")),
            "mtp_bits": d.get("mtp_bits"),
            "ngram_bits": d.get("ngram_bits"),
            "hq": d.get("hq"),
            "size_gb": d["size_gb"],
            "url": f"https://huggingface.co/{d['repo']}",
            "kl_div": d["kl"],
            "kl_method": d.get("kl_method"),
        }
        for d in sorted(table.values(), key=lambda x: (float(x["variant"]), x["repo"]))
    ]
    for d in sorted(table.values(), key=lambda x: (float(x["variant"]), x["repo"])):
        try:
            card = cards.render_exl3_card(
                base_repo=model_id,
                repo_id=d["repo"],
                variant=d["variant"],
                head_bits=d.get("head_bits", head_bits),
                vision_bits=d.get("vision_bits"),
                cal_rows=int(d["cal_rows"]) if d.get("cal_rows") else default_rows_cal,
                size_gb=d["size_gb"],
                model_config=model_config,
                quant_rows=quant_rows,
                collection_url=collection_url,
                license_id=license_id,
                quantized_by=owner,
                codebook=d["codebook"],
                donor_repo=d.get("donor_repo"),
                drafter_repo=d.get("drafter_repo"),
                **{
                    k: d.get(k)
                    for k in ("sc", "sc_lite", "mtp_bits", "ngram_bits", "hq")
                    if d.get(k) is not None
                },
            )
            ops = [
                CommitOperationAdd(
                    path_in_repo="README.md",
                    path_or_fileobj=card.encode("utf-8"),
                )
            ]
            svg = cards.build_kl_svg(quant_rows, d["repo"])
            if svg:
                ops.append(
                    CommitOperationAdd(
                        path_in_repo="kl.svg",
                        path_or_fileobj=svg.encode("utf-8"),
                    )
                )
            api.create_commit(
                repo_id=d["repo"],
                repo_type="model",
                operations=ops,
                commit_message="Update model card with backfilled KL",
            )
            print(f"[backfill] re-rendered card for {d['repo'].split('/')[-1]}", flush=True)
        except Exception as e:  # ignore: non-fatal card re-render failure; logged below
            print(f"[backfill] {d['repo'].split('/')[-1]} card re-render failed: {e}", flush=True)


def _kl_only(
    repos: list[str],
    variants: list[str],
    *,
    model_dir: Path,
    scratch: Path,
    model_id: str,
    model_name: str,
    owner: str,
    hf_token: str,
    head_bits: int | None,
    cal_rows: int | None,
    codebook: str,
    kl_rows: int,
    drafter_repo: str | None = None,
) -> list[dict[str, Any]]:
    """Measure KL for already-published quants on a larger card, update metadata, and pin heads."""
    from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download, snapshot_download

    api = HfApi(token=hf_token)
    outputs = []
    donor_repo = ""
    _trace = scratch / "sc-trace.json"
    try:
        _cache_repo = _sc_cache_repo(owner, model_name)
        _dl_trace = hf_hub_download(
            repo_id=_cache_repo,
            filename="trace.json",
            repo_type="dataset",
            token=hf_token or None,
        )
        shutil.copyfile(_dl_trace, _trace)
    except Exception:  # ignore: optional selfcal trace may not exist in cache
        pass

    kl_ref_state: dict[str, Any] = {}
    try:
        for repo, variant in zip(repos, variants):
            qdir = scratch / f"kl-{variant}bpw"
            rec: dict[str, Any] = {
                "variant": variant,
                "hf_repo_id": repo,
                "hf_url": f"https://huggingface.co/{repo}",
            }
            try:
                print(f"[kl] {variant} downloading {repo} ...", flush=True)
                snapshot_download(
                    repo,
                    local_dir=str(qdir),
                    token=hf_token,
                    allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model", "tokenizer*"],
                )
                prov_file = qdir / "blockquant.json"
                prov = (
                    json.loads(prov_file.read_text(encoding="utf-8"))
                    if prov_file.exists()
                    else None
                )
                q = (prov or {}).get("quant") or {}
                qc = _written_quant_config(qdir)
                cal_label = str(q.get("calibration") or "")
                is_sc_lite = cal_label == "self-sampled, trace only"
                is_sc = cal_label == "self-sampled, measured"
                np_dict: dict[str, Any] = {
                    k: q[k] for k in ("mtp_bits", "ngram_bits", "hq") if q.get(k) is not None
                }
                if is_sc_lite:
                    np_dict["sc_lite"] = True
                elif is_sc:
                    np_dict["sc"] = True
                else:
                    try:
                        _parsed = cards.parse_exl3_slug(repo.split("/")[-1], model_name)
                        if _parsed:
                            if _parsed.get("sc_lite"):
                                np_dict["sc_lite"] = True
                            elif _parsed.get("sc"):
                                np_dict["sc"] = True
                            for _k in ("head_bits", "vision_bits", "mtp_bits", "ngram_bits", "hq"):
                                if _parsed.get(_k) is not None and _k not in np_dict:
                                    np_dict[_k] = _parsed[_k]
                    except Exception:  # ignore: best-effort name-part parse from existing repo
                        pass
                hb_val = (
                    qc.get("head_bits")
                    if qc.get("head_bits") is not None
                    else q.get("head_bits", head_bits)
                )
                vb_val = (
                    qc.get("vision_bits")
                    if qc.get("vision_bits") is not None
                    else q.get("vision_bits")
                )
                if np_dict.get("sc") or np_dict.get("sc_lite"):
                    if hb_val is not None:
                        np_dict["head_bits"] = hb_val
                    if vb_val is not None:
                        np_dict["vision_bits"] = vb_val
                if q.get("donor_repo") and not donor_repo:
                    donor_repo = q["donor_repo"]
                rec.update(
                    {
                        "_size_gb": _dir_size_gb(qdir),
                        "_head_bits": hb_val,
                        "_codebook": qc.get("codebook", q.get("codebook", codebook)),
                        "_cal_rows": (qc.get("calibration") or {}).get(
                            "rows", q.get("cal_rows", cal_rows)
                        ),
                        "_vision_bits": vb_val,
                        "_name_parts": np_dict,
                    }
                )
                print(f"[kl] {variant} measuring KL vs fp16 ...", flush=True)
                stats, kl_method = _kl_div_eval(
                    qdir,
                    model_dir,
                    rows=kl_rows,
                    trace_path=_trace if _trace.is_file() else None,
                    ref_state=kl_ref_state,
                )
                if stats is not None:
                    kl = stats["kld_median"]
                    rec.update(kl_div=kl, kl_stats=stats, kl_method=kl_method)
                    print(
                        f"[kl] {variant} KL(fp16||quant) median {kl:.6f} "
                        f"mean {stats['kld']:.6f}",
                        flush=True,
                    )
                    ops = [
                        CommitOperationAdd(
                            path_in_repo="bq_quality.json",
                            path_or_fileobj=json.dumps(
                                {
                                    "kl_div": kl,
                                    "kl_rows": kl_rows,
                                    "kl_method": kl_method,
                                    "kl_stats": stats,
                                    "metric": "KL(fp16||quant) median",
                                }
                            ).encode("utf-8"),
                        )
                    ]
                    if prov is not None:
                        prov["quality"] = {
                            "kl_median": kl,
                            "method": kl_method,
                            "file": "bq_quality.json",
                        }
                        ops.append(
                            CommitOperationAdd(
                                path_in_repo="blockquant.json",
                                path_or_fileobj=json.dumps(prov, indent=2).encode("utf-8"),
                            )
                        )
                    api.create_commit(
                        repo_id=repo,
                        repo_type="model",
                        operations=ops,
                        commit_message="Add the KL eval",
                    )
            except Exception as e:  # ignore: per-variant KL failure is logged and skipped
                print(f"[kl] WARN {variant} KL failed: {type(e).__name__}: {e}", flush=True)
            finally:
                shutil.rmtree(qdir, ignore_errors=True)
            outputs.append(rec)
    finally:
        if kl_ref_state.get("stage"):
            shutil.rmtree(kl_ref_state["stage"], ignore_errors=True)
        try:
            _trace.unlink(missing_ok=True)
        except OSError:
            pass

    if any(o.get("kl_div") is not None for o in outputs):
        try:
            _finalize_cards(
                outputs,
                model_id,
                model_name,
                owner,
                hf_token,
                head_bits,
                cal_rows,
                codebook,
                model_dir,
                donor_repo=donor_repo,
                drafter_repo=drafter_repo,
            )
        except Exception:  # ignore: non-fatal card update failure; traceback logged below
            print("[card] WARN skipped:\n" + traceback.format_exc(), flush=True)
    _pin_heads(api, outputs)
    return outputs
