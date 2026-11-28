"""Post-quant KL-divergence evaluation, sample generation, sibling backfill, and KL-only runs."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import traceback
from pathlib import Path
from typing import Any

from blockquant import cards
from blockquant.runner.config import _dir_size_gb
from blockquant.runner.hub import _finalize_cards, _pin_heads, _repo_quant_config
from blockquant.runner.provenance import _written_quant_config
from blockquant.runner.selfcal_runner import _sc_cache_repo, _selfcal_dir


def _kl_kernel_usable() -> bool:
    """Probe exllamav3's CUDA compute_kl_div in a subprocess to avoid pod-wide segfaults."""
    probe = (
        "import torch;"
        "from exllamav3.util.measures import compute_kl_div;"
        "a=torch.randn(4,128,device='cuda');b=torch.randn(4,128,device='cuda');"
        "r=compute_kl_div(a,b,128);"
        "assert torch.isfinite(r).all();"
        "print('ok')"
    )
    try:
        p = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            timeout=120,
            text=True,
        )
    except Exception as e:
        print(f"[kl] kernel probe failed to run ({type(e).__name__}); using torch", flush=True)
        return False
    if p.returncode == 0 and "ok" in p.stdout:
        return True
    why = f"exit {p.returncode}" + (
        f", {p.stderr.strip().splitlines()[-1]}" if p.stderr.strip() else ""
    )
    print(f"[kl] compute_kl_div unusable ({why}); using torch", flush=True)
    return False


def _trace_subset(trace_path, rows: int) -> Path | None:
    """Write a strided `rows`-row subset of a qbench trace next to trace_path."""
    try:
        trace_path = Path(trace_path)
        if not trace_path.is_file():
            return None
        data = json.loads(trace_path.read_text(encoding="utf-8"))
        all_rows = data.get("rows") or []
        if not all_rows:
            return None
        if len(all_rows) > rows:
            step = len(all_rows) / rows
            data["rows"] = [
                all_rows[min(len(all_rows) - 1, int(i * step))] for i in range(rows)
            ]
        out = trace_path.with_name(f"{trace_path.stem}-eval{rows}.json")
        out.write_text(json.dumps(data), encoding="utf-8")
        return out
    except Exception as e:
        print(f"[kl] WARN trace unusable ({type(e).__name__}: {e}); using wiki2", flush=True)
        return None


def _kl_div_eval(
    quant_dir: Path,
    fp16_dir: Path,
    rows: int = 10,
    seq_len: int = 2048,
    trace_path: Path | None = None,
    ref_state: dict[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, str]:
    """Compute qbench KL(fp16 || quant) over self-sampled trace or wiki2."""
    if ref_state is not None and ref_state.get("fp16_oom"):
        print("[kl] skipping eval: fp16 reference OOMed earlier in this job", flush=True)
        return None, ""
    try:
        import torch
        from exllamav3 import Cache, Config, Model, Tokenizer

        _sc = _selfcal_dir()
        if _sc is None:
            print("[kl] WARN vendored qbench not found; no KL this run", flush=True)
            return None, ""
        if str(_sc) not in sys.path:
            sys.path.insert(0, str(_sc))
        from eval.qbench.data import QCache, get_test_rows, save_tensors
        from eval.qbench.measure import DiffStats, print_stats, save_reference_row
    except Exception as e:
        print(f"[kl] WARN import failed: {type(e).__name__}: {e}", flush=True)
        return None, ""

    try:
        project: dict[str, Any] = {
            "tokenizer": {"source": str(fp16_dir), "template": True},
            "logit_cache": {"dir": str(fp16_dir.parent), "max_size_gb": 50},
        }
        sub = _trace_subset(trace_path, rows) if trace_path else None
        if sub is not None:
            project["test_trace"] = str(sub)
            corpus = "self-sampled trace"
        else:
            project["test_data"] = {
                "source": "wiki2",
                "rows": rows,
                "length": seq_len,
                "stride": seq_len,
            }
            corpus = "wiki2"
        qcache = QCache(project["logit_cache"])
        ids, ranges, trace_vocab = get_test_rows(project, qcache)
        tcfg = Config.from_directory(str(quant_dir))
        tokenizer = Tokenizer.from_config(tcfg)
        vocab = trace_vocab or tokenizer.actual_vocab_size
        method = (
            f"qbench · {corpus} · {ids.shape[0]} rows"
            if corpus != "wiki2"
            else f"qbench · {corpus} · {rows}×{seq_len}"
        )
        seqs = [ids[i : i + 1, :] for i in range(ids.shape[0])]
    except Exception as e:
        print(f"[kl] WARN test data failed: {type(e).__name__}: {e}", flush=True)
        return None, ""

    row_len = ids.shape[-1]
    cache_len = -(-row_len // 256) * 256

    def _forward_rows(model_dir, on_row) -> None:
        config = Config.from_directory(str(model_dir))
        config.override_dynamic_seq_len(cache_len)
        model = Model.from_config(config)
        cache = Cache(model, max_num_tokens=cache_len)
        model.load()
        try:
            for i, seq in enumerate(seqs):
                params = {
                    "attn_mode": "flash_attn",
                    "cache": cache,
                    "past_len": 0,
                    "batch_shape": (1, cache_len),
                }
                logits = model.forward(seq, params=params)
                on_row(i, logits)
                # Return hybrid/linear-attn recurrent state slots after each independent row.
                try:
                    cache.reset_states()
                except AttributeError:
                    pass
        finally:
            try:
                model.unload()
            except Exception:
                pass
            del model, cache, config
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    ref_key = (
        str(fp16_dir),
        corpus,
        int(ids.shape[0]),
        int(ids.shape[-1]),
        str(sub) if sub is not None else "",
    )
    reused_stage = (
        ref_state is not None
        and ref_state.get("key") == ref_key
        and ref_state.get("stage")
        and (Path(ref_state["stage"]) / "conf.safetensors").is_file()
    )
    if reused_stage:
        stage = Path(ref_state["stage"])
        keep_stage = True
    else:
        if ref_state is not None and ref_state.get("stage"):
            shutil.rmtree(ref_state["stage"], ignore_errors=True)
            ref_state.pop("stage", None)
            ref_state.pop("key", None)
        stage = Path(tempfile.mkdtemp(prefix="klstage-", dir=str(quant_dir.parent)))
        keep_stage = False
    try:
        if not reused_stage:
            oom_types = (getattr(torch.cuda, "OutOfMemoryError", MemoryError),)
            try:
                conf_rows: list = []
                _forward_rows(
                    fp16_dir,
                    lambda i, lg: save_reference_row(str(stage), i, lg, ranges[i], conf_rows),
                )
                save_tensors(str(stage / "conf.safetensors"), {"conf": torch.cat(conf_rows)})
            except Exception as e:
                is_oom = isinstance(e, oom_types) or "out of memory" in str(e).lower()
                if is_oom and ref_state is not None:
                    ref_state["fp16_oom"] = True
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
                print(f"[kl] WARN fp16 reference failed: {type(e).__name__}: {e}", flush=True)
                return None, ""
            if ref_state is not None:
                ref_state["stage"] = str(stage)
                ref_state["key"] = ref_key
                keep_stage = True

        stats = DiffStats(ids, ranges, vocab, str(stage))
        if _kl_kernel_usable():
            _forward_rows(quant_dir, lambda i, lg: stats(i, lg))
        else:
            # Chunked torch fallback in 256-token slices to bound fp32 VRAM over large vocabs.
            from eval.qbench.data import load_tensor
            from exllamav3.util.measures import compute_target_log_probs

            def _cmp(r, logits):
                a, b = ranges[r]
                lg = logits[:, a:b, :].float()
                lg.clamp_(min=-200.0)
                tgt = ids[r, a + 1 : b].view(1, -1).to(lg.device)
                lp = compute_target_log_probs(lg[:, :-1, :], tgt, min(vocab, lg.shape[-1]))
                fin = torch.isfinite(lp)
                stats.logprob_sum += lp[fin].sum().item()
                stats.logprob_count += fin.sum().item()
                stats.total_count += tgt.numel()
                ref = load_tensor(str(stage / f"row_{r:06d}.safetensors"), "logits")
                ref = ref.to(lg.device).float()
                kv = min(vocab, lg.shape[-1], ref.shape[-1])
                qi, fi = lg.squeeze(0)[..., :kv], ref.squeeze(0)[..., :kv]
                n_tok = min(qi.shape[0], fi.shape[0])
                chunks = []
                for c0 in range(0, n_tok, 256):
                    c1 = min(c0 + 256, n_tok)
                    log_p = torch.log_softmax(fi[c0:c1], dim=-1)
                    log_q = torch.log_softmax(qi[c0:c1], dim=-1)
                    kl_c = (log_p.exp() * (log_p - log_q)).sum(-1)
                    chunks.append(kl_c.flatten().float().cpu())
                if chunks:
                    stats.kl_toks.append(torch.cat(chunks))
                del ref

            _forward_rows(quant_dir, _cmp)

        res = stats.results()
        if "kld" not in res:
            return None, ""
        print_stats(f"{quant_dir.name}", res)
        return res, method
    except Exception as e:
        print(f"[kl] WARN eval failed: {type(e).__name__}: {e}", flush=True)
        return None, ""
    finally:
        if not keep_stage:
            shutil.rmtree(stage, ignore_errors=True)


def _sample_generate(quant_dir: Path, prompt: str, max_new_tokens: int = 256) -> str | None:
    """Generate one greedy sample completion from a freshly quantized model."""
    if "svg" in prompt.lower():
        max_new_tokens = max(max_new_tokens, 2048)
    try:
        import torch
        from exllamav3 import Cache, Config, Generator, GreedySampler, Model, Tokenizer
    except Exception as e:
        print(f"[sample] WARN import failed: {type(e).__name__}: {e}", flush=True)
        return None

    model = None
    try:
        text, special = prompt, False
        stop: list = []
        end_strs = ("<|im_end|>", "<|eot_id|>", "<|end|>", "<end_of_turn>")
        try:
            from transformers import AutoTokenizer

            hf_tok = AutoTokenizer.from_pretrained(str(quant_dir))
            if getattr(hf_tok, "chat_template", None):
                text = hf_tok.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    add_generation_prompt=True,
                    tokenize=False,
                )
                special = True
            if hf_tok.eos_token_id is not None:
                stop.append(hf_tok.eos_token_id)
            for t in end_strs:
                tid = hf_tok.convert_tokens_to_ids(t)
                if isinstance(tid, int) and tid >= 0 and tid != hf_tok.unk_token_id:
                    stop.append(tid)
        except Exception:
            text, special = prompt, False

        config = Config.from_directory(str(quant_dir))
        model = Model.from_config(config)
        cache = Cache(model, max_num_tokens=4096)
        model.load()
        tokenizer = Tokenizer.from_config(config)
        gen = Generator(model, cache, tokenizer)
        out = gen.generate(
            prompt=text,
            max_new_tokens=max_new_tokens,
            sampler=GreedySampler(),
            completion_only=True,
            encode_special_tokens=special,
            add_bos=not special,
            stop_conditions=(list(dict.fromkeys(stop)) or None),
        )
        resp = out if isinstance(out, str) else (out[0] if out else "")
        resp = (resp or "").strip()
        for t in end_strs + ("<|endoftext|>",):
            if t in resp:
                resp = resp.split(t, 1)[0].strip()
        return resp or None
    except Exception as e:
        print(f"[sample] WARN generation failed: {type(e).__name__}: {e}", flush=True)
        return None
    finally:
        try:
            if model is not None:
                model.unload()
        except Exception:
            pass
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass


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
        except Exception:
            return None

    def _repo_prov(repo_id: str) -> dict:
        try:
            p = hf_hub_download(repo_id, "blockquant.json", token=hf_token or None)
            return json.loads(Path(p).read_text(encoding="utf-8"))
        except Exception:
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
                except Exception as e:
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
        except Exception as e:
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
    except Exception:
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
                    except Exception:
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
            except Exception as e:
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
        except Exception:
            print("[card] WARN skipped:\n" + traceback.format_exc(), flush=True)
    _pin_heads(api, outputs)
    return outputs
