"""Post-quant KL-divergence evaluation and compatibility facade re-exports."""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from blockquant.runner.kl_stream import (
    PiggybackKLCollector,
    _available_cuda_bytes,
    _build_kl_rows,
    _estimate_resident_vram_bytes,
    _infer_device,
    _is_oom_error,
    _load_one_module,
    _mod_is_loaded,
    _should_stream_model,
    _step_module_rows,
    _stream_forward_rows,
    _trace_subset,
    _unload_one_module,
)
from blockquant.runner.selfcal_runner import _selfcal_dir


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
        kl_data = _build_kl_rows(
            fp16_dir,
            rows=rows,
            seq_len=seq_len,
            trace_path=trace_path,
            project=project,
            corpus=corpus,
            sub=sub,
        )
        ids = kl_data["ids"]
        ranges = kl_data["ranges"]
        trace_vocab = kl_data["trace_vocab"]
        tcfg = Config.from_directory(str(quant_dir))
        tokenizer = Tokenizer.from_config(tcfg)
        vocab = trace_vocab or tokenizer.actual_vocab_size
        method = (
            f"qbench · {corpus} · {ids.shape[0]} rows"
            if corpus != "wiki2"
            else f"qbench · {corpus} · {rows}×{seq_len}"
        )
        seqs = kl_data["seqs"]
    except Exception as e:
        print(f"[kl] WARN test data failed: {type(e).__name__}: {e}", flush=True)
        return None, ""

    cache_len = kl_data["cache_len"]

    def _forward_rows(model_dir, on_row, *, on_retry_reset=None) -> None:
        config = Config.from_directory(str(model_dir))
        config.override_dynamic_seq_len(cache_len)
        if _should_stream_model(Path(model_dir), config, torch):
            print(f"[kl] streaming {Path(model_dir).name} layer-by-layer (exceeds free VRAM)", flush=True)
            _stream_forward_rows(Path(model_dir), seqs, on_row, cache_len=cache_len, config=config)
            return

        model = Model.from_config(config)
        cache = Cache(model, max_num_tokens=cache_len)
        try:
            model.load()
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
        except Exception as exc:
            if not _is_oom_error(exc, torch):
                raise
            print(f"[kl] {Path(model_dir).name} hit VRAM OOM; retrying layer-by-layer", flush=True)
            try:
                model.unload()
            except Exception:
                pass
            del model, cache
            model = None
            cache = None
            try:
                torch.cuda.empty_cache()
            except Exception:  # ignore: best-effort CUDA cache release on teardown
                pass
            if on_retry_reset is not None:
                on_retry_reset()
            _stream_forward_rows(Path(model_dir), seqs, on_row, cache_len=cache_len, config=config)
        finally:
            if model is not None:
                try:
                    model.unload()
                except Exception:  # ignore: best-effort model teardown after eval
                    pass
                del model
            if cache is not None:
                del cache
            del config
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass

    ref_key = kl_data["ref_key"]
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
            try:
                conf_rows: list = []
                _forward_rows(
                    fp16_dir,
                    lambda i, lg: save_reference_row(str(stage), i, lg, ranges[i], conf_rows),
                    on_retry_reset=conf_rows.clear,
                )
                save_tensors(str(stage / "conf.safetensors"), {"conf": torch.cat(conf_rows)})
            except Exception as e:
                if _is_oom_error(e, torch) and ref_state is not None:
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

        def _reset_stats() -> None:
            nonlocal stats
            stats = DiffStats(ids, ranges, vocab, str(stage))

        if _kl_kernel_usable():
            _forward_rows(quant_dir, lambda i, lg: stats(i, lg), on_retry_reset=_reset_stats)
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

            _forward_rows(quant_dir, _cmp, on_retry_reset=_reset_stats)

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


# Compatibility re-exports preserving the previous eval_kl facade surface.
from blockquant.runner.kl_backfill import _backfill_sibling_kl, _kl_only  # noqa: E402,F401
from blockquant.runner.sample import _sample_generate  # noqa: E402,F401

__all__ = [
    "PiggybackKLCollector",
    "_available_cuda_bytes",
    "_backfill_sibling_kl",
    "_build_kl_rows",
    "_estimate_resident_vram_bytes",
    "_infer_device",
    "_is_oom_error",
    "_kl_div_eval",
    "_kl_kernel_usable",
    "_kl_only",
    "_load_one_module",
    "_mod_is_loaded",
    "_sample_generate",
    "_selfcal_dir",
    "_should_stream_model",
    "_step_module_rows",
    "_stream_forward_rows",
    "_trace_subset",
    "_unload_one_module",
]
