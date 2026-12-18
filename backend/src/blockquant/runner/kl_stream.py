"""Layer-by-layer streaming forward pass, KL reference preparation, and conversion piggybacking."""
from __future__ import annotations

import contextlib
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

from blockquant.runner.selfcal_runner import _selfcal_dir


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
    except Exception as e:  # ignore: fall back to wiki2 corpus when trace is unusable
        print(f"[kl] WARN trace unusable ({type(e).__name__}: {e}); using wiki2", flush=True)
        return None


def _available_cuda_bytes(torch: Any) -> int:
    """Return total free VRAM bytes across visible CUDA devices, or 0 if unavailable."""
    try:
        if not torch.cuda.is_available():
            return 0
        count = torch.cuda.device_count()
        if count <= 0:
            return 0
        return sum(int(torch.cuda.mem_get_info(d)[0]) for d in range(count))
    except Exception:  # ignore: CUDA unavailable or mock torch in CPU tests
        return 0


def _estimate_resident_vram_bytes(model_dir: Path, config: Any = None) -> int:
    """Estimate total weight bytes needed for resident loading of `model_dir`."""
    try:
        model_real = os.path.realpath(str(model_dir))
        for parent in (model_dir.parent, model_dir.parent.parent):
            manifest = parent / "shard_stream_manifest.json"
            if manifest.is_file():
                data = json.loads(manifest.read_text(encoding="utf-8"))
                manifest_real = os.path.realpath(str(data.get("model_dir_real") or ""))
                if manifest_real and manifest_real != model_real:
                    continue
                shards = data.get("shards") or []
                if isinstance(shards, list):
                    total = sum(int(s.get("size_bytes") or 0) for s in shards if isinstance(s, dict))
                    if total > 0:
                        return total
    except Exception:  # ignore: fall through to index-based size estimator
        pass
    try:
        idx = model_dir / "model.safetensors.index.json"
        if idx.is_file():
            data = json.loads(idx.read_text(encoding="utf-8"))
            meta_total = int((data.get("metadata") or {}).get("total_size") or 0)
            if meta_total > 0:
                return meta_total
    except Exception:  # ignore: fall through to local safetensors glob
        pass
    try:
        total = sum(p.stat().st_size for p in model_dir.glob("*.safetensors") if p.is_file())
        if total > 0:
            return total
    except Exception:  # ignore: best-effort file stat fallback
        pass
    return 0


def _should_stream_model(model_dir: Path, config: Any, torch: Any) -> bool:
    """Return True when resident load weights + headroom exceed current free VRAM."""
    est_bytes = _estimate_resident_vram_bytes(model_dir, config)
    free_bytes = _available_cuda_bytes(torch)
    if est_bytes <= 0 or free_bytes <= 0:
        return False
    needed = int(est_bytes * 1.15) + 1_500_000_000
    return needed > free_bytes


def _is_oom_error(exc: Exception, torch: Any) -> bool:
    oom_types = (getattr(getattr(torch, "cuda", None), "OutOfMemoryError", MemoryError), MemoryError)
    return isinstance(exc, oom_types) or "out of memory" in str(exc).lower()


def _mod_is_loaded(mod: Any) -> bool:
    return bool(getattr(mod, "loaded", False) or getattr(mod, "device", None) is not None)


def _load_one_module(mod: Any, config: Any, device: Any) -> None:
    """Load a single ExLlamaV3 module, honoring `caps['prefer_cpu']` and deferred STC loading."""
    caps = getattr(mod, "caps", None) or {}
    target = "cpu" if caps.get("prefer_cpu") else device
    defer = bool(hasattr(mod, "can_defer_load") and mod.can_defer_load())
    stc = getattr(config, "stc", None)
    if defer and stc is not None and hasattr(stc, "begin_deferred_load"):
        stc.begin_deferred_load()
    try:
        mod.load(target)
    except Exception:
        if defer and stc is not None and hasattr(stc, "abort_deferred_load"):
            try:
                stc.abort_deferred_load()
            except Exception:  # ignore: best-effort deferred-load cancellation
                pass
        raise
    if defer and stc is not None and hasattr(stc, "end_deferred_load"):
        stc.end_deferred_load()


def _unload_one_module(mod: Any, config: Any, g_tensor_cache: Any = None, torch: Any = None) -> None:
    """Unload a single module, drop tensor cache entries, and close open shard handles."""
    try:
        mod.unload()
    except Exception:  # ignore: best-effort layer unload
        pass
    if g_tensor_cache is not None and hasattr(g_tensor_cache, "drop_all"):
        try:
            g_tensor_cache.drop_all()
        except Exception:  # ignore: best-effort tensor cache flush
            pass
    stc = getattr(config, "stc", None)
    if stc is not None and hasattr(stc, "close"):
        try:
            stc.close()
        except Exception:  # ignore: best-effort safetensors handle close
            pass
    if torch is not None:
        try:
            torch.cuda.empty_cache()
        except Exception:  # ignore: best-effort CUDA cache release
            pass


def _infer_device(model: Any, torch: Any, preferred: Any = None) -> Any:
    if preferred is not None:
        return preferred
    for mod in getattr(model, "modules", ()) or ():
        dev = getattr(mod, "device", None)
        if dev is not None and str(dev) != "cpu":
            return dev
    return "cuda:0" if getattr(getattr(torch, "cuda", None), "is_available", lambda: False)() else "cpu"


def _step_module_rows(
    mod: Any,
    states: list[Any],
    seqs: list[Any],
    *,
    is_last: bool,
    on_row: Any = None,
    torch: Any = None,
) -> list[Any]:
    """Forward all `states` through one loaded module with activations parked on CPU between layers."""
    new_states: list[Any] = []
    ctx = torch.inference_mode() if torch is not None and hasattr(torch, "inference_mode") else contextlib.nullcontext()
    with ctx:
        for r, state in enumerate(states):
            params = {"input_ids": seqs[r]}
            x_in = state.clone() if hasattr(state, "is_floating_point") and state.is_floating_point() else state
            x = mod.prepare_for_device(x_in, params) if hasattr(mod, "prepare_for_device") else x_in
            out = mod.forward(x, params)
            if is_last:
                if on_row is not None:
                    on_row(r, out)
            else:
                if hasattr(out, "detach") and str(getattr(out, "device", "cpu")) != "cpu":
                    cpu_out = out.detach().to("cpu", copy=True)
                elif hasattr(out, "clone"):
                    cpu_out = out.clone()
                else:
                    cpu_out = out
                new_states.append(cpu_out)
            del x_in, x, out
    return new_states


def _stream_forward_rows(
    model_dir: Path,
    seqs: list[Any],
    on_row: Any,
    *,
    cache_len: int | None = None,
    config: Any = None,
    device: Any = None,
) -> None:
    """Evaluate `model_dir` one module at a time, keeping activations in CPU RAM between layers."""
    import torch
    from exllamav3 import Config, Model

    try:
        from exllamav3.util.tensor import g_tensor_cache
    except Exception:
        g_tensor_cache = None

    cfg = config if config is not None else Config.from_directory(str(model_dir))
    if cache_len is not None and hasattr(cfg, "override_dynamic_seq_len"):
        cfg.override_dynamic_seq_len(cache_len)
    model = Model.from_config(cfg)
    dev = _infer_device(model, torch, preferred=device)
    modules = list(getattr(model, "modules", ()) or ())
    states: list[Any] = list(seqs)
    try:
        for idx, mod in enumerate(modules):
            is_last = idx == len(modules) - 1
            _load_one_module(mod, cfg, dev)
            try:
                states = _step_module_rows(
                    mod,
                    states,
                    seqs,
                    is_last=is_last,
                    on_row=on_row if is_last else None,
                    torch=torch,
                )
            finally:
                _unload_one_module(mod, cfg, g_tensor_cache=g_tensor_cache, torch=torch)
    finally:
        states.clear()
        try:
            model.unload()
        except Exception:  # ignore: best-effort model unload in finally
            pass
        stc = getattr(cfg, "stc", None)
        if stc is not None and hasattr(stc, "close"):
            try:
                stc.close()
            except Exception:  # ignore: best-effort safetensors close in finally
                pass
        del model
        try:
            torch.cuda.empty_cache()
        except Exception:  # ignore: best-effort CUDA cache release in finally
            pass


def _build_kl_rows(
    fp16_dir: Path,
    *,
    rows: int = 10,
    seq_len: int = 2048,
    trace_path: Path | None = None,
    project: dict[str, Any] | None = None,
    corpus: str | None = None,
    sub: Path | None = None,
) -> dict[str, Any]:
    """Load qbench KL evaluation tokens, ranges, sequences, and deterministic `ref_key`."""
    sc = _selfcal_dir()
    if sc is None:
        raise RuntimeError("vendored qbench not found")
    if str(sc) not in sys.path:
        sys.path.insert(0, str(sc))
    from eval.qbench.data import QCache, get_test_rows

    if project is None:
        project = {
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
    elif corpus is None:
        corpus = "self-sampled trace" if sub is not None else "wiki2"

    qcache = QCache(project["logit_cache"])
    ids, ranges, trace_vocab = get_test_rows(project, qcache)
    seqs = [ids[i : i + 1, :] for i in range(ids.shape[0])]
    row_len = int(ids.shape[-1])
    cache_len = -(-row_len // 256) * 256
    ref_key = (
        str(fp16_dir),
        corpus,
        int(ids.shape[0]),
        int(ids.shape[-1]),
        str(sub) if sub is not None else "",
    )
    return {
        "project": project,
        "corpus": corpus,
        "sub": sub,
        "qcache": qcache,
        "ids": ids,
        "ranges": ranges,
        "trace_vocab": trace_vocab,
        "seqs": seqs,
        "cache_len": cache_len,
        "ref_key": ref_key,
    }


class PiggybackKLCollector:
    """Capture FP16 KL reference logits piggybacked onto ExLlamaV3 conversion layer loads."""

    def __init__(
        self,
        *,
        fp16_dir: Path,
        ref_state: dict[str, Any],
        work_dir: Path,
        rows: int = 10,
        seq_len: int = 2048,
        trace_path: Path | None = None,
    ) -> None:
        self.fp16_dir = Path(fp16_dir)
        self.ref_state = ref_state
        self.work_dir = Path(work_dir)
        self.rows = rows
        self.seq_len = seq_len
        self.trace_path = trace_path
        self._primary_model: Any = None
        self._modules: list[Any] = []
        self._cursor: int = 0
        self._pending: list[tuple[int, Any]] = []
        self._defer_depth: int = 0
        self._in_advance: bool = False
        self._states: list[Any] = []
        self._seqs: list[Any] = []
        self._ranges: list[tuple[int, int]] = []
        self._ref_key: tuple[Any, ...] | None = None
        self._conf_rows: list[Any] = []
        self._stage: Path | None = None
        self._keep_stage: bool = False
        self._failed: bool = False
        self._done: bool = False
        self._torch: Any = None
        self._g_tensor_cache: Any = None
        self._save_reference_row: Any = None
        self._save_tensors: Any = None

    def _prepare(self) -> bool:
        try:
            import torch

            sc = _selfcal_dir()
            if sc is None:
                return False
            if str(sc) not in sys.path:
                sys.path.insert(0, str(sc))
            from eval.qbench.data import save_tensors
            from eval.qbench.measure import save_reference_row

            data = _build_kl_rows(
                self.fp16_dir,
                rows=self.rows,
                seq_len=self.seq_len,
                trace_path=self.trace_path,
            )
            self._torch = torch
            try:
                from exllamav3.util.tensor import g_tensor_cache
            except Exception:
                g_tensor_cache = None
            self._g_tensor_cache = g_tensor_cache
            self._save_reference_row = save_reference_row
            self._save_tensors = save_tensors
            self._seqs = data["seqs"]
            self._ranges = data["ranges"]
            self._states = list(data["seqs"])
            self._ref_key = data["ref_key"]
            if (
                self.ref_state.get("key") == self._ref_key
                and self.ref_state.get("stage")
                and (Path(self.ref_state["stage"]) / "conf.safetensors").is_file()
            ):
                return False
            self._stage = Path(tempfile.mkdtemp(prefix="klstage-", dir=str(self.work_dir)))
            return True
        except Exception as e:
            print(f"[kl] piggyback: WARN setup skipped ({type(e).__name__}: {e})", flush=True)
            self._failed = True
            return False

    def _on_last_row(self, r: int, logits: Any) -> None:
        if self._stage is not None and self._save_reference_row is not None:
            self._save_reference_row(str(self._stage), r, logits, self._ranges[r], self._conf_rows)

    def _finish_reference(self) -> None:
        if self._done or self._failed or self._stage is None:
            return
        if len(self._conf_rows) != len(self._ranges):
            return
        conf_path = self._stage / "conf.safetensors"
        self._save_tensors(str(conf_path), {"conf": self._torch.cat(self._conf_rows)})
        old_stage = self.ref_state.get("stage")
        if old_stage and str(old_stage) != str(self._stage):
            shutil.rmtree(old_stage, ignore_errors=True)
        self.ref_state["stage"] = str(self._stage)
        self.ref_state["key"] = self._ref_key
        self._keep_stage = True
        self._done = True
        self._states.clear()
        print(f"[kl] piggyback: captured fp16 reference ({len(self._ranges)} rows) during conversion", flush=True)

    def _advance_one(self, idx: int, mod: Any, *, already_loaded: bool) -> None:
        cfg = getattr(self._primary_model, "config", None)
        dev = _infer_device(self._primary_model, self._torch)
        is_last = idx == len(self._modules) - 1
        we_loaded = False
        if not already_loaded:
            _load_one_module(mod, cfg, dev)
            we_loaded = True
        try:
            self._states = _step_module_rows(
                mod,
                self._states,
                self._seqs,
                is_last=is_last,
                on_row=self._on_last_row if is_last else None,
                torch=self._torch,
            )
        finally:
            if we_loaded:
                _unload_one_module(mod, cfg, g_tensor_cache=self._g_tensor_cache, torch=self._torch)
        self._cursor = idx + 1
        if is_last:
            self._finish_reference()

    def _advance_range(self, start: int, end: int) -> None:
        for j in range(start, end):
            if self._failed or self._done:
                return
            mod = self._modules[j]
            self._advance_one(j, mod, already_loaded=_mod_is_loaded(mod))

    def _flush_pending(self) -> None:
        if self._in_advance:
            return
        if self._failed or self._done or not self._pending:
            self._pending.clear()
            return
        items = sorted(self._pending, key=lambda x: x[0])
        self._pending.clear()
        self._in_advance = True
        try:
            for idx, mod in items:
                if idx < self._cursor or self._failed or self._done:
                    continue
                if idx > self._cursor:
                    self._advance_range(self._cursor, idx)
                if idx == self._cursor and not self._failed and not self._done:
                    self._advance_one(idx, mod, already_loaded=_mod_is_loaded(mod))
        except Exception as e:
            print(f"[kl] piggyback: WARN aborted during convert ({type(e).__name__}: {e}); will run standalone KL", flush=True)
            self._failed = True
            self._states.clear()
            self._pending.clear()
        finally:
            self._in_advance = False

    def finalize(self) -> None:
        if self._in_advance or self._failed or self._done or self._primary_model is None:
            return
        try:
            self._flush_pending()
            if not self._failed and not self._done and self._cursor < len(self._modules):
                self._in_advance = True
                try:
                    self._advance_range(self._cursor, len(self._modules))
                finally:
                    self._in_advance = False
        except Exception as e:
            print(f"[kl] piggyback: WARN finalize failed ({type(e).__name__}: {e}); will run standalone KL", flush=True)
            self._failed = True
            self._states.clear()

    @contextlib.contextmanager
    def attach_to_convert(self, convert_mod: Any):
        orig_get_base = getattr(convert_mod, "get_base_model", None)
        if orig_get_base is None or not self._prepare():
            if self._stage is not None and not self._keep_stage:
                shutil.rmtree(self._stage, ignore_errors=True)
            yield self
            return

        wrapped_mods: list[tuple[Any, Any]] = []
        orig_stc_hooks: list[tuple[Any, str, Any]] = []
        collector = self

        def _bind_model(model: Any) -> None:
            collector._primary_model = model
            collector._modules = list(getattr(model, "modules", ()) or ())
            cfg = getattr(model, "config", None)
            stc = getattr(cfg, "stc", None)

            if stc is not None:
                for attr in ("begin_deferred_load", "end_deferred_load", "abort_deferred_load", "close"):
                    if hasattr(stc, attr):
                        orig_stc_hooks.append((stc, attr, getattr(stc, attr)))

                if hasattr(stc, "begin_deferred_load"):
                    orig_begin = stc.begin_deferred_load

                    def _begin(*a, **kw):
                        if collector._in_advance:
                            return orig_begin(*a, **kw)
                        collector._defer_depth += 1
                        return orig_begin(*a, **kw)

                    stc.begin_deferred_load = _begin

                if hasattr(stc, "end_deferred_load"):
                    orig_end = stc.end_deferred_load

                    def _end(*a, **kw):
                        if collector._in_advance:
                            return orig_end(*a, **kw)
                        try:
                            return orig_end(*a, **kw)
                        finally:
                            collector._defer_depth = max(0, collector._defer_depth - 1)
                            if collector._defer_depth == 0 and collector._pending:
                                collector._flush_pending()

                    stc.end_deferred_load = _end

                if hasattr(stc, "abort_deferred_load"):
                    orig_abort = stc.abort_deferred_load

                    def _abort(*a, **kw):
                        if collector._in_advance:
                            return orig_abort(*a, **kw)
                        collector._pending.clear()
                        collector._defer_depth = max(0, collector._defer_depth - 1)
                        return orig_abort(*a, **kw)

                    stc.abort_deferred_load = _abort

                if hasattr(stc, "close"):
                    orig_close = stc.close

                    def _close(*a, **kw):
                        if collector._in_advance:
                            return orig_close(*a, **kw)
                        res = orig_close(*a, **kw)
                        collector._flush_pending()
                        return res

                    stc.close = _close

            for idx, mod in enumerate(collector._modules):
                orig_load = mod.load
                wrapped_mods.append((mod, orig_load))

                def _wrapped_load(*args, _idx=idx, _mod=mod, _orig=orig_load, **kwargs):
                    if collector._in_advance:
                        return _orig(*args, **kwargs)
                    is_fp16 = (
                        kwargs.get("source") is None
                        and (stc is None or getattr(stc, "new_tensors", None) is None)
                    )
                    res = _orig(*args, **kwargs)
                    if is_fp16 and not collector._failed and collector._cursor <= _idx:
                        if all(p_idx != _idx for p_idx, _ in collector._pending):
                            collector._pending.append((_idx, _mod))
                        if collector._defer_depth == 0:
                            collector._flush_pending()
                    return res

                mod.load = _wrapped_load

        def _wrapped_get_base(*args, **kwargs):
            model = orig_get_base(*args, **kwargs)
            if collector._primary_model is None and model is not None:
                _bind_model(model)
            return model

        convert_mod.get_base_model = _wrapped_get_base
        try:
            yield self
        finally:
            try:
                convert_mod.get_base_model = orig_get_base
                for stc_obj, attr, orig_fn in reversed(orig_stc_hooks):
                    setattr(stc_obj, attr, orig_fn)
                for mod, orig_load in wrapped_mods:
                    mod.load = orig_load
            finally:
                if not self._done and not self._keep_stage and self._stage is not None:
                    shutil.rmtree(self._stage, ignore_errors=True)
