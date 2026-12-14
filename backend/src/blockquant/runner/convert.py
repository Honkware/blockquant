"""ExLlamaV3 conversion argv builder, layer progress tap, and drafter conversion."""
from __future__ import annotations

import contextlib
import importlib.util
import json
import re
import shutil
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from blockquant.runner.config import emit_event
from blockquant.runner.shard_stream import activate_compile_compaction

_LAYER_RE = re.compile(r"layers\.(\d+)")


def build_convert_argv(
    *,
    model_dir: Path,
    out_dir: Path,
    work_dir: Path,
    bpw: float,
    codebook: str,
    gpu_count: int = 1,
    head_bits: int | None = None,
    vision_bits: int | None = None,
    mtp_bits: float | None = None,
    ngram_bits: int | None = None,
    hq: int | None = None,
    cal_rows: int | None = None,
    cal_cols: int | None = None,
    sc: bool = False,
    sc_recipe: Path | None = None,
    sc_cal: Path | None = None,
    sc_cal_rows: int = 250,
    sc_cal_cols: int = 2048,
    resume: bool = False,
) -> list[str]:
    """Construct the argv list for exllamav3.conversion.convert_model."""
    argv = [
        "convert",
        "-i",
        str(model_dir),
        "-o",
        str(out_dir),
        "-w",
        str(work_dir),
        "-b",
        str(bpw),
        "--codebook",
        codebook,
        "--parallel_mode",
    ]
    if resume:
        argv.append("-r")
    if sc_recipe is not None:
        argv += [
            "-rcp",
            str(sc_recipe),
            "-cd",
            str(sc_cal),
            "--cal_rows",
            str(sc_cal_rows),
            "--cal_cols",
            str(sc_cal_cols),
        ]
    elif sc_cal is not None:
        # Trace-only self-calibration: pass the trace corpus and let --bits allocate.
        argv += [
            "-cd",
            str(sc_cal),
            "--cal_rows",
            str(sc_cal_rows),
            "--cal_cols",
            str(sc_cal_cols),
        ]
    if gpu_count > 1:
        argv += ["-d", ",".join(str(i) for i in range(gpu_count))]
    if head_bits is not None:
        argv += ["--head_bits", str(int(head_bits))]
    if vision_bits is not None:
        argv += ["-vb", str(int(vision_bits))]
    if mtp_bits is not None:
        argv += ["-mb", f"{float(mtp_bits):g}"]
    if ngram_bits:
        argv += ["-ngb", str(int(ngram_bits))]
    if hq:
        argv += ["-hq", str(int(hq))]
    # SC already emitted cal_rows/cal_cols matching its trace file.
    if not sc:
        if cal_rows is not None:
            argv += ["--cal_rows", str(int(cal_rows))]
        if cal_cols is not None:
            argv += ["--cal_cols", str(int(cal_cols))]
    return argv


def _model_total_layers(model_dir: Path) -> int:
    """Read text backbone layer count from config.json, skipping vision_config."""
    try:
        with open(model_dir / "config.json", encoding="utf-8") as fh:
            cfg = json.load(fh)
    except Exception:
        return 0

    for scope in (cfg.get("text_config"), cfg):
        if isinstance(scope, dict):
            for k in ("num_hidden_layers", "num_layers", "n_layer", "n_layers"):
                v = scope.get(k)
                if isinstance(v, int) and v > 0:
                    return v

    def _find(o):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "vision_config":
                    continue
                if k in ("num_hidden_layers", "num_layers") and isinstance(v, int):
                    return v
                r = _find(v)
                if r:
                    return r
        return None

    return _find(cfg) or 0


class _LayerTap:
    """Pass stdout through while tracking the highest quantized layer index."""

    def __init__(self, real, lstate: dict[str, int]):
        self._real = real
        self._lstate = lstate

    def write(self, s: str):
        self._real.write(s)
        if "Quantized" in s and "layers." in s:
            for mm in _LAYER_RE.finditer(s):
                n = int(mm.group(1))
                if n > self._lstate["layer"]:
                    self._lstate["layer"] = n

    def flush(self):
        self._real.flush()

    def __getattr__(self, a: str):
        return getattr(self._real, a)


def run_convert_variant(
    *,
    variant: str,
    model_dir: Path,
    argv: list[str],
    parser,
    prepare,
    exl_main,
    events_path: Path | None = None,
    work_dir: Path | None = None,
    resume: bool = False,
    on_checkpoint: Callable[[int], None] | None = None,
    checkpoint_layer_interval: int = 4,
    checkpoint_interval_s: float = 120.0,
    progress_poll_s: float = 15.0,
    kl_collector: Any = None,
    compact_compile: bool = False,
    shard_cache: Any = None,
) -> float:
    """Run exllamav3 conversion for one variant and return elapsed seconds."""
    print(f"[quantize] {variant} bpw ...", flush=True)
    emit_event("stage_start", "quantize", variant=variant, pct=0, msg="starting", events_path=events_path)
    t_quant = time.time()

    def _parse_and_prepare(cur_argv: list[str]):
        old_argv = sys.argv
        sys.argv = cur_argv
        try:
            parsed = parser.parse_args()
        finally:
            sys.argv = old_argv
        return prepare(parsed)

    try:
        in_args, job_state, ok, err = _parse_and_prepare(argv)
    except Exception as exc:
        in_args, job_state, ok, err = None, None, False, f"{type(exc).__name__}: {exc}"

    if not ok and resume:
        print(
            f"[checkpoint] resume prepare failed ({err}); clearing {work_dir} and restarting fresh",
            flush=True,
        )
        emit_event(
            "checkpoint_corrupt",
            "quantize",
            variant=variant,
            msg=f"resume prepare failed: {err}",
            events_path=events_path,
        )
        if work_dir is not None:
            shutil.rmtree(work_dir, ignore_errors=True)
        fresh_argv = [a for a in argv if a not in ("-r", "--resume")]
        in_args, job_state, ok, err = _parse_and_prepare(fresh_argv)

    if not ok:
        raise RuntimeError(f"prepare failed: {err}")

    total_layers = _model_total_layers(model_dir)
    lstate = {"layer": 0}
    q_done = threading.Event()
    layer_step = max(1, int(checkpoint_layer_interval))
    time_step = max(0.0, float(checkpoint_interval_s))
    poll_s = max(0.01, float(progress_poll_s))

    def _quant_progress():
        last = -1
        t_first = None
        last_ckpt_layer = 0
        last_ckpt_t = time.monotonic()
        while not q_done.wait(poll_s):
            n = lstate["layer"]
            if not total_layers or n == 0:
                print(f"[progress] quantize {variant} 0% (preparing)", flush=True)
                emit_event(
                    "progress",
                    "quantize",
                    variant=variant,
                    pct=0,
                    layer=0,
                    layers=total_layers or None,
                    msg="preparing",
                    events_path=events_path,
                )
                continue
            if t_first is None:
                t_first = time.time()
            if n == last:
                continue
            pct = min(99, int(n / total_layers * 100))
            eta_str = ""
            eta_s = None
            el = time.time() - t_first
            if el > 0:
                rem = (total_layers - n) * (el / n)
                eta_s = round(rem, 1)
                eta_str = f" eta {int(rem // 60)}m" if rem >= 60 else f" eta {int(rem)}s"
            print(
                f"[progress] quantize {variant} {pct}% (layer {n}/{total_layers}){eta_str}",
                flush=True,
            )
            emit_event(
                "progress",
                "quantize",
                variant=variant,
                pct=pct,
                layer=n,
                layers=total_layers,
                eta_s=eta_s,
                msg=f"layer {n}/{total_layers}",
                events_path=events_path,
            )
            last = n
            if on_checkpoint is not None and n > last_ckpt_layer:
                now_m = time.monotonic()
                if (n - last_ckpt_layer) >= layer_step or (now_m - last_ckpt_t) >= time_step:
                    try:
                        on_checkpoint(n)
                    except Exception as ckpt_exc:
                        print(f"[checkpoint] WARN layer sync callback failed: {ckpt_exc}", flush=True)
                    last_ckpt_layer = n
                    last_ckpt_t = now_m

    qt = threading.Thread(target=_quant_progress, daemon=True)
    qt.start()
    old_stdout = sys.stdout
    sys.stdout = _LayerTap(old_stdout, lstate)
    try:
        with contextlib.ExitStack() as stack:
            _convert_mod = sys.modules.get(getattr(exl_main, "__module__", "") or "")
            if _convert_mod is None:
                _convert_mod = sys.modules.get("exllamav3.conversion.convert_model")
            if kl_collector is not None and _convert_mod is not None:
                stack.enter_context(kl_collector.attach_to_convert(_convert_mod))
            if compact_compile and work_dir is not None:
                _have_exl_compile = importlib.util.find_spec("exllamav3.conversion.compile") is not None
                _mock_compile = (
                    _convert_mod
                    if (
                        _convert_mod is not None
                        and hasattr(_convert_mod, "compile_model")
                        and hasattr(_convert_mod, "save_file")
                    )
                    else None
                )
                if _have_exl_compile or _mock_compile is not None:
                    stack.enter_context(
                        activate_compile_compaction(
                            work_dir,
                            shard_cache=shard_cache,
                            enabled=True,
                            compile_mod=_mock_compile,
                            convert_mod=_convert_mod if hasattr(_convert_mod, "compile_model") else None,
                        )
                    )
            exl_main(in_args, job_state)
            if kl_collector is not None:
                kl_collector.finalize()
    finally:
        sys.stdout = old_stdout
        q_done.set()
        qt.join(timeout=2)

    quant_secs = round(time.time() - t_quant, 1)
    print(f"[quantize] {variant} complete ({quant_secs / 60:.1f}m)", flush=True)
    emit_event(
        "stage_done",
        "quantize",
        variant=variant,
        pct=100,
        layer=total_layers or None,
        layers=total_layers or None,
        msg=f"{quant_secs / 60:.1f}m",
        events_path=events_path,
    )
    return quant_secs


def _quant_drafter(
    draft_id: str,
    *,
    base_model: str,
    api,
    owner: str,
    hf_token: str,
    quant_root: Path,
    parser,
    prepare,
    exl_main,
    bits: float = 4.0,
) -> str | None:
    """Quantize a speculative-decoding drafter and publish it (best-effort)."""
    from huggingface_hub import snapshot_download

    try:
        src, out, wd = (quant_root / f"drafter-{k}" for k in ("src", "out", "work"))
        print(f"[drafter] {draft_id} ...", flush=True)
        snapshot_download(repo_id=draft_id, local_dir=str(src), token=hf_token or None)
        old = sys.argv
        sys.argv = ["convert", "-i", str(src), "-o", str(out), "-w", str(wd), "-b", f"{bits:g}"]
        try:
            args = parser.parse_args()
        finally:
            sys.argv = old
        in_args, job_state, ok, err = prepare(args)
        if not ok:
            raise RuntimeError(f"prepare failed: {err}")
        exl_main(in_args, job_state)
        name = draft_id.split("/")[-1]
        repo_id = f"{owner}/{name}-exl3-{bits:.1f}bpw"
        (out / "README.md").write_text(
            "---\n"
            f"base_model: {draft_id}\n"
            "base_model_relation: quantized\n"
            "library_name: exllamav3\n"
            "tags:\n- exl3\n- draft-model\n"
            "---\n\n"
            f"# {name} EXL3 {bits:.1f}bpw\n\n"
            f"[`{draft_id}`](https://huggingface.co/{draft_id}) at {bits:g} bits per weight, a "
            f"speculative-decoding drafter for [`{base_model}`](https://huggingface.co/{base_model}). "
            "Point TabbyAPI's `draft_model` at it, or exllamav3's `-dm`.\n",
            encoding="utf-8",
        )
        api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
        api.upload_folder(folder_path=str(out), repo_id=repo_id, repo_type="model")
        print(f"[drafter] done -> https://huggingface.co/{repo_id}", flush=True)
        return repo_id
    except Exception as e:
        print(f"[drafter] WARN skipped ({type(e).__name__}: {e})", flush=True)
        return None
    finally:
        for d in ("src", "out", "work"):
            shutil.rmtree(quant_root / f"drafter-{d}", ignore_errors=True)
