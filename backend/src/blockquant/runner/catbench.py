#!/usr/bin/env python3
"""Portable CatBench runner for Colab, RunPod, and local GPU environments.

Reads job config from BQ_CONFIG_PATH, downloads model weights under BQ_WORK_ROOT,
runs the two CatBench prompts (SVG and matplotlib Python), executes the model's
Python script inside a confined sandbox, writes BQ_RESULT_PATH, and emits
structured JSONL events to BQ_EVENTS_PATH.

Two loaders are supported: transformers for fp16/bf16 weights and exllamav3 for
EXL3 quants. Loader selection is read from the downloaded config.json rather than
the repo name.

Untrusted model-written Python runs under an empty network namespace (when
unshare is available), dropped privileges (nobody), strict rlimits, monkeypatched
socket/input calls, a scrubbed environment, a throwaway temp cwd, and a hard
wall-clock process-group kill.
"""
from __future__ import annotations

import argparse
import ast
import base64
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

from blockquant.runner.config import (
    DEFAULT_WORK_ROOT,
    RunnerPaths,
    emit_event,
    emit_result as _emit_result_file,
)

# Optional module-level override used by unit tests (monkeypatch.setattr(cb, "MODEL_DIR", ...)).
MODEL_DIR: Path | None = None

# Exact benchmark prompts.
PROMPT_SVG = "Create a detailed SVG image of a cute kitten."
PROMPT_PY = "Write a Python script that draws a cute kitten using matplotlib."

# SVG drawings from larger models frequently exceed 4096 tokens on gradients and
# paths, so keep an 8192-token budget to avoid truncated replies without </svg>.
MAX_NEW_SVG = 8192
MAX_NEW_PY = 2048
# exllamav3 allocates KV cache upfront and needs to cover prompt + MAX_NEW_SVG.
CACHE_TOKENS = 12288

END_MARKERS = ("<|im_end|>", "<|eot_id|>", "<|end|>", "<end_of_turn>", "<|endoftext|>")

SVG_RE = re.compile(r"<svg[\s\S]*?</svg>", re.I)
# Fences must start on a line boundary so a closing fence never looks like an opener.
FENCE_RE = re.compile(r"^```[ \t]*([A-Za-z0-9_+-]*)[ \t]*\r?\n([\s\S]*?)^```", re.M)
# Replies truncated mid-block leave an unclosed python fence.
OPEN_FENCE_RE = re.compile(r"^```[ \t]*(?:python|py|python3)[ \t]*\r?\n", re.M | re.I)

# Sandbox limits for untrusted model-written matplotlib scripts.
SBX_TIMEOUT_S = 90       # hard wall clock, process group killed
SBX_CPU_S = 60           # RLIMIT_CPU, SIGXCPU before the wall clock
SBX_MEM_BYTES = 4 << 30  # RLIMIT_AS
SBX_FSIZE_BYTES = 32 << 20
SBX_NPROC = 64

_SENSITIVE_ENV_KEYS = (
    "HF_TOKEN",
    "HUGGING_FACE_HUB_TOKEN",
    "HUGGINGFACEHUB_API_TOKEN",
    "RUNPOD_API_KEY",
)


def resolve_model_dir(model_dir: Path | str | None = None, *, paths: RunnerPaths | None = None) -> Path:
    """Resolve the working model download directory without hardcoded root paths."""
    if model_dir is not None:
        return Path(model_dir)
    if MODEL_DIR is not None:
        return Path(MODEL_DIR)
    if paths is not None:
        return paths.work_root / "cb-model"
    return Path(os.environ.get("BQ_WORK_ROOT") or DEFAULT_WORK_ROOT) / "cb-model"


def emit_result(payload: dict[str, Any], result_path: Path | str | None = None) -> None:
    _emit_result_file(payload, result_path=result_path)


# Sandbox execution for untrusted model-written Python.
_PREAMBLE = r'''
import builtins, os, resource, socket, sys, traceback

WORK, CODE, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.chdir(WORK)

try:
    import pwd
    ent = pwd.getpwnam("nobody")
    os.setgroups([])
    os.setgid(ent.pw_gid)
    os.setuid(ent.pw_uid)
except Exception as e:
    print(f"[sbx] WARN could not drop privileges: {e}", file=sys.stderr)

for res, lim in (
    (resource.RLIMIT_AS, %(mem)d),
    (resource.RLIMIT_CPU, %(cpu)d),
    (resource.RLIMIT_FSIZE, %(fsize)d),
    (resource.RLIMIT_NPROC, %(nproc)d),
    (resource.RLIMIT_CORE, 0),
):
    try:
        resource.setrlimit(res, (lim, lim))
    except Exception as e:
        print(f"[sbx] WARN rlimit {res}: {e}", file=sys.stderr)

def _blocked(*a, **k):
    raise OSError("network disabled in the CatBench sandbox")

socket.socket = _blocked
socket.create_connection = _blocked
socket.socketpair = _blocked
socket.create_server = _blocked
builtins.input = _blocked

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.show = lambda *a, **k: None
'''

_TAIL_OURS = r'''
src = open(CODE, encoding="utf-8", errors="replace").read()
g = {"__name__": "__main__", "__file__": CODE, "__builtins__": builtins}
failed = None
try:
    exec(compile(src, "kitten.py", "exec"), g)
except SystemExit:
    pass
except BaseException:
    failed = traceback.format_exc(limit=6)

saved = False
try:
    for num in plt.get_fignums():
        fig = plt.figure(num)
        if not fig.get_axes():
            continue
        fig.savefig(OUT, dpi=110, bbox_inches="tight", facecolor=fig.get_facecolor())
        saved = True
        break
except Exception as e:
    print(f"[sbx] WARN savefig: {e}", file=sys.stderr)

if not saved:
    cands = [p for p in os.scandir(".")
             if p.is_file() and p.name != os.path.basename(OUT)
             and p.name.lower().endswith((".png", ".jpg", ".jpeg"))]
    if cands:
        newest = max(cands, key=lambda p: p.stat().st_mtime)
        os.replace(newest.path, OUT)
        saved = True

if not saved:
    print(f"[sbx] no figure produced{': ' + failed if failed else ''}", file=sys.stderr)
    sys.exit(4)
if failed:
    print(f"[sbx] partial: {failed}", file=sys.stderr)
    sys.exit(5)
sys.exit(0)
'''

_TAIL_UPSTREAM = r'''
sys.argv = [CODE]
ns = {"__name__": "__main__", "__file__": CODE}
try:
    exec(compile(open(CODE, encoding="utf-8", errors="replace").read(), CODE, "exec"), ns)
except SystemExit as e:
    if e.code not in (None, 0):
        print(f"[sbx] NOTE sys.exit({e.code}); checking figures anyway", file=sys.stderr)
except Exception as e:
    print(f"[sbx] ERROR {type(e).__name__}: {e}", file=sys.stderr)
    sys.exit(1)

if not plt.get_fignums():
    print("[sbx] WARN no figure produced", file=sys.stderr)
    sys.exit(3)

if not plt.gcf().get_axes():
    print("[sbx] WARN the figure upstream would save is empty", file=sys.stderr)
    sys.exit(6)

kw = {"dpi": 120, "bbox_inches": "tight", "facecolor": "white"}
if OUT.lower().endswith((".jpg", ".jpeg")):
    kw["pil_kwargs"] = {"quality": 92, "optimize": True}
plt.savefig(OUT, **kw)
plt.close("all")
sys.exit(0)
'''

_TAILS = {"ours": _TAIL_OURS, "upstream": _TAIL_UPSTREAM}


def _parses(s: str) -> bool:
    """Return True when s parses as valid Python source."""
    if not s.strip():
        return False
    try:
        ast.parse(s)
        return True
    except SyntaxError:
        return False


def extract_python(text: str) -> str | None:
    """Extract the model's Python script from a reply."""
    if not text:
        return None
    blocks = [(lang.lower(), body.strip()) for lang, body in FENCE_RE.findall(text)]
    tagged = [b for lang, b in blocks if lang in ("python", "py", "python3")]
    if tagged:
        best = max(tagged, key=len)
        if best:
            return best
    m = OPEN_FENCE_RE.search(text)
    if m:
        tail = text[m.end():].split("\n```", 1)[0].strip()
        if _parses(tail):
            return tail
    untagged = [b for lang, b in blocks if not lang and _parses(b)]
    if untagged:
        return max(untagged, key=len)
    stripped = text.strip()
    return stripped if _parses(stripped) else None


def extract_svg(text: str) -> str | None:
    m = SVG_RE.search(text or "")
    return m.group(0) if m else None


_unshare_ok: bool | None = None


def _unshare_works() -> bool:
    """True when an empty network namespace via unshare -n is permitted."""
    global _unshare_ok
    if _unshare_ok is None:
        _unshare_ok = False
        if shutil.which("unshare"):
            try:
                _unshare_ok = subprocess.run(
                    ["unshare", "-n", "--", "true"],
                    timeout=15,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                ).returncode == 0
            except Exception:
                _unshare_ok = False
    return _unshare_ok


def run_untrusted_python(code: str, mode: str = "ours") -> tuple[bytes | None, str | None]:
    """Execute model-written matplotlib code in a confined sandbox."""
    work = Path(tempfile.mkdtemp(prefix="catbench-", dir="/tmp"))
    try:
        code_path = work / "kitten.py"
        runner_path = work / "_runner.py"
        out_path = work / ("figure.jpg" if mode == "upstream" else "figure.png")
        code_path.write_text(code, encoding="utf-8")
        runner_path.write_text(
            _PREAMBLE % {
                "mem": SBX_MEM_BYTES,
                "cpu": SBX_CPU_S,
                "fsize": SBX_FSIZE_BYTES,
                "nproc": SBX_NPROC,
            } + _TAILS[mode],
            encoding="utf-8",
        )
        # Dropped-privilege nobody uid must traverse work and write the rendered output.
        os.chmod(work, 0o777)
        os.chmod(code_path, 0o644)
        os.chmod(runner_path, 0o644)

        mpl_dir = work / "mplconfig"
        mpl_dir.mkdir()
        os.chmod(mpl_dir, 0o777)
        # Strict allowlist environment: never inherit HF_TOKEN, RUNPOD_API_KEY, or PYTHONPATH.
        env = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "HOME": str(work),
            "MPLBACKEND": "Agg",
            "MPLCONFIGDIR": str(mpl_dir),
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
            "LC_ALL": "C.UTF-8",
        }
        argv = [sys.executable, str(runner_path), str(work), str(code_path), str(out_path)]
        if _unshare_works():
            argv = ["unshare", "-n", "--"] + argv
        else:
            print("[progress] WARN no netns; sandbox is rlimits + socket block only", flush=True)

        proc = subprocess.Popen(
            argv,
            env=env,
            cwd=str(work),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        try:
            _, stderr_bytes = proc.communicate(timeout=SBX_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            try:
                proc.communicate(timeout=5)
            except Exception:
                pass
            return None, f"script exceeded the {SBX_TIMEOUT_S}s sandbox timeout"

        err = (stderr_bytes or b"").decode("utf-8", "replace").strip()
        if out_path.exists() and out_path.stat().st_size:
            return out_path.read_bytes(), (err[-600:] if proc.returncode else None)
        return None, (err[-600:] or f"script exited {proc.returncode} with no figure")
    except Exception as e:
        return None, f"{type(e).__name__}: {e}"
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _find_uv() -> str | None:
    found = shutil.which("uv")
    if found:
        return found
    for cand in (
        Path.home() / ".local" / "bin" / "uv",
        Path.home() / ".cargo" / "bin" / "uv",
        Path("/usr/local/bin/uv"),
    ):
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def _ensure_matplotlib() -> None:
    try:
        import matplotlib  # noqa: F401
        return
    except ImportError:
        pass
    print("[progress] installing matplotlib", flush=True)
    # Colab uv venvs omit pip; prefer uv pip install targeting sys.executable.
    uv_bin = _find_uv()
    if uv_bin:
        res = subprocess.run(
            [uv_bin, "pip", "install", "--python", sys.executable, "--no-cache-dir", "-q", "matplotlib"],
            check=False,
        )
        if res.returncode == 0:
            return
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "--no-cache-dir", "-q", "matplotlib"],
        check=False,
    )


def _configure_hf_env(work_root: Path) -> Path:
    hf_cache = work_root / ".hf-cache"
    hf_cache.mkdir(parents=True, exist_ok=True)
    os.environ["HF_HOME"] = str(hf_cache)
    os.environ["HF_HUB_CACHE"] = str(hf_cache)
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    try:
        import hf_transfer  # noqa: F401
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
    except ImportError:
        pass
    return hf_cache


def download(
    model_id: str,
    token: str,
    revision: str = "",
    *,
    model_dir: Path | str | None = None,
) -> Path:
    from huggingface_hub import snapshot_download

    target = resolve_model_dir(model_dir)
    target.mkdir(parents=True, exist_ok=True)
    print(f"[download] {model_id}{'@' + revision if revision else ''}", flush=True)
    snapshot_download(
        model_id,
        local_dir=str(target),
        token=token or None,
        max_workers=8,
        revision=revision or None,
        allow_patterns=[
            "*.safetensors",
            "*.safetensors.index.json",
            "*.json",
            "*.txt",
            "*.model",
            "tokenizer*",
            "*.jinja",
        ],
    )
    print("[download] 100% complete", flush=True)
    return target


def _vision_preprocessor_shim(model_dir: Path | str | None = None) -> None:
    """Create a minimal local preprocessor_config.json for VL repos missing one."""
    target = resolve_model_dir(model_dir)
    prep = target / "preprocessor_config.json"
    if prep.exists():
        return
    try:
        vis = json.loads((target / "config.json").read_text(encoding="utf-8")).get("vision_config")
    except Exception:
        vis = None
    if not vis:
        return
    prep.write_text(json.dumps({
        "size": {"shortest_edge": 56, "longest_edge": 56},
        "patch_size": vis.get("patch_size", 14),
        "temporal_patch_size": vis.get("temporal_patch_size", 2),
        "merge_size": vis.get("spatial_merge_size", 2),
        "image_mean": [0.48145466, 0.4578275, 0.40821073],
        "image_std": [0.26862954, 0.26130258, 0.27577711],
        "image_processor_type": "Qwen2VLImageProcessorFast",
    }), encoding="utf-8")
    print("[progress] no preprocessor_config.json; wrote a stand-in to load the LM", flush=True)


def quant_method(model_dir: Path | str | None = None) -> str:
    """Read quant_method from the downloaded config.json, or empty string for plain weights."""
    target = resolve_model_dir(model_dir)
    try:
        cfg = json.loads((target / "config.json").read_text(encoding="utf-8"))
    except Exception:
        return ""
    return str((cfg.get("quantization_config") or {}).get("quant_method", "")).lower()


def _pkg_version(name: str, mod: Any = None) -> str:
    try:
        from importlib.metadata import version
        v = version(name)
        if v:
            return str(v)
    except Exception:
        pass
    v = (
        getattr(mod, "__version__", "")
        or getattr(getattr(mod, "version", None), "__version__", "")
    )
    return str(v or "")


def _hf_tokenizer(model_dir: Path | str | None = None):
    from transformers import AutoTokenizer, PreTrainedTokenizerFast

    target = resolve_model_dir(model_dir)
    try:
        return AutoTokenizer.from_pretrained(str(target))
    except Exception as e:
        print(
            f"[progress] WARN AutoTokenizer refused it ({e}); reading tokenizer.json directly",
            flush=True,
        )
        return PreTrainedTokenizerFast.from_pretrained(str(target))


def _thinking_open(text: str) -> bool:
    return text.rfind("<think>") > text.rfind("</think>")


def _chat_wrap(tok: Any, prompt: str) -> tuple[str, bool, bool]:
    if tok is None or not getattr(tok, "chat_template", None):
        return prompt, False, False
    msgs = [{"role": "user", "content": prompt}]
    plain = None
    for extra in (
        {"enable_thinking": False},
        {"chat_template_kwargs": {"enable_thinking": False}},
        {},
    ):
        try:
            text = tok.apply_chat_template(
                msgs, add_generation_prompt=True, tokenize=False, **extra,
            )
        except Exception:
            continue
        if not _thinking_open(text):
            return text, True, False
        plain = text if plain is None else plain
    if plain is None:
        return prompt, False, False
    print("[progress] WARN this chat template insists on thinking", flush=True)
    return plain, True, True


_THINK = re.compile(r"<think>.*?</think>", re.S)


def _trim(resp: str) -> str:
    resp = _THINK.sub("", resp)
    if "</think>" in resp:
        resp = resp.split("</think>", 1)[1]
    if "<think>" in resp:
        resp = resp.split("<think>", 1)[0]
    for marker in END_MARKERS:
        if marker in resp:
            resp = resp.split(marker, 1)[0]
    return resp.strip()


def _why_nothing(raw: str, thinking: bool, capped: bool, budget: int) -> str:
    if thinking and "</think>" not in raw:
        return f"spent its whole {budget}-token budget reasoning, never answered"
    if capped:
        return f"the reply ran past the {budget}-token limit mid-answer"
    return ""


class HFRunner:
    """fp16/bf16 source weights through transformers."""

    loader = "transformers"

    def __init__(self, model_dir: Path | str | None = None):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM

        target = resolve_model_dir(model_dir)
        self.engine = _pkg_version("transformers", transformers)
        # Keep trust_remote_code disabled because /catbench has no approval gate.
        self.tok = _hf_tokenizer(target)

        def _load(**kw):
            try:
                return AutoModelForCausalLM.from_pretrained(
                    str(target), dtype=torch.bfloat16, **kw,
                )
            except TypeError:
                return AutoModelForCausalLM.from_pretrained(
                    str(target), torch_dtype=torch.bfloat16, **kw,
                )

        try:
            self.model = _load(device_map="auto", low_cpu_mem_usage=True)
        except (ImportError, ValueError) as e:
            if "accelerate" not in str(e):
                raise
            print("[progress] WARN no accelerate; loading via CPU then moving to GPU", flush=True)
            self.model = _load().to("cuda:0")
        self.model.eval()

    def generate(self, prompt: str, max_new_tokens: int) -> tuple[str, str]:
        import torch

        tok = self.tok
        text, special, thinking = _chat_wrap(tok, prompt)
        ids = tok(text, return_tensors="pt", add_special_tokens=not special).to(self.model.device)
        with torch.inference_mode():
            out = self.model.generate(
                **ids,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id,
            )
        new = out[0][ids["input_ids"].shape[-1]:]
        raw = tok.decode(new, skip_special_tokens=True)
        return _trim(raw), _why_nothing(raw, thinking, len(new) >= max_new_tokens, max_new_tokens)

    def unload(self) -> None:
        del self.model


class Exl3Runner:
    """Already-quantized EXL3 repo through exllamav3."""

    loader = "exl3"

    def __init__(self, max_tokens: int = CACHE_TOKENS, model_dir: Path | str | None = None):
        import exllamav3
        from exllamav3 import Cache, Config, Generator, Model, Tokenizer

        target = resolve_model_dir(model_dir)
        self.engine = _pkg_version("exllamav3", exllamav3)
        config = Config.from_directory(str(target))
        self.model = Model.from_config(config)
        self.cache = Cache(self.model, max_num_tokens=max_tokens)
        self.model.load()
        self.gen = Generator(self.model, self.cache, Tokenizer.from_config(config))
        self.tok, self.stop = None, []
        try:
            self.tok = _hf_tokenizer(target)
            if self.tok.eos_token_id is not None:
                self.stop.append(self.tok.eos_token_id)
            for marker in END_MARKERS:
                tid = self.tok.convert_tokens_to_ids(marker)
                if isinstance(tid, int) and tid >= 0 and tid != self.tok.unk_token_id:
                    self.stop.append(tid)
        except Exception as e:
            print(f"[progress] WARN no HF tokenizer ({e}); raw prompt", flush=True)

    def generate(self, prompt: str, max_new_tokens: int) -> tuple[str, str]:
        from exllamav3 import GreedySampler

        text, special, thinking = _chat_wrap(self.tok, prompt)
        out = self.gen.generate(
            prompt=text,
            max_new_tokens=max_new_tokens,
            sampler=GreedySampler(),
            completion_only=True,
            encode_special_tokens=special,
            add_bos=not special,
            stop_conditions=(list(dict.fromkeys(self.stop)) or None),
        )
        raw = out if isinstance(out, str) else (out[0] if out else "")
        return _trim(raw), _why_nothing(raw, thinking, self._capped(raw, max_new_tokens), max_new_tokens)

    def _capped(self, raw: str, budget: int) -> bool:
        if not raw or self.tok is None:
            return False
        try:
            return len(self.tok(raw, add_special_tokens=False)["input_ids"]) >= budget - 2
        except Exception:
            return False

    def unload(self) -> None:
        self.model.unload()


def load_model(fmt: str, *, model_dir: Path | str | None = None):
    """Select the loader matching the downloaded weight format."""
    print(f"[progress] loading weights ({fmt or 'bf16'})", flush=True)
    if fmt == "exl3":
        return Exl3Runner(model_dir=model_dir)
    if fmt:
        raise RuntimeError(
            f"quantization '{fmt}' has no loader on this runtime; CatBench reads "
            "fp16/bf16 safetensors or an EXL3 quant"
        )
    return HFRunner(model_dir=model_dir)


def _scrub_secrets(cfg: dict[str, Any]) -> None:
    for key in _SENSITIVE_ENV_KEYS:
        os.environ.pop(key, None)
    for key in ("hf_token", "runpod_api_key", "pod_id", "backstop_seconds"):
        cfg.pop(key, None)


def run_catbench(cfg: dict[str, Any], paths: RunnerPaths) -> int:
    """Execute one CatBench run, write result JSON before terminal event, and clean up."""
    t0 = time.time()
    work_cfg = dict(cfg)
    model_id = str(work_cfg["model_id"])
    revision = str(work_cfg.get("revision") or "")
    token = str(work_cfg.get("hf_token") or os.environ.get("HF_TOKEN") or "")

    # Never keep provider credentials in config or environment during untrusted execution.
    os.environ.pop("RUNPOD_API_KEY", None)
    work_cfg.pop("runpod_api_key", None)
    work_cfg.pop("backstop_seconds", None)

    events_path = paths.events_path
    result_path = paths.result_path
    model_dir = resolve_model_dir(paths=paths)
    hf_cache: Path | None = None

    emit_event(
        "job_start",
        "init",
        pct=0,
        msg=f"Starting CatBench for {model_id}",
        extra={"provider": paths.provider, "model_id": model_id, "revision": revision},
        events_path=events_path,
    )

    result: dict[str, Any] = {
        "status": "error",
        "model_id": model_id,
        "revision": revision,
    }
    runner = None
    try:
        paths.work_root.mkdir(parents=True, exist_ok=True)
        hf_cache = _configure_hf_env(paths.work_root)
        _ensure_matplotlib()

        emit_event(
            "stage_start",
            "download",
            pct=5,
            msg=f"Downloading {model_id}{'@' + revision if revision else ''}",
            events_path=events_path,
        )
        download(model_id, token, revision, model_dir=model_dir)
        emit_event(
            "stage_done",
            "download",
            pct=30,
            msg="Download complete",
            events_path=events_path,
        )

        # Download is the only step that needs HF_TOKEN; scrub before loading or running code.
        token = ""
        _scrub_secrets(work_cfg)

        _vision_preprocessor_shim(model_dir=model_dir)
        fmt = quant_method(model_dir=model_dir)
        result["format"] = fmt or "bf16"

        emit_event(
            "stage_start",
            "load",
            pct=35,
            msg=f"Loading weights ({result['format']})",
            events_path=events_path,
        )
        runner = load_model(fmt, model_dir=model_dir)
        emit_event(
            "stage_done",
            "load",
            pct=50,
            msg=f"Loaded with {runner.loader}",
            events_path=events_path,
        )

        result["loader"] = runner.loader
        result["engine"] = runner.engine
        result["prompts"] = {"svg": PROMPT_SVG, "python": PROMPT_PY}

        emit_event(
            "progress",
            "generate",
            pct=60,
            msg="Prompt 1/2 (SVG)",
            events_path=events_path,
        )
        print("[progress] prompt 1/2 (svg)", flush=True)
        svg_reply, svg_note = runner.generate(PROMPT_SVG, MAX_NEW_SVG)

        emit_event(
            "progress",
            "generate",
            pct=75,
            msg="Prompt 2/2 (Python)",
            events_path=events_path,
        )
        print("[progress] prompt 2/2 (python)", flush=True)
        py_reply, py_note = runner.generate(PROMPT_PY, MAX_NEW_PY)

        svg = extract_svg(svg_reply)
        result["svg"] = svg
        if not svg:
            result["svg_error"] = svg_note or "no <svg> element in the reply"
            result["svg_reply"] = svg_reply[:2000]

        code = extract_python(py_reply)
        result["python_source"] = code
        if not code:
            result["python_error"] = py_note or "no python in the reply"
            result["python_reply"] = py_reply[:2000]
        else:
            emit_event(
                "progress",
                "render",
                pct=90,
                msg="Rendering Python output in sandbox",
                events_path=events_path,
            )
            print("[progress] rendering the python answer (sandboxed)", flush=True)
            png, err = run_untrusted_python(code)
            if png:
                result["python_png_b64"] = base64.b64encode(png).decode("ascii")
            if err:
                result["python_error"] = err
            if png:
                up, up_err = run_untrusted_python(code, "upstream")
                result["upstream_render_ok"] = bool(up)
                result["upstream_render_bytes"] = len(up) if up else 0
                if up_err:
                    result["upstream_render_error"] = up_err

        result["status"] = "complete"
        result["elapsed"] = round(time.time() - t0, 1)
    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
        traceback.print_exc()
    finally:
        token = ""
        _scrub_secrets(work_cfg)
        try:
            if runner is not None:
                runner.unload()
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass
        shutil.rmtree(model_dir, ignore_errors=True)
        if hf_cache is not None:
            shutil.rmtree(hf_cache, ignore_errors=True)

    # Flush result JSON BEFORE emitting terminal done/fatal events so RemoteJobRunner never races.
    emit_result(result, result_path=result_path)
    if result["status"] == "complete":
        emit_event(
            "complete",
            "done",
            pct=100,
            msg=f"CatBench complete in {result.get('elapsed', 0):.0f}s",
            extra={"elapsed": result.get("elapsed", 0)},
            events_path=events_path,
        )
        print(f"[done] catbench {model_id} in {result.get('elapsed', 0):.0f}s", flush=True)
        return 0

    err_msg = str(result.get("error") or "unknown")
    emit_event(
        "error",
        "fatal",
        msg=err_msg,
        events_path=events_path,
    )
    print(f"[joberror] {err_msg}", flush=True)
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run BlockQuant CatBench workload")
    parser.add_argument("--config", default=None, help="Path to CatBench JSON config")
    parser.add_argument("--keep-config", action="store_true", help="Do not unlink config file on read")
    args = parser.parse_args(argv)

    paths = RunnerPaths.from_env()
    config_path = Path(args.config) if args.config else paths.config_path
    try:
        cfg = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception as e:
        err = f"config unreadable: {e}"
        emit_result({"status": "error", "error": err}, result_path=paths.result_path)
        emit_event("error", "fatal", msg=err, events_path=paths.events_path)
        print(f"[joberror] {err}", flush=True)
        return 1

    if not args.keep_config:
        try:
            os.unlink(config_path)
        except OSError:
            pass

    return run_catbench(cfg, paths)


if __name__ == "__main__":
    sys.exit(main())
