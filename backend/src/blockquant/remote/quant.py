#!/usr/bin/env python3
"""Remote quantization entrypoint - runs inside the RunPod pod.

Reads ``/root/bq-config.json``, downloads the source weights from
HuggingFace, runs ExLlamaV3's ``convert.py`` against the requested
bits-per-weight, optionally uploads the results back to HuggingFace,
then writes a final summary to ``/root/bq-result.json`` for the local
poller to pick up.

This file is shipped two ways:
  1. Baked into the prebuilt Docker image at ``/opt/blockquant/quant.py``
     (production path, see ``docker/Dockerfile.runpod``).
  2. SFTP'd to ``/root/quant.py`` by ``RunPodProvider.run_pipeline`` for
     pods running a non-baked base image (fallback path).

The two paths produce identical behaviour. Tests live in
``backend/tests/remote/test_quant.py``.
"""
from __future__ import annotations

import json
import os
import re
import select
import shutil
import subprocess
import sys
import time
import traceback
from collections import deque
from pathlib import Path

CONFIG_PATH = "/root/bq-config.json"
RESULT_PATH = "/root/bq-result.json"

# cards.py + card_template.md are shipped next to this script (SFTP'd by the
# provider or baked into the image), so make the script's own dir importable.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def _dir_size_gb(path: Path) -> float | None:
    try:
        total = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        return total / 1e9 if total else None
    except OSError:
        return None


def emit_result(payload: dict) -> None:
    """Write the final result JSON for the local poller."""
    try:
        with open(RESULT_PATH, "w") as f:
            json.dump(payload, f)
    except Exception as e:
        print(f"[fatal] could not write result: {e}", flush=True)


def _arm_self_terminate_backstop(pod_id: str, api_key: str, grace_seconds: float) -> None:
    """Spawn a detached process that terminates the pod after a grace window.

    This lets quant.py exit right after [done] so a live controller can drain
    the log, fetch the result, and terminate the pod itself first. The backstop
    fires only if that has not happened within the grace window (controller
    died), so it cannot orphan the pod and does not race a live controller.

    Uses urllib + the v1 REST DELETE with Bearer auth; the legacy GraphQL
    endpoint returns 403 for rpa_ keys. No dependency on the runpod SDK.
    """
    import subprocess
    # Pass pod id + key via env, NOT argv -- argv shows up in `ps`/proc/cmdline.
    code = (
        "import os, time, urllib.request as u;"
        f"time.sleep({float(grace_seconds)});"
        "u.urlopen(u.Request('https://rest.runpod.io/v1/pods/' + os.environ['BQ_POD'], "
        "method='DELETE', headers={'Authorization': 'Bearer ' + os.environ['BQ_KEY']}), timeout=20)"
    )
    subprocess.Popen(
        [sys.executable, "-c", code],
        env={**os.environ, "BQ_POD": pod_id, "BQ_KEY": api_key},
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


_CLIP_MEAN_STD = ([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])
_HALF_MEAN_STD = ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])

# What each vision family's own preprocessor_config.json says, keyed by the
# vision_config->model_type prefix. The pixel budgets are upstream's, restated
# as merged-token counts (pixels / (patch * merge)^2) so they hold for a model
# whose patch size differs: Qwen2-VL ships 3136/12845056 at factor 28,
# Qwen3-VL 65536/16777216 at factor 32, GLM-4V 12544/9633792 at factor 28.
# (processor_type, mean/std, min_tokens, max_tokens)
_VL_PREP_FAMILIES = (
    ("qwen3_5", ("Qwen2VLImageProcessorFast", _HALF_MEAN_STD, 64, 16384)),
    ("qwen3_vl", ("Qwen2VLImageProcessorFast", _HALF_MEAN_STD, 64, 16384)),
    ("glm4v", ("Glm4vImageProcessor", _CLIP_MEAN_STD, 16, 12288)),
    ("qwen2", ("Qwen2VLImageProcessorFast", _CLIP_MEAN_STD, 4, 16384)),
)
_VL_PREP_FALLBACK = _VL_PREP_FAMILIES[-1][1]


def _vision_preprocessor_config(model_dir: Path) -> None:
    """Give a VL source dir the preprocessor_config.json exllamav3 requires.

    A config.json with a vision_config makes exllamav3 open the file
    unconditionally -- there is no language-model-only path anywhere in it --
    so a merge that dropped the file is unloadable, FileNotFoundError before
    the first shard. convert.py copies every non-tensor file into the output,
    so whatever is here is what the published quant ships.

    It has to be *right*, not merely present. The 56px stub we used to write
    loaded fine and then broke every image: size->shortest/longest_edge are
    read as min/max_pixels, total pixel counts rather than edge lengths, and a
    56-pixel ceiling floors smart_resize to a zero-size grid ("height and width
    must be > 0"). Prefer the model's own numbers out of processor_config.json,
    which HF-style VL repos carry alongside; otherwise derive them from
    vision_config.
    """
    prep = model_dir / "preprocessor_config.json"
    if prep.exists():
        return
    try:
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return
    vis = cfg.get("vision_config")
    if not isinstance(vis, dict):
        return

    own = _image_processor_block(model_dir)
    if own:
        prep.write_text(json.dumps(own, indent=2))
        print("[preprocess] wrote preprocessor_config.json from the model's own "
              "processor_config.json", flush=True)
        return

    model_type = str(vis.get("model_type") or cfg.get("model_type") or "")
    proc_type, (mean, std), min_tok, max_tok = next(
        (v for k, v in _VL_PREP_FAMILIES if model_type.startswith(k)), _VL_PREP_FALLBACK
    )
    patch = int(vis.get("patch_size", 14))
    merge = int(vis.get("spatial_merge_size", 2))
    factor = patch * merge
    prep.write_text(json.dumps({
        # Pixel counts, not edge lengths. exllamav3 reads them as min/max_pixels.
        "size": {"shortest_edge": min_tok * factor ** 2,
                 "longest_edge": max_tok * factor ** 2},
        "patch_size": patch,
        "temporal_patch_size": int(vis.get("temporal_patch_size", 2)),
        "merge_size": merge,
        "image_mean": mean,
        "image_std": std,
        "image_processor_type": proc_type,
    }, indent=2))
    print(f"[preprocess] no preprocessor_config.json; derived one for {model_type or 'vl'} "
          f"(patch {patch}, merge {merge})", flush=True)


def _image_processor_block(model_dir: Path) -> dict | None:
    """The image_processor half of a processor_config.json, if it is complete.

    exllamav3 only looks in processor_config.json for Mistral3; every other
    arch wants the split-out file, so hoist the block across when we have it.
    """
    try:
        blk = json.loads((model_dir / "processor_config.json").read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return None
    blk = blk.get("image_processor")
    if not isinstance(blk, dict):
        return None
    need = ("size", "patch_size", "temporal_patch_size", "merge_size",
            "image_mean", "image_std", "image_processor_type")
    if not all(k in blk for k in need):
        return None
    size = blk["size"]
    if not (isinstance(size, dict) and "shortest_edge" in size and "longest_edge" in size):
        return None
    return blk


def _ensure_fast_tokenizer(model_dir: Path) -> None:
    """exllamav3's Tokenizer loads tokenizer.json (the fast format). Some models
    ship only the legacy vocab.json + merges.txt (e.g. LocateAnything's Qwen2
    tokenizer), so build tokenizer.json from them via transformers when absent.
    """
    if (model_dir / "tokenizer.json").exists():
        return
    from transformers import AutoTokenizer
    last = None
    for kw in ({"use_fast": True}, {"use_fast": True, "trust_remote_code": True}):
        try:
            tok = AutoTokenizer.from_pretrained(str(model_dir), **kw)
            tok.save_pretrained(str(model_dir))
            print("[tokenizer] built tokenizer.json from legacy vocab/merges", flush=True)
            return
        except Exception as e:  # noqa: BLE001
            last = e
    print(f"[tokenizer] WARN could not build tokenizer.json: {last}", flush=True)


# Config fields exllamav3 reads as ints. Fine-tunes/merges sometimes emit them
# as floats (e.g. "original_max_position_embeddings": 16384.0), and a float where
# an int is expected makes ext.rope() raise "incompatible function arguments"
# (this killed pagestorm-14b / ministral3 -- diagnosed by turboderp).
_INT_CFG_FIELDS = {
    "original_max_position_embeddings", "max_position_embeddings",
    "head_dim", "hidden_size", "intermediate_size", "moe_intermediate_size",
    "shared_expert_intermediate_size", "num_hidden_layers", "num_attention_heads",
    "num_key_value_heads", "num_experts", "num_experts_per_tok", "num_local_experts",
    "sliding_window", "vocab_size", "bos_token_id", "eos_token_id", "pad_token_id",
}


def _sanitize_config(model_dir: Path) -> None:
    """Coerce known integer config fields that ship as floats back to ints, incl.
    nested configs (llama_4_scaling, rope_parameters, text_config, ...). Only
    rewrites integral floats of allow-listed int fields, so genuine floats
    (rope_theta, scaling factors) are untouched."""
    cfg_path = model_dir / "config.json"
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return
    fixed = []

    def walk(o, pfx=""):
        if isinstance(o, dict):
            for k, v in o.items():
                if k in _INT_CFG_FIELDS and isinstance(v, float) and v == int(v):
                    o[k] = int(v)
                    fixed.append(f"{pfx}{k}: {v} -> {int(v)}")
                else:
                    walk(v, f"{pfx}{k}.")
        elif isinstance(o, list):
            for x in o:
                walk(x, pfx)

    walk(cfg)
    if fixed:
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        print(f"[config] coerced float int-fields: {', '.join(fixed)}", flush=True)


def _model_has_tensor_prefix(model_dir: Path, prefix: str) -> bool:
    """True if any model tensor key starts with `prefix`. Reads the safetensors
    index when present, else scans each .safetensors header. Fails OPEN (True) so
    we never wrongly strip something on an unreadable model."""
    return _model_has_tensor(model_dir, lambda k: k.startswith(prefix))


def _model_has_tensor_substring(model_dir: Path, part: str) -> bool:
    return _model_has_tensor(model_dir, lambda k: part in k)


def _model_has_tensor(model_dir: Path, match) -> bool:
    idx = model_dir / "model.safetensors.index.json"
    if idx.exists():
        try:
            return any(match(k) for k in json.loads(idx.read_text()).get("weight_map", {}))
        except Exception:
            return True
    import struct
    files = list(model_dir.glob("*.safetensors"))
    if not files:
        return True
    for sf in files:
        try:
            with open(sf, "rb") as f:
                hdr = json.loads(f.read(struct.unpack("<Q", f.read(8))[0]))
            if any(match(k) for k in hdr):
                return True
        except Exception:
            return True
    return False


def _disable_missing_mtp(model_dir: Path) -> None:
    """Qwen3.5 declares an MTP draft head (mtp_num_hidden_layers > 0), and
    exllamav3 quantizes it -- but most fine-tunes ship no mtp.* weights, so the
    convert dies on 'Required tensor mtp....weight not found'. If the weights
    aren't there, zero mtp_num_hidden_layers so exllamav3 skips MTP and quantizes
    the base model. (Diagnosed on Qwythos-9B.)"""
    cfg_path = model_dir / "config.json"
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except Exception:
        return
    if _model_has_tensor_prefix(model_dir, "mtp"):
        return
    fixed = []

    def walk(o, pfx=""):
        if isinstance(o, dict):
            for k, v in o.items():
                if k == "mtp_num_hidden_layers" and isinstance(v, int) and v > 0:
                    o[k] = 0
                    fixed.append(f"{pfx}{k}: {v} -> 0")
                else:
                    walk(v, f"{pfx}{k}.")

    walk(cfg)
    if fixed:
        cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        print(f"[config] no mtp.* weights present; disabled MTP: {', '.join(fixed)}", flush=True)


def _rfn_count(rfn_path: Path) -> int:
    """How many tensors sc_rfn_probe found, or 0 if unreadable."""
    try:
        d = json.loads(rfn_path.read_text(encoding="utf-8"))
        if isinstance(d, dict):
            # Key presence, not truthiness: an empty results list means the
            # probe found nothing, which is 0 -- an `or` chain falls through it
            # and returns the length of the wrapper dict instead.
            for k in ("results", "tensors"):
                if k in d:
                    return len(d[k])
        return len(d)
    except Exception:
        return 0


def _measured_all(measure_path: Path, rfn_path: Path) -> bool:
    """True once sc_measure has a result for EVERY tensor the probe found.

    Non-empty is not enough. sc_measure streams results and resumes from a
    partial file on its own, so a crash at tensor 50 of 151 leaves a file that
    reads as finished and hands sc_optimize a measurement covering a third of
    the model -- which it will happily build a recipe from. The probe walks the
    same module tree immediately beforehand, so its entry count is the expected
    total: 151 and 151 on the first real run.

    Unreadable rfn.json means no expected count, so fall back to re-running the
    stage rather than trusting a number we do not have.
    """
    exp = _rfn_count(rfn_path)
    if not exp:
        return False
    try:
        data = json.loads(measure_path.read_text(encoding="utf-8"))
        res = data.get("results") if isinstance(data, dict) else None
        if not isinstance(res, list):
            return False
    except Exception:
        return False
    covered = 0
    for r in res:
        if not isinstance(r, dict):
            continue
        if "members" in r:
            members = r["members"]
            if isinstance(members, list):
                covered += len(members)
        else:
            covered += 1
    return covered >= exp


def _heartbeat(proc, name: str, every: float = 30.0) -> list[str]:
    """Report a running stage into the log, and return its last lines.

    These stages used to run under capture_output, which meant one line at the
    start and silence until they exited -- and the controller's stall clock
    advances on the progress text CHANGING, so a stage outliving stall_timeout
    looked exactly like a hung pod and got a working one terminated.

    Not a straight passthrough: these are turboderp's scripts and they write
    tqdm bars, which are carriage returns rather than lines, so this reads raw
    and splits on both. Every fragment would be the flood the progress filter
    exists to keep out of the log, so it emits the newest one every `every`
    seconds. The [sc] prefix is what gets it past _PROGRESS_MARKERS.
    """
    keep: deque[str] = deque(maxlen=12)
    buf = ""
    start = last = time.monotonic()
    fd = proc.stdout.fileno()
    while True:
        # Wake on output OR on the clock. Reading straight off the pipe blocks
        # until the child writes, so a stage that goes quiet -- the only case
        # that actually looks like a hung pod -- would report nothing at all.
        # That was the first version of this, and it emitted one line in three
        # minutes while sc_trace loaded a model.
        ready, _, _ = select.select([fd], [], [], max(0.0, every - (time.monotonic() - last)))
        if ready:
            try:
                chunk = os.read(fd, 4096)
            except OSError:
                break
            if not chunk:
                break
            buf += chunk.decode("utf-8", "replace")
            parts = re.split(r"[\r\n]", buf)
            buf = parts.pop()
            for frag in parts:
                f = frag.strip()
                if not f:
                    continue
                keep.append(f)
                # turboderp's scripts mark one-off status with "--" and
                # warnings with "!!": the fan-out plan and its RAM budget,
                # Streaming vs Loading, a short trace. Waiting for the next
                # beat meant these were overwritten by whatever printed after
                # them, so the line that would have explained the 27B
                # sc_measure failure never left the pod -- and the pod went
                # with it.
                if f.startswith(("--", "!!")):
                    t = time.monotonic()
                    print(f"[sc] {name}: {int(t - start)}s {f[:150]}", flush=True)
                    last = t
        now = time.monotonic()
        if now - last >= every:
            # The live state of a tqdm bar is the UNTERMINATED fragment: it only
            # gets a \r when the next update lands, so reporting completed ones
            # meant reporting the previous update, or nothing on a stage sitting
            # on a single bar.
            cur = buf.strip() or (keep[-1] if keep else "working")
            # Elapsed is not decoration. get_progress is `grep | tail`, so a
            # repeated identical line leaves the controller's progress text
            # unchanged and its stall clock frozen -- the same failure by a
            # different route. This guarantees every beat differs.
            print(f"[sc] {name}: {int(now - start)}s {cur[:150]}", flush=True)
            last = now
    if buf.strip():
        keep.append(buf.strip())
    return list(keep)


# The self-calibration artifacts depend on the model and the donor, NOT on the
# bitrate: trace/cal/rfn/measure are reused verbatim across every variant, and
# only sc_optimize runs per bitrate. Within one job quant.py already shares
# them. Across jobs they died with the pod, so asking for a 3.5bpw next week
# regenerated 42 minutes of identical work -- 25.5 for sc_trace and 16.3 for
# sc_measure, measured. They total ~10 MB and cal.safetensors is token ids, so
# the size barely moves with the model.
_SC_CACHE_FILES = ("trace.json", "cal.safetensors", "rfn.json", "measure.json")


def _sc_cache_repo(owner: str, model_name: str) -> str:
    """Deterministic, so a pod can ask for it before spending anything.

    A dataset repo, and keyed on the base model rather than any one quant: the
    artifacts outlive any particular bitrate, and filing them inside an SC repo
    would mean deleting that repo takes the cache with it.
    """
    return f"{owner}/{model_name}-exl3-selfcal"


def _sc_cache_key(model_id: str, model_rev: str, donor_repo: str,
                  cal_rows: int, cal_cols: int) -> dict:
    """Everything the artifacts actually depend on.

    Reused under the wrong key this silently optimizes a quant against another
    model's measurements, which no error would ever surface -- so the match is
    exact and anything unrecognised regenerates. exllamav3's version is in here
    because sc_measure's output is its format, not ours.
    """
    try:
        import exllamav3
        exl = getattr(exllamav3, "__version__", "?")
    except Exception:
        exl = "?"
    return {
        "model_id": model_id,
        "model_rev": model_rev or "",
        "donor_repo": donor_repo or "",
        "cal_rows": int(cal_rows),
        "cal_cols": int(cal_cols),
        "exllamav3": exl,
        # The noise model the measurement was taken under. measure.json from an
        # iid run and one from a shaped run are not interchangeable -- the whole
        # point of the change is that they disagree -- so a cache written before
        # this must not be restored over it.
        "noise": "shaped+rfn_ref",
        "schema": 2,
    }


def _sc_cache_restore(api, repo_id: str, key: dict, work_root: Path,
                      trace_only: bool = False) -> bool:
    """Pull a matching cache into work_root. True if every artifact landed.

    Nothing is changed in _run_sc_stages to use this: its stages already skip
    what is on disk, so restoring the files IS the reuse. A partial restore is
    no worse than none -- whatever is missing simply gets rebuilt.
    """
    from huggingface_hub import hf_hub_download
    try:
        man = hf_hub_download(repo_id=repo_id, filename="manifest.json",
                              repo_type="dataset", token=api.token)
        have = json.loads(Path(man).read_text(encoding="utf-8"))
    except Exception:
        return False
    if have != key:
        diff = [k for k in key if have.get(k) != key.get(k)]
        print(f"[sc] cache at {repo_id} does not match ({', '.join(diff)}); rebuilding",
              flush=True)
        return False
    want = ("trace.json", "cal.safetensors") if trace_only else _SC_CACHE_FILES
    work_root.mkdir(parents=True, exist_ok=True)
    got = 0
    for name in want:
        try:
            src = hf_hub_download(repo_id=repo_id, filename=name,
                                  repo_type="dataset", token=api.token)
            shutil.copyfile(src, work_root / name)
            got += 1
        except Exception as e:
            print(f"[sc] cache miss for {name}: {type(e).__name__}", flush=True)
    if got:
        print(f"[sc] restored {got}/{len(want)} artifacts from {repo_id}",
              flush=True)
    return got == len(want)


def _sc_cache_save(api, repo_id: str, key: dict, work_root: Path) -> None:
    """Best-effort: the quant is what matters, the cache is an optimisation."""
    try:
        api.create_repo(repo_id=repo_id, repo_type="dataset", exist_ok=True, private=False)
        for name in _SC_CACHE_FILES:
            f = work_root / name
            if f.exists() and f.stat().st_size > 0:
                api.upload_file(path_or_fileobj=str(f), path_in_repo=name,
                                repo_id=repo_id, repo_type="dataset")
        # Manifest last: it is the thing a later run trusts, so it must not
        # appear before the files it vouches for.
        api.upload_file(path_or_fileobj=json.dumps(key, indent=2).encode(),
                        path_in_repo="manifest.json", repo_id=repo_id,
                        repo_type="dataset")
        print(f"[sc] cached calibration -> {repo_id}", flush=True)
    except Exception as e:
        print(f"[sc] WARN could not cache ({type(e).__name__}: {e})", flush=True)


def _container_ram_budget_gb(frac: float = 0.4,
                             root: str = "/sys/fs/cgroup") -> float | None:
    """System RAM sc_measure may give its pending states, from the cgroup.

    Its own default is half of MemAvailable from /proc/meminfo, and inside a
    container that is the host's memory, not ours. On the first 27B run it
    planned a single pass and kept every module's states in RAM -- 566 pending
    at module 44 of 67 and still climbing -- and then the pod stopped answering
    mid-measure, sshd included, which is what hitting a cgroup limit looks
    like from outside. The budget has to come from the limit the container is
    actually held to.

    None means no limit was found, and sc_measure's own default is then right.
    """
    def num(path):
        try:
            v = Path(path).read_text().strip()
        except OSError:
            return None
        return None if v in ("", "max") else int(v)

    def stat(path, key):
        try:
            for line in Path(path).read_text().splitlines():
                k, _, v = line.partition(" ")
                if k == key:
                    return int(v)
        except (OSError, ValueError):
            pass
        return 0

    r = Path(root)
    if (r / "memory.max").exists():                         # cgroup v2
        limit = num(r / "memory.max")
        used = num(r / "memory.current") or 0
        reclaim = stat(r / "memory.stat", "inactive_file")
    else:                                                   # cgroup v1
        limit = num(r / "memory" / "memory.limit_in_bytes")
        used = num(r / "memory" / "memory.usage_in_bytes") or 0
        reclaim = stat(r / "memory" / "memory.stat", "total_inactive_file")
    # v1 reports about 2^63 when nothing is set.
    if not limit or limit >= 1 << 60:
        return None
    # Page cache from reading the weights is charged to the cgroup but gives
    # way under pressure, so it is not counted as used.
    avail = limit - max(0, used - reclaim)
    if avail <= 0:
        return None
    return max(4.0, round(avail * frac / 1024 ** 3, 1))


def _has_mtp(model_dir: Path) -> bool:
    """Does this model carry usable multi-token-prediction weights?

    Declaring mtp_* in config is not enough -- plenty of fine-tunes inherit the
    keys and ship none of the tensors, which is what _disable_missing_mtp
    exists to clean up. So look for the weights.
    """
    try:
        idx = Path(model_dir) / "model.safetensors.index.json"
        if idx.is_file():
            w = json.loads(idx.read_text(encoding="utf-8")).get("weight_map") or {}
            return any(k.startswith("mtp.") or ".mtp." in k for k in w)
        from safetensors import safe_open
        for f in sorted(Path(model_dir).glob("*.safetensors")):
            with safe_open(str(f), framework="pt") as h:
                if any(k.startswith("mtp.") or ".mtp." in k for k in h.keys()):
                    return True
        return False
    except Exception:
        return False


def _run_sc_stages(model_dir: Path, donor_dir: Path, work_root: Path, bpw: float,
                   head_bits: int | None, cal_rows: int, cal_cols: int,
                   timings: dict | None = None,
                   on_built=None,
                   trace_only: bool = False) -> tuple[Path | None, Path]:
    """Self-calibration: produce (recipe.yaml, cal.safetensors) for one bitrate.

    trace_only stops after sc_trace and returns (None, cal): the SCT kind,
    calibrated on the trace with the budgeted allocation choosing the bits.

    Four of turboderp's scripts in order, each a subprocess so a crash in one
    is a stage failure rather than something that takes this process with it.
    Every coupling below cost a pod to discover -- see backend/scripts/
    sc_chain_smoke.py, which runs the same sequence small:

      - sc_measure's -tr takes sc_trace's -co (packed safetensors), NOT its -o
        (the qbench trace JSON). Hand it the JSON and it falls back to the
        bundled corpus without saying so, which optimizes the quant against the
        wrong distribution.
      - donor_dir must be a quant of THIS model. sc_rfn_probe walks both module
        trees together, and sc_measure runs the donor's trace through this
        model's embedding, so a foreign tokenizer indexes out of range.
      - cal_rows/cal_cols must match what the conversion will ask for. convert
        crops the file to its own --cal_rows x --cal_cols and refuses anything
        smaller, so the caller passes one pair to both.
      - A stage is judged on the artifact it leaves. sc_measure can write its
        output and still exit non-zero.
    """
    sc = _selfcal_dir()
    if sc is None:
        raise RuntimeError("vendored selfcal scripts not found on this pod")
    work_root.mkdir(parents=True, exist_ok=True)
    trace = work_root / "trace.json"
    cal = work_root / "cal.safetensors"
    rfn = work_root / "rfn.json"
    measure = work_root / "measure.json"
    recipe = work_root / f"recipe-{bpw}.yaml"

    def stage(name: str, args: list[str], produces: Path, done=None) -> None:
        # Resume: every one of these is expensive and all of them can be
        # re-entered, so a retried job does not redo what already landed.
        # `done` is for a stage that creates its file up front and fills it in
        # as it goes -- existence there means "started", not "finished".
        ok = done or (lambda p: p.stat().st_size > 0)
        if produces.exists() and ok(produces):
            print(f"[sc] {name} already done -> {produces.name}", flush=True)
            if timings is not None:
                timings[name] = 0.0   # reused, not run
            return
        _t0 = time.monotonic()
        print(f"[sc] {name} ...", flush=True)
        # -u, because these scripts print without flush=True and their stdout
        # here is a pipe: Python block-buffers it, so a quiet stage's output
        # sits in an 8K buffer for the whole run and the heartbeat has nothing
        # to report. sc_trace prints enough to keep filling the buffer and
        # looked fine; sc_measure printed "Reference pass" and went dark for
        # 13 minutes.
        proc = subprocess.Popen([sys.executable, "-u", str(sc / f"{name}.py"), *args],
                                cwd=str(sc), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT)
        tail = _heartbeat(proc, name)
        rc = proc.wait()
        if not (produces.exists() and ok(produces)):
            raise RuntimeError(f"sc stage {name} left no usable {produces.name} "
                               f"(exit {rc}): " + " | ".join(tail))
        _el = time.monotonic() - _t0
        if timings is not None:
            timings[name] = round(_el, 1)
        # Timed because every estimate of this so far has been a guess, and each
        # one was wrong: the cost band multiplies a 35B baseline by 4, which no
        # measured SC run has ever justified. Recorded per run so the estimate
        # can be fitted from real jobs instead.
        print(f"[sc] {name} done -> {produces.name} ({_el / 60:.1f}m)", flush=True)
        # Cache what just landed rather than waiting for the whole chain. The
        # first 27B run finished sc_trace (133 minutes) and sc_rfn_probe, then
        # lost its pod in sc_measure, and the cache had saved nothing because
        # it only ran once all four were done. A retry should start at the
        # stage that failed, not at the beginning.
        if on_built is not None and name in ("sc_trace", "sc_rfn_probe", "sc_measure"):
            on_built(name)

    # No -tp. The 27B's trace ran -tp on 2x A100 at 77 tok/s, and two things
    # were wrong with that. exllamav3's native TP backend all-reduces through
    # host shared memory, twice per layer per step. And on a model with
    # recurrent state (GDN hybrids: Qwen3.5/3.8, Nemotron-H) the generator caps
    # concurrency at the cache's state slots, which 1.5.0's sc_trace left at
    # model_init's default of 1 -- so it generated one conversation at a time.
    # 1.6.5 sets 32. Without -tp the donor loads on one card when it fits and
    # layer-splits across the rest when it does not.
    trace_argv = ["-m", str(donor_dir), "-o", str(trace), "-co", str(cal),
                  "-cr", str(cal_rows), "-cc", str(cal_cols)]
    # Self-speculative decoding off the model's own MTP head, where it has one.
    # This stage is pure generation and the longest thing in the job, so it is
    # where drafting would pay if anywhere -- but nothing has timed it, and at
    # a batch of ~150 rows generation is closer to compute-bound, where drafts
    # buy much less than at batch 1. The estimate does not count on it.
    # Speculative decoding samples from the same distribution, so the corpus
    # stays on-policy -- it will not be the same token sequence for a given
    # seed, but it is the same kind of text.
    #
    # Retried without it on failure rather than trusted: drafting is the most
    # model-specific thing here, and losing a pod to it would cost more than
    # the stage saves.
    if _has_mtp(donor_dir):
        try:
            stage("sc_trace", trace_argv + ["-mtp"], cal)
        except RuntimeError as e:
            print(f"[sc] MTP drafting failed ({e}); retrying without it", flush=True)
            stage("sc_trace", trace_argv, cal)
    else:
        stage("sc_trace", trace_argv, cal)
    if trace_only:
        if donor_dir is not None and Path(donor_dir).exists():
            shutil.rmtree(donor_dir, ignore_errors=True)
        return None, cal
    stage("sc_rfn_probe", ["-mq", str(donor_dir), "-mr", str(model_dir),
                           "-o", str(rfn)], rfn)
    if donor_dir is not None and Path(donor_dir).exists():
        shutil.rmtree(donor_dir, ignore_errors=True)
    # --load-mode auto, NOT --streaming. Streaming walks one module at a time
    # and keeps the cached states in system RAM, so it is bound by the CPU: a
    # 0.8B measured that way ran 12-16 minutes at ~13 cores with the GPU at 7%,
    # on a card it would have fit in several times over. Forcing it gave up the
    # resident path on every model regardless of size. auto checks free VRAM
    # first and still falls back to streaming -- on the estimate, and again if
    # the load actually OOMs -- so this is faster where it fits and identical
    # where it does not.
    #
    # The output file is written up front either way, with an empty "results",
    # so it exists seconds in and keeps that shape for the whole stage. On size
    # alone a resumed job would skip the measurement and a crash halfway would
    # read as success, and sc_optimize would build the recipe from nothing.
    # --shaped and -rr are not optional extras, they are how this is meant to
    # be run. The script's own help calls shaped "recommended", and its header
    # says the iid default carries a median 1.95x KL overestimate with strong
    # per-type structure, up to 5.8x on v_proj -- "the bias is almost entirely
    # the missing LDLQ error shaping". A recipe fitted to that bias protects
    # the wrong tensors. Shaped noise reuses the quantizer's own Hessians, so
    # damping, sign flips, block Hadamard and the block-16 LDL match conversion
    # byte for byte.
    #
    # -rr is what sc_rfn_probe exists for: per-tensor noise anchored to the
    # real error of an actual quant of this model, overriding the one global
    # --rfn pair. We were generating rfn.json, handing it to sc_optimize, and
    # never giving it to the measurement that needed it -- so every tensor was
    # probed at the same 0.29/0.145 regardless of how it actually quantizes.
    #
    # Measured consequence, on Qwen3.5-0.8B at 3.0bpw against a plain quant of
    # the same bitrate and head/vision bits: SC came out at 0.1200 median KL
    # against plain's 0.0782. Worse, from a pipeline that ran clean.
    measure_argv = ["-m", str(model_dir), "-o", str(measure),
                    "--load-mode", "auto", "-tr", str(cal),
                    "--shaped", "-rr", str(rfn)]
    sys_gb = _container_ram_budget_gb()
    if sys_gb:
        # A budget below the full fan-out splits the work into passes, and
        # sc_measure writes its results after every pass and resumes from a
        # partial file -- so this also turns a late crash into lost minutes
        # rather than lost hours.
        measure_argv += ["--max-sys", str(sys_gb)]
        print(f"[sc] sc_measure system RAM budget {sys_gb} GB (from the cgroup limit)",
              flush=True)
    stage("sc_measure", measure_argv, measure,
          done=lambda p: _measured_all(p, rfn))
    opt_argv = ["-m", str(measure), "-b", str(bpw), "-rr", str(rfn), "-o", str(recipe)]
    if head_bits is not None:
        opt_argv += ["-hb", str(int(head_bits))]
    stage("sc_optimize", opt_argv, recipe)
    return recipe, cal


def _quant_drafter(draft_id: str, *, base_model: str, api, owner: str, hf_token: str,
                   quant_root: Path, parser, prepare, exl_main, bits: float = 4.0) -> str | None:
    """Quantize a speculative-decoding drafter and publish it. Returns its repo.

    A DFlash2 drafter for Qwen3.8-Flash-Next converts at 4 bpw in about 45 s
    (dot_treo, #quant-test), and people in the channel were asking how to make
    one. On a pod that is already up for the model, that is nearly free; on a
    pod of its own it would be ten minutes of rental for a minute of work.
    Best-effort: the model's quants are the job, this rides along.
    """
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
            encoding="utf-8")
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


def _selfcal_dir() -> Path | None:
    """Where the vendored selfcal tree is, whichever layout this is running in.

    The pod flattens this file to /opt/blockquant/quant.py (baked, then
    overwritten with the current one) or /root/quant.py, so the repo's
    blockquant/remote/quant.py -> blockquant/selfcal relationship does not hold
    there. Getting it wrong is silent: the import fails into a best-effort
    handler and the number it was going to produce just never appears.
    """
    for cand in (Path(__file__).parent / "selfcal",
                 Path(__file__).parent.parent / "selfcal",
                 Path("/opt/blockquant/selfcal")):
        if (cand / "sc_measure.py").is_file():
            return cand
    return None


def _kl_kernel_usable() -> bool:
    """Whether exllamav3's CUDA compute_kl_div can be trusted on this image.

    It segfaulted on the builds we ran before 1.5.0, and a segfault takes the
    whole pod down mid-job rather than raising something we could catch. So the
    check runs in a subprocess on tiny tensors: a crash there costs a second and
    tells us to use the torch path instead.
    """
    import subprocess
    probe = (
        "import torch;"
        "from exllamav3.util.measures import compute_kl_div;"
        "a=torch.randn(4,128,device='cuda');b=torch.randn(4,128,device='cuda');"
        "r=compute_kl_div(a,b,128);"
        "assert torch.isfinite(r).all();"
        "print('ok')"
    )
    try:
        p = subprocess.run([sys.executable, "-c", probe], capture_output=True,
                           timeout=120, text=True)
    except Exception as e:
        print(f"[kl] kernel probe failed to run ({type(e).__name__}); using torch", flush=True)
        return False
    if p.returncode == 0 and "ok" in p.stdout:
        return True
    why = f"exit {p.returncode}" + (f", {p.stderr.strip().splitlines()[-1]}" if p.stderr.strip() else "")
    print(f"[kl] compute_kl_div unusable ({why}); using torch", flush=True)
    return False


def _trace_subset(trace_path, rows: int):
    """A `rows`-row slice of a qbench trace, written beside it.

    The full trace is every (context, response) pair sc_trace sampled --
    hundreds of variable-length rows, more than the eval needs. Strided rather
    than a prefix, because rows come out in conversation order and the seed set
    is grouped by domain.
    """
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
            data["rows"] = [all_rows[min(len(all_rows) - 1, int(i * step))]
                            for i in range(rows)]
        out = trace_path.with_name(f"{trace_path.stem}-eval{rows}.json")
        out.write_text(json.dumps(data), encoding="utf-8")
        return out
    except Exception as e:
        print(f"[kl] WARN trace unusable ({type(e).__name__}: {e}); using wiki2",
              flush=True)
        return None


def _kl_div_eval(quant_dir: Path, fp16_dir: Path, rows: int = 10,
                 seq_len: int = 2048,
                 trace_path: Path | None = None,
                 ref_state: dict | None = None) -> tuple[dict | None, str]:
    """KL(fp16 || quant) over held-out text, as qbench reports it.

    Returns (stats, method). stats carries kld, kld_median, the p10-p90 spread
    and buckets by reference confidence -- the shape turboderp's qbench emits,
    computed by his own DiffStats, so a number on our card can be read against
    his. The median and the high-confidence buckets are the ones worth quoting:
    per his own note, the mean is dominated by tokens where the reference itself
    is undecided, where any perturbation is amplified.

    Two passes, one model resident at a time: the fp16 writes reference logits
    and per-token confidence to disk, then the quant is streamed against them.
    That is qbench's own arrangement and it is what lets a 35B fp16 fit on an
    80GB card. Best-effort throughout: returns (None, "") so a finished quant
    still uploads without a number.
    """
    import shutil
    import tempfile
    if ref_state is not None and ref_state.get("fp16_oom"):
        print("[kl] skipping eval: fp16 reference OOMed earlier in this job", flush=True)
        return None, ""
    try:
        import torch
        from exllamav3 import Config, Model, Cache, Tokenizer
        _sc = _selfcal_dir()
        if _sc is None:
            print("[kl] WARN vendored qbench not found; no KL this run", flush=True)
            return None, ""
        sys.path.insert(0, str(_sc))
        from eval.qbench.measure import DiffStats, save_reference_row, print_stats
        from eval.qbench.data import QCache, get_test_rows, save_tensors
    except Exception as e:
        print(f"[kl] WARN import failed: {type(e).__name__}: {e}", flush=True)
        return None, ""

    try:
        # qbench's own loader: wiki2 at 10x2048, which is what its example
        # project ships and the only corpus sc_measure implements. We measured
        # openwebtext at 8x8192 before, which is a supported source but nobody
        # else's geometry, so the number could not be read against anyone's.
        # It also applies the chat template (prepend_hf_chat_context) and
        # reports prefix_len, so metrics skip the framing rather than scoring it.
        project = {
            # The reference's tokenizer, as qbench's example does. Keying it on
            # the quant instead would re-tokenize per variant, since the cache
            # key is a hash of (dataset spec, tokenizer source).
            "tokenizer": {"source": str(fp16_dir), "template": True},
            "logit_cache": {"dir": str(fp16_dir.parent), "max_size_gb": 50},
        }
        # Prefer the model's own sampled output when there is a trace for it.
        # turboderp's qbench_prompts.py says why: "evaluating quants on
        # external corpora measures divergence on text the model may never
        # produce itself ... raw web text is so far out of distribution that
        # the noise floor inflates and KLD ordering degrades". Ordering is the
        # whole job of the number on the card -- it is what says which of two
        # quants is better. sc_trace writes a qbench-compatible trace on every
        # self-calibrated run and we had been using it only as sc_measure's -tr
        # and then deleting it with the pod.
        sub = _trace_subset(trace_path, rows) if trace_path else None
        if sub is not None:
            project["test_trace"] = str(sub)
            corpus = "self-sampled trace"
        else:
            project["test_data"] = {"source": "wiki2", "rows": rows,
                                    "length": seq_len, "stride": seq_len}
            corpus = "wiki2"
        qcache = QCache(project["logit_cache"])
        ids, ranges, trace_vocab = get_test_rows(project, qcache)
        tcfg = Config.from_directory(str(quant_dir))
        tokenizer = Tokenizer.from_config(tcfg)
        vocab = trace_vocab or tokenizer.actual_vocab_size
        method = (f"qbench · {corpus} · {ids.shape[0]} rows" if corpus != "wiki2"
                  else f"qbench · {corpus} · {rows}×{seq_len}")
        seqs = [ids[i:i + 1, :] for i in range(ids.shape[0])]
    except Exception as e:
        print(f"[kl] WARN test data failed: {type(e).__name__}: {e}", flush=True)
        return None, ""

    # exllamav3 asserts the cache is a multiple of 256, and qbench's rows are
    # not: prepend_hf_chat_context puts a chat prefix in front of each 2048, so
    # the row is 2048 + however long that framing came out.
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
                # batch_shape is the cache's geometry, not the input's -- the
                # real length comes from input_ids -- and attn.py asserts the
                # seq len is a page multiple, so it takes the rounded value.
                params = {"attn_mode": "flash_attn", "cache": cache,
                          "past_len": 0, "batch_shape": (1, cache_len)}
                logits = model.forward(seq, params=params)
                on_row(i, logits)
                # A hybrid/linear-attn model takes a recurrent state slot per
                # forward: with no "recurrent_states" in params, exllamav3
                # allocates from the cache's pool and this fresh dict per row
                # means it never comes back. The pool is max_batch_size, 16 by
                # default, and kl_rows is 40 -- so row 17 died on "Cannot
                # create new state: no available slots" and the job published
                # with no KL number. Rows are independent (past_len 0), so
                # hand the slots back after each one.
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

    ref_key = (str(fp16_dir), corpus, int(ids.shape[0]), int(ids.shape[-1]),
               str(sub) if sub is not None else "")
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
                _forward_rows(fp16_dir, lambda i, lg: save_reference_row(str(stage), i, lg, ranges[i], conf_rows))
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
            # Same quantity, plain torch in 256-token slices to cap fp32 VRAM
            # during softmax/log_softmax over large vocabularies.
            from eval.qbench.data import load_tensor
            from exllamav3.util.measures import compute_target_log_probs

            def _cmp(r, logits):
                a, b = ranges[r]
                lg = logits[:, a:b, :].float()
                lg.clamp_(min=-200.0)
                tgt = ids[r, a + 1:b].view(1, -1).to(lg.device)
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
    """Run a single prompt through the freshly quantized model for the card/embed.

    Loads the quant (small, fits easily) and generates one greedy completion so
    the requester sees how this bpw actually responds. Applies the model's chat
    template when it has one, else treats the prompt as raw text. Best-effort:
    returns None on any failure so a finished quant still uploads.
    """
    # "Draw an SVG" prompts (the catbench) need room to emit the whole drawing;
    # short Q&A still stops early on the eos token, so a bigger cap is free there.
    if "svg" in prompt.lower():
        max_new_tokens = max(max_new_tokens, 2048)
    try:
        import torch
        from exllamav3 import Config, Model, Cache, Tokenizer, Generator, GreedySampler
    except Exception as e:
        print(f"[sample] WARN import failed: {type(e).__name__}: {e}", flush=True)
        return None

    model = None
    try:
        # Chat-template the prompt with transformers when the model ships one,
        # so instruct models reply in-character; base models get the raw prompt.
        # Collect stop tokens too, so generation ends at the turn boundary
        # instead of running the full budget and rambling past <|im_end|>.
        text, special = prompt, False
        stop: list = []
        end_strs = ("<|im_end|>", "<|eot_id|>", "<|end|>", "<end_of_turn>")
        try:
            from transformers import AutoTokenizer
            hf_tok = AutoTokenizer.from_pretrained(str(quant_dir))
            if getattr(hf_tok, "chat_template", None):
                text = hf_tok.apply_chat_template(
                    [{"role": "user", "content": prompt}],
                    add_generation_prompt=True, tokenize=False,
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
            prompt=text, max_new_tokens=max_new_tokens, sampler=GreedySampler(),
            completion_only=True, encode_special_tokens=special, add_bos=not special,
            stop_conditions=(list(dict.fromkeys(stop)) or None),
        )
        resp = out if isinstance(out, str) else (out[0] if out else "")
        resp = (resp or "").strip()
        # Belt-and-suspenders: drop anything past a turn-end marker the stop
        # conditions didn't catch, and trim a trailing special token.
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


_UPLOAD_TRIES = 4
# Nothing here comes good on a retry: bad request, bad token, no write access,
# missing repo, payload rejected. Everything else (429, 5xx, a dropped socket)
# is worth another go.
_UPLOAD_TERMINAL = {400, 401, 403, 404, 413}


def _exllamav3_source() -> dict:
    """The exllamav3 this conversion ran on: version, and the commit it was
    built from. pip records the commit for a git install; for the prebuilt
    wheel the image uses, the image writes it to /opt/blockquant/exllamav3_ref.
    """
    import importlib.metadata as md
    out = {"version": None, "commit": None}
    try:
        dist = md.distribution("exllamav3")
        out["version"] = dist.version
        du = json.loads(dist.read_text("direct_url.json") or "{}")
        out["commit"] = (du.get("vcs_info") or {}).get("commit_id")
    except Exception:
        pass
    # A wheel install records no commit; the image writes the ref it installed.
    if not out["commit"]:
        try:
            out["commit"] = Path("/opt/blockquant/exllamav3_ref").read_text().strip() or None
        except OSError:
            pass
    return out


def _provenance(*, repo_id: str, variant: str, rec: dict, name_parts: dict, base_repo: str,
                base_revision: str | None, subfolder: str, codebook: str, cal_rows, cal_cols,
                donor_repo: str, exllamav3: dict, job_id: str | None) -> dict:
    """blockquant.json: what a quant is and how it was made, shipped with the
    weights so it travels with any commit of them.

    Built field by field, never from the job config, which holds the HF token
    and the RunPod key. It cannot name its own commit -- that does not exist
    until it is uploaded -- so the pinned quant commit is reported beside it.
    """
    sc = bool(name_parts.get("sc") or name_parts.get("sc_lite"))
    return {
        "schema": 1,
        "job_id": job_id or None,
        "quant": {
            "repo_id": repo_id,
            "bits": float(variant),
            "head_bits": rec.get("_head_bits"),
            "vision_bits": rec.get("_vision_bits"),
            "mtp_bits": name_parts.get("mtp_bits"),
            "ngram_bits": name_parts.get("ngram_bits"),
            "hq": name_parts.get("hq"),
            "codebook": rec.get("_codebook", codebook),
            "cal_rows": rec.get("_cal_rows", cal_rows),
            "cal_cols": cal_cols,
            "calibration": ("self-sampled, trace only" if name_parts.get("sc_lite")
                            else "self-sampled, measured" if sc else "exllamav3 bundled"),
            "donor_repo": donor_repo if sc else None,
        },
        "base_model": {"repo_id": base_repo, "revision": base_revision, "subfolder": subfolder or None},
        "exllamav3": exllamav3,
        "quality": ({"kl_median": rec["kl_div"], "method": rec.get("kl_method"),
                     "file": "bq_quality.json"} if rec.get("kl_div") is not None else None),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def _pin_heads(api, outputs) -> None:
    """Record each repo's head once its card is up: the commit to offer
    anyone who needs one that will not move. It holds the same weights as the
    upload commit plus the card and chart. Asked of the Hub rather than taken
    from the last upload_file, because several files went up after the
    weights and the order is not worth depending on.
    """
    for o in outputs:
        repo_id = o.get("hf_repo_id")
        if not repo_id:
            continue
        try:
            sha = api.model_info(repo_id).sha
        except Exception as e:
            print(f"[upload] {o['variant']} WARN could not read the head ({type(e).__name__})",
                  flush=True)
            continue
        o["hf_pinned"] = sha
        print(f"[upload] {o['variant']} pinned {repo_id}@{sha}", flush=True)


def _upload_folder_hb(api, path, repo_id, variant):
    """upload_folder on a worker thread with a 20s heartbeat -- pushing tens of
    GB is silent for minutes, the last quiet phase that could trip the
    controller's stall watchdog. Raises on failure (after join).

    Retried, because the pod is torn down afterwards: one transient error used
    to throw away a conversion that had already succeeded. upload_folder asks
    the remote what it already has and pushes only the rest, so a retry resumes
    a part-uploaded repo rather than starting it again.

    Returns the CommitInfo of the attempt that succeeded, so the caller records
    the commit that holds these weights rather than a branch name.
    """
    import threading
    for attempt in range(1, _UPLOAD_TRIES + 1):
        done, err = threading.Event(), {}

        def _do():
            try:
                err["commit"] = api.upload_folder(folder_path=path, repo_id=repo_id,
                                                  repo_type="model")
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
        t.join()
        exc = err.get("exc")
        if exc is None:
            return err.get("commit")
        code = getattr(getattr(exc, "response", None), "status_code", None)
        if code in _UPLOAD_TERMINAL or attempt == _UPLOAD_TRIES:
            raise exc
        wait = 30 * 2 ** (attempt - 1)
        print(f"[upload] {variant} attempt {attempt}/{_UPLOAD_TRIES} failed "
              f"({code or type(exc).__name__}); resuming in {wait}s", flush=True)
        time.sleep(wait)


def _written_quant_config(out_dir) -> dict:
    """quantization_config the converter just wrote, or {} if unreadable.

    Head bits, codebook and calibration size are all optional on the request
    now -- unset means exllamav3 picks. Cards state those numbers, so read what
    was actually produced instead of repeating upstream's defaults here and
    diverging the day one of them moves.
    """
    try:
        cfg = json.loads((Path(out_dir) / "config.json").read_text(encoding="utf-8"))
        return cfg.get("quantization_config") or {}
    except Exception:
        return {}


def _coerce_quant_config(out_dir, variant) -> None:
    """Write int `bits` and float `bits_per_weight` before uploading.

    Doing this on the pod keeps the pinned upload commit identical to what
    publish_quant.py expects so card updates do not need a follow-up config
    commit.
    """
    p = Path(out_dir) / "config.json"
    cfg = json.loads(p.read_text(encoding="utf-8"))
    qc = cfg.get("quantization_config", {})
    qc["bits"] = int(float(variant))
    qc["bits_per_weight"] = float(variant)
    cfg["quantization_config"] = qc
    p.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _repo_quant_config(repo_id: str, hf_token: str) -> dict:
    """A published quant's own quantization_config, or {} if unreadable."""
    try:
        from huggingface_hub import hf_hub_download

        p = hf_hub_download(repo_id, "config.json", token=hf_token or None)
        return json.loads(Path(p).read_text(encoding="utf-8")).get("quantization_config") or {}
    except Exception:
        return {}


def _repo_codebook(repo_id: str, hf_token: str, default: str = "mcg") -> str:
    """Codebook a published quant was made with, from its own config.json.

    ExLlamaV3 records it in quantization_config. Older quants predate the key
    and were all mcg, which is also the converter's default.
    """
    return str(_repo_quant_config(repo_id, hf_token).get("codebook") or default)


def _finalize_cards(outputs, model_id, model_name, owner, hf_token,
                    head_bits, cal_rows, codebook, model_dir,
                    name_parts: dict | None = None, donor_repo: str = "",
                    drafter_repo: str | None = None) -> None:
    """Render each variant's card with the full cross-variant table and push
    README.md to its repo. Runs after the serial upload+delete, so the out_dir
    is gone -- sizes/KL come from the recs and the card goes up via the API."""
    import cards
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token)
    try:
        model_config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    except Exception:
        model_config = {}

    quant_rows = [{
        "variant": o["variant"], "head_bits": o.get("_head_bits", head_bits),
        "cal_rows": o.get("_cal_rows", cal_rows),
        "vision_bits": o.get("_vision_bits"),
        # Without this the Mode column calls a self-calibrated quant "plain",
        # which is the one distinction the column exists to draw.
        "sc": bool((o.get("_name_parts") or {}).get("sc")),
        "sc_lite": bool((o.get("_name_parts") or {}).get("sc_lite")),
        "mtp_bits": (o.get("_name_parts") or {}).get("mtp_bits"),
        "ngram_bits": (o.get("_name_parts") or {}).get("ngram_bits"),
        "hq": (o.get("_name_parts") or {}).get("hq"),
        "repo_id": o.get("hf_repo_id") or cards.exl3_repo_id(
            owner, model_name, o["variant"], **(o.get("_name_parts") or {})),
        "size_gb": o.get("_size_gb"),
        "url": o.get("hf_url") or "https://huggingface.co/" + cards.exl3_repo_id(
            owner, model_name, o["variant"], **(o.get("_name_parts") or {})),
        "kl_div": o.get("kl_div"),
        "kl_method": o.get("kl_method"),
    } for o in outputs]

    license_id = cards.fetch_license(model_id, hf_token or None)
    collection_url = cards.collection_url_for(owner=owner, base_name=model_name, token=hf_token)

    for o in outputs:
        _np = o.get("_name_parts") or name_parts or {}
        repo_id = o.get("hf_repo_id") or cards.exl3_repo_id(owner, model_name, o["variant"], **_np)
        card = cards.render_exl3_card(
            base_repo=model_id, repo_id=repo_id, variant=o["variant"],
            head_bits=o.get("_head_bits", head_bits),
            vision_bits=o.get("_vision_bits"),
            cal_rows=o.get("_cal_rows", cal_rows),
            size_gb=o.get("_size_gb"),
            model_config=model_config, quant_rows=quant_rows,
            collection_url=collection_url, license_id=license_id,
            quantized_by=owner, codebook=o.get("_codebook", codebook),
            donor_repo=donor_repo or None, drafter_repo=drafter_repo,
            **{k: _np.get(k) for k in ("sc", "sc_lite", "mtp_bits", "ngram_bits", "hq")
               if _np.get(k) is not None},
        )
        api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md",
                        repo_id=repo_id, repo_type="model")
        # The card links kl.svg whenever this returns one, so the two go up
        # together or the card shows a broken image.
        svg = cards.build_kl_svg(quant_rows, repo_id)
        if svg:
            api.upload_file(path_or_fileobj=svg.encode(), path_in_repo="kl.svg",
                            repo_id=repo_id, repo_type="model")
        print(f"[card] {o['variant']} written", flush=True)


def _backfill_sibling_kl(*, outputs, model_id, model_name, owner, hf_token,
                         head_bits, cal_rows, codebook, kl_rows, model_dir,
                         scratch_dir, max_eval=8, sc_work: Path | None = None,
                         ref_state: dict | None = None, donor_repo: str = "",
                         drafter_repo: str | None = None) -> None:
    """Retroactively fill KL for existing sibling quants of the same base.

    The fp16 source is already on the pod, so any {owner}/{model_name}-exl3-*
    repo missing a KL number only needs its (small) quant downloaded to measure.
    Writes bq_quality.json into each, then re-renders every card in the
    collection so the Quants table carries KL for all siblings. Fully
    best-effort: the finished quant has already uploaded by the time this runs.
    """
    import shutil
    try:
        import cards
    except ImportError:
        from blockquant import cards
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download
    from huggingface_hub.utils import EntryNotFoundError

    api = HfApi(token=hf_token)

    def _repo_size_gb(repo_id: str):
        try:
            info = api.model_info(repo_id, files_metadata=True)
            total = sum((s.size or 0) for s in info.siblings
                        if s.rfilename.endswith(".safetensors"))
            return (total / 1e9) or None
        except Exception:
            return None

    def _repo_prov(repo_id: str) -> dict:
        try:
            p = hf_hub_download(repo_id, "blockquant.json", token=hf_token or None)
            return json.loads(Path(p).read_text(encoding="utf-8"))
        except Exception:
            return {}

    # Keyed by full repo_id so plain/SC/SCT/vision/HQ siblings at the same bpw
    # never overwrite each other.
    table: dict[str, dict] = {}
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
            vb_v = qcfg_v.get("vision_bits") if qcfg_v.get("vision_bits") is not None else vb_fallback
            cr_v = (qcfg_v.get("calibration") or {}).get("rows") or q_v.get("cal_rows") or cal_rows
            cal_lbl = str(q_v.get("calibration") or "")
            sc_lite_v = bool(parsed.get("sc_lite") or cal_lbl == "self-sampled, trace only")
            sc_v = bool(parsed.get("sc") or cal_lbl == "self-sampled, measured") and not sc_lite_v
            mtp_v = parsed.get("mtp_bits") if parsed.get("mtp_bits") is not None else q_v.get("mtp_bits")
            ngram_v = parsed.get("ngram_bits") if parsed.get("ngram_bits") is not None else q_v.get("ngram_bits")
            hq_v = parsed.get("hq") if parsed.get("hq") is not None else q_v.get("hq")
            donor_v = q_v.get("donor_repo") or None
            drafter_v = q_v.get("drafter_repo") or prov_v.get("drafter_repo") or drafter_repo

            base_entry = {
                "repo": repo, "variant": v, "size_gb": size_gb, "codebook": cb_v,
                "head_bits": hb_v, "vision_bits": vb_v, "cal_rows": cr_v,
                "sc": sc_v, "sc_lite": sc_lite_v, "mtp_bits": mtp_v,
                "ngram_bits": ngram_v, "hq": hq_v,
                "donor_repo": donor_v, "drafter_repo": drafter_v,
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
                print(f"[backfill] {repo.split('/')[-1]} already has KL={float(existing):.6f}", flush=True)
                continue
            if evaled >= max_eval:
                print(f"[backfill] eval cap {max_eval} hit, leaving {repo.split('/')[-1]} for later",
                      flush=True)
                table[repo] = {**base_entry, "kl": None, "kl_method": None}
                continue

            bdir = scratch_dir / f"backfill-{repo.split('/')[-1]}"
            kl = None
            _kl_method = None
            _stats = None
            try:
                print(f"[backfill] {repo.split('/')[-1]} downloading quant ...", flush=True)
                snapshot_download(
                    repo, local_dir=str(bdir), token=hf_token,
                    allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model",
                                    "tokenizer*"],
                )
                print(f"[backfill] {repo.split('/')[-1]} measuring KL vs fp16 ...", flush=True)
                _stats, _kl_method = _kl_div_eval(
                    bdir, model_dir, rows=kl_rows,
                    trace_path=_trace if _trace.is_file() else None,
                    ref_state=active_ref,
                )
                kl = _stats["kld_median"] if _stats else None
            except Exception as e:
                print(f"[backfill] {repo.split('/')[-1]} eval failed: {type(e).__name__}: {e}", flush=True)
            finally:
                shutil.rmtree(bdir, ignore_errors=True)
            if kl is not None:
                evaled += 1
                try:
                    api.upload_file(
                        path_or_fileobj=json.dumps(
                            {"kl_div": kl, "kl_rows": kl_rows, "kl_method": _kl_method,
                             "kl_stats": _stats,
                             "metric": "KL(fp16||quant) median"}).encode(),
                        path_in_repo="bq_quality.json", repo_id=repo,
                    )
                    print(f"[backfill] {repo.split('/')[-1]} KL={kl:.6f} -> bq_quality.json", flush=True)
                except Exception as e:
                    print(f"[backfill] {repo.split('/')[-1]} quality upload failed: {e}", flush=True)
            table[repo] = {**base_entry, "kl": kl, "kl_method": _kl_method}
    finally:
        if own_ref_state and own_ref_state.get("stage"):
            shutil.rmtree(own_ref_state["stage"], ignore_errors=True)

    # Re-render every card so the Quants table shows KL for all siblings.
    try:
        model_config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    except Exception:
        model_config = {}
    default_rows_cal = int(cal_rows) if cal_rows else 250
    license_id = cards.fetch_license(model_id, hf_token or None)
    collection_url = cards.collection_url_for(owner=owner, base_name=model_name,
                                              token=hf_token)
    quant_rows = [{
        "variant": d["variant"], "head_bits": d.get("head_bits", head_bits),
        "cal_rows": int(d["cal_rows"]) if d.get("cal_rows") else default_rows_cal,
        "vision_bits": d.get("vision_bits"), "repo_id": d["repo"],
        "sc": bool(d.get("sc")), "sc_lite": bool(d.get("sc_lite")),
        "mtp_bits": d.get("mtp_bits"), "ngram_bits": d.get("ngram_bits"),
        "hq": d.get("hq"),
        "size_gb": d["size_gb"], "url": f"https://huggingface.co/{d['repo']}",
        "kl_div": d["kl"], "kl_method": d.get("kl_method"),
    } for d in sorted(table.values(), key=lambda x: (float(x["variant"]), x["repo"]))]
    for d in sorted(table.values(), key=lambda x: (float(x["variant"]), x["repo"])):
        try:
            card = cards.render_exl3_card(
                base_repo=model_id, repo_id=d["repo"], variant=d["variant"],
                head_bits=d.get("head_bits", head_bits),
                vision_bits=d.get("vision_bits"),
                cal_rows=int(d["cal_rows"]) if d.get("cal_rows") else default_rows_cal,
                size_gb=d["size_gb"],
                model_config=model_config, quant_rows=quant_rows,
                collection_url=collection_url, license_id=license_id,
                quantized_by=owner, codebook=d["codebook"],
                donor_repo=d.get("donor_repo"), drafter_repo=d.get("drafter_repo"),
                **{k: d.get(k) for k in ("sc", "sc_lite", "mtp_bits", "ngram_bits", "hq")
                   if d.get(k) is not None},
            )
            api.upload_file(path_or_fileobj=card.encode(),
                            path_in_repo="README.md", repo_id=d["repo"])
            svg = cards.build_kl_svg(quant_rows, d["repo"])
            if svg:
                api.upload_file(path_or_fileobj=svg.encode(), path_in_repo="kl.svg",
                                repo_id=d["repo"])
            print(f"[backfill] re-rendered card for {d['repo'].split('/')[-1]}", flush=True)
        except Exception as e:
            print(f"[backfill] {d['repo'].split('/')[-1]} card re-render failed: {e}", flush=True)


def _kl_only(repos, variants, *, model_dir, scratch, model_id, model_name, owner, hf_token,
             head_bits, cal_rows, codebook, kl_rows, drafter_repo=None) -> list[dict]:
    """KL for quants a conversion on a smaller card already published.

    That pod could not hold the fp16, so it converted with kl_eval off and the
    launcher rented this one, which can. Each quant is scored as the conversion
    pod would have scored it and gets the same bq_quality.json and quality block
    in blockquant.json. The cards are re-rendered with the number, so
    publish_quant's re-render after the job changes nothing, and the heads are
    pinned last, so the pin holds all of it.
    """
    import shutil
    from huggingface_hub import CommitOperationAdd, HfApi, snapshot_download

    api = HfApi(token=hf_token)
    outputs = []
    donor_repo = ""
    _trace = scratch / "sc-trace.json"
    try:
        from huggingface_hub import hf_hub_download
        _cache_repo = (_sc_cache_repo(owner, model_name)
                       if "_sc_cache_repo" in globals()
                       else f"{owner}/{model_name}-exl3-selfcal")
        _dl_trace = hf_hub_download(repo_id=_cache_repo, filename="trace.json",
                                    repo_type="dataset", token=hf_token or None)
        shutil.copyfile(_dl_trace, _trace)
    except Exception:
        pass

    kl_ref_state: dict = {}
    try:
        for repo, variant in zip(repos, variants):
            qdir = scratch / f"kl-{variant}bpw"
            rec = {"variant": variant, "hf_repo_id": repo, "hf_url": f"https://huggingface.co/{repo}"}
            try:
                print(f"[kl] {variant} downloading {repo} ...", flush=True)
                snapshot_download(repo, local_dir=str(qdir), token=hf_token,
                                  allow_patterns=["*.safetensors", "*.json", "*.txt", "*.model",
                                                  "tokenizer*"])
                prov_file = qdir / "blockquant.json"
                prov = json.loads(prov_file.read_text(encoding="utf-8")) if prov_file.exists() else None
                q = (prov or {}).get("quant") or {}
                qc = _written_quant_config(qdir)
                cal_label = str(q.get("calibration") or "")
                is_sc_lite = cal_label == "self-sampled, trace only"
                is_sc = cal_label == "self-sampled, measured"
                np_dict = {k: q[k] for k in ("mtp_bits", "ngram_bits", "hq")
                           if q.get(k) is not None}
                if is_sc_lite:
                    np_dict["sc_lite"] = True
                elif is_sc:
                    np_dict["sc"] = True
                else:
                    try:
                        try:
                            import cards as _cards
                        except ImportError:
                            from blockquant import cards as _cards
                        _parsed = _cards.parse_exl3_slug(repo.split("/")[-1], model_name)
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
                hb_val = qc.get("head_bits") if qc.get("head_bits") is not None else q.get("head_bits", head_bits)
                vb_val = qc.get("vision_bits") if qc.get("vision_bits") is not None else q.get("vision_bits")
                if np_dict.get("sc") or np_dict.get("sc_lite"):
                    if hb_val is not None:
                        np_dict["head_bits"] = hb_val
                    if vb_val is not None:
                        np_dict["vision_bits"] = vb_val
                if q.get("donor_repo") and not donor_repo:
                    donor_repo = q["donor_repo"]
                # What the conversion pod rendered its card from, read back off the repo.
                rec.update({
                    "_size_gb": _dir_size_gb(qdir),
                    "_head_bits": hb_val,
                    "_codebook": qc.get("codebook", q.get("codebook", codebook)),
                    "_cal_rows": (qc.get("calibration") or {}).get("rows", q.get("cal_rows", cal_rows)),
                    "_vision_bits": vb_val,
                    "_name_parts": np_dict,
                })
                print(f"[kl] {variant} measuring KL vs fp16 ...", flush=True)
                stats, kl_method = _kl_div_eval(
                    qdir, model_dir, rows=kl_rows,
                    trace_path=_trace if _trace.is_file() else None,
                    ref_state=kl_ref_state,
                )
                if stats is not None:
                    kl = stats["kld_median"]
                    rec.update(kl_div=kl, kl_stats=stats, kl_method=kl_method)
                    print(f"[kl] {variant} KL(fp16||quant) median {kl:.6f} "
                          f"mean {stats['kld']:.6f}", flush=True)
                    ops = [CommitOperationAdd(path_in_repo="bq_quality.json", path_or_fileobj=json.dumps(
                        {"kl_div": kl, "kl_rows": kl_rows, "kl_method": kl_method,
                         "kl_stats": stats, "metric": "KL(fp16||quant) median"}).encode())]
                    if prov is not None:
                        prov["quality"] = {"kl_median": kl, "method": kl_method,
                                           "file": "bq_quality.json"}
                        ops.append(CommitOperationAdd(path_in_repo="blockquant.json",
                                                      path_or_fileobj=json.dumps(prov, indent=2).encode()))
                    api.create_commit(repo_id=repo, repo_type="model", operations=ops,
                                      commit_message="Add the KL eval")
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
            _finalize_cards(outputs, model_id, model_name, owner, hf_token, head_bits,
                            cal_rows, codebook, model_dir, donor_repo=donor_repo,
                            drafter_repo=drafter_repo)
        except Exception:
            print("[card] WARN skipped:\n" + traceback.format_exc(), flush=True)
    _pin_heads(api, outputs)
    return outputs


def _finish(cfg: dict, outputs: list, drafter_repo, t0: float) -> int:
    """Report the result and arm the self-terminate backstop: how every successful job ends."""
    emit_result({
        "status": "complete",
        "outputs": outputs,
        "drafter_repo": drafter_repo,
        "total_time": time.time() - t0,
    })
    print("[done]", flush=True)

    # Self-terminate so we don't burn credit waiting for the local
    # poll loop to clean up. Skip on --keep-pod (forensics path).
    # Only fires on the success path; main's failure path leaves the pod
    # alive for rescue_upload.py / debugging.
    if not cfg.get("keep_pod"):
        pid = cfg.get("pod_id", "")
        key = cfg.get("runpod_api_key", "")
        if pid and key:
            # Arm a detached backstop and exit immediately. A live
            # controller sees this process finish, drains the log, fetches
            # bq-result.json, and terminates the pod itself, all well
            # before the backstop fires. The backstop only matters if the
            # controller has died, so it can't orphan the pod.
            try:
                grace = float(cfg.get("self_terminate_grace_seconds", 300))
            except (TypeError, ValueError):
                grace = 300.0
            if grace < 0:
                grace = 300.0
            _arm_self_terminate_backstop(pid, key, grace)
            print(f"[self-terminate] backstop armed ({grace:g}s)", flush=True)
        else:
            print("[self-terminate] skipped (missing pod_id or api_key)",
                  flush=True)
    else:
        print("[self-terminate] skipped (--keep-pod)", flush=True)
    return 0


def main() -> int:
    kl_ref_state: dict = {}
    try:
        cfg = json.loads(Path(CONFIG_PATH).read_text())
        # cfg holds the HF token + RunPod key -- shred it now that it's in memory
        # so it isn't sitting world-readable on disk for the pod's whole life.
        try:
            os.unlink(CONFIG_PATH)
        except OSError:
            pass
        model_id: str = cfg["model_id"]
        variants: list[str] = cfg["variants"]
        hf_token: str = cfg.get("hf_token", "")
        hf_org: str = cfg.get("hf_org", "")
        _hb = cfg.get("head_bits")
        # None means the request did not pin it, so exllamav3 picks its own
        # default. The cards read the real number back off the written config
        # rather than guessing, which is what _written_head_bits is for.
        head_bits: int | None = int(_hb) if _hb is not None else None
        vision_bits = cfg.get("vision_bits")
        # How many cards the launcher rented. convert's -d defaults to "0", so
        # without this an N-GPU pod quantizes on one card and bills for N.
        gpu_count: int = max(1, int(cfg.get("gpu_count", 1) or 1))
        # Repos that ship several formats keep each in its own directory. Only
        # that subtree is fetched: the one that prompted this had 433 GB across
        # BF16/FP8/GGUF/NVFP4 and we pulled all of it to quantize one.
        subfolder: str = (cfg.get("subfolder") or "").strip().strip("/")
        # Self-calibration. donor_repo is a quant OF THIS MODEL at >= the
        # bitrate being built -- sc_rfn_probe and sc_measure both fail on a
        # foreign one, in two different ways. The bot resolves it before the
        # job starts; nothing here goes looking.
        sc: bool = bool(cfg.get("sc", False))
        donor_repo: str = (cfg.get("donor_repo") or "").strip()
        # Trace-only self-calibration (SCT): the model's own sampled output is
        # the calibration set and nothing else runs. turboderp's advice for big
        # models is sc_trace plus -hq 2 instead of measuring the whole model.
        # sc_measure is about a third of an SC run, it is the stage that took
        # the first 27B pod down, and past VRAM it is the slow streaming path.
        # Still an SC job everywhere else -- donor, cache, timings.
        sc_lite: bool = sc and bool(cfg.get("sc_lite", False))
        # Pinned only. None leaves each to this exllamav3's default, and the
        # name says nothing about a setting nobody chose.
        mtp_bits = cfg.get("mtp_bits")
        ngram_bits = cfg.get("ngram_bits")
        hq = cfg.get("hq")
        if sc_lite and hq is None:
            hq = 2
        _pinned = {k: v for k, v in (("mtp_bits", mtp_bits), ("ngram_bits", ngram_bits),
                                     ("hq", hq)) if v}
        # One pair drives sc_trace and the conversion both, because convert
        # crops the calibration file to its own and refuses a smaller one.
        # What the published name carries, for anything that needs it before a
        # conversion exists. Once one does, _name_parts_for reads it back off
        # the written config instead -- see there.
        name_parts = ({("sc_lite" if sc_lite else "sc"): True, "head_bits": head_bits,
                       "vision_bits": vision_bits} if sc
                      else ({"vision_bits": vision_bits} if vision_bits else {})) | _pinned
        sc_cal_rows: int = int(cfg.get("cal_rows") or 250)
        sc_cal_cols: int = int(cfg.get("cal_cols") or 2048)
        # Calibration tunables: fewer rows trades quality for speed.
        # ExLlamaV3 defaults are 250 rows x 2048 cols when unset.
        cal_rows: int | None = cfg.get("cal_rows")
        cal_cols: int | None = cfg.get("cal_cols")
        # Trellis codebook. ExLlamaV3's own default is mcg; ours is mul1. The
        # converter rejects anything outside mcg/mul1/3inst, and the choice is
        # baked into the quant as a tensor, so the loader needs no config.
        codebook: str = (cfg.get("codebook") or "mul1").strip().lower()
        # Post-quant KL-divergence of the quant against the fp16, measured on
        # the pod where both still live. On by default (best-effort: skips if the
        # fp16 won't fit the GPU). kl_rows trades accuracy for pod time.
        # backfill_kl (re-eval existing siblings) is opt-in; off unless asked.
        kl_eval: bool = bool(cfg.get("kl_eval", True))
        kl_rows: int = int(cfg.get("kl_rows", 40))
        backfill_kl: bool = bool(cfg.get("backfill_kl", False))
        # Quants a conversion on a smaller card already published, one per
        # variant: this pod only measures their KL (see _kl_only).
        kl_only_repos: list[str] = [r for r in cfg.get("kl_only_repos") or [] if r]
        # Optional smoke-test prompt: run on each finished quant so the requester
        # sees a real reply. The fp16 is already gone by here; we load the quant.
        test_prompt: str = (cfg.get("test_prompt") or "").strip()
        # A drafter to quantize beside the model, e.g. a DFlash2 head.
        draft_model: str = (cfg.get("draft_model") or "").strip()
        # The bot's job id, so a published quant can be traced back to it.
        job_id = cfg.get("job_id") or None
        exllamav3_src = _exllamav3_source()

        t0 = time.time()

        import torch
        # Every card, not just device 0: a multi-GPU pod that came up with
        # fewer cards than were rented is worth seeing in the log rather than
        # discovering from the bill.
        _n = torch.cuda.device_count() if torch.cuda.is_available() else 0
        _cards = " | ".join(
            f"{torch.cuda.get_device_name(i)} "
            f"{torch.cuda.get_device_properties(i).total_memory / 1e9:.0f}GB"
            for i in range(_n)
        )
        print(f"[gpu] CUDA: {torch.cuda.is_available()} | {_n} device(s) | {_cards}",
              flush=True)
        if _n < gpu_count:
            print(f"[gpu] WARN rented {gpu_count} GPUs but torch sees {_n}", flush=True)

        from huggingface_hub import HfApi, snapshot_download

        # Everything on the LOCAL container disk (/quant): model, HF cache, work
        # dir, and outputs. RunPod's /workspace volume is network-backed (mfs) in
        # some data centers and throws IO errors under big-model load -- Xet
        # reconstruction failures on download and stalled layer reads during
        # convert. Local NVMe is reliable; the container is sized for all of it.
        quant_root = Path("/quant")
        quant_root.mkdir(parents=True, exist_ok=True)
        workspace = quant_root / "blockquant"        # model + HF cache (local now)
        workspace.mkdir(parents=True, exist_ok=True)
        model_dir = workspace / "model"

        hf_cache = workspace / ".hf-cache"
        hf_cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(hf_cache))
        os.environ.setdefault("HF_HUB_CACHE", str(hf_cache / "hub"))
        # Disable Xet. Its chunk-reconstruction step hits "IO Error (os error 5)"
        # on big repos written to the RunPod network volume; the plain HTTP path
        # (accelerated by hf_transfer below) is reliable.
        os.environ["HF_HUB_DISABLE_XET"] = "1"
        print(f"[disk] all on local container disk: model+cache -> {workspace} | "
              f"outputs+work -> {quant_root}", flush=True)

        if hf_token:
            os.environ["HF_TOKEN"] = hf_token

        # hf_transfer does parallel, Rust-backed chunked downloads, typically a
        # few times faster than the default single-stream path on big repos
        # (the 70GB+ weights are the longest part of startup). Only enable it if
        # the package actually imports, so a base image without it just falls
        # back to the normal downloader instead of erroring.
        try:
            import hf_transfer  # noqa: F401
            os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
            print("[download] hf_transfer enabled (parallel download)", flush=True)
        except Exception:
            os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

        # Download on a worker thread and emit a size heartbeat every 20s. The
        # download is otherwise silent for many minutes (the full weights are
        # tens of GB), and a silent stretch longer than the controller's stall
        # window gets the pod killed mid-download. Regular "[download] N GB"
        # lines keep the stall watchdog happy and give the dashboard real
        # download progress. Errors from the thread are re-raised on the main
        # thread so the normal failure path still runs.
        import threading
        from weights import repo_weights
        # The base model's commit, resolved once and downloaded at, so what was
        # quantized is a fixed revision and not whatever main was at the time.
        # A push to the base mid-download would otherwise mix two of them.
        base_revision = None
        if kl_only_repos:
            # The commit the quants were built from: main may have moved since.
            try:
                from huggingface_hub import hf_hub_download
                _bq = json.loads(Path(hf_hub_download(kl_only_repos[0], "blockquant.json",
                                                      token=hf_token or None)).read_text())
                base_revision = (_bq.get("base_model") or {}).get("revision") or base_revision
            except Exception as e:
                print(f"[kl] WARN no blockquant.json to pin the base from ({type(e).__name__}); "
                      f"using main", flush=True)
        # Only the files that make up the model (see weights.py), and their size
        # up front so the heartbeat can report a percent.
        _files = None
        try:
            _info, _files, _nbytes = repo_weights(model_id, hf_token, subfolder or "", base_revision)
            _total_gb = _nbytes / 1e9
            base_revision = base_revision or getattr(_info, "sha", None)
        except Exception as e:
            print(f"[download] WARN could not list the weights ({type(e).__name__}); "
                  f"fetching the whole repo", flush=True)
            _total_gb = 0.0
        if not _files:
            _files = [f"{subfolder}/*"] if subfolder else None
        _what = f"{model_id}/{subfolder}" if subfolder else model_id
        print(f"[download] {_what} ({_total_gb:.1f} GB) at {base_revision or 'main'} ...", flush=True)
        _dl_done = threading.Event()
        _dl_err: dict = {}

        def _do_download() -> None:
            try:
                snapshot_download(
                    repo_id=model_id,
                    revision=base_revision,
                    local_dir=str(model_dir),
                    token=hf_token or None,
                    allow_patterns=_files,
                )
            except Exception as exc:  # surfaced after join()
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
            else:
                print(f"[download] {gb:.1f} GB downloaded...", flush=True)
        _dl_thread.join()
        if "exc" in _dl_err:
            raise _dl_err["exc"]
        print("[download] complete", flush=True)

        # snapshot_download preserves repo paths, so a subfolder fetch lands at
        # model_dir/<subfolder>. Move the root here rather than threading the
        # subfolder through _sanitize_config, the converter, the KL eval and the
        # smoke test -- they all just want the directory the weights are in.
        if subfolder:
            model_dir = model_dir / subfolder
            if not (model_dir / "config.json").exists():
                raise FileNotFoundError(
                    f"no config.json under {subfolder}/ after download; "
                    f"got {sorted(p.name for p in model_dir.parent.iterdir())[:10]}"
                )
            print(f"[download] model root -> {model_dir}", flush=True)

        api = owner = model_name = None
        repo_ids = []
        if hf_token:
            api = HfApi(token=hf_token)
            model_name = model_id.split("/")[-1]
            # Resolve the user portion when no org was supplied -- HF rejects
            # bare slugs without a namespace.
            owner = hf_org or api.whoami()["name"]

        # Self-calibration artifacts a previous job already built, fetched
        # before the donor on purpose: a complete cache skips sc_trace and
        # sc_rfn_probe, and those are the only two stages that read the donor.
        # Downloading it anyway would be ~20 GB pulled for nothing on a 27B, on
        # exactly the repeat runs the cache exists to make cheap.
        sc_work = workspace / "selfcal"
        sc_cached = False
        if sc and api and owner:
            sc_cache_repo = _sc_cache_repo(owner, model_name)
            sc_cache_key = _sc_cache_key(model_id, base_revision or "",
                                         donor_repo, sc_cal_rows, sc_cal_cols)
            sc_cached = _sc_cache_restore(api, sc_cache_repo, sc_cache_key, sc_work,
                                          trace_only=sc_lite)

        # The self-calibration donor: a quant of this model that generates the
        # in-domain trace everything downstream is built on. Small next to the
        # fp16, and fetched here so a failure lands before any GPU time.
        donor_dir = workspace / "donor" if sc else None
        if sc and not sc_cached:
            if not donor_repo:
                raise ValueError("self-calibration needs a donor quant; none was given")
            print(f"[sc] donor {donor_repo} ...", flush=True)
            snapshot_download(repo_id=donor_repo, local_dir=str(donor_dir),
                              token=hf_token or None)
            print(f"[sc] donor ready ({_dir_size_gb(donor_dir):.1f} GB)", flush=True)
        elif sc:
            print("[sc] calibration restored from cache; donor not needed", flush=True)

        _sanitize_config(model_dir)
        _disable_missing_mtp(model_dir)
        _vision_preprocessor_config(model_dir)
        _ensure_fast_tokenizer(model_dir)

        if kl_only_repos:
            drafter_repo = cfg.get("drafter_repo") or None
            outputs = _kl_only(kl_only_repos, variants, model_dir=model_dir, scratch=quant_root,
                               model_id=model_id, model_name=model_name, owner=owner,
                               hf_token=hf_token, head_bits=head_bits, cal_rows=cal_rows,
                               codebook=codebook, kl_rows=kl_rows, drafter_repo=drafter_repo)
            return _finish(cfg, outputs, drafter_repo, t0)

        from exllamav3.conversion.convert_model import parser, main as exl_main, prepare


        def _name_parts_for(rec: dict) -> dict:
            """Name the artifact from what the converter wrote, not what we asked for.

            The request is an intent and can be vague -- head bits unset means
            "whatever exllamav3 picks", vision bits unset means "whatever the
            arch does", and 16 means "copy the tower", which is not a tower
            bitrate at all. The written quantization_config is the fact: it
            carries head_bits always and vision_bits only when the tower was
            quantized. Naming off the request published SC quants as -V16 for
            towers that were copied, and dropped the -V6 off ones that were.

            A plain quant still states nothing it did not choose, so it takes
            the suffix only when the requester pinned the tower themselves.
            """
            import cards
            pinned = dict(_pinned)
            # convert writes mtp_bits only when there was an MTP head to
            # quantize, so a pinned -mb on a model without one names nothing.
            pinned.pop("mtp_bits", None)
            if mtp_bits is not None and rec.get("_mtp_bits") is not None:
                pinned["mtp_bits"] = rec["_mtp_bits"]
            # Nothing records ngram_bits, so look for the tables themselves: on
            # a model without them -ngb is a no-op the name should not claim.
            if ngram_bits and not _model_has_tensor_substring(model_dir, "ngram"):
                pinned.pop("ngram_bits", None)
            if sc:
                return {("sc_lite" if sc_lite else "sc"): True,
                        "head_bits": rec.get("_head_bits", head_bits),
                        "vision_bits": rec.get("_vision_bits")} | pinned
            vb = cards.quantized_vision_bits(vision_bits)
            return ({"vision_bits": vb} if vb else {}) | pinned

        def _publish(variant, out_dir, work_dir, rec):
            # Own import, like _finalize_cards and _backfill_sibling_kl. main()
            # imports cards further down, which makes the name a local of main
            # -- so a nested function reading it gets an unassigned free
            # variable and NameErrors at the upload, after the whole quant is
            # built. quant.py cannot import it at module scope: in the repo it
            # is blockquant.cards, on the pod it is flat beside this file.
            import cards
            # Serial: upload one variant and free its disk before the next, so
            # peak = model + one output + one work dir + one kl-stage, not the
            # sum over all variants. rmtree only AFTER a confirmed upload -- on
            # failure the dirs stay for rescue_upload.py.
            rec["_size_gb"] = _dir_size_gb(out_dir)
            _qc = _written_quant_config(out_dir)
            rec["_head_bits"] = _qc.get("head_bits", head_bits)
            rec["_codebook"] = _qc.get("codebook", codebook)
            rec["_cal_rows"] = (_qc.get("calibration") or {}).get("rows", cal_rows)
            # Present only when the tower was quantized; that is the signal.
            rec["_vision_bits"] = _qc.get("vision_bits")
            rec["_mtp_bits"] = _qc.get("mtp_bits")
            # Settle the name here, where the conversion is on disk to read, so
            # the card pass and the manifest cannot derive a different one.
            rec["_name_parts"] = _name_parts_for(rec)
            if not hf_token:
                return
            # Build the name, never format it here: an SC quant under the
            # plain name would collide with the plain quant of the same
            # bitrate, which is the one thing the suffixes exist to stop.
            repo_id = cards.exl3_repo_id(owner, model_name, variant, **rec["_name_parts"])
            (out_dir / "blockquant.json").write_text(json.dumps(_provenance(
                repo_id=repo_id, variant=variant, rec=rec, name_parts=rec["_name_parts"],
                base_repo=model_id, base_revision=base_revision, subfolder=subfolder,
                codebook=codebook, cal_rows=cal_rows, cal_cols=cal_cols,
                donor_repo=donor_repo, exllamav3=exllamav3_src, job_id=job_id), indent=2),
                encoding="utf-8")
            _coerce_quant_config(out_dir, variant)
            print(f"[upload] {variant} -> {repo_id} ...", flush=True)
            api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True, private=False)
            commit = _upload_folder_hb(api, str(out_dir), repo_id, variant)
            rec["hf_repo_id"] = repo_id
            # The commit that holds these weights, not "main", which moves with
            # every card re-render and every later push to the repo.
            rec["hf_revision"] = getattr(commit, "oid", None)
            if rec["hf_revision"]:
                print(f"[upload] {variant} commit {rec['hf_revision']}", flush=True)
            else:
                print(f"[upload] {variant} WARN upload returned no commit id", flush=True)
            rec["hf_url"] = f"https://huggingface.co/{repo_id}"
            repo_ids.append(repo_id)
            # For the finished card in Discord.
            _gb = _dir_size_gb(out_dir)
            if _gb:
                print(f"[upload] {variant} size {_gb:.1f} GB", flush=True)
            # Echo the URL so the dashboard's HF_URL parser rule can populate
            # state["hf_url"].
            print(f"[upload] {variant} done -> {rec['hf_url']}", flush=True)
            shutil.rmtree(out_dir, ignore_errors=True)
            shutil.rmtree(work_dir, ignore_errors=True)

        outputs = []
        for variant in variants:
            bpw = float(variant)
            out_dir = quant_root / f"output-{bpw}bpw"
            work_dir = quant_root / f"work-{bpw}"
            if (out_dir / "config.json").exists():
                print(f"[skip] {variant} already quantized at {out_dir}", flush=True)
                rec = {"variant": variant, "path": str(out_dir)}
                try:
                    q = json.loads((out_dir / "bq_quality.json").read_text())
                    if q.get("kl_div") is not None:
                        rec["kl_div"] = float(q["kl_div"])
                        rec["kl_method"] = q.get("kl_method")
                except Exception:
                    pass
                _publish(variant, out_dir, work_dir, rec)
                outputs.append(rec)
                continue
            # Self-calibration runs before the conversion and hands it a
            # per-tensor recipe plus the model's own calibration rows. The
            # stages are shared across every bitrate in the job -- only
            # sc_optimize is per-bitrate -- so the expensive part (trace,
            # probe, measure) is paid once.
            sc_recipe = sc_cal = None
            sc_timings: dict = {}
            if sc:
                _sc_work = sc_work
                _cache_repo = sc_cache_repo if (api and owner) else None
                _cache_key = sc_cache_key if (api and owner) else None
                # Fires only for stages that actually ran, so a fully
                # restored run uploads nothing.
                _save = ((lambda _name: _sc_cache_save(api, _cache_repo, _cache_key, _sc_work))
                         if _cache_repo else None)
                sc_recipe, sc_cal = _run_sc_stages(
                    model_dir, donor_dir, work_root=_sc_work,
                    bpw=bpw, head_bits=head_bits, cal_rows=sc_cal_rows,
                    cal_cols=sc_cal_cols, timings=sc_timings,
                    on_built=_save, trace_only=sc_lite)

            print(f"[quantize] {variant} bpw ...", flush=True)
            _t_quant = time.time()
            old_argv = sys.argv
            argv = [
                "convert",
                "-i", str(model_dir),
                "-o", str(out_dir),
                "-w", str(work_dir),
                "-b", str(bpw),
                "--codebook", codebook,
                # No-op on exllamav3 >= 1.4 (parallel mode became the default and
                # the flag was kept as an accepted no-op), still meaningful on
                # 0.0.38. Passing it keeps this script correct on either, which
                # matters because the image can be rolled back under it.
                "--parallel_mode",
            ]
            # Vision tower. Omitted means exllamav3 decides: >=1.4.9 quantizes a
            # tower the arch declares validated to 6 bpw and copies the rest at
            # fp16, where <=1.4.2 copied every tower. Passing nothing therefore
            # tracks the image, and an explicit value is how a request pins it.
            if sc_recipe is not None:
                # -rcp replaces the budgeted allocation from --bits/--head_bits
                # (the recipe carries head_bits), and -cd replaces the bundled
                # corpus. cal_rows/cal_cols must match what sc_trace generated:
                # convert crops to its own and refuses a smaller file.
                argv += ["-rcp", str(sc_recipe), "-cd", str(sc_cal),
                         "--cal_rows", str(sc_cal_rows),
                         "--cal_cols", str(sc_cal_cols)]
            elif sc_cal is not None:
                # SCT: the trace is the calibration set and --bits allocates.
                argv += ["-cd", str(sc_cal), "--cal_rows", str(sc_cal_rows),
                         "--cal_cols", str(sc_cal_cols)]
            if gpu_count > 1:
                argv += ["-d", ",".join(str(i) for i in range(gpu_count))]
            if head_bits is not None:
                argv += ["--head_bits", str(int(head_bits))]
            if vision_bits is not None:
                argv += ["-vb", str(int(vision_bits))]
            # 1.6+ only, which the version gate guarantees. -mb takes the
            # half-integer mul1 rates, so it is not forced to an int.
            if mtp_bits is not None:
                argv += ["-mb", f"{float(mtp_bits):g}"]
            if ngram_bits:
                argv += ["-ngb", str(int(ngram_bits))]
            if hq:
                argv += ["-hq", str(int(hq))]
            # SC already set these to match its trace; a second pair would be
            # argparse's last-wins and could quietly disagree with the file.
            if not sc:
                if cal_rows is not None:
                    argv += ["--cal_rows", str(int(cal_rows))]
                if cal_cols is not None:
                    argv += ["--cal_cols", str(int(cal_cols))]
            sys.argv = argv
            try:
                args = parser.parse_args()
            finally:
                sys.argv = old_argv
            in_args, job_state, ok, err = prepare(args)
            if not ok:
                emit_result({"status": "failed", "error": f"prepare failed: {err}"})
                return 1
            # Stream layer-based quantize progress. The HONEST progress signal is
            # the layer index (0..num_hidden_layers): exllamav3's internal
            # curr/max counter resets per group and does NOT track overall
            # progress (it read 99% while only on layer 7 of 40). Tap stdout to
            # follow the highest "Quantized: ...layers.N" the converter prints,
            # and emit a parseable percent from layer/total.
            import re as _re
            import threading

            def _model_total_layers() -> int:
                try:
                    with open(model_dir / "config.json") as _f:
                        _cfg = json.load(_f)
                except Exception:
                    return 0

                for scope in (_cfg.get("text_config"), _cfg):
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

                return _find(_cfg) or 0

            _total_layers = _model_total_layers()
            _lstate = {"layer": 0}
            _layer_re = _re.compile(r"layers\.(\d+)")

            class _LayerTap:
                """Pass stdout through unchanged, but track the highest layer the
                converter reports so the monitor can read it."""
                def __init__(self, real):
                    self._real = real

                def write(self, s):
                    self._real.write(s)
                    if "Quantized" in s and "layers." in s:
                        for mm in _layer_re.finditer(s):
                            n = int(mm.group(1))
                            if n > _lstate["layer"]:
                                _lstate["layer"] = n

                def flush(self):
                    self._real.flush()

                def __getattr__(self, a):
                    return getattr(self._real, a)

            _q_done = threading.Event()

            def _quant_progress():
                last = -1
                t_first = None
                while not _q_done.wait(15):
                    n = _lstate["layer"]
                    if not _total_layers or n == 0:
                        # Measure/prep phase: no layer reported yet. Heartbeat so
                        # the embed leaves "Downloading" the moment conversion
                        # starts and the controller's tail always has a marker.
                        print(f"[progress] quantize {variant} 0% (preparing)", flush=True)
                        continue
                    if t_first is None:
                        t_first = time.time()
                    if n == last:
                        continue
                    pct = min(99, int(n / _total_layers * 100))
                    eta = ""
                    el = time.time() - t_first
                    if el > 0:
                        rem = (_total_layers - n) * (el / n)
                        eta = f" eta {int(rem // 60)}m" if rem >= 60 else f" eta {int(rem)}s"
                    print(f"[progress] quantize {variant} {pct}% (layer {n}/{_total_layers}){eta}", flush=True)
                    last = n

            _qt = threading.Thread(target=_quant_progress, daemon=True)
            _qt.start()
            _old_stdout = sys.stdout
            sys.stdout = _LayerTap(_old_stdout)
            try:
                exl_main(in_args, job_state)
            finally:
                sys.stdout = _old_stdout
                _q_done.set()
                _qt.join(timeout=2)
            _quant_secs = round(time.time() - _t_quant, 1)
            print(f"[quantize] {variant} complete ({_quant_secs / 60:.1f}m)", flush=True)
            rec = {"variant": variant, "path": str(out_dir)}
            # Shipped in the result so the cost estimate has something to fit.
            # A flat per-variant band cannot describe a job whose two longest
            # stages are bound by different things -- sc_trace on the GPU,
            # sc_measure on the CPU.
            if sc:
                rec["_sc_timings"] = dict(sc_timings)
                rec["_sc_cal"] = {"rows": sc_cal_rows, "cols": sc_cal_cols}
            rec["_quantize_secs"] = _quant_secs
            if kl_eval:
                print(f"[kl] {variant} measuring KL vs fp16 ...", flush=True)
                # Not `if sc`: a plain quant of a model whose trace is on
                # disk -- restored from the cache, or left by an SC variant in
                # the same job -- has to be scored on the same corpus, or the
                # two numbers sit in one table looking comparable when they are
                # measured against different distributions.
                _trace = sc_work / "trace.json"
                stats, kl_method = _kl_div_eval(
                    out_dir, model_dir, rows=kl_rows,
                    trace_path=_trace if _trace.is_file() else None,
                    ref_state=kl_ref_state)
                if stats is not None:
                    # The median is what the card quotes. The mean is kept
                    # because turboderp's charts plot it, but his own note is
                    # that it is dominated by tokens the reference is undecided
                    # on, so it is the worse of the two to lead with.
                    kl = stats["kld_median"]
                    rec["kl_div"] = kl
                    rec["kl_stats"] = stats
                    rec["kl_method"] = kl_method
                    print(f"[kl] {variant} KL(fp16||quant) median {kl:.6f} "
                          f"mean {stats['kld']:.6f}", flush=True)
                    # Persist next to the weights so a later card re-render
                    # (publish_quant) and retroactive backfill can read it back.
                    # The method goes with it: a number measured on held-out
                    # text and one measured on the calibration set are not the
                    # same metric and must not share a field unlabelled.
                    payload = json.dumps({"kl_div": kl, "kl_rows": kl_rows,
                                          "kl_method": kl_method,
                                          "kl_stats": stats,
                                          "metric": "KL(fp16||quant) median"})
                    try:
                        (out_dir / "bq_quality.json").write_text(payload, encoding="utf-8")
                    except Exception as e:
                        print(f"[kl] {variant} could not write bq_quality.json: {e}", flush=True)
                    # Written into out_dir BEFORE _publish uploads the folder,
                    # so it ships with the weights and needs no upload of its
                    # own. There used to be one here, guarded on
                    # rec["hf_repo_id"] -- which _publish does not set until
                    # after this block, so it never once ran, under a comment
                    # claiming KL was measured after the upload.
            if test_prompt:
                print(f"[sample] {variant} generating reply ...", flush=True)
                resp = _sample_generate(out_dir, test_prompt)
                if resp:
                    import base64
                    b64 = base64.b64encode(resp.encode("utf-8")).decode("ascii")
                    # Single-line base64 marker (the `b64` sentinel keeps the
                    # status line above from being mis-parsed) so newlines/quotes
                    # in the reply survive the log relay; the bot decodes + previews.
                    print(f"[sample] {variant} b64 {b64}", flush=True)
            _publish(variant, out_dir, work_dir, rec)
            outputs.append(rec)

        drafter_repo = None
        if draft_model and api and owner:
            drafter_repo = _quant_drafter(draft_model, base_model=model_id, api=api, owner=owner,
                                          hf_token=hf_token, quant_root=quant_root, parser=parser,
                                          prepare=prepare, exl_main=exl_main)

        if hf_token:
            # Re-render each card with the full cross-variant table now that every
            # bpw is known and push README.md to each repo (out_dirs are gone).
            try:
                _finalize_cards(outputs, model_id, model_name, owner, hf_token,
                                head_bits, cal_rows, codebook, model_dir,
                                name_parts=name_parts, donor_repo=donor_repo,
                                drafter_repo=drafter_repo)
            except Exception:
                # traceback is imported at module scope; a local re-import here
                # would make the name function-local and trip an
                # UnboundLocalError in the outer handler's traceback.print_exc().
                print("[card] WARN skipped:\n" + traceback.format_exc(), flush=True)

            try:
                import cards
                cards.ensure_collection(owner=owner, base_name=model_name,
                                        token=hf_token, item_repo_ids=repo_ids)
            except Exception as exc:
                print(f"[collection] WARN skipped ({type(exc).__name__}: {exc})", flush=True)
            # Retroactive KL for existing siblings, reusing the fp16 on disk.
            # Runs before _pin_heads so updated cards/charts are included in
            # the pinned commit SHAs.
            if backfill_kl:
                try:
                    _backfill_sibling_kl(
                        outputs=outputs, model_id=model_id, model_name=model_name,
                        owner=owner, hf_token=hf_token, head_bits=head_bits,
                        cal_rows=cal_rows, codebook=codebook, kl_rows=kl_rows,
                        model_dir=model_dir, scratch_dir=workspace,
                        sc_work=sc_work, ref_state=kl_ref_state,
                        donor_repo=donor_repo, drafter_repo=drafter_repo,
                    )
                except Exception:
                    print("[backfill] WARN skipped:\n" + traceback.format_exc(),
                          flush=True)

            _pin_heads(api, outputs)
            print("[upload] complete", flush=True)

        if kl_ref_state.get("stage"):
            shutil.rmtree(kl_ref_state["stage"], ignore_errors=True)
            kl_ref_state["stage"] = None
        return _finish(cfg, outputs, drafter_repo, t0)

    except Exception as e:
        traceback.print_exc()
        emit_result({"status": "failed", "error": f"{type(e).__name__}: {e}"})
        return 1
    finally:
        if kl_ref_state.get("stage"):
            shutil.rmtree(kl_ref_state["stage"], ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
