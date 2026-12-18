"""Source model directory sanitization before ExLlamaV3 conversion."""
from __future__ import annotations

import json
import struct
from pathlib import Path

_CLIP_MEAN_STD = ([0.48145466, 0.4578275, 0.40821073], [0.26862954, 0.26130258, 0.27577711])
_HALF_MEAN_STD = ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])

# Per-family vision preprocessor defaults, keyed by vision_config.model_type prefix.
# Pixel budgets are expressed as merged-token counts (pixels / (patch * merge)^2)
# so they scale across patch sizes: Qwen2-VL 3136/12845056 at 28,
# Qwen3-VL 65536/16777216 at 32, GLM-4V 12544/9633792 at 28.
_VL_PREP_FAMILIES = (
    ("qwen3_5", ("Qwen2VLImageProcessorFast", _HALF_MEAN_STD, 64, 16384)),
    ("qwen3_vl", ("Qwen2VLImageProcessorFast", _HALF_MEAN_STD, 64, 16384)),
    ("glm4v", ("Glm4vImageProcessor", _CLIP_MEAN_STD, 16, 12288)),
    ("qwen2", ("Qwen2VLImageProcessorFast", _CLIP_MEAN_STD, 4, 16384)),
)
_VL_PREP_FALLBACK = _VL_PREP_FAMILIES[-1][1]


def _vision_preprocessor_config(model_dir: Path) -> None:
    """Ensure a VL source dir carries the preprocessor_config.json exllamav3 requires."""
    prep = model_dir / "preprocessor_config.json"
    if prep.exists():
        return
    try:
        cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    except Exception:
        return
    vis = cfg.get("vision_config")
    if not isinstance(vis, dict):
        return

    own = _image_processor_block(model_dir)
    if own:
        prep.write_text(json.dumps(own, indent=2), encoding="utf-8")
        print(
            "[preprocess] wrote preprocessor_config.json from the model's own "
            "processor_config.json",
            flush=True,
        )
        return

    model_type = str(vis.get("model_type") or cfg.get("model_type") or "")
    proc_type, (mean, std), min_tok, max_tok = next(
        (v for k, v in _VL_PREP_FAMILIES if model_type.startswith(k)), _VL_PREP_FALLBACK
    )
    patch = int(vis.get("patch_size", 14))
    merge = int(vis.get("spatial_merge_size", 2))
    factor = patch * merge
    prep.write_text(
        json.dumps(
            {
                # Pixel counts, not edge lengths; exllamav3 reads them as min/max_pixels.
                "size": {
                    "shortest_edge": min_tok * factor**2,
                    "longest_edge": max_tok * factor**2,
                },
                "patch_size": patch,
                "temporal_patch_size": int(vis.get("temporal_patch_size", 2)),
                "merge_size": merge,
                "image_mean": mean,
                "image_std": std,
                "image_processor_type": proc_type,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"[preprocess] no preprocessor_config.json; derived one for {model_type or 'vl'} "
        f"(patch {patch}, merge {merge})",
        flush=True,
    )


def _image_processor_block(model_dir: Path) -> dict | None:
    """Extract the image_processor block from processor_config.json when complete."""
    try:
        blk = json.loads((model_dir / "processor_config.json").read_text(encoding="utf-8"))
    except Exception:
        return None
    blk = blk.get("image_processor")
    if not isinstance(blk, dict):
        return None
    need = (
        "size",
        "patch_size",
        "temporal_patch_size",
        "merge_size",
        "image_mean",
        "image_std",
        "image_processor_type",
    )
    if not all(k in blk for k in need):
        return None
    size = blk["size"]
    if not (isinstance(size, dict) and "shortest_edge" in size and "longest_edge" in size):
        return None
    return blk


def _ensure_fast_tokenizer(model_dir: Path) -> None:
    """Build tokenizer.json via transformers when a model ships only legacy vocab/merges."""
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
        except Exception as e:
            last = e
    print(f"[tokenizer] WARN could not build tokenizer.json: {last}", flush=True)


# Config fields exllamav3 reads as ints; merges sometimes emit integral floats.
_INT_CFG_FIELDS = {
    "original_max_position_embeddings",
    "max_position_embeddings",
    "head_dim",
    "hidden_size",
    "intermediate_size",
    "moe_intermediate_size",
    "shared_expert_intermediate_size",
    "num_hidden_layers",
    "num_attention_heads",
    "num_key_value_heads",
    "num_experts",
    "num_experts_per_tok",
    "num_local_experts",
    "sliding_window",
    "vocab_size",
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
}


def _sanitize_config(model_dir: Path) -> None:
    """Coerce allow-listed integer config fields that shipped as integral floats back to ints."""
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
    """True if any tensor key starts with prefix. Fails open on unreadable shards."""
    return _model_has_tensor(model_dir, lambda k: k.startswith(prefix))


def _model_has_tensor_substring(model_dir: Path, part: str) -> bool:
    return _model_has_tensor(model_dir, lambda k: part in k)


def _model_has_tensor(model_dir: Path, match) -> bool:
    idx = model_dir / "model.safetensors.index.json"
    if idx.exists():
        try:
            return any(match(k) for k in json.loads(idx.read_text(encoding="utf-8")).get("weight_map", {}))
        except Exception:
            return True
    files = list(model_dir.glob("*.safetensors"))
    if not files:
        from blockquant.runner.shard_stream import MANIFEST_FILENAME, manifest_has_tensor

        for parent in (model_dir.parent, model_dir.parent.parent):
            manifest_path = parent / MANIFEST_FILENAME
            if manifest_path.is_file():
                try:
                    return manifest_has_tensor(manifest_path, match)
                except Exception:
                    return True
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
    """Zero mtp_num_hidden_layers when config declares MTP but no mtp.* tensors exist."""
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


def sanitize_model_dir(model_dir: Path) -> None:
    """Run all model directory fixups before conversion or KL evaluation."""
    _sanitize_config(model_dir)
    _disable_missing_mtp(model_dir)
    _vision_preprocessor_config(model_dir)
    _ensure_fast_tokenizer(model_dir)
