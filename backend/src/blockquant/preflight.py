"""Unified Hugging Face model preflight, architecture checks, existing repo inspection, and donor lookup."""
from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from blockquant import cards, weights
from blockquant.models import validate_model_id

ARCH_SUPPORT_PATH = Path(__file__).resolve().parents[2] / "arch_support.json"

_DTYPE_BYTES = {
    "bfloat16": 2,
    "float16": 2,
    "fp16": 2,
    "bf16": 2,
    "float32": 4,
    "fp32": 4,
    "float8_e4m3fn": 1,
    "float8_e5m2": 1,
    "fp8": 1,
}
_DONOR_FLOOR_BPW = 6.0


def parse_model_ref(raw: str) -> tuple[str, str]:
    """Parse a Hugging Face model reference or URL into (model_id, revision)."""
    s = (raw or "").strip()
    if not s:
        raise ValueError("model_id is required")
    rev = ""
    if s.startswith(("http://", "https://")):
        parsed = urlparse(s)
        parts = [p for p in parsed.path.split("/") if p]
        if len(parts) < 2:
            raise ValueError(f"Invalid Hugging Face URL: {raw!r}")
        model_id = f"{parts[0]}/{parts[1]}"
        if len(parts) >= 4 and parts[2] in ("tree", "blob"):
            rev = parts[3]
    else:
        if "@" in s:
            s, rev = s.split("@", 1)
        model_id = s.strip().strip("/")
    model_id = validate_model_id(model_id)
    return model_id, rev.strip()


@lru_cache(maxsize=4)
def load_arch_support(path: Path | None = None) -> dict[str, Any]:
    target = Path(path) if path is not None else ARCH_SUPPORT_PATH
    raw = json.loads(target.read_text(encoding="utf-8"))
    return {
        "architectures": set(raw.get("architectures") or []),
        "default_vision_bits": dict(raw.get("default_vision_bits") or {}),
        "default_head_bits": int(raw.get("default_head_bits", 6)),
    }


def supported_archs() -> set[str]:
    return set(load_arch_support()["architectures"])


def auto_vision_bits(arch: str | None) -> int:
    if not arch:
        return 16
    return int(load_arch_support()["default_vision_bits"].get(arch, 16))


def default_head_bits() -> int:
    return int(load_arch_support()["default_head_bits"])


def token_can_write(info: dict[str, Any], target_org: str | None = None) -> tuple[bool, str | None]:
    """Verify a Hugging Face whoami payload grants repo.write for the target namespace."""
    token_info = (info.get("auth") or {}).get("accessToken") or {}
    role = token_info.get("role")
    if role == "read":
        return False, "HF token is read-only; write access is required to publish quants"
    if role == "fineGrained":
        fg = token_info.get("fineGrained") or {}
        global_perms = set(fg.get("global") or [])
        if "repo.write" in global_perms:
            return True, None
        target = (target_org or "").strip().lower()
        for entry in fg.get("scoped") or []:
            perms = set(entry.get("permissions") or [])
            if "repo.write" not in perms:
                continue
            entity = entry.get("entity")
            if not isinstance(entity, dict):
                return True, None
            etype = str(entity.get("type") or "").lower()
            ename = str(entity.get("name") or "").lower()
            if etype in ("org", "user"):
                if not target or ename == target:
                    return True, None
        return False, "Fine-grained HF token lacks repo.write permission for target namespace"
    return True, None


def model_facts(cfg: dict[str, Any]) -> dict[str, Any]:
    """Extract architecture, vision, MoE, vocab, and layer metadata across root and text_config."""
    scopes = [s for s in (cfg, cfg.get("text_config")) if isinstance(s, dict)]
    has_vision = any(
        bool(s.get("vision_config") or s.get("visual") or s.get("vision_tower"))
        for s in scopes
    )
    num_experts = None
    for s in scopes:
        for key in ("num_experts", "num_local_experts", "n_routed_experts", "moe_num_experts"):
            val = s.get(key)
            if isinstance(val, int) and val > 1:
                num_experts = val
                break
        if num_experts is not None:
            break
    is_moe = num_experts is not None or any(
        isinstance(s.get("num_experts_per_tok"), int) and s["num_experts_per_tok"] > 0
        for s in scopes
    )
    vocab_size = None
    for s in (cfg.get("text_config"), cfg):
        if isinstance(s, dict) and isinstance(s.get("vocab_size"), int) and s["vocab_size"] > 0:
            vocab_size = s["vocab_size"]
            break
    layers = None
    for s in (cfg.get("text_config"), cfg):
        if isinstance(s, dict):
            for key in ("num_hidden_layers", "num_layers", "n_layer", "n_layers"):
                val = s.get(key)
                if isinstance(val, int) and val > 0:
                    layers = val
                    break
        if layers is not None:
            break
    hidden_size = None
    for s in (cfg.get("text_config"), cfg):
        if isinstance(s, dict):
            for key in ("hidden_size", "d_model", "n_embd", "dim"):
                val = s.get(key)
                if isinstance(val, int) and val > 0:
                    hidden_size = val
                    break
        if hidden_size is not None:
            break
    return {
        "has_vision": has_vision,
        "is_moe": is_moe,
        "num_experts": num_experts,
        "vocab_size": vocab_size,
        "layers": layers,
        "hidden_size": hidden_size,
    }


_SUBFOLDER_DTYPE_PATTERNS: tuple[tuple[re.Pattern[str], int], ...] = (
    (re.compile(r"(?i)(?:^|[^a-z0-9])(fp32|float32)(?:$|[^a-z0-9])"), 4),
    (re.compile(r"(?i)(?:^|[^a-z0-9])(fp16|float16|bf16|bfloat16)(?:$|[^a-z0-9])"), 2),
    (re.compile(r"(?i)(?:^|[^a-z0-9])(fp8|float8)(?:$|[^a-z0-9])"), 1),
)
_BPW_SUFFIX_RE = re.compile(r"(?i)\s*bpw$")


def _infer_subfolder_dtype_bytes(subfolder: str) -> int | None:
    if not subfolder:
        return None
    for pat, nbytes in _SUBFOLDER_DTYPE_PATTERNS:
        if pat.search(subfolder):
            return nbytes
    return None


def estimate_params_b(
    cfg: dict[str, Any],
    size_gb: float,
    *,
    subfolder: str = "",
) -> float | None:
    """Estimate parameter count in billions from weight size and declared or inferred dtype."""
    if not size_gb or size_gb <= 0:
        return None
    dtype = None
    for s in (cfg.get("text_config"), cfg):
        if isinstance(s, dict):
            raw = s.get("torch_dtype") or s.get("dtype")
            if isinstance(raw, str) and raw.strip():
                dtype = raw.strip().lower()
                break
    if dtype is not None:
        nbytes = _DTYPE_BYTES.get(dtype)
        if not nbytes:
            return None
        return round(float(size_gb) / nbytes, 1)

    inferred = _infer_subfolder_dtype_bytes(subfolder)
    if inferred is not None:
        return round(float(size_gb) / inferred, 1)

    has_quant_cfg = bool(cfg.get("quantization_config")) or (
        isinstance(cfg.get("text_config"), dict) and bool(cfg["text_config"].get("quantization_config"))
    )
    if not has_quant_cfg:
        return round(float(size_gb) / 2.0, 1)
    return None


def default_codebook_for_model(is_moe: bool | None) -> str:
    return "mul1" if is_moe is False else "mcg"


def _list_models_compat(api, *, author: str, search: str, limit: int = 1000):
    try:
        return list(api.list_models(author=author, search=search, limit=limit))
    except TypeError:
        return list(api.list_models(author=author, limit=limit))


def list_existing_variants(
    owner: str,
    base_name: str,
    *,
    hf_token: str = "",
    api=None,
) -> list[dict[str, Any]]:
    if not owner or not base_name:
        return []
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi(token=hf_token or None)
    found = _list_models_compat(api, author=owner, search=f"{base_name}-exl3")
    items: list[dict[str, Any]] = []
    for m in found:
        repo_id = getattr(m, "id", None) or str(m)
        slug = repo_id.split("/")[-1]
        parsed = cards.parse_exl3_slug(slug, base_name)
        if not parsed:
            continue
        items.append(
            {
                "repo_id": repo_id,
                "url": f"https://huggingface.co/{repo_id}",
                "slug": slug,
                "variant": parsed["variant"],
                "sc": bool(parsed.get("sc")),
                "sc_lite": bool(parsed.get("sc_lite")),
                "head_bits": parsed.get("head_bits"),
                "vision_bits": parsed.get("vision_bits"),
                "mtp_bits": parsed.get("mtp_bits"),
                "ngram_bits": parsed.get("ngram_bits"),
                "hq": parsed.get("hq"),
            }
        )
    items.sort(key=lambda x: (float(x["variant"]), x["repo_id"]))
    return items


def find_donor_quant(
    base_name: str,
    min_bpw: float,
    *,
    hf_org: str = "",
    hf_token: str = "",
    api=None,
) -> str | None:
    """Find the highest-bitrate plain EXL3 donor quant >= min_bpw under hf_org."""
    if not hf_org or not base_name:
        return None
    variants = list_existing_variants(hf_org, base_name, hf_token=hf_token, api=api)
    best: tuple[float, str] | None = None
    for item in variants:
        if item["sc"] or item["sc_lite"]:
            continue
        bpw = float(item["variant"])
        if bpw >= float(min_bpw):
            if best is None or bpw > best[0]:
                best = (bpw, item["repo_id"])
    return best[1] if best is not None else None


def inspect_existing_repo(
    owner: str,
    repo_name: str,
    *,
    source_model: str = "",
    bpw: str = "",
    has_vision: bool = False,
    quant_options: dict[str, Any] | None = None,
    revision: str = "",
    hf_token: str = "",
    api=None,
    download_fn=None,
) -> dict[str, Any]:
    """Inspect an existing EXL3 Hugging Face repo for conflict or exact reuse."""
    repo_id = f"{owner}/{repo_name}" if owner else repo_name
    url = f"https://huggingface.co/{repo_id}"
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi(token=hf_token or None)
    if download_fn is None:
        from huggingface_hub import hf_hub_download

        download_fn = hf_hub_download

    try:
        api.model_info(repo_id, revision=revision or None)
    except Exception:
        return {
            "exists": False,
            "settings_match": False,
            "reason": None,
            "quant_config": None,
            "repo_id": repo_id,
            "url": url,
        }

    try:
        cfg_path = download_fn(repo_id=repo_id, filename="config.json", token=hf_token or None)
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    except Exception:
        return {
            "exists": True,
            "settings_match": False,
            "reason": "config_missing",
            "quant_config": None,
            "repo_id": repo_id,
            "url": url,
        }

    qc = cfg.get("quantization_config")
    if not isinstance(qc, dict):
        return {
            "exists": True,
            "settings_match": False,
            "reason": "config_missing",
            "quant_config": None,
            "repo_id": repo_id,
            "url": url,
        }

    if bpw:
        got_bpw = qc.get("bits_per_weight", qc.get("bits"))
        if got_bpw is None or abs(float(got_bpw) - float(bpw)) > 0.05:
            return {
                "exists": True,
                "settings_match": False,
                "reason": "bpw_mismatch",
                "quant_config": qc,
                "repo_id": repo_id,
                "url": url,
            }

    if source_model:
        try:
            rd_path = download_fn(repo_id=repo_id, filename="README.md", token=hf_token or None)
            readme = Path(rd_path).read_text(encoding="utf-8")
            m = re.search(r"^base_model:\s*(.+)$", readme, re.M)
            if m and m.group(1).strip().strip("\"'").lower() != source_model.strip().lower():
                return {
                    "exists": True,
                    "settings_match": False,
                    "reason": "source_model_mismatch",
                    "quant_config": qc,
                    "repo_id": repo_id,
                    "url": url,
                }
        except Exception:
            pass

    opts = quant_options or {}
    if has_vision and "vision_bits" not in qc and opts.get("vision_bits") not in (None, 16):
        return {
            "exists": True,
            "settings_match": False,
            "reason": "vision_tower_differs",
            "quant_config": qc,
            "repo_id": repo_id,
            "url": url,
        }

    for field_name in ("head_bits", "codebook", "vision_bits"):
        want = opts.get(field_name)
        if want is None:
            continue
        if field_name == "vision_bits" and want == 16 and "vision_bits" not in qc:
            continue
        got = qc.get(field_name)
        if got is not None and str(got).lower() != str(want).lower():
            return {
                "exists": True,
                "settings_match": False,
                "reason": f"{field_name}_mismatch",
                "quant_config": qc,
                "repo_id": repo_id,
                "url": url,
            }

    return {
        "exists": True,
        "settings_match": True,
        "reason": None,
        "quant_config": qc,
        "repo_id": repo_id,
        "url": url,
    }


def _discover_subfolders(
    model_id: str,
    *,
    revision: str,
    hf_token: str,
    api,
    download_fn,
    archs: set[str],
) -> list[dict[str, Any]]:
    try:
        info = api.model_info(model_id, revision=revision or None, files_metadata=False)
    except Exception:
        return []
    candidates: set[str] = set()
    for sib in getattr(info, "siblings", None) or []:
        rf = getattr(sib, "rfilename", "")
        if rf.endswith("/config.json") and rf.count("/") == 1:
            candidates.add(rf.split("/", 1)[0])
    out: list[dict[str, Any]] = []
    for sub in sorted(candidates):
        try:
            p = download_fn(
                repo_id=model_id,
                filename=f"{sub}/config.json",
                revision=revision or None,
                token=hf_token or None,
            )
            cfg = json.loads(Path(p).read_text(encoding="utf-8"))
        except Exception:
            continue
        arch = (cfg.get("architectures") or [None])[0]
        quantized = isinstance(cfg.get("quantization_config"), dict)
        out.append(
            {
                "subfolder": sub,
                "arch": arch,
                "arch_supported": bool(arch in archs) if arch else False,
                "quantized": quantized,
                "config": cfg,
            }
        )
    return out


def preflight_model(
    model_id: str,
    *,
    subfolder: str = "",
    revision: str = "",
    hf_token: str = "",
    hf_org: str = "",
    variants: list[str] | None = None,
    sc: bool = False,
    api=None,
    download_fn=None,
    weights_fn=None,
) -> dict[str, Any]:
    """Run unified Hugging Face preflight checks and return normalized model metadata."""
    clean_id, parsed_rev = parse_model_ref(model_id)
    rev = (revision or parsed_rev).strip()
    sub = (subfolder or "").strip().strip("/")

    if api is None:
        from huggingface_hub import HfApi

        api = HfApi(token=hf_token or None)
    if download_fn is None:
        from huggingface_hub import hf_hub_download

        download_fn = hf_hub_download
    if weights_fn is None:
        weights_fn = weights.repo_weights

    from huggingface_hub.utils import EntryNotFoundError, GatedRepoError, RepositoryNotFoundError

    can_write = False
    username: str | None = None
    token_err: str | None = None
    if hf_token:
        try:
            who = api.whoami()
            username = who.get("name")
            target_ns = hf_org or username
            can_write, token_err = token_can_write(who, target_org=target_ns)
        except Exception as exc:
            token_err = f"HF token check failed: {exc}"

    owner = (hf_org or username or "").strip()
    archs = supported_archs()
    base_result: dict[str, Any] = {
        "model_id": clean_id,
        "revision": rev,
        "subfolder": sub,
        "exists": False,
        "gated": False,
        "access_denied": False,
        "can_write": can_write,
        "username": username,
        "arch": None,
        "arch_supported": None,
        "size_gb": 0.0,
        "params_b": None,
        "is_moe": False,
        "num_experts": None,
        "has_vision": False,
        "default_vision_bits": None,
        "default_head_bits": default_head_bits(),
        "default_codebook": "mcg",
        "vocab_size": None,
        "subfolders": [],
        "existing_variants": [],
        "donor_repo": None,
        "error": token_err,
    }

    cfg: dict[str, Any] | None = None
    cfg_filename = f"{sub}/config.json" if sub else "config.json"
    try:
        cfg_path = download_fn(
            repo_id=clean_id,
            filename=cfg_filename,
            revision=rev or None,
            token=hf_token or None,
        )
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        base_result["exists"] = True
    except GatedRepoError as exc:
        base_result.update(exists=True, gated=True, access_denied=True, error=f"Gated repository: {exc}")
        return base_result
    except RepositoryNotFoundError as exc:
        base_result.update(exists=False, error=f"Repository not found: {exc}")
        return base_result
    except EntryNotFoundError:
        base_result["exists"] = True
        if not sub:
            subs = _discover_subfolders(
                clean_id,
                revision=rev,
                hf_token=hf_token,
                api=api,
                download_fn=download_fn,
                archs=archs,
            )
            base_result["subfolders"] = [
                {k: v for k, v in item.items() if k != "config"} for item in subs
            ]
            eligible = [s for s in subs if s["arch_supported"] and not s["quantized"]]
            if len(eligible) == 1:
                sub = eligible[0]["subfolder"]
                cfg = eligible[0]["config"]
                base_result["subfolder"] = sub
            else:
                names = ", ".join(s["subfolder"] for s in subs) or "none"
                base_result["arch_supported"] = False
                base_result["error"] = f"No root config.json; choose a subfolder ({names})"
                return base_result
        else:
            base_result["arch_supported"] = False
            base_result["error"] = f"No config.json found under subfolder {sub!r}"
            return base_result
    except Exception as exc:
        base_result["error"] = f"Failed to read {cfg_filename}: {exc}"
        return base_result

    assert cfg is not None
    arch = (cfg.get("architectures") or [None])[0]
    facts = model_facts(cfg)

    size_gb = 0.0
    try:
        info, _paths, nbytes = weights_fn(clean_id, hf_token, sub, rev or None)
        size_gb = round(float(nbytes) / 1e9, 2)
        if not rev and getattr(info, "sha", None):
            rev = str(info.sha)
    except Exception:
        size_gb = 0.0

    params_b = estimate_params_b(cfg, size_gb, subfolder=sub)
    has_vision = facts["has_vision"]
    base_name = clean_id.split("/")[-1]

    existing_variants: list[dict[str, Any]] = []
    donor_repo: str | None = None
    if owner:
        try:
            existing_variants = list_existing_variants(owner, base_name, hf_token=hf_token, api=api)
        except Exception:
            existing_variants = []
        parsed_variants: list[float] = []
        if variants:
            from blockquant.planner import BPW_PRESETS

            expanded: list[str] = []
            for item in variants:
                for part in str(item).split(","):
                    tok = part.strip()
                    if not tok:
                        continue
                    preset = BPW_PRESETS.get(tok.lower())
                    if preset:
                        expanded.extend(preset)
                    else:
                        expanded.append(tok)
            for v in expanded:
                cleaned = _BPW_SUFFIX_RE.sub("", v).strip()
                if not cleaned:
                    continue
                try:
                    val = float(cleaned)
                except ValueError:
                    continue
                if math.isfinite(val):
                    parsed_variants.append(val)
        max_bpw = max(parsed_variants, default=_DONOR_FLOOR_BPW)
        min_donor = max(_DONOR_FLOOR_BPW, max_bpw)
        best_donor: tuple[float, str] | None = None
        for item in existing_variants:
            if item["sc"] or item["sc_lite"]:
                continue
            bpw = float(item["variant"])
            if bpw >= min_donor and (best_donor is None or bpw > best_donor[0]):
                best_donor = (bpw, item["repo_id"])
        donor_repo = best_donor[1] if best_donor is not None else None

    base_result.update(
        revision=rev,
        subfolder=sub,
        arch=arch,
        arch_supported=bool(arch in archs) if arch else False,
        size_gb=size_gb,
        params_b=params_b,
        is_moe=facts["is_moe"],
        num_experts=facts["num_experts"],
        has_vision=has_vision,
        default_vision_bits=auto_vision_bits(arch) if has_vision else None,
        default_codebook=default_codebook_for_model(facts["is_moe"]),
        vocab_size=facts["vocab_size"],
        layers=facts["layers"],
        hidden_size=facts["hidden_size"],
        existing_variants=existing_variants,
        donor_repo=donor_repo,
    )
    return base_result


DEFAULT_CATBENCH_MAX_GB = 64.0
CATBENCH_VRAM_HEADROOM_GB = 8.0
WEIGHT_EXT = (".safetensors", ".bin", ".pt", ".pth", ".gguf")


def _hf_api(hf_token: str = "", api: Any | None = None):
    if api is not None:
        return api
    from huggingface_hub import HfApi

    return HfApi(token=hf_token or None)


def _hf_download_fn(download_fn: Any | None = None):
    if download_fn is not None:
        return download_fn
    from huggingface_hub import hf_hub_download

    return hf_hub_download


def catbench_weightless(
    model_id: str,
    hf_token: str = "",
    revision: str = "",
    *,
    api: Any | None = None,
) -> bool:
    """Return True when the target branch has no recognized weight files."""
    client = _hf_api(hf_token, api)
    try:
        info = client.model_info(model_id, revision=revision or None)
    except Exception:
        return False
    return not any(
        str(getattr(s, "rfilename", "")).lower().endswith(WEIGHT_EXT)
        for s in (getattr(info, "siblings", None) or [])
    )


def catbench_branches(
    model_id: str,
    hf_token: str = "",
    *,
    api: Any | None = None,
) -> list[str]:
    """Return non-main branch names for helpful error messages on weightless repos."""
    client = _hf_api(hf_token, api)
    try:
        refs = client.list_repo_refs(model_id)
        return sorted(b.name for b in (getattr(refs, "branches", None) or []) if b.name != "main")
    except Exception:
        return []


def catbench_repo_format(
    model_id: str,
    hf_token: str = "",
    revision: str = "",
    *,
    api: Any | None = None,
    download_fn: Any | None = None,
) -> str:
    """Detect weight format from config.json and repo files: 'exl3', 'gguf', other quant, or '' for bf16."""
    client = _hf_api(hf_token, api)
    dl = _hf_download_fn(download_fn)
    names: list[str] = []
    try:
        info = client.model_info(model_id, revision=revision or None)
        names = [str(s.rfilename) for s in (getattr(info, "siblings", None) or [])]
    except Exception:
        pass

    cfg: dict[str, Any] = {}
    try:
        cfg_path = dl(model_id, "config.json", token=hf_token or None, revision=revision or None)
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    except Exception:
        cfg = {}

    method = str((cfg.get("quantization_config") or {}).get("quant_method", "")).lower()
    if method:
        return method
    if "quantization_config.json" in names:
        return "exl3"
    if any(n.lower().endswith(".gguf") for n in names) and not any(
        n.lower().endswith(".safetensors") for n in names
    ):
        return "gguf"
    return ""


def _catbench_resolve_arch(
    model_id: str,
    hf_token: str = "",
    revision: str = "",
    *,
    download_fn: Any | None = None,
) -> tuple[str | None, bool, bool]:
    dl = _hf_download_fn(download_fn)
    try:
        cfg_path = dl(model_id, "config.json", token=hf_token or None, revision=revision or None)
        cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    except Exception:
        return None, False, False
    arch = (cfg.get("architectures") or [None])[0]
    if not arch:
        return None, False, False
    return str(arch), str(arch) in supported_archs(), True


def catbench_format_check(
    model_id: str,
    hf_token: str = "",
    revision: str = "",
    *,
    api: Any | None = None,
    download_fn: Any | None = None,
) -> dict[str, Any]:
    """Gate weight presence, format compatibility, and EXL3 arch support before provisioning."""
    if catbench_weightless(model_id, hf_token, revision, api=api):
        revs = [r for r in catbench_branches(model_id, hf_token, api=api) if r != revision]
        where = (
            " Try one of its other branches: " + ", ".join(f"`{r}`" for r in revs[:8]) + "."
            if revs
            else ""
        )
        which = f"branch `{revision}`" if revision else "its default branch"
        return {
            "ok": False,
            "format": "",
            "error": f"`{model_id}` has no weight files on {which}.{where}",
        }

    fmt = catbench_repo_format(model_id, hf_token, revision, api=api, download_fn=download_fn)
    if fmt and fmt != "exl3":
        return {
            "ok": False,
            "format": fmt,
            "error": (
                f"`{model_id}` holds {fmt.upper()} weights. CatBench loads fp16/bf16 "
                f"safetensors or an EXL3 quant; nothing on the runtime reads {fmt.upper()}."
            ),
        }
    if fmt == "exl3":
        arch, supported, ok = _catbench_resolve_arch(
            model_id, hf_token, revision, download_fn=download_fn,
        )
        if ok and not supported:
            return {
                "ok": False,
                "format": fmt,
                "error": (
                    f"`{model_id}` is an EXL3 quant of `{arch}`, an architecture "
                    "exllamav3 does not support. Only exllamav3 can read EXL3, so "
                    "there is nothing here that can load it."
                ),
            }
    return {"ok": True, "format": fmt, "error": None}


def catbench_download_gb(
    model_id: str,
    hf_token: str = "",
    revision: str = "",
    *,
    api: Any | None = None,
    weights_fn: Any | None = None,
) -> float | None:
    """Measure download size in GB for the target model branch."""
    if weights_fn is not None:
        try:
            res = weights_fn(model_id, hf_token, revision)
            if isinstance(res, tuple) and len(res) >= 3:
                nbytes = float(res[2])
                return nbytes / 1e9 if nbytes > 0 else None
            if isinstance(res, (int, float)):
                return float(res) if float(res) > 0 else None
        except Exception:
            return None
        return None

    client = _hf_api(hf_token, api)
    try:
        info = client.model_info(model_id, revision=revision or None, files_metadata=True)
        gb = sum((getattr(s, "size", None) or 0) for s in (getattr(info, "siblings", None) or [])) / 1e9
    except Exception:
        return None
    return gb if gb > 0 else None


def catbench_size_check(
    model_id: str,
    hf_token: str = "",
    max_gb: float = DEFAULT_CATBENCH_MAX_GB,
    revision: str = "",
    *,
    api: Any | None = None,
    weights_fn: Any | None = None,
) -> dict[str, Any]:
    """Verify the target model fits inside the single-GPU CatBench size cap."""
    gb = catbench_download_gb(model_id, hf_token, revision, api=api, weights_fn=weights_fn)
    if gb is None:
        return {
            "ok": False,
            "gb": None,
            "error": (
                f"could not read the size of `{model_id}` from HuggingFace "
                "(gated, missing, or no safetensors)"
            ),
        }
    if gb > max_gb:
        return {
            "ok": False,
            "gb": round(gb, 1),
            "error": (
                f"`{model_id}` is ~{gb:.0f} GB. CatBench runs on a single H100, "
                f"so the limit is {max_gb:.0f} GB of weights (~{max_gb / 2:.0f}B "
                "params at bf16). Too big to bench."
            ),
        }
    return {"ok": True, "gb": round(gb, 1), "error": None}


def preflight_catbench(
    model_id: str,
    *,
    revision: str = "",
    hf_token: str = "",
    max_gb: float = DEFAULT_CATBENCH_MAX_GB,
    api: Any | None = None,
    download_fn: Any | None = None,
    weights_fn: Any | None = None,
) -> dict[str, Any]:
    """Run format and size preflight gates for a CatBench target."""
    clean_id, parsed_rev = parse_model_ref(model_id)
    rev = (revision or "").strip() or parsed_rev

    fmt = catbench_format_check(clean_id, hf_token, rev, api=api, download_fn=download_fn)
    if not fmt["ok"]:
        return {
            "ok": False,
            "model_id": clean_id,
            "revision": rev,
            "gb": None,
            "format": fmt.get("format") or "bf16",
            "error": fmt.get("error"),
        }

    sized = catbench_size_check(clean_id, hf_token, max_gb, rev, api=api, weights_fn=weights_fn)
    return {
        "ok": bool(sized["ok"]),
        "model_id": clean_id,
        "revision": rev,
        "gb": sized.get("gb"),
        "format": fmt.get("format") or "bf16",
        "error": sized.get("error"),
    }

