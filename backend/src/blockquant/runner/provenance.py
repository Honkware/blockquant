"""Provenance metadata, quant config helpers, and published naming derivation."""
from __future__ import annotations

import importlib.metadata as md
import json
import time
from pathlib import Path
from typing import Any

from blockquant import cards
from blockquant.runner.sanitize import _model_has_tensor_substring


def _exllamav3_source(ref_file: Path = Path("/opt/blockquant/exllamav3_ref")) -> dict[str, str | None]:
    """Return installed exllamav3 version and source commit."""
    out: dict[str, str | None] = {"version": None, "commit": None}
    try:
        dist = md.distribution("exllamav3")
        out["version"] = dist.version
        du = json.loads(dist.read_text("direct_url.json") or "{}")
        out["commit"] = (du.get("vcs_info") or {}).get("commit_id")
    except Exception:
        pass
    # Wheel installs carry no vcs_info, so fall back to the ref baked into the image.
    if not out["commit"]:
        try:
            out["commit"] = Path(ref_file).read_text(encoding="utf-8").strip() or None
        except OSError:
            pass
    return out


def _provenance(
    *,
    repo_id: str,
    variant: str,
    rec: dict[str, Any],
    name_parts: dict[str, Any],
    base_repo: str,
    base_revision: str | None,
    subfolder: str,
    codebook: str,
    cal_rows: int | None,
    cal_cols: int | None,
    donor_repo: str,
    exllamav3: dict[str, Any],
    job_id: str | None,
) -> dict[str, Any]:
    """Build blockquant.json field by field with zero secrets from job config."""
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
            "calibration": (
                "self-sampled, trace only"
                if name_parts.get("sc_lite")
                else "self-sampled, measured"
                if sc
                else "exllamav3 bundled"
            ),
            "donor_repo": donor_repo if sc else None,
        },
        "base_model": {
            "repo_id": base_repo,
            "revision": base_revision,
            "subfolder": subfolder or None,
        },
        "exllamav3": exllamav3,
        "quality": (
            {
                "kl_median": rec["kl_div"],
                "method": rec.get("kl_method"),
                "file": "bq_quality.json",
            }
            if rec.get("kl_div") is not None
            else None
        ),
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def _written_quant_config(out_dir: Path | str) -> dict[str, Any]:
    """Read quantization_config written by the converter, or {} if unreadable."""
    try:
        cfg = json.loads((Path(out_dir) / "config.json").read_text(encoding="utf-8"))
        return cfg.get("quantization_config") or {}
    except Exception:
        return {}


def _coerce_quant_config(out_dir: Path | str, variant: str) -> None:
    """Write int bits and float bits_per_weight into output config.json before upload."""
    p = Path(out_dir) / "config.json"
    cfg = json.loads(p.read_text(encoding="utf-8"))
    qc = cfg.get("quantization_config", {})
    qc["bits"] = int(float(variant))
    qc["bits_per_weight"] = float(variant)
    cfg["quantization_config"] = qc
    p.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _name_parts_for(
    rec: dict[str, Any],
    *,
    sc: bool,
    sc_lite: bool,
    head_bits: int | None,
    vision_bits: int | None,
    pinned: dict[str, Any],
    mtp_bits: float | None,
    ngram_bits: int | None,
    model_dir: Path,
) -> dict[str, Any]:
    """Derive published repo name flags from the converter's written config."""
    out_pinned = dict(pinned)
    # Converter writes mtp_bits only when an MTP head was actually quantized.
    out_pinned.pop("mtp_bits", None)
    if mtp_bits is not None and rec.get("_mtp_bits") is not None:
        out_pinned["mtp_bits"] = rec["_mtp_bits"]
    # Strip ngram_bits when the base model carries no ngram tables.
    if ngram_bits and not _model_has_tensor_substring(model_dir, "ngram"):
        out_pinned.pop("ngram_bits", None)
    if sc:
        return {
            ("sc_lite" if sc_lite else "sc"): True,
            "head_bits": rec.get("_head_bits", head_bits),
            "vision_bits": rec.get("_vision_bits"),
        } | out_pinned
    vb = cards.quantized_vision_bits(vision_bits)
    return ({"vision_bits": vb} if vb else {}) | out_pinned
