#!/usr/bin/env python3
"""Finalize EXL3 cards and the collection for a model.

Run this once after the quants have been uploaded (one variant per pod in a
parallel run, or all variants in a single run). For the given base model it:

  1. Queries HuggingFace for which ``-exl3-{bpw}bpw`` repos exist and their
     real sizes.
  2. Renders each card from ``backend/templates/card_template.md`` with the
     full cross-linked Quants table.
  3. Coerces ``quantization_config.bits`` to int and pushes ``config.json``
     (when changed), ``README.md``, and ``kl.svg`` in one atomic commit.
  4. Creates or reuses the per-model collection and adds every repo to it.

This is model-agnostic and idempotent, so it doubles as a resync: re-run it
any time to bring every card's table back in sync.

Usage::

    python backend/scripts/publish_quant.py \\
        --base huihui-ai/Huihui-Qwen3.6-35B-A3B-Claude-4.7-Opus-abliterated \\
        --hf-org blockblockblock
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
except Exception:
    pass

from dotenv import load_dotenv

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "backend" / "src"))
from blockquant import cards  # noqa: E402  (after sys.path setup)

DEFAULT_VARIANTS = "3.0,4.0,4.5,5.0,6.0"


def _real_size_gb(api, repo_id: str) -> float | None:
    """Sum of every file in the repo, or None when the repo does not exist yet
    or is mid-upload (config.json not pushed). Treated as 'not published'."""
    try:
        info = api.model_info(repo_id, files_metadata=True)
        names = {s.rfilename for s in info.siblings}
        if "config.json" not in names:
            return None
        return sum((s.size or 0) for s in info.siblings) / 1e9
    except Exception:
        return None


def _load_base_config(base_repo: str, token: str) -> dict:
    """Fetch the base model's config.json for architecture facts."""
    try:
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(base_repo, "config.json", token=token or None)
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:
        return {}


def _repo_metadata(repo_id: str, token: str | None) -> tuple[dict, dict]:
    """Read (quantization_config, blockquant_prov) for a sibling quant repo."""
    qcfg: dict = {}
    prov: dict = {}
    try:
        from huggingface_hub import hf_hub_download

        p = hf_hub_download(repo_id, "config.json", token=token or None)
        qcfg = json.loads(pathlib.Path(p).read_text(encoding="utf-8")).get("quantization_config") or {}
    except Exception:
        pass
    try:
        from huggingface_hub import hf_hub_download

        bp = hf_hub_download(repo_id, "blockquant.json", token=token or None)
        prov = json.loads(pathlib.Path(bp).read_text(encoding="utf-8"))
    except Exception:
        pass
    return qcfg, prov


def _quant_rows(api, repos, cal_rows, head_bits, codebook, token: str | None = None) -> list[dict]:
    """Build the Quants-table rows from the sibling repos that exist on HF.

    Takes parsed repo records, not bpw strings: the repo id has to travel with
    the row rather than being rebuilt from the number, or a family holding two
    repos at one bpw (vision tower quantized or not) would point both rows at
    whichever name the old format string happened to produce.
    """
    tok = token if token is not None else (os.environ.get("HF_TOKEN") or None)
    rows = []
    for r in repos:
        v, repo_id = r["variant"], r["repo_id"]
        qcfg, prov = _repo_metadata(repo_id, tok)
        q = prov.get("quant") or {}
        kl = kl_method = None
        try:
            from huggingface_hub import hf_hub_download
            qp = hf_hub_download(repo_id, "bq_quality.json", token=tok)
            _q = json.loads(pathlib.Path(qp).read_text(encoding="utf-8"))
            kl = _q.get("kl_div")
            kl_method = _q.get("kl_method")
        except Exception:
            pass

        row_head_bits = r.get("head_bits")
        if row_head_bits is None:
            if qcfg.get("head_bits") is not None:
                row_head_bits = int(qcfg["head_bits"])
            elif q.get("head_bits") is not None:
                row_head_bits = int(q["head_bits"])
            else:
                row_head_bits = head_bits

        row_vision_bits = r.get("vision_bits")
        if row_vision_bits is None:
            row_vision_bits = (
                qcfg.get("vision_bits") if qcfg.get("vision_bits") is not None else q.get("vision_bits")
            )

        row_codebook = str(qcfg.get("codebook") or q.get("codebook") or codebook)
        row_cal_rows = (qcfg.get("calibration") or {}).get("rows") or q.get("cal_rows") or cal_rows

        rows.append({
            "variant": v,
            "head_bits": row_head_bits,
            "sc": r.get("sc", False),
            "vision_bits": row_vision_bits,
            "sc_lite": r.get("sc_lite", False),
            "mtp_bits": r.get("mtp_bits") if r.get("mtp_bits") is not None else q.get("mtp_bits"),
            "ngram_bits": r.get("ngram_bits") if r.get("ngram_bits") is not None else q.get("ngram_bits"),
            "hq": r.get("hq") if r.get("hq") is not None else q.get("hq"),
            "codebook": row_codebook,
            "donor_repo": q.get("donor_repo") or None,
            "drafter_repo": q.get("drafter_repo") or prov.get("drafter_repo") or None,
            "repo_id": repo_id,
            "cal_rows": int(row_cal_rows) if row_cal_rows else cal_rows,
            "kl_div": kl,
            "kl_method": kl_method,
            "size_gb": _real_size_gb(api, repo_id),
            "url": f"https://huggingface.co/{repo_id}",
        })
    return rows


def _coerced_config_bytes(repo_id: str, bpw: str, token: str | None) -> bytes | None:
    """Return updated config.json bytes if bits/bits_per_weight need coercion."""
    try:
        from huggingface_hub import hf_hub_download

        cfg_path = hf_hub_download(repo_id, "config.json", token=token or None)
        cfg = json.loads(pathlib.Path(cfg_path).read_text(encoding="utf-8"))
    except Exception:
        return None
    qc = cfg.get("quantization_config")
    if not isinstance(qc, dict):
        return None
    want_bits = int(float(bpw))
    want_bpw = float(bpw)
    if (
        type(qc.get("bits")) is int
        and qc.get("bits") == want_bits
        and type(qc.get("bits_per_weight")) is float
        and qc.get("bits_per_weight") == want_bpw
    ):
        return None
    qc["bits"] = want_bits
    qc["bits_per_weight"] = want_bpw
    cfg["quantization_config"] = qc
    return (json.dumps(cfg, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def _commit_card(api, repo_id: str, bpw: str, card_text: str, svg: str | None,
                 token: str | None) -> None:
    """Push config.json (if coerced), README.md, and kl.svg in one atomic commit."""
    from huggingface_hub import CommitOperationAdd

    ops = [CommitOperationAdd(path_in_repo="README.md", path_or_fileobj=card_text.encode("utf-8"))]
    cfg_bytes = _coerced_config_bytes(repo_id, bpw, token)
    if cfg_bytes is not None:
        ops.append(CommitOperationAdd(path_in_repo="config.json", path_or_fileobj=cfg_bytes))
    if svg:
        ops.append(CommitOperationAdd(path_in_repo="kl.svg", path_or_fileobj=svg.encode("utf-8")))
    api.create_commit(
        repo_id=repo_id,
        repo_type="model",
        operations=ops,
        commit_message="Update model card",
    )


def _discover_repos(api, base_name: str, hf_org: str) -> list[dict]:
    """Every quant we published for this base, by listing the org's repos.

    Returns the parsed slug rather than a bare bpw string, because a family can
    hold two repos at the same bpw (one with a quantized vision tower) and
    rebuilding the name from the number alone would collapse them onto one.
    Scoped to this org and this base so it never picks up another model.
    """
    found = []
    try:
        for m in api.list_models(author=hf_org, search=f"{base_name}-exl3", limit=1000):
            rid = getattr(m, "id", None) or getattr(m, "modelId", "") or ""
            owner, _, slug = rid.partition("/")
            if owner != hf_org:
                continue
            parsed = cards.parse_exl3_slug(slug, base_name)
            if parsed:
                found.append(dict(parsed, repo_id=rid))
    except Exception as e:
        print(f"[publish] discovery failed ({e}); falling back to --variants", flush=True)
        return []
    return sorted(found, key=lambda r: (float(r["variant"]), r["sc"], r["slug"]))


def main():
    ap = argparse.ArgumentParser(description="Finalize EXL3 cards + collection for a model.")
    ap.add_argument("--base", required=True,
                    help="Base model repo, e.g. huihui-ai/Huihui-Qwen3.6-35B-A3B-...-abliterated")
    ap.add_argument("--hf-org", default="",
                    help="Namespace the quants live under (default: the token owner).")
    ap.add_argument("--variants", default="",
                    help="Comma list of bpws to cross-link. Default: auto-discover "
                         "exactly the bpws we published for this model under --hf-org "
                         "(so it never includes variants we didn't make).")
    ap.add_argument("--collection", default="auto",
                    help="'auto' to create/reuse a per-model collection, a collection slug to "
                         "add to, or 'off' to skip collections.")
    ap.add_argument("--cal-rows", type=int, default=250,
                    help="Calibration rows fallback shown when a sibling has none recorded.")
    ap.add_argument("--head-bits", type=int, default=None,
                    help="Fallback only. Each repo's real head bits come from its own "
                         "config.json; this covers one that cannot be read.")
    ap.add_argument("--codebook", choices=["mcg", "mul1", "3inst"], default="mul1",
                    help="Fallback codebook shown when a sibling has none recorded.")
    ap.add_argument("--title", default=None,
                    help="Hand-curated card heading; auto-derived from the name when omitted.")
    args = ap.parse_args()

    load_dotenv(REPO_ROOT / ".env", override=False)
    token = os.environ.get("HF_TOKEN", "")
    if not token:
        print("ERROR: HF_TOKEN missing"); sys.exit(1)

    from huggingface_hub import HfApi
    api = HfApi(token=token)

    base_name = args.base.split("/")[-1]
    hf_org = args.hf_org or api.whoami().get("name", "")
    if not hf_org:
        print("ERROR: could not resolve HF org (pass --hf-org)"); sys.exit(1)

    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    if variants:
        repos = [{"variant": v, "sc": False, "head_bits": None, "vision_bits": None,
                  "slug": cards.exl3_repo_slug(base_name, v),
                  "repo_id": cards.exl3_repo_id(hf_org, base_name, v)}
                 for v in variants]
    else:
        repos = _discover_repos(api, base_name, hf_org)
        print(f"[publish] discovered on HF: "
              f"{', '.join(r['slug'] for r in repos) or 'none'}", flush=True)
    model_config = _load_base_config(args.base, token)
    license_id = cards.fetch_license(args.base, token)
    quant_rows = _quant_rows(api, repos, args.cal_rows, args.head_bits, args.codebook, token=token)

    if args.collection == "off":
        slug = ""
    elif args.collection == "auto":
        slug = cards.create_model_collection(owner=hf_org, base_name=base_name, token=token)
    else:
        slug = args.collection
    coll_url = cards.collection_url(slug) or f"https://huggingface.co/{hf_org}"

    published = [r for r in quant_rows if r["size_gb"] is not None]
    if not published:
        print("[publish] no uploaded variants found on HF for this model yet.")
        sys.exit(1)
    print(f"[publish] finalizing cards for: "
          f"{', '.join(r['repo_id'].split('/')[-1] for r in published)}", flush=True)

    for row in published:
        repo_id, v = row["repo_id"], row["variant"]
        rendered = cards.render_exl3_card(
            base_repo=args.base, repo_id=repo_id, variant=v,
            head_bits=row["head_bits"], vision_bits=row.get("vision_bits"),
            cal_rows=row["cal_rows"], size_gb=row["size_gb"],
            model_config=model_config, quant_rows=quant_rows,
            collection_url=coll_url, license_id=license_id,
            quantized_by=hf_org, codebook=row["codebook"], title_override=args.title,
            donor_repo=row.get("donor_repo"), drafter_repo=row.get("drafter_repo"),
            **{k: row.get(k) for k in ("sc", "sc_lite", "mtp_bits", "ngram_bits", "hq")
               if row.get(k) is not None},
        )
        svg = cards.build_kl_svg(quant_rows, repo_id)
        _commit_card(api, repo_id, v, rendered, svg, token)
        cards.add_to_collection(slug, repo_id, token)
        print(f"[publish] {v} bpw done -> https://huggingface.co/{repo_id}", flush=True)
    if slug:
        print(f"[publish] collection: {coll_url}", flush=True)


if __name__ == "__main__":
    main()
