#!/usr/bin/env python3
"""CLI wrapper delegating CatBench persistence to blockquant.catbench_store."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[attr-defined]
    except (AttributeError, ValueError):
        pass

_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from blockquant.catbench_store import (  # noqa: E402,F401
    JPEG_QUALITY,
    MAX_EDGE_PX,
    MAX_SOURCE_BYTES,
    bench_name,
    build_entry,
    check_payload,
    load_manifest,
    model_key,
    norm_key,
    persist_catbench_result,
    persist_run,
    pick_key,
    push,
    remote_manifest,
    to_jpeg,
    write_mirror,
)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Persist one CatBench run")
    ap.add_argument("--payload", required=True, help="JSON describing the run")
    ap.add_argument("--mirror", default="data/catbench", help="Local mirror directory")
    ap.add_argument("--repo", default="", help="HF dataset repo id; empty = mirror only")
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Write the mirror and print the commit, upload nothing",
    )
    ap.add_argument("--hf-token", default=os.environ.get("HF_TOKEN", ""))
    args = ap.parse_args(argv)

    payload = json.loads(Path(args.payload).read_text(encoding="utf-8"))
    receipt = persist_run(
        payload,
        mirror_dir=args.mirror,
        repo=args.repo,
        hf_token=args.hf_token,
        dry_run=args.dry_run,
        remote_manifest_fn=remote_manifest,
        push_fn=push,
    )
    print(json.dumps(receipt))
    return 0 if receipt.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
