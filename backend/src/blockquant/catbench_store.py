"""Persist CatBench runs to a local mirror and optional Hugging Face dataset.

Layout matches the dataset README and upstream CatBench manifest shape:
    manifest.json                 index of every entry
    assets/<key>-svg.jpg          the SVG, rasterized
    assets/<key>-python.jpg       what the matplotlib script drew
    assets/<key>.svg              raw SVG emitted by the model
    assets/<key>.py               raw Python script emitted by the model
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Line art and flat fills compress cleanly at 90; cap edge size to bound dataset growth.
JPEG_QUALITY = 90
MAX_EDGE_PX = 1280
MAX_SOURCE_BYTES = 256 * 1024


_SAFE_KEY_RE = re.compile(r"^[a-z0-9][a-z0-9.-]*$")


def norm_key(stem: str) -> str:
    """Normalize a model stem into a path-safe manifest key."""
    raw = str(stem or "")
    if "\x00" in raw or "/" in raw or "\\" in raw or ".." in raw:
        raise ValueError(f"unsafe catbench key: {raw!r}")
    trimmed = raw.strip()
    if not trimmed or trimmed.startswith("."):
        raise ValueError(f"invalid catbench key: {raw!r}")
    key = re.sub(r"[_\s]+", "-", trimmed.lower())
    key = re.sub(r"[^a-z0-9.-]+", "-", key)
    key = re.sub(r"-{2,}", "-", key).strip("-.")
    if not key or ".." in key or not _SAFE_KEY_RE.match(key):
        raise ValueError(f"invalid catbench key: {raw!r}")
    return key


def model_key(model_id: str) -> str:
    return norm_key(str(model_id).split("/")[-1])


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def bench_name(model_id: str, revision: str = "") -> str:
    """Display name for a benched model, including revision when pinned."""
    stem = str(model_id).split("/")[-1]
    return f"{stem}-{revision}" if revision else stem


def pick_key(model_id: str, models: dict[str, Any], display_name: str = "") -> str:
    """Choose a collision-free manifest key for model_id."""
    base = norm_key(display_name) if display_name else model_key(model_id)
    if models.get(base, {}).get("model_id", model_id) == model_id:
        return base
    owner = norm_key(str(model_id).split("/")[0]) if "/" in model_id else "x"
    key = f"{owner}--{base}"
    n = 2
    while models.get(key, {}).get("model_id", model_id) != model_id:
        key = f"{owner}--{base}-{n}"
        n += 1
    return key


def to_jpeg(png_path: Path, out_path: Path) -> int:
    """Flatten a PNG onto white and write a JPEG. Returns bytes written."""
    from PIL import Image

    try:
        with Image.open(png_path) as im:
            if im.mode in ("RGBA", "LA", "P"):
                im = im.convert("RGBA")
                flat = Image.new("RGB", im.size, "white")
                flat.paste(im, mask=im.split()[-1])
                im = flat
            else:
                im = im.convert("RGB")
            long_edge = max(im.size)
            if long_edge > MAX_EDGE_PX:
                scale = MAX_EDGE_PX / long_edge
                im = im.resize(
                    (max(1, int(im.width * scale)), max(1, int(im.height * scale))),
                    Image.LANCZOS,
                )
            out_path.parent.mkdir(parents=True, exist_ok=True)
            im.save(out_path, "JPEG", quality=JPEG_QUALITY, optimize=True, progressive=True)
    except Image.DecompressionBombError as exc:
        raise ValueError(f"image exceeds decompression limit: {exc}") from exc
    return out_path.stat().st_size


def check_payload(p: dict[str, Any]) -> str:
    """Return a validation error string when payload is not storable, else empty string."""
    if not str(p.get("model_id", "")).strip():
        return "no model_id"
    for field in ("svg_source", "python_source"):
        if not str(p.get(field) or "").strip():
            return f"no {field}"
    for field in ("svg_png", "python_png"):
        path = p.get(field)
        if not path or not Path(path).is_file() or not Path(path).stat().st_size:
            return f"no {field}"
    return ""


def load_manifest(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"models": {}}
    if not isinstance(data.get("models"), dict):
        data["models"] = {}
    return data


def remote_manifest(repo: str, token: str) -> dict[str, Any] | None:
    """Fetch the dataset's current manifest, or None if it does not exist yet."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError

    try:
        path = hf_hub_download(
            repo,
            "manifest.json",
            repo_type="dataset",
            token=token or None,
            force_download=True,
        )
    except EntryNotFoundError:
        return None
    except Exception as e:
        raise RuntimeError(f"could not read {repo}/manifest.json: {e}") from e
    return load_manifest(Path(path))


def build_entry(p: dict[str, Any], key: str, prev: dict[str, Any]) -> dict[str, Any]:
    """Build one manifest entry matching upstream field names plus BlockQuant provenance."""
    model_id = p["model_id"]
    return {
        "display_name": p.get("display_name") or bench_name(model_id, p.get("revision", "")),
        "svg": f"assets/{key}-svg.jpg",
        "python_render": f"assets/{key}-python.jpg",
        "svg_source": f"assets/{key}.svg",
        "python_source": f"assets/{key}.py",
        "_first_seen": prev.get("_first_seen") or _now(),
        "model_id": model_id,
        **({"revision": p["revision"]} if p.get("revision") else {}),
        "loader": p.get("loader") or "",
        "engine": p.get("engine") or "",
        "format": p.get("format") or "",
        "run_date": p.get("run_date") or _now(),
        "prompts": p.get("prompts") or {},
        **(
            {"upstream_render_ok": bool(p["upstream_render_ok"])}
            if p.get("upstream_render_ok") is not None
            else {}
        ),
    }


def _resolve_asset_path(mirror: Path, assets_root: Path, rel_path: str) -> Path:
    raw = str(rel_path or "")
    if not raw or "\x00" in raw:
        raise ValueError(f"invalid asset path: {raw!r}")
    target = (mirror / raw).resolve()
    try:
        target.relative_to(assets_root)
    except ValueError as exc:
        raise ValueError(f"asset path escapes assets directory: {raw!r}") from exc
    if target == assets_root:
        raise ValueError(f"asset path points to assets directory: {raw!r}")
    return target


def write_mirror(
    mirror: Path,
    key: str,
    entry: dict[str, Any],
    p: dict[str, Any],
    manifest: dict[str, Any],
) -> dict[str, int]:
    """Write JPEG renders, raw sources, and manifest.json atomically to mirror."""
    if not key or "\x00" in key or "/" in key or "\\" in key or ".." in key or key.startswith("."):
        raise ValueError(f"unsafe manifest key: {key!r}")

    assets = mirror / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    assets_root = assets.resolve()

    svg_jpg = _resolve_asset_path(mirror, assets_root, entry["svg"])
    py_jpg = _resolve_asset_path(mirror, assets_root, entry["python_render"])
    svg_src = _resolve_asset_path(mirror, assets_root, entry["svg_source"])
    py_src = _resolve_asset_path(mirror, assets_root, entry["python_source"])

    sizes: dict[str, int] = {}
    sizes[entry["svg"]] = to_jpeg(Path(p["svg_png"]), svg_jpg)
    sizes[entry["python_render"]] = to_jpeg(Path(p["python_png"]), py_jpg)
    for field, target, text in (
        ("svg_source", svg_src, p["svg_source"]),
        ("python_source", py_src, p["python_source"]),
    ):
        blob = str(text).encode("utf-8")[:MAX_SOURCE_BYTES]
        target.write_bytes(blob)
        sizes[entry[field]] = len(blob)

    manifest["models"][key] = entry
    manifest["generated"] = _now()
    manifest.setdefault("source", "blockquant /catbench")
    body = json.dumps(manifest, indent=1, sort_keys=False).encode("utf-8")
    tmp = mirror / "manifest.json.tmp"
    tmp.write_bytes(body)
    tmp.replace(mirror / "manifest.json")
    sizes["manifest.json"] = len(body)
    return sizes


def push(repo: str, token: str, mirror: Path, paths: list[str], message: str) -> None:
    """Publish assets and manifest.json in one atomic dataset commit."""
    from huggingface_hub import CommitOperationAdd, HfApi

    ops = [
        CommitOperationAdd(path_in_repo=rel, path_or_fileobj=str(mirror / rel))
        for rel in paths
    ]
    HfApi(token=token).create_commit(
        repo_id=repo,
        repo_type="dataset",
        operations=ops,
        commit_message=message,
    )


def persist_run(
    payload: dict[str, Any],
    *,
    mirror_dir: Path | str,
    repo: str = "",
    hf_token: str = "",
    dry_run: bool = False,
    remote_manifest_fn=None,
    push_fn=None,
) -> dict[str, Any]:
    """Persist one validated CatBench run to local mirror and optionally HF dataset."""
    bad = check_payload(payload)
    if bad:
        return {"ok": False, "error": f"not a storable result: {bad}"}

    mirror = Path(mirror_dir).expanduser().resolve()
    manifest = load_manifest(mirror / "manifest.json")
    catchup: list[str] = []
    note = ""
    can_push = bool(repo)
    rm_fn = remote_manifest_fn or remote_manifest
    do_push = push_fn or push

    if repo:
        try:
            remote = rm_fn(repo, hf_token)
        except RuntimeError as e:
            remote, can_push, note = None, False, str(e)
        if remote is not None:
            for key, prev in manifest["models"].items():
                if key in remote["models"]:
                    continue
                rels = [prev.get(f) for f in ("svg", "python_render", "svg_source", "python_source")]
                if not all(r and (mirror / r).is_file() for r in rels):
                    continue
                remote["models"][key] = prev
                catchup += rels
            manifest = remote

    try:
        key = pick_key(payload["model_id"], manifest["models"], payload.get("display_name", ""))
        entry = build_entry(payload, key, manifest["models"].get(key, {}))
        sizes = write_mirror(mirror, key, entry, payload, manifest)
    except (OSError, ValueError) as exc:
        return {"ok": False, "error": f"invalid catbench payload: {exc}"}
    files = [
        entry["svg"],
        entry["python_render"],
        entry["svg_source"],
        entry["python_source"],
        *catchup,
        "manifest.json",
    ]

    uploaded = False
    if can_push and not dry_run:
        if not hf_token:
            return {"ok": False, "error": "HF_TOKEN is required to push"}
        do_push(repo, hf_token, mirror, files, f"catbench: {payload['model_id']}")
        uploaded = True

    return {
        "ok": True,
        "key": key,
        "entry": entry,
        "files": files,
        "note": note,
        "bytes": sizes,
        "total_bytes": sum(sizes.values()),
        "repo": repo,
        "uploaded": uploaded,
        "dry_run": bool(dry_run),
        "mirror": str(mirror),
    }


def persist_catbench_result(
    result: dict[str, Any],
    *,
    svg_png_b64: str | None = None,
    python_png_b64: str | None = None,
    display_name: str = "",
    mirror_dir: Path | str,
    repo: str = "",
    hf_token: str = "",
    dry_run: bool = False,
    remote_manifest_fn=None,
    push_fn=None,
) -> dict[str, Any]:
    """Decode base64 PNG artifacts to a temp dir and persist a CatBench runner result."""
    svg_b64 = svg_png_b64 or result.get("svg_png_b64")
    py_b64 = python_png_b64 or result.get("python_png_b64")
    tmp = Path(tempfile.mkdtemp(prefix="bq-cb-store-"))
    try:
        svg_png_path = ""
        py_png_path = ""
        if svg_b64:
            try:
                raw_svg_png = base64.b64decode(svg_b64, validate=True)
            except Exception:
                return {"ok": False, "error": "invalid svg_png_b64 payload"}
            p = tmp / "svg.png"
            p.write_bytes(raw_svg_png)
            svg_png_path = str(p)
        if py_b64:
            try:
                raw_py_png = base64.b64decode(py_b64, validate=True)
            except Exception:
                return {"ok": False, "error": "invalid python_png_b64 payload"}
            p = tmp / "python.png"
            p.write_bytes(raw_py_png)
            py_png_path = str(p)

        payload = {
            "model_id": result.get("model_id", ""),
            "revision": result.get("revision", ""),
            "display_name": display_name or result.get("display_name", ""),
            "svg_source": result.get("svg") or result.get("svg_source") or "",
            "python_source": result.get("python_source") or "",
            "svg_png": svg_png_path,
            "python_png": py_png_path,
            "loader": result.get("loader") or "",
            "engine": result.get("engine") or "",
            "format": result.get("format") or "",
            "prompts": result.get("prompts") or {},
            "upstream_render_ok": result.get("upstream_render_ok"),
        }
        return persist_run(
            payload,
            mirror_dir=mirror_dir,
            repo=repo,
            hf_token=hf_token,
            dry_run=dry_run,
            remote_manifest_fn=remote_manifest_fn,
            push_fn=push_fn,
        )
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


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
    )
    print(json.dumps(receipt))
    return 0 if receipt.get("ok") else 1
