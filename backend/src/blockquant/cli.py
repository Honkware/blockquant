"""Operator CLI (`bq`) communicating with the BlockQuant FastAPI control plane."""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any

import httpx


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="bq", description="BlockQuant operator CLI")
    parser.add_argument("--url", default=os.environ.get("BLOCKQUANT_API_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--token", default=os.environ.get("BLOCKQUANT_API_TOKEN", ""))
    parser.add_argument("--admin-token", default=os.environ.get("BLOCKQUANT_ADMIN_TOKEN", ""))
    parser.add_argument("--json", dest="as_json", action="store_true", help="Output raw JSON")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("health", help="Check control plane health and provider readiness")

    pf = sub.add_parser("preflight", help="Inspect a Hugging Face model before quoting")
    pf.add_argument("model_id")
    pf.add_argument("--subfolder", default="")
    pf.add_argument("--revision", default="")
    pf.add_argument("--sc", action="store_true")

    qt = sub.add_parser("quote", help="Quote GPU selection, runtime, and cost")
    qt.add_argument("model_id")
    qt.add_argument("--variants", default="4.0")
    qt.add_argument("--provider", default="auto", choices=["auto", "colab", "runpod"])
    qt.add_argument("--size-gb", type=float, default=None)
    qt.add_argument("--sc", action="store_true")
    qt.add_argument("--sc-lite", action="store_true")
    qt.add_argument("--gpu-count", type=int, default=1)
    qt.add_argument("--min-vram", type=int, default=24)

    jobs = sub.add_parser("jobs", help="Manage quantization and CatBench jobs")
    jobs_sub = jobs.add_subparsers(dest="jobs_cmd", required=True)

    jl = jobs_sub.add_parser("list")
    jl.add_argument("--status", default=None)
    jl.add_argument("--kind", default=None, choices=["quant", "catbench"])
    jl.add_argument("--model", dest="model_id", default=None)
    jl.add_argument("--stale", action="store_true")
    jl.add_argument("--limit", type=int, default=50)

    jg = jobs_sub.add_parser("get")
    jg.add_argument("job_id")

    jc = jobs_sub.add_parser("create")
    jc.add_argument("model_id")
    jc.add_argument("--variants", default="4.0")
    jc.add_argument("--provider", default="auto", choices=["auto", "colab", "runpod"])
    jc.add_argument("--sc", action="store_true")
    jc.add_argument("--sc-lite", action="store_true")
    jc.add_argument("--head-bits", type=int, default=None)
    jc.add_argument("--vision-bits", type=int, default=None)
    jc.add_argument("--codebook", default="auto")
    jc.add_argument("--auto-start", action="store_true")
    jc.add_argument("--ack-runpod-spend", action="store_true")

    ja = jobs_sub.add_parser("approve")
    ja.add_argument("job_id")
    ja.add_argument("--ack-runpod-spend", action="store_true")

    jd = jobs_sub.add_parser("deny")
    jd.add_argument("job_id")
    jd.add_argument("--reason", default="")

    jcan = jobs_sub.add_parser("cancel")
    jcan.add_argument("job_id")
    jcan.add_argument("--reason", default="")

    jst = jobs_sub.add_parser("stop")
    jst.add_argument("job_id")
    jst.add_argument("--reason", default="")

    jr = jobs_sub.add_parser("retry")
    jr.add_argument("job_id")

    jev = jobs_sub.add_parser("events")
    jev.add_argument("job_id")
    jev.add_argument("--after-id", type=int, default=0)

    st = sub.add_parser("settings", help="Read or update control plane settings")
    st_sub = st.add_subparsers(dest="settings_cmd", required=True)
    st_sub.add_parser("get")
    st_set = st_sub.add_parser("set")
    st_set.add_argument("--paused", choices=["true", "false"], default=None)
    st_set.add_argument("--quanter-role-id", default=None)
    st_set.add_argument("--clear-quanter-role", action="store_true")
    st_set.add_argument("--default-provider", choices=["auto", "colab", "runpod"], default=None)
    st_set.add_argument("--max-variants", type=int, default=None)

    colab = sub.add_parser("colab", help="Manage enrolled Google Colab OAuth accounts")
    colab_sub = colab.add_subparsers(dest="colab_cmd", required=True)
    colab_sub.add_parser("add-account")
    colab_sub.add_parser("list-accounts")
    cr = colab_sub.add_parser("remove-account")
    cr.add_argument("account_id", nargs="?")
    return parser


def _auth_header(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"} if token else {}


def _emit(data: Any, *, as_json: bool) -> None:
    if as_json or not sys.stdout.isatty():
        print(json.dumps(data, indent=2, ensure_ascii=False))
        return
    try:
        from rich.console import Console
        from rich.pretty import Pretty

        Console().print(Pretty(data))
    except Exception:
        print(json.dumps(data, indent=2, ensure_ascii=False))


def main(argv: list[str] | None = None, *, client: httpx.Client | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.command == "colab":
        print(
            "Colab account pool commands are implemented in the Colab backend milestone (PR 3).",
            file=sys.stderr,
        )
        return 2

    owns_client = client is None
    http = client or httpx.Client(base_url=args.url.rstrip("/"), timeout=30.0)
    api_tok = args.token or args.admin_token
    admin_tok = args.admin_token or args.token

    try:
        if args.command == "health":
            resp = http.get("/api/v1/health", headers=_auth_header(args.admin_token or args.token))
        elif args.command == "preflight":
            resp = http.post(
                "/api/v1/preflight",
                headers=_auth_header(api_tok),
                json={
                    "model_id": args.model_id,
                    "subfolder": args.subfolder,
                    "revision": args.revision,
                    "sc": args.sc,
                },
            )
        elif args.command == "quote":
            body: dict[str, Any] = {
                "model_id": args.model_id,
                "variants": args.variants,
                "provider": args.provider,
                "sc": args.sc,
                "sc_lite": args.sc_lite,
                "gpu_count": args.gpu_count,
                "min_vram": args.min_vram,
            }
            if args.size_gb is not None:
                body["size_gb"] = args.size_gb
            resp = http.post("/api/v1/quote", headers=_auth_header(api_tok), json=body)
        elif args.command == "jobs":
            if args.jobs_cmd == "list":
                params: dict[str, Any] = {"limit": args.limit}
                if args.status:
                    params["status"] = args.status
                if args.kind:
                    params["kind"] = args.kind
                if args.model_id:
                    params["model_id"] = args.model_id
                if args.stale:
                    params["stale"] = "true"
                resp = http.get("/api/v1/jobs", headers=_auth_header(api_tok), params=params)
            elif args.jobs_cmd == "get":
                resp = http.get(f"/api/v1/jobs/{args.job_id}", headers=_auth_header(api_tok))
            elif args.jobs_cmd == "create":
                resp = http.post(
                    "/api/v1/jobs",
                    headers=_auth_header(api_tok),
                    json={
                        "model_id": args.model_id,
                        "variants": args.variants,
                        "provider": args.provider,
                        "sc": args.sc,
                        "sc_lite": args.sc_lite,
                        "head_bits": args.head_bits,
                        "vision_bits": args.vision_bits,
                        "codebook": args.codebook,
                        "auto_start": args.auto_start,
                        "ack_runpod_spend": args.ack_runpod_spend,
                    },
                )
            elif args.jobs_cmd == "approve":
                resp = http.post(
                    f"/api/v1/jobs/{args.job_id}/approve",
                    headers=_auth_header(admin_tok),
                    json={"ack_runpod_spend": args.ack_runpod_spend},
                )
            elif args.jobs_cmd == "deny":
                resp = http.post(
                    f"/api/v1/jobs/{args.job_id}/deny",
                    headers=_auth_header(admin_tok),
                    json={"reason": args.reason},
                )
            elif args.jobs_cmd == "cancel":
                resp = http.post(
                    f"/api/v1/jobs/{args.job_id}/cancel",
                    headers=_auth_header(api_tok),
                    json={"reason": args.reason},
                )
            elif args.jobs_cmd == "stop":
                resp = http.post(
                    f"/api/v1/jobs/{args.job_id}/stop",
                    headers=_auth_header(api_tok),
                    json={"reason": args.reason},
                )
            elif args.jobs_cmd == "retry":
                resp = http.post(
                    f"/api/v1/jobs/{args.job_id}/retry",
                    headers=_auth_header(api_tok),
                    json={},
                )
            elif args.jobs_cmd == "events":
                headers = _auth_header(api_tok)
                if args.after_id > 0:
                    headers["Last-Event-ID"] = str(args.after_id)
                with http.stream("GET", f"/api/v1/jobs/{args.job_id}/events", headers=headers) as stream:
                    if stream.status_code >= 400:
                        print(f"Error {stream.status_code}: {stream.read().decode('utf-8', 'replace')}", file=sys.stderr)
                        return 1
                    for line in stream.iter_lines():
                        if line.startswith("data: "):
                            print(line[6:], flush=True)
                return 0
            else:
                parser.error(f"Unknown jobs subcommand: {args.jobs_cmd}")
        elif args.command == "settings":
            if args.settings_cmd == "get":
                resp = http.get("/api/v1/settings", headers=_auth_header(api_tok))
            else:
                patch: dict[str, Any] = {}
                if args.paused is not None:
                    patch["paused"] = args.paused == "true"
                if args.clear_quanter_role:
                    patch["quanter_role_id"] = None
                elif args.quanter_role_id is not None:
                    patch["quanter_role_id"] = args.quanter_role_id
                if args.default_provider is not None:
                    patch["default_provider"] = args.default_provider
                if args.max_variants is not None:
                    patch["max_variants"] = args.max_variants
                resp = http.patch("/api/v1/settings", headers=_auth_header(admin_tok), json=patch)
        else:
            parser.error(f"Unknown command: {args.command}")

        if resp.status_code >= 400:
            print(f"Error {resp.status_code}: {resp.text}", file=sys.stderr)
            return 1
        _emit(resp.json(), as_json=args.as_json)
        return 0
    except httpx.RequestError as exc:
        print(f"Request failed: {exc}", file=sys.stderr)
        return 1
    finally:
        if owns_client:
            http.close()


def cli_main() -> None:
    sys.exit(main())


if __name__ == "__main__":
    cli_main()
