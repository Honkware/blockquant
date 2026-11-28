"""Timing-safe Bearer token authentication for BlockQuant control plane routes."""
from __future__ import annotations

import hmac

from fastapi import HTTPException, Request

_WWW_AUTH = {"WWW-Authenticate": "Bearer"}


def _token_matches(provided: str, expected: str) -> bool:
    if not expected or not provided:
        return False
    return hmac.compare_digest(provided.encode("utf-8"), expected.encode("utf-8"))


def _extract_bearer(request: Request) -> str | None:
    raw = request.headers.get("authorization")
    if not raw:
        return None
    scheme, _, rest = raw.partition(" ")
    if scheme.lower() != "bearer":
        return None
    token = rest.strip()
    return token or None


def is_admin_token_present(request: Request) -> bool:
    """Non-raising check indicating whether the request carries a valid admin token."""
    admin_token = getattr(request.app.state, "admin_token", "") or ""
    if not admin_token:
        return False
    provided = _extract_bearer(request)
    return bool(provided and _token_matches(provided, admin_token))


def require_api_token(request: Request) -> str:
    """Require either BLOCKQUANT_API_TOKEN or BLOCKQUANT_ADMIN_TOKEN; fail closed if unconfigured."""
    api_token = getattr(request.app.state, "api_token", "") or ""
    admin_token = getattr(request.app.state, "admin_token", "") or ""
    if not api_token and not admin_token:
        raise HTTPException(status_code=503, detail="API authentication is not configured")
    provided = _extract_bearer(request)
    if not provided:
        raise HTTPException(status_code=401, detail="Missing bearer token", headers=_WWW_AUTH)
    if _token_matches(provided, api_token) or _token_matches(provided, admin_token):
        return provided
    raise HTTPException(status_code=401, detail="Invalid bearer token", headers=_WWW_AUTH)


def require_admin_token(request: Request) -> str:
    """Require BLOCKQUANT_ADMIN_TOKEN; never accept the regular API token."""
    api_token = getattr(request.app.state, "api_token", "") or ""
    admin_token = getattr(request.app.state, "admin_token", "") or ""
    if not admin_token:
        raise HTTPException(status_code=503, detail="Admin authentication is not configured")
    provided = _extract_bearer(request)
    if not provided:
        raise HTTPException(status_code=401, detail="Missing bearer token", headers=_WWW_AUTH)
    if _token_matches(provided, admin_token):
        return provided
    if api_token and _token_matches(provided, api_token):
        raise HTTPException(status_code=403, detail="Admin token required")
    raise HTTPException(status_code=401, detail="Invalid bearer token", headers=_WWW_AUTH)
